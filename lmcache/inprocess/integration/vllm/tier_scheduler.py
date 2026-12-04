# SPDX-License-Identifier: Apache-2.0
"""vLLM scheduling integration for split metadata lookup."""

from typing import Any, Callable, Optional

from lmcache.inprocess.v1.tier_pipeline import (
    PHASE_ABSENT,
    PHASE_MISS,
    PHASE_PENDING,
    PHASE_QUEUED,
    PHASE_READY,
)
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)


def scheduler_hbm_has_free_block(scheduler: Any) -> bool:
    """True when vLLM 0.33 still has a free KV block.

    ``KVCacheManager.block_pool.get_num_free_blocks`` is the accessor on
    v0.33.0 (``scheduler.kv_cache_manager.block_pool``). A missing attribute
    or a failed call means not free, so admission keeps waiting.
    """
    manager = getattr(scheduler, "kv_cache_manager", None)
    pool = getattr(manager, "block_pool", None) if manager is not None else None
    free_blocks = (
        getattr(pool, "get_num_free_blocks", None) if pool is not None else None
    )
    if not callable(free_blocks):
        return False
    try:
        return int(free_blocks()) > 0
    except Exception:
        logger.warning("Failed to read free HBM block count", exc_info=True)
        return False


def _scheduler_has_connector(scheduler: Any, target: Any) -> bool:
    """Match a connector by identity, including nested MultiConnectors."""
    if target is None:
        return False
    pending = [getattr(scheduler, "connector", None)]
    seen: set[int] = set()
    while pending:
        connector = pending.pop()
        if connector is target:
            return True
        if connector is None or id(connector) in seen:
            continue
        seen.add(id(connector))
        children = getattr(connector, "_connectors", ())
        if isinstance(children, (list, tuple)):
            pending.extend(children)
    return False


def install_tier_schedule_bridge(scheduler_cls: Any, impl: Any) -> None:
    """Wrap ``scheduler_cls.schedule`` so each registered impl sees the pass.

    A second install only adds ``impl``. The original method stays on the
    wrapper until the last impl is detached.
    """
    impls = getattr(scheduler_cls, "_lmcache_tier_impls", None)
    if impls is None:
        impls = []
        scheduler_cls._lmcache_tier_impls = impls
    if impl not in impls:
        impls.append(impl)
    schedule = scheduler_cls.schedule
    if getattr(schedule, "_lmcache_tier_bridge", False):
        return

    def wrapped(scheduler, *args, **kwargs):
        for item in list(getattr(scheduler_cls, "_lmcache_tier_impls", ())):
            bridge = getattr(item, "on_vllm_schedule", None)
            if callable(bridge) and _scheduler_has_connector(
                scheduler, getattr(item, "_parent", None)
            ):
                bridge(scheduler)
        return schedule(scheduler, *args, **kwargs)

    wrapped._lmcache_tier_bridge = True  # type: ignore[attr-defined]
    wrapped._lmcache_tier_original = schedule  # type: ignore[attr-defined]
    scheduler_cls.schedule = wrapped


def detach_tier_schedule_bridge(scheduler_cls: Any, impl: Any) -> None:
    """Drop ``impl``. Restore the original schedule when it was the last one."""
    impls = getattr(scheduler_cls, "_lmcache_tier_impls", None)
    if not isinstance(impls, list) or impl not in impls:
        return
    impls.remove(impl)
    if impls:
        return
    schedule = getattr(scheduler_cls, "schedule", None)
    original = getattr(schedule, "_lmcache_tier_original", None)
    if callable(original):
        scheduler_cls.schedule = original


def offer_waiting_lookups(
    scheduler: Any,
    client: Any,
    prepare_tokens: Callable[[Any], Optional[tuple[Any, Optional[dict]]]],
    window: int,
    preempt_seen: dict[str, int],
) -> None:
    """Offer one metadata lookup per waiting request, capped by ``window``.

    Does not pop vLLM's waiting queue and does not read free HBM. ``window``
    is ``max_num_seqs``. A lookup that has not received its metadata ACK and a
    hit that is still waiting for host memory each hold one slot. The second
    kind is not a miss and does not use ``lookup_timeout_ms``.
    """
    admission = getattr(client, "tier_admission", None)
    submit = getattr(client, "submit_lookup", None)
    if admission is None or not callable(submit):
        return
    try:
        limit = max(1, int(window))
    except (TypeError, ValueError):
        limit = 1
    queued = getattr(admission, "queued", None)
    occupied = int(admission.inflight()) + (int(queued()) if callable(queued) else 0)
    for queue_name in ("waiting", "skipped_waiting"):
        waiting = getattr(scheduler, queue_name, None)
        if waiting is None:
            continue
        try:
            requests = list(waiting)
        except TypeError:
            heap = getattr(waiting, "_heap", None)
            requests = list(heap) if heap is not None else []
        for request in requests:
            if occupied >= limit:
                return
            req_id = str(getattr(request, "request_id", "") or "")
            if not req_id or req_id.startswith("mock_req"):
                continue
            preempt_n = int(getattr(request, "num_preemptions", 0) or 0)
            seen = int(preempt_seen.get(req_id, 0) or 0)
            phase = str(admission.phase(req_id))
            if preempt_n > seen and phase != PHASE_ABSENT:
                # The old prefix must not finish. retire bumps the generation
                # and leaves the id absent so this pass can offer again.
                retire = getattr(client, "retire_lookup", None)
                if callable(retire):
                    retire(req_id)
                else:
                    admission.retire(req_id)
                if phase in (PHASE_PENDING, PHASE_QUEUED):
                    occupied = max(0, occupied - 1)
                phase = PHASE_ABSENT
            if preempt_n > seen:
                preempt_seen[req_id] = preempt_n
            if phase in (PHASE_PENDING, PHASE_QUEUED, PHASE_READY, PHASE_MISS):
                continue
            prepared = prepare_tokens(request)
            if prepared is None:
                continue
            token_ids, request_configs = prepared
            # submit_lookup marks the id pending. A duplicate offer does not send.
            if submit(token_ids, lookup_id=req_id, request_configs=request_configs):
                occupied += 1
