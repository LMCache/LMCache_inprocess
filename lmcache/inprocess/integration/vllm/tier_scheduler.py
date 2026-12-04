# SPDX-License-Identifier: Apache-2.0
"""vLLM scheduling integration for split metadata lookup."""

# Standard
from typing import Any, Callable, Optional

# Third Party
import zmq

# First Party
from lmcache.inprocess.v1.tier_pipeline import (
    PHASE_ABSENT,
    PHASE_FAILED,
    PHASE_MISS,
    PHASE_PENDING,
    PHASE_QUEUED,
    PHASE_READY,
)
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)


def block_pool_has_free_block(pool: Any) -> bool:
    """Read currently free HBM blocks through a bound vLLM block pool."""
    free_blocks = getattr(pool, "get_num_free_blocks", None)
    if not callable(free_blocks):
        return False
    try:
        return int(free_blocks()) > 0
    except Exception:
        logger.warning("Failed to read free HBM block count", exc_info=True)
        return False


def offer_request_lookup(
    request: Any,
    client: Any,
    prepare_tokens: Callable[[Any], Optional[tuple[Any, Optional[dict]]]],
    window: int,
    preempt_seen: dict[str, int],
) -> bool:
    """Return whether a lookup was sent within the bounded in-flight window."""
    admission = getattr(client, "tier_admission", None)
    submit = getattr(client, "submit_lookup", None)
    if admission is None or not callable(submit):
        return False
    req_id = str(getattr(request, "request_id", "") or "")
    if not req_id or req_id.startswith("mock_req"):
        return False
    preempt_n = int(getattr(request, "num_preemptions", 0) or 0)
    seen = int(preempt_seen.get(req_id, 0) or 0)
    phase = str(admission.phase(req_id))
    if preempt_n > seen and phase != PHASE_ABSENT:
        retire = getattr(client, "retire_lookup", None)
        if callable(retire):
            retire(req_id)
        else:
            admission.retire(req_id)
        phase = PHASE_ABSENT
    if preempt_n > seen:
        preempt_seen[req_id] = preempt_n
    if phase in (PHASE_PENDING, PHASE_QUEUED, PHASE_READY, PHASE_MISS, PHASE_FAILED):
        return False
    try:
        limit = max(1, int(window))
    except (TypeError, ValueError):
        limit = 1
    queued = getattr(admission, "queued", None)
    occupied = int(admission.inflight()) + (int(queued()) if callable(queued) else 0)
    if occupied >= limit:
        return False
    prepared = prepare_tokens(request)
    if prepared is None:
        return False
    token_ids, request_configs = prepared
    try:
        return bool(
            submit(token_ids, lookup_id=req_id, request_configs=request_configs)
        )
    except zmq.Again:
        # submit_lookup has already retired its own failed generation and
        # attempted worker cleanup. Keep the fallback stable until request end.
        logger.warning("Lookup send timed out for request %s; recomputing", req_id)
        admission.mark_unoffered_miss(req_id)
        return False
