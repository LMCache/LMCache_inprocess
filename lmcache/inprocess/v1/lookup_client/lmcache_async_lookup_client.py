# SPDX-License-Identifier: Apache-2.0
# Standard
from collections import OrderedDict
from typing import Optional, Union
import threading
import time

# Third Party
import msgspec
import torch
import zmq

# First Party
from lmcache.inprocess.observability import PrometheusLogger
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.lookup_client.abstract_client import LookupClientInterface
from lmcache.inprocess.v1.lookup_client.async_lookup_message import (
    LookupCleanupAckMsg,
    LookupCleanupMsg,
    LookupRequestMsg,
    LookupResponseKind,
    LookupResponseMsg,
    validate_response_kind,
)
from lmcache.inprocess.v1.lookup_client.push_dispatcher import (
    PushDispatcher,
    PushSocketProxy,
)
from lmcache.inprocess.v1.metadata import LMCacheMetadata
from lmcache.inprocess.v1.rpc_utils import (
    get_zmq_context,
    get_zmq_rpc_path_lmcache,
    get_zmq_socket,
)
from lmcache.inprocess.v1.tier_pipeline import PHASE_FAILED, LookupPhase, TierAdmission
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

_LEGACY_UNTRACKED_ABORT_LIMIT = 8192
_LEGACY_UNTRACKED_ABORT_TTL_SECONDS = 300.0


class LegacyLookupSendTimeout(zmq.Again):
    """A legacy socket send timed out after partial state was recorded."""


# NOTE(Jiayi): Prefetch could load extra redundant cache if multiple
# workers has different hit tokens.
class LMCacheAsyncLookupClient(LookupClientInterface):
    """
    ZMQ-based lookup client that communicates with a lookup server.

    Related extra_config:
    - lookup_server_worker_ids:
        is a config to control create lookup server on some workers.
        if mla is not enabled, default is [];
        if mla is enabled, default is [0];
        - if lookup_server_worker_ids is [], start lookup server on all workers
        - if lookup_server_worker_ids is [0], start lookup server on worker0
        - if lookup_server_worker_ids is [0, 3, 6], start lookup server on
          worker0, worker3 and worker6
    """

    def __init__(
        self,
        config: LMCacheEngineConfig,
        metadata: LMCacheMetadata,
    ):
        # lookup_id -> first lookup time
        # this helps us support timeout semantics
        self.first_lookup_time: dict[str, float] = {}
        self.config = config
        send_timeout_ms = (config.extra_config or {}).get(
            "lookup_zmq_send_timeout_ms", 1000
        )
        if (
            isinstance(send_timeout_ms, bool)
            or not isinstance(send_timeout_ms, int)
            or not 0 < send_timeout_ms <= 2**31 - 1
        ):
            raise ValueError("lookup_zmq_send_timeout_ms must be a positive integer")

        self.ctx = get_zmq_context(use_asyncio=False)
        kv_connector_extra_config = metadata.kv_connector_extra_config or {}
        rpc_port = kv_connector_extra_config.get("lmcache_rpc_port", 0)
        engine_id = metadata.engine_id
        assert engine_id is not None, "engine_id is required for RPC communication"
        self.world_size = metadata.world_size
        self.lookup_server_worker_ids = config.get_lookup_server_worker_ids(
            metadata.use_mla, metadata.world_size
        )

        if len(self.lookup_server_worker_ids) > 0:
            ranks = self.lookup_server_worker_ids
            self.world_size = len(self.lookup_server_worker_ids)
        else:
            ranks = list(range(self.world_size))

        self._tier_worker_ranks = tuple(ranks)
        worker_paths = [
            get_zmq_rpc_path_lmcache(engine_id, "lookup_worker", rpc_port, rank)
            for rank in ranks
        ]
        scheduler_socket_path = get_zmq_rpc_path_lmcache(
            engine_id, "lookup_scheduler", rpc_port, 0
        )
        self.pull_socket = get_zmq_socket(
            self.ctx,
            scheduler_socket_path,
            "ipc",
            zmq.PULL,  # type: ignore[attr-defined]
            "bind",
        )
        logger.info(
            "lmcache lookup client connect to scheduler with socket path %s",
            scheduler_socket_path,
        )
        self.pull_socket.setsockopt(zmq.RCVTIMEO, 100)

        # First Party
        from lmcache.inprocess.v1.token_database import (
            ChunkedTokenDatabase,
            SegmentTokenDatabase,
            TokenDatabase,
        )

        self.token_database: TokenDatabase
        if config.enable_blending:
            self.token_database = SegmentTokenDatabase(config, metadata)
        else:
            self.token_database = ChunkedTokenDatabase(config, metadata)

        # A lock is needed since we need another thread to pull
        # responses from the lookup_and_prefetch server
        # (e.g., worker process).
        self.lock = threading.Lock()

        # map from lookup_id (i.e., req_id) to req's status.
        # None indicates ongoing.
        # int indicates number of hit tokens.
        self.reqs_status: dict[str, Optional[int]] = {}

        # map from lookup_id (i.e., req_id) to number of hit tokens for each worker
        self.res_for_each_worker: dict[str, list[int]] = {}
        self._legacy_worker_responses: dict[str, dict[int, int]] = {}

        # The two parts are [lookup_id (i.e., req_id), num_hit_tokens]
        self.num_parts = 2

        # Track lookup_ids that have been aborted for cleanup
        self.aborted_lookups: set[str] = set()
        self._legacy_untracked_aborts: OrderedDict[str, float] = OrderedDict()
        self._legacy_retiring: set[str] = set()
        self._legacy_partial_ranks: dict[str, tuple[int, ...]] = {}
        self._legacy_misses: set[str] = set()
        self._legacy_cleanup_remaining: dict[str, set[int]] = {}
        self.tier_admission: Optional[TierAdmission] = None
        self._tier_parts: dict[tuple[str, str], dict[int, int]] = {}
        self._tier_completed: set[tuple[str, str]] = set()
        self._tier_epoch: dict[str, int] = {}
        self._tier_cleanup_pending: dict[tuple[str, int], set[int]] = {}
        self._tier_cleanup_send_lock = threading.Lock()
        self._tier_cleanup_next_retry = 0.0
        if bool(getattr(config, "split_metadata_lookup", False)) and bool(
            getattr(config, "enable_async_loading", False)
        ):
            self.tier_admission = TierAdmission()
            prom = PrometheusLogger.GetOrCreate(metadata, config=config)
            self._tier_metrics = {
                "epochs": prom.tier_scheduler_epochs_count,
                "partial_responses": prom.tier_scheduler_partial_responses_count,
                "pending_cleanups": prom.tier_scheduler_pending_cleanups_count,
            }
            with self.lock:
                self._publish_tier_metrics_locked()

        def connect_worker(path):
            socket = get_zmq_socket(self.ctx, path, "ipc", zmq.PUSH, "connect")
            try:
                socket.setsockopt(zmq.SNDTIMEO, send_timeout_ms)
            except Exception:
                socket.close(linger=0)
                raise
            return socket

        self._push_dispatcher = PushDispatcher(worker_paths, connect_worker)
        self.push_sockets = [
            PushSocketProxy(self._push_dispatcher, index)
            for index in range(self.world_size)
        ]
        self.running = True

        self.thread = threading.Thread(
            target=self.process_responses_from_workers,
            daemon=True,
            name="async-lookup-client-thread",
        )
        self.thread.start()

        # default backoff time
        self.lookup_backoff_time = 0.01
        if config.extra_config is not None:
            self.lookup_backoff_time = float(
                config.extra_config.get("lookup_backoff_time", self.lookup_backoff_time)
            )

    def _publish_tier_metrics_locked(self) -> None:
        metrics = getattr(self, "_tier_metrics", None)
        if metrics is None:
            return
        try:
            metrics["epochs"].set(len(self._tier_epoch))
            metrics["partial_responses"].set(len(self._tier_parts))
            pending_metric = metrics.get("pending_cleanups")
            if pending_metric is not None:
                pending_metric.set(
                    sum(
                        len(ranks)
                        for ranks in getattr(self, "_tier_cleanup_pending", {}).values()
                    )
                )
        except Exception:
            logger.warning("Failed to publish scheduler tier metrics", exc_info=True)

    def _prune_untracked_legacy_aborts_locked(self, now: float) -> None:
        """Bound aborts that have no registered request; keep in-flight ones."""
        pending = getattr(self, "_legacy_untracked_aborts", None)
        if pending is None:
            pending = self._legacy_untracked_aborts = OrderedDict()
        while pending:
            lookup_id, recorded = next(iter(pending.items()))
            if (
                now - recorded < _LEGACY_UNTRACKED_ABORT_TTL_SECONDS
                and len(pending) <= _LEGACY_UNTRACKED_ABORT_LIMIT
            ):
                break
            pending.popitem(last=False)
            if lookup_id not in self.reqs_status:
                self.aborted_lookups.discard(lookup_id)

    def lookup_cache(self, lookup_id: str) -> Optional[int]:
        """
        -1 means not found;
        None means ongoing;
        int >= 0 means number of hit tokens
        """
        # Check if any aborted lookups are finished, send cleanup messages
        self._cleanup_finished_aborted_lookups()

        with self.lock:
            if lookup_id in getattr(self, "_legacy_misses", ()):
                return 0
            if (
                lookup_id in getattr(self, "_legacy_retiring", ())
                or lookup_id in self.aborted_lookups
            ):
                return None
            if (req_status := self.reqs_status.get(lookup_id, -1)) == -1:
                self.reqs_status[lookup_id] = None
                self.first_lookup_time[lookup_id] = time.time()
            elif req_status is None:
                first_lookup_time = self.first_lookup_time.get(lookup_id)
                if first_lookup_time is None:
                    return 0
                time.sleep(self.lookup_backoff_time)
                if (
                    time.time() - first_lookup_time
                ) * 1000 > self.config.lookup_timeout_ms:
                    logger.warning(
                        (
                            "Request %s is still waiting for async lookup "
                            "after %d seconds, returning 0 lmcache cached tokens "
                            "so vllm can recompute"
                        ),
                        lookup_id,
                        self.config.lookup_timeout_ms // 1000,
                    )
                    self.aborted_lookups.add(lookup_id)
                    if not hasattr(self, "_legacy_misses"):
                        self._legacy_misses = set()
                    self._legacy_misses.add(lookup_id)
                    self.first_lookup_time.pop(lookup_id, None)
                    return 0

            return req_status

    def submit_lookup(
        self,
        token_ids: Union[torch.Tensor, list[int]],
        lookup_id: str,
        request_configs: Optional[dict] = None,
    ) -> bool:
        """Send a lookup. Returns False when this id is already being tracked.

        Unlike ``lookup``, this does not sleep. The scheduler calls it while
        walking the waiting queue.
        """
        epoch = 0
        if self.tier_admission is not None:
            self._retry_tier_cleanups()
            with self.lock:
                if not self.tier_admission.offer(lookup_id):
                    return False
                epoch = self.tier_admission.generation(lookup_id)
                self._tier_epoch[lookup_id] = epoch
                self._publish_tier_metrics_locked()
        else:
            # A caller may submit directly without calling lookup_cache first.
            # Register before sending so a fast response is not mistaken for
            # an unsolicited or already retired request.
            with self.lock:
                self._prune_untracked_legacy_aborts_locked(time.monotonic())
                if lookup_id in getattr(self, "_legacy_misses", ()):
                    return False
                if lookup_id not in self.reqs_status:
                    self.reqs_status[lookup_id] = None
                    self.first_lookup_time[lookup_id] = time.time()
                self._legacy_untracked_aborts.pop(lookup_id, None)

        attempted_send = False
        sent_ranks: list[int] = []
        try:
            hashes: list[int] = []
            offsets = []
            chunk_lengths = []
            previous_end = 0
            for start, end, hash_val in self.token_database.process_tokens(
                token_ids, make_key=False
            ):
                hashes.append(hash_val)  # type: ignore[arg-type]
                chunk_lengths.append(end - start)
                # Include gaps such as CacheBlend separators so worker-side
                # cumulative offsets still refer to the original token positions.
                offsets.append(end - previous_end)
                previous_end = end

            msg = LookupRequestMsg(
                lookup_id=lookup_id,
                hashes=hashes,
                offsets=offsets,
                request_configs=request_configs,
                epoch=epoch,
                chunk_lengths=(
                    chunk_lengths
                    if getattr(getattr(self, "config", None), "enable_blending", False)
                    or chunk_lengths != offsets
                    else None
                ),
            )
            msg_buf = msgspec.msgpack.encode(msg)
            for i in range(self.world_size):
                attempted_send = True
                self.push_sockets[i].send(msg_buf, copy=False)
                sent_ranks.append(i)
        except Exception as exc:
            if self.tier_admission is None and not attempted_send:
                with self.lock:
                    self.reqs_status.pop(lookup_id, None)
                    self.first_lookup_time.pop(lookup_id, None)
                    self.res_for_each_worker.pop(lookup_id, None)
                    getattr(self, "_legacy_worker_responses", {}).pop(lookup_id, None)
                    if lookup_id in self.aborted_lookups:
                        pending = self._legacy_untracked_aborts
                        pending[lookup_id] = time.monotonic()
                        pending.move_to_end(lookup_id)
                        self._prune_untracked_legacy_aborts_locked(time.monotonic())
            if self.tier_admission is None and attempted_send:
                # A timeout guarantees that this socket did not accept the
                # message. Other errors may occur after acceptance, so retain
                # the failing rank until its response can be cleaned up.
                if not isinstance(exc, zmq.Again):
                    sent_ranks.append(i)
                with self.lock:
                    if not hasattr(self, "_legacy_partial_ranks"):
                        self._legacy_partial_ranks = {}
                    self._legacy_partial_ranks[lookup_id] = tuple(sent_ranks)
                    self.aborted_lookups.add(lookup_id)
                    self.reqs_status.setdefault(lookup_id, None)
                    tagged = getattr(self, "_legacy_worker_responses", {}).get(
                        lookup_id
                    )
                    if tagged is not None:
                        ranks = getattr(
                            self, "_tier_worker_ranks", tuple(range(self.world_size))
                        )
                        allowed = {ranks[index] for index in sent_ranks}
                        tagged = {
                            rank: value
                            for rank, value in tagged.items()
                            if rank in allowed
                        }
                        self._legacy_worker_responses[lookup_id] = tagged
                        replies = list(tagged.values())
                    else:
                        replies = self.res_for_each_worker.get(lookup_id, [])
                    if len(replies) >= len(sent_ranks):
                        self.res_for_each_worker.pop(lookup_id, None)
                        self.reqs_status[lookup_id] = min(replies) if replies else 0
                    elif tagged is not None:
                        self.reqs_status[lookup_id] = None
                if isinstance(exc, zmq.Again):
                    raise LegacyLookupSendTimeout() from exc
                raise
            if self.tier_admission is not None:
                with self.lock:
                    if self._tier_epoch.get(lookup_id) == epoch:
                        self.tier_admission.retire(lookup_id)
                        self._tier_epoch.pop(lookup_id, None)
                        self._forget_tier_response_state_locked(lookup_id)
                        self._publish_tier_metrics_locked()
                    if attempted_send:
                        # Again means this socket did not accept the request.
                        # Other exceptions may have an ambiguous send outcome.
                        ranks = (
                            tuple(sent_ranks) if isinstance(exc, zmq.Again) else None
                        )
                        self._record_tier_cleanup_locked(lookup_id, epoch, ranks=ranks)
                if attempted_send:
                    self._retry_tier_cleanups(force=True)
            raise
        return True

    def _record_tier_cleanup_locked(
        self, lookup_id: str, epoch: int, *, ranks: Optional[tuple[int, ...]] = None
    ) -> None:
        selected = set(range(self.world_size)) if ranks is None else set(ranks)
        if not selected:
            return
        pending = getattr(self, "_tier_cleanup_pending", None)
        if pending is None:
            pending = self._tier_cleanup_pending = {}
        if not hasattr(self, "_tier_cleanup_send_lock"):
            self._tier_cleanup_send_lock = threading.Lock()
        pending.setdefault((lookup_id, int(epoch)), set()).update(selected)
        self._publish_tier_metrics_locked()

    def _retry_tier_cleanups(self, *, force: bool = False) -> None:
        send_lock = getattr(self, "_tier_cleanup_send_lock", None)
        if send_lock is None or not send_lock.acquire(blocking=False):
            return
        try:
            with self.lock:
                pending = getattr(self, "_tier_cleanup_pending", {})
                now = time.monotonic()
                if not pending or (
                    not force and now < getattr(self, "_tier_cleanup_next_retry", 0.0)
                ):
                    return
                self._tier_cleanup_next_retry = now + 1.0
                items = [(key, tuple(sorted(ranks))) for key, ranks in pending.items()]
            for (lookup_id, epoch), ranks in items:
                for rank in ranks:
                    with self.lock:
                        if rank not in self._tier_cleanup_pending.get(
                            (lookup_id, epoch), set()
                        ):
                            continue
                    try:
                        self._send_cleanup_message(
                            lookup_id, epoch, flags=zmq.NOBLOCK, ranks=(rank,)
                        )
                    except Exception:
                        logger.warning(
                            "Failed to send tier cleanup for %s epoch %s to rank %s",
                            lookup_id,
                            epoch,
                            rank,
                            exc_info=True,
                        )
        finally:
            send_lock.release()

    def _collect_cleanup_ack(self, ack: LookupCleanupAckMsg) -> None:
        """Clear only the acknowledged worker of the matching epoch."""
        ranks = getattr(self, "_tier_worker_ranks", tuple(range(self.world_size)))
        try:
            rank_index = ranks.index(int(ack.worker_id))
        except ValueError:
            logger.warning(
                "Ignoring cleanup acknowledgement from unknown worker %s", ack.worker_id
            )
            return
        with self.lock:
            key = (ack.lookup_id, int(ack.epoch))
            pending = getattr(self, "_tier_cleanup_pending", {})
            remaining = pending.get(key)
            if remaining is None:
                return
            remaining.discard(rank_index)
            if not remaining:
                pending.pop(key, None)
            self._publish_tier_metrics_locked()

    # TODO(Jiayi): Consider batching here
    def lookup(
        self,
        token_ids: Union[torch.Tensor, list[int]],
        lookup_id: str,
        request_configs: Optional[dict] = None,
    ) -> Optional[int]:
        try:
            submitted = self.submit_lookup(
                token_ids, lookup_id=lookup_id, request_configs=request_configs
            )
            if not submitted and self.tier_admission is None:
                return 0
        except LegacyLookupSendTimeout:
            with self.lock:
                if not hasattr(self, "_legacy_misses"):
                    self._legacy_misses = set()
                self._legacy_misses.add(lookup_id)
            logger.warning(
                "Legacy lookup send timed out for %s; recomputing", lookup_id
            )
            return 0
        time.sleep(self.lookup_backoff_time)
        return None

    def lookup_phase(self, lookup_id: str) -> LookupPhase:
        """Return the lookup phase, or absent if split lookup is disabled.

        Phases are absent, pending, queued, miss, ready, and failed.
        An unknown `lookup_id` is absent.
        """
        if self.tier_admission is None:
            return "absent"
        return self.tier_admission.phase(lookup_id)

    def preloaded_tokens(self, lookup_id: str) -> int:
        """Return ready host tokens for `lookup_id`, or zero when unavailable."""
        if self.tier_admission is None:
            return 0
        return self.tier_admission.preloaded_tokens(lookup_id)

    def lookup_offered_at(self, lookup_id: str) -> Optional[float]:
        """Return the pending offer monotonic time, or None when unavailable."""
        if self.tier_admission is None:
            return None
        return self.tier_admission.offered_at(lookup_id)

    def process_responses_from_workers(self):
        while self.running:
            if getattr(self, "_push_dispatcher", None) is not None:
                self._retry_tier_cleanups()
            try:
                msg_buf = self.pull_socket.recv(copy=False)
                # Deserialize message using msgspec
                msg = msgspec.msgpack.decode(
                    msg_buf, type=Union[LookupResponseMsg, LookupCleanupAckMsg]
                )
                if isinstance(msg, LookupCleanupAckMsg):
                    self._collect_cleanup_ack(msg)
                    continue
                # A typed ACK is not the legacy "tokens are already in host"
                # response. Empty kind keeps the path below unchanged.
                if msg.kind:
                    if self.tier_admission is not None:
                        self._collect_tier_response(msg)
                    continue

                self._collect_legacy_response(msg)
                if getattr(self, "_push_dispatcher", None) is not None:
                    self._cleanup_finished_aborted_lookups(nonblocking=True)

            except zmq.Again:
                if getattr(self, "_push_dispatcher", None) is not None:
                    self._cleanup_finished_aborted_lookups(nonblocking=True)
                continue
            except Exception as e:
                logger.error("Error processing response from worker: %s", e)

    def _collect_legacy_response(self, msg: LookupResponseMsg) -> None:
        """Deduplicate identified workers; retain compatibility with old peers."""
        lookup_id = msg.lookup_id
        with self.lock:
            if (
                lookup_id not in self.reqs_status
                or self.reqs_status[lookup_id] is not None
            ):
                return
            ranks = getattr(self, "_tier_worker_ranks", tuple(range(self.world_size)))
            partial = getattr(self, "_legacy_partial_ranks", {}).get(lookup_id)
            expected_ranks = (
                tuple(ranks[index] for index in partial)
                if partial is not None
                else ranks
            )
            tagged = getattr(self, "_legacy_worker_responses", None)
            if tagged is None:
                tagged = self._legacy_worker_responses = {}
            if msg.worker_id is not None:
                if msg.worker_id not in expected_ranks:
                    logger.warning(
                        "Ignoring legacy response from unknown worker %s", msg.worker_id
                    )
                    return
                if lookup_id not in tagged:
                    # Untagged replies cannot be matched to a particular worker.
                    self.res_for_each_worker.pop(lookup_id, None)
                    tagged[lookup_id] = {}
                bucket = tagged[lookup_id]
                if msg.worker_id in bucket:
                    return
                bucket[msg.worker_id] = int(msg.num_hit_tokens)
                replies = list(bucket.values())
            else:
                if lookup_id in tagged:
                    return
                replies = self.res_for_each_worker.setdefault(lookup_id, [])
                replies.append(int(msg.num_hit_tokens))
            if len(replies) >= len(expected_ranks):
                self.res_for_each_worker.pop(lookup_id, None)
                # Keep identified replies until retirement so a concurrent
                # partial send failure can discard replies from unsent ranks.
                self.reqs_status[lookup_id] = min(replies) if replies else 0

    def _forget_tier_response_state_locked(self, lookup_id: str) -> None:
        self._tier_parts = {
            key: value for key, value in self._tier_parts.items() if key[0] != lookup_id
        }
        self._tier_completed = {
            key
            for key in getattr(self, "_tier_completed", set())
            if key[0] != lookup_id
        }

    def _collect_tier_response(self, msg: LookupResponseMsg) -> None:
        """Fold one response per configured worker into the scheduler phase."""
        if self.tier_admission is None:
            return
        ranks = getattr(self, "_tier_worker_ranks", tuple(range(self.world_size)))
        worker_id = msg.worker_id
        if worker_id is None or worker_id not in ranks:
            logger.warning("Ignoring split response from unknown worker %s", worker_id)
            return
        key = (msg.lookup_id, msg.kind)
        with self.lock:
            expected = self._tier_epoch.get(msg.lookup_id)
            if expected is None or int(getattr(msg, "epoch", 0)) != expected:
                return
            if self.tier_admission.phase(msg.lookup_id) == PHASE_FAILED:
                return
            if msg.kind == "failed":
                self.tier_admission.note(msg.lookup_id, msg.kind, 0)
                if self.tier_admission.phase(msg.lookup_id) == PHASE_FAILED:
                    self._forget_tier_response_state_locked(msg.lookup_id)
                    self._publish_tier_metrics_locked()
                return
            completed = getattr(self, "_tier_completed", None)
            if completed is None:
                completed = self._tier_completed = set()
            if key in completed:
                return
            bucket = self._tier_parts.setdefault(key, {})
            if worker_id in bucket:
                return
            bucket[worker_id] = int(msg.num_hit_tokens)
            if len(bucket) < len(ranks):
                self._publish_tier_metrics_locked()
                return
            tokens = min(self._tier_parts.pop(key).values())
            completed.add(key)
            self.tier_admission.note(msg.lookup_id, msg.kind, tokens)
            self._publish_tier_metrics_locked()

    def clear_lookup_status(self, lookup_id: str) -> None:
        with self.lock:
            getattr(self, "_legacy_misses", set()).discard(lookup_id)
            if lookup_id in getattr(
                self, "_legacy_retiring", ()
            ) or lookup_id in getattr(self, "aborted_lookups", ()):
                return
            self.reqs_status.pop(lookup_id, None)
            self.first_lookup_time.pop(lookup_id, None)
            getattr(self, "res_for_each_worker", {}).pop(lookup_id, None)
            getattr(self, "_legacy_worker_responses", {}).pop(lookup_id, None)
            self._forget_tier_response_state_locked(lookup_id)
            if self.tier_admission is not None:
                self.tier_admission.clear(lookup_id)
            self._tier_epoch.pop(lookup_id, None)
            self._publish_tier_metrics_locked()

    def forget_legacy_miss(self, lookup_id: str) -> None:
        """Forget a finished request's timeout result without dropping cleanup."""
        with self.lock:
            getattr(self, "_legacy_misses", set()).discard(lookup_id)

    def abandon_pending_legacy_lookup(self, lookup_id: str) -> bool:
        """Retain an existing pending lookup until its cleanup can be sent."""
        if self.tier_admission is not None:
            return False
        with self.lock:
            if (
                lookup_id not in self.reqs_status
                or self.reqs_status[lookup_id] is not None
            ):
                return False
            self.aborted_lookups.add(lookup_id)
            return True

    def drain_completed_legacy_aborts(self) -> None:
        """Send ready legacy cleanups on the caller's socket thread."""
        if self.tier_admission is None:
            self._cleanup_finished_aborted_lookups()

    def retire_completed_legacy_lookup(
        self, lookup_id: str, *, nonblocking: bool = False
    ) -> bool:
        """Retire a completed legacy lookup on the caller's socket thread."""
        if self.tier_admission is not None:
            return False
        with self.lock:
            if not hasattr(self, "_legacy_retiring"):
                self._legacy_retiring = set()
            result = self.reqs_status.get(lookup_id, -1)
            if result is None or result == -1 or lookup_id in self._legacy_retiring:
                return False
            self._legacy_retiring.add(lookup_id)
            ranks = getattr(self, "_legacy_partial_ranks", {}).get(lookup_id)
            pending = getattr(self, "_legacy_cleanup_remaining", None)
            if pending is None:
                pending = self._legacy_cleanup_remaining = {}
            remaining = pending.setdefault(
                lookup_id, set(range(self.world_size) if ranks is None else ranks)
            )
            targets = tuple(sorted(remaining))
        try:
            for rank in targets:
                self._send_cleanup_message(
                    lookup_id,
                    flags=zmq.NOBLOCK if nonblocking else 0,
                    ranks=(rank,),
                )
                with self.lock:
                    remaining.discard(rank)
        except Exception:
            logger.warning("Failed to send completed legacy cleanup", exc_info=True)
            with self.lock:
                self.aborted_lookups.add(lookup_id)
                self._legacy_retiring.discard(lookup_id)
            return False
        with self.lock:
            self.reqs_status.pop(lookup_id, None)
            self.first_lookup_time.pop(lookup_id, None)
            getattr(self, "res_for_each_worker", {}).pop(lookup_id, None)
            getattr(self, "_legacy_worker_responses", {}).pop(lookup_id, None)
            self.aborted_lookups.discard(lookup_id)
            self._legacy_retiring.discard(lookup_id)
            getattr(self, "_legacy_partial_ranks", {}).pop(lookup_id, None)
            getattr(self, "_legacy_cleanup_remaining", {}).pop(lookup_id, None)
        return True

    def retire_lookup(self, lookup_id: str) -> None:
        """Drop a lookup so another one can be offered. Does not mark a miss.

        The worker is told to release anything this attempt pinned. The
        generation bump makes a response from this attempt fail the epoch
        check.
        """
        if self.tier_admission is None:
            return
        with self.lock:
            epoch = int(self.tier_admission.generation(lookup_id))
            self.tier_admission.retire(lookup_id)
            self._tier_epoch.pop(lookup_id, None)
            self._forget_tier_response_state_locked(lookup_id)
            if epoch:
                self._record_tier_cleanup_locked(lookup_id, epoch)
            else:
                self._publish_tier_metrics_locked()
        if epoch:
            self._retry_tier_cleanups(force=True)

    def cancel_lookup(self, lookup_id: str) -> None:
        """Mark lookup as aborted. Cleanup will happen after task finishes.

        The split path also tells the worker immediately, so a GET that has
        not started is dropped instead of waiting for HBM admission.
        """
        if self.tier_admission is not None:
            # Miss releases the in-flight slot. The worker drops a GET that
            # has not started; a GET already running frees its buffers.
            with self.lock:
                epoch = int(self._tier_epoch.get(lookup_id, 0))
                if not epoch:
                    return
                self.tier_admission.mark_miss(lookup_id)
                self._tier_epoch.pop(lookup_id, None)
                self._forget_tier_response_state_locked(lookup_id)
                self._record_tier_cleanup_locked(lookup_id, epoch)
            self._retry_tier_cleanups(force=True)
            return
        with self.lock:
            if not getattr(self, "running", True):
                raise RuntimeError("Cannot cancel lookup after client has stopped")
            getattr(self, "_legacy_misses", set()).discard(lookup_id)
            self.aborted_lookups.add(lookup_id)
            pending = getattr(self, "_legacy_untracked_aborts", None)
            if pending is None:
                pending = self._legacy_untracked_aborts = OrderedDict()
            if lookup_id not in self.reqs_status:
                pending[lookup_id] = time.monotonic()
                pending.move_to_end(lookup_id)
            else:
                pending.pop(lookup_id, None)
            self._prune_untracked_legacy_aborts_locked(time.monotonic())

    def _cleanup_finished_aborted_lookups(self, *, nonblocking: bool = False) -> None:
        """Check for finished aborted lookups and send cleanup messages to workers."""
        # Reserve each completed id through the same path as prefix bypass,
        # so concurrent callers cannot send duplicate cleanups.
        with self.lock:
            self._prune_untracked_legacy_aborts_locked(time.monotonic())
            finished_lookups = [
                lookup_id
                for lookup_id in self.aborted_lookups
                if self.reqs_status.get(lookup_id) is not None
            ]
        for lookup_id in finished_lookups:
            self.retire_completed_legacy_lookup(lookup_id, nonblocking=nonblocking)

    def _send_cleanup_message(
        self,
        lookup_id: str,
        epoch: int = 0,
        *,
        flags: int = 0,
        ranks: Optional[tuple[int, ...]] = None,
    ) -> None:
        """Send cleanup message to workers to release memory objects."""
        msg = LookupCleanupMsg(lookup_id=lookup_id, epoch=int(epoch))
        msg_buf = msgspec.msgpack.encode(msg)

        for i in range(self.world_size) if ranks is None else ranks:
            self.push_sockets[i].send(msg_buf, flags=flags, copy=False)
        logger.debug("Sent cleanup message for lookup_id=%s", lookup_id)

    def supports_producer_reuse(self) -> bool:
        """Return True as LMCacheLookupClient supports producer kvcache reuse"""
        return True

    def close(self):
        if self.thread is threading.current_thread():
            raise RuntimeError("Cannot close async lookup client from its own thread")
        self._retry_tier_cleanups(force=True)
        if self.tier_admission is None:
            self._cleanup_finished_aborted_lookups(nonblocking=True)
        with self.lock:
            if self.tier_admission is None and (
                getattr(self, "_legacy_retiring", set())
                or getattr(self, "_legacy_cleanup_remaining", {})
                or any(key in self.reqs_status for key in self.aborted_lookups)
            ):
                raise RuntimeError("Cannot close with pending legacy cleanups")
            if getattr(self, "_tier_cleanup_pending", {}):
                # Keep the receive thread running so acknowledgements can arrive.
                raise RuntimeError("Cannot close with pending tier cleanups")
            self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.thread.is_alive():
            raise RuntimeError("Async lookup client thread did not stop")
        with self.lock:
            if getattr(self, "_tier_cleanup_pending", {}):
                raise RuntimeError("Cannot close with pending tier cleanups")
            self._tier_epoch.clear()
            self._tier_parts.clear()
            getattr(self, "_tier_completed", set()).clear()
            self._publish_tier_metrics_locked()
        dispatcher = getattr(self, "_push_dispatcher", None)
        if dispatcher is not None:
            dispatcher.close()
        else:
            for socket in self.push_sockets:
                socket.close(linger=0)
        self.pull_socket.close(linger=0)
        self.ctx.term()


class LMCacheAsyncLookupServer:
    """ZMQ-based async lookup server that handles lookup and prefetch
    requests using LMCacheEngine."""

    def __init__(
        self,
        lmcache_engine: LMCacheEngine,
        metadata: LMCacheMetadata,
    ):
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        kv_connector_extra_config = metadata.kv_connector_extra_config or {}
        rpc_port = kv_connector_extra_config.get("lmcache_rpc_port", 0)
        assert metadata.engine_id is not None, (
            "engine_id is required for RPC communication"
        )
        worker_socket_path = get_zmq_rpc_path_lmcache(
            metadata.engine_id, "lookup_worker", rpc_port, metadata.worker_id
        )
        scheduler_socket_path = get_zmq_rpc_path_lmcache(
            metadata.engine_id, "lookup_scheduler", rpc_port, 0
        )

        def connect_scheduler(path):
            socket = get_zmq_socket(self.ctx, path, "ipc", zmq.PUSH, "connect")
            try:
                socket.setsockopt(zmq.SNDTIMEO, 1000)
            except Exception:
                socket.close(linger=0)
                raise
            return socket

        self._response_dispatcher = PushDispatcher(
            [scheduler_socket_path], connect_scheduler
        )
        self.push_socket = PushSocketProxy(self._response_dispatcher, 0)
        self.worker_id = int(metadata.worker_id)
        self.pull_socket = get_zmq_socket(
            self.ctx,
            worker_socket_path,
            "ipc",
            zmq.PULL,  # type: ignore[attr-defined]
            "bind",
        )

        # Allow the receive thread to observe shutdown without closing its
        # socket from another thread while recv is blocked.
        self.pull_socket.setsockopt(zmq.RCVTIMEO, 100)
        self.lmcache_engine = lmcache_engine
        self.running = True

        logger.info(
            "lmcache lookup server start with"
            " scheduler socket path %s, "
            "worker socket path %s",
            scheduler_socket_path,
            worker_socket_path,
        )
        self.thread = threading.Thread(
            target=self.process_requests_from_scheduler,
            daemon=True,
            name="async-lookup-server-thread",
        )
        self.thread.start()

    def process_requests_from_scheduler(self):
        while self.running:
            try:
                msg_buf = self.pull_socket.recv(copy=False)
                # rely on msgspec to automatically discriminate
                # between LookupRequestMsg and LookupCleanupMsg
                msg = msgspec.msgpack.decode(
                    msg_buf,
                    type=Union[LookupRequestMsg, LookupCleanupMsg],
                )

                if isinstance(msg, LookupRequestMsg):
                    # Handle lookup request
                    self.lmcache_engine.async_lookup_and_prefetch(
                        lookup_id=msg.lookup_id,
                        hashes=msg.hashes,
                        offsets=msg.offsets,
                        pin=True,
                        request_configs=msg.request_configs,
                        epoch=int(getattr(msg, "epoch", 0)),
                        **(
                            {"chunk_lengths": msg.chunk_lengths}
                            if msg.chunk_lengths is not None
                            else {}
                        ),
                    )

                elif isinstance(msg, LookupCleanupMsg):
                    # Handle cleanup request - release memory objects for aborted lookup
                    epoch = int(getattr(msg, "epoch", 0))
                    accepted = self.lmcache_engine.cleanup_memory_objs(
                        msg.lookup_id, epoch=epoch
                    )
                    if epoch and accepted is not False:
                        ack = LookupCleanupAckMsg(msg.lookup_id, epoch, self.worker_id)
                        self.push_socket.send(msgspec.msgpack.encode(ack), copy=False)

                else:
                    logger.warning("Unknown message type: %s", type(msg))

            except zmq.Again:
                continue
            except Exception as e:
                logger.error("Error processing request from scheduler: %s", e)

    def send_response_to_scheduler(
        self,
        lookup_id: str,
        num_hit_tokens: int,
        kind: LookupResponseKind = "",
        epoch: int = 0,
    ):
        # Create structured response message. Empty kind is the legacy ACK.
        validate_response_kind(kind)
        msg = LookupResponseMsg(
            lookup_id=lookup_id,
            num_hit_tokens=num_hit_tokens,
            kind=kind,
            epoch=int(epoch),
            worker_id=getattr(self, "worker_id", None),
        )

        # Serialize message using msgspec
        msg_buf = msgspec.msgpack.encode(msg)
        self.push_socket.send(msg_buf, copy=False)

    def close(self):
        self.running = False
        if self.thread is threading.current_thread():
            raise RuntimeError("Cannot close async lookup server from its own thread")
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.thread.is_alive():
            raise RuntimeError("Async lookup server thread did not stop")
        dispatcher = getattr(self, "_response_dispatcher", None)
        if dispatcher is not None:
            dispatcher.close()
        else:
            self.push_socket.close(linger=0)  # type: ignore[arg-type]
        self.pull_socket.close(linger=0)  # type: ignore[arg-type]
        self.ctx.term()
