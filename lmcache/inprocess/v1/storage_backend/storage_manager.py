# SPDX-License-Identifier: Apache-2.0
# Standard
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Coroutine,
    Dict,
    Generator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)
import asyncio
import functools
import threading
import time

# Third Party
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.inprocess.observability import PrometheusLogger
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.config import (
    LMCacheEngineConfig,
    validate_repeat_retrieval_config,
)
from lmcache.inprocess.v1.event_manager import (
    LOADING_EPOCH_ATTR,
    PREFETCH_PIN_OWNERSHIP_ATTR,
    EventManager,
    EventStatus,
    EventType,
    PrefetchEntry,
    PrefetchReleaseQueue,
    prefetch_entry_owner,
)
from lmcache.inprocess.v1.metadata import LMCacheMetadata
from lmcache.inprocess.v1.storage_backend import CreateStorageBackends, is_cuda_worker
from lmcache.inprocess.v1.storage_backend.abstract_backend import (
    AllocationPurpose,
    AllocatorBackendInterface,
    StorageBackendInterface,
    validate_allocation_purpose,
)
from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.inprocess.v1.storage_backend.local_disk_backend import LocalDiskBackend
from lmcache.inprocess.v1.storage_backend.p2p_backend import P2PBackend
from lmcache.inprocess.v1.storage_backend.remote_backend import RemoteBackend
from lmcache.inprocess.v1.tier_pipeline import (
    TierLoad,
    TierRead,
    TierWorkerQueue,
    completion_kind,
)
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.utils import _lmcache_nvtx_annotate
from lmcache.v1.distributed.utils import start_loop_in_thread_with_exceptions
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObj,
)

if TYPE_CHECKING:
    # First Party
    from lmcache.inprocess.v1.cache_controller.worker import LMCacheWorker
    from lmcache.inprocess.v1.lookup_client.async_lookup_message import (
        LookupResponseKind,
    )
    from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
        LMCacheAsyncLookupServer,
    )

logger = init_logger(__name__)

_DEFAULT_CANCELLED_EPOCH_LIMIT = 8192
_DEFAULT_CANCELLED_EPOCH_TTL_SECONDS = 300


@dataclass
class _DeferredLookup:
    """Metadata and pin ownership awaiting transfer to the worker queue."""

    lookup_id: str
    epoch: int
    pin: bool
    keys_per_chunk: int
    cum_chunk_lengths_total: list[int]
    tier_expected_chunks: list[int]
    tiers: list[TierRead]
    pin_leases: dict[Any, list[Any]]
    retain_cpu_pin_leases: bool
    split_lookup: Any
    owned: bool
    hit_chunks: int = 0


class _DeferredPinRelease:
    """Retry one backend pin or one explicit lookup lease."""

    def __init__(self, backend, key, lease=None):
        self.backend = backend
        self.key = key
        self.lease = lease

    def release(self) -> None:
        if self.lease is not None:
            self.backend.release_lookup_pin_lease([self.lease])
            if getattr(self.lease, "active", False):
                raise RuntimeError("Deferred lookup pin lease is still active")
        else:
            self.backend.unpin(self.key)


def _locked_tier_state(method):
    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._tier_state_lock:
            try:
                return method(self, *args, **kwargs)
            finally:
                self._publish_tier_metrics_locked()

    return wrapped


def _tracked_prefetch_query(method):
    @functools.wraps(method)
    async def wrapped(self, *args, **kwargs):
        reserved = self.begin_prefetch_query() is True
        try:
            return await method(self, *args, **kwargs)
        except Exception:
            if kwargs.get("tier_pre_registered"):
                lookup_id = args[0] if args else kwargs["lookup_id"]
                try:
                    self._send_tier_ack(lookup_id, 0, "failed", kwargs.get("epoch", 0))
                except Exception:
                    logger.warning(
                        "Failed to report tier lookup failure", exc_info=True
                    )
            raise
        finally:
            if reserved:
                self.finish_prefetch_query()

    return wrapped


# Helper function to get the class name of the backend
def get_backend_cname(backend: StorageBackendInterface) -> str:
    return backend.__class__.__name__


# Helper function to allocate and copy memory objects between D and H
def allocate_and_copy_objects(
    allocator_backend: AllocatorBackendInterface,
    keys: Sequence[CacheEngineKey],
    src_memory_objs: list[MemoryObj],
    stream: Any,
) -> tuple[Sequence[CacheEngineKey], list[MemoryObj]]:
    """
    Allocate the memory objects and copy the data from src_memory_objs to
    the newly allocated memory objects

    Args:
        allocator_backend: the allocator backend to allocate the new memory
          objects
        keys: the cache engine keys corresponding to the memory objects
        src_memory_objs: the memory objects to copy from
        stream: the device-specific GPU stream to run the copy in
            (e.g., torch_dev.Stream on CUDA or XPU)

    Returns:
        - list of cache engine keys that corresponds to the memory objects
          that has been successfully allocated
        - list of the memory objects that has been successfully allocated
    """
    allocated_keys = []
    allocated_objects = []
    for key, src_memory_obj in zip(keys, src_memory_objs, strict=False):
        if allocator_backend.contains(key):
            continue
        memory_obj = allocator_backend.allocate(
            src_memory_obj.get_shape(),
            src_memory_obj.get_dtype(),
            fmt=src_memory_obj.meta.fmt,
            eviction=True,
            busy_loop=False,
        )

        if memory_obj is None:
            break

        if memory_obj.tensor is None:
            # This should not happen with current implementation,
            # but handle it defensively to avoid memory leak
            logger.warning(
                "Allocated MemoryObj has None tensor, this is unexpected. "
                "Releasing the memory object."
            )
            memory_obj.ref_count_down()
            break

        with torch_dev.stream(stream):
            memory_obj.tensor.copy_(src_memory_obj.tensor, non_blocking=True)
        allocated_keys.append(key)
        allocated_objects.append(memory_obj)

    if stream is not None:
        stream.synchronize()
    return allocated_keys, allocated_objects


class WeightedSemaphore:
    def __init__(self, chunk_budget: int):
        # it is physically impossible to have more fragmentation than 50%
        # when all of the chunks are of the same size (save_unfull_chunk=False)
        # so we can safely allocate half of the chunk budget for concurrent requests
        self._concurrent_budget_cap = chunk_budget // 2
        self._chunk_budget_cap = chunk_budget
        self._current_chunks = self._concurrent_budget_cap
        self._cond = asyncio.Condition()

    async def acquire(self, n: int = 1) -> None:
        if n > self._chunk_budget_cap:
            raise ValueError(
                f"Trying to acquire {n} chunks, "
                f"Cannot acquire more than {self._chunk_budget_cap} chunks"
                "Please set the max local cpu size to a larger value"
            )

        async with self._cond:
            logger.debug("WeightedSemaphore: Attempting to acquire %d chunks", n)
            if n <= self._concurrent_budget_cap:
                await self._cond.wait_for(lambda: self._current_chunks >= n)
                self._current_chunks -= n
            else:
                # Oversized case: require exclusive access
                await self._cond.wait_for(
                    lambda: self._current_chunks == self._concurrent_budget_cap
                )
                # Reserve everything
                self._current_chunks = 0
            logger.debug(
                "WeightedSemaphore: Acquired %d chunks, remaining chunks: %d",
                n,
                self._current_chunks,
            )

    async def release(self, n: int = 1) -> None:
        async with self._cond:
            if n <= self._concurrent_budget_cap:
                self._current_chunks += n
            else:
                self._current_chunks = self._concurrent_budget_cap
            self._cond.notify_all()


class AsyncMultiSerializer:
    """
    Prevent race conditions where multiple batched_get's cause the local CPU
    backend to allocate memory objects in parallel and get deadlocked.
    Make the assumption that the save_unfull_chunk is False so that we
    can assume that we can always use 50% of the given memory
    """

    def __init__(
        self,
        allocator_backend: AllocatorBackendInterface,
        loop: asyncio.AbstractEventLoop,
    ):
        self.chunk_budget = allocator_backend.calculate_chunk_budget()
        self._sem = WeightedSemaphore(self.chunk_budget)
        self.loop = loop

    async def run(
        self,
        coro_fn: Coroutine[Any, Any, Any],
        num_chunks: int,
    ) -> Any:
        await self._sem.acquire(num_chunks)
        try:
            return await coro_fn
        finally:
            await self._sem.release(num_chunks)


class AsyncSingleSerializer:
    """
    Prevent race conditions in a naive way by forcing each request that
    is passed through to be serialized
    """

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        # lazy init in run
        self.lock: Optional[asyncio.Lock] = None

    async def run(self, coro_fn: Coroutine[Any, Any, Any], *args, **kwargs) -> Any:
        # we need to lazily initialize the lock to
        # place it on the calling event loop
        if self.lock is None:
            self.lock = asyncio.Lock()
        async with self.lock:  # type: ignore
            return await coro_fn


AsyncSerializer = Union[AsyncSingleSerializer, AsyncMultiSerializer]


# TODO: extend this class to implement caching policies and eviction policies
class StorageManager:
    """
    The StorageManager is responsible for managing the storage backends.
    """

    def __init__(
        self,
        config: LMCacheEngineConfig,
        metadata: LMCacheMetadata,
        event_manager: EventManager,
        lmcache_worker: Optional["LMCacheWorker"] = None,
        async_lookup_server: Optional["LMCacheAsyncLookupServer"] = None,
    ):
        self.config = config
        self._repeat_retrieval_enabled = validate_repeat_retrieval_config(config)
        extra = config.extra_config or {}
        self._cancelled_epoch_limit = extra.get(
            "tier_cancelled_epoch_limit", _DEFAULT_CANCELLED_EPOCH_LIMIT
        )
        self._cancelled_epoch_ttl_seconds = extra.get(
            "tier_cancelled_epoch_ttl_seconds", _DEFAULT_CANCELLED_EPOCH_TTL_SECONDS
        )
        for name, value in (
            ("tier_cancelled_epoch_limit", self._cancelled_epoch_limit),
            ("tier_cancelled_epoch_ttl_seconds", self._cancelled_epoch_ttl_seconds),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.metadata = metadata
        self.loop = asyncio.new_event_loop()

        self.thread = threading.Thread(
            target=start_loop_in_thread_with_exceptions,
            args=(self.loop,),
            name="storage-manager-event-loop",
            daemon=True,
        )
        self.thread.start()

        self.storage_backends: OrderedDict[str, StorageBackendInterface] = OrderedDict()
        self.manager_lock = threading.Lock()
        self._close_lock = threading.RLock()
        self._closed_backends = {}
        self._prefetch_lifecycle_lock = threading.Lock()
        self._prefetch_inflight = 0
        self._prefetch_closing = False
        self.lmcache_worker = lmcache_worker

        # Use the unified create path so that init and
        # dynamic creation share the same logic.
        self.create_backends()

        # the backend used for actual storage
        self.non_allocator_backends = self.get_non_allocator_backends()

        self.enable_pd = config.enable_pd

        self.allocator_backend = None
        if metadata.role != "scheduler":
            self.allocator_backend = self._get_allocator_backend(config)

        self.local_cpu_backend = self.storage_backends.get("LocalCPUBackend", None)

        self.instance_id = config.lmcache_instance_id
        self.worker_id = metadata.worker_id

        self.event_manager = event_manager
        queue = getattr(self.local_cpu_backend, "prefetch_release_queue", None)
        self._prefetch_release_queue = (
            queue if isinstance(queue, PrefetchReleaseQueue) else PrefetchReleaseQueue()
        )

        self.async_lookup_server: Optional["LMCacheAsyncLookupServer"] = (
            async_lookup_server
        )
        self.async_serializer: Optional[AsyncSerializer] = None
        self.tier_queue = TierWorkerQueue()
        # lookup_id -> epoch of the attempt that was cancelled.
        self._tier_state_lock = threading.RLock()
        self._tier_abort: dict[str, int] = {}
        self._tier_cancelled: dict[str, set[int]] = {}
        self._tier_unmatched_cancellations: OrderedDict[tuple[str, int], float] = (
            OrderedDict()
        )
        self._tier_open: set[str] = set()
        self._tier_epoch_inflight: dict[str, int] = {}
        self._tier_active_epochs: dict[str, set[int]] = {}
        self._tier_drain_task: Optional[asyncio.Task] = None
        self._tier_drain_again = False
        # An empty drain records the smallest waiting prefix here. A later
        # allocate schedules another pass only when this many bytes are still
        # free after that allocate returns.
        self._tier_release_hold = 0
        self._tier_release_lock = threading.Lock()

        # The GPU stream for internal copies during put
        if is_cuda_worker(metadata):
            self.internal_copy_stream = torch_dev.Stream()
        else:
            self.internal_copy_stream = None

        # freeze mode: only use local_cpu backend for retrieval
        self._freeze = False
        self._freeze_lock = threading.RLock()

        # Backend bypass mode: skip specific backends during health check failures
        self._bypassed_backends: set[str] = set()
        self._bypass_lock = threading.RLock()

        if not self.enable_pd and self.config.enable_async_loading:
            assert self.allocator_backend is not None
            self.async_serializer = AsyncSingleSerializer(self.loop)

        self._setup_metrics()

    def _setup_metrics(self) -> None:
        prometheus_logger = PrometheusLogger.GetOrCreate(
            self.metadata,
            config=self.config,
        )

        metric_map = {
            "storage_events_ongoing_count": EventStatus.ONGOING,
            "storage_events_done_count": EventStatus.DONE,
            "storage_events_not_found_count": EventStatus.NOT_FOUND,
        }

        for metric_name, status in metric_map.items():
            metric = getattr(prometheus_logger, metric_name)
            metric.set_function(
                lambda s=status: self.event_manager.get_events_count_by_status(
                    EventType.LOADING, s
                )
            )

        queue = getattr(self, "_prefetch_release_queue", None)
        if queue is not None:
            queue.bind_metric(prometheus_logger.prefetch_release_pending_count)

        self._tier_metrics = {
            state: getattr(prometheus_logger, f"tier_{state}_count")
            for state in (
                "cancelled_epochs",
                "open_lookups",
                "inflight_lookups",
                "aborts",
            )
        }
        with self._tier_state_lock:
            self._publish_tier_metrics_locked()

    def _publish_tier_metrics_locked(self) -> None:
        # Gauge callbacks are ignored by Prometheus' multiprocess collector.
        # Publish actual values to the per-process shared metric files instead.
        metrics = getattr(self, "_tier_metrics", None)
        if metrics is None:
            return
        counts = {
            "cancelled_epochs": sum(len(v) for v in self._tier_cancelled.values()),
            "open_lookups": len(self._tier_open),
            "inflight_lookups": len(self._tier_epoch_inflight),
            "aborts": len(self._tier_abort),
        }
        try:
            for name, value in counts.items():
                metrics[name].set(value)
        except Exception:
            logger.warning("Failed to publish tier state metrics", exc_info=True)

    def _get_allocator_backend(
        self, config: LMCacheEngineConfig
    ) -> AllocatorBackendInterface:
        if self.enable_pd:
            allocator_backend = self.storage_backends["PDBackend"]
        elif "MaruBackend" in self.storage_backends:
            if "LocalCPUBackend" in self.storage_backends:
                allocator_backend = self.storage_backends["LocalCPUBackend"]
            else:
                allocator_backend = self.storage_backends["MaruBackend"]
        else:
            allocator_backend = self.storage_backends["LocalCPUBackend"]
        assert isinstance(allocator_backend, AllocatorBackendInterface)
        return allocator_backend

    @_lmcache_nvtx_annotate
    def allocate(
        self,
        shapes: Union[torch.Size, list[torch.Size]],
        dtypes: Union[torch.dtype, list[torch.dtype]],
        fmt: MemoryFormat = MemoryFormat.KV_2LTD,
        eviction=True,
        busy_loop=True,
        purpose: AllocationPurpose = "store",
    ) -> Optional[MemoryObj]:
        """
        Allocate memory object with memory allocator.
        Use LRU evictor if eviction is enabled.

        ``purpose`` is ``store`` for D2H and ``preload`` for a disk read.
        A backend with one allocator ignores it.
        """
        # TODO (Jiayi): We might need to pre-allocate and management
        # disk in a similar way as CPU.
        validate_allocation_purpose(purpose)
        assert self.allocator_backend is not None
        memory_obj = self.allocator_backend.allocate(
            shapes,
            dtypes,
            fmt,
            eviction=eviction,
            busy_loop=busy_loop,
            purpose=purpose,
        )
        self.notify_host_memory_returned()
        return memory_obj

    @_lmcache_nvtx_annotate
    def batched_allocate(
        self,
        shapes: Union[torch.Size, list[torch.Size]],
        dtypes: Union[torch.dtype, list[torch.dtype]],
        batch_size: int,
        fmt: MemoryFormat = MemoryFormat.KV_2LTD,
        eviction=True,
        busy_loop=True,
        purpose: AllocationPurpose = "store",
    ) -> Optional[list[MemoryObj]]:
        """
        Batched allocate memory object with memory allocator.
        Use LRU evictor if eviction is enabled.

        ``purpose`` is ``store`` for D2H and ``preload`` for a disk read.
        """
        # TODO (Jiayi): We might need to pre-allocate and management
        # disk in a similar way as CPU.
        validate_allocation_purpose(purpose)
        if self.allocator_backend is None:
            raise RuntimeError("Allocator backend not available for scheduler role")
        memory_objs = self.allocator_backend.batched_allocate(
            shapes,
            dtypes,
            batch_size,
            fmt,
            eviction=eviction,
            busy_loop=busy_loop,
            purpose=purpose,
        )
        self.notify_host_memory_returned()
        return memory_objs

    def put(
        self,
        key: CacheEngineKey,
        memory_obj: MemoryObj,
        location: Optional[str] = None,
    ) -> None:
        """
        Non-blocking function to put the memory object into the storages.
        Do not store if the same object is being stored (handled here by
        storage manager) or has been stored (handled by storage backend).
        """
        raise RuntimeError(
            "StorageManager.put is deprecated and should not be called anymore"
        )

    def batched_put(
        self,
        keys: Sequence[CacheEngineKey],
        memory_objs: List[MemoryObj],
        transfer_spec=None,
        location: Optional[str] = None,
    ) -> None:
        """
        Non-blocking function to batched put the memory objects into the
        storage backends.
        Do not store if the same object is being stored (handled here by
        storage manager) or has been stored (handled by storage backend).
        """
        # The dictionary from backend cname to objects and keys
        obj_dict: dict[
            str,
            tuple[Sequence[CacheEngineKey], list[MemoryObj]],
        ] = {}
        if self.allocator_backend is None:
            # For scheduler role, no allocator backend available
            raise RuntimeError("Batched put not available for scheduler role")
        obj_dict[get_backend_cname(self.allocator_backend)] = (
            keys,
            memory_objs,
        )

        try:
            for backend_name, backend in self.storage_backends.items():
                if location and backend_name != location:
                    continue
                # Skip bypassed backends
                with self._bypass_lock:
                    if backend_name in self._bypassed_backends:
                        continue

                allocator_backend = backend.get_allocator_backend()
                cname = get_backend_cname(allocator_backend)
                if cname not in obj_dict:
                    new_keys, new_objs = allocate_and_copy_objects(
                        allocator_backend, keys, memory_objs, self.internal_copy_stream
                    )
                    obj_dict[cname] = (new_keys, new_objs)

                # NOTE: the handling of exists_in_put_tasks
                # is done in the backend
                ks, objs = obj_dict[cname]
                backend.batched_submit_put_task(ks, objs, transfer_spec=transfer_spec)
        finally:
            # Release the references this call owns even if a backend raised.
            for cname, (ks, objs) in obj_dict.items():
                for memory_obj in objs:
                    memory_obj.ref_count_down()

    def get(
        self,
        key: CacheEngineKey,
        location: Optional[str] = None,
    ) -> Optional[MemoryObj]:
        """
        Blocking function to get the memory object from the storages.
        """

        # Search all backends for blocking get
        for backend_name, backend in self.get_active_storage_backends(location):
            # TODO(Jiayi): need to make sure all memory_objs returned
            # are allocated by the allocator backend.
            memory_obj = backend.get_blocking(key)
            if memory_obj:
                if (
                    backend_name not in ["LocalCPUBackend", "PDBackend", "MaruBackend"]
                    and "LocalCPUBackend" in self.storage_backends
                ):
                    local_cpu_backend = self.storage_backends["LocalCPUBackend"]
                    assert isinstance(local_cpu_backend, LocalCPUBackend)
                    local_cpu_backend.submit_put_task(key, memory_obj)
                return memory_obj

        return None

    def get_non_blocking(
        self,
        key: CacheEngineKey,
        location: Optional[str] = None,
    ) -> Optional[Future]:
        """
        Non-blocking function to get the memory object from the storages.
        """
        # TODO (Jiayi): incorporate prefetching here

        # Search all backends for non-blocking get
        for backend_name, backend in self.get_active_storage_backends(location):
            # NOTE(Jiayi): bypass the allocator for now
            task = backend.get_non_blocking(key)
            if task:
                # TODO (Jiayi): add write-back logic here
                return task
        return None

    def batched_get(
        self,
        keys: List[CacheEngineKey],
        location: Optional[str] = None,
    ) -> List[Optional[MemoryObj]]:
        """
        Blocking function to get the memory objects from the storages.
        """
        # TODO (ApostaC): remove the nested optional here
        for backend_name, storage_backend in self.get_active_storage_backends(location):
            memory_objs = storage_backend.batched_get_blocking(keys)
            if memory_objs:
                # Align with single-key `get()` logic:
                # auto-write remote data to local CPU cache
                if (
                    backend_name not in ["LocalCPUBackend", "PDBackend", "MaruBackend"]
                    and "LocalCPUBackend" in self.storage_backends
                    and None not in memory_objs
                ):
                    logger.debug(
                        "Storing %s objects from %s to LocalCPUBackend",
                        len(keys),
                        backend_name,
                    )
                    local_cpu_backend = self.storage_backends["LocalCPUBackend"]
                    assert isinstance(local_cpu_backend, LocalCPUBackend)
                    # Type cast: Safe (we verified no Nones above)
                    # `batched_submit_put_task` expects list[MemoryObj]
                    # TODO (lisiG9): Refactor this write-back logic into caching
                    #  policy module
                    memory_objs_no_none = cast(List[MemoryObj], memory_objs)
                    local_cpu_backend.batched_submit_put_task(keys, memory_objs_no_none)
                return memory_objs
        return [None] * len(keys)

    def layerwise_batched_get(
        self,
        keys: List[List[CacheEngineKey]],
        location: Optional[str] = None,
    ) -> Generator[Future, None, None]:
        """
        Non-blocking function to get the memory objects into the storages
        in a layerwise manner.
        Do not store if the same object is being stored (handled here by
        storage manager) or has been stored (handled by storage backend).

        :param List[List[CacheEngineKey]] keys: The keys to get. The first
            dimension corresponds to the number of layers, and the second
            dimension corresponds to the number of chunks.

        :return: A generator that yields a future for each layer.
        """
        if location is None:
            location = "LocalCPUBackend"
        for keys_multi_chunk in keys:
            # Retrieve all chunks for one layer
            backend = self.storage_backends[location]
            # TODO(Jiayi): need to make async loading and layerwise compatible
            coro = backend.batched_get_non_blocking("fake_lookup_id", keys_multi_chunk)
            task = asyncio.run_coroutine_threadsafe(coro, self.loop)
            # CPU and remote GETs transfer references, not lookup pins.
            task.lmcache_pin_owner = not isinstance(
                backend, (LocalCPUBackend, RemoteBackend)
            )
            yield task

    def prefetch_single_done_callback(
        self,
        future: asyncio.Future,
        keys: list[CacheEngineKey],
        backend_name: str,
    ) -> None:
        """
        Callback function when a single prefetch task
        (i.e., prefetching from a single backend) is done.
        """
        # TODO(Jiayi): support write-back policy here
        pass

    def prefetch_all_done_callback(
        self,
        task: asyncio.Future,
        lookup_id: str,
        cum_chunk_lengths_total: list[int],
        tier_expected_chunks: list[int],
        keys_per_chunk: int = 1,
        epoch: int = 0,
    ) -> None:
        """
        Callback function when all prefetch tasks
        (i.e., prefetching from all backends for the entire request) are done.

        :param int keys_per_chunk: Number of storage keys per logical chunk
            (``num_layers`` for layerwise mode, ``1`` otherwise). Used to
            convert each tier's per-key result count back to chunk units.
        """
        assert self.async_lookup_server is not None
        try:
            res = task.result()
        except (Exception, asyncio.CancelledError):
            logger.exception("Prefetch failed for lookup id %s", lookup_id)
            with self._tier_state_lock:
                if not self.event_manager.is_ongoing_future(
                    EventType.LOADING, lookup_id, task
                ):
                    return
                self.tier_queue.finish(lookup_id)
                self.event_manager.publish_or_take_abandoned(
                    EventType.LOADING, lookup_id, task, force_take=True
                )
            if self._split_metadata_lookup_enabled():
                kind = "preloaded" if task.cancelled() else "failed"
                self._send_tier_ack(lookup_id, 0, kind, epoch)
                return
            self.async_lookup_server.send_response_to_scheduler(
                lookup_id, 0, epoch=epoch
            )
            return

        # Calculate total retrieved chunks across all tiers based on actual results
        # from batched_get_non_blocking, not the batched_async_contains results.
        # This handles the case where chunks may be evicted between contains check
        # and actual retrieval.
        #
        # Example: chunk_size=256, 7 chunks total (1792 tokens) across 3 tiers
        #   cum_chunk_lengths_total = [0, 256, 512, 768, 1024, 1280, 1536, 1792]
        #   tier_expected_chunks = [3, 2, 2]  # Tier 0: 3, Tier 1: 2, Tier 2: 2
        #
        #   Chunks:
        #   [0 1 2 3 4 5 6]
        #   |-----|          <--- stored in Tier0, tier_expected_chunks[0]==3
        #         |---|      <--- stored in Tier1, tier_expected_chunks[1]==2
        #             |---|  <--- stored in Tier2, tier_expected_chunks[2]==2
        #
        # Case 1: All chunks retrieved successfully
        #   [0 1 2 3 4 5 6]
        #   |-----|          <--- Tier0: retrieved 3 chunks (obj0, obj1, obj2)
        #         |---|      <--- Tier1: retrieved 2 chunks (obj3, obj4)
        #             |---|  <--- Tier2: retrieved 2 chunks (obj5, obj6)
        #   res = [[obj0, obj1, obj2], [obj3, obj4], [obj5, obj6]]
        #   total_retrieved_chunks = 7
        #   retrieved_length = cum_chunk_lengths_total[7] = 1792
        #
        # Case 2: Tier 1 only got 1 chunk (eviction), Tier 2 got all 2 chunks
        #   [0 1 2 3 4 5 6]
        #   |-----|          <--- Tier0: retrieved 3 chunks (obj0, obj1, obj2)
        #         |-|X|      <--- Tier1: retrieved 1 chunk (obj3), missing obj4
        #             |---|  <--- Tier2: retrieved 2 chunks (obj5, obj6) - IGNORED
        #   res = [[obj0, obj1, obj2], [obj3], [obj5, obj6]]
        #   total_retrieved_chunks = 4 (stop at tier 1, tier 2 chunks ignored)
        #   retrieved_length = cum_chunk_lengths_total[4] = 1024
        #   Note: Even though tier 2 successfully retrieved 2 chunks, they are
        #   not counted because tier 1 has a gap, breaking prefix continuity.
        #
        # Case 3: Tier 0 only got 2 chunks (eviction), other tiers got all
        #   [0 1 2 3 4 5 6]
        #   |---|X|          <--- Tier0: retrieved 2 chunks (obj0, obj1), missing obj2
        #         |---|      <--- Tier1: retrieved 2 chunks (obj3, obj4) - IGNORED
        #             |---|  <--- Tier2: retrieved 2 chunks (obj5, obj6) - IGNORED
        #   res = [[obj0, obj1], [obj3, obj4], [obj5, obj6]]
        #   total_retrieved_chunks = 2 (stop at tier 0, all subsequent ignored)
        #   retrieved_length = cum_chunk_lengths_total[2] = 512
        total_retrieved_chunks = 0
        for tier_idx, tier_result in enumerate(res):
            # `tier_result` is a list of (key, mem_obj) pairs, one per
            # storage key. With layerwise on, each logical chunk maps to
            # keys_per_chunk per-layer keys, so divide to get chunk count.
            # We round down so a partially-retrieved chunk (e.g., one
            # layer evicted) is treated as a miss.
            actual_chunks = len(tier_result) // keys_per_chunk
            expected_chunks = tier_expected_chunks[tier_idx]
            total_retrieved_chunks += actual_chunks

            # Release the tail rounded off by actual_chunks; else staging buffer leaks.
            tail_start = actual_chunks * keys_per_chunk
            self._release_prefetch_result([tier_result[tail_start:]], task)
            del tier_result[tail_start:]

            # If a tier retrieved fewer chunks than expected, we stop counting
            # because subsequent chunks are not contiguous
            if actual_chunks < expected_chunks:
                # Release all chunks in subsequent tiers since they won't be used
                for subsequent_tier in res[tier_idx + 1 :]:
                    self._release_prefetch_result([subsequent_tier], task)
                    subsequent_tier.clear()
                break

        with self._tier_state_lock:
            stale = not self.event_manager.is_ongoing_future(
                EventType.LOADING, lookup_id, task
            )
            if not stale:
                self.tier_queue.finish(lookup_id)
                aborted = self._consume_tier_abort(lookup_id, epoch)
                owned = self.event_manager.publish_or_take_abandoned(
                    EventType.LOADING, lookup_id, task, force_take=aborted
                )
            else:
                owned = True
        if owned:
            self._release_prefetch_result(res, task)
            if stale:
                return
            if self._split_metadata_lookup_enabled():
                self._send_tier_ack(lookup_id, 0, "preloaded", epoch)
            else:
                self.async_lookup_server.send_response_to_scheduler(
                    lookup_id, 0, epoch=epoch
                )
            return

        retrieved_length = cum_chunk_lengths_total[total_retrieved_chunks]
        logger.info(
            "Responding to scheduler for lookup id %s with retrieved length %s",
            lookup_id,
            retrieved_length,
        )
        kind = completion_kind(self._split_metadata_lookup_enabled())
        if kind:
            self.async_lookup_server.send_response_to_scheduler(
                lookup_id, retrieved_length, kind, epoch
            )
            self._schedule_tier_drain()
        else:
            self.async_lookup_server.send_response_to_scheduler(
                lookup_id, retrieved_length, epoch=epoch
            )

    def _register_prefetch_event(
        self, lookup_id, future, repeat_lookup=None, epoch=0, legacy_reservation=None
    ):
        with self._tier_state_lock:
            if legacy_reservation is not None:
                accepted = self.event_manager.register_reserved(
                    EventType.LOADING, lookup_id, legacy_reservation, future
                )
                displaced = None
            elif repeat_lookup is None:
                accepted, displaced = self.event_manager.add_event(
                    EventType.LOADING, lookup_id, future
                )
            else:
                leases, token = repeat_lookup
                accepted, displaced = leases.register_lookup_event(
                    self.event_manager, lookup_id, epoch, token, future
                )
        if displaced is not None:
            try:
                self._release_prefetch_result(displaced.result(), displaced)
            except Exception:
                logger.warning("Failed to release replaced prefetch", exc_info=True)
        return accepted

    def _aggregate_prefetch(self, loading_tasks, loading_task_keys):
        """Keep ownership of every started read until its result is consumed."""

        async def gather_with_keys():
            results = await asyncio.shield(
                asyncio.gather(*loading_tasks, return_exceptions=True)
            )
            tiers = []
            for task, keys, result in zip(
                loading_tasks, loading_task_keys, results, strict=True
            ):
                if isinstance(result, BaseException):
                    logger.warning("Prefetch tier failed: %r", result)
                    tiers.append([])
                else:
                    owners = getattr(task, "lmcache_pin_owners", None)
                    if owners is None:
                        tiers.append(list(zip(keys, result, strict=False)))
                    else:
                        tiers.append(
                            [
                                PrefetchEntry(key, obj, owner)
                                for key, obj, owner in zip(
                                    keys, result, owners, strict=False
                                )
                            ]
                        )
            return tiers

        coroutine = gather_with_keys()
        try:
            aggregate = asyncio.create_task(coroutine)
        except BaseException:
            coroutine.close()
            raise

        def reclaim_if_failed(future):
            if not future.cancelled() and future.exception() is None:
                return

            def reclaim(done, keys, retained):
                try:
                    try:
                        result = done.result()
                    except (Exception, asyncio.CancelledError):
                        return
                    if result is not None:
                        owners = getattr(done, "lmcache_pin_owners", None)
                        pairs = (
                            list(zip(keys, result, strict=False))
                            if owners is None
                            else [
                                PrefetchEntry(key, obj, owner)
                                for key, obj, owner in zip(
                                    keys, result, owners, strict=False
                                )
                            ]
                        )
                        self._release_prefetch_result([pairs], future)
                finally:
                    if retained:
                        self.finish_prefetch_query()

            for task, keys in zip(loading_tasks, loading_task_keys, strict=True):
                retained = self.retain_prefetch_continuation() is True
                try:
                    task.add_done_callback(
                        functools.partial(reclaim, keys=keys, retained=retained)
                    )
                except BaseException:
                    if retained:
                        self.finish_prefetch_query()
                    raise

        aggregate.add_done_callback(reclaim_if_failed)
        return aggregate

    def _schedule_prefetch_get(
        self,
        backend,
        lookup_id,
        backend_keys,
        transfer_spec,
        num_chunks,
        lookup_lease=None,
    ):
        if self.async_serializer is None:
            if lookup_lease is not None:
                backend.release_lookup_pin_lease(lookup_lease)
            raise RuntimeError("Async serializer is not initialized")
        try:
            source = backend.batched_get_non_blocking(
                lookup_id, backend_keys, transfer_spec
            )
        except BaseException:
            if lookup_lease is not None:
                backend.release_lookup_pin_lease(lookup_lease)
            raise
        started = False

        async def run_get():
            nonlocal started
            started = True
            return await source

        wrapped = run_get()
        serialized = None
        try:
            serialized = self.async_serializer.run(wrapped, num_chunks)
            task = asyncio.create_task(serialized)
        except BaseException:
            wrapped.close()
            source.close()
            if serialized is not None and serialized is not wrapped:
                close = getattr(serialized, "close", None)
                if callable(close):
                    close()
            if lookup_lease is not None:
                backend.release_lookup_pin_lease(lookup_lease)
            raise

        def release_if_unstarted(_future):
            if not started:
                wrapped.close()
                source.close()
                if lookup_lease is not None:
                    backend.release_lookup_pin_lease(lookup_lease)

        task.add_done_callback(release_if_unstarted)
        return task

    @_tracked_prefetch_query
    async def async_lookup_and_prefetch(
        self,
        lookup_id: str,
        keys: list[CacheEngineKey],
        cum_chunk_lengths: list[int],
        search_range: Optional[list[str]] = None,
        pin: bool = False,
        keys_per_chunk: int = 1,
        epoch: int = 0,
        repeat_lookup=None,
        retain_cpu_pin_leases: bool = False,
        split_lookup=None,
        legacy_reservation=None,
        tier_pre_registered: bool = False,
        chunk_lengths: Optional[list[int]] = None,
    ) -> None:
        """
        Perform asynchronous lookup and prefetching across all storage backends.

        :param str lookup_id: The unique id (e.g., request id) for the request.
        :param list[CacheEngineKey] keys: The keys to lookup and prefetch.
        :param list[int] cum_chunk_lengths: The cumulative token lengths of the chunks.
            This is a list where cum_chunk_lengths[i] represents the total number of
            tokens from chunk 0 to chunk i-1 (inclusive).
            Example: If chunk_size=256 and we have 3 chunks:
                - chunk 0: 256 tokens (tokens 0-255)
                - chunk 1: 256 tokens (tokens 256-511)
                - chunk 2: 128 tokens (tokens 512-639)
            Then cum_chunk_lengths = [0, 256, 512, 640]
            Note: len(cum_chunk_lengths) = (len(keys) // keys_per_chunk) + 1
        :param Optional[list[int]] chunk_lengths: Actual token counts for each
            logical chunk, excluding separators between blending segments.
        :param Optional[list[str]] search_range: The range of storage backends
        to search in. Should be a subset of ["LocalCPUBackend",
        "LocalDiskBackend"] for now. If None, search in all backends.
        :param bool pin: Whether to pin the keys.
        :param int keys_per_chunk: Number of storage keys per logical chunk.
            For non-layerwise mode this is 1 (one key per chunk). For
            layerwise mode the caller passes num_layers, since each chunk
            is stored as num_layers per-layer keys (LayerCacheEngineKey).
            All chunk-level accounting below is derived from
            num_hit_keys // keys_per_chunk so that hit counts and
            cum_chunk_lengths indexing stay in chunk units even though the
            backend operates on per-layer keys.
        """

        # NOTE(Jiayi): Currently, the retrieval pattern is always
        # prefix-based. That is, we retrieve 0-t1 tokens from backend 1
        # and retrieve t1-t2 tokens from backend 2, etc. The assumption
        # here is that the suffix chunks are more likely to be evicted
        # than the prefix chunks.
        # TODO(Jiayi): We need to change/optimize this for non-prefix
        # based retrieval patterns or cases where middle chunks are missing.

        # NOTE(Jiayi): We can tolerate the last tier to have fewer loaded
        # chunks than its lookup result indicated. This is especially helpful
        # for P2PBackend.

        # All chunk-level accounting (num_total_chunks, num_total_hit_chunks,
        # tier_expected_chunks, cum_chunk_lengths indexing) is in *chunk*
        # units, while raw key indexing into `keys` is in *key* units.
        # When keys_per_chunk == 1 these are identical; when layerwise is
        # on, each chunk corresponds to num_layers keys.
        try:
            if keys_per_chunk < 1:
                raise ValueError(f"keys_per_chunk must be >= 1, got {keys_per_chunk}")
            if len(keys) % keys_per_chunk != 0:
                raise ValueError(
                    f"len(keys)={len(keys)} is not a multiple of "
                    f"keys_per_chunk={keys_per_chunk}"
                )
            if chunk_lengths is not None and (
                len(chunk_lengths) != len(keys) // keys_per_chunk
                or any(
                    isinstance(length, bool)
                    or not isinstance(length, int)
                    or length <= 0
                    for length in chunk_lengths
                )
            ):
                raise ValueError(
                    "chunk_lengths must contain a positive length per chunk"
                )
        except BaseException:
            if tier_pre_registered:
                self.rollback_tier_lookup_start(lookup_id, int(epoch))
            raise
        num_total_chunks = len(keys) // keys_per_chunk
        num_total_hit_chunks = 0
        # cum_chunk_lengths_total: A copy of the original cumulative chunk lengths
        # for all chunks. This is preserved to calculate the final token count
        # based on the actual retrieved chunks.
        # Example: If chunk_size=256 and we have 3 chunks with total 640 tokens:
        #     cum_chunk_lengths_total = [0, 256, 512, 640]
        # If we retrieve 2 chunks, the retrieved token count is:
        #     cum_chunk_lengths_total[2] = 512 tokens
        cum_chunk_lengths_total = cum_chunk_lengths[:]
        remaining_chunk_lengths = (
            chunk_lengths[:] if chunk_lengths is not None else None
        )
        loading_tasks = []
        tier_expected_chunks = []
        # we also keep track of the keys for each tier and each chunk
        loading_task_keys: list[list[CacheEngineKey]] = []
        cpu_pin_ownership: dict[CacheEngineKey, Any] = {}
        split = self._split_metadata_lookup_enabled()
        if split:
            with self._tier_state_lock:
                if self._consume_cancelled_epoch(lookup_id, epoch):
                    # Cleanup arrived before this attempt was marked open.
                    return
                self._track_tier_lookup(lookup_id, epoch)
        deferred_tiers: list[TierRead] = []
        lookup_pin_leases: dict[Any, list[Any]] = {}
        deferred = _DeferredLookup(
            lookup_id=lookup_id,
            epoch=epoch,
            pin=pin,
            keys_per_chunk=keys_per_chunk,
            cum_chunk_lengths_total=cum_chunk_lengths_total,
            tier_expected_chunks=tier_expected_chunks,
            tiers=deferred_tiers,
            pin_leases=lookup_pin_leases,
            retain_cpu_pin_leases=retain_cpu_pin_leases,
            split_lookup=split_lookup,
            owned=split,
        )
        all_done = None
        continuation = False
        completion_installed = False
        try:
            if split and self._abort_matches(lookup_id, epoch):
                self._consume_tier_abort(lookup_id, epoch)
                return
            if split:
                with self._tier_state_lock:
                    if self.tier_queue.is_reading(lookup_id):
                        self._send_tier_ack(lookup_id, 0, "lookup", epoch)
                        return
            defer = self._split_metadata_lookup_enabled()
            for backend_name, backend in self.get_active_storage_backends(
                search_range=search_range
            ):
                lookup_lease = None
                try:
                    if isinstance(backend, P2PBackend) or (
                        pin and isinstance(backend, (LocalCPUBackend, LocalDiskBackend))
                    ):
                        (
                            num_hit_keys_raw,
                            lookup_lease,
                        ) = await backend.batched_async_contains_with_pin_lease(
                            lookup_id, keys
                        )
                    else:
                        num_hit_keys_raw = await backend.batched_async_contains(
                            lookup_id, keys, pin
                        )
                except Exception:
                    if split:
                        raise
                    logger.warning(
                        "Prefetch lookup failed for %s", backend_name, exc_info=True
                    )
                    break
                # Round down to a whole-chunk boundary. If a backend has only
                # some of a chunk's per-layer keys (e.g., partial eviction),
                # we treat the chunk as a miss to keep the chunk-level
                # invariant required by the prefix-match retrieval pattern.
                num_hit_chunks = num_hit_keys_raw // keys_per_chunk
                num_hit_keys = num_hit_chunks * keys_per_chunk

                # `pin=True` pins every matching key inside batched_async_contains.
                # The rounded-off tail (keys[num_hit_keys:num_hit_keys_raw]) is
                # dropped from backend_keys and never retrieved, so release those
                # pins here to avoid leaking refcount budget.
                if pin and num_hit_keys < num_hit_keys_raw:
                    if lookup_lease is not None:
                        backend.release_lookup_pin_lease(lookup_lease[num_hit_keys:])
                        lookup_lease = lookup_lease[:num_hit_keys]
                    else:
                        for k in keys[num_hit_keys:num_hit_keys_raw]:
                            backend.unpin(k)

                if num_hit_chunks == 0:
                    if lookup_lease is not None:
                        backend.release_lookup_pin_lease(lookup_lease)
                    continue

                num_total_hit_chunks += num_hit_chunks
                tier_expected_chunks.append(num_hit_chunks)

                backend_keys = keys[:num_hit_keys]
                retain_current_cpu_pins = (
                    repeat_lookup is not None
                    and isinstance(backend, LocalCPUBackend)
                    and lookup_lease is not None
                )
                if isinstance(backend, LocalCPUBackend):
                    if retain_current_cpu_pins:
                        cpu_pin_ownership.update((key, True) for key in backend_keys)
                    else:
                        cpu_pin_ownership.update((key, pin) for key in backend_keys)

                if defer:
                    if lookup_lease is not None:
                        lookup_pin_leases[backend] = lookup_lease
                    deferred_tiers.append(
                        TierRead(
                            backend=backend,
                            keys=backend_keys,
                            num_chunks=num_hit_chunks,
                            cum_chunk_lengths=list(
                                cum_chunk_lengths[: num_hit_chunks + 1]
                            ),
                            chunk_lengths=(
                                remaining_chunk_lengths[:num_hit_chunks]
                                if remaining_chunk_lengths is not None
                                else None
                            ),
                        )
                    )
                    cum_chunk_lengths = cum_chunk_lengths[num_hit_chunks:]
                    if remaining_chunk_lengths is not None:
                        remaining_chunk_lengths = remaining_chunk_lengths[
                            num_hit_chunks:
                        ]
                    if num_total_hit_chunks == num_total_chunks:
                        break
                    keys = keys[num_hit_keys:]
                    continue

                # num_hit_chunks is only used for the multi serializer
                transfer_spec = {
                    "cum_chunk_lengths": cum_chunk_lengths[: num_hit_chunks + 1],
                    "keys_per_chunk": keys_per_chunk,
                }
                if remaining_chunk_lengths is not None:
                    transfer_spec["chunk_lengths"] = remaining_chunk_lengths[
                        :num_hit_chunks
                    ]
                if lookup_lease is not None:
                    transfer_spec["lookup_pin_lease"] = lookup_lease
                    if retain_current_cpu_pins:
                        transfer_spec["retain_lookup_pin_lease"] = True
                loading_task = self._schedule_prefetch_get(
                    backend,
                    lookup_id,
                    backend_keys,
                    transfer_spec,
                    num_hit_chunks,
                    lookup_lease,
                )
                if retain_current_cpu_pins:
                    loading_task.lmcache_pin_owners = lookup_lease
                elif isinstance(backend, RemoteBackend):
                    loading_task.lmcache_pin_owners = [False] * len(backend_keys)
                loading_task.add_done_callback(
                    functools.partial(
                        self.prefetch_single_done_callback,
                        keys=keys,
                        backend_name=backend_name,
                    )
                )

                loading_tasks.append(loading_task)
                loading_task_keys.append(backend_keys)

                cum_chunk_lengths = cum_chunk_lengths[num_hit_chunks:]
                if remaining_chunk_lengths is not None:
                    remaining_chunk_lengths = remaining_chunk_lengths[num_hit_chunks:]

                if num_total_hit_chunks == num_total_chunks:
                    break
                keys = keys[num_hit_keys:]

            if defer:
                deferred.hit_chunks = num_total_hit_chunks
                self._enqueue_deferred_lookup(deferred)
                return

            # If no chunks were hit across all backends, respond immediately and return.
            if num_total_hit_chunks == 0:
                if self.async_lookup_server is not None:
                    self.async_lookup_server.send_response_to_scheduler(
                        lookup_id, 0, epoch=epoch
                    )
                return

            # gather_with_keys() here make a pair of (key, memory_obj) for each chunk
            # in each tier. The all_done result's layout is like following and
            # will be processed in _async_process_tokens_internal()
            # Tier 0:
            #  Tuple(loading_task_keys[0][0] : MemoryObj0)
            #  Tuple(loading_task_keys[0][1] : MemoryObj1)
            # Tier 1:
            #  Tuple(loading_task_keys[1][0] : MemoryObj2)
            #  Tuple(loading_task_keys[1][1] : MemoryObj3)
            all_done = self._aggregate_prefetch(loading_tasks, loading_task_keys)
            continuation = self.retain_prefetch_continuation() is True
            setattr(all_done, LOADING_EPOCH_ATTR, int(epoch))
            setattr(all_done, PREFETCH_PIN_OWNERSHIP_ATTR, cpu_pin_ownership)
            # Register the event before adding the callback to avoid race conditions
            self._register_prefetch_event(
                lookup_id,
                all_done,
                repeat_lookup=repeat_lookup,
                epoch=epoch,
                legacy_reservation=legacy_reservation,
            )

            all_done.add_done_callback(
                functools.partial(
                    self._complete_legacy_prefetch,
                    lookup_id=lookup_id,
                    cum_chunk_lengths_total=cum_chunk_lengths_total,
                    tier_expected_chunks=tier_expected_chunks,
                    keys_per_chunk=keys_per_chunk,
                    epoch=epoch,
                    repeat_lookup=repeat_lookup,
                    continuation=continuation,
                )
            )
            completion_installed = True
        except BaseException:
            if split:
                if deferred.owned:
                    self._unpin_deferred(
                        deferred_tiers, lookup_pin_leases, release_pins=pin
                    )
                with self._tier_state_lock:
                    self._consume_cancelled_epoch(lookup_id, epoch)
                    self._consume_tier_abort(lookup_id, epoch)
            else:
                self._cleanup_started_prefetch(
                    loading_tasks, loading_task_keys, cpu_pin_ownership
                )
            if continuation and not completion_installed and all_done is not None:
                all_done.add_done_callback(lambda _: self.finish_prefetch_query())
            raise
        finally:
            if split:
                with self._tier_state_lock:
                    active = self._tier_active_epochs.get(lookup_id)
                    if active is not None:
                        active.discard(epoch)
                    if self._tier_epoch_inflight.get(lookup_id) == epoch:
                        self._tier_open.discard(lookup_id)
                    if not active:
                        self._tier_active_epochs.pop(lookup_id, None)
                        self._tier_epoch_inflight.pop(lookup_id, None)
                        self._tier_open.discard(lookup_id)
                    self._publish_tier_metrics_locked()

    def _complete_legacy_prefetch(
        self,
        future: asyncio.Future,
        *,
        lookup_id: str,
        cum_chunk_lengths_total: list[int],
        tier_expected_chunks: list[int],
        keys_per_chunk: int,
        epoch: int,
        repeat_lookup: Any,
        continuation: bool,
    ) -> None:
        """Publish a legacy GET result and release its background activity."""

        def complete(current: asyncio.Future) -> None:
            self.prefetch_all_done_callback(
                current,
                lookup_id,
                cum_chunk_lengths_total,
                tier_expected_chunks,
                keys_per_chunk=keys_per_chunk,
                epoch=epoch,
            )

        try:
            if repeat_lookup is None:
                complete(future)
            else:
                leases, token = repeat_lookup
                # Preserve the tier-state -> lease -> event lock order.
                with self._tier_state_lock:
                    leases.complete_lookup_event(
                        self.event_manager, lookup_id, epoch, token, future, complete
                    )
        finally:
            if continuation:
                self.finish_prefetch_query()

    def _cleanup_started_prefetch(
        self,
        loading_tasks: list[asyncio.Future],
        loading_task_keys: list[list[CacheEngineKey]],
        cpu_pin_ownership: dict[CacheEngineKey, Any],
    ) -> None:
        """Release results from legacy GETs started before a later failure."""

        def release_unclaimed(
            done: asyncio.Future, tier_keys: list, retained: bool
        ) -> None:
            try:
                try:
                    objects = done.result()
                except (Exception, asyncio.CancelledError):
                    return
                if objects is None:
                    return
                entries = [
                    PrefetchEntry(key, obj, cpu_pin_ownership.get(key, True))
                    for key, obj in zip(tier_keys, objects, strict=False)
                    if obj is not None
                ]
                self._release_prefetch_result([entries])
            finally:
                if retained:
                    self.finish_prefetch_query()

        for tier_keys, task in zip(loading_task_keys, loading_tasks, strict=True):
            retained = self.retain_prefetch_continuation() is True
            try:
                task.add_done_callback(
                    functools.partial(
                        release_unclaimed,
                        tier_keys=tier_keys,
                        retained=retained,
                    )
                )
            except BaseException:
                if retained:
                    self.finish_prefetch_query()
                raise

    def _enqueue_deferred_lookup(self, deferred: _DeferredLookup) -> None:
        """Transfer lookup pins to the queue or release them on cancellation."""
        with self._tier_state_lock:
            if deferred.split_lookup is not None and deferred.split_lookup[
                0
            ].lookup_cancelled(deferred.split_lookup[1]):
                self._unpin_deferred(
                    deferred.tiers, deferred.pin_leases, release_pins=deferred.pin
                )
                deferred.owned = False
                return
            if self._tier_epoch_inflight.get(deferred.lookup_id) != deferred.epoch:
                self._unpin_deferred(
                    deferred.tiers, deferred.pin_leases, release_pins=deferred.pin
                )
                deferred.owned = False
                self._consume_cancelled_epoch(deferred.lookup_id, deferred.epoch)
                self._consume_tier_abort(deferred.lookup_id, deferred.epoch)
                return
            if self._consume_cancelled_epoch(deferred.lookup_id, deferred.epoch):
                self._unpin_deferred(
                    deferred.tiers, deferred.pin_leases, release_pins=deferred.pin
                )
                deferred.owned = False
                return
            if self._abort_matches(deferred.lookup_id, deferred.epoch):
                self._unpin_deferred(
                    deferred.tiers, deferred.pin_leases, release_pins=deferred.pin
                )
                deferred.owned = False
                self._consume_tier_abort(deferred.lookup_id, deferred.epoch)
                return
            hit_tokens = (
                deferred.cum_chunk_lengths_total[deferred.hit_chunks]
                if deferred.hit_chunks
                else 0
            )
            if hit_tokens <= 0:
                self._send_tier_ack(deferred.lookup_id, 0, "lookup", deferred.epoch)
                self.tier_queue.note_lookup(deferred.lookup_id, 0, None)
                return
            slot_budget = 0
            chunk_size = getattr(self.config, "chunk_size", None)
            for tier in deferred.tiers:
                # CPU hits already occupy their buffers; only reads
                # from other tiers need fresh staging allocations.
                if isinstance(tier.backend, LocalCPUBackend):
                    continue
                if (
                    tier.chunk_lengths is not None
                    and isinstance(chunk_size, int)
                    and not isinstance(chunk_size, bool)
                    and chunk_size > 0
                ):
                    slots = sum(
                        (length + chunk_size - 1) // chunk_size
                        for length in tier.chunk_lengths
                    )
                else:
                    slots = tier.num_chunks
                slot_budget += deferred.keys_per_chunk * slots
            load = TierLoad(
                num_chunks=deferred.hit_chunks,
                tiers=deferred.tiers,
                cum_chunk_lengths_total=deferred.cum_chunk_lengths_total,
                tier_expected_chunks=list(deferred.tier_expected_chunks),
                keys_per_chunk=deferred.keys_per_chunk,
                epoch=deferred.epoch,
                owns_lookup_pins=deferred.pin,
                lookup_pin_leases=deferred.pin_leases,
                retain_cpu_pin_leases=deferred.retain_cpu_pin_leases,
                shutdown_leases=deferred.split_lookup[0]
                if deferred.split_lookup
                else None,
                required_slots=slot_budget,
            )
            accepted, replaced = self.tier_queue.note_lookup(
                deferred.lookup_id, hit_tokens, load
            )
            if accepted:
                deferred.owned = False
            if replaced is not None:
                self._unpin_tier_load(replaced)
            if not accepted:
                self._unpin_deferred(
                    deferred.tiers, deferred.pin_leases, release_pins=deferred.pin
                )
                deferred.owned = False
                self._send_tier_ack(deferred.lookup_id, 0, "lookup", deferred.epoch)
                return
            self._send_tier_ack(
                deferred.lookup_id, hit_tokens, "lookup", deferred.epoch
            )
        self._schedule_tier_drain()
        return

    def _split_metadata_lookup_enabled(self) -> bool:
        cfg = getattr(self, "config", None)
        if cfg is None:
            return False
        return bool(getattr(cfg, "split_metadata_lookup", False)) and bool(
            getattr(cfg, "enable_async_loading", False)
        )

    def _send_tier_ack(
        self,
        lookup_id: str,
        num_hit_tokens: int,
        kind: "LookupResponseKind",
        epoch: int = 0,
    ) -> None:
        if self.async_lookup_server is None:
            return
        logger.info(
            "Responding to scheduler for lookup id %s with %s tokens kind=%s",
            lookup_id,
            num_hit_tokens,
            kind,
        )
        self.async_lookup_server.send_response_to_scheduler(
            lookup_id, num_hit_tokens, kind, int(epoch)
        )

    def _preload_allocatable_bytes(self) -> Optional[int]:
        """Bytes a disk GET can still pin, counted in whole chunks.

        Split pools read the preload allocator. The store pool's free bytes
        do not admit a read. A hole smaller than one chunk counts as zero.
        ``None`` means the free list could not be read; the drain then treats
        the prefix as fitting.
        """
        backend = self.local_cpu_backend
        if not isinstance(backend, LocalCPUBackend):
            return None
        aligned = self._aligned_chunk_bytes()
        if aligned is None:
            return None
        reader = getattr(backend, "host_allocatable_bytes", None)
        if not callable(reader):
            return None
        try:
            value = reader(aligned)
        except Exception:
            logger.warning("Failed to read preload allocatable bytes", exc_info=True)
            return None
        if value is None:
            return None
        return int(value)

    def _aligned_chunk_bytes(self) -> Optional[int]:
        """Aligned bytes of one chunk. None when the size is not known."""
        backend = self.local_cpu_backend
        if not isinstance(backend, LocalCPUBackend):
            return None
        try:
            aligned = backend.aligned_preload_slot_bytes()
        except Exception:
            logger.warning("Failed to determine preload chunk alignment", exc_info=True)
            return None
        if aligned is None or aligned <= 0:
            return None
        return int(aligned)

    def notify_host_memory_returned(self) -> None:
        """Schedule waiting prefetches when returned host memory permits.

        This notification checks net available space; scheduling is asynchronous
        and does not guarantee that a queued prefetch will start immediately.
        Eviction returns a chunk and the same store allocates it again before
        this runs. Gross bytes passed through ``free`` are not free space. A
        new lookup and a finished GET call ``_schedule_tier_drain`` directly:
        a new hit can be smaller than the prefix that failed the last empty
        pass.
        """
        if not self._split_metadata_lookup_enabled():
            return
        with self._tier_release_lock:
            hold = int(getattr(self, "_tier_release_hold", 0))
        if hold <= 0:
            return
        free = self._preload_allocatable_bytes()
        if free is None or free < hold:
            return
        self._schedule_tier_drain()

    def _schedule_tier_drain(self) -> None:
        if not self._split_metadata_lookup_enabled():
            return
        if not self.tier_queue.has_waiting():
            return
        loop = self.loop
        if loop is None or not loop.is_running():
            return

        try:
            retained = self.begin_prefetch_query() is True
        except RuntimeError:
            return

        def _kick() -> None:
            try:
                task = self._tier_drain_task
                if task is not None and not task.done():
                    self._tier_drain_again = True
                    if retained:
                        self.finish_prefetch_query()
                    return
                self._tier_drain_again = False
                coroutine = self._tier_drain_once()
                try:
                    self._tier_drain_task = loop.create_task(coroutine)
                except BaseException:
                    coroutine.close()
                    raise
                if retained:
                    self._tier_drain_task.add_done_callback(
                        lambda _: self.finish_prefetch_query()
                    )
            except BaseException:
                if retained:
                    self.finish_prefetch_query()
                logger.warning("Failed to start tier queue drain", exc_info=True)

        try:
            loop.call_soon_threadsafe(_kick)
        except RuntimeError:
            if retained:
                self.finish_prefetch_query()
            logger.warning("Failed to schedule tier queue drain", exc_info=True)
            return

    async def _tier_drain_once(self) -> None:
        """Start a GET for every queued hit that fits. Leave the ones that do not.

        One pass reads the free bytes and the chunk size once. The predicate
        only compares those integers, so the queue lock is not held across
        another allocator query. A pass that starts nothing records the
        smallest waiting prefix and returns. If that pass ends with at least
        that many bytes still free, it walks once more. A later allocate or a
        finished H2D walks the queue only when that many bytes are still free.
        """
        retried_for_net_free = False
        while True:
            aligned = self._aligned_chunk_bytes()
            free = self._preload_allocatable_bytes() if aligned is not None else None
            reserved = 0
            started = False
            while True:
                budget = reserved

                def fits(
                    load: TierLoad,
                    reserved_bytes: int = budget,
                    chunk_bytes: Optional[int] = aligned,
                    free_now: Optional[int] = free,
                ) -> bool:
                    slots = load.allocation_slots()
                    if chunk_bytes is None or free_now is None or slots <= 0:
                        return True
                    return free_now - reserved_bytes >= chunk_bytes * slots

                with self._tier_state_lock:
                    item = self.tier_queue.take_next_fitting(fits)
                    if item is None:
                        break
                    lookup_id, load = item
                    if self._abort_matches(lookup_id, load.epoch):
                        self._consume_tier_abort(lookup_id, load.epoch)
                        self.tier_queue.finish(lookup_id)
                        self._unpin_tier_load(load)
                        continue
                    if aligned is not None:
                        reserved += aligned * load.allocation_slots()
                    self._send_tier_ack(lookup_id, 0, "reading", load.epoch)
                    self._launch_tier_get(lookup_id, load)
                    started = True
            if started:
                with self._tier_release_lock:
                    self._tier_release_hold = 0
                if not self._tier_drain_again:
                    return
                self._tier_drain_again = False
                continue
            slots = self.tier_queue.smallest_waiting_slots()
            hold = 0
            if aligned is not None and slots is not None and slots > 0:
                hold = aligned * slots
            free_now = self._preload_allocatable_bytes() if hold > 0 else None
            if (
                not retried_for_net_free
                and hold > 0
                and free_now is not None
                and free_now >= hold
            ):
                retried_for_net_free = True
                self._tier_drain_again = False
                continue
            with self._tier_release_lock:
                self._tier_release_hold = hold
            self._tier_drain_again = False
            return

    def _launch_tier_get(self, lookup_id: str, load: TierLoad) -> None:
        if self._abort_matches(lookup_id, load.epoch):
            self._consume_tier_abort(lookup_id, load.epoch)
            self.tier_queue.finish(lookup_id)
            self._unpin_tier_load(load)
            return
        tracker = load.shutdown_leases
        if tracker is not None and not tracker.begin_background():
            self.tier_queue.finish(lookup_id)
            self._unpin_tier_load(load)
            return
        retained = self.retain_prefetch_continuation() is True
        loading_tasks = []
        loading_task_keys: list[list[CacheEngineKey]] = []
        try:
            for tier in load.tiers:
                loading_task_keys.append(tier.keys)
                lookup_lease = load.lookup_pin_leases.get(tier.backend)
                transfer_spec = {
                    "cum_chunk_lengths": tier.cum_chunk_lengths,
                    "keys_per_chunk": load.keys_per_chunk,
                }
                if tier.chunk_lengths is not None:
                    transfer_spec["chunk_lengths"] = tier.chunk_lengths
                if lookup_lease is not None:
                    transfer_spec["lookup_pin_lease"] = lookup_lease
                    if load.retain_cpu_pin_leases and isinstance(
                        tier.backend, LocalCPUBackend
                    ):
                        transfer_spec["retain_lookup_pin_lease"] = True
                loading_task = self._schedule_prefetch_get(
                    tier.backend,
                    lookup_id,
                    tier.keys,
                    transfer_spec,
                    tier.num_chunks,
                    lookup_lease,
                )
                if transfer_spec.get("retain_lookup_pin_lease"):
                    loading_task.lmcache_pin_owners = lookup_lease
                elif isinstance(tier.backend, RemoteBackend):
                    loading_task.lmcache_pin_owners = [False] * len(tier.keys)
                loading_tasks.append(loading_task)
            all_done = self._aggregate_prefetch(loading_tasks, loading_task_keys)
        except BaseException as error:

            def reclaim_started(done, tier):
                try:
                    result = done.result()
                except (Exception, asyncio.CancelledError):
                    return
                if result is None:
                    return
                if (
                    isinstance(tier.backend, LocalCPUBackend)
                    and load.retain_cpu_pin_leases
                ):
                    self._release_prefetch_result(
                        [
                            [
                                PrefetchEntry(
                                    tier.keys[index]
                                    if index < len(tier.keys)
                                    else None,
                                    obj,
                                    False,
                                )
                                for index, obj in enumerate(result)
                            ]
                        ]
                    )
                else:
                    owners = getattr(done, "lmcache_pin_owners", None)
                    entries = (
                        list(zip(tier.keys, result, strict=False))
                        if owners is None
                        else [
                            PrefetchEntry(key, obj, owner)
                            for key, obj, owner in zip(
                                tier.keys, result, owners, strict=False
                            )
                        ]
                    )
                    self._release_prefetch_result([entries])

            try:
                for tier, task in zip(load.tiers, loading_tasks, strict=False):
                    task.add_done_callback(
                        functools.partial(reclaim_started, tier=tier)
                    )
                    task.cancel()
                self.tier_queue.finish(lookup_id)
                self._unpin_tier_load(load)
                if self._split_metadata_lookup_enabled():
                    kind = (
                        "preloaded"
                        if isinstance(error, asyncio.CancelledError)
                        else "failed"
                    )
                    try:
                        self._send_tier_ack(lookup_id, 0, kind, load.epoch)
                    except Exception:
                        logger.warning(
                            "Failed to report tier prefetch start failure",
                            exc_info=True,
                        )
            finally:
                if loading_tasks and (tracker is not None or retained):
                    group = asyncio.gather(*loading_tasks, return_exceptions=True)

                    def finish_failed(_):
                        if retained:
                            self.finish_prefetch_query()
                        if tracker is not None:
                            tracker.finish_background()

                    group.add_done_callback(finish_failed)
                else:
                    if retained:
                        self.finish_prefetch_query()
                    if tracker is not None:
                        tracker.finish_background()
            raise

        setattr(all_done, LOADING_EPOCH_ATTR, int(load.epoch))
        setattr(
            all_done,
            PREFETCH_PIN_OWNERSHIP_ATTR,
            {
                key: (
                    load.lookup_pin_leases[tier.backend][index]
                    if (
                        load.retain_cpu_pin_leases
                        and tier.backend in load.lookup_pin_leases
                    )
                    else load.owns_lookup_pins
                )
                for tier in load.tiers
                if isinstance(tier.backend, LocalCPUBackend)
                for index, key in enumerate(tier.keys)
            },
        )

        def finish_tier(future):
            try:
                self.prefetch_all_done_callback(
                    future,
                    lookup_id,
                    load.cum_chunk_lengths_total,
                    load.tier_expected_chunks,
                    keys_per_chunk=load.keys_per_chunk,
                    epoch=load.epoch,
                )
            finally:
                if retained:
                    self.finish_prefetch_query()
                if tracker is not None:
                    tracker.finish_background()

        all_done.add_done_callback(finish_tier)
        try:
            self._register_prefetch_event(lookup_id, all_done)
        except BaseException:
            self.event_manager.abandon_if_ongoing(
                EventType.LOADING, lookup_id, all_done
            )
            self.tier_queue.finish(lookup_id)
            raise

    @_locked_tier_state
    def release_waiting_tier_loads_for_close(self) -> None:
        """Release verifiable queued pin leases before storage closes."""
        for lookup_id, load in self.tier_queue.waiting_jobs():
            if load.owns_lookup_pins:
                for tier in load.tiers:
                    leases = load.lookup_pin_leases.get(tier.backend)
                    if leases is None:
                        raise RuntimeError("Cannot verify queued tier pin ownership")
                    tier.backend.release_lookup_pin_lease(leases)
                    if any(lease.active for lease in leases):
                        raise RuntimeError("Cannot release queued tier pins")
            self.tier_queue.drop_if_waiting(lookup_id)

    @_locked_tier_state
    def note_tier_lookup_started(self, lookup_id: str, epoch: int = 0) -> bool:
        """Record that a lookup is open before its coroutine is scheduled.

        The worker handles the later cancel message on the same thread, so the
        id is visible to ``abort_tier_load`` even if contains has not returned.
        """
        if not self._split_metadata_lookup_enabled():
            return False
        epoch = int(epoch)
        if self._cancelled_epoch(lookup_id, epoch):
            return False
        if epoch in self._tier_active_epochs.get(lookup_id, set()):
            return False
        self._track_tier_lookup(lookup_id, epoch)
        return True

    @_locked_tier_state
    def rollback_tier_lookup_start(self, lookup_id: str, epoch: int) -> None:
        """Undo an attempt that could not be scheduled, preserving other epochs."""
        epoch = int(epoch)
        active = self._tier_active_epochs.get(lookup_id)
        if not active or epoch not in active:
            return
        active.discard(epoch)
        if self._tier_abort.get(lookup_id) == epoch:
            self._tier_abort.pop(lookup_id, None)
        if not active:
            self._tier_active_epochs.pop(lookup_id, None)
            self._tier_epoch_inflight.pop(lookup_id, None)
            self._tier_open.discard(lookup_id)
        elif self._tier_epoch_inflight.get(lookup_id) == epoch:
            # Keep the failed newer epoch as a fence until older attempts
            # finish; promoting an older one could publish a stale result.
            self._tier_open.discard(lookup_id)

    @_locked_tier_state
    def abort_tier_load(
        self, lookup_id: str, epoch: int = 0, *, exact_epoch: bool = False
    ) -> bool:
        """Cancel a tier lookup or queued GET, deferring cleanup of active reads.

        A nonzero epoch targets only that attempt. Zero targets the current
        attempt unless ``exact_epoch`` is true, in which case it targets only
        the unversioned attempt. Return True when the cancellation is handled
        without caller cleanup; False leaves completed
        prefetch cleanup to the caller.
        """
        queue = getattr(self, "tier_queue", None)
        if queue is None:
            return False
        if int(epoch) != 0 or exact_epoch:
            return self._abort_one_epoch(lookup_id, int(epoch))
        job = queue.drop_if_waiting(lookup_id)
        if job is not None:
            self._unpin_tier_load(job)
            self._tier_abort.pop(lookup_id, None)
            return True
        if queue.is_reading(lookup_id):
            reading = queue.reading_epoch(lookup_id)
            self._tier_abort[lookup_id] = (
                int(self._tier_epoch_inflight.get(lookup_id, 0))
                if reading is None
                else reading
            )
            return False
        if lookup_id in self._tier_open:
            self._tier_abort[lookup_id] = int(
                self._tier_epoch_inflight.get(lookup_id, 0)
            )
            return True
        self._tier_abort.pop(lookup_id, None)
        return False

    def _abort_one_epoch(self, lookup_id: str, epoch: int) -> bool:
        queue = self.tier_queue
        waiting_epoch = getattr(queue, "waiting_epoch", None)
        if callable(waiting_epoch):
            waiting = waiting_epoch(lookup_id)
            if waiting is not None:
                if int(waiting) != epoch:
                    if epoch in self._tier_active_epochs.get(lookup_id, set()):
                        self._remember_cancelled_epoch(lookup_id, epoch)
                    return True
                job = queue.drop_if_waiting(lookup_id)
                if job is not None:
                    self._unpin_tier_load(job)
                    self._tier_abort.pop(lookup_id, None)
                    return True
        if queue.is_reading(lookup_id):
            reading = queue.reading_epoch(lookup_id)
            if reading is not None and int(reading) != epoch:
                if epoch in self._tier_active_epochs.get(lookup_id, set()):
                    self._remember_cancelled_epoch(lookup_id, epoch)
                return True
            self._tier_abort[lookup_id] = epoch if reading is None else int(reading)
            return False
        if lookup_id in self._tier_open:
            inflight = int(self._tier_epoch_inflight.get(lookup_id, 0))
            if inflight != epoch:
                return True
            self._tier_abort[lookup_id] = epoch
            return True
        # This attempt has not started. Remember it so the late request does
        # not pin. False still lets the caller release a finished prefetch.
        self._remember_cancelled_epoch(lookup_id, epoch)
        return False

    def _prune_unmatched_cancellations(self, now: float) -> None:
        order = getattr(self, "_tier_unmatched_cancellations", None)
        if order is None:
            order = self._tier_unmatched_cancellations = OrderedDict()
        ttl = getattr(
            self, "_cancelled_epoch_ttl_seconds", _DEFAULT_CANCELLED_EPOCH_TTL_SECONDS
        )
        limit = getattr(self, "_cancelled_epoch_limit", _DEFAULT_CANCELLED_EPOCH_LIMIT)
        removed = 0
        while order:
            (lookup_id, epoch), recorded = next(iter(order.items()))
            if now - recorded < ttl and len(order) <= limit:
                break
            order.popitem(last=False)
            bucket = self._tier_cancelled.get(lookup_id)
            if bucket is not None:
                bucket.discard(epoch)
                if not bucket:
                    self._tier_cancelled.pop(lookup_id, None)
            removed += 1
        if removed:
            logger.warning(
                "Dropped %d expired or excess unmatched tier cancellations", removed
            )

    @_locked_tier_state
    def _remember_cancelled_epoch(self, lookup_id: str, epoch: int) -> None:
        cancelled = getattr(self, "_tier_cancelled", None)
        if not isinstance(cancelled, dict):
            cancelled = self._tier_cancelled = {}
        epoch = int(epoch)
        cancelled.setdefault(lookup_id, set()).add(epoch)
        order = getattr(self, "_tier_unmatched_cancellations", None)
        if order is None:
            order = self._tier_unmatched_cancellations = OrderedDict()
        key = (lookup_id, epoch)
        active = getattr(self, "_tier_active_epochs", {}).get(lookup_id, set())
        if epoch in active:
            order.pop(key, None)
        else:
            order[key] = time.monotonic()
            order.move_to_end(key)
        self._prune_unmatched_cancellations(time.monotonic())

    @_locked_tier_state
    def _cancelled_epoch(self, lookup_id: str, epoch: int) -> bool:
        self._prune_unmatched_cancellations(time.monotonic())
        bucket = getattr(self, "_tier_cancelled", {}).get(lookup_id)
        return bool(bucket) and int(epoch) in bucket

    @_locked_tier_state
    def _consume_cancelled_epoch(self, lookup_id: str, epoch: int) -> bool:
        if not self._cancelled_epoch(lookup_id, epoch):
            return False
        epoch = int(epoch)
        bucket = self._tier_cancelled[lookup_id]
        bucket.discard(epoch)
        if not bucket:
            self._tier_cancelled.pop(lookup_id, None)
        self._tier_unmatched_cancellations.pop((lookup_id, epoch), None)
        return True

    @_locked_tier_state
    def tier_state_counts(self) -> dict[str, int]:
        """Return worker lookup state sizes after pruning expired cancellations."""
        self._prune_unmatched_cancellations(time.monotonic())
        return {
            "cancelled_epochs": sum(len(v) for v in self._tier_cancelled.values()),
            "open_lookups": len(self._tier_open),
            "inflight_lookups": len(self._tier_epoch_inflight),
            "aborts": len(self._tier_abort),
        }

    @_locked_tier_state
    def _track_tier_lookup(self, lookup_id: str, epoch: int) -> None:
        if lookup_id not in self._tier_open:
            stale = self._tier_abort.get(lookup_id)
            reading = None
            queue = getattr(self, "tier_queue", None)
            if queue is not None:
                reading_epoch = getattr(queue, "reading_epoch", None)
                if callable(reading_epoch):
                    reading = reading_epoch(lookup_id)
            if stale is not None and stale != epoch and stale != reading:
                self._tier_abort.pop(lookup_id, None)
        self._tier_active_epochs.setdefault(lookup_id, set()).add(epoch)
        current = self._tier_epoch_inflight.get(lookup_id)
        if current is None or epoch >= current:
            self._tier_epoch_inflight[lookup_id] = epoch
            self._tier_open.add(lookup_id)

    @_locked_tier_state
    def _abort_matches(self, lookup_id: str, epoch: int) -> bool:
        aborted = getattr(self, "_tier_abort", None)
        if not aborted or lookup_id not in aborted:
            return False
        if isinstance(aborted, dict):
            return aborted.get(lookup_id) == int(epoch)
        return True

    @_locked_tier_state
    def _consume_tier_abort(self, lookup_id: str, epoch: int) -> bool:
        if not self._abort_matches(lookup_id, epoch):
            return False
        aborted = self._tier_abort
        if isinstance(aborted, dict):
            aborted.pop(lookup_id, None)
        else:
            aborted.discard(lookup_id)
        return True

    def _unpin_deferred(
        self, tiers: list[TierRead], lookup_pin_leases=None, *, release_pins=True
    ) -> None:
        entries = []
        for tier in tiers:
            leases = (lookup_pin_leases or {}).get(tier.backend)
            if leases is not None:
                for index, lease in enumerate(leases):
                    key = tier.keys[index] if index < len(tier.keys) else None
                    owner = _DeferredPinRelease(tier.backend, key, lease)
                    entries.append((key, None, owner))
                continue
            if not release_pins or not callable(getattr(tier.backend, "unpin", None)):
                continue
            for key in tier.keys:
                entries.append((key, None, _DeferredPinRelease(tier.backend, key)))
        if entries:
            queue = getattr(self, "_prefetch_release_queue", None)
            if queue is None:
                queue = self._prefetch_release_queue = PrefetchReleaseQueue()
            queue.add(entries, release_references=False)

    def _unpin_tier_load(self, load: TierLoad) -> None:
        self._unpin_deferred(
            load.tiers, load.lookup_pin_leases, release_pins=load.owns_lookup_pins
        )

    def _release_prefetch_result(
        self, res: Any, future: Optional[asyncio.Future] = None
    ) -> None:
        self.release_prefetch_result(res, future)

    def release_prefetch_result(
        self, res: Any, future: Optional[asyncio.Future] = None
    ) -> None:
        """Release completed prefetches, retaining failed ownership for retry."""
        entries = [
            (entry[0], entry[1], prefetch_entry_owner(future, entry))
            for tier in res
            for entry in tier
        ]
        queue = getattr(self, "_prefetch_release_queue", None)
        if queue is None:
            # Supports test managers created without __init__.
            queue = self._prefetch_release_queue = PrefetchReleaseQueue()
        queue.add(entries)

    def retry_prefetch_releases(self) -> bool:
        queue = getattr(self, "_prefetch_release_queue", None)
        return True if queue is None else queue.retry()

    def set_hot_cache(self, enabled: bool) -> None:
        """
        Dynamically enable or disable the hot cache on LocalCPUBackend.

        When disabled, the existing hot cache entries will be cleared
        and no new data will be written to the hot cache.

        Args:
            enabled: True to enable hot cache, False to disable
        """
        backend = self.local_cpu_backend
        if not isinstance(backend, LocalCPUBackend):
            logger.warning("Cannot set hot_cache: LocalCPUBackend not available")
            return

        if not enabled:
            backend.clear()
        backend.use_hot = enabled
        logger.info("LocalCPUBackend hot_cache set to %s", enabled)

    def is_hot_cache_enabled(self) -> bool:
        """
        Get the current hot cache status of LocalCPUBackend.

        Returns:
            bool: True if hot cache is enabled, False otherwise
        """
        backend = self.local_cpu_backend
        if not isinstance(backend, LocalCPUBackend):
            return False
        return backend.use_hot

    def set_freeze(self, enabled: bool) -> None:
        """
        Set freeze mode.

        When enabled, only local_cpu backend will be used for retrieval.
        """
        with self._freeze_lock:
            self._freeze = enabled
        logger.info("StorageManager freeze mode set to %s", enabled)

    def is_frozen(self) -> bool:
        """
        Get freeze mode status.

        Returns:
            bool: True if freeze mode is enabled, False otherwise
        """
        with self._freeze_lock:
            return self._freeze

    def set_backend_bypass(self, backend_name: str, bypassed: bool) -> None:
        """
        Set bypass mode for a specific backend.

        When a backend is bypassed:
        - It will be skipped during contains/put/get operations
        - This is typically used when a health check fails with LOCAL_CPU fallback

        Args:
            backend_name: The name of the backend to bypass (e.g., "RemoteBackend")
            bypassed: True to bypass, False to restore normal operation
        """
        with self._bypass_lock:
            if bypassed:
                self._bypassed_backends.add(backend_name)
                logger.info("StorageManager: Backend %s is now bypassed", backend_name)
            else:
                self._bypassed_backends.discard(backend_name)
                logger.info(
                    "StorageManager: Backend %s bypass removed, "
                    "restored to normal operation",
                    backend_name,
                )

    def is_backend_bypassed(self, backend_name: str) -> bool:
        """
        Check if a backend is currently bypassed.

        Args:
            backend_name: The name of the backend to check

        Returns:
            bool: True if the backend is bypassed, False otherwise
        """
        with self._bypass_lock:
            return backend_name in self._bypassed_backends

    def get_bypassed_backends(self) -> List[str]:
        """
        Get the list of currently bypassed backend names.

        Returns:
            List[str]: List of bypassed backend names
        """
        with self._bypass_lock:
            return list(self._bypassed_backends)

    def get_all_backend_names(self) -> List[str]:
        """
        Get the list of all registered backend names.

        Returns:
            List[str]: List of all backend names
        """
        return list(self.storage_backends.keys())

    def contains(
        self,
        key: CacheEngineKey,
        search_range: Optional[List[str]] = None,
        pin: bool = False,
    ) -> Optional[str]:
        """
        Check whether the key exists in the storage backend.

        :param CacheEngineKey key: The key to check.

        :param Optional[List[str]] search_range: The range of storage backends
        to search in. Should be a subset of ["LocalCPUBackend",
        "LocalDiskBackend"] for now.
        If None, search in all backends.

        :param bool pin: Whether to pin the key.

        return: True if the key exists in the specified storage backends.
        """

        for backend_name, backend in self.get_active_storage_backends(
            search_range=search_range
        ):
            # NOTE(Jiayi): We do not pin for PDBackend
            pin_in_backend = pin if backend_name != "PDBackend" else False

            if backend.contains(key, pin_in_backend):
                return backend_name

        return None

    def batched_contains(
        self,
        keys: List[CacheEngineKey],
        search_range: Optional[List[str]] = None,
        pin: bool = False,
    ) -> tuple[int, dict]:
        """
        Check whether the key exists in the storage backend.

        :param List[CacheEngineKey] keys: The keys to check.

        :param Optional[List[str]] search_range: The range of storage backends
        to search in. Should be a subset of ["LocalCPUBackend",
        "LocalDiskBackend"] for now.
        If None, search in all backends.

        :param bool pin: Whether to pin the key.

        return: Return hit chunks and block mapping by prefix match.
        """
        total_keys = len(keys)
        total_hit_chunks = 0
        block_mapping = {}
        for backend_name, backend in self.get_active_storage_backends(
            search_range=search_range
        ):
            # NOTE(Jiayi): We do not pin for PDBackend
            pin_in_backend = pin if backend_name != "PDBackend" else False

            hit_chunks = backend.batched_contains(keys, pin_in_backend)
            if hit_chunks == 0:
                continue
            block_mapping[backend_name] = keys[:hit_chunks]
            total_hit_chunks += hit_chunks
            if total_hit_chunks == total_keys:
                break
            keys = keys[hit_chunks:]

        return total_hit_chunks, block_mapping

    def get_block_mapping(
        self, chunk_infos: List[Tuple[CacheEngineKey, int, int]]
    ) -> Dict[str, List[Tuple[CacheEngineKey, int, int]]]:
        """
        Get block mapping for the given chunk infos, works by prefix match.

        :param List[Tuple[CacheEngineKey, int, int]] chunk_infos:
        List of chunk infos, each tuple contains (key, begin, end)

        :return: Dict[str, List[Tuple[CacheEngineKey, int, int]]]:
        Block mapping for the given chunk infos, each key is the backend name,
        each value is a list of chunk infos in the backend.
        """
        keys = [chunk_info[0] for chunk_info in chunk_infos]
        total_keys = len(keys)
        block_mapping = {}
        total_hit_chunks = 0
        for backend_name, backend in self.get_active_storage_backends():
            hit_chunks = backend.batched_contains(keys)
            if hit_chunks == 0:
                continue
            block_mapping[backend_name] = chunk_infos[
                total_hit_chunks : total_hit_chunks + hit_chunks
            ]
            total_hit_chunks += hit_chunks
            if total_hit_chunks == total_keys:
                break
            keys = keys[hit_chunks:]
        return block_mapping

    def touch_cache(self) -> None:
        for backend_name, backend in self.storage_backends.items():
            if backend_name == "LocalCPUBackend" or backend_name == "LocalDiskBackend":
                backend.touch_cache()

    def bind_cpu_prefetch_pin(self, key: CacheEngineKey, memory_obj: MemoryObj):
        """Bind transferred CPU pin ownership to the specific cache object."""
        backend = self.storage_backends.get("LocalCPUBackend")
        bind = getattr(backend, "bind_transferred_pin", None)
        return bind(key, memory_obj) if callable(bind) else False

    def remove_retrieved_if_owned(
        self,
        key: CacheEngineKey,
        memory_obj: MemoryObj,
        locations: Optional[List[str]] = None,
    ) -> bool:
        """Remove matching PD/CPU objects without clearing unrelated pins."""
        removed = False
        for name, method in (
            ("PDBackend", "remove_if_owned"),
            ("LocalCPUBackend", "request_remove_if_owned"),
        ):
            if locations is not None and name not in locations:
                continue
            backend = self.storage_backends.get(name)
            remove = getattr(backend, method, None)
            if callable(remove):
                removed = bool(remove(key, memory_obj)) or removed
        return removed

    def reap_deferred_cpu_removals(self) -> None:
        """Recheck CPU removals after objects are unpinned directly."""
        backend = self.storage_backends.get("LocalCPUBackend")
        reap = getattr(backend, "reap_deferred_removals", None)
        if callable(reap):
            reap()

    def has_deferred_cpu_removals(self) -> bool:
        """Return whether the CPU backend still has delayed removals."""
        backend = self.storage_backends.get("LocalCPUBackend")
        has_pending = getattr(backend, "has_deferred_removals", None)
        return bool(has_pending()) if callable(has_pending) else False

    def remove(
        self,
        key: CacheEngineKey,
        locations: Optional[List[str]] = None,
    ) -> int:
        """
        Remove the key and the corresponding cache in the specified
        locations.

        :param CacheEngineKey key: The key to remove.

        :param Optional[List[str]] locations: The range of storage backends
        to perform `remove` in.
        Should be a subset of ["LocalCPUBackend", "LocalDiskBackend"] for now.
        If None, perform `remove` in all backends.

        return: Total number of removed caches in the specified
        storage backends.
        """

        num_removed = 0
        for backend_name, backend in self.storage_backends.items():
            # TODO(Jiayi): need to handle remove in non-cpu backends
            if locations is None or backend_name in locations:
                num_removed += backend.remove(key)

        return num_removed

    def batched_remove(
        self,
        keys: List[CacheEngineKey],
        locations: Optional[List[str]] = None,
    ) -> int:
        """
        Batched remove the keys and the corresponding cache in the specified
        locations.

        :param List[CacheEngineKey] keys: The keys to remove.

        :param Optional[List[str]] locations: The range of storage backends
        to perform `remove` in.
        Should be a subset of ["LocalCPUBackend", "LocalDiskBackend"] for now.
        If None, perform `remove` in all backends.

        return: Total number of removed caches in the specified
        storage backends.
        """
        num_removed = 0
        for backend_name, backend in self.storage_backends.items():
            if locations is None or backend_name in locations:
                num_removed += backend.batched_remove(keys)

        return num_removed

    def batched_unpin(
        self,
        keys: List[CacheEngineKey],
        locations: Optional[List[str]] = None,
    ) -> None:
        """
        Unpin the keys in the specified locations.

        :param List[CacheEngineKey] keys: The keys to unpin.

        :param Optional[List[str]] locations: The range of storage backends
        to perform `unpin` in.
        Should be a subset of ["LocalCPUBackend", "LocalDiskBackend"] for now.
        If None, perform `unpin` in all backends.
        """
        for backend_name, backend in self.storage_backends.items():
            if locations is None or backend_name in locations:
                for key in keys:
                    backend.unpin(key)

    def clear(
        self,
        locations: Optional[List[str]] = None,
    ) -> int:
        """
        Clear all caches in the specified locations.

        :param Optional[List[str]] locations: The range of storage backends
        to perform `clear` in.
        Should be a subset of ["LocalCPUBackend", "LocalDiskBackend"] for now.
        If None, perform `clear` in all backends.

        return: Total number of cleared tokens in the specified
        storage backends.
        """

        num_cleared_tokens = 0
        for backend_name, backend in self.storage_backends.items():
            # TODO(Jiayi): need to handle remove in non-cpu backends
            if locations is None or backend_name in locations:
                if hasattr(backend, "clear"):
                    num_cleared_tokens += backend.clear()
                else:
                    logger.warning(
                        "Storage backend %s does not support "
                        "clear operation. Skipping.",
                        backend_name,
                    )

        return num_cleared_tokens

    def memcheck(self) -> bool:
        """
        Check the integrity of the underlying storage backend's
        memory allocators

        Returns:
            True if everything is good otherwise False
        """
        for backend in self.storage_backends.values():
            if not isinstance(backend, AllocatorBackendInterface):
                continue
            if not backend.get_memory_allocator().memcheck():
                return False
        return True

    def get_active_storage_backends(
        self,
        location: Optional[str] = None,
        search_range: Optional[List[str]] = None,
    ) -> Generator[Tuple[str, StorageBackendInterface], None, None]:
        """
        Get the active storage backends based on freeze mode, bypass mode, and filters.

        :param Optional[str] location: If specified, only yield backends
            matching this exact name.
        :param Optional[List[str]] search_range: If specified, only yield
            backends whose names are in this list.

        :return: Generator of (backend_name, backend) tuples.
        """
        for backend_name, backend in self.storage_backends.items():
            # In freeze mode, only use local_cpu backend
            with self._freeze_lock:
                if self._freeze and backend_name != "LocalCPUBackend":
                    continue
            # Skip bypassed backends
            with self._bypass_lock:
                if backend_name in self._bypassed_backends:
                    continue
            if location and backend_name != location:
                continue
            if search_range and backend_name not in search_range:
                continue
            yield backend_name, backend

    def get_non_allocator_backends(self) -> List[str]:
        """
        Get the names of the actual storage backends. Some backends,
        such as LocalCPUBackend and PDBackend, in some cases, only
        serve as a backend for allocation.
        """
        storage_names = []
        for backend_name, backend in self.storage_backends.items():
            if "LocalCPUBackend" == backend_name and not self.config.local_cpu:
                # if local_cpu is False, means LocalCPUBackend is only a allocator
                continue
            if "PDBackend" == backend_name and backend.pd_config.role == "sender":  # type: ignore
                # if pd_config.role is sender, means PDBackend is only a allocator
                continue
            storage_names.append(backend_name)
        return storage_names

    def list_backends(self) -> Dict[str, str]:
        """
        List all active storage backends.

        Returns:
            Dict mapping backend name to its class name.
        """
        with self.manager_lock:
            return {
                name: type(backend).__name__
                for name, backend in self.storage_backends.items()
            }

    def close_backend(self, backend_name: str) -> bool:
        """
        Close and remove a specific storage backend by name.

        The backend will be closed and removed from the internal
        dict so that no stale references remain.

        Args:
            backend_name: The name of the backend to close.

        Returns:
            True if the backend was found and closed, False
            otherwise.

        Raises:
            Exception: If the backend could not be closed; it remains registered.
        """
        with self.manager_lock:
            backend = self.storage_backends.get(backend_name)
            if backend is None:
                logger.warning(
                    "Backend %s not found, cannot close",
                    backend_name,
                )
                return False

            try:
                logger.info("Closing backend: %s", backend_name)
                backend.close()
            except Exception:
                logger.exception("Error closing backend %s", backend_name)
                raise

            del self.storage_backends[backend_name]

            # Update derived references
            self.non_allocator_backends = self.get_non_allocator_backends()
            if backend_name == "LocalCPUBackend":
                self.local_cpu_backend = None
            logger.info("Backend %s closed and removed", backend_name)
            return True

    def _validate_repeat_backend_config(self) -> None:
        enabled = validate_repeat_retrieval_config(self.config)
        initial = getattr(self, "_repeat_retrieval_enabled", enabled)
        if enabled != initial:
            raise ValueError("experimental_repeat_retrieval cannot change at runtime")

    def create_backends(self) -> Dict[str, str]:
        """
        Create new storage backends based on current config.

        Backends that are already present will be skipped
        **before** instantiation so that no unnecessary
        resources are allocated.  This allows callers to close
        a subset of backends, update config via ``/conf``,
        and then call this method to bring up only the missing
        backends.

        Returns:
            Dict mapping newly created backend name to its
            class name.
        """
        with self.manager_lock:
            self._validate_repeat_backend_config()
            existing_names = set(self.storage_backends)
            new_backends = CreateStorageBackends(
                self.config,
                self.metadata,
                self.loop,
                dst_device=(
                    torch_device_type if is_cuda_worker(self.metadata) else "cpu"
                ),
                lmcache_worker=self.lmcache_worker,
                skip_backends=existing_names,
                existing_backends=self.storage_backends,
            )

            created: Dict[str, str] = {}
            for name, backend in new_backends.items():
                self.storage_backends[name] = backend
                created[name] = type(backend).__name__
                logger.info(
                    "Created backend: %s (%s)",
                    name,
                    created[name],
                )

            # Refresh derived references
            self.non_allocator_backends = self.get_non_allocator_backends()
            cpu = self.storage_backends.get("LocalCPUBackend")
            if cpu is not None:
                self.local_cpu_backend = cpu

            return created

    def recreate_backend(self, backend_name: str) -> Dict[str, str]:
        """
        Close a backend and recreate it from current config.

        This is an atomic close-then-create operation that
        combines :meth:`close_backend` and :meth:`create_backends`
        into a single step.

        Args:
            backend_name: Name of the backend to recreate
                (e.g. ``RemoteBackend``).

        Returns:
            Dict mapping newly created backend name to its
            class name.

        Raises:
            KeyError: If *backend_name* does not exist.
            Exception: If the existing backend could not be closed.
        """
        with self.manager_lock:
            self._validate_repeat_backend_config()
            backend = self.storage_backends.get(backend_name)
            if backend is None:
                raise KeyError("Backend %s not found" % backend_name)

            # --- close ---
            try:
                logger.info("Closing backend: %s", backend_name)
                backend.close()
            except Exception:
                logger.exception("Error closing backend %s", backend_name)
                raise
            del self.storage_backends[backend_name]

            # --- create ---
            existing_names = set(self.storage_backends)
            new_backends = CreateStorageBackends(
                self.config,
                self.metadata,
                self.loop,
                dst_device=(
                    torch_device_type if is_cuda_worker(self.metadata) else "cpu"
                ),
                lmcache_worker=self.lmcache_worker,
                skip_backends=existing_names,
                existing_backends=self.storage_backends,
            )

            created: Dict[str, str] = {}
            for name, be in new_backends.items():
                self.storage_backends[name] = be
                created[name] = type(be).__name__
                logger.info(
                    "Recreated backend: %s (%s)",
                    name,
                    created[name],
                )

            # Refresh derived references
            self.non_allocator_backends = self.get_non_allocator_backends()
            cpu = self.storage_backends.get("LocalCPUBackend")
            if cpu is not None:
                self.local_cpu_backend = cpu
            elif backend_name == "LocalCPUBackend":
                self.local_cpu_backend = None

            return created

    def cancel_request(self, req_id: str) -> None:
        """
        Cancel an in-flight or pending request.

        Delegates to all storage backends. Backends that track per-request
        state will cancel the request; others will no-op.

        :param str req_id: The request identifier to cancel.
        :return: None
        """
        for backend in self.storage_backends.values():
            backend.cancel_request(req_id)

    def begin_prefetch_query(self) -> Optional[bool]:
        lock = getattr(self, "_prefetch_lifecycle_lock", None)
        if lock is None:
            return None
        with lock:
            if self._prefetch_closing:
                raise RuntimeError("StorageManager is closing")
            self._prefetch_inflight += 1
            return True

    def retain_prefetch_continuation(self) -> Optional[bool]:
        """Transfer active work to a completion callback during shutdown."""
        lock = getattr(self, "_prefetch_lifecycle_lock", None)
        if lock is None:
            return None
        with lock:
            if self._prefetch_closing and not self._prefetch_inflight:
                raise RuntimeError("StorageManager is closing")
            self._prefetch_inflight += 1
            return True

    def finish_prefetch_query(self) -> None:
        with self._prefetch_lifecycle_lock:
            if self._prefetch_inflight <= 0:
                raise RuntimeError("Unbalanced prefetch query lifecycle")
            self._prefetch_inflight -= 1

    def begin_prefetch_shutdown(self) -> None:
        lock = getattr(self, "_prefetch_lifecycle_lock", None)
        if lock is None:
            return
        with lock:
            self._prefetch_closing = True
            if self._prefetch_inflight:
                raise RuntimeError("Cannot close while prefetch queries are active")

    def close(self):
        # Production instances create the lock in __init__; the fallback is
        # for lightweight test instances created with __new__.
        lock = getattr(self, "_close_lock", None)
        if lock is None:
            lock = self._close_lock = threading.RLock()
        with lock:
            self._close_locked()

    def _close_locked(self) -> None:
        logger.info("Closing StorageManager...")
        self.begin_prefetch_shutdown()
        queue = getattr(self, "tier_queue", None)
        if (
            self._split_metadata_lookup_enabled()
            and queue is not None
            and queue.has_waiting()
        ):
            self.release_waiting_tier_loads_for_close()
        if not self.retry_prefetch_releases():
            raise RuntimeError("Cannot close with failed prefetch releases")
        closed = getattr(self, "_closed_backends", None)
        if closed is None:
            closed = self._closed_backends = {}
        # Backends may still use CPU-allocated buffers while their close waits
        # for outstanding work; release the shared allocator last.
        backends = list(self.storage_backends.items())
        backends.sort(key=lambda item: item[0] == "LocalCPUBackend")
        for name, backend in backends:
            if closed.get(name) is backend:
                continue
            try:
                logger.info("Closing storage backend: %s", name)
                backend.close()
            except Exception:
                logger.error("Error closing backend %s", name, exc_info=True)
                raise
            closed[name] = backend
            logger.info("Storage backend %s closed successfully", name)

        if self.loop.is_running():
            logger.info("Stopping event loop...")
            self.loop.call_soon_threadsafe(self.loop.stop)
        if self.thread.is_alive():
            self.thread.join(timeout=10.0)
            if self.thread.is_alive():
                raise TimeoutError("Storage manager thread did not terminate")
        logger.info("Storage manager closed.")
