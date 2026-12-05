# SPDX-License-Identifier: Apache-2.0
# Standard
from collections.abc import Iterable
from concurrent.futures import Future
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    List,
    Optional,
    Protocol,
    Sequence,
    Union,
)
import math
import threading
import time

# Third Party
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.inprocess.observability import LMCStatsMonitor, PrometheusLogger
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.cache_controller.message import OpType
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.event_manager import PrefetchReleaseQueue
from lmcache.inprocess.v1.memory_allocators.paged_cpu_gpu_memory_allocator import (
    PagedCpuGpuMemoryAllocator,
)
from lmcache.inprocess.v1.metadata import LMCacheMetadata
from lmcache.inprocess.v1.storage_backend.abstract_backend import (
    AllocationPurpose,
    AllocatorBackendInterface,
    validate_allocation_purpose,
)
from lmcache.inprocess.v1.storage_backend.batched_message_sender import (
    BatchedMessageSender,
)
from lmcache.inprocess.v1.storage_backend.cache_policy import get_cache_policy
from lmcache.inprocess.v1.system_detection import NUMADetector, SystemMemoryDetector
from lmcache.integration.vllm.utils import get_size_bytes
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.utils import _lmcache_nvtx_annotate
from lmcache.v1.memory_allocators.mixed_memory_allocator import MixedMemoryAllocator
from lmcache.v1.memory_management import (
    MemoryAllocatorInterface,
    MemoryFormat,
    MemoryObj,
)

if TYPE_CHECKING:
    # First Party
    from lmcache.inprocess.v1.cache_controller.worker import LMCacheWorker

logger = init_logger(__name__)


class _FreeSpan(Protocol):
    """The size of one free allocator span."""

    size: int


@dataclass(eq=False)
class CpuLookupPinLease:
    backend: "LocalCPUBackend"
    memory_obj: MemoryObj
    active: bool = True

    def release(self) -> None:
        self.backend.release_transferred_pin(self)


@dataclass(eq=False)
class CpuTransferredPin:
    backend: "LocalCPUBackend"
    memory_obj: MemoryObj
    active: bool = False

    def release(self) -> None:
        self.backend.release_transferred_pin(self)


def _configured_preload_gib(config: LMCacheEngineConfig) -> float:
    value = float(config.preload_pool_size)
    if not math.isfinite(value) or value < 0:
        raise ValueError("preload_pool_size must be finite and non-negative")
    if value and not (
        config.local_cpu
        and config.enable_async_loading
        and config.split_metadata_lookup
    ):
        raise ValueError(
            "preload_pool_size requires local_cpu, enable_async_loading and "
            "split_metadata_lookup"
        )
    return value


def aligned_savable_tokens(
    token_count: int,
    skip_leading_tokens: int,
    chunk_size: int,
    *,
    last_prefill: bool,
    blending: bool,
    slot_count: Optional[int] = None,
    save_unfull_chunk: bool = False,
) -> int:
    """Tokens that will actually be stored after applying the save policy.

    A slot-mapping length that does not match the tokens stores nothing.
    The already-saved prefix is aligned down. A non-final prefill without
    blending also drops the tail that does not fill a chunk. Other partial
    tails are kept only when save_unfull_chunk is enabled.
    """
    if chunk_size <= 0 or token_count <= 0:
        return 0
    if slot_count is not None and int(slot_count) != int(token_count):
        return 0
    if skip_leading_tokens >= token_count:
        return 0
    skip = (int(skip_leading_tokens) // chunk_size) * chunk_size
    end = int(token_count)
    if not last_prefill and not blending:
        end = (end // chunk_size) * chunk_size
    savable = end - skip
    if savable <= 0:
        return 0
    if save_unfull_chunk:
        return savable
    return (savable // chunk_size) * chunk_size


def chunks_for_save_batch(
    savable_tokens: list[int],
    chunk_size: int,
) -> int:
    """Chunk count for one store batch.

    ``savable_tokens`` is the token count of each request after save policy.
    A partial tail needs one slot. The sum covers all requests in this batch.
    """
    if chunk_size <= 0:
        return 0
    total = 0
    for count in savable_tokens:
        if count <= 0:
            continue
        total += (int(count) + chunk_size - 1) // chunk_size
    return total


def aligned_slot_bytes(chunk_bytes: int, align_bytes: int) -> int:
    """Round a chunk up to the allocator alignment. Zero when either is invalid."""
    if chunk_bytes <= 0:
        return 0
    align = int(align_bytes) if align_bytes else 1
    if align <= 0:
        align = 1
    return ((int(chunk_bytes) + align - 1) // align) * align


def aligned_free_slot_count(
    free_blocks: Iterable[_FreeSpan], aligned_bytes: int
) -> int:
    """How many aligned chunks fit in the free address list.

    Each contiguous free block contributes ``size // aligned_bytes``. A
    fragment smaller than one aligned chunk contributes nothing, so a large
    total of tiny holes is not treated as free capacity.
    """
    if aligned_bytes <= 0:
        return 0
    slots = 0
    for block in free_blocks:
        size = int(getattr(block, "size", 0) or 0)
        if size >= aligned_bytes:
            slots += size // aligned_bytes
    return slots


def _chunk_size_bytes(shapes: list[torch.Size], dtypes: list[torch.dtype]) -> int:
    """Return the size of one KV chunk in bytes."""
    return int(get_size_bytes(shapes, dtypes))


class LocalCPUBackend(AllocatorBackendInterface):
    """
    Even if local_cpu is False (the hot_cache is not used), contains(),
    insert_key(), remove(), get_blocking(), get_keys(), and clear()
    are still callable by the storage manager.
    """

    def __init__(
        self,
        config: LMCacheEngineConfig,
        metadata: Optional[LMCacheMetadata] = None,
        dst_device: str = torch_device_type,
        lmcache_worker: Optional["LMCacheWorker"] = None,
        memory_allocator: Optional[MemoryAllocatorInterface] = None,
    ):
        preload_gib = _configured_preload_gib(config)
        if preload_gib and memory_allocator is not None:
            raise ValueError(
                "preload_pool_size is unsupported with an injected allocator"
            )
        if torch_dev.is_available():
            super().__init__(dst_device)
        else:
            super().__init__("cpu")

        self.cache_policy = get_cache_policy(config.cache_policy)
        self.hot_cache = self.cache_policy.init_mutable_mapping()

        self.use_hot = config.local_cpu
        # NOTE: we keep the memory allocator argument for temporary
        # test compatibility
        # TODO: fix the tests to get rid the memory allocator
        assert metadata is not None or memory_allocator is not None
        # initialize_allocator sets this when an explicit preload pool is used.
        self._split_pools = False
        self.memory_allocator = (
            self.initialize_allocator(config, metadata)  # type: ignore
            if memory_allocator is None
            else memory_allocator
        )
        if not hasattr(self, "preload_allocator"):
            self.preload_allocator = self.memory_allocator
        # Injected tests and P2P/NIXL/io_uring keep one allocator. purpose is
        # then a no-op: store and preload allocate from the same object.
        self.store_allocator = self.memory_allocator
        self.lmcache_worker = lmcache_worker
        self.instance_id = config.lmcache_instance_id
        self.cpu_lock = threading.Lock()
        self._rollback_release_inflight = 0
        self.prefetch_release_queue = PrefetchReleaseQueue()

        self.stats_monitor = LMCStatsMonitor.GetOrCreate()

        self.layerwise = config.use_layerwise
        self.enable_blending = config.enable_blending

        # Store config and metadata for chunk budget calculation
        self.config = config
        self.metadata = metadata

        # to help maintain suffix -> prefix order in the dict
        # assumption: only one request is looked up at a time
        # (only one worker per cache engine)
        self.keys_in_request: List[CacheEngineKey] = []
        self._lookup_pin_leases: dict[
            int, list[Union[CpuLookupPinLease, CpuTransferredPin]]
        ] = {}
        self._deferred_removals: dict[CacheEngineKey, MemoryObj] = {}

        # Batched message sender for controller communication
        self.batched_msg_sender: Optional[BatchedMessageSender] = None

        # Initialize batched message sender
        if lmcache_worker and metadata is not None:
            self.batched_msg_sender = BatchedMessageSender(
                metadata=metadata,
                config=config,
                location=str(self),  # Backend location
                lmcache_worker=lmcache_worker,
            )
        else:
            logger.warning("Controller message sender is not initialized")

        self._setup_metrics()

    def _setup_metrics(self) -> None:
        if self.metadata is None:
            return

        prometheus_logger = PrometheusLogger.GetOrCreate(
            self.metadata,
            config=self.config,
        )
        prometheus_logger.local_cpu_hot_cache_count.set_function(
            lambda: len(self.hot_cache)
        )
        prometheus_logger.local_cpu_keys_in_request_count.set_function(
            lambda: len(self.keys_in_request)
        )

    def __str__(self):
        return self.__class__.__name__

    def contains(self, key: CacheEngineKey, pin: bool = False) -> bool:
        with self.cpu_lock:
            if key not in self.hot_cache:
                return False
            if pin:
                self.hot_cache[key].pin()
                # vllm lookup sets pin to True
                self.keys_in_request.append(key)
            return True

    def touch_cache(self):
        # flip the order of the keys in the request
        with self.cpu_lock:
            for key in reversed(self.keys_in_request):
                self.cache_policy.update_on_hit(key, self.hot_cache)
            self.keys_in_request = []

    def exists_in_put_tasks(self, key: CacheEngineKey) -> bool:
        """
        contains() and exists_in_put_tasks() should be checked together
        """
        return False

    def submit_put_task(
        self,
        key: CacheEngineKey,
        memory_obj: MemoryObj,
        on_complete_callback: Optional[Callable[[CacheEngineKey], None]] = None,
    ) -> Optional[Future]:
        """
        Synchronously put the MemoryObj into the local cpu backend.

        :param on_complete_callback: Optional callback invoked after the
            synchronous put completes. Callback exceptions are caught and logged.
        """
        stored = False
        with self.cpu_lock:
            if key in self.hot_cache:
                return None

            memory_obj.ref_count_up()
            self.hot_cache[key] = memory_obj

            self.cache_policy.update_on_put(key)

            # Push kv admit msg with batching
            if self.batched_msg_sender is not None:
                self.batched_msg_sender.add_kv_op(
                    op_type=OpType.ADMIT,
                    key=key.chunk_hash,
                )
            stored = True

        # Call callback after put completes (outside lock)
        if stored and on_complete_callback is not None:
            try:
                on_complete_callback(key)
            except Exception as e:
                logger.warning("on_complete_callback failed for key %s: %s", key, e)

        return None

    def batched_submit_put_task(
        self,
        keys: Sequence[CacheEngineKey],
        memory_objs: List[MemoryObj],
        transfer_spec: Any = None,
        on_complete_callback: Optional[Callable[[CacheEngineKey], None]] = None,
    ) -> None:
        """
        Synchronously put the MemoryObjs into the local cpu backend.

        :param on_complete_callback: Optional callback invoked once per key
            after that key's put completes (not once per batch).
        """
        if not self.use_hot:
            return

        # TODO(Jiayi): optimize this with batching
        for key, memory_obj in zip(keys, memory_objs, strict=False):
            self.submit_put_task(
                key, memory_obj, on_complete_callback=on_complete_callback
            )

    def get_blocking(
        self,
        key: CacheEngineKey,
    ) -> Optional[MemoryObj]:
        with self.cpu_lock:
            if key not in self.hot_cache:
                return None
            memory_obj = self.hot_cache[key]
            # ref count up for caller to avoid situation where the memory_obj
            # is evicted from the local cpu backend before the caller calls
            # ref count up themselves
            memory_obj.ref_count_up()
            return memory_obj

    async def batched_get_non_blocking(
        self,
        lookup_id: str,
        keys: list[CacheEngineKey],
        transfer_spec: Any = None,
    ) -> list[MemoryObj]:
        mem_objs = []
        leases = (
            transfer_spec.get("lookup_pin_lease")
            if isinstance(transfer_spec, dict)
            else None
        )
        failed_refs = []
        failed_pins = []
        try:
            with self.cpu_lock:
                try:
                    for index, key in enumerate(keys):
                        mem_obj = self.hot_cache[key]
                        if leases is not None and (
                            not leases[index].active
                            or leases[index].memory_obj is not mem_obj
                        ):
                            raise KeyError(
                                f"CPU cache entry changed before prefetch: {key}"
                            )
                        mem_obj.ref_count_up()
                        mem_objs.append(mem_obj)
                except BaseException as error:
                    for mem_obj in mem_objs:
                        try:
                            mem_obj.ref_count_down()
                        except Exception:
                            logger.warning(
                                "Failed to roll back CPU reference", exc_info=True
                            )
                            failed_refs.append(mem_obj)
                    if leases is not None:
                        for lease in leases:
                            try:
                                self._finish_lookup_lease_locked(
                                    lease, release_pin=True
                                )
                            except Exception:
                                logger.warning(
                                    "Failed to release CPU lookup pin", exc_info=True
                                )
                                failed_pins.append(lease)
                    if failed_refs or failed_pins:
                        self._rollback_release_inflight = (
                            getattr(self, "_rollback_release_inflight", 0) + 1
                        )
                    if leases is not None and isinstance(error, KeyError):
                        return []
                    raise
                if leases is not None and not transfer_spec.get(
                    "retain_lookup_pin_lease", False
                ):
                    for lease in leases:
                        self._finish_lookup_lease_locked(lease, release_pin=False)
        finally:
            # The release queue can acquire cpu_lock through a pin lease.
            # Transfer ownership only after releasing cpu_lock.
            if failed_refs or failed_pins:
                by_object = {}
                for lease in failed_pins:
                    by_object.setdefault(id(lease.memory_obj), []).append(lease)
                refs = []
                for obj in failed_refs:
                    owners = by_object.get(id(obj), [])
                    refs.append((lookup_id, obj, owners.pop() if owners else False))
                self.prefetch_release_queue.add(refs)
                self.prefetch_release_queue.add(
                    (
                        (lookup_id, lease.memory_obj, lease)
                        for owners in by_object.values()
                        for lease in owners
                    ),
                    release_references=False,
                )
                with self.cpu_lock:
                    self._rollback_release_inflight -= 1
        return mem_objs

    def _finish_lookup_lease_locked(
        self, lease: Union[CpuLookupPinLease, CpuTransferredPin], *, release_pin: bool
    ) -> None:
        if not lease.active:
            return
        if release_pin:
            lease.memory_obj.unpin()
        lease.active = False
        owner_id = id(lease.memory_obj)
        leases = self._lookup_pin_leases[owner_id]
        leases.remove(lease)
        if not leases:
            del self._lookup_pin_leases[owner_id]

    def release_lookup_pin_lease(self, leases: list[CpuLookupPinLease]) -> None:
        with self.cpu_lock:
            for lease in leases:
                try:
                    self._finish_lookup_lease_locked(lease, release_pin=True)
                except Exception:
                    logger.warning("Failed to release CPU lookup pin", exc_info=True)

    def bind_transferred_pin(
        self, key: CacheEngineKey, memory_obj: MemoryObj
    ) -> CpuTransferredPin:
        """Track a prefetch pin if its original CPU cache entry still exists."""
        with self.cpu_lock:
            active = self.hot_cache.get(key) is memory_obj and memory_obj.is_pinned
            lease = CpuTransferredPin(self, memory_obj, active)
            if active:
                self._lookup_pin_leases.setdefault(id(memory_obj), []).append(lease)
            return lease

    def release_transferred_pin(
        self, lease: Union[CpuLookupPinLease, CpuTransferredPin]
    ) -> None:
        """Release only this transferred pin, unless force removal invalidated it."""
        with self.cpu_lock:
            self._finish_lookup_lease_locked(lease, release_pin=True)

    async def batched_async_contains_with_pin_lease(
        self, lookup_id: str, keys: List[CacheEngineKey]
    ) -> tuple[int, list[CpuLookupPinLease]]:
        leases: list[CpuLookupPinLease] = []
        failed_pins = []
        try:
            with self.cpu_lock:
                try:
                    for key in keys:
                        if key not in self.hot_cache:
                            break
                        memory_obj = self.hot_cache[key]
                        memory_obj.pin()
                        lease = CpuLookupPinLease(self, memory_obj)
                        self._lookup_pin_leases.setdefault(id(memory_obj), []).append(
                            lease
                        )
                        leases.append(lease)
                except BaseException:
                    for lease in reversed(leases):
                        try:
                            self._finish_lookup_lease_locked(lease, release_pin=True)
                        except Exception:
                            logger.warning("Failed to roll back CPU pin", exc_info=True)
                            failed_pins.append(lease)
                    if failed_pins:
                        self._rollback_release_inflight = (
                            getattr(self, "_rollback_release_inflight", 0) + 1
                        )
                    raise
        finally:
            # Queue retries acquire cpu_lock; hand off after releasing it.
            if failed_pins:
                self.prefetch_release_queue.add(
                    ((lookup_id, lease.memory_obj, lease) for lease in failed_pins),
                    release_references=False,
                )
                with self.cpu_lock:
                    self._rollback_release_inflight -= 1
        return len(leases), leases

    async def batched_async_contains(
        self,
        lookup_id: str,
        keys: List[CacheEngineKey],
        pin: bool = False,
    ) -> int:
        # NOTE(Jiayi): Only prefix chunks are counted.
        num_hit_chunks = 0
        with self.cpu_lock:
            for key in keys:
                if key not in self.hot_cache:
                    return num_hit_chunks
                if pin:
                    self.hot_cache[key].pin()
                    # vllm lookup sets pin to True
                    self.keys_in_request.append(key)
                num_hit_chunks += 1
        return num_hit_chunks

    def pin(self, key: CacheEngineKey) -> bool:
        with self.cpu_lock:
            if key not in self.hot_cache:
                return False
            memory_obj = self.hot_cache[key]
            memory_obj.pin()
            return True

    def unpin(self, key: CacheEngineKey) -> bool:
        with self.cpu_lock:
            if key not in self.hot_cache:
                return False
            memory_obj = self.hot_cache[key]
            memory_obj.unpin()
            self._finish_deferred_removal_locked(key, memory_obj)
            return True

    def _finish_deferred_removal_locked(self, key, memory_obj) -> bool:
        pending = getattr(self, "_deferred_removals", {})
        if pending.get(key) is not memory_obj:
            return False
        if self.hot_cache.get(key) is not memory_obj:
            pending.pop(key, None)
            return False
        if memory_obj.is_pinned:
            return False
        pending.pop(key, None)
        try:
            return self.remove(key, force=False)
        finally:
            self.cache_policy.update_on_force_evict(key)

    def request_remove_if_owned(
        self, key: CacheEngineKey, memory_obj: MemoryObj
    ) -> bool:
        """Request removal without clearing other holders' pins."""
        with self.cpu_lock:
            if self.hot_cache.get(key) is not memory_obj:
                return False
            if not hasattr(self, "_deferred_removals"):
                self._deferred_removals = {}
            self._deferred_removals[key] = memory_obj
            self._finish_deferred_removal_locked(key, memory_obj)
            return True

    def reap_deferred_removals(self) -> None:
        """Recheck requests after direct object unpins outside this backend."""
        with self.cpu_lock:
            for key, obj in list(getattr(self, "_deferred_removals", {}).items()):
                self._finish_deferred_removal_locked(key, obj)

    def has_deferred_removals(self) -> bool:
        """Return whether any identity-scoped removals still await unpinning."""
        with self.cpu_lock:
            return bool(getattr(self, "_deferred_removals", {}))

    def remove(self, key: CacheEngineKey, force: bool = True) -> bool:
        """
        Remove a memory object from the hot cache.

        A forced remove also releases any lookup pins the object still holds.
        The lookup ledger tracks keys, so once the key is dropped no later
        ``unpin(key)`` can reach the object. An internal eviction
        (``force=False``) keeps the pins: pinned objects are filtered out by
        ``can_evict`` before they reach this path.

        :param CacheEngineKey key: The key of the MemoryObj.
        :param bool force: Whether it is a forced remove from the external.

        :return: a bool indicates whether remove is successful.
        """
        lock_context = self.cpu_lock if force else nullcontext()
        with lock_context:
            if key not in self.hot_cache:
                return False

            memory_obj = self.hot_cache.pop(key)
            pending = getattr(self, "_deferred_removals", {})
            if pending.get(key) is memory_obj:
                pending.pop(key, None)
            if force:
                for lease in self._lookup_pin_leases.pop(id(memory_obj), []):
                    lease.active = False
                # Forced removal abandons the entry, so no later key-based
                # unpin can reach it. Release the lookup pins it still holds.
                while memory_obj.is_pinned:
                    memory_obj.unpin()
            memory_obj.ref_count_down()

            if force:
                self.cache_policy.update_on_force_evict(key)

        if self.batched_msg_sender is not None:
            self.batched_msg_sender.add_kv_op(
                op_type=OpType.EVICT,
                key=key.chunk_hash,
            )
        # NOTE (Jiayi): This `return True` might not accurately reflect
        # whether the key is removed from the actual memory because
        # other backends might still (temporarily) hold the memory object.
        return True

    def _calculate_effective_cpu_size(
        self,
        configured_cpu_size: float,
        config: LMCacheEngineConfig,
        metadata: Optional[LMCacheMetadata] = None,
    ) -> float:
        """
        Calculate the effective CPU memory size based on system available memory
        and reserve memory configuration.

        Args:
            configured_cpu_size: The configured CPU memory size in GB
            config: The LMCache engine configuration
            metadata: Optional metadata for first rank handling

        Returns:
            The effective CPU memory size in GB
        """

        save_only_first_rank = (
            metadata is not None
            and config.get_extra_config_value("save_only_first_rank", metadata.use_mla)
            and metadata.use_mla
        )
        if not save_only_first_rank:
            # Do not adjust cpu_size if save_only_first_rank is False for now
            return configured_cpu_size

        # Get the system available memory and calculate effective cpu_size
        system_available_memory_gb = SystemMemoryDetector.get_available_memory_gb()
        # Get reserve memory size from config
        reserve_cpu_size = config.reserve_local_cpu_size

        # TODO(baoloongmao): For disable save_only_first_rank case,
        #  we need to avoid multi-rank race condition in future.
        #  But for enable save_only_first_rank case,
        #  we can handle reserve memory simply since non-first ranks
        #  do not allocate memory.
        # Effective memory: min(configured_size, available_memory - reserve_size)
        if system_available_memory_gb > 0:
            max_usable_memory = max(0, system_available_memory_gb - reserve_cpu_size)
            effective_cpu_size = min(configured_cpu_size, max_usable_memory)
            logger.info(
                "Adjusted CPU memory size from %.2f GB "
                "to %.2f GB "
                "(system available: %.2f GB, "
                "reserve: %.2f GB)",
                configured_cpu_size,
                effective_cpu_size,
                system_available_memory_gb,
                reserve_cpu_size,
            )
            assert effective_cpu_size > 0
            return effective_cpu_size
        else:
            logger.warning(
                "Could not determine system available memory, using configured cpu_size"
            )
            return configured_cpu_size

    def initialize_allocator(
        self,
        config: LMCacheEngineConfig,
        metadata: Optional[LMCacheMetadata] = None,
    ) -> MemoryAllocatorInterface:
        preload_gib = _configured_preload_gib(config)
        cpu_size = config.max_local_cpu_size
        use_hugepages = config.local_cpu_use_hugepages

        if metadata is not None:
            # save_only_first_rank only works when use mla
            save_only_first_rank = (
                config.get_extra_config_value("save_only_first_rank", metadata.use_mla)
                and metadata.use_mla
            )

            if save_only_first_rank and metadata.is_first_rank():
                # Only the first rank will save the cache,
                # so we need to set it larger than other ranks
                cpu_size = config.get_extra_config_value(
                    "first_rank_max_local_cpu_size", cpu_size
                )

        # Detect the numa mapping
        numa_mapping = NUMADetector.get_numa_mapping(config)
        logger.info("NUMA mapping %s", numa_mapping)

        # Calculate effective CPU memory size
        cpu_size = self._calculate_effective_cpu_size(cpu_size, config, metadata)
        cpu_size_bytes = int(cpu_size * 1024**3)

        allocator_align_bytes = self._resolve_local_cpu_allocator_alignment(config)
        if allocator_align_bytes is not None:
            logger.info(
                "LocalCPUBackend: using pinned allocation alignment=%d bytes",
                allocator_align_bytes,
            )

        if config.enable_p2p:
            if preload_gib:
                raise ValueError("preload_pool_size is unsupported with P2P")
            if use_hugepages:
                raise ValueError("Hugepages are not supported with P2P mode")

            # TODO(baoloongmao): Add lazy memory allocator support for P2P mode
            # For now, keep the original P2P implementation
            assert metadata is not None
            shapes = metadata.get_shapes()
            dtypes = metadata.get_dtypes()

            paged_mem_allocator = PagedCpuGpuMemoryAllocator()
            chunk_size_bytes = _chunk_size_bytes(shapes, dtypes)
            origin_cpu_size_bytes = cpu_size_bytes
            align_cpu_size_bytes = (
                origin_cpu_size_bytes // chunk_size_bytes * chunk_size_bytes
            )
            logger.info(
                "Auto align cpu size bytes, origin: %s, aligned: %s, chunk size: %s",
                origin_cpu_size_bytes,
                align_cpu_size_bytes,
                chunk_size_bytes,
            )
            paged_mem_allocator.init_cpu_memory_allocator(
                align_cpu_size_bytes,
                shapes=shapes,
                dtypes=dtypes,
                fmt=MemoryFormat.KV_2LTD,  # TODO: remove this hardcode
                numa_mapping=numa_mapping,
            )
            return paged_mem_allocator
        else:
            extra_config = config.extra_config
            nixl_cpu_enabled = (
                extra_config is not None
                and extra_config.get("enable_nixl_storage")
                and config.nixl_buffer_device == "cpu"
            )

            if nixl_cpu_enabled:
                if preload_gib:
                    raise ValueError("preload_pool_size is unsupported with CPU NIXL")
                if metadata is None:
                    raise ValueError("metadata required for NIXL CPU mode")
                chunk_bytes = _chunk_size_bytes(
                    metadata.get_shapes(), metadata.get_dtypes()
                )
                aligned_size = (cpu_size_bytes // chunk_bytes) * chunk_bytes
                if aligned_size == 0:
                    raise ValueError(
                        f"max_local_cpu_size ({cpu_size_bytes} bytes) is smaller than "
                        f"one chunk ({chunk_bytes} bytes); cannot initialize NIXL CPU "
                        f"shared pool"
                    )
                if aligned_size != cpu_size_bytes:
                    logger.warning(
                        "max_local_cpu_size not a multiple of chunk size; "
                        "rounding down from %d to %d bytes for NIXL shared pool",
                        cpu_size_bytes,
                        aligned_size,
                    )
                return MixedMemoryAllocator(
                    aligned_size,
                    use_paging=True,
                    use_hugepages=use_hugepages,
                    numa_mapping=numa_mapping,
                    shapes=metadata.get_shapes(),
                    dtypes=metadata.get_dtypes(),
                    fmt=MemoryFormat.KV_2LTD,
                )

            # Check if io_uring is enabled for fixed buffer support
            io_engine = str(
                config.get_extra_config_value("rust_raw_block.io_engine", "") or ""
            ).lower()
            use_uring = (
                io_engine == "io_uring"
                or bool(
                    config.get_extra_config_value("rust_raw_block.use_iouring", False)
                )
                or bool(
                    config.get_extra_config_value("rust_raw_block.use_uring", False)
                )
            )

            # Check if lazy memory allocator should be enabled
            use_lazy = (
                config.enable_lazy_memory_allocator
                and cpu_size > config.lazy_memory_safe_size
            )
            if use_lazy:
                logger.warning(
                    "LazyMixedMemoryAllocator is temporarily unavailable; "
                    "falling back to MixedMemoryAllocator with full allocation. "
                    "Disable enable_lazy_memory_allocator or reduce "
                    "max_local_cpu_size to avoid large pinned allocations."
                )
            elif config.enable_lazy_memory_allocator:
                logger.info(
                    "LazyMixedMemoryAllocator is disabled because "
                    "cpu_size (%.2f GB) does not exceed "
                    "lazy_memory_safe_size "
                    "(%.2f GB). "
                    "Using MixedMemoryAllocator instead.",
                    cpu_size,
                    config.lazy_memory_safe_size,
                )

            # For io_uring, use paged memory allocator so that fixed buffer support
            # can be enabled
            if use_uring and metadata is not None:
                if preload_gib:
                    raise ValueError("preload_pool_size is unsupported with io_uring")
                shapes = metadata.get_shapes()
                dtypes = metadata.get_dtypes()
                # Determine memory format based on layerwise and blending settings
                if config.use_layerwise:
                    if config.enable_blending:
                        fmt = MemoryFormat.KV_2TD
                    else:
                        fmt = MemoryFormat.KV_T2D
                else:
                    fmt = MemoryFormat.KV_2LTD

                # Calculate chunk size for alignment
                chunk_size_bytes = _chunk_size_bytes(shapes, dtypes)
                origin_cpu_size_bytes = cpu_size_bytes
                # Align cpu_size_bytes to be a multiple of chunk_size_bytes
                align_cpu_size_bytes = (
                    origin_cpu_size_bytes // chunk_size_bytes * chunk_size_bytes
                )
                logger.info(
                    "LocalCPUBackend: using MixedMemoryAllocator with use_paging=True "
                    "for io_uring fixed buffer support. "
                    "Auto align cpu size bytes, origin: %s, "
                    "aligned: %s, chunk size: %s",
                    origin_cpu_size_bytes,
                    align_cpu_size_bytes,
                    chunk_size_bytes,
                )

                kwargs = {
                    "numa_mapping": numa_mapping,
                    "shapes": shapes,
                    "dtypes": dtypes,
                    "fmt": fmt,
                    **(
                        {"align_bytes": allocator_align_bytes}
                        if allocator_align_bytes is not None
                        else {}
                    ),
                }
                return MixedMemoryAllocator(
                    align_cpu_size_bytes,
                    use_paging=True,
                    use_hugepages=False,
                    **kwargs,
                )

            # A zero preload size keeps the legacy single allocator.
            pool_kwargs: dict[str, Any] = {
                "numa_mapping": numa_mapping,
                "use_hugepages": use_hugepages,
            }
            if allocator_align_bytes is not None:
                pool_kwargs["align_bytes"] = allocator_align_bytes
            else:
                pool_kwargs["config"] = config
            if preload_gib:
                preload_bytes = int(preload_gib * 1024**3)
                if preload_bytes <= 0 or preload_bytes >= cpu_size_bytes:
                    raise ValueError(
                        "preload_pool_size must be smaller than max_local_cpu_size"
                    )
                store_bytes = cpu_size_bytes - preload_bytes
                logger.info(
                    "LocalCPUBackend: hot cache split into store %d "
                    "bytes and preload %d bytes",
                    store_bytes,
                    preload_bytes,
                )
                self._split_pools = True
                self.preload_allocator = MixedMemoryAllocator(
                    preload_bytes, **pool_kwargs
                )
                return MixedMemoryAllocator(store_bytes, **pool_kwargs)
            return MixedMemoryAllocator(cpu_size_bytes, **pool_kwargs)

    @staticmethod
    def _is_power_of_two(value: int) -> bool:
        return value > 0 and (value & (value - 1)) == 0

    def _resolve_local_cpu_allocator_alignment(
        self, config: LMCacheEngineConfig
    ) -> Optional[int]:
        """
        Determine pinned-memory alignment for LocalCPUBackend allocator.

        Precedence:
        1) explicit override: extra_config["local_cpu.pinned_align_bytes"]
        2) rust raw block auto mode:
           - rust_raw_block.device_path is set
           - rust_raw_block.use_odirect is true or rust_raw_block.use_uring is true
           - rust_raw_block.align_local_cpu_allocator is true (default)
           -> use rust_raw_block.block_align
        3) None (use allocator default)
        """
        extra = config.extra_config or {}

        explicit_align = extra.get("local_cpu.pinned_align_bytes")
        if explicit_align is not None:
            align = int(explicit_align)
            if not self._is_power_of_two(align):
                raise ValueError(
                    "extra_config['local_cpu.pinned_align_bytes'] must be "
                    "a positive power of two"
                )
            return align

        rust_device_path = extra.get("rust_raw_block.device_path")
        rust_use_odirect = bool(extra.get("rust_raw_block.use_odirect", False))
        rust_io_engine = str(extra.get("rust_raw_block.io_engine", "") or "").lower()
        rust_use_uring = (
            rust_io_engine == "io_uring"
            or bool(extra.get("rust_raw_block.use_iouring", False))
            or bool(extra.get("rust_raw_block.use_uring", False))
        )
        rust_auto_align = bool(
            extra.get("rust_raw_block.align_local_cpu_allocator", True)
        )

        if not rust_device_path:
            return None

        # Alignment is needed if either O_DIRECT is set or io_uring is enabled
        if not rust_use_odirect and not rust_use_uring:
            return None

        # For non io_uring_case, respect the auto_align flag
        if not rust_use_uring and not rust_auto_align:
            return None

        rust_block_align = int(extra.get("rust_raw_block.block_align", 4096))
        if not self._is_power_of_two(rust_block_align):
            raise ValueError(
                "extra_config['rust_raw_block.block_align'] must be a power "
                "of two when O_DIRECT or io_uring alignment is enabled"
            )
        return rust_block_align

    @_lmcache_nvtx_annotate
    def allocate(
        self,
        shapes: Union[torch.Size, list[torch.Size]],
        dtypes: Union[torch.dtype, list[torch.dtype]],
        fmt: Optional[MemoryFormat] = None,
        eviction: bool = True,
        busy_loop: bool = True,
        purpose: AllocationPurpose = "store",
    ) -> Optional[MemoryObj]:
        """
        Allocate a memory object of shape and dtype
        evict if necessary. Storage manager should always call
        local_cpu_backend.allocate() to get memory objects
        regardless of whether local_cpu is True or False

        busy_loop should only be used for retrieve
        the reasoning is that:

        1. synchronous case
        - many stores happen concurrently (if they busy_loop, deadlock happens)
        - one retrieve at a time (okay to busy loop because stores will clear)

        2. asynchronous case
        - many stores happen concurrently (if they busy_loop, deadlock happens)
        - many retrieves happen concurrently
        (we use the async serializer to handle this)
        """
        logger.debug(
            "Allocating memory in local cpu backend with busy loop: %s purpose: %s",
            busy_loop,
            purpose,
        )
        if fmt is None:
            if self.layerwise:
                if self.enable_blending:
                    fmt = MemoryFormat.KV_2TD
                else:
                    fmt = MemoryFormat.KV_T2D
            else:
                fmt = MemoryFormat.KV_2LTD

        allocator = self._allocator_for(purpose)
        memory_obj = allocator.allocate(shapes, dtypes, fmt)
        if memory_obj is not None or not eviction:
            return memory_obj

        evict_keys_count = 0
        num_attempts = 0
        while True:
            # whether or not this request needs to wait or other requests
            wait_other_requests = True
            if self.use_hot:
                # TODO(Jiayi): optimize `num_candidates` with estimation.
                # Accurate estimation is hard due to fragmentation
                num_candidates = 1
                evict_keys = None
                with self.cpu_lock:
                    evict_keys = self._evict_keys(allocator, num_candidates)
                    if evict_keys:
                        # we can continue trying to evict from the hot_cache
                        # and don't need to wait for other requests yet
                        wait_other_requests = False
                        logger.debug(
                            "Evicting %d chunks from cpu memory", len(evict_keys)
                        )
                        # remove
                        self.batched_remove(evict_keys, force=False)
                        evict_keys_count += len(evict_keys)
                    else:
                        self.stats_monitor.update_local_cpu_evict_failed_count(
                            num_candidates
                        )

            if wait_other_requests:
                if not busy_loop:
                    logger.debug(
                        "Not busy looping because we are not immediately able to evict"
                    )
                    break

                # TODO: make time_to_wait a config
                time_to_wait = 0.1
                logger.warning(
                    "No eviction candidates found in local cpu backend. "
                    "Local cpu memory is under pressure. "
                    "Waiting for %s seconds before retrying.",
                    time_to_wait,
                )
                # self.memory_allocator.memcheck()
                # do not hold the lock during sleep
                time.sleep(time_to_wait)

            memory_obj = allocator.allocate(shapes, dtypes, fmt)
            if memory_obj is not None:
                break

            num_attempts += 1
            logger.debug(
                "Unable to allocate memory object after %d"
                " attempts of local cpu backend allocate()",
                num_attempts,
            )

        self.stats_monitor.update_local_cpu_evict_metrics(evict_keys_count)
        return memory_obj

    def _store_chunk_bytes(self) -> Optional[int]:
        """Bytes of one full chunk already sitting in the hot cache.

        Store chunks are uniform when partial chunks are not saved, so one
        resident object's physical size is the slot size ``allocate`` needs.
        """
        for memory_obj in self.hot_cache.values():
            size_of = getattr(memory_obj, "get_physical_size", None)
            if not callable(size_of):
                continue
            try:
                size = int(size_of())
            except Exception:
                logger.warning("Failed to read cached store chunk size", exc_info=True)
                continue
            if size > 0:
                return size
        return None

    def _aligned_slot_bytes(
        self, purpose: AllocationPurpose = "store"
    ) -> Optional[int]:
        """One chunk rounded up to the selected allocator's alignment."""
        chunk_bytes: Optional[int] = None
        if (
            self.metadata is not None
            or getattr(self, "_full_chunk_size_bytes", None) is not None
        ):
            try:
                chunk_bytes = int(self.get_full_chunk_size_bytes())
            except Exception:
                logger.warning("Failed to determine full chunk size", exc_info=True)
        if (chunk_bytes is None or chunk_bytes <= 0) and purpose == "store":
            chunk_bytes = self._store_chunk_bytes()
        if chunk_bytes is None or chunk_bytes <= 0:
            return None
        allocator = self._allocator_for(purpose)
        pin = getattr(allocator, "pin_allocator", allocator)
        address_manager = getattr(pin, "address_manager", None)
        align = getattr(allocator, "align_bytes", None)
        if not align:
            align = getattr(pin, "align_bytes", None)
        if align:
            return aligned_slot_bytes(chunk_bytes, int(align))
        compute = getattr(address_manager, "compute_aligned_size", None)
        if callable(compute):
            try:
                aligned = int(compute(chunk_bytes))
                if aligned >= chunk_bytes:
                    return aligned
                logger.warning("Allocator returned an invalid aligned chunk size")
            except Exception:
                logger.warning("Failed to determine allocator alignment", exc_info=True)
        return None

    def _store_pool(self) -> MemoryAllocatorInterface:
        """Allocator D2H allocates from. One allocator when pools are not split."""
        if self._split_pools:
            return self.store_allocator
        return self.memory_allocator

    def _allocator_for(self, purpose: AllocationPurpose) -> MemoryAllocatorInterface:
        """Pick the pool for this allocate. One allocator ignores purpose."""
        validate_allocation_purpose(purpose)
        if not self._split_pools:
            return self.memory_allocator
        if purpose == "preload":
            return self.preload_allocator
        return self.store_allocator

    def _obj_in_allocator(
        self, memory_obj: MemoryObj, allocator: MemoryAllocatorInterface
    ) -> bool:
        """True when this hot-cache object lives in ``allocator``.

        A single allocator owns every object. Split pools compare
        ``parent_allocator``, which MixedMemoryAllocator sets at allocate.
        """
        if not self._split_pools:
            return True
        return getattr(memory_obj, "parent_allocator", None) is allocator

    def _evict_keys(
        self,
        allocator: MemoryAllocatorInterface,
        num_candidates: int,
        *,
        reserve: bool = True,
    ) -> list[CacheEngineKey]:
        """Evictable hot-cache keys whose memory is in ``allocator``.

        In-flight disk writes have ref_count greater than 1, so ``can_evict``
        is false and they stay. The other pool is not a victim source.
        """
        if num_candidates <= 0:
            return []
        candidates = self.hot_cache
        if self._split_pools:
            candidates = {
                key: obj
                for key, obj in self.hot_cache.items()
                if self._obj_in_allocator(obj, allocator)
            }
        select = self.cache_policy.get_evict_candidates
        if not reserve:
            peek = getattr(self.cache_policy, "peek_evict_candidates", None)
            if callable(peek):
                select = peek
        return select(candidates, num_candidates=num_candidates)

    def _read_free_blocks(
        self, allocator: MemoryAllocatorInterface
    ) -> tuple[Optional[Iterable[_FreeSpan]], Optional[AbstractContextManager[object]]]:
        """Free address list, or None when this allocator does not expose one."""
        pin = getattr(allocator, "pin_allocator", allocator)
        address_manager = getattr(pin, "address_manager", None)
        free_blocks = getattr(address_manager, "_explicit_list", None)
        if free_blocks is None:
            return None, None
        return free_blocks, getattr(address_manager, "_lock", None)

    def _pool_allocatable_slots(
        self, allocator: MemoryAllocatorInterface, aligned_bytes: int
    ) -> Optional[int]:
        """Return one-chunk slots across free spans, or None if unavailable."""
        free_blocks, lock = self._read_free_blocks(allocator)
        if free_blocks is None or lock is None:
            return None
        with lock:
            return aligned_free_slot_count(free_blocks, aligned_bytes)

    def allocatable_bytes(
        self, allocator: MemoryAllocatorInterface, aligned_bytes: int
    ) -> Optional[int]:
        """Count bytes usable for individually allocated chunks in a pool.

        Args:
            allocator: Allocator whose free spans are inspected.
            aligned_bytes: Size of one chunk including allocator alignment.

        Returns:
            Usable bytes across spans, ignoring fragments smaller than a
            chunk; None if the size is non-positive or spans are unavailable.

        Raises:
            Exception: Propagates errors while inspecting allocator spans.
        """
        if aligned_bytes <= 0:
            return None
        stats = self._pool_allocatable_slots(allocator, aligned_bytes)
        if stats is None:
            return None
        return int(stats) * int(aligned_bytes)

    def host_allocatable_bytes(self, aligned_bytes: int) -> Optional[int]:
        """Bytes a disk GET can pin. Split pools use the preload allocator."""
        return self.allocatable_bytes(self._allocator_for("preload"), aligned_bytes)

    def aligned_store_slot_bytes(self) -> int:
        """One store chunk, aligned. Zero when the size cannot be known."""
        size = self._aligned_slot_bytes()
        if size is None or size <= 0:
            return 0
        return int(size)

    def aligned_preload_slot_bytes(self) -> Optional[int]:
        """Bytes needed for a full chunk in the preload allocator, if known."""
        return self._aligned_slot_bytes("preload")

    def _aligned_free_slots(self, aligned_bytes: int) -> Optional[int]:
        """Sum of aligned chunks across free spans of the store pool.

        ``None`` means the free list or its lock is unavailable. Admission
        then falls back to the ordinary allocation path.
        A hole smaller than one aligned chunk contributes nothing.
        """
        if aligned_bytes <= 0:
            return None
        return self._pool_allocatable_slots(self._store_pool(), aligned_bytes)

    def supports_store_admission(self) -> bool:
        return self.use_hot and self._split_pools

    @_lmcache_nvtx_annotate
    def ensure_free_chunks(
        self,
        num_chunks: int,
        span_bytes: int = 0,
    ) -> Optional[int]:
        """Reclaim the store pool until this step has enough chunk slots.

        ``span_bytes`` is one aligned chunk. ``store`` allocates one chunk at
        a time, so a slot is one hole of at least that size, and several holes
        add. Reclaim continues while the sum of those slots is below
        ``num_chunks``. Raw free bytes are not the stop condition: a 7-chunk
        hole plus fragments still short of the budget keeps evicting.
        Victims are ``can_evict`` objects in the store pool only. Pinned
        objects and in-flight disk writes stay. Returns how many one-chunk
        allocations fit afterwards, which may be less than ``num_chunks``.
        No sleep. An unavailable free list returns None.
        """
        if not self.use_hot:
            return None
        aligned_bytes = self._aligned_slot_bytes()
        if aligned_bytes is None:
            return None
        # One slot is one chunk. The caller's span is that size when known.
        slot_bytes = span_bytes if span_bytes > 0 else aligned_bytes

        store_pool = self._store_pool()
        evicted = 0
        slot_count = 0
        while True:
            stats = self._pool_allocatable_slots(store_pool, slot_bytes)
            if stats is None:
                return None
            slot_count = stats
            if num_chunks <= 0 or slot_count >= num_chunks:
                break
            with self.cpu_lock:
                evict_keys = self._evict_keys(
                    store_pool, min(64, max(1, num_chunks - slot_count))
                )
                if not evict_keys:
                    self.stats_monitor.update_local_cpu_evict_failed_count(
                        max(num_chunks, 1)
                    )
                    break
                # force=False keeps lookup pins. can_evict already skipped
                # pinned and in-flight objects, and remove() does not take
                # cpu_lock again when force is false.
                removed = self.batched_remove(evict_keys, force=False)
            if removed <= 0:
                self.stats_monitor.update_local_cpu_evict_failed_count(
                    max(num_chunks, 1)
                )
                break
            evicted += removed

        if evicted:
            self.stats_monitor.update_local_cpu_evict_metrics(evicted)
            logger.debug(
                "Pre-evicted %d chunks from the store pool for a %d slot store",
                evicted,
                num_chunks,
            )
        stats = self._pool_allocatable_slots(store_pool, slot_bytes)
        if stats is None:
            return None
        return stats

    @_lmcache_nvtx_annotate
    def batched_allocate(
        self,
        shapes: Union[torch.Size, list[torch.Size]],
        dtypes: Union[torch.dtype, list[torch.dtype]],
        batch_size: int,
        fmt: Optional[MemoryFormat] = None,
        eviction: bool = True,
        busy_loop: bool = True,
        purpose: AllocationPurpose = "store",
    ) -> Optional[List[MemoryObj]]:
        """
        Batched allocate `batch_size` memory objects of shape and dtype
        evict if necessary. Storage manager should always call
        local_cpu_backend.allocate() to get memory objects
        regardless of whether local_cpu is True or False

        busy_loop should only be used for retrieve
        the reasoning is that:

        1. synchronous case
        - many stores happen concurrently (if they busy_loop, deadlock happens)
        - one retrieve at a time (okay to busy loop because stores will clear)

        2. asynchronous case
        - many stores happen concurrently (if they busy_loop, deadlock happens)
        - many retrieves happen concurrently
        (we use the async serializer to handle this)
        """
        logger.debug(
            "Batched allocating memory in local cpu backend with busy loop: %s "
            "purpose: %s",
            busy_loop,
            purpose,
        )
        if fmt is None:
            if self.layerwise:
                if self.enable_blending:
                    fmt = MemoryFormat.KV_2TD
                else:
                    fmt = MemoryFormat.KV_T2D
            else:
                fmt = MemoryFormat.KV_2LTD

        allocator = self._allocator_for(purpose)
        memory_objs = allocator.batched_allocate(shapes, dtypes, batch_size, fmt)

        if memory_objs is not None or not eviction:
            return memory_objs

        assert isinstance(allocator, MixedMemoryAllocator)

        evict_keys_count = 0
        num_attempts = 0
        while True:
            wait_other_requests = True
            if self.use_hot:
                # TODO(Jiayi): optimize `num_candidates` with estimation.
                # Accurate estimation is hard due to fragmentation
                num_candidates = min(64, max(1, len(self.hot_cache)))
                evict_keys = None
                with self.cpu_lock:
                    evict_keys = self._evict_keys(
                        allocator, num_candidates, reserve=False
                    )

                    # HACK: We assume batch_size=num_layers here.
                    # FIXME: We also assume if the one layer's ref_count > 1 or pinned,
                    # then the other layers are also ref_count > 1 or
                    # pinned in the cpu memory. This might not be true.
                    if evict_keys:
                        for evict_key in evict_keys:
                            evict_key_all_layer = evict_key.split_layers(batch_size)

                            # TODO(Jiayi): batched allocate is not supported through
                            # `batched_remove`. Therefore, features like usage tracking
                            # is not supported.
                            old_mem_objs: list[MemoryObj] = []
                            for key in evict_key_all_layer:
                                old_mem_obj = self.hot_cache.get(key)
                                if (
                                    old_mem_obj is None
                                    or not old_mem_obj.can_evict
                                    or not self._obj_in_allocator(
                                        old_mem_obj, allocator
                                    )
                                ):
                                    old_mem_objs = []
                                    break
                                old_mem_objs.append(old_mem_obj)

                            if not old_mem_objs:
                                continue

                            wait_other_requests = False
                            evict_keys_count += len(old_mem_objs)
                            for key in evict_key_all_layer:
                                self.cache_policy.update_on_force_evict(key)
                                self.hot_cache.pop(key, None)

                            allocator.batched_free(old_mem_objs)

                            logger.debug(
                                "Evicting %d chunks from cpu memory", len(old_mem_objs)
                            )
                            break
                    if wait_other_requests:
                        self.stats_monitor.update_local_cpu_evict_failed_count(
                            num_candidates
                        )

            if wait_other_requests:
                if not busy_loop:
                    logger.debug(
                        "Not busy looping because we are not immediately able to evict"
                    )
                    break

                # TODO: make time_to_wait a config
                time_to_wait = 0.1
                logger.warning(
                    "No eviction candidates found in local cpu backend. "
                    "Local cpu memory is under pressure. "
                    "Waiting for %s seconds before retrying.",
                    time_to_wait,
                )
                # self.memory_allocator.memcheck()
                # do not hold the lock during sleep
                time.sleep(time_to_wait)

            memory_objs = allocator.batched_allocate(shapes, dtypes, batch_size, fmt)
            if memory_objs is not None:
                break

            num_attempts += 1
            logger.debug(
                "Unable to allocate memory object after %d"
                " attempts of local cpu backend batched_allocate()",
                num_attempts,
            )
        self.stats_monitor.update_local_cpu_evict_metrics(evict_keys_count)
        return memory_objs

    def get_full_chunk_size_bytes(self) -> int:
        cached = getattr(self, "_full_chunk_size_bytes", None)
        if cached is not None:
            return int(cached)
        assert self.metadata is not None, (
            "metadata required for chunk budget calculation"
        )

        chunk_tokens = self.config.chunk_size
        # already accounted for parallelism
        kv_shape = (
            self.metadata.kv_shape
        )  # [num_layers, kv_size, chunk_size, num_heads, head_size]
        num_layers = kv_shape[0]
        kv_size = kv_shape[1]  # 1 for MLA, 2 for regular
        # per gpu
        num_heads = kv_shape[3]
        head_size = kv_shape[4]
        hidden_dim = num_heads * head_size
        dtype_size = self.metadata.kv_dtype.itemsize

        if self.layerwise:
            # layerwise: [chunk_tokens, kv_size, hidden_dim]
            chunk_bytes = chunk_tokens * kv_size * hidden_dim * dtype_size
        else:
            # full: [kv_size, num_layers, chunk_tokens, hidden_dim]
            chunk_bytes = kv_size * num_layers * chunk_tokens * hidden_dim * dtype_size
        logger.debug(
            "Stats received: num_layers=%s, kv_size=%s, "
            "chunk_tokens=%s, head_dim=%s, "
            "dtype_size=%s, "
            "hidden_dim=%s",
            num_layers,
            kv_size,
            chunk_tokens,
            head_size,
            dtype_size,
            hidden_dim,
        )
        logger.debug("Calculated bytes per chunk per rank: %s", chunk_bytes)
        self._full_chunk_size_bytes = int(chunk_bytes)
        return int(chunk_bytes)

    def calculate_chunk_budget(self) -> int:
        """
        Calculate the maximum number of chunks that can be allocated concurrently
        without causing memory deadlocks in the async loading system.

        Returns:
            int: The estimated chunk budget for concurrent allocations
        """
        total_memory = int(self.config.max_local_cpu_size * 1024**3)
        chunk_bytes = self.get_full_chunk_size_bytes()
        # add alignment overhead
        # (MixedMemoryAllocator uses TensorMemoryAllocator with 4KB alignment)
        assert hasattr(self.memory_allocator, "align_bytes")
        alignment = self.memory_allocator.align_bytes
        aligned_chunk_bytes = ((chunk_bytes + alignment - 1) // alignment) * alignment

        # calculate budget with safety margin
        max_chunks = total_memory // aligned_chunk_bytes

        return max_chunks

    def get_keys(self) -> List[CacheEngineKey]:
        """
        array ordering of keys from LRU to MRU
        """
        with self.cpu_lock:
            return list(self.hot_cache.keys())

    def clear(self) -> int:
        """Remove every evictable entry from the hot cache.

        Entries that are pinned or still referenced by a reader are kept.

        Returns:
            The number of tokens removed. Returns 0 when the hot cache is
            disabled (``local_cpu`` is False).
        """
        if not self.use_hot:
            return 0
        clear_keys = []
        num_cleared_tokens = 0
        with self.cpu_lock:
            for key in self.hot_cache:
                memory_obj = self.hot_cache[key]
                if not memory_obj.can_evict:
                    continue
                clear_keys.append(key)
                num_cleared_tokens += memory_obj.get_num_tokens()

        # TODO(Jiayi): might not be accurate if we don't calculate
        # `num_cleared_token` and remove the keys in an atomic way.
        self.batched_remove(clear_keys)

        return num_cleared_tokens

    def get_allocator_backend(self):
        return self

    def get_memory_allocator(self):
        return self.memory_allocator

    def close(self) -> None:
        lock = getattr(self, "cpu_lock", None)
        if lock is not None:
            with lock:
                if getattr(self, "_rollback_release_inflight", 0):
                    raise RuntimeError("Cannot close during CPU rollback handoff")
        queue = getattr(self, "prefetch_release_queue", None)
        if queue is not None and not queue.retry():
            raise RuntimeError("Cannot close with failed prefetch releases")
        if self.batched_msg_sender is not None:
            self.batched_msg_sender.close()
        closed: set[int] = set()
        for alloc in (
            getattr(self, "memory_allocator", None),
            getattr(self, "store_allocator", None),
            getattr(self, "preload_allocator", None),
        ):
            if alloc is None or id(alloc) in closed:
                continue
            closed.add(id(alloc))
            closer = getattr(alloc, "close", None)
            if callable(closer):
                closer()
        self.clear()
