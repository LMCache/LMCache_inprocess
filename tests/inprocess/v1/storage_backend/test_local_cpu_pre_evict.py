# SPDX-License-Identifier: Apache-2.0
"""Hot-cache slots are freed once for a store batch, before per-chunk allocate."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import logging

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.observability import LMCStatsMonitor
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.storage_backend.local_cpu_backend import (
    LocalCPUBackend,
    aligned_free_slot_count,
    aligned_savable_tokens,
    chunks_for_save_batch,
)
from lmcache.v1.memory_allocators.mixed_memory_allocator import MixedMemoryAllocator

_SHAPE = torch.Size([2, 16, 8, 128])
_DTYPE = torch.bfloat16


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("source", ["allocator", "pin", "address_manager"])
def test_preload_and_store_use_their_allocator_alignment(split, source):
    def allocator(align):
        if source == "allocator":
            return SimpleNamespace(align_bytes=align)
        if source == "pin":
            return SimpleNamespace(pin_allocator=SimpleNamespace(align_bytes=align))
        return SimpleNamespace(
            pin_allocator=SimpleNamespace(
                address_manager=SimpleNamespace(
                    compute_aligned_size=lambda size: (
                        (size + align - 1) // align * align
                    )
                )
            )
        )

    backend = LocalCPUBackend.__new__(LocalCPUBackend)
    backend.metadata = object()
    backend.get_full_chunk_size_bytes = lambda: 100
    backend.memory_allocator = allocator(64)
    backend.store_allocator = backend.memory_allocator
    backend.preload_allocator = allocator(256)
    backend._split_pools = split
    assert backend.aligned_store_slot_bytes() == 128
    assert backend.aligned_preload_slot_bytes() == (256 if split else 128)

    # First Party
    from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager

    manager = StorageManager.__new__(StorageManager)
    manager.local_cpu_backend = backend
    assert manager._aligned_chunk_bytes() == (256 if split else 128)


def test_preload_alignment_unknown_returns_none():
    backend = LocalCPUBackend.__new__(LocalCPUBackend)
    backend.metadata = None
    # A resident partial store object is not a reliable full preload chunk.
    backend._store_chunk_bytes = lambda: 32
    assert backend.aligned_preload_slot_bytes() is None


@pytest.mark.parametrize("compute", [None, lambda size: 0, lambda size: 1 / 0])
def test_unavailable_public_alignment_is_unknown(compute):
    backend = LocalCPUBackend.__new__(LocalCPUBackend)
    backend.metadata = object()
    backend.get_full_chunk_size_bytes = lambda: 100
    backend._split_pools = False
    backend.memory_allocator = SimpleNamespace(
        pin_allocator=SimpleNamespace(
            address_manager=SimpleNamespace(compute_aligned_size=compute, _align=64)
        )
    )
    assert backend.aligned_store_slot_bytes() == 0
    assert backend.aligned_preload_slot_bytes() is None


def test_free_slots_without_allocator_lock_are_unknown():
    class UnreadableFreeList:
        def __iter__(self):
            raise AssertionError("must not inspect an unlocked free list")

    backend = LocalCPUBackend.__new__(LocalCPUBackend)
    backend._split_pools = False
    backend.memory_allocator = SimpleNamespace(
        pin_allocator=SimpleNamespace(
            address_manager=SimpleNamespace(_explicit_list=UnreadableFreeList())
        )
    )
    assert backend._pool_allocatable_slots(backend.memory_allocator, 64) is None
    assert backend._aligned_free_slots(64) is None
    assert backend.host_allocatable_bytes(64) is None


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_unknown_allocation_purpose_never_allocates(split, batched):
    backend, store = _backend(1 << 20)
    preload = MixedMemoryAllocator(1 << 20)
    backend._split_pools = split
    backend.store_allocator = store
    backend.preload_allocator = preload
    try:
        before_store = backend._pool_allocatable_slots(store, 4096)
        before_preload = backend._pool_allocatable_slots(preload, 4096)
        with pytest.raises(ValueError, match="Unknown allocation purpose"):
            if batched:
                backend.batched_allocate(_SHAPE, _DTYPE, 1, purpose="prelaod")
            else:
                backend.allocate(_SHAPE, _DTYPE, purpose="prelaod")
        assert backend._pool_allocatable_slots(store, 4096) == before_store
        assert backend._pool_allocatable_slots(preload, 4096) == before_preload
    finally:
        store.close()
        preload.close()
        LMCStatsMonitor.DestroyInstance()


@pytest.mark.parametrize("batched", [False, True])
def test_manager_rejects_unknown_purpose_before_calling_backend(batched):
    # First Party
    from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager

    backend = SimpleNamespace(allocate=MagicMock(), batched_allocate=MagicMock())
    manager = StorageManager.__new__(StorageManager)
    manager.allocator_backend = backend
    with pytest.raises(ValueError, match="Unknown allocation purpose"):
        if batched:
            manager.batched_allocate(_SHAPE, _DTYPE, 1, purpose="prelaod")
        else:
            manager.allocate(_SHAPE, _DTYPE, purpose="prelaod")
    backend.allocate.assert_not_called()
    backend.batched_allocate.assert_not_called()


def _key(key_id: int) -> CacheEngineKey:
    return CacheEngineKey(
        model_name="test_model",
        world_size=1,
        worker_id=0,
        chunk_hash=key_id,
        dtype=_DTYPE,
    )


def _backend(pool_bytes: int) -> tuple[LocalCPUBackend, MixedMemoryAllocator]:
    config = LMCacheEngineConfig.from_defaults(
        chunk_size=256,
        local_cpu=True,
        lmcache_instance_id="pre_evict_test",
    )
    allocator = MixedMemoryAllocator(pool_bytes)
    backend = LocalCPUBackend(config=config, memory_allocator=allocator)
    return backend, allocator


def _fill(backend: LocalCPUBackend) -> list:
    """Allocate until the pinned pool cannot hold another chunk."""
    resident = []
    while True:
        memory_obj = backend.allocate(_SHAPE, _DTYPE, eviction=False)
        if memory_obj is None:
            break
        key = _key(len(resident))
        backend.submit_put_task(key, memory_obj)
        # submit_put_task takes its own ref. Drop the allocator ref so the
        # hot cache is the only owner and the chunk can be evicted.
        memory_obj.ref_count_down()
        resident.append(key)
    assert resident, "pool accepted no chunks"
    return resident


def _alloc_failures_during(callback) -> int:
    logger = logging.getLogger("lmcache")
    failures = []

    class _Handler(logging.Handler):
        def emit(self, record):
            if "Failed to allocate" in record.getMessage():
                failures.append(record)

    handler = _Handler(level=logging.WARNING)
    logger.addHandler(handler)
    previous = logger.level
    logger.setLevel(logging.WARNING)
    try:
        callback()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)
    return len(failures)


class _FreeBlock:
    def __init__(self, size: int) -> None:
        self.size = size


def test_chunks_for_save_batch_counts_all_chunks():
    """One 2048-token request is 8 chunks. A partial tail is not an extra chunk."""
    assert chunks_for_save_batch([2048], 256) == 8
    assert chunks_for_save_batch([2048, 1024, 0], 256) == 12
    assert chunks_for_save_batch([8192, 8192], 256) == 64
    assert chunks_for_save_batch([2000], 256) == 8
    assert chunks_for_save_batch([2, 2], 4) == 2
    assert chunks_for_save_batch([100], 0) == 0
    assert chunks_for_save_batch([], 256) == 0


def test_aligned_savable_tokens_drops_partial_tail_and_mismatched_slots():
    """Budget is whole chunks. 2000 tokens is 7 chunks, not ceil to 8."""
    assert (
        aligned_savable_tokens(2000, 0, 256, last_prefill=False, blending=False)
        == 7 * 256
    )
    assert (
        aligned_savable_tokens(2000, 0, 256, last_prefill=True, blending=False)
        == 7 * 256
    )
    # 300 aligns down to 256, leaving 7 chunks of a 2048-token request.
    assert (
        aligned_savable_tokens(2048, 300, 256, last_prefill=True, blending=False)
        == 7 * 256
    )
    assert (
        aligned_savable_tokens(
            2048, 0, 256, last_prefill=True, blending=False, slot_count=100
        )
        == 0
    )


def test_aligned_free_slot_count_ignores_fragments():
    """A hole smaller than one aligned chunk is not a free slot."""
    aligned = 8192
    blocks = [
        _FreeBlock(aligned - 1),
        _FreeBlock(aligned * 2 + 100),
        _FreeBlock(100),
    ]
    assert aligned_free_slot_count(blocks, aligned) == 2
    assert aligned_free_slot_count(blocks, 0) == 0


def test_ensure_free_chunks_on_a_full_pool_then_allocates():
    """A full pool evicts the requested slots in one pass.

    The following allocations must hit those slots. They must not log
    ``Failed to allocate``, which is the per-chunk miss this pass removes.
    """
    backend, allocator = _backend(2 * 1024 * 1024)
    try:
        resident = _fill(backend)
        assert len(resident) >= 8
        before = len(backend.hot_cache)
        free_slots = backend.ensure_free_chunks(8)
        assert free_slots == 8
        assert len(backend.hot_cache) == before - 8

        allocated = []

        def _allocate_eight():
            for _ in range(8):
                memory_obj = backend.allocate(_SHAPE, _DTYPE, eviction=False)
                assert memory_obj is not None
                allocated.append(memory_obj)

        assert _alloc_failures_during(_allocate_eight) == 0
        for memory_obj in allocated:
            memory_obj.ref_count_down()
    finally:
        allocator.close()
        LMCStatsMonitor.DestroyInstance()


def test_ensure_free_chunks_leaves_pinned_chunks():
    """Pinned hot-cache entries are not part of the free-slot budget."""
    backend, allocator = _backend(2 * 1024 * 1024)
    try:
        resident = _fill(backend)
        assert len(resident) >= 4
        pinned = resident[:2]
        for key in pinned:
            assert backend.hot_cache[key].pin()
        free_slots = backend.ensure_free_chunks(len(resident))
        assert free_slots == len(resident) - 2
        assert free_slots < len(resident)
        for key in pinned:
            assert key in backend.hot_cache
            assert backend.hot_cache[key].is_pinned
    finally:
        allocator.close()
        LMCStatsMonitor.DestroyInstance()


def test_ensure_free_chunks_does_not_evict_when_slots_are_free():
    """Already-free slots cover the batch, so the hot cache stays."""
    backend, allocator = _backend(4 * 1024 * 1024)
    try:
        memory_obj = backend.allocate(_SHAPE, _DTYPE, eviction=False)
        assert memory_obj is not None
        key = _key(0)
        backend.submit_put_task(key, memory_obj)
        memory_obj.ref_count_down()
        free_slots = backend.ensure_free_chunks(8)
        assert free_slots >= 8
        assert key in backend.hot_cache
        assert len(backend.hot_cache) == 1
    finally:
        allocator.close()
        LMCStatsMonitor.DestroyInstance()


def test_allocatable_slots_add_holes_and_ignore_fragments():
    """Two holes of three chunks are six slots. A fragment smaller than one is zero."""
    aligned = 8192
    blocks = [
        _FreeBlock(aligned * 3),
        _FreeBlock(aligned * 3),
        _FreeBlock(aligned - 1),
    ]
    assert aligned_free_slot_count(blocks, aligned) == 6
    assert aligned_free_slot_count([_FreeBlock(aligned - 1)], aligned) == 0
    assert aligned_free_slot_count(blocks, 0) == 0


def test_disk_budget_counts_preload_slots_not_store_free_bytes():
    """A disk GET is budgeted from the preload pool's one-chunk holes.

    Filling the store pool does not change that number. A fragment smaller
    than one chunk is not part of it.
    """
    chunk = 65536
    config = LMCacheEngineConfig.from_defaults(
        chunk_size=256,
        local_cpu=True,
        lmcache_instance_id="pre_evict_preload_budget",
    )
    store = MixedMemoryAllocator(1 << 20)
    preload = MixedMemoryAllocator(chunk * 2 + 4096)
    backend = LocalCPUBackend(config=config, memory_allocator=store)
    backend.preload_allocator = preload
    backend.store_allocator = store
    backend._split_pools = True
    backend._full_chunk_size_bytes = chunk
    try:
        before = backend.host_allocatable_bytes(chunk)
        stats = backend._pool_allocatable_slots(preload, chunk)
        assert stats is not None and before is not None
        assert stats == 2
        assert before == 2 * chunk
        store_obj = backend.allocate(_SHAPE, _DTYPE, eviction=False, purpose="store")
        assert store_obj is not None
        assert backend.host_allocatable_bytes(chunk) == before
        store_obj.ref_count_down()

        # Standard
        import sys

        pkg = sys.modules.get("lmcache.inprocess.v1.storage_backend")
        if pkg is not None:
            if not hasattr(pkg, "CreateStorageBackends"):
                pkg.CreateStorageBackends = None
            if not hasattr(pkg, "is_cuda_worker"):
                pkg.is_cuda_worker = lambda metadata: False
        # First Party
        from lmcache.inprocess.v1.storage_backend.storage_manager import (
            StorageManager,
        )

        manager = StorageManager.__new__(StorageManager)
        manager.local_cpu_backend = backend
        assert manager._preload_allocatable_bytes() == before
    finally:
        store.close()
        preload.close()
        LMCStatsMonitor.DestroyInstance()


def test_preload_allocate_does_not_shrink_the_store_pool():
    """With two allocators, a preload allocate leaves the store free list."""
    config = LMCacheEngineConfig.from_defaults(
        chunk_size=256,
        local_cpu=True,
        lmcache_instance_id="pre_evict_split",
    )
    store = MixedMemoryAllocator(1 << 20)
    preload = MixedMemoryAllocator(1 << 20)
    backend = LocalCPUBackend(config=config, memory_allocator=store)
    backend.preload_allocator = preload
    backend.store_allocator = store
    backend._split_pools = True
    try:
        before = backend._pool_allocatable_slots(store, 4096)
        memory_obj = backend.allocate(_SHAPE, _DTYPE, eviction=False, purpose="preload")
        assert memory_obj is not None
        assert getattr(memory_obj, "parent_allocator", None) is preload
        after = backend._pool_allocatable_slots(store, 4096)
        assert after == before
        preload_after = backend._pool_allocatable_slots(preload, 4096)
        assert preload_after is not None and before is not None
        assert preload_after < before
        memory_obj.ref_count_down()
    finally:
        store.close()
        preload.close()
        LMCStatsMonitor.DestroyInstance()


def test_store_watermark_does_not_evict_preload_objects():
    """Reclaim for D2H only removes can_evict objects that live in the store pool."""
    config = LMCacheEngineConfig.from_defaults(
        chunk_size=256,
        local_cpu=True,
        lmcache_instance_id="pre_evict_split_evict",
    )
    store = MixedMemoryAllocator(256 * 1024)
    preload = MixedMemoryAllocator(1 << 20)
    backend = LocalCPUBackend(config=config, memory_allocator=store)
    backend.preload_allocator = preload
    backend.store_allocator = store
    backend._split_pools = True
    try:
        store_keys = _fill(backend)
        assert store_keys
        preload_obj = backend.allocate(
            _SHAPE, _DTYPE, eviction=False, purpose="preload"
        )
        assert preload_obj is not None
        preload_key = _key(10_000)
        backend.submit_put_task(preload_key, preload_obj)
        preload_obj.ref_count_down()
        backend.ensure_free_chunks(len(store_keys) + 1)
        assert preload_key in backend.hot_cache
        assert (
            getattr(backend.hot_cache[preload_key], "parent_allocator", None) is preload
        )
    finally:
        store.close()
        preload.close()
        LMCStatsMonitor.DestroyInstance()


def test_single_allocator_purpose_shares_the_pool():
    """purpose does nothing when the backend was given one allocator."""
    backend, allocator = _backend(1 << 20)
    try:
        before = backend._pool_allocatable_slots(allocator, 4096)
        memory_obj = backend.allocate(_SHAPE, _DTYPE, eviction=False, purpose="preload")
        assert memory_obj is not None
        after = backend._pool_allocatable_slots(allocator, 4096)
        assert before is not None and after is not None
        assert after < before
        memory_obj.ref_count_down()
    finally:
        allocator.close()
        LMCStatsMonitor.DestroyInstance()


def test_inflight_store_is_not_reclaimed_by_the_watermark():
    """A store object with ref_count > 1 stays. The watermark cannot take it."""
    backend, allocator = _backend(2 * 1024 * 1024)
    try:
        resident = _fill(backend)
        assert len(resident) >= 4
        held = resident[0]
        backend.hot_cache[held].ref_count_up()
        try:
            backend.ensure_free_chunks(len(resident))
            assert held in backend.hot_cache
            assert not backend.hot_cache[held].can_evict
        finally:
            backend.hot_cache[held].ref_count_down()
    finally:
        allocator.close()
        LMCStatsMonitor.DestroyInstance()


def test_one_chunk_holes_add_up_and_admit_eight_allocs():
    """Separate one-chunk holes add. Eight later allocations fit without eviction.

    Every other chunk is freed and the rest are pinned, so the holes cannot
    be merged. ``store`` still allocates one chunk at a time, so the sum of
    those holes is the admission count.
    """
    backend, allocator = _backend(2 * 1024 * 1024)
    try:
        resident = _fill(backend)
        assert len(resident) >= 16
        for key in resident[::2]:
            assert backend.remove(key, force=True)
        for key in resident[1::2]:
            assert backend.hot_cache[key].pin()
        aligned = backend.aligned_store_slot_bytes()
        assert aligned > 0
        summed = backend._aligned_free_slots(aligned)
        slots = backend.ensure_free_chunks(8)
        assert summed is not None and summed >= 8
        assert slots == summed
        held = []
        for _ in range(8):
            memory_obj = backend.allocate(
                _SHAPE, _DTYPE, eviction=False, purpose="store"
            )
            assert memory_obj is not None
            held.append(memory_obj)
        for memory_obj in held:
            memory_obj.ref_count_down()
        for key in resident[1::2]:
            assert key in backend.hot_cache
    finally:
        allocator.close()
        LMCStatsMonitor.DestroyInstance()


def test_seven_free_chunks_keep_evicting_until_eight():
    """Seven free slots are short of an eight-slot step, so eviction continues."""
    backend, allocator = _backend(2 * 1024 * 1024)
    try:
        resident = _fill(backend)
        assert len(resident) >= 8
        for key in resident[:7]:
            assert backend.remove(key, force=True)
        before = len(backend.hot_cache)
        slots = backend.ensure_free_chunks(8)
        assert slots >= 8
        assert len(backend.hot_cache) < before
    finally:
        allocator.close()
        LMCStatsMonitor.DestroyInstance()


def test_watermark_reclaim_admits_store_when_the_slots_fit():
    """After reclaim, later one-chunk allocations fit in the returned slot count."""
    backend, allocator = _backend(2 * 1024 * 1024)
    try:
        resident = _fill(backend)
        assert len(resident) >= 4
        slot_bytes = backend.aligned_store_slot_bytes()
        span = backend.ensure_free_chunks(4, span_bytes=slot_bytes)
        assert span >= 4
        held = []
        for _ in range(4):
            memory_obj = backend.allocate(
                _SHAPE, _DTYPE, eviction=False, purpose="store"
            )
            assert memory_obj is not None
            held.append(memory_obj)
        for memory_obj in held:
            memory_obj.ref_count_down()
    finally:
        allocator.close()
        LMCStatsMonitor.DestroyInstance()


def test_ensure_free_chunks_returns_unknown_when_the_free_list_is_hidden():
    """An unavailable free list must not be mistaken for an empty pool."""
    backend, allocator = _backend(2 * 1024 * 1024)
    try:
        _fill(backend)
        before = len(backend.hot_cache)

        class _BareAllocator:
            pass

        backend.memory_allocator = _BareAllocator()
        assert backend.ensure_free_chunks(4) is None
        assert len(backend.hot_cache) == before
    finally:
        allocator.close()
        LMCStatsMonitor.DestroyInstance()


def test_large_store_admission_reclaims_multiple_batches():
    backend, store = _backend(8 * 1024 * 1024)
    preload = MixedMemoryAllocator(1 << 20)
    backend.store_allocator = store
    backend.preload_allocator = preload
    backend._split_pools = True
    allocated = []
    try:
        assert len(_fill(backend)) >= 65
        preload_obj = backend.allocate(
            _SHAPE, _DTYPE, eviction=False, purpose="preload"
        )
        assert preload_obj is not None
        preload_key = _key(10000)
        backend.submit_put_task(preload_key, preload_obj)
        preload_obj.ref_count_down()
        engine = SimpleNamespace(
            storage_manager=SimpleNamespace(allocator_backend=backend),
            config=SimpleNamespace(
                split_metadata_lookup=True, enable_async_loading=True
            ),
        )
        free = LMCacheEngine.pre_evict_for_save(engine, 65)
        assert free is not None and free >= 65
        for _ in range(65):
            obj = backend.allocate(_SHAPE, _DTYPE, eviction=False, purpose="store")
            assert obj is not None
            allocated.append(obj)
        assert preload_key in backend.hot_cache
    finally:
        for obj in allocated:
            obj.ref_count_down()
        store.close()
        preload.close()
        LMCStatsMonitor.DestroyInstance()


@pytest.mark.parametrize("pin_second_group", [False, True])
def test_lfu_batch_eviction_retains_unselected_or_pinned_groups(pin_second_group):
    config = LMCacheEngineConfig.from_defaults(
        chunk_size=256,
        local_cpu=True,
        use_layerwise=True,
        cache_policy="LFU",
        lmcache_instance_id="lfu_batch_policy",
    )
    allocator = MixedMemoryAllocator(6 * 65536)
    backend = LocalCPUBackend(config=config, memory_allocator=allocator)
    groups = [_key(index).split_layers(2) for index in range(3)]
    allocated = []
    try:
        for group in groups:
            for key in group:
                obj = backend.allocate(_SHAPE, _DTYPE, eviction=False)
                assert obj is not None
                backend.submit_put_task(key, obj)
                obj.ref_count_down()
        assert backend.pin(groups[0][1])
        if pin_second_group:
            assert backend.pin(groups[1][1])
            assert backend.pin(groups[2][1])
        before = dict(backend.cache_policy.key_to_freq)
        allocated = backend.batched_allocate(_SHAPE, _DTYPE, 2, busy_loop=False) or []
        if pin_second_group:
            assert not allocated
            assert backend.cache_policy.key_to_freq == before
            assert all(key in backend.hot_cache for group in groups for key in group)
        else:
            assert len(allocated) == 2
            assert all(key in backend.hot_cache for key in groups[0])
            assert all(key not in backend.hot_cache for key in groups[1])
            assert all(key in backend.cache_policy.key_to_freq for key in groups[0])
            assert all(key not in backend.cache_policy.key_to_freq for key in groups[1])
            assert all(key in backend.hot_cache for key in groups[2])
            assert all(key in backend.cache_policy.key_to_freq for key in groups[2])
        # A surviving key must still be usable by LFU on a cache hit.
        assert backend.contains(groups[0][0])
    finally:
        for obj in allocated:
            obj.ref_count_down()
        for group in groups:
            for key in group:
                if key in backend.hot_cache:
                    backend.remove(key, force=True)
        allocator.close()
        LMCStatsMonitor.DestroyInstance()


def test_lfu_peek_preserves_frequency_and_get_commits_selection():
    # First Party
    from lmcache.inprocess.v1.storage_backend.cache_policy.lfu import LFUCachePolicy

    policy = LFUCachePolicy()
    first, second = _key(1), _key(2)
    cache = {
        first: SimpleNamespace(can_evict=True),
        second: SimpleNamespace(can_evict=True),
    }
    policy.update_on_put(first)
    policy.update_on_put(second)
    policy.update_on_hit(second, cache)
    original = dict(policy.key_to_freq)
    assert policy.peek_evict_candidates(cache, 2) == [first, second]
    assert policy.key_to_freq == original
    assert policy.get_evict_candidates(cache, 1) == [first]
    assert policy.key_to_freq == {second: original[second]}


@pytest.mark.parametrize("scenario", ["missing", "other_pool"])
def test_lfu_batch_skips_incomplete_or_cross_pool_group_without_losing_state(scenario):
    config = LMCacheEngineConfig.from_defaults(
        chunk_size=256,
        local_cpu=True,
        use_layerwise=True,
        cache_policy="LFU",
        lmcache_instance_id="lfu_batch_split_policy",
    )
    store = MixedMemoryAllocator(5 * 65536)
    preload = MixedMemoryAllocator(65536)
    backend = LocalCPUBackend(config=config, memory_allocator=store)
    backend._split_pools = True
    backend.store_allocator = store
    backend.preload_allocator = preload
    groups = [_key(index).split_layers(2) for index in range(3)]
    allocated = []
    try:
        for group_index, group in enumerate(groups):
            for layer, key in enumerate(group):
                if group_index == 0 and layer == 1 and scenario == "missing":
                    continue
                purpose = "preload" if group_index == 0 and layer == 1 else "store"
                obj = backend.allocate(_SHAPE, _DTYPE, eviction=False, purpose=purpose)
                assert obj is not None
                backend.submit_put_task(key, obj)
                obj.ref_count_down()
        retained = set(backend.hot_cache) - set(groups[1])
        before = dict(backend.cache_policy.key_to_freq)
        allocated = backend.batched_allocate(_SHAPE, _DTYPE, 2, busy_loop=False) or []
        assert len(allocated) == 2
        assert all(key not in backend.hot_cache for key in groups[1])
        assert set(backend.hot_cache) == retained
        assert backend.cache_policy.key_to_freq == {
            key: before[key] for key in retained
        }
        assert backend.contains(groups[0][0])
    finally:
        for obj in allocated:
            obj.ref_count_down()
        for key in list(backend.hot_cache):
            backend.remove(key, force=True)
        store.close()
        preload.close()
        LMCStatsMonitor.DestroyInstance()
