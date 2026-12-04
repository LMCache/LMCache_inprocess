# SPDX-License-Identifier: Apache-2.0
# Third Party
import pytest

# First Party
from lmcache.inprocess.observability import LMCStatsMonitor
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.v1.memory_allocators.mixed_memory_allocator import MixedMemoryAllocator
from tests.inprocess.v1.storage_backend.test_local_cpu_pre_evict import (
    _DTYPE,
    _SHAPE,
    _key,
)


@pytest.mark.parametrize(
    "policy,victim", [("LRU", 1), ("MRU", 0), ("FIFO", 0), ("LFU", 1)]
)
@pytest.mark.parametrize("pre_evict", [False, True])
def test_split_pool_uses_configured_eviction_policy(policy, victim, pre_evict):
    config = LMCacheEngineConfig.from_defaults(local_cpu=True, cache_policy=policy)
    store = MixedMemoryAllocator(3 * 65536)
    preload = MixedMemoryAllocator(65536)
    backend = LocalCPUBackend(config=config, memory_allocator=store)
    backend.store_allocator = store
    backend.preload_allocator = preload
    backend._split_pools = True
    new_obj = None
    try:
        preload_key = _key(100)
        preload_obj = backend.allocate(
            _SHAPE, _DTYPE, eviction=False, purpose="preload"
        )
        assert preload_obj is not None
        backend.submit_put_task(preload_key, preload_obj)
        preload_obj.ref_count_down()
        keys = [_key(i) for i in range(3)]
        for key in keys:
            obj = backend.allocate(_SHAPE, _DTYPE, eviction=False, purpose="store")
            assert obj is not None
            backend.submit_put_task(key, obj)
            obj.ref_count_down()
        backend.cache_policy.update_on_hit(keys[0], backend.hot_cache)
        if pre_evict:
            assert backend.ensure_free_chunks(1) >= 1
        new_obj = backend.allocate(_SHAPE, _DTYPE, eviction=True, purpose="store")
        assert new_obj is not None
        assert keys[victim] not in backend.hot_cache
        assert all(
            key in backend.hot_cache
            for index, key in enumerate(keys)
            if index != victim
        )
        assert preload_key in backend.hot_cache
        if policy == "LFU":
            assert preload_key in backend.cache_policy.key_to_freq
    finally:
        if new_obj is not None:
            new_obj.ref_count_down()
        backend.batched_remove(list(backend.hot_cache), force=True)
        store.close()
        preload.close()
        LMCStatsMonitor.DestroyInstance()


def test_pre_evict_removes_only_the_slot_shortfall():
    config = LMCacheEngineConfig.from_defaults(local_cpu=True, cache_policy="LRU")
    allocator = MixedMemoryAllocator(3 * 65536)
    backend = LocalCPUBackend(config=config, memory_allocator=allocator)
    try:
        keys = [_key(0), _key(1)]
        for key in keys:
            obj = backend.allocate(_SHAPE, _DTYPE, eviction=False)
            assert obj is not None
            backend.submit_put_task(key, obj)
            obj.ref_count_down()
        assert backend.ensure_free_chunks(2) >= 2
        assert keys[0] not in backend.hot_cache
        assert keys[1] in backend.hot_cache
    finally:
        backend.batched_remove(list(backend.hot_cache), force=True)
        allocator.close()
        LMCStatsMonitor.DestroyInstance()
