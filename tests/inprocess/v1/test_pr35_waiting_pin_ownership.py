# SPDX-License-Identifier: Apache-2.0
# Standard
import asyncio

# Third Party
import pytest

# First Party
from lmcache.inprocess.observability import LMCStatsMonitor
from tests.inprocess.v1.storage_backend.test_local_cpu_pre_evict import (
    _DTYPE,
    _SHAPE,
    _backend,
    _key,
)
from tests.inprocess.v1.test_tier_pipeline import _manager


@pytest.mark.parametrize("pin", [False, True])
def test_cancel_waiting_lookup_releases_only_its_pin(pin):
    backend, allocator = _backend(1 << 20)
    key = _key(1)
    memory = backend.allocate(_SHAPE, _DTYPE, eviction=False)
    assert memory is not None
    backend.submit_put_task(key, memory)
    memory.ref_count_down()
    assert backend.pin(key)  # Independent owner.
    try:
        manager = _manager(True, backend)
        asyncio.run(
            manager.async_lookup_and_prefetch("req", [key], [0, 4], pin=pin, epoch=1)
        )
        assert memory.metadata.pin_count == (2 if pin else 1)
        assert manager.abort_tier_load("req", epoch=1)
        manager.abort_tier_load("req", epoch=1)
        assert memory.metadata.pin_count == 1
    finally:
        backend.unpin(key)
        backend.batched_remove(list(backend.hot_cache), force=True)
        allocator.close()
        LMCStatsMonitor.DestroyInstance()


@pytest.mark.parametrize("first_pin", [False, True])
def test_replacing_waiting_lookup_releases_only_old_lookup_pin(first_pin):
    backend, allocator = _backend(1 << 20)
    key = _key(1)
    memory = backend.allocate(_SHAPE, _DTYPE, eviction=False)
    assert memory is not None
    backend.submit_put_task(key, memory)
    memory.ref_count_down()
    assert backend.pin(key)
    try:
        manager = _manager(True, backend)
        asyncio.run(
            manager.async_lookup_and_prefetch(
                "req", [key], [0, 4], pin=first_pin, epoch=1
            )
        )
        asyncio.run(
            manager.async_lookup_and_prefetch(
                "req", [key], [0, 4], pin=not first_pin, epoch=2
            )
        )
        assert manager.tier_queue.waiting_epoch("req") == 2
        assert memory.metadata.pin_count == (1 if first_pin else 2)
        assert manager.abort_tier_load("req", epoch=2)
        assert memory.metadata.pin_count == 1
    finally:
        backend.unpin(key)
        backend.batched_remove(list(backend.hot_cache), force=True)
        allocator.close()
        LMCStatsMonitor.DestroyInstance()
