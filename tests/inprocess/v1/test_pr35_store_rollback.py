# SPDX-License-Identifier: Apache-2.0
# Standard
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from tests.inprocess.v1.storage_backend.test_local_cpu_pre_evict import (
    _DTYPE,
    _SHAPE,
    _backend,
    _key,
)


@pytest.mark.parametrize("layerwise", [False, True])
def test_store_rolls_back_after_partial_allocation(layerwise):
    backend, allocator = _backend(2 * 1024 * 1024)
    allocated = []
    engine = MagicMock()
    engine.is_healthy.return_value = True
    engine.is_frozen.return_value = False
    engine._is_passive.return_value = False
    engine._get_req_id.return_value = "req"
    engine.kv_events_enabled = True
    engine.kv_events = ["previous event"]
    engine.num_layers = 2
    engine.fmt = None
    engine.metadata.kv_dtype = _DTYPE
    engine.metadata.get_shapes.return_value = [_SHAPE]
    engine.metadata.get_dtypes.return_value = [_DTYPE]
    engine.gpu_connector.get_shape.return_value = _SHAPE
    engine.token_database.process_tokens.return_value = [
        (0, 4, _key(1)),
        (4, 8, _key(2)),
    ]
    engine.storage_manager.contains.return_value = False

    def allocate(*args, **kwargs):
        if allocated:
            return None
        obj = backend.allocate(*args, **kwargs)
        assert obj is not None
        allocated.append(obj)
        return obj

    def batch_allocate(*args, **kwargs):
        if allocated:
            return None
        objects = backend.batched_allocate(*args, **kwargs)
        assert objects is not None
        allocated.extend(objects)
        return objects

    engine.storage_manager.allocate.side_effect = allocate
    engine.storage_manager.batched_allocate.side_effect = batch_allocate
    before = backend._pool_allocatable_slots(allocator, 512)
    try:
        tokens = torch.arange(8)
        if layerwise:
            list(LMCacheEngine.store_layer(engine, tokens, drop_on_alloc_miss=True))
            assert engine.stats_monitor.on_store_finished.call_args.args[1] == 0
        else:
            LMCacheEngine.store(engine, tokens, drop_on_alloc_miss=True)
        assert len(allocated) == (2 if layerwise else 1)
        assert all(obj.get_ref_count() == 0 for obj in allocated)
        assert backend._pool_allocatable_slots(allocator, 512) == before
        engine.gpu_connector.batched_from_gpu.assert_not_called()
        engine.storage_manager.batched_put.assert_not_called()
        assert engine.kv_events == ["previous event"]
    finally:
        allocator.close()


@pytest.mark.parametrize("second_fails", [False, True])
def test_normal_store_publishes_events_for_allocated_prefix(second_fails):
    backend, allocator = _backend(2 * 1024 * 1024)
    engine = MagicMock()
    engine.is_healthy.return_value = True
    engine.is_frozen.return_value = False
    engine._is_passive.return_value = False
    engine._get_req_id.return_value = "req"
    engine.kv_events_enabled = True
    engine.kv_events = ["previous event"]
    engine.fmt = None
    engine.metadata.get_shapes.return_value = [_SHAPE]
    engine.metadata.get_dtypes.return_value = [_DTYPE]
    engine.token_database.process_tokens.return_value = [
        (0, 4, _key(1)),
        (4, 8, _key(2)),
    ]
    engine.stats_monitor.on_store_request.return_value.time_to_store.return_value = 1.0
    allocated = []

    def allocate(*args, **kwargs):
        if second_fails and allocated:
            return None
        obj = backend.allocate(*args, **kwargs)
        assert obj is not None
        allocated.append(obj)
        return obj

    engine.storage_manager.allocate.side_effect = allocate
    engine.storage_manager.batched_put.side_effect = lambda _keys, objects, **_: [
        obj.ref_count_down() for obj in objects
    ]
    before = backend._pool_allocatable_slots(allocator, 512)
    try:
        LMCacheEngine.store(engine, torch.arange(8), drop_on_alloc_miss=False)
        expected = 1 if second_fails else 2
        assert len(engine.kv_events) == 1 + expected
        assert engine.kv_events[0] == "previous event"
        engine.gpu_connector.batched_from_gpu.assert_called_once()
        engine.storage_manager.batched_put.assert_called_once()
        assert backend._pool_allocatable_slots(allocator, 512) == before
    finally:
        allocator.close()
