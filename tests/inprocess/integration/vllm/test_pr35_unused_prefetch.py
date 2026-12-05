# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import asyncio
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorMetadata,
    LMCacheConnectorV1Impl,
)
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.event_manager import (
    LOADING_EPOCH_ATTR,
    EventManager,
    EventStatus,
    EventType,
)
from lmcache.inprocess.v1.retrieval_leases import RetrievalLeases
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
from tests.inprocess.utils import create_test_memory_obj


@pytest.mark.parametrize("scenario", ["no_load", "cannot_load", "layerwise", "blend"])
@pytest.mark.parametrize("ongoing", [False, True])
def test_unused_prefetch_released_after_wait_for_save(scenario, ongoing):
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[("key", obj)]])
        events = EventManager()
        events.add_event(EventType.LOADING, "req", future)
        if not ongoing:
            events.update_event_status(EventType.LOADING, "req", EventStatus.DONE)
        engine = LMCacheEngine.__new__(LMCacheEngine)
        engine.event_manager = events
        engine.lookup_pins = {}
        load = (
            None
            if scenario == "no_load"
            else SimpleNamespace(can_load=scenario != "cannot_load")
        )
        metadata = LMCacheConnectorMetadata(
            requests=[SimpleNamespace(req_id="req", load_spec=load)]
        )
        connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
        connector._parent = SimpleNamespace(_get_connector_metadata=lambda: metadata)
        connector._manager = SimpleNamespace(lmcache_engine=engine)
        connector.kv_role = "kv_consumer"
        connector.async_loading = True
        connector.use_layerwise = scenario in ("layerwise", "blend")
        connector.enable_blending = scenario == "blend"
        connector.wait_for_save()
        connector.wait_for_save()
        if ongoing:
            assert obj.get_ref_count() == 2 and obj.metadata.pin_count == 1
            manager = StorageManager.__new__(StorageManager)
            manager._tier_state_lock = threading.RLock()
            manager.event_manager = events
            manager.async_lookup_server = SimpleNamespace(
                send_response_to_scheduler=MagicMock()
            )
            manager.tier_queue = SimpleNamespace(finish=MagicMock())
            manager._consume_tier_abort = lambda *_: False
            manager._split_metadata_lookup_enabled = lambda: False
            manager.prefetch_all_done_callback(future, "req", [0, 4], [1])
        assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 0
        assert (
            events.get_event_status(EventType.LOADING, "req") == EventStatus.NOT_FOUND
        )
    finally:
        loop.close()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


@pytest.mark.parametrize("async_loading", [False, True])
def test_normal_load_or_sync_does_not_clean_prefetch(async_loading):
    engine = SimpleNamespace(cleanup_memory_objs=MagicMock(), lookup_unpin=MagicMock())
    request = SimpleNamespace(req_id="req", load_spec=SimpleNamespace(can_load=True))
    metadata = LMCacheConnectorMetadata(requests=[request])
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._parent = SimpleNamespace(_get_connector_metadata=lambda: metadata)
    connector._manager = SimpleNamespace(lmcache_engine=engine)
    connector.kv_role = "kv_consumer"
    connector.async_loading = async_loading
    connector.use_layerwise = not async_loading
    connector.wait_for_save()
    engine.cleanup_memory_objs.assert_not_called()


def test_wait_for_save_retires_only_request_lookup_epoch():
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.lookup_pins = {}
    engine._repeat_retrieval_leases = RetrievalLeases()
    engine._drain_after_host_return = MagicMock()
    old, new = create_test_memory_obj(), create_test_memory_obj()
    try:
        for obj in (old, new):
            obj.pin()
            obj.ref_count_up()
        assert engine._repeat_retrieval_leases.publish("req", 1, [("old", old, True)])
        assert engine._repeat_retrieval_leases.publish("req", 2, [("new", new, True)])
        request = SimpleNamespace(
            req_id="req", load_spec=SimpleNamespace(can_load=True, lookup_epoch=1)
        )
        metadata = LMCacheConnectorMetadata(requests=[request])
        connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
        connector._parent = SimpleNamespace(_get_connector_metadata=lambda: metadata)
        connector._manager = SimpleNamespace(lmcache_engine=engine)
        connector.kv_role = "kv_consumer"
        connector.async_loading = True
        connector.use_layerwise = False
        connector.wait_for_save()
        assert old.get_ref_count() == 1 and old.metadata.pin_count == 0
        assert new.get_ref_count() == 2 and new.metadata.pin_count == 1
        engine.lookup_unpin("req", epoch=2)
        assert new.get_ref_count() == 1 and new.metadata.pin_count == 0
    finally:
        for obj in (old, new):
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("enabled", [False, True])
def test_unpin_missing_load_spec_uses_compatible_call(enabled):
    engine = SimpleNamespace(lookup_unpin=MagicMock())
    if enabled:
        engine._repeat_retrieval_leases = object()
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._manager = SimpleNamespace(lmcache_engine=engine)
    connector._unpin_request(SimpleNamespace(req_id="req"))
    if enabled:
        engine.lookup_unpin.assert_called_once_with("req", epoch=0)
    else:
        engine.lookup_unpin.assert_called_once_with("req")


@pytest.mark.parametrize("ongoing", [False, True])
@pytest.mark.parametrize("mode", ["no_spec", "cannot_load", "can_load"])
@pytest.mark.parametrize("epoch", [0, 5])
def test_missing_attention_metadata_releases_unconsumed_prefetch(ongoing, mode, epoch):
    if mode == "no_spec" and epoch:
        pytest.skip("A missing load spec has no epoch")
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[("key", obj)]])
        setattr(future, LOADING_EPOCH_ATTR, epoch)
        events = EventManager()
        events.add_event(EventType.LOADING, "req", future)
        other = loop.create_future()
        other.set_result([])
        events.add_event(EventType.LOADING, "other", other)
        events.update_event_status(EventType.LOADING, "other", EventStatus.DONE)
        if not ongoing:
            events.update_event_status(EventType.LOADING, "req", EventStatus.DONE)
        engine = LMCacheEngine.__new__(LMCacheEngine)
        engine.event_manager = events
        load_spec = (
            None
            if mode == "no_spec"
            else SimpleNamespace(can_load=mode == "can_load", lookup_epoch=epoch)
        )
        request = SimpleNamespace(req_id="req", load_spec=load_spec)
        metadata = LMCacheConnectorMetadata(requests=[request])
        connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
        connector._parent = SimpleNamespace(_get_connector_metadata=lambda: metadata)
        connector._manager = SimpleNamespace(lmcache_engine=engine)
        connector.kv_caches = {"layer": torch.zeros(1)}
        connector.async_loading = True
        connector.start_load_kv(SimpleNamespace(attn_metadata=None))
        connector.start_load_kv(SimpleNamespace(attn_metadata=None))
        if ongoing:
            assert obj.get_ref_count() == 2 and obj.metadata.pin_count == 1
            manager = StorageManager.__new__(StorageManager)
            manager._tier_state_lock = threading.RLock()
            manager.event_manager = events
            manager.async_lookup_server = SimpleNamespace(
                send_response_to_scheduler=MagicMock()
            )
            manager.tier_queue = SimpleNamespace(finish=MagicMock())
            manager._consume_tier_abort = lambda *_: False
            manager._split_metadata_lookup_enabled = lambda: False
            manager.prefetch_all_done_callback(future, "req", [0, 4], [1], epoch=epoch)
        assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 0
        assert (
            events.get_event_status(EventType.LOADING, "req") == EventStatus.NOT_FOUND
        )
        assert events.get_event_status(EventType.LOADING, "other") == EventStatus.DONE
    finally:
        loop.close()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


@pytest.mark.parametrize("path", ["attention", "wait_for_save"])
@pytest.mark.parametrize("can_load", [False, True])
def test_unused_old_epoch_does_not_cleanup_new_prefetch(path, can_load):
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[("key", obj)]])
        setattr(future, LOADING_EPOCH_ATTR, 2)
        events = EventManager()
        events.add_event(EventType.LOADING, "req", future)
        events.update_event_status(EventType.LOADING, "req", EventStatus.DONE)
        engine = LMCacheEngine.__new__(LMCacheEngine)
        engine.event_manager = events
        engine.lookup_pins = {}
        load = SimpleNamespace(
            can_load=can_load if path == "attention" else False, lookup_epoch=1
        )
        metadata = LMCacheConnectorMetadata(
            requests=[SimpleNamespace(req_id="req", load_spec=load)]
        )
        connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
        connector._parent = SimpleNamespace(_get_connector_metadata=lambda: metadata)
        connector._manager = SimpleNamespace(lmcache_engine=engine)
        connector.kv_caches = {"layer": torch.zeros(1)}
        connector.async_loading = True
        connector.kv_role = "kv_consumer"
        connector.use_layerwise = False

        def cleanup():
            if path == "attention":
                connector.start_load_kv(SimpleNamespace(attn_metadata=None))
            else:
                connector.wait_for_save()

        cleanup()
        assert obj.get_ref_count() == 2 and obj.metadata.pin_count == 1
        assert events.get_event_future(EventType.LOADING, "req") is future
        load.lookup_epoch = 2
        cleanup()
        assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 0
    finally:
        loop.close()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


@pytest.mark.parametrize("engine_present", [False, True])
def test_missing_attention_metadata_sync_or_no_engine_does_not_cleanup(engine_present):
    engine = (
        SimpleNamespace(cleanup_memory_objs=MagicMock()) if engine_present else None
    )
    request = SimpleNamespace(req_id="req", load_spec=SimpleNamespace(can_load=True))
    metadata = LMCacheConnectorMetadata(requests=[request])
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._parent = SimpleNamespace(_get_connector_metadata=lambda: metadata)
    connector._manager = SimpleNamespace(lmcache_engine=engine)
    connector.kv_caches = {"layer": torch.zeros(1)}
    connector.async_loading = not engine_present
    connector.start_load_kv(SimpleNamespace(attn_metadata=None))
    if engine is not None:
        engine.cleanup_memory_objs.assert_not_called()
