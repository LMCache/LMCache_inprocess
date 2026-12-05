# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import asyncio
import threading

# First Party
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.event_manager import (
    LOADING_EPOCH_ATTR,
    EventManager,
    EventStatus,
    EventType,
)
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
from lmcache.inprocess.v1.tier_pipeline import TierLoad, TierWorkerQueue
from tests.inprocess.utils import create_test_memory_obj


def test_cancel_waits_for_read_event_registration(patch_review_method):
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    loop = asyncio.new_event_loop()
    entered, proceed, cancelled = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    drain = cancel = None
    try:
        future = loop.create_future()
        future.set_result([[("key", obj)]])
        setattr(future, LOADING_EPOCH_ATTR, 3)
        events = EventManager()
        manager = StorageManager.__new__(StorageManager)
        manager.config = SimpleNamespace(
            split_metadata_lookup=True, enable_async_loading=True
        )
        manager._tier_state_lock = threading.RLock()
        manager._tier_release_lock = threading.Lock()
        manager._tier_abort = {}
        manager._tier_cancelled = {}
        manager._tier_open = set()
        manager._tier_epoch_inflight = {"req": 3}
        manager._tier_drain_again = False
        manager.tier_queue = TierWorkerQueue()
        manager.event_manager = events
        manager.async_lookup_server = SimpleNamespace(
            send_response_to_scheduler=MagicMock()
        )
        patch_review_method(manager, "_aligned_chunk_bytes", lambda: None)
        patch_review_method(manager, "_send_tier_ack", MagicMock())
        load = TierLoad(
            num_chunks=1,
            tiers=[],
            cum_chunk_lengths_total=[0, 4],
            tier_expected_chunks=[1],
            keys_per_chunk=1,
            epoch=3,
        )
        manager.tier_queue.note_lookup("req", 4, load)

        def launch(lookup_id, _load):
            entered.set()
            assert proceed.wait(3)
            events.add_event(EventType.LOADING, lookup_id, future)

        patch_review_method(manager, "_launch_tier_get", launch)
        engine = LMCacheEngine.__new__(LMCacheEngine)
        engine.event_manager = events
        engine.storage_manager = manager
        drain = threading.Thread(target=lambda: asyncio.run(manager._tier_drain_once()))
        drain.start()
        assert entered.wait(3)

        def cleanup():
            engine.cleanup_memory_objs("req", epoch=3)
            cancelled.set()

        cancel = threading.Thread(target=cleanup)
        cancel.start()
        assert not cancelled.wait(0.2)
        proceed.set()
        drain.join(3)
        cancel.join(3)
        assert cancelled.is_set()
        manager.prefetch_all_done_callback(future, "req", [0, 4], [1], epoch=3)
        assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 0
        assert (
            events.get_event_status(EventType.LOADING, "req") == EventStatus.NOT_FOUND
        )
    finally:
        proceed.set()
        if drain:
            drain.join(3)
        if cancel:
            cancel.join(3)
        loop.close()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_cancel_waits_for_metadata_queue_publication():
    entered, proceed, cancelled = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    manager = StorageManager.__new__(StorageManager)
    manager.config = SimpleNamespace(
        split_metadata_lookup=True, enable_async_loading=True
    )
    manager._tier_state_lock = threading.RLock()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager._tier_active_epochs = {}
    manager.tier_queue = TierWorkerQueue()
    manager.event_manager = EventManager()
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    manager._send_tier_ack = MagicMock()
    manager._schedule_tier_drain = MagicMock()

    class Backend:
        def __init__(self):
            self.unpin = MagicMock()

        async def batched_async_contains(self, *_args):
            return 1

    backend = Backend()
    manager.get_active_storage_backends = lambda **_: [("disk", backend)]
    note = manager.tier_queue.note_lookup

    def blocking_note(*args):
        entered.set()
        assert proceed.wait(3)
        return note(*args)

    manager.tier_queue.note_lookup = blocking_note
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.event_manager = manager.event_manager
    engine.storage_manager = manager
    query = threading.Thread(
        target=lambda: asyncio.run(
            manager.async_lookup_and_prefetch("req", ["key"], [0, 4], pin=True, epoch=3)
        )
    )
    cancel = None
    try:
        query.start()
        assert entered.wait(3)

        def cleanup():
            engine.cleanup_memory_objs("req", epoch=3)
            cancelled.set()

        cancel = threading.Thread(target=cleanup)
        cancel.start()
        assert not cancelled.wait(0.2)
        proceed.set()
        query.join(3)
        cancel.join(3)
        assert not query.is_alive() and cancelled.is_set()
        assert not manager.tier_queue.has_waiting()
        backend.unpin.assert_called_once_with("key")
    finally:
        proceed.set()
        query.join(3)
        if cancel:
            cancel.join(3)
