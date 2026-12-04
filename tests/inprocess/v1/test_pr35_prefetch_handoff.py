# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import asyncio
import threading

# Third Party
import pytest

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


@pytest.mark.parametrize("timing", ["before", "during", "after"])
def test_cleanup_handoffs_prefetch_result_once(timing):
    prefix = create_test_memory_obj()
    tail = create_test_memory_obj()
    for obj in (prefix, tail):
        obj.pin()
        obj.ref_count_up()
    entered, proceed = threading.Event(), threading.Event()

    class BlockingTail:
        @property
        def is_pinned(self):
            return tail.is_pinned

        def unpin(self):
            tail.unpin()

        def ref_count_down(self):
            if threading.current_thread() is not threading.main_thread():
                entered.set()
                assert proceed.wait(3)
            tail.ref_count_down()

    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[("first", prefix)], [("later", BlockingTail())]])
        events = EventManager()
        events.add_event(EventType.LOADING, "req", future)
        engine = LMCacheEngine.__new__(LMCacheEngine)
        engine.event_manager = events
        manager = StorageManager.__new__(StorageManager)
        manager._tier_state_lock = threading.RLock()
        manager.event_manager = events
        manager.async_lookup_server = SimpleNamespace(
            send_response_to_scheduler=MagicMock()
        )
        manager.tier_queue = SimpleNamespace(finish=MagicMock())
        manager._consume_tier_abort = lambda *_: False
        manager._split_metadata_lookup_enabled = lambda: False
        if timing == "before":
            engine.cleanup_memory_objs("req")
        thread = threading.Thread(
            target=manager.prefetch_all_done_callback,
            args=(future, "req", [0, 4, 8], [2, 1]),
        )
        thread.start()
        assert entered.wait(3)
        if timing == "during":
            engine.cleanup_memory_objs("req")
        proceed.set()
        thread.join(3)
        assert not thread.is_alive()
        if timing == "after":
            engine.cleanup_memory_objs("req")
        engine.cleanup_memory_objs("req")
        assert (
            events.get_event_status(EventType.LOADING, "req") == EventStatus.NOT_FOUND
        )
        for obj in (prefix, tail):
            assert obj.metadata.pin_count == 0
            assert obj.get_ref_count() == 1
    finally:
        proceed.set()
        loop.close()
        for obj in (prefix, tail):
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_stale_cleanup_does_not_abandon_running_new_epoch():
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
        engine = LMCacheEngine.__new__(LMCacheEngine)
        engine.event_manager = events
        manager = StorageManager.__new__(StorageManager)
        manager._tier_state_lock = threading.RLock()
        manager.event_manager = events
        manager.async_lookup_server = SimpleNamespace(
            send_response_to_scheduler=MagicMock()
        )
        manager.tier_queue = SimpleNamespace(finish=MagicMock())
        manager._consume_tier_abort = lambda *_: False
        manager._split_metadata_lookup_enabled = lambda: False
        engine.cleanup_memory_objs("req", epoch=1)
        manager.prefetch_all_done_callback(future, "req", [0, 4], [1], epoch=2)
        assert events.get_event_status(EventType.LOADING, "req") == EventStatus.DONE
        assert obj.get_ref_count() == 2 and obj.metadata.pin_count == 1
        engine.cleanup_memory_objs("req", epoch=2)
        assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 0
    finally:
        loop.close()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_cancel_during_done_publication_releases_exactly_once():
    entered, proceed, cancelled = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    class PausingEvents(EventManager):
        def publish_or_take_abandoned(self, *args, **kwargs):
            owned = super().publish_or_take_abandoned(*args, **kwargs)
            entered.set()
            if not proceed.wait(3):
                raise TimeoutError("publication was not resumed")
            return owned

    obj = create_test_memory_obj()
    obj.pin()
    obj.pin()  # Another request owns this pin.
    obj.ref_count_up()
    loop = asyncio.new_event_loop()
    callback = cleanup = None
    try:
        future = loop.create_future()
        future.set_result([[("key", obj)]])
        setattr(future, LOADING_EPOCH_ATTR, 3)
        events = PausingEvents()
        events.add_event(EventType.LOADING, "req", future)
        manager = StorageManager.__new__(StorageManager)
        manager.config = SimpleNamespace(
            split_metadata_lookup=True, enable_async_loading=True
        )
        manager._tier_state_lock = threading.RLock()
        manager._tier_abort = {}
        manager._tier_cancelled = {}
        manager._tier_active_epochs = {}
        manager._tier_open = set()
        manager._tier_epoch_inflight = {}
        manager.event_manager = events
        manager.async_lookup_server = SimpleNamespace(
            send_response_to_scheduler=MagicMock()
        )
        manager._schedule_tier_drain = MagicMock()
        manager.tier_queue = TierWorkerQueue()
        load = TierLoad(1, [], [0, 4], [1], 1, epoch=3)
        assert manager.tier_queue.note_lookup("req", 4, load)[0]
        assert manager.tier_queue.take_next_fitting(lambda _: True) is not None
        engine = LMCacheEngine.__new__(LMCacheEngine)
        engine.event_manager = events
        engine.storage_manager = manager
        with (
            patch.object(obj, "ref_count_down", wraps=obj.ref_count_down) as release,
            patch.object(obj, "unpin", wraps=obj.unpin) as unpin,
        ):
            callback = threading.Thread(
                target=manager.prefetch_all_done_callback,
                args=(future, "req", [0, 4], [1]),
                kwargs={"epoch": 3},
            )
            callback.start()
            assert entered.wait(3)
            assert events.get_event_status(EventType.LOADING, "req") == EventStatus.DONE

            def cancel():
                engine.cleanup_memory_objs("req", epoch=3)
                cancelled.set()

            cleanup = threading.Thread(target=cancel)
            cleanup.start()
            assert not cancelled.wait(0.2)
            proceed.set()
            callback.join(3)
            cleanup.join(3)
            assert (
                not callback.is_alive()
                and not cleanup.is_alive()
                and cancelled.is_set()
            )
            assert (
                events.get_event_status(EventType.LOADING, "req")
                == EventStatus.NOT_FOUND
            )
            assert not manager.tier_queue.is_reading("req")
            assert not manager._tier_abort
            release.assert_called_once_with()
            unpin.assert_called_once_with()
            assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 1
    finally:
        proceed.set()
        if callback is not None:
            callback.join(3)
        if cleanup is not None:
            cleanup.join(3)
        loop.close()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()
