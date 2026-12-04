# SPDX-License-Identifier: Apache-2.0
# Standard
from unittest.mock import MagicMock
import asyncio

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
from lmcache.inprocess.v1.tier_pipeline import TierLoad
from tests.inprocess.utils import create_test_memory_obj
from tests.inprocess.v1.test_tier_pipeline import _manager


@pytest.mark.parametrize("order", ["done_then_new", "ongoing_then_new", "old_late"])
def test_replacing_prefetch_keeps_one_owner_per_generation(order):
    old, new = create_test_memory_obj(), create_test_memory_obj()
    for obj in (old, new):
        obj.pin()
        obj.pin()  # An independent holder.
        obj.ref_count_up()
    loop = asyncio.new_event_loop()
    try:
        old_future, new_future = loop.create_future(), loop.create_future()
        setattr(old_future, LOADING_EPOCH_ATTR, 1)
        setattr(new_future, LOADING_EPOCH_ATTR, 2)
        manager = _manager(True, object())
        manager.event_manager = EventManager()
        manager._send_tier_ack = MagicMock()
        manager._schedule_tier_drain = MagicMock()
        if order != "old_late":
            assert manager._register_prefetch_event("r", old_future)
        if order == "done_then_new":
            old_future.set_result([[("old", old)]])
            manager.prefetch_all_done_callback(old_future, "r", [0, 4], [1], epoch=1)
        assert manager._register_prefetch_event("r", new_future)
        if order == "old_late":
            assert not manager._register_prefetch_event("r", old_future)
        load = TierLoad(1, [], [0, 4], [1], 1, epoch=2)
        manager.tier_queue.note_lookup("r", 4, load)
        assert manager.tier_queue.take_next_fitting(lambda _: True)
        if order != "done_then_new":
            old_future.set_result([[("old", old)]])
            manager.prefetch_all_done_callback(old_future, "r", [0, 4], [1], epoch=1)
            assert manager.tier_queue.reading_epoch("r") == 2
            manager._send_tier_ack.assert_not_called()
        assert old.get_ref_count() == 1 and old.metadata.pin_count == 1
        new_future.set_result([[("new", new)]])
        manager.prefetch_all_done_callback(new_future, "r", [0, 4], [1], epoch=2)
        assert manager.tier_queue.reading_epoch("r") is None
        assert (
            manager.event_manager.get_event_future(EventType.LOADING, "r") is new_future
        )
        engine = LMCacheEngine.__new__(LMCacheEngine)
        engine.event_manager = manager.event_manager
        engine.cleanup_memory_objs("r", epoch=2)
        engine.cleanup_memory_objs("r", epoch=2)
        assert new.get_ref_count() == 1 and new.metadata.pin_count == 1
    finally:
        loop.close()
        for obj in (old, new):
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("new_status", ["ongoing", "done"])
def test_legacy_stale_cleanup_does_not_release_new_epoch(new_status):
    obj = create_test_memory_obj()
    obj.pin()
    obj.pin()  # Independent holder.
    obj.ref_count_up()
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        setattr(future, LOADING_EPOCH_ATTR, 2)
        manager = _manager(False, object())
        manager.event_manager = EventManager()
        manager.async_lookup_server = MagicMock()
        assert manager._register_prefetch_event("r", future)
        if new_status == "done":
            future.set_result([[("key", obj)]])
            manager.prefetch_all_done_callback(future, "r", [0, 4], [1], epoch=2)
        engine = LMCacheEngine.__new__(LMCacheEngine)
        engine.event_manager = manager.event_manager
        engine.cleanup_memory_objs("r", epoch=1)
        expected = EventStatus.ONGOING if new_status == "ongoing" else EventStatus.DONE
        assert (
            manager.event_manager.get_event_status(EventType.LOADING, "r") == expected
        )
        assert obj.get_ref_count() == 2 and obj.metadata.pin_count == 2
        if new_status == "ongoing":
            future.set_result([[("key", obj)]])
            manager.prefetch_all_done_callback(future, "r", [0, 4], [1], epoch=2)
        engine.cleanup_memory_objs("r", epoch=2)
        assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 1
    finally:
        loop.close()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


@pytest.mark.parametrize("original_status", ["ongoing", "done"])
@pytest.mark.parametrize("epochs", [(0, 0), (2, 2), (2, 0)])
def test_duplicate_event_does_not_replace_existing(original_status, epochs):
    original, duplicate = create_test_memory_obj(), create_test_memory_obj()
    for obj in (original, duplicate):
        obj.pin()
        obj.pin()
        obj.ref_count_up()
    loop = asyncio.new_event_loop()
    try:
        first, second = loop.create_future(), loop.create_future()
        setattr(first, LOADING_EPOCH_ATTR, epochs[0])
        setattr(second, LOADING_EPOCH_ATTR, epochs[1])
        manager = _manager(True, object())
        manager.event_manager = EventManager()
        manager._send_tier_ack = MagicMock()
        manager._schedule_tier_drain = MagicMock()
        assert manager._register_prefetch_event("r", first)
        if original_status == "done":
            first.set_result([[("first", original)]])
            manager.prefetch_all_done_callback(first, "r", [0, 4], [1], epoch=epochs[0])
            manager._send_tier_ack.reset_mock()
        assert manager._register_prefetch_event("r", first)
        assert not manager._register_prefetch_event("r", second)
        load = TierLoad(1, [], [0, 4], [1], 1, epoch=epochs[0])
        manager.tier_queue.note_lookup("r", 4, load)
        assert manager.tier_queue.take_next_fitting(lambda _: True)
        second.set_result([[("duplicate", duplicate)]])
        manager.prefetch_all_done_callback(second, "r", [0, 4], [1], epoch=epochs[1])
        assert duplicate.get_ref_count() == 1 and duplicate.metadata.pin_count == 1
        assert manager.tier_queue.reading_epoch("r") == epochs[0]
        manager._send_tier_ack.assert_not_called()
        if original_status == "ongoing":
            first.set_result([[("first", original)]])
            manager.prefetch_all_done_callback(first, "r", [0, 4], [1], epoch=epochs[0])
        assert manager.event_manager.get_event_future(EventType.LOADING, "r") is first
        engine = LMCacheEngine.__new__(LMCacheEngine)
        engine.event_manager = manager.event_manager
        engine.cleanup_memory_objs("r", epoch=epochs[0])
        assert original.get_ref_count() == 1 and original.metadata.pin_count == 1
    finally:
        loop.close()
        for obj in (original, duplicate):
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()
