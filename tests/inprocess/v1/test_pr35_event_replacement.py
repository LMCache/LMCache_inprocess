# SPDX-License-Identifier: Apache-2.0
import asyncio
from unittest.mock import MagicMock

import pytest

from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.event_manager import (
    LOADING_EPOCH_ATTR,
    EventManager,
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
