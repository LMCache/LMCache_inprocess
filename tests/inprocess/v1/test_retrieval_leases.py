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
from lmcache.inprocess.v1.event_manager import (
    LOADING_EPOCH_ATTR,
    EventManager,
    EventStatus,
    EventType,
)
from lmcache.inprocess.v1.retrieval_leases import RetrievalLeases
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
from lmcache.inprocess.v1.tier_pipeline import TierLoad, TierWorkerQueue
from tests.inprocess.utils import create_test_memory_obj


def test_repeated_borrow_and_retirement_preserve_independent_pin():
    obj = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    obj.ref_count_up()
    obj.pin()
    obj.pin()
    leases = RetrievalLeases()
    assert leases.publish("r", 1, [("k", obj, True)])
    first = leases.borrow("r", 1)
    second = leases.borrow("r", 1)
    assert first == second == (("k", obj),)
    assert obj.get_ref_count() == 4
    assert leases.retire("r", 1)
    assert not leases.retire("r", 1)
    assert obj.metadata.pin_count == 1
    assert obj.get_ref_count() == 3
    for borrowed in (first, second):
        borrowed[0][1].ref_count_down()
    assert obj.get_ref_count() == 1
    obj.unpin()
    obj.ref_count_down()


def test_retire_while_borrow_in_flight_keeps_borrow_alive():
    obj = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    obj.ref_count_up()
    leases = RetrievalLeases()
    assert leases.publish("r", 1, [("k", obj, False)])
    borrowed = threading.Event()
    release = threading.Event()

    def reader():
        entry = leases.borrow("r", 1)
        borrowed.set()
        assert release.wait(5)
        assert entry[0][1].get_ref_count() == 2
        entry[0][1].ref_count_down()

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        assert borrowed.wait(5)
        assert leases.retire("r", 1)
        assert leases.borrow("r", 1) is None
    finally:
        release.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert obj.get_ref_count() == 1
    obj.ref_count_down()


def test_generations_are_independent_and_duplicate_publish_is_rejected():
    first, second = MagicMock(), MagicMock()
    leases = RetrievalLeases()
    assert leases.publish("r", 1, [("a", first, False)])
    assert leases.publish("r", 2, [("b", second, False)])
    assert not leases.publish("r", 1, [("b", second, False)])
    assert leases.begin_lookup("r", 1) is None
    assert leases.retire("r", 1)
    second.ref_count_down.assert_not_called()
    assert leases.retire("r", 2)
    first.ref_count_down.assert_called_once()
    second.ref_count_down.assert_called_once()


def test_partial_borrow_failure_releases_acquired_references():
    first, second = MagicMock(), MagicMock()
    second.ref_count_up.side_effect = RuntimeError("injected")
    leases = RetrievalLeases()
    assert leases.publish("r", 1, [("a", first, False), ("b", second, False)])
    with pytest.raises(RuntimeError, match="injected"):
        leases.borrow("r", 1)
    first.ref_count_down.assert_called_once()
    second.ref_count_down.assert_not_called()
    assert leases.retire("r", 1)
    assert first.ref_count_down.call_count == 2
    second.ref_count_down.assert_called_once()


@pytest.mark.parametrize("operation", ["unpin", "ref_count_down"])
def test_retirement_failure_preserves_only_unfinished_work(operation):
    first, second = MagicMock(), MagicMock()
    getattr(first, operation).side_effect = [RuntimeError("injected"), None]
    leases = RetrievalLeases()
    assert leases.publish("r", 1, [("a", first, True), ("b", second, True)])
    with pytest.raises(RuntimeError, match="Failed to retire"):
        leases.retire("r", 1)
    assert leases.borrow("r", 1) is None
    assert not leases.publish("r", 1, [])
    second.unpin.assert_called_once()
    second.ref_count_down.assert_called_once()
    if operation == "unpin":
        first.ref_count_down.assert_not_called()
    else:
        first.unpin.assert_called_once()
    assert leases.retire("r", 1)
    assert not leases.retire("r", 1)
    assert first.unpin.call_count == (2 if operation == "unpin" else 1)
    assert first.ref_count_down.call_count == (1 if operation == "unpin" else 2)
    second.unpin.assert_called_once()
    second.ref_count_down.assert_called_once()


def test_concurrent_retirement_releases_once():
    obj = MagicMock()
    leases = RetrievalLeases()
    assert leases.publish("r", 1, [("a", obj, True)])
    barrier = threading.Barrier(2)
    results = []

    def retire():
        barrier.wait(timeout=5)
        results.append(leases.retire("r", 1))

    threads = [threading.Thread(target=retire) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert sorted(results) == [False, True]
    obj.unpin.assert_called_once()
    obj.ref_count_down.assert_called_once()


def test_retirement_retries_identity_removal_before_releasing_lease():
    obj = MagicMock()
    remove = MagicMock(side_effect=[RuntimeError("remove failed"), None])
    leases = RetrievalLeases()
    assert leases.publish("r", 1, [("k", obj, True)])
    with pytest.raises(RuntimeError, match="Failed to retire"):
        leases.retire("r", 1, remove=remove)
    obj.unpin.assert_not_called()
    obj.ref_count_down.assert_not_called()
    assert leases.retire("r", 1)
    assert remove.call_count == 2
    obj.unpin.assert_called_once()
    obj.ref_count_down.assert_called_once()


def _done_event(manager, obj, epoch):
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[("k", obj)]])
        setattr(future, LOADING_EPOCH_ATTR, epoch)
        assert manager.add_event(EventType.LOADING, "r", future)[0]
        manager.update_event_status(EventType.LOADING, "r", EventStatus.DONE)
        return future
    finally:
        loop.close()


def test_real_event_claim_repeat_and_cleanup():
    obj = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    obj.pin()
    manager = EventManager()
    _done_event(manager, obj, 1)
    leases = RetrievalLeases()
    first = leases.take_or_borrow(manager, "r", 1)
    second = leases.take_or_borrow(manager, "r", 1)
    assert first == second == (("k", obj),)
    assert obj.get_ref_count() == 3
    assert leases.retire_or_abandon(manager, "r", 1) is None
    assert obj.metadata.pin_count == 0
    assert obj.get_ref_count() == 2
    first[0][1].ref_count_down()
    second[0][1].ref_count_down()


def test_real_event_cleanup_before_claim_returns_future():
    obj = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    manager = EventManager()
    future = _done_event(manager, obj, 1)
    leases = RetrievalLeases()
    assert leases.retire_or_abandon(manager, "r", 1) is future
    assert leases.take_or_borrow(manager, "r", 1) is None
    obj.ref_count_down()


def test_old_lease_retirement_does_not_take_new_event():
    old = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    new = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    old.pin()
    manager = EventManager()
    _done_event(manager, old, 1)
    leases = RetrievalLeases()
    borrowed = leases.take_or_borrow(manager, "r", 1)
    new_future = _done_event(manager, new, 2)
    assert leases.retire_or_abandon(manager, "r", 1) is None
    assert manager.get_event_future(EventType.LOADING, "r") is new_future
    borrowed[0][1].ref_count_down()
    assert leases.retire_or_abandon(manager, "r", 2) is new_future
    new.ref_count_down()


def test_real_event_claim_races_cleanup_without_double_ownership():
    obj = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    obj.pin()
    manager = EventManager()
    future = _done_event(manager, obj, 1)
    leases = RetrievalLeases()
    barrier = threading.Barrier(2)
    result = {}

    def claim():
        barrier.wait(timeout=5)
        result["borrowed"] = leases.take_or_borrow(manager, "r", 1)

    def cleanup():
        barrier.wait(timeout=5)
        result["future"] = leases.retire_or_abandon(manager, "r", 1)

    threads = [threading.Thread(target=claim), threading.Thread(target=cleanup)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    if result["borrowed"] is None:
        assert result["future"] is future
        obj.unpin()
        obj.ref_count_down()
    else:
        assert result["future"] is None
        assert obj.metadata.pin_count == 0
        result["borrowed"][0][1].ref_count_down()


def test_close_from_active_reader_fails_without_blocking():
    leases = RetrievalLeases()
    with leases.read_operation():
        with pytest.raises(RuntimeError, match="active retrieval"):
            leases.stop_and_wait()
    with leases.read_operation():
        pass


@pytest.mark.parametrize("timeout", [0, 0.01])
def test_close_timeout_retains_pending_and_can_be_retried(timeout):
    leases = RetrievalLeases()
    token = leases.begin_lookup("r", 0)
    assert token is not None
    with pytest.raises(TimeoutError, match="retrieval work"):
        leases.stop_and_wait(timeout=timeout)
    assert leases._pending[("r", 0)] is token
    with pytest.raises(RuntimeError, match="closing"):
        with leases.read_operation():
            pass
    leases.finish_lookup("r", 0, token)
    leases.stop_and_wait(timeout=timeout)
    assert not leases._pending


def test_pending_lookup_cancel_is_bounded_and_generation_scoped():
    leases = RetrievalLeases()
    manager = EventManager()
    first = leases.begin_lookup("r", 1)
    second = leases.begin_lookup("r", 2)
    assert first is not None and second is not None
    assert leases.begin_lookup("r", 1) is None
    assert leases.retire_or_abandon(manager, "r", 1) is None
    loop = asyncio.new_event_loop()
    try:
        old = loop.create_future()
        new = loop.create_future()
        setattr(old, LOADING_EPOCH_ATTR, 1)
        setattr(new, LOADING_EPOCH_ATTR, 2)
        assert leases.register_lookup_event(manager, "r", 1, first, old) == (
            False,
            None,
        )
        assert leases.register_lookup_event(manager, "r", 2, second, new)[0]
        leases.finish_lookup_event("r", 1, first)
        leases.finish_lookup_event("r", 2, second)
        leases.finish_lookup("r", 1, first)
        leases.finish_lookup("r", 2, second)
        assert not leases._pending
        later = leases.begin_lookup("r", 1)
        assert later is not None
        leases.finish_lookup("r", 1, later)
    finally:
        loop.close()


def test_cancel_before_registration_releases_real_prefetch_object():
    obj = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    leases = RetrievalLeases()
    events = EventManager()
    token = leases.begin_lookup("r", 0)
    assert token is not None

    async def scenario():
        entered = asyncio.Event()
        proceed = asyncio.Event()

        class Backend:
            async def batched_async_contains(self, lookup_id, keys, pin):
                assert pin
                obj.pin()
                entered.set()
                await proceed.wait()
                return 1

            async def batched_get_non_blocking(self, lookup_id, keys, transfer_spec):
                obj.ref_count_up()
                return [obj]

        manager = StorageManager.__new__(StorageManager)
        manager._tier_state_lock = threading.RLock()
        manager.config = SimpleNamespace(
            split_metadata_lookup=False, enable_async_loading=True
        )
        manager.event_manager = events
        manager.tier_queue = TierWorkerQueue()
        manager.async_lookup_server = SimpleNamespace(
            send_response_to_scheduler=MagicMock()
        )
        manager.async_serializer = SimpleNamespace(run=lambda coro, n: coro)
        manager.get_active_storage_backends = lambda search_range=None: [
            ("fake", Backend())
        ]
        task = asyncio.create_task(
            manager.async_lookup_and_prefetch(
                "r", ["k"], [0, 4], pin=True, repeat_lookup=(leases, token)
            )
        )
        await asyncio.wait_for(entered.wait(), 5)
        assert leases.retire_or_abandon(events, "r", 0) is None
        proceed.set()
        await task
        for _ in range(20):
            if obj.metadata.pin_count == 0:
                break
            await asyncio.sleep(0)
        assert obj.metadata.pin_count == 0
        assert obj.get_ref_count() == 1
        assert events.get_event_status(EventType.LOADING, "r") == EventStatus.NOT_FOUND
        leases.finish_lookup("r", 0, token)
        assert not leases._pending

    try:
        asyncio.run(scenario())
    finally:
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


@pytest.mark.parametrize("method", ["cleanup", "unpin"])
def test_zero_epoch_retires_latest_borrowed_lease_only(method):
    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine

    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.event_manager = EventManager()
    engine._repeat_retrieval_leases = RetrievalLeases()
    engine.lookup_pins = {}
    engine._drain_after_host_return = MagicMock()
    objects = [create_test_memory_obj(), create_test_memory_obj()]
    for epoch, obj in enumerate(objects, 1):
        obj.pin()
        obj.ref_count_up()
        assert engine._repeat_retrieval_leases.publish("r", epoch, [("k", obj, True)])
    borrowed = engine._repeat_retrieval_leases.borrow("r", 2)
    assert borrowed is not None
    try:
        if method == "cleanup":
            assert engine.cleanup_memory_objs("r", epoch=0)
        else:
            engine.lookup_unpin("r", epoch=0)
        assert objects[0].is_pinned and objects[0].get_ref_count() == 2
        assert not objects[1].is_pinned and objects[1].get_ref_count() == 2
        borrowed[0][1].ref_count_down()
        assert objects[1].get_ref_count() == 1
        engine.lookup_unpin("r", epoch=1)
        assert not objects[0].is_pinned and objects[0].get_ref_count() == 1
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_zero_epoch_prefers_newer_event_over_old_lease():
    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine

    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.event_manager = EventManager()
    engine._repeat_retrieval_leases = RetrievalLeases()
    engine.lookup_pins = {}
    engine._drain_after_host_return = MagicMock()
    old, new = create_test_memory_obj(), create_test_memory_obj()
    loop = asyncio.new_event_loop()
    try:
        for obj in (old, new):
            obj.pin()
            obj.ref_count_up()
        assert engine._repeat_retrieval_leases.publish("r", 1, [("old", old, True)])
        future = loop.create_future()
        future.set_result([[("new", new)]])
        setattr(future, LOADING_EPOCH_ATTR, 2)
        assert engine.event_manager.add_event(EventType.LOADING, "r", future)[0]
        engine.event_manager.update_event_status(
            EventType.LOADING, "r", EventStatus.DONE
        )
        assert engine.cleanup_memory_objs("r", epoch=0)
        assert old.is_pinned and old.get_ref_count() == 2
        assert not new.is_pinned and new.get_ref_count() == 1
        engine.lookup_unpin("r", epoch=1)
        assert not old.is_pinned and old.get_ref_count() == 1
    finally:
        loop.close()
        for obj in (old, new):
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_zero_epoch_pending_new_generation_preserves_old_event():
    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine

    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.event_manager = EventManager()
    engine._repeat_retrieval_leases = RetrievalLeases()
    engine.lookup_pins = {}
    engine._drain_after_host_return = MagicMock()
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[("old", obj)]])
        setattr(future, LOADING_EPOCH_ATTR, 1)
        assert engine.event_manager.add_event(EventType.LOADING, "r", future)[0]
        engine.event_manager.update_event_status(
            EventType.LOADING, "r", EventStatus.DONE
        )
        token = engine._repeat_retrieval_leases.begin_lookup("r", 2)
        assert token is not None
        assert engine.cleanup_memory_objs("r", epoch=0)
        assert engine._repeat_retrieval_leases.lookup_cancelled(token)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "r")
            == EventStatus.DONE
        )
        assert obj.is_pinned and obj.get_ref_count() == 2
        engine._repeat_retrieval_leases.finish_lookup("r", 2, token)
        assert engine.cleanup_memory_objs("r", epoch=1)
        assert not obj.is_pinned and obj.get_ref_count() == 1
    finally:
        loop.close()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_zero_epoch_retries_failed_lease_release(monkeypatch):
    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine

    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.event_manager = EventManager()
    engine._repeat_retrieval_leases = RetrievalLeases()
    engine.lookup_pins = {}
    engine._drain_after_host_return = MagicMock()
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    original = obj.ref_count_down
    attempts = 0

    def release():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("release failure")
        return original()

    monkeypatch.setattr(obj, "ref_count_down", release)
    assert engine._repeat_retrieval_leases.publish("r", 5, [("k", obj, True)])
    try:
        assert not engine.cleanup_memory_objs("r", epoch=0)
        assert obj.get_ref_count() == 2 and not obj.is_pinned
        assert engine.cleanup_memory_objs("r", epoch=0)
        assert obj.get_ref_count() == 1 and attempts == 2
    finally:
        monkeypatch.setattr(obj, "ref_count_down", original)
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_zero_epoch_does_not_take_new_event_after_epoch_selection(monkeypatch):
    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine

    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.event_manager = EventManager()
    engine._repeat_retrieval_leases = RetrievalLeases()
    engine.lookup_pins = {}
    engine._drain_after_host_return = MagicMock()
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[("key", obj)]])
        setattr(future, LOADING_EPOCH_ATTR, 2)
        original = engine.event_manager.abandon_or_take_done

        def publish_before_take(event_type, event_id, epoch=None):
            assert engine.event_manager.add_event(event_type, event_id, future)[0]
            engine.event_manager.update_event_status(
                event_type, event_id, EventStatus.DONE
            )
            monkeypatch.setattr(engine.event_manager, "abandon_or_take_done", original)
            return original(event_type, event_id, epoch=epoch)

        monkeypatch.setattr(
            engine.event_manager, "abandon_or_take_done", publish_before_take
        )
        assert engine.cleanup_memory_objs("r", epoch=0)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "r")
            == EventStatus.DONE
        )
        assert obj.is_pinned and obj.get_ref_count() == 2
        assert engine.cleanup_memory_objs("r", epoch=2)
        assert not obj.is_pinned and obj.get_ref_count() == 1
    finally:
        loop.close()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_zero_epoch_abandons_unversioned_pending_reservation():
    events = EventManager()
    leases = RetrievalLeases()
    token = events.reserve_lookup(EventType.LOADING, "r")
    assert token is not None
    assert not leases.retire_or_adopt_event(events, "r", 0)
    assert token.abandoned
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        assert events.register_reserved(EventType.LOADING, "r", token, future)
        assert events.publish_or_take_abandoned(EventType.LOADING, "r", future)
    finally:
        loop.close()


def test_zero_epoch_cleanup_does_not_abort_new_worker_after_selection(monkeypatch):
    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine

    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.event_manager = EventManager()
    engine._repeat_retrieval_leases = RetrievalLeases()
    engine.lookup_pins = {}
    engine._drain_after_host_return = MagicMock()
    manager = StorageManager.__new__(StorageManager)
    manager._tier_state_lock = threading.RLock()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_active_epochs = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager.tier_queue = TierWorkerQueue()
    manager.storage_backends = {}
    engine.storage_manager = manager
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[("key", obj)]])
        setattr(future, LOADING_EPOCH_ATTR, 2)
        original = engine.event_manager.abandon_or_take_done

        def publish_after_selection(event_type, event_id, epoch=None):
            assert engine.event_manager.add_event(event_type, event_id, future)[0]
            engine.event_manager.update_event_status(
                event_type, event_id, EventStatus.DONE
            )
            load = TierLoad(1, [], [0, 4], [1], 1, epoch=2)
            assert manager.tier_queue.note_lookup("r", 4, load)[0]
            assert manager.tier_queue.take_next_fitting(lambda _: True) is not None
            monkeypatch.setattr(engine.event_manager, "abandon_or_take_done", original)
            return original(event_type, event_id, epoch=epoch)

        monkeypatch.setattr(
            engine.event_manager, "abandon_or_take_done", publish_after_selection
        )
        assert engine.cleanup_memory_objs("r", epoch=0)
        assert manager.tier_queue.is_reading("r")
        assert not manager._tier_abort
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "r")
            == EventStatus.DONE
        )
        assert obj.is_pinned and obj.get_ref_count() == 2
        manager.tier_queue.finish("r")
        assert engine.cleanup_memory_objs("r", epoch=2)
        assert not obj.is_pinned and obj.get_ref_count() == 1
    finally:
        loop.close()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_exact_zero_epoch_cancels_legacy_waiting_worker():
    manager = StorageManager.__new__(StorageManager)
    manager._tier_state_lock = threading.RLock()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_active_epochs = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager.tier_queue = TierWorkerQueue()
    load = TierLoad(1, [], [0, 4], [1], 1, epoch=0)
    assert manager.tier_queue.note_lookup("r", 4, load)[0]
    assert manager.abort_tier_load("r", 0, exact_epoch=True)
    assert not manager.tier_queue.has_waiting()
