# SPDX-License-Identifier: Apache-2.0
# Standard
from unittest.mock import MagicMock
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.event_manager import PrefetchReleaseQueue
from tests.inprocess.v1.test_tier_pipeline import _Backend, _manager


@pytest.mark.parametrize("failure", ["pin", "ref"])
def test_release_retries_only_unfinished_step(failure):
    owner = MagicMock()
    obj = MagicMock()
    good_owner, good_obj = MagicMock(), MagicMock()
    method = owner.release if failure == "pin" else obj.ref_count_down
    method.side_effect = [RuntimeError("injected"), None]
    queue = PrefetchReleaseQueue()
    queue.add([("bad", obj, owner), ("good", good_obj, good_owner)])
    assert queue.pending_count() == 1
    good_owner.release.assert_called_once_with()
    good_obj.ref_count_down.assert_called_once_with()
    if failure == "pin":
        obj.ref_count_down.assert_not_called()
    assert queue.retry()
    assert queue.pending_count() == 0
    assert owner.release.call_count == (2 if failure == "pin" else 1)
    assert obj.ref_count_down.call_count == (1 if failure == "pin" else 2)
    good_owner.release.assert_called_once_with()
    good_obj.ref_count_down.assert_called_once_with()


def test_concurrent_retry_releases_once():
    owner, obj = MagicMock(), MagicMock()
    owner.release.side_effect = [RuntimeError("injected"), None]
    queue = PrefetchReleaseQueue()
    queue.add([("key", obj, owner)])
    threads = [threading.Thread(target=queue.retry) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(3)
        assert not thread.is_alive()
    assert queue.pending_count() == 0
    assert owner.release.call_count == 2
    obj.ref_count_down.assert_called_once_with()


def test_storage_close_refuses_pending_release_and_can_retry():
    manager = _manager(True, _Backend(0))
    manager._prefetch_release_queue = PrefetchReleaseQueue()
    owner, obj = MagicMock(), MagicMock()
    owner.release.side_effect = [RuntimeError("initial"), RuntimeError("close"), None]
    manager._prefetch_release_queue.add([("key", obj, owner)])
    manager.storage_backends = {}
    manager.thread = MagicMock()
    manager.thread.is_alive.return_value = False
    with pytest.raises(RuntimeError, match="failed prefetch releases"):
        manager.close()
    assert manager._prefetch_release_queue.pending_count() == 1
    manager.close()
    assert manager._prefetch_release_queue.pending_count() == 0
    obj.ref_count_down.assert_called_once_with()


def test_engine_cleanup_retains_failed_release_for_retry():
    # Standard
    import asyncio

    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine
    from lmcache.inprocess.v1.event_manager import EventManager, EventStatus, EventType

    manager = _manager(True, _Backend(0))
    manager._prefetch_release_queue = PrefetchReleaseQueue()
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.storage_manager = manager
    engine.event_manager = EventManager()
    engine._drain_after_host_return = MagicMock()
    manager.abort_tier_load = MagicMock(return_value=False)
    obj = MagicMock()
    obj.is_pinned = True
    obj.unpin.side_effect = [RuntimeError("unpin failed"), None]
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[("key", obj)]])
        engine.event_manager.add_event(EventType.LOADING, "r", future)
        engine.event_manager.update_event_status(
            EventType.LOADING, "r", EventStatus.DONE
        )
        engine.cleanup_memory_objs("r")
        assert manager._prefetch_release_queue.pending_count() == 1
        obj.ref_count_down.assert_not_called()
        assert manager.retry_prefetch_releases()
        obj.ref_count_down.assert_called_once_with()
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "r")
            == EventStatus.NOT_FOUND
        )
    finally:
        loop.close()


def test_pending_gauge_tracks_retry_and_metric_failure():
    queue = PrefetchReleaseQueue()
    gauge = MagicMock()
    queue.bind_metric(gauge)
    gauge.set.assert_called_with(0)
    owner, obj = MagicMock(), MagicMock()
    owner.release.side_effect = [RuntimeError("release"), None]
    queue.add([("key", obj, owner)])
    gauge.set.assert_called_with(1)
    assert queue.retry()
    gauge.set.assert_called_with(0)
    broken = MagicMock()
    broken.set.side_effect = RuntimeError("metric")
    queue.bind_metric(broken)
    next_owner, next_obj = MagicMock(), MagicMock()
    queue.add([("next", next_obj, next_owner)])
    next_owner.release.assert_called_once_with()
    next_obj.ref_count_down.assert_called_once_with()


def test_engine_propagates_storage_close_failure_after_precheck():
    # Standard
    from types import SimpleNamespace

    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine

    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine._reclaim_failed_transfers = MagicMock(return_value=True)
    engine.hidden_state_store = None
    engine.lmcache_worker = None
    storage = SimpleNamespace(
        retry_prefetch_releases=MagicMock(return_value=True),
        close=MagicMock(side_effect=[RuntimeError("failed prefetch releases"), None]),
    )
    engine.storage_manager = storage
    with pytest.raises(RuntimeError, match="failed prefetch releases"):
        engine.close()
    engine.close()
    assert storage.close.call_count == 2


def test_backend_close_failure_preserves_loop_and_retries_once():
    manager = _manager(True, _Backend(0))
    first, second, third = MagicMock(), MagicMock(), MagicMock()
    second.close.side_effect = [RuntimeError("injected close"), None]
    manager.storage_backends = {"first": first, "second": second, "third": third}
    manager.loop = MagicMock()
    manager.loop.is_running.return_value = True
    manager.thread = MagicMock()
    manager.thread.is_alive.return_value = False
    with pytest.raises(RuntimeError, match="injected close"):
        manager.close()
    first.close.assert_called_once_with()
    third.close.assert_not_called()
    manager.loop.call_soon_threadsafe.assert_not_called()
    manager.close()
    first.close.assert_called_once_with()
    assert second.close.call_count == 2
    third.close.assert_called_once_with()
    manager.loop.call_soon_threadsafe.assert_called_once_with(manager.loop.stop)


def test_loop_stop_failure_is_propagated_without_reclosing_backend():
    manager = _manager(True, _Backend(0))
    backend = MagicMock()
    manager.storage_backends = {"backend": backend}
    manager.loop = MagicMock()
    manager.loop.is_running.return_value = True
    manager.loop.call_soon_threadsafe.side_effect = [RuntimeError("loop"), None]
    manager.thread = MagicMock()
    manager.thread.is_alive.return_value = False
    with pytest.raises(RuntimeError, match="loop"):
        manager.close()
    manager.close()
    backend.close.assert_called_once_with()


def test_close_timeout_is_not_reported_as_success():
    manager = _manager(True, _Backend(0))
    manager.storage_backends = {}
    manager.loop = MagicMock()
    manager.loop.is_running.return_value = False
    manager.thread = MagicMock()
    manager.thread.is_alive.side_effect = [True, True, False]
    with pytest.raises(TimeoutError, match="did not terminate"):
        manager.close()
    manager.close()
    manager.thread.join.assert_called_once_with(timeout=10.0)


def test_concurrent_close_does_not_repeat_backend_close():
    manager = _manager(True, _Backend(0))
    manager._close_lock = threading.RLock()
    backend = MagicMock()
    manager.storage_backends = {"backend": backend}
    manager.loop = MagicMock()
    manager.loop.is_running.return_value = False
    manager.thread = MagicMock()
    manager.thread.is_alive.return_value = False
    threads = [threading.Thread(target=manager.close) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(3)
        assert not thread.is_alive()
    backend.close.assert_called_once_with()


def test_close_does_not_close_backend_during_active_lookup():
    # Standard
    import asyncio

    class Backend:
        def __init__(self):
            self.entered = threading.Event()
            self.resume = threading.Event()
            self.close = MagicMock()

        async def batched_async_contains(self, *_args):
            self.entered.set()
            await asyncio.to_thread(self.resume.wait)
            return 0

    backend = Backend()
    manager = _manager(True, backend)
    manager._prefetch_lifecycle_lock = threading.Lock()
    manager._prefetch_inflight = 0
    manager._prefetch_closing = False
    manager.storage_backends = {"backend": backend}
    manager.thread = MagicMock()
    manager.thread.is_alive.return_value = False
    errors = []

    def query():
        try:
            asyncio.run(
                manager.async_lookup_and_prefetch("r", ["key"], [0, 4], epoch=1)
            )
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=query)
    thread.start()
    try:
        assert backend.entered.wait(3)
        with pytest.raises(RuntimeError, match="prefetch queries are active"):
            manager.close()
        backend.close.assert_not_called()
        with pytest.raises(RuntimeError, match="closing"):
            manager.begin_prefetch_query()
        backend.resume.set()
        thread.join(3)
        assert not thread.is_alive() and not errors
        manager.close()
        backend.close.assert_called_once_with()
    finally:
        backend.resume.set()
        thread.join(3)


def test_engine_tracks_query_before_coroutine_starts(monkeypatch):
    # Standard
    from concurrent.futures import Future
    from types import SimpleNamespace
    import asyncio

    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine
    from lmcache.inprocess.v1.event_manager import EventManager

    manager = _manager(False, _Backend(0))
    manager._prefetch_lifecycle_lock = threading.Lock()
    manager._prefetch_inflight = 0
    manager._prefetch_closing = False
    manager.storage_backends = {}
    manager.thread = MagicMock()
    manager.thread.is_alive.return_value = False
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.storage_manager = manager
    engine.event_manager = EventManager()
    engine.token_database = SimpleNamespace(process_tokens=lambda **kwargs: [])
    engine.retrieve_locations = None
    engine.use_layerwise = False
    scheduled = Future()

    def fake_schedule(coro, _loop):
        coro.close()
        return scheduled

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", fake_schedule)
    engine.async_lookup_and_prefetch("r", hashes=[], offsets=[])
    with pytest.raises(RuntimeError, match="prefetch queries are active"):
        manager.close()
    scheduled.set_result(None)
    manager.close()


def test_close_waits_for_legacy_background_read_and_completion_callback():
    # Standard
    from types import SimpleNamespace
    import asyncio

    # First Party
    from lmcache.inprocess.v1.event_manager import EventManager

    class Backend:
        def __init__(self):
            self.started = asyncio.Event()
            self.gate = asyncio.Event()
            self.close = MagicMock()

        async def batched_async_contains(self, *_args):
            return 1

        async def batched_get_non_blocking(self, *_args):
            self.started.set()
            await self.gate.wait()
            return []

    async def run():
        backend = Backend()
        manager = _manager(False, backend)
        manager._prefetch_lifecycle_lock = threading.Lock()
        manager._prefetch_inflight = 0
        manager._prefetch_closing = False
        manager.storage_backends = {"backend": backend}
        manager.event_manager = EventManager()
        manager.async_serializer = SimpleNamespace(run=lambda coro, _n: coro)
        manager.thread = MagicMock()
        manager.thread.is_alive.return_value = False
        await manager.async_lookup_and_prefetch("r", ["key"], [0, 4])
        await asyncio.wait_for(backend.started.wait(), 3)
        with pytest.raises(RuntimeError, match="prefetch queries are active"):
            manager.close()
        backend.close.assert_not_called()
        backend.gate.set()
        for _ in range(100):
            if not manager._prefetch_inflight:
                break
            await asyncio.sleep(0.01)
        assert manager._prefetch_inflight == 0
        manager.close()
        backend.close.assert_called_once_with()

    asyncio.run(run())


def test_cancelled_aggregate_keeps_backend_open_until_child_reclaimed():
    # Standard
    from types import SimpleNamespace
    import asyncio

    # First Party
    from lmcache.inprocess.v1.event_manager import EventManager, EventStatus, EventType

    class Backend:
        def __init__(self):
            self.started = asyncio.Event()
            self.gate = asyncio.Event()
            self.close = MagicMock()
            self.obj = MagicMock(is_pinned=True)

        async def batched_async_contains(self, *_args):
            return 1

        async def batched_get_non_blocking(self, *_args):
            self.started.set()
            await self.gate.wait()
            return [self.obj]

    async def run():
        backend = Backend()
        manager = _manager(False, backend)
        manager._prefetch_lifecycle_lock = threading.Lock()
        manager._prefetch_inflight = 0
        manager._prefetch_closing = False
        manager.storage_backends = {"backend": backend}
        manager.event_manager = EventManager()
        manager.async_serializer = SimpleNamespace(run=lambda coro, _n: coro)
        manager.thread = MagicMock()
        manager.thread.is_alive.return_value = False
        await manager.async_lookup_and_prefetch("r", ["key"], [0, 4], pin=True)
        await asyncio.wait_for(backend.started.wait(), 3)
        future = manager.event_manager.events[EventType.LOADING][EventStatus.ONGOING][
            "r"
        ]
        future.cancel()
        for _ in range(100):
            if (
                manager.event_manager.get_event_status(EventType.LOADING, "r")
                == EventStatus.NOT_FOUND
            ):
                break
            await asyncio.sleep(0.01)
        assert (
            manager.event_manager.get_event_status(EventType.LOADING, "r")
            == EventStatus.NOT_FOUND
        )
        with pytest.raises(RuntimeError, match="prefetch queries are active"):
            manager.close()
        backend.close.assert_not_called()
        backend.gate.set()
        for _ in range(100):
            if not manager._prefetch_inflight:
                break
            await asyncio.sleep(0.01)
        assert not manager._prefetch_inflight
        backend.obj.unpin.assert_called_once_with()
        backend.obj.ref_count_down.assert_called_once_with()
        manager.close()
        backend.close.assert_called_once_with()

    asyncio.run(run())


def test_split_read_keeps_backend_open_until_callback():
    # Standard
    from types import SimpleNamespace
    import asyncio

    # First Party
    from lmcache.inprocess.v1.event_manager import EventManager
    from lmcache.inprocess.v1.tier_pipeline import TierLoad, TierRead

    class Backend:
        def __init__(self):
            self.started = asyncio.Event()
            self.gate = asyncio.Event()
            self.close = MagicMock()

        async def batched_get_non_blocking(self, *_args):
            self.started.set()
            await self.gate.wait()
            return []

    async def run():
        backend = Backend()
        manager = _manager(True, backend)
        manager._prefetch_lifecycle_lock = threading.Lock()
        manager._prefetch_inflight = 0
        manager._prefetch_closing = False
        manager.storage_backends = {"backend": backend}
        manager.event_manager = EventManager()
        manager.async_serializer = SimpleNamespace(run=lambda coro, _n: coro)
        manager.thread = MagicMock()
        manager.thread.is_alive.return_value = False
        load = TierLoad(
            num_chunks=1,
            tiers=[TierRead(backend, ["key"], 1, [0, 4])],
            cum_chunk_lengths_total=[0, 4],
            tier_expected_chunks=[1],
            keys_per_chunk=1,
            epoch=1,
            owns_lookup_pins=False,
        )
        assert manager.tier_queue.note_lookup("r", 4, load)[0]
        assert manager.tier_queue.take_next_fitting(lambda _load: True) is not None
        assert manager.begin_prefetch_query()
        manager._launch_tier_get("r", load)
        manager.finish_prefetch_query()
        await asyncio.wait_for(backend.started.wait(), 3)
        with pytest.raises(RuntimeError, match="prefetch queries are active"):
            manager.close()
        backend.close.assert_not_called()
        backend.gate.set()
        for _ in range(100):
            if not manager._prefetch_inflight:
                break
            await asyncio.sleep(0.01)
        assert not manager._prefetch_inflight
        manager.close()
        backend.close.assert_called_once_with()

    asyncio.run(run())


def test_close_discards_unpinned_queued_split_load():
    # First Party
    from lmcache.inprocess.v1.tier_pipeline import TierLoad

    manager = _manager(True, _Backend(0))
    manager._prefetch_lifecycle_lock = threading.Lock()
    manager._prefetch_inflight = 0
    manager._prefetch_closing = False
    manager.storage_backends = {}
    manager.thread = MagicMock()
    manager.thread.is_alive.return_value = False
    load = TierLoad(
        num_chunks=1,
        tiers=[],
        cum_chunk_lengths_total=[0, 4],
        tier_expected_chunks=[1],
        keys_per_chunk=1,
        owns_lookup_pins=False,
    )
    assert manager.tier_queue.note_lookup("r", 4, load)[0]
    manager.close()
    assert not manager.tier_queue.has_waiting()


def test_close_blocks_while_split_drain_is_queued(patch_review_method):
    # Standard
    from types import SimpleNamespace
    import asyncio

    # First Party
    from lmcache.inprocess.v1.tier_pipeline import TierLoad

    async def run():
        manager = _manager(True, _Backend(0))
        manager._prefetch_lifecycle_lock = threading.Lock()
        manager._prefetch_inflight = 0
        manager._prefetch_closing = False
        manager._tier_drain_task = None
        manager._tier_drain_again = False
        patch_review_method(manager, "_aligned_chunk_bytes", lambda: 4)
        patch_review_method(manager, "_preload_allocatable_bytes", lambda: 0)
        manager.storage_backends = {}
        manager.thread = MagicMock()
        manager.thread.is_alive.return_value = False
        callbacks = []
        manager.loop = SimpleNamespace(
            is_running=lambda: True,
            call_soon_threadsafe=callbacks.append,
            create_task=asyncio.create_task,
            stop=lambda: None,
        )
        load = TierLoad(
            num_chunks=1,
            tiers=[],
            cum_chunk_lengths_total=[0, 4],
            tier_expected_chunks=[1],
            keys_per_chunk=1,
            owns_lookup_pins=False,
        )
        assert manager.tier_queue.note_lookup("r", 4, load)[0]
        manager._schedule_tier_drain()
        assert len(callbacks) == 1
        with pytest.raises(RuntimeError, match="prefetch queries are active"):
            manager.close()
        callbacks.pop()()
        await manager._tier_drain_task
        await asyncio.sleep(0)
        assert manager._prefetch_inflight == 0
        manager.close()
        assert not manager.tier_queue.has_waiting()

    asyncio.run(run())


def test_cancelled_split_aggregate_waits_for_child_reclaim():
    # Standard
    from types import SimpleNamespace
    import asyncio

    # First Party
    from lmcache.inprocess.v1.event_manager import EventManager, EventStatus, EventType
    from lmcache.inprocess.v1.tier_pipeline import TierLoad, TierRead

    class Backend:
        def __init__(self):
            self.started = asyncio.Event()
            self.gate = asyncio.Event()
            self.close = MagicMock()
            self.obj = MagicMock(is_pinned=False)

        async def batched_get_non_blocking(self, *_args):
            self.started.set()
            await self.gate.wait()
            return [self.obj]

    async def run():
        backend = Backend()
        manager = _manager(True, backend)
        manager._prefetch_lifecycle_lock = threading.Lock()
        manager._prefetch_inflight = 0
        manager._prefetch_closing = False
        manager.storage_backends = {"backend": backend}
        manager.event_manager = EventManager()
        manager.async_serializer = SimpleNamespace(run=lambda coro, _n: coro)
        manager.thread = MagicMock()
        manager.thread.is_alive.return_value = False
        load = TierLoad(
            num_chunks=1,
            tiers=[TierRead(backend, ["key"], 1, [0, 4])],
            cum_chunk_lengths_total=[0, 4],
            tier_expected_chunks=[1],
            keys_per_chunk=1,
            epoch=1,
            owns_lookup_pins=False,
        )
        assert manager.tier_queue.note_lookup("r", 4, load)[0]
        assert manager.tier_queue.take_next_fitting(lambda _load: True) is not None
        assert manager.begin_prefetch_query()
        manager._launch_tier_get("r", load)
        manager.finish_prefetch_query()
        await asyncio.wait_for(backend.started.wait(), 3)
        future = manager.event_manager.events[EventType.LOADING][EventStatus.ONGOING][
            "r"
        ]
        future.cancel()
        for _ in range(100):
            if (
                manager.event_manager.get_event_status(EventType.LOADING, "r")
                == EventStatus.NOT_FOUND
            ):
                break
            await asyncio.sleep(0.01)
        with pytest.raises(RuntimeError, match="prefetch queries are active"):
            manager.close()
        backend.close.assert_not_called()
        backend.gate.set()
        for _ in range(100):
            if not manager._prefetch_inflight:
                break
            await asyncio.sleep(0.01)
        assert manager._prefetch_inflight == 0
        backend.obj.ref_count_down.assert_called_once_with()
        manager.close()
        backend.close.assert_called_once_with()

    asyncio.run(run())


def test_split_partial_launch_failure_releases_close_count():
    # Standard
    from types import SimpleNamespace
    import asyncio

    # First Party
    from lmcache.inprocess.v1.event_manager import EventManager
    from lmcache.inprocess.v1.tier_pipeline import TierLoad, TierRead

    class Backend:
        def __init__(self, fail=False):
            self.fail = fail

        def batched_get_non_blocking(self, *_args):
            if self.fail:
                raise RuntimeError("injected GET setup")

            async def read():
                await asyncio.sleep(0.01)
                return []

            return read()

    async def run():
        first, second = Backend(), Backend(fail=True)
        manager = _manager(True, first)
        manager._prefetch_lifecycle_lock = threading.Lock()
        manager._prefetch_inflight = 0
        manager._prefetch_closing = False
        manager.storage_backends = {}
        manager.event_manager = EventManager()
        manager.async_serializer = SimpleNamespace(run=lambda coro, _n: coro)
        manager.thread = MagicMock()
        manager.thread.is_alive.return_value = False
        load = TierLoad(
            num_chunks=2,
            tiers=[
                TierRead(first, ["a"], 1, [0, 4]),
                TierRead(second, ["b"], 1, [0, 4]),
            ],
            cum_chunk_lengths_total=[0, 4, 8],
            tier_expected_chunks=[1, 1],
            keys_per_chunk=1,
            epoch=1,
            owns_lookup_pins=False,
        )
        assert manager.tier_queue.note_lookup("r", 8, load)[0]
        assert manager.tier_queue.take_next_fitting(lambda _load: True) is not None
        assert manager.begin_prefetch_query()
        with pytest.raises(RuntimeError, match="injected GET setup"):
            manager._launch_tier_get("r", load)
        manager.finish_prefetch_query()
        for _ in range(100):
            if not manager._prefetch_inflight:
                break
            await asyncio.sleep(0.01)
        assert manager._prefetch_inflight == 0
        manager.close()

    asyncio.run(run())


def test_engine_close_retries_unconsumed_legacy_prefetch():
    # Standard
    import asyncio

    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine
    from lmcache.inprocess.v1.event_manager import EventManager, EventStatus, EventType

    manager = _manager(False, _Backend(0))
    manager._prefetch_lifecycle_lock = threading.Lock()
    manager._prefetch_inflight = 0
    manager._prefetch_closing = False
    manager._prefetch_release_queue = PrefetchReleaseQueue()
    backend = MagicMock()
    manager.storage_backends = {"backend": backend}
    manager.thread = MagicMock()
    manager.thread.is_alive.return_value = False
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.storage_manager = manager
    engine.event_manager = EventManager()
    engine._reclaim_failed_transfers = MagicMock(return_value=True)
    engine.hidden_state_store = None
    engine.lmcache_worker = None
    obj = MagicMock(is_pinned=True)
    obj.unpin.side_effect = [RuntimeError("unpin"), RuntimeError("unpin"), None]
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[("key", obj)]])
        engine.event_manager.add_event(EventType.LOADING, "r", future)
        engine.event_manager.update_event_status(
            EventType.LOADING, "r", EventStatus.DONE
        )
        with pytest.raises(RuntimeError, match="failed prefetch releases"):
            engine.close()
        assert manager._prefetch_release_queue.pending_count() == 1
        backend.close.assert_not_called()
        obj.ref_count_down.assert_not_called()
        engine.close()
        assert manager._prefetch_release_queue.pending_count() == 0
        obj.ref_count_down.assert_called_once_with()
        backend.close.assert_called_once_with()
    finally:
        loop.close()


def test_engine_close_preserves_done_prefetch_while_query_is_active():
    # Standard
    import asyncio

    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine
    from lmcache.inprocess.v1.event_manager import EventManager, EventStatus, EventType

    manager = _manager(False, _Backend(0))
    manager._prefetch_lifecycle_lock = threading.Lock()
    manager._prefetch_inflight = 0
    manager._prefetch_closing = False
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.storage_manager = manager
    engine.event_manager = EventManager()
    obj = MagicMock(is_pinned=False)
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[("key", obj)]])
        engine.event_manager.add_event(EventType.LOADING, "r", future)
        engine.event_manager.update_event_status(
            EventType.LOADING, "r", EventStatus.DONE
        )
        assert manager.begin_prefetch_query()
        with pytest.raises(RuntimeError, match="prefetch queries are active"):
            engine.close()
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "r")
            == EventStatus.DONE
        )
        obj.ref_count_down.assert_not_called()
        manager.finish_prefetch_query()
    finally:
        loop.close()


@pytest.mark.parametrize("failure", ["pin", "reference"])
def test_engine_fallback_release_retains_ownership_until_retry(failure):
    # Standard
    from types import SimpleNamespace
    import asyncio

    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine
    from lmcache.inprocess.v1.event_manager import EventManager, EventStatus, EventType

    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.storage_manager = SimpleNamespace(
        abort_tier_load=MagicMock(return_value=False),
        notify_host_memory_returned=MagicMock(),
        close=MagicMock(),
    )
    engine.event_manager = EventManager()
    engine._reclaim_failed_transfers = MagicMock(return_value=True)
    engine.hidden_state_store = None
    engine.lmcache_worker = None
    obj = MagicMock(is_pinned=True)
    method = obj.unpin if failure == "pin" else obj.ref_count_down
    method.side_effect = RuntimeError("injected release failure")
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[("key", obj)]])
        engine.event_manager.add_event(EventType.LOADING, "r", future)
        engine.event_manager.update_event_status(
            EventType.LOADING, "r", EventStatus.DONE
        )
        assert engine.cleanup_memory_objs("r") is True
        assert engine._fallback_release_queue.pending_count() == 1
        assert engine.cleanup_memory_objs("r") is True
        with pytest.raises(RuntimeError, match="failed fallback prefetch releases"):
            engine.close()
        engine.storage_manager.close.assert_not_called()
        method.side_effect = None
        engine.close()
        assert engine._fallback_release_queue.pending_count() == 0
        engine.storage_manager.close.assert_called_once()
        if failure == "pin":
            obj.ref_count_down.assert_called_once()
        else:
            obj.unpin.assert_called_once()
    finally:
        loop.close()


def test_engine_close_fallback_respects_entry_pin_ownership():
    # Standard
    from types import SimpleNamespace
    import asyncio

    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine
    from lmcache.inprocess.v1.event_manager import (
        EventManager,
        EventStatus,
        EventType,
        PrefetchEntry,
    )

    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.storage_manager = SimpleNamespace(close=MagicMock())
    engine.event_manager = EventManager()
    engine._reclaim_failed_transfers = MagicMock(return_value=True)
    engine.hidden_state_store = None
    engine.lmcache_worker = None
    obj = MagicMock(is_pinned=True)  # An independent owner holds this pin.
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[PrefetchEntry("key", obj, False)]])
        engine.event_manager.add_event(EventType.LOADING, "r", future)
        engine.event_manager.update_event_status(
            EventType.LOADING, "r", EventStatus.DONE
        )
        engine.close()
        obj.unpin.assert_not_called()
        obj.ref_count_down.assert_called_once()
        engine.storage_manager.close.assert_called_once()
    finally:
        loop.close()


@pytest.mark.parametrize("failure", ["pin", "ref"])
def test_failed_release_recovers_while_idle(failure):
    queue = PrefetchReleaseQueue()
    queue._RETRY_INTERVAL = 0.01
    owner, obj = MagicMock(), MagicMock()
    recovered = threading.Event()
    allow = threading.Event()
    method = owner.release if failure == "pin" else obj.ref_count_down

    def release():
        if not allow.is_set():
            raise RuntimeError("temporary release failure")
        recovered.set()

    method.side_effect = release
    queue.add([("key", obj, owner)])
    assert queue.pending_count() == 1
    if failure == "pin":
        obj.ref_count_down.assert_not_called()
    allow.set()
    assert recovered.wait(3)
    # Synchronize with the worker after the callback has returned.
    assert queue.pending_count() == 0
    if failure == "ref":
        owner.release.assert_called_once_with()
    else:
        obj.ref_count_down.assert_called_once_with()


def test_retry_thread_start_failure_preserves_ownership(monkeypatch):
    queue = PrefetchReleaseQueue()
    owner, obj = MagicMock(), MagicMock()
    owner.release.side_effect = [RuntimeError("release"), None]
    with monkeypatch.context() as patcher:
        patcher.setattr(
            threading.Thread, "start", MagicMock(side_effect=RuntimeError("start"))
        )
        with pytest.raises(RuntimeError, match="start"):
            queue.add([("key", obj, owner)])
    assert queue.pending_count() == 1
    obj.ref_count_down.assert_not_called()
    assert queue.retry()
    obj.ref_count_down.assert_called_once_with()


@pytest.mark.parametrize("operation", ["close", "recreate"])
def test_dynamic_backend_close_failure_keeps_backend_for_retry(operation, monkeypatch):
    # Standard
    from collections import OrderedDict
    from types import SimpleNamespace

    # First Party
    from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
    import lmcache.inprocess.v1.storage_backend.storage_manager as storage_module

    manager = StorageManager.__new__(StorageManager)
    backend = MagicMock()
    backend.close.side_effect = [RuntimeError("pending releases"), None]
    manager.storage_backends = OrderedDict(LocalCPUBackend=backend)
    manager.local_cpu_backend = backend
    manager.non_allocator_backends = ["LocalCPUBackend"]
    manager.manager_lock = threading.Lock()
    manager.config = SimpleNamespace(local_cpu=True, extra_config={})
    manager.metadata = SimpleNamespace()
    manager.loop = MagicMock()
    manager.lmcache_worker = None
    replacement = MagicMock()
    factory = MagicMock(return_value=OrderedDict(LocalCPUBackend=replacement))
    monkeypatch.setattr(storage_module, "CreateStorageBackends", factory)
    monkeypatch.setattr(storage_module, "is_cuda_worker", lambda _metadata: False)

    def invoke():
        if operation == "close":
            return manager.close_backend("LocalCPUBackend")
        return manager.recreate_backend("LocalCPUBackend")

    with pytest.raises(RuntimeError, match="pending releases"):
        invoke()
    assert manager.storage_backends["LocalCPUBackend"] is backend
    assert manager.local_cpu_backend is backend
    assert manager.non_allocator_backends == ["LocalCPUBackend"]
    factory.assert_not_called()
    invoke()
    assert backend.close.call_count == 2
    if operation == "close":
        assert "LocalCPUBackend" not in manager.storage_backends
        assert manager.local_cpu_backend is None
        factory.assert_not_called()
    else:
        assert manager.storage_backends["LocalCPUBackend"] is replacement
        assert manager.local_cpu_backend is replacement
        factory.assert_called_once()


def test_storage_close_keeps_cpu_allocator_until_dependent_backend_closes():
    manager = _manager(True, _Backend(0))
    cpu, disk = MagicMock(), MagicMock()
    order = []
    attempts = {"count": 0}

    def close_disk():
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("disk busy")
        order.append("disk")

    disk.close.side_effect = close_disk
    cpu.close.side_effect = lambda: order.append("cpu")
    manager.storage_backends = {"LocalCPUBackend": cpu, "LocalDiskBackend": disk}
    manager.thread = MagicMock()
    manager.thread.is_alive.return_value = False
    with pytest.raises(RuntimeError, match="disk busy"):
        manager.close()
    cpu.close.assert_not_called()
    manager.close()
    assert order == ["disk", "cpu"]
