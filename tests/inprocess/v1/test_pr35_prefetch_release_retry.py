# SPDX-License-Identifier: Apache-2.0
import threading
from unittest.mock import MagicMock

import pytest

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
    import asyncio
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
    from types import SimpleNamespace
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
