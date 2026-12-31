# SPDX-License-Identifier: Apache-2.0
"""
A prefetch that finishes after its request ended must still be released.

With async loading, ``lookup_unpin()`` -> ``cleanup_memory_objs()`` releases
what a lookup prefetched when the request never retrieved it. If the prefetch
is still loading at that point (e.g. the scheduler's lookup timed out on a slow
remote backend and the request went ahead without it), the cleanup used to
return early and nothing called it again: the objects kept the lookup's
reference and pin forever, so the local CPU backend could not evict them and
filled up.

These tests drive ``LMCacheEngine`` and ``EventManager`` with memory objects
that count pins and references.
"""

# Standard
from unittest.mock import MagicMock
import asyncio
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1 import cache_engine as cache_engine_module
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.event_manager import EventManager, EventStatus, EventType


class CountingObj:
    """A prefetched object: allocated (ref 1) and pinned by the lookup."""

    def __init__(self) -> None:
        self.ref = 1
        self.pin_count = 1
        self.went_negative = False
        self._lock = threading.Lock()

    @property
    def is_pinned(self) -> bool:
        return self.pin_count > 0

    def unpin(self) -> None:
        with self._lock:
            self.pin_count -= 1
            self.went_negative |= self.pin_count < 0

    def ref_count_down(self) -> None:
        with self._lock:
            self.ref -= 1
            self.went_negative |= self.ref < 0


def _released(obj: CountingObj) -> bool:
    return obj.ref == 0 and obj.pin_count == 0 and not obj.went_negative


def _held(obj: CountingObj) -> bool:
    return obj.ref == 1 and obj.pin_count == 1


def _key(i: int) -> CacheEngineKey:
    return CacheEngineKey("m", 1, 0, i, torch.bfloat16)


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


def _make_engine() -> LMCacheEngine:
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.event_manager = EventManager()
    engine.async_loading = True
    engine.lookup_pins = {}
    engine.storage_manager = None
    engine._pending_prefetch_cleanup = set()
    engine._pending_prefetch_cleanup_lock = threading.Lock()
    return engine


def _start_prefetch(engine, loop, lookup_id, objs):
    future = loop.create_future()
    engine.event_manager.add_event(EventType.LOADING, lookup_id, future)
    return future, [[(_key(i), obj) for i, obj in enumerate(objs)]]


def _finish_prefetch(engine, lookup_id, future, result) -> None:
    future.set_result(result)
    engine.event_manager.update_event_status(
        EventType.LOADING, lookup_id, status=EventStatus.DONE
    )


def _status(engine, lookup_id):
    return engine.event_manager.get_event_status(EventType.LOADING, lookup_id)


def test_prefetch_done_before_request_end_is_released_at_once(loop):
    engine = _make_engine()
    objs = [CountingObj() for _ in range(3)]
    future, result = _start_prefetch(engine, loop, "a", objs)
    _finish_prefetch(engine, "a", future, result)

    engine.lookup_unpin("a")

    assert all(_released(o) for o in objs)
    assert _status(engine, "a") == EventStatus.NOT_FOUND
    assert not engine._pending_prefetch_cleanup


def test_prefetch_loading_at_request_end_is_released_by_a_later_unpin(loop):
    engine = _make_engine()
    objs = [CountingObj() for _ in range(3)]
    future, result = _start_prefetch(engine, loop, "b", objs)

    engine.lookup_unpin("b")  # request ends while the prefetch is loading
    assert all(_held(o) for o in objs)
    assert engine._pending_prefetch_cleanup == {"b"}

    _finish_prefetch(engine, "b", future, result)
    engine.lookup_unpin("other")  # any later lookup_unpin releases it

    assert all(_released(o) for o in objs)
    assert _status(engine, "b") == EventStatus.NOT_FOUND
    assert not engine._pending_prefetch_cleanup


def test_prefetch_still_loading_at_a_later_unpin_stays_pending(loop):
    engine = _make_engine()
    objs = [CountingObj() for _ in range(2)]
    future, result = _start_prefetch(engine, loop, "c", objs)

    engine.lookup_unpin("c")
    engine.lookup_unpin("x")  # still loading: nothing to release yet
    assert all(_held(o) for o in objs)
    assert engine._pending_prefetch_cleanup == {"c"}

    _finish_prefetch(engine, "c", future, result)
    engine.lookup_unpin("y")
    assert all(_released(o) for o in objs)


def test_released_exactly_once_across_many_unpins(loop):
    engine = _make_engine()
    objs = [CountingObj() for _ in range(2)]
    future, result = _start_prefetch(engine, loop, "d", objs)
    engine.lookup_unpin("d")
    _finish_prefetch(engine, "d", future, result)

    for i in range(5):
        engine.lookup_unpin(f"z{i}")
    engine.cleanup_memory_objs("d")

    assert all(_released(o) for o in objs)


def test_pending_lookup_whose_event_is_gone_is_forgotten(loop):
    engine = _make_engine()
    objs = [CountingObj() for _ in range(2)]
    future, result = _start_prefetch(engine, loop, "e", objs)
    engine.lookup_unpin("e")
    _finish_prefetch(engine, "e", future, result)
    # Someone else consumed the event (e.g. a retrieve popped it).
    engine.event_manager.pop_event(EventType.LOADING, "e")

    engine.lookup_unpin("other")

    assert not engine._pending_prefetch_cleanup
    assert all(_held(o) for o in objs), "the event's new owner releases them"


def test_aborted_lookup_cleanup_message_while_loading_is_not_lost(loop):
    """The lookup server's LookupCleanupMsg path calls cleanup_memory_objs()."""
    engine = _make_engine()
    objs = [CountingObj() for _ in range(2)]
    future, result = _start_prefetch(engine, loop, "f", objs)

    engine.cleanup_memory_objs("f")  # still loading
    _finish_prefetch(engine, "f", future, result)
    engine.lookup_unpin("other")

    assert all(_released(o) for o in objs)


def test_new_lookup_with_the_same_id_settles_the_pending_cleanup(loop, monkeypatch):
    """A repeated lookup id (e.g. a preempted request) must not have its new
    prefetch released by the earlier lookup's pending cleanup."""
    engine = _make_engine()
    engine.storage_manager = MagicMock()
    engine.token_database = MagicMock()
    engine.token_database.process_tokens.return_value = iter(())
    engine.retrieve_locations = ["LocalCPUBackend"]
    engine.use_layerwise = False
    engine.num_layers = 1
    monkeypatch.setattr(
        cache_engine_module.asyncio, "run_coroutine_threadsafe", MagicMock()
    )

    old_objs = [CountingObj() for _ in range(2)]
    future, result = _start_prefetch(engine, loop, "g", old_objs)
    engine.lookup_unpin("g")
    _finish_prefetch(engine, "g", future, result)

    engine.async_lookup_and_prefetch(lookup_id="g", hashes=[], offsets=[])

    assert all(_released(o) for o in old_objs)
    assert not engine._pending_prefetch_cleanup

    # The new lookup's prefetch is not touched by later unpins of others.
    new_objs = [CountingObj() for _ in range(2)]
    future, result = _start_prefetch(engine, loop, "g", new_objs)
    _finish_prefetch(engine, "g", future, result)
    engine.lookup_unpin("other")
    assert all(_held(o) for o in new_objs)


def test_concurrent_unpins_release_each_object_once(loop):
    engine = _make_engine()
    pending = {}
    for i in range(50):
        objs = [CountingObj() for _ in range(4)]
        future, result = _start_prefetch(engine, loop, f"p{i}", objs)
        engine.lookup_unpin(f"p{i}")
        pending[f"p{i}"] = (objs, future, result)
    for lookup_id, (_, future, result) in pending.items():
        _finish_prefetch(engine, lookup_id, future, result)

    barrier = threading.Barrier(8)

    def worker(n: int) -> None:
        barrier.wait()
        for j in range(20):
            engine.lookup_unpin(f"t{n}-{j}")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all(_released(o) for objs, _, _ in pending.values() for o in objs)
    assert not engine._pending_prefetch_cleanup
