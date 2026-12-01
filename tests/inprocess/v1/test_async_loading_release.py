# SPDX-License-Identifier: Apache-2.0
"""Async-loaded memory objects must be released exactly once.

With async loading, ``retrieve()`` releases the objects it loads (unpin +
``ref_count_down``). If the LOADING event stays in the event manager,
``lookup_unpin()`` -> ``cleanup_memory_objs()`` releases them a second time when
the request finishes:

- an object loaded from a peer (P2P) goes to ref count -1;
- an object served from the local CPU cache loses the cache's own reference and
  is freed while still in ``hot_cache``, so a later hit reads reused memory.

The objects below count pins and references; ``LMCacheEngine.retrieve()`` runs
with a recording GPU connector.
"""

# Standard
from collections.abc import Callable, Generator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
import asyncio

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.event_manager import EventManager, EventStatus, EventType
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager

CHUNK = 256


class CountingMemoryObj:
    def __init__(self, name: str, ref: int, pin: int, in_cache: bool) -> None:
        self.name = name
        self.ref = ref
        self.pin_count = pin
        self.in_cache = in_cache
        self.went_negative = False
        self.freed = False

    @property
    def is_pinned(self) -> bool:
        return self.pin_count > 0

    def pin(self) -> None:
        self.pin_count += 1

    def unpin(self) -> None:
        self.pin_count -= 1
        self.went_negative |= self.pin_count < 0

    def ref_count_down(self) -> None:
        self.ref -= 1
        self.went_negative |= self.ref < 0
        if self.ref <= 0 and self.pin_count <= 0:
            self.freed = True

    def get_size(self) -> int:
        return 1


def local_cpu_hit(i: int) -> CountingMemoryObj:
    # held by hot_cache (ref 1), pinned by batched_async_contains,
    # referenced again by batched_get_non_blocking
    return CountingMemoryObj(f"local{i}", ref=2, pin=1, in_cache=True)


def p2p_hit(i: int) -> CountingMemoryObj:
    # allocated (ref 1) and pinned by P2PBackend.batched_get_non_blocking
    return CountingMemoryObj(f"p2p{i}", ref=1, pin=1, in_cache=False)


def key(i: int) -> CacheEngineKey:
    return CacheEngineKey("model", 1, 0, i, torch.bfloat16)


@pytest.fixture
def loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


def make_engine(event_manager: EventManager) -> LMCacheEngine:
    # Any: the test replaces typed attributes with stand-ins.
    engine: Any = LMCacheEngine.__new__(LMCacheEngine)
    engine.event_manager = event_manager
    engine.async_loading = True
    engine.lookup_pins = {}
    engine.storage_manager = None
    engine.save_only_first_rank = False
    engine.remove_after_retrieve = False
    engine.kvcache_check_log_enabled = False
    engine._init_failed = False
    engine._health_monitor = None
    engine.gpu_connector = MagicMock()
    engine.stats_monitor = MagicMock()
    retrieve_stats = engine.stats_monitor.on_retrieve_request.return_value
    retrieve_stats.time_to_retrieve.return_value = 0.0
    engine.token_database = SimpleNamespace(
        process_tokens=lambda tokens, mask, request_configs: [
            (i * CHUNK, (i + 1) * CHUNK, key(i)) for i in range(len(tokens) // CHUNK)
        ]
    )
    return engine


def add_done_loading_event(
    em: EventManager,
    loop: asyncio.AbstractEventLoop,
    req_id: str,
    result: list[list[tuple[CacheEngineKey, CountingMemoryObj]]],
) -> asyncio.Future:
    fut = loop.create_future()
    fut.set_result(result)
    em.add_event(EventType.LOADING, req_id, fut)
    em.update_event_status(EventType.LOADING, req_id, status=EventStatus.DONE)
    return fut


def retrieve(engine: LMCacheEngine, num_chunks: int, req_id: str = "req") -> None:
    engine.retrieve(list(range(num_chunks * CHUNK)), req_id=req_id)


def assert_released_once(objs: list[CountingMemoryObj]) -> None:
    for obj in objs:
        assert not obj.went_negative, f"{obj.name} released twice"
        if obj.in_cache:
            assert (obj.ref, obj.pin_count, obj.freed) == (1, 0, False), (
                f"{obj.name}: ref={obj.ref} pin={obj.pin_count} freed={obj.freed}; "
                "expected only the cache's own reference"
            )
        else:
            assert (obj.ref, obj.pin_count, obj.freed) == (0, 0, True), (
                f"{obj.name}: ref={obj.ref} pin={obj.pin_count} freed={obj.freed}"
            )


@pytest.mark.parametrize("make_obj", [local_cpu_hit, p2p_hit])
def test_retrieved_objects_are_released_once(
    loop: asyncio.AbstractEventLoop, make_obj: Callable[[int], CountingMemoryObj]
) -> None:
    em = EventManager()
    objs = [make_obj(i) for i in range(3)]
    add_done_loading_event(em, loop, "req", [[(key(i), o) for i, o in enumerate(objs)]])
    engine = make_engine(em)

    retrieve(engine, 3)
    engine.lookup_unpin("req")  # wait_for_save at the end of the request

    assert_released_once(objs)
    assert em.get_event_status(EventType.LOADING, "req") == EventStatus.NOT_FOUND


@pytest.mark.parametrize("make_obj", [local_cpu_hit, p2p_hit])
def test_objects_are_released_once_when_the_gpu_copy_raises(
    loop: asyncio.AbstractEventLoop, make_obj: Callable[[int], CountingMemoryObj]
) -> None:
    em = EventManager()
    objs = [make_obj(i) for i in range(3)]
    add_done_loading_event(em, loop, "req", [[(key(i), o) for i, o in enumerate(objs)]])
    engine = make_engine(em)
    engine.gpu_connector.batched_to_gpu.side_effect = RuntimeError("copy failed")

    with pytest.raises(RuntimeError, match="copy failed"):
        retrieve(engine, 3)
    engine.lookup_unpin("req")

    assert_released_once(objs)


def test_unused_prefetched_objects_return_pin_and_ref(
    loop: asyncio.AbstractEventLoop,
) -> None:
    em = EventManager()
    objs = [local_cpu_hit(0), local_cpu_hit(1), p2p_hit(2)]
    add_done_loading_event(em, loop, "req", [[(key(i), o) for i, o in enumerate(objs)]])
    engine = make_engine(em)

    retrieve(engine, 1)  # the request only needs the first chunk
    engine.lookup_unpin("req")

    assert_released_once(objs)


def test_never_retrieved_prefetch_is_released_by_cleanup(
    loop: asyncio.AbstractEventLoop,
) -> None:
    em = EventManager()
    objs = [local_cpu_hit(0), p2p_hit(1)]
    add_done_loading_event(em, loop, "req", [[(key(i), o) for i, o in enumerate(objs)]])
    engine = make_engine(em)

    engine.lookup_unpin("req")  # e.g. aborted before the load ran

    assert_released_once(objs)


def test_prefetch_gap_releases_dropped_objects_once(
    loop: asyncio.AbstractEventLoop,
) -> None:
    # tier 0 expected 2 chunks but returned 1, so tier 1 cannot be used
    objs = [local_cpu_hit(0), p2p_hit(2), p2p_hit(3)]
    res = [[(key(0), objs[0])], [(key(2), objs[1]), (key(3), objs[2])]]
    storage_manager = StorageManager.__new__(StorageManager)
    storage_manager.event_manager = EventManager()
    storage_manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=lambda *args: None
    )
    fut = loop.create_future()
    fut.set_result(res)
    storage_manager.event_manager.add_event(EventType.LOADING, "req", fut)
    storage_manager.prefetch_all_done_callback(
        fut, "req", [0, 256, 512, 768, 1024], [2, 2], keys_per_chunk=1
    )
    engine = make_engine(storage_manager.event_manager)

    retrieve(engine, 4)
    engine.lookup_unpin("req")

    assert_released_once(objs)


def test_prefetch_result_is_trimmed_before_the_event_is_done(
    loop: asyncio.AbstractEventLoop,
) -> None:
    # cleanup_memory_objs() may pop a done event from another thread, so the
    # event must not be done while released objects are still in its result.
    objs = [local_cpu_hit(0), p2p_hit(2)]
    res = [[(key(0), objs[0])], [(key(2), objs[1])]]
    storage_manager = StorageManager.__new__(StorageManager)
    event_manager = EventManager()
    storage_manager.event_manager = event_manager
    storage_manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=lambda *args: None
    )
    fut = loop.create_future()
    fut.set_result(res)
    event_manager.add_event(EventType.LOADING, "req", fut)
    status_at_release: list[EventStatus] = []
    released = objs[1]
    ref_count_down = released.ref_count_down

    def recording_ref_count_down() -> None:
        status_at_release.append(
            event_manager.get_event_status(EventType.LOADING, "req")
        )
        ref_count_down()

    released.ref_count_down = recording_ref_count_down  # type: ignore[method-assign]

    storage_manager.prefetch_all_done_callback(
        fut, "req", [0, 256, 512, 768], [2, 1], keys_per_chunk=1
    )

    assert status_at_release == [EventStatus.ONGOING]
    assert event_manager.get_event_status(EventType.LOADING, "req") == EventStatus.DONE
    assert res == [[(key(0), objs[0])], []]


def test_failed_prefetch_still_marks_the_event_done(
    loop: asyncio.AbstractEventLoop,
) -> None:
    storage_manager = StorageManager.__new__(StorageManager)
    event_manager = EventManager()
    storage_manager.event_manager = event_manager
    storage_manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=lambda *args: None
    )
    fut = loop.create_future()
    fut.set_exception(RuntimeError("prefetch failed"))
    event_manager.add_event(EventType.LOADING, "req", fut)

    with pytest.raises(RuntimeError, match="prefetch failed"):
        storage_manager.prefetch_all_done_callback(fut, "req", [0, 256], [1])

    # ... so the request's cleanup can drop it.
    assert event_manager.get_event_status(EventType.LOADING, "req") == EventStatus.DONE
    make_engine(event_manager).lookup_unpin("req")
    assert event_manager.get_event_status(EventType.LOADING, "req") == (
        EventStatus.NOT_FOUND
    )
