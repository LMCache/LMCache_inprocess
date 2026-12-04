# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
import asyncio

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.event_manager import EventManager
from tests.inprocess.utils import create_test_memory_obj
from tests.inprocess.v1.storage_backend.test_local_disk_partial_get import (
    _backend,
    _key,
    _meta,
)
from tests.inprocess.v1.test_tier_pipeline import _manager


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("outcome", ["success", "replaced", "start_failure"])
def test_disk_lookup_pin_has_request_owner(split, outcome):
    key = _key(200)
    original, replacement = _meta("old"), _meta("new")
    original.pin()  # Independent owner.
    replacement.pin()
    memory = create_test_memory_obj()
    memory.ref_count_up()
    memory.pin()  # Independent owner.
    disk, _ = _backend({key: original}, [memory])
    disk.keys_in_request = []
    manager = _manager(split, disk)
    manager.event_manager = EventManager()
    manager._schedule_tier_drain = lambda: None
    manager.async_serializer = (
        None
        if outcome == "start_failure"
        else SimpleNamespace(run=lambda coro, _: coro)
    )

    async def run():
        if not split and outcome == "start_failure":
            with pytest.raises(RuntimeError, match="serializer"):
                await manager.async_lookup_and_prefetch("r", [key], [0, 4], pin=True)
            return
        await manager.async_lookup_and_prefetch("r", [key], [0, 4], pin=True)
        assert original.pin_count == 2
        if outcome == "replaced":
            with disk.disk_lock:
                disk.dict[key] = replacement
        if split:
            item = manager.tier_queue.take_next_fitting(lambda _: True)
            assert item is not None
            if outcome == "start_failure":
                with pytest.raises(RuntimeError, match="serializer"):
                    manager._launch_tier_get(*item)
                return
            manager._launch_tier_get(*item)
        for _ in range(100):
            if any(
                kind == ("preloaded" if split else "")
                for _, _, kind in manager.async_lookup_server.responses
            ):
                break
            await asyncio.sleep(0.01)
        assert manager.async_lookup_server.responses[-1][1] == (
            4 if outcome == "success" else 0
        )
        engine = LMCacheEngine.__new__(LMCacheEngine)
        engine.event_manager = manager.event_manager
        engine.cleanup_memory_objs("r")

    try:
        asyncio.run(run())
        assert original.pin_count == 1
        assert replacement.pin_count == 1
        assert memory.metadata.pin_count == 1
        assert memory.get_ref_count() == (1 if outcome == "success" else 2)
    finally:
        disk._read_thread_pool.shutdown(wait=True)
        original.unpin()
        replacement.unpin()
        while memory.is_pinned:
            memory.unpin()
        while memory.get_ref_count():
            memory.ref_count_down()


def test_waiting_disk_lookup_cancel_releases_only_its_pin():
    key = _key(201)
    meta = _meta("old")
    meta.pin()
    disk, _ = _backend({key: meta}, [])
    disk.keys_in_request = []
    manager = _manager(True, disk)
    manager._schedule_tier_drain = lambda: None
    try:
        asyncio.run(
            manager.async_lookup_and_prefetch(
                "r", [key, _key(202)], [0, 4, 8], pin=True
            )
        )
        assert meta.pin_count == 2
        assert manager.abort_tier_load("r")
        assert meta.pin_count == 1
    finally:
        disk._read_thread_pool.shutdown(wait=True)
        meta.unpin()


def test_unstarted_disk_get_releases_lookup_lease():
    key = _key(203)
    meta = _meta("old")
    meta.pin()
    disk, _ = _backend({key: meta}, [])
    disk.keys_in_request = []
    manager = _manager(False, disk)
    manager.async_serializer = SimpleNamespace(run=lambda coro, _: coro)

    async def run():
        count, leases = await disk.batched_async_contains_with_pin_lease("r", [key])
        assert count == 1 and meta.pin_count == 2
        task = manager._schedule_prefetch_get(
            disk, "r", [key], {"lookup_pin_lease": leases}, 1, leases
        )
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert meta.pin_count == 1

    try:
        asyncio.run(run())
    finally:
        disk._read_thread_pool.shutdown(wait=True)
        meta.unpin()
