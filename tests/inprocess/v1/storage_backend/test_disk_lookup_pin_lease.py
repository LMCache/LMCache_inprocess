# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
import asyncio
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.event_manager import EventManager, EventType
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
from lmcache.inprocess.v1.tier_pipeline import TierWorkerQueue
from tests.inprocess.utils import create_test_memory_obj
from tests.inprocess.v1.storage_backend.test_disk_prefetch_prefix import (
    _backend,
    _key,
    _meta,
)


@pytest.mark.parametrize(
    "case", ["success", "replace", "startup_failure", "no_pin", "tail"]
)
def test_disk_lookup_lease_follows_real_storage_manager(case):
    keys = [_key(i + 100) for i in range(4 if case == "tail" else 1)]
    stored_keys = keys[:3] if case == "tail" else keys
    metas = {key: _meta(str(index)) for index, key in enumerate(stored_keys)}
    for meta in metas.values():
        meta.pin()  # A different lookup owns one pin.
    memories = [create_test_memory_obj() for _ in range(2 if case == "tail" else 1)]
    for obj in memories:
        obj.pin()
        obj.ref_count_up()
    disk = _backend(metas.copy(), memories)
    replacement = _meta("replacement")
    replacement.pin()
    manager = StorageManager.__new__(StorageManager)
    manager.event_manager = EventManager()
    manager.config = SimpleNamespace(
        split_metadata_lookup=False, enable_async_loading=True
    )
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager._tier_active_epochs = {}
    manager.get_active_storage_backends = lambda search_range=None: [("disk", disk)]
    manager.async_serializer = (
        None if case == "startup_failure" else SimpleNamespace(run=lambda coro, _: coro)
    )

    async def run():
        responded = asyncio.Event()
        manager.async_lookup_server = SimpleNamespace(
            send_response_to_scheduler=lambda *_args, **_kwargs: responded.set()
        )
        args = ("r", keys, [0, 8, 16] if case == "tail" else [0, 4])
        if case == "startup_failure":
            with pytest.raises(RuntimeError, match="serializer"):
                await manager.async_lookup_and_prefetch(*args, pin=True)
            return
        await manager.async_lookup_and_prefetch(
            *args, pin=case != "no_pin", keys_per_chunk=2 if case == "tail" else 1
        )
        if case == "replace":
            with disk.disk_lock:
                disk.dict[keys[0]] = replacement
        if case == "tail":
            assert metas[keys[2]].pin_count == 1
        await asyncio.wait_for(responded.wait(), 3)
        future = manager.event_manager.pop_event(EventType.LOADING, "r")
        for tier in future.result():
            for _key_value, obj in tier:
                obj.unpin()
                obj.ref_count_down()

    try:
        asyncio.run(run())
        assert all(meta.pin_count == 1 for meta in metas.values())
        assert replacement.pin_count == 1
        assert all(obj.metadata.pin_count == 1 for obj in memories)
        expected_refs = 1 if case in ("success", "no_pin", "tail") else 2
        assert all(obj.get_ref_count() == expected_refs for obj in memories)
    finally:
        for meta in metas.values():
            meta.unpin()
        replacement.unpin()
        for obj in memories:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_cancel_before_disk_get_starts_releases_lease():
    key, meta = _key(200), _meta("path")
    meta.pin()
    disk = _backend({key: meta}, [])
    manager = StorageManager.__new__(StorageManager)
    manager.async_serializer = SimpleNamespace(run=lambda coro, _: coro)

    async def run():
        _count, leases = await disk.batched_async_contains_with_pin_lease("r", [key])
        task = manager._schedule_prefetch_get(
            disk, "r", [key], {"lookup_pin_lease": leases}, 1, leases
        )
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert meta.pin_count == 1

    try:
        asyncio.run(run())
    finally:
        meta.unpin()


def test_disk_async_leases_do_not_accumulate_sync_lookup_keys():
    key, meta, marker = _key(400), _meta("path"), _key(401)
    meta.pin()
    disk = _backend({key: meta}, [])
    disk.keys_in_request = [marker]

    async def run():
        for _ in range(100):
            count, leases = await disk.batched_async_contains_with_pin_lease("r", [key])
            assert count == 1
            disk.release_lookup_pin_lease(leases)
        assert disk.keys_in_request == [marker]
        assert meta.pin_count == 1

    try:
        asyncio.run(run())
    finally:
        meta.unpin()
