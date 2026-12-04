# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
import asyncio
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.event_manager import EventManager, EventStatus, EventType
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
from lmcache.inprocess.v1.tier_pipeline import TierWorkerQueue
from tests.inprocess.utils import create_test_memory_obj
from tests.inprocess.v1.storage_backend.test_disk_prefetch_prefix import (
    _backend,
    _key,
    _meta,
)


@pytest.mark.parametrize("failure", ["lookup", "cancel", "startup", "serializer"])
def test_later_failure_keeps_started_disk_read_owned(failure):
    first, second = _key(1), _key(2)
    meta = _meta("disk")
    meta.pin()
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    disk = _backend({first: meta}, [obj])
    manager = StorageManager.__new__(StorageManager)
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
    manager.event_manager = EventManager()

    async def run():
        started, gate, later, responded = (asyncio.Event() for _ in range(4))
        responses = []
        serializations = 0

        def serialize(coro, _chunks):
            nonlocal serializations
            serializations += 1
            if failure == "serializer" and serializations == 2:
                raise RuntimeError("injected startup failure")
            return coro

        class Worker:
            async def submit_task(self, _kind, fn, **kwargs):
                started.set()
                await gate.wait()
                return fn(**kwargs)

        class Later:
            async def batched_async_contains(self, *_args):
                await started.wait()
                later.set()
                if failure == "lookup":
                    raise RuntimeError("injected lookup failure")
                if failure == "cancel":
                    await asyncio.Event().wait()
                return 1

            def batched_get_non_blocking(self, *_args):
                if failure == "startup":
                    raise RuntimeError("injected startup failure")

                async def get():
                    return []

                return get()

        def respond(_lookup_id, tokens, **_kwargs):
            responses.append(tokens)
            responded.set()

        disk.disk_worker = Worker()
        manager.async_serializer = SimpleNamespace(run=serialize)
        manager.async_lookup_server = SimpleNamespace(
            send_response_to_scheduler=respond
        )
        manager.get_active_storage_backends = lambda search_range=None: [
            ("disk", disk),
            ("later", Later()),
        ]
        task = asyncio.create_task(
            manager.async_lookup_and_prefetch("r", [first, second], [0, 4, 8], pin=True)
        )
        try:
            await asyncio.wait_for(later.wait(), 3)
            if failure == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif failure in ("startup", "serializer"):
                with pytest.raises(RuntimeError, match="startup failure"):
                    await task
            else:
                await task
            assert obj.get_ref_count() == 2 and obj.metadata.pin_count == 2
            gate.set()
            if failure == "lookup":
                await asyncio.wait_for(responded.wait(), 3)
                assert responses == [4]
                future = manager.event_manager.pop_event(EventType.LOADING, "r")
                for tier in future.result():
                    for _key_value, memory in tier:
                        memory.unpin()
                        memory.ref_count_down()
            else:
                for _ in range(100):
                    if obj.get_ref_count() == 1:
                        break
                    await asyncio.sleep(0.01)
            assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 1
            assert meta.pin_count == 1
        finally:
            gate.set()

    try:
        asyncio.run(run())
    finally:
        meta.unpin()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_first_lookup_failure_returns_miss():
    manager = StorageManager.__new__(StorageManager)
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
    manager.event_manager = EventManager()
    responses = []
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=lambda _req, tokens, **_kwargs: responses.append(
            tokens
        )
    )

    class Failed:
        async def batched_async_contains(self, *_args):
            raise RuntimeError("injected lookup failure")

    manager.get_active_storage_backends = lambda search_range=None: [
        ("failed", Failed())
    ]
    asyncio.run(manager.async_lookup_and_prefetch("r", [_key(1)], [0, 4]))
    assert responses == [0]
    assert (
        manager.event_manager.get_event_status(EventType.LOADING, "r")
        == EventStatus.NOT_FOUND
    )
