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
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.event_manager import EventManager, EventStatus, EventType
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
from tests.inprocess.utils import create_test_memory_obj


@pytest.mark.parametrize("failure", ["lookup", "cancel", "serializer", "get_setup"])
def test_started_read_ownership_on_later_failure(failure):
    manager = StorageManager.__new__(StorageManager)
    manager.event_manager = EventManager()
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = SimpleNamespace(finish=MagicMock())
    manager._consume_tier_abort = lambda *_args: False
    memory = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    memory.pin()
    memory.pin()
    memory.ref_count_up()

    async def run():
        reading, gate, lookup_started, responded = (asyncio.Event() for _ in range(4))
        responses = []
        calls = 0

        def serialize(coro, _chunks):
            nonlocal calls
            calls += 1
            if failure == "serializer" and calls == 2:
                raise RuntimeError("injected setup failure")
            return coro

        def respond(lookup_id, length, **_kwargs):
            responses.append((lookup_id, length))
            responded.set()

        manager.async_serializer = SimpleNamespace(run=serialize)
        manager.async_lookup_server = SimpleNamespace(
            send_response_to_scheduler=respond
        )

        class First:
            async def batched_async_contains(self, *_args):
                return 1

            async def batched_get_non_blocking(self, *_args):
                reading.set()
                await gate.wait()
                return [memory]

        class Second:
            async def batched_async_contains(self, *_args):
                await reading.wait()
                lookup_started.set()
                if failure == "lookup":
                    raise RuntimeError("injected lookup failure")
                if failure == "cancel":
                    await asyncio.Event().wait()
                return 1

            def batched_get_non_blocking(self, *_args):
                if failure == "get_setup":
                    raise RuntimeError("injected setup failure")

                async def get():
                    return []

                return get()

        manager.get_active_storage_backends = lambda search_range=None: [
            ("first", First()),
            ("second", Second()),
        ]
        task = asyncio.create_task(
            manager.async_lookup_and_prefetch(
                "request", [object(), object()], [0, 4, 8]
            )
        )
        try:
            await asyncio.wait_for(lookup_started.wait(), 3)
            if failure == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif failure in ("serializer", "get_setup"):
                with pytest.raises(RuntimeError, match="injected setup failure"):
                    await task
            else:
                await task
            assert memory.get_ref_count() == 2 and memory.metadata.pin_count == 2
            gate.set()
            if failure == "lookup":
                await asyncio.wait_for(responded.wait(), 3)
                assert responses == [("request", 4)]
                engine = LMCacheEngine.__new__(LMCacheEngine)
                engine.event_manager = manager.event_manager
                engine.cleanup_memory_objs("request")
            else:
                for _ in range(100):
                    if memory.get_ref_count() == 1:
                        break
                    await asyncio.sleep(0.01)
            assert memory.get_ref_count() == 1 and memory.metadata.pin_count == 1
        finally:
            gate.set()
            await asyncio.sleep(0)

    try:
        asyncio.run(run())
    finally:
        while memory.is_pinned:
            memory.unpin()
        while memory.get_ref_count():
            memory.ref_count_down()


def test_first_lookup_failure_returns_miss():
    manager = StorageManager.__new__(StorageManager)
    manager.event_manager = EventManager()
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )

    class Failed:
        async def batched_async_contains(self, *_args):
            raise RuntimeError("injected lookup failure")

    manager.get_active_storage_backends = lambda search_range=None: [
        ("first", Failed())
    ]
    asyncio.run(manager.async_lookup_and_prefetch("request", [object()], [0, 4]))
    manager.async_lookup_server.send_response_to_scheduler.assert_called_once_with(
        "request", 0, epoch=0
    )
    assert (
        manager.event_manager.get_event_status(EventType.LOADING, "request")
        == EventStatus.NOT_FOUND
    )
