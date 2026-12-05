# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
import asyncio
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.event_manager import EventManager, EventStatus, EventType
from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
from lmcache.inprocess.v1.tier_pipeline import TierWorkerQueue
from tests.inprocess.utils import create_test_memory_obj
from tests.inprocess.v1.storage_backend.test_disk_prefetch_prefix import _key


@pytest.mark.parametrize("mode", ["failure", "cancel_before", "cancel_during"])
def test_aggregate_failure_and_cancellation_reclaim_results(mode):
    objects = [create_test_memory_obj(), create_test_memory_obj()]
    for obj in objects:
        obj.pin()  # independent holder
        obj.pin()  # prefetch's own pin
        obj.ref_count_up()

    async def run():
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
        manager.async_serializer = SimpleNamespace(run=lambda coro, _n: coro)
        responses = []
        responded, gate = asyncio.Event(), asyncio.Event()
        started = [asyncio.Event() for _ in range(3)]

        class Backend:
            def __init__(self, index):
                self.index = index

            async def batched_async_contains(self, *_args):
                return 1

            async def batched_get_non_blocking(self, *_args):
                started[self.index].set()
                await gate.wait()
                if self.index == 1:
                    raise RuntimeError("injected GET failure")
                return [objects[0 if self.index == 0 else 1]]

        def respond(_lookup, length, **_kwargs):
            responses.append(length)
            responded.set()

        manager.async_lookup_server = SimpleNamespace(
            send_response_to_scheduler=respond
        )
        manager.get_active_storage_backends = lambda search_range=None: [
            (str(i), Backend(i)) for i in range(3)
        ]
        await manager.async_lookup_and_prefetch(
            "request", [_key(i) for i in range(3)], [0, 4, 8, 12], pin=True
        )
        future = manager.event_manager.events[EventType.LOADING][EventStatus.ONGOING][
            "request"
        ]
        if mode == "cancel_during":
            await asyncio.wait_for(asyncio.gather(*(e.wait() for e in started)), 3)
        if mode.startswith("cancel"):
            future.cancel()
            await asyncio.wait_for(responded.wait(), 3)
            assert responses == [0]
            assert (
                manager.event_manager.get_event_status(EventType.LOADING, "request")
                == EventStatus.NOT_FOUND
            )
        gate.set()
        if mode == "failure":
            await asyncio.wait_for(responded.wait(), 3)
            assert responses == [4]
            result = manager.event_manager.pop_event(
                EventType.LOADING, "request"
            ).result()
            assert [len(tier) for tier in result] == [1, 0, 0]
            result[0][0][1].unpin()
            result[0][0][1].ref_count_down()
        else:
            for _ in range(100):
                if all(obj.get_ref_count() == 1 for obj in objects):
                    break
                await asyncio.sleep(0.01)
        assert all(obj.get_ref_count() == 1 for obj in objects)
        assert all(obj.metadata.pin_count == 1 for obj in objects)

    try:
        asyncio.run(run())
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_failed_prior_tier_does_not_unpin_cpu_external_holder():
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()

    async def run():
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
        manager.async_serializer = SimpleNamespace(run=lambda coro, _n: coro)
        responded = asyncio.Event()
        responses = []

        class FailedBackend:
            async def batched_async_contains(self, *_args):
                return 1

            async def batched_get_non_blocking(self, *_args):
                raise RuntimeError("injected GET failure")

        async def contains(_lookup_id, _keys, pin):
            assert not pin
            return 1

        async def get(*_args):
            return [obj]

        cpu = LocalCPUBackend.__new__(LocalCPUBackend)
        cpu.batched_async_contains = contains
        cpu.batched_get_non_blocking = get

        def respond(_lookup_id, length, **_kwargs):
            responses.append(length)
            responded.set()

        manager.async_lookup_server = SimpleNamespace(
            send_response_to_scheduler=respond
        )
        manager.get_active_storage_backends = lambda search_range=None: [
            ("failure", FailedBackend()),
            ("cpu", cpu),
        ]
        await manager.async_lookup_and_prefetch(
            "request", [_key(1), _key(2)], [0, 4, 8], pin=False
        )
        await asyncio.wait_for(responded.wait(), 3)
        result = manager.event_manager.pop_event(EventType.LOADING, "request").result()
        assert responses == [0]
        assert result == [[], []]
        assert obj.get_ref_count() == 1
        assert obj.metadata.pin_count == 1

    try:
        asyncio.run(run())
    finally:
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()
