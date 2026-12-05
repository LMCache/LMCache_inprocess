# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
import asyncio

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.event_manager import EventManager, EventStatus, EventType
from lmcache.inprocess.v1.tier_pipeline import TierLoad, TierRead
from tests.inprocess.utils import create_test_memory_obj
from tests.inprocess.v1.test_tier_pipeline import _manager


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("failure", [0, 1, "cancel_before", "cancel_during"])
def test_get_failure_and_cancel_preserve_ownership(split, failure):
    objects = [create_test_memory_obj() for _ in range(3)]
    for obj in objects:
        obj.pin()
        obj.pin()
        obj.ref_count_up()

    async def run():
        gate = asyncio.Event()
        entered = [asyncio.Event() for _ in range(3)]

        class Backend:
            def __init__(self, index):
                self.index = index

            async def batched_async_contains(self, *_args):
                return 1

            async def batched_get_non_blocking(self, *_args):
                entered[self.index].set()
                await gate.wait()
                if self.index == failure:
                    raise RuntimeError("injected read failure")
                return [objects[self.index]]

        backends = [Backend(i) for i in range(3)]
        manager = _manager(split, backends[0])
        manager.event_manager = EventManager()
        manager.async_serializer = SimpleNamespace(run=lambda coro, _: coro)
        manager._schedule_tier_drain = lambda: None
        manager.get_active_storage_backends = lambda search_range=None: [
            (str(i), backend) for i, backend in enumerate(backends)
        ]
        keys = ["a", "b", "c"]
        if split:
            load = TierLoad(
                num_chunks=3,
                tiers=[
                    TierRead(backend, [key], 1, [0, 4])
                    for backend, key in zip(backends, keys, strict=True)
                ],
                cum_chunk_lengths_total=[0, 4, 8, 12],
                tier_expected_chunks=[1, 1, 1],
                keys_per_chunk=1,
            )
            manager._launch_tier_get("req", load)
        else:
            await manager.async_lookup_and_prefetch("req", keys, [0, 4, 8, 12])
        future = manager.event_manager.events[EventType.LOADING][EventStatus.ONGOING][
            "req"
        ]
        if failure == "cancel_before":
            future.cancel()
        await asyncio.gather(*(event.wait() for event in entered))
        if failure == "cancel_during":
            future.cancel()
        if isinstance(failure, str):
            await asyncio.sleep(0)
            assert all(obj.get_ref_count() == 2 for obj in objects)
        gate.set()
        for _ in range(100):
            if manager.async_lookup_server.responses:
                if isinstance(failure, int) or all(
                    obj.get_ref_count() == 1 for obj in objects
                ):
                    break
            await asyncio.sleep(0.01)
        if isinstance(failure, int):
            assert manager.async_lookup_server.responses[-1][1] == failure * 4
            engine = LMCacheEngine.__new__(LMCacheEngine)
            engine.event_manager = manager.event_manager
            engine.cleanup_memory_objs("req")
            # A failing backend did not return its object; it owns its cleanup.
            objects[failure].unpin()
            objects[failure].ref_count_down()
        else:
            assert manager.async_lookup_server.responses[-1][1] == 0
            assert (
                manager.event_manager.get_event_status(EventType.LOADING, "req")
                == EventStatus.NOT_FOUND
            )
        assert all(
            obj.get_ref_count() == 1 and obj.metadata.pin_count == 1 for obj in objects
        )

    try:
        asyncio.run(run())
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()
