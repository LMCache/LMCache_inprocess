# SPDX-License-Identifier: Apache-2.0
"""Default-mode cleanup before asynchronous lookup publishes a future."""

# Standard
from types import SimpleNamespace
import asyncio
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.event_manager import EventManager, EventStatus, EventType
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
from lmcache.inprocess.v1.tier_pipeline import TierWorkerQueue
from tests.inprocess.utils import create_test_memory_obj


@pytest.mark.parametrize("outcome", ["hit", "miss", "error"])
@pytest.mark.parametrize("timing", ["before_start", "during_lookup"])
def test_default_cleanup_before_event_registration(outcome, timing):
    obj = create_test_memory_obj()
    obj.pin()
    obj.pin()
    obj.ref_count_up()

    async def run():
        events = EventManager()
        manager = StorageManager.__new__(StorageManager)
        manager.event_manager = events
        manager.loop = asyncio.get_running_loop()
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
        entered, gate, responded = asyncio.Event(), asyncio.Event(), asyncio.Event()
        responses = []
        key = CacheEngineKey("test", 1, 0, 1, torch.bfloat16)

        class Backend:
            async def batched_async_contains(self, *_args):
                entered.set()
                await gate.wait()
                if outcome == "error":
                    raise RuntimeError("injected lookup failure")
                return int(outcome == "hit")

            async def batched_get_non_blocking(self, *_args):
                return [obj]

        manager.get_active_storage_backends = lambda search_range=None: [
            ("fake", Backend())
        ]
        manager.async_serializer = SimpleNamespace(run=lambda coro, _: coro)
        manager.async_lookup_server = SimpleNamespace(
            send_response_to_scheduler=lambda _id, count, **_kwargs: (
                responses.append(count),
                responded.set(),
            )
        )
        engine = LMCacheEngine.__new__(LMCacheEngine)
        engine.event_manager = events
        engine.storage_manager = manager
        engine.retrieve_locations = None
        engine.use_layerwise = False
        engine.token_database = SimpleNamespace(
            process_tokens=lambda **_: [(0, 4, key)]
        )
        engine.async_lookup_and_prefetch("r", tokens=[1, 2, 3, 4])
        if timing == "during_lookup":
            await asyncio.wait_for(entered.wait(), 3)
        engine.cleanup_memory_objs("r")
        engine.cleanup_memory_objs("r")
        gate.set()
        await asyncio.wait_for(responded.wait(), 3)
        await asyncio.sleep(0)
        assert responses == [0]
        assert events.get_event_status(EventType.LOADING, "r") == EventStatus.NOT_FOUND
        assert not events._pending_lookups and not events._abandoned
        if outcome == "hit":
            assert obj.metadata.pin_count == 1 and obj.get_ref_count() == 1
        token = events.reserve_lookup(EventType.LOADING, "r")
        assert token is not None
        events.finish_lookup(EventType.LOADING, "r", token)

    try:
        asyncio.run(run())
    finally:
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_failed_submission_clears_default_reservation(monkeypatch):
    events = EventManager()
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.event_manager = events
    key = CacheEngineKey("test", 1, 0, 2, torch.bfloat16)

    async def lookup(*_args, **_kwargs):
        pass

    engine.storage_manager = SimpleNamespace(
        async_lookup_and_prefetch=lookup,
        loop=object(),
        _split_metadata_lookup_enabled=lambda: False,
    )
    engine.retrieve_locations = None
    engine.use_layerwise = False
    engine.token_database = SimpleNamespace(process_tokens=lambda **_: [(0, 4, key)])

    def fail(_coro, _loop):
        raise RuntimeError("submission failed")

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", fail)
    with pytest.raises(RuntimeError, match="submission failed"):
        engine.async_lookup_and_prefetch("r", tokens=[1, 2, 3, 4])
    assert not events._pending_lookups
    token = events.reserve_lookup(EventType.LOADING, "r")
    assert token is not None
    events.finish_lookup(EventType.LOADING, "r", token)
