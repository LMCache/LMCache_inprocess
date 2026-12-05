# SPDX-License-Identifier: Apache-2.0
# Standard
from concurrent.futures import Future
from types import SimpleNamespace
import asyncio
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.tier_pipeline import TierLoad
from tests.inprocess.v1.test_tier_pipeline import _Backend, _manager


@pytest.mark.parametrize("hits", [0, 1])
def test_finished_worker_lookups_remove_inflight_epoch_records(hits):
    manager = _manager(True, _Backend(hits))

    async def run():
        for index in range(1000):
            await manager.async_lookup_and_prefetch(
                f"req-{index}", [object()], [0, 4], epoch=index + 1
            )
            if hits:
                assert manager.tier_queue.drop_if_waiting(f"req-{index}") is not None

    asyncio.run(run())
    assert not manager._tier_open
    assert not manager._tier_epoch_inflight


def test_old_lookup_finishing_does_not_hide_new_lookup():
    class Backend:
        def __init__(self):
            self.started = {"old": asyncio.Event(), "new": asyncio.Event()}
            self.release = {"old": asyncio.Event(), "new": asyncio.Event()}

        async def batched_async_contains(self, _lookup_id, keys, _pin):
            key = keys[0]
            self.started[key].set()
            await self.release[key].wait()
            return 0

    async def run():
        backend = Backend()
        manager = _manager(True, backend)
        old = asyncio.create_task(
            manager.async_lookup_and_prefetch("req", ["old"], [0, 4], epoch=1)
        )
        await asyncio.wait_for(backend.started["old"].wait(), 3)
        new = asyncio.create_task(
            manager.async_lookup_and_prefetch("req", ["new"], [0, 4], epoch=2)
        )
        try:
            await asyncio.wait_for(backend.started["new"].wait(), 3)
            backend.release["old"].set()
            await old
            assert manager._tier_epoch_inflight["req"] == 2
            assert "req" in manager._tier_open
            assert manager.abort_tier_load("req", epoch=2) is True
            backend.release["new"].set()
            await new
            assert "req" not in manager._tier_open
            assert "req" not in manager._tier_epoch_inflight
        finally:
            backend.release["old"].set()
            backend.release["new"].set()
            await asyncio.gather(old, new, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("new_first", [False, True])
@pytest.mark.parametrize("old_hit", [False, True])
@pytest.mark.parametrize("pin", [False, True])
def test_old_lookup_cannot_replace_new_generation(new_first, old_hit, pin):
    class Backend:
        def __init__(self):
            self.started = {"old": asyncio.Event(), "new": asyncio.Event()}
            self.release = {"old": asyncio.Event(), "new": asyncio.Event()}
            self.pins = {"old": 1, "new": 1}

        async def batched_async_contains(self, _lookup_id, keys, should_pin):
            key = keys[0]
            self.started[key].set()
            await self.release[key].wait()
            hit = key == "new" or old_hit
            if hit and should_pin:
                self.pins[key] += 1
            return int(hit)

        def unpin(self, key):
            self.pins[key] -= 1

    async def run():
        backend = Backend()
        manager = _manager(True, backend)
        old = asyncio.create_task(
            manager.async_lookup_and_prefetch("req", ["old"], [0, 4], pin=pin, epoch=1)
        )
        await asyncio.wait_for(backend.started["old"].wait(), 3)
        new = asyncio.create_task(
            manager.async_lookup_and_prefetch("req", ["new"], [0, 4], pin=pin, epoch=2)
        )
        try:
            await asyncio.wait_for(backend.started["new"].wait(), 3)
            if new_first:
                backend.release["new"].set()
                await new
                assert manager.tier_queue.waiting_epoch("req") == 2
                backend.release["old"].set()
                await old
            else:
                backend.release["old"].set()
                await old
                assert manager.tier_queue.waiting_epoch("req") is None
                backend.release["new"].set()
                await new
            assert manager.tier_queue.waiting_epoch("req") == 2
            assert backend.pins["old"] == 1
            assert backend.pins["new"] == (2 if pin else 1)
            assert manager.async_lookup_server.epochs == [2]
            assert not manager._tier_epoch_inflight
            assert not manager._tier_open
            if pin:
                assert manager.abort_tier_load("req", epoch=2)
                assert backend.pins["new"] == 1
        finally:
            backend.release["old"].set()
            backend.release["new"].set()
            await asyncio.gather(old, new, return_exceptions=True)

    asyncio.run(run())


def test_distinct_lookup_ids_do_not_fence_each_other():
    manager = _manager(True, _Backend(1))

    async def run():
        await asyncio.gather(
            manager.async_lookup_and_prefetch("first", ["a"], [0, 4], epoch=1),
            manager.async_lookup_and_prefetch("second", ["b"], [0, 4], epoch=2),
        )

    asyncio.run(run())
    assert manager.tier_queue.waiting_epoch("first") == 1
    assert manager.tier_queue.waiting_epoch("second") == 2
    assert not manager._tier_active_epochs
    assert not manager._tier_epoch_inflight


@pytest.mark.parametrize("cancel_old", [False, True])
@pytest.mark.parametrize("pin", [False, True])
def test_cancel_new_lookup_while_old_generation_is_reading(cancel_old, pin):
    class Backend:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.pins = 1  # Separate owner.

        async def batched_async_contains(self, _lookup_id, _keys, should_pin):
            self.started.set()
            await self.release.wait()
            if should_pin:
                self.pins += 1
            return 1

        def unpin(self, _key):
            self.pins -= 1

    async def run():
        backend = Backend()
        manager = _manager(True, backend)
        old = TierLoad(
            num_chunks=1,
            tiers=[],
            cum_chunk_lengths_total=[0, 4],
            tier_expected_chunks=[1],
            keys_per_chunk=1,
            epoch=1,
        )
        manager.tier_queue.note_lookup("req", 4, old)
        new = asyncio.create_task(
            manager.async_lookup_and_prefetch("req", ["new"], [0, 4], pin=pin, epoch=2)
        )
        try:
            await asyncio.wait_for(backend.started.wait(), 3)
            assert manager.tier_queue.take_next_fitting(lambda _: True) is not None
            if cancel_old:
                assert manager.abort_tier_load("req", epoch=1) is False
            assert manager.abort_tier_load("req", epoch=2) is True
            assert manager.tier_queue.reading_epoch("req") == 1
            manager.tier_queue.finish("req")
            if cancel_old:
                assert manager._consume_tier_abort("req", 1)
            backend.release.set()
            await new
            assert manager.tier_queue.waiting_epoch("req") is None
            assert backend.pins == 1
            assert not manager._tier_cancelled
            assert manager.async_lookup_server.epochs == []
        finally:
            backend.release.set()
            await asyncio.gather(new, return_exceptions=True)

    asyncio.run(run())


def test_cancel_new_lookup_while_old_generation_is_waiting():
    class Backend:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.unpinned = []

        async def batched_async_contains(self, _lookup_id, _keys, _pin):
            self.started.set()
            await self.release.wait()
            return 1

        def unpin(self, key):
            self.unpinned.append(key)

    async def run():
        backend = Backend()
        manager = _manager(True, backend)
        old = TierLoad(
            num_chunks=1,
            tiers=[],
            cum_chunk_lengths_total=[0, 4],
            tier_expected_chunks=[1],
            keys_per_chunk=1,
            epoch=1,
        )
        manager.tier_queue.note_lookup("req", 4, old)
        new = asyncio.create_task(
            manager.async_lookup_and_prefetch("req", ["new"], [0, 4], pin=True, epoch=2)
        )
        try:
            await asyncio.wait_for(backend.started.wait(), 3)
            assert manager.abort_tier_load("req", epoch=2) is True
            assert manager.tier_queue.waiting_epoch("req") == 1
            backend.release.set()
            await new
            assert manager.tier_queue.waiting_epoch("req") == 1
            assert backend.unpinned == ["new"]
            assert not manager._tier_cancelled
        finally:
            backend.release.set()
            await asyncio.gather(new, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("other_epoch", [None, 1, 3])
@pytest.mark.parametrize("failure", ["closed_loop", "create_coroutine"])
def test_engine_rolls_back_only_new_registration_on_schedule_failure(
    other_epoch, failure, monkeypatch
):
    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine

    manager = _manager(True, _Backend(0))
    loop = asyncio.new_event_loop()
    loop.close()
    manager.loop = loop
    if other_epoch is not None:
        assert manager.note_tier_lookup_started("req", other_epoch)
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.storage_manager = manager
    engine.token_database = SimpleNamespace(process_tokens=lambda **kwargs: [])
    engine.retrieve_locations = None
    engine.use_layerwise = False
    if failure == "create_coroutine":

        def fail(*_args, **_kwargs):
            raise ValueError("create coroutine")

        monkeypatch.setattr(manager, "async_lookup_and_prefetch", fail)
    expected = ValueError if failure == "create_coroutine" else RuntimeError
    with pytest.raises(expected):
        engine.async_lookup_and_prefetch("req", hashes=[], offsets=[], epoch=2)
    if other_epoch is None:
        assert not manager._tier_active_epochs
        assert not manager._tier_open
        assert not manager._tier_epoch_inflight
    else:
        assert manager._tier_active_epochs == {"req": {other_epoch}}
        assert manager._tier_epoch_inflight == {"req": max(2, other_epoch)}
        assert manager._tier_open == ({"req"} if other_epoch > 2 else set())


def test_duplicate_tier_registration_is_not_claimed_twice():
    manager = _manager(True, _Backend(0))
    assert manager.note_tier_lookup_started("req", 2)
    assert not manager.note_tier_lookup_started("req", 2)
    assert manager._tier_active_epochs == {"req": {2}}


def test_failed_newer_schedule_does_not_revive_older_lookup(monkeypatch):
    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine

    class Backend:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.pins = 1

        async def batched_async_contains(self, _id, _keys, should_pin):
            self.started.set()
            await self.release.wait()
            if should_pin:
                self.pins += 1
            return 1

        def unpin(self, _key):
            self.pins -= 1

    async def run():
        backend = Backend()
        manager = _manager(True, backend)
        old = asyncio.create_task(
            manager.async_lookup_and_prefetch("req", ["old"], [0, 4], pin=True, epoch=1)
        )
        try:
            await asyncio.wait_for(backend.started.wait(), 3)
            engine = LMCacheEngine.__new__(LMCacheEngine)
            engine.storage_manager = manager
            engine.token_database = SimpleNamespace(process_tokens=lambda **kwargs: [])
            engine.retrieve_locations = None
            engine.use_layerwise = False

            def fail(*_args, **_kwargs):
                raise RuntimeError("cannot schedule")

            with monkeypatch.context() as patch:
                patch.setattr(asyncio, "run_coroutine_threadsafe", fail)
                with pytest.raises(RuntimeError, match="cannot schedule"):
                    engine.async_lookup_and_prefetch(
                        "req", hashes=[], offsets=[], epoch=2
                    )
            assert manager._tier_epoch_inflight["req"] == 2
            backend.release.set()
            await old
            assert backend.pins == 1
            assert manager.async_lookup_server.epochs == []
            assert not manager.tier_queue.has_waiting()
            assert not manager._tier_epoch_inflight
        finally:
            backend.release.set()
            await asyncio.gather(old, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("invalid", ["chunk_size", "key_count"])
@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("other_epoch", [None, 1, 3])
def test_invalid_tier_lookup_only_rolls_back_its_registration(
    invalid, owned, other_epoch
):
    manager = _manager(True, _Backend(0))
    if other_epoch is not None:
        assert manager.note_tier_lookup_started("req", other_epoch)
    assert manager.note_tier_lookup_started("req", 2)
    values = ([], 0) if invalid == "chunk_size" else ([object()], 2)
    with pytest.raises(ValueError):
        asyncio.run(
            manager.async_lookup_and_prefetch(
                "req",
                values[0],
                [0],
                keys_per_chunk=values[1],
                epoch=2,
                tier_pre_registered=owned,
            )
        )
    assert manager.async_lookup_server.responses == (
        [("req", 0, "failed")] if owned else []
    )
    if owned:
        assert manager.async_lookup_server.epochs == [2]
    if not owned:
        expected = {2} if other_epoch is None else {2, other_epoch}
        assert manager._tier_active_epochs == {"req": expected}
    elif other_epoch is None:
        assert not manager._tier_active_epochs
        assert not manager._tier_epoch_inflight
        assert not manager._tier_open
    else:
        assert manager._tier_active_epochs == {"req": {other_epoch}}
        assert manager._tier_epoch_inflight == {"req": max(2, other_epoch)}
        assert manager._tier_open == ({"req"} if other_epoch > 2 else set())


def test_engine_invalid_tier_lookup_cleans_pre_registration(
    patch_review_method, caplog
):
    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine

    manager = _manager(True, _Backend(0))
    manager.loop = asyncio.new_event_loop()
    thread = threading.Thread(target=manager.loop.run_forever)
    observed = threading.Event()
    original = manager.rollback_tier_lookup_start

    def rollback(lookup_id, epoch):
        try:
            return original(lookup_id, epoch)
        finally:
            observed.set()

    patch_review_method(manager, "rollback_tier_lookup_start", rollback)
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.storage_manager = manager
    engine.token_database = SimpleNamespace(process_tokens=lambda **_kwargs: [])
    engine.retrieve_locations = None
    engine.use_layerwise = True
    engine.num_layers = 0
    thread.start()
    try:
        engine.async_lookup_and_prefetch("req", hashes=[], offsets=[], epoch=2)
        assert observed.wait(3)
        for _ in range(300):
            if any("Asynchronous lookup failed" in r.message for r in caplog.records):
                break
            threading.Event().wait(0.01)
        assert any("Asynchronous lookup failed" in r.message for r in caplog.records)
        assert not manager._tier_active_epochs
        assert not manager._tier_epoch_inflight
        assert not manager._tier_open
    finally:
        manager.loop.call_soon_threadsafe(manager.loop.stop)
        thread.join(3)
        manager.loop.close()


@pytest.mark.parametrize("outcome", ["success", "failure", "cancelled"])
def test_engine_reports_background_lookup_failure_only(outcome, caplog, monkeypatch):
    # First Party
    from lmcache.inprocess.v1.cache_engine import LMCacheEngine

    manager = _manager(True, _Backend(0))
    manager.loop = object()
    scheduled = Future()

    def schedule(coro, _loop):
        coro.close()
        return scheduled

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", schedule)
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.storage_manager = manager
    engine.token_database = SimpleNamespace(process_tokens=lambda **_kwargs: [])
    engine.retrieve_locations = None
    engine.use_layerwise = False
    try:
        engine.async_lookup_and_prefetch("req", hashes=[], offsets=[], epoch=42)
        if outcome == "success":
            scheduled.set_result(None)
        elif outcome == "failure":
            scheduled.set_exception(ValueError("injected lookup failure"))
        else:
            scheduled.cancel()
        records = [
            r for r in caplog.records if "Asynchronous lookup failed" in r.message
        ]
        if outcome == "failure":
            assert len(records) == 1
            assert "req" in records[0].message and "42" in records[0].message
            assert isinstance(records[0].exc_info[1], ValueError)
        else:
            assert not records
    finally:
        manager.rollback_tier_lookup_start("req", 42)
