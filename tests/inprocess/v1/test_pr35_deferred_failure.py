# SPDX-License-Identifier: Apache-2.0
# Standard
from unittest.mock import MagicMock
import asyncio
import logging

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.tier_pipeline import TierLoad, TierRead
from tests.inprocess.v1.test_tier_pipeline import _manager


@pytest.mark.parametrize("pin", [False, True])
@pytest.mark.parametrize("failure", ["exception", "cancel"])
def test_later_lookup_failure_rolls_back_prior_pins_and_cancellation(pin, failure):
    class First:
        def __init__(self):
            self.pins = 1

        async def batched_async_contains(self, _id, _keys, should_pin):
            if should_pin:
                self.pins += 1
            return 1

        def unpin(self, _key):
            self.pins -= 1

    class Second:
        def __init__(self):
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def batched_async_contains(self, *_args):
            self.entered.set()
            await self.release.wait()
            raise RuntimeError("injected lookup failure")

    async def run():
        first, second = First(), Second()
        manager = _manager(True, first)
        manager.get_active_storage_backends = lambda **_: [
            ("first", first),
            ("second", second),
        ]
        old = TierLoad(
            num_chunks=1,
            tiers=[],
            cum_chunk_lengths_total=[0, 4],
            tier_expected_chunks=[1],
            keys_per_chunk=1,
            epoch=1,
        )
        manager.tier_queue.note_lookup("req", 4, old)
        task = asyncio.create_task(
            manager.async_lookup_and_prefetch(
                "req", ["first", "second"], [0, 4, 8], pin=pin, epoch=2
            )
        )
        try:
            await asyncio.wait_for(second.entered.wait(), 3)
            assert manager.tier_queue.take_next_fitting(lambda _: True) is not None
            assert manager.abort_tier_load("req", epoch=2)
            if failure == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                second.release.set()
                with pytest.raises(RuntimeError, match="injected lookup failure"):
                    await task
            assert first.pins == 1
            assert not manager._tier_cancelled
            assert manager.tier_queue.reading_epoch("req") == 1
        finally:
            second.release.set()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_queue_keeps_pins_if_drain_scheduling_fails():
    class Backend:
        def __init__(self):
            self.pins = 1

        async def batched_async_contains(self, _id, _keys, should_pin):
            if should_pin:
                self.pins += 1
            return 1

        def unpin(self, _key):
            self.pins -= 1

    backend = Backend()
    manager = _manager(True, backend)

    def fail_schedule():
        raise RuntimeError("injected schedule failure")

    manager._schedule_tier_drain = fail_schedule
    with pytest.raises(RuntimeError, match="injected schedule failure"):
        asyncio.run(
            manager.async_lookup_and_prefetch("req", ["key"], [0, 4], pin=True, epoch=2)
        )
    assert manager.tier_queue.waiting_epoch("req") == 2
    assert backend.pins == 2
    assert manager.abort_tier_load("req", epoch=2)
    assert backend.pins == 1


def test_unpin_failure_does_not_hide_lookup_error_or_skip_other_keys():
    class First:
        def __init__(self):
            self.unpinned = []

        async def batched_async_contains(self, *_args):
            return 2

        def unpin(self, key):
            self.unpinned.append(key)
            if key == "a":
                raise RuntimeError("injected unpin failure")

    class Second:
        async def batched_async_contains(self, *_args):
            raise RuntimeError("injected lookup failure")

    first = First()
    manager = _manager(True, first)
    manager.get_active_storage_backends = lambda **_: [
        ("first", first),
        ("second", Second()),
    ]
    with pytest.raises(RuntimeError, match="injected lookup failure"):
        asyncio.run(
            manager.async_lookup_and_prefetch(
                "req", ["a", "b", "c"], [0, 4, 8, 12], pin=True, epoch=1
            )
        )
    assert first.unpinned == ["a", "b"]


def test_prefetch_release_failure_warns_and_continues(caplog):
    manager = _manager(True, object())
    failed = MagicMock(is_pinned=False)
    failed.ref_count_down.side_effect = RuntimeError("release failed")
    good = MagicMock(is_pinned=False)
    with caplog.at_level(logging.WARNING, logger="lmcache"):
        manager._release_prefetch_result([[("failed-key", failed), ("good-key", good)]])
    assert "Failed to release prefetch reference for key failed-key" in caplog.text
    assert "release failed" in caplog.text
    good.ref_count_down.assert_called_once_with()


def test_deferred_unpin_failure_is_retained_for_retry():
    class Backend:
        def __init__(self):
            self.failed = True
            self.released = []

        def unpin(self, key):
            if key == "a" and self.failed:
                raise RuntimeError("injected")
            self.released.append(key)

    backend = Backend()
    manager = _manager(True, backend)
    tier = TierRead(backend, ["a", "b"], 2, [0, 4, 8])
    manager._unpin_deferred([tier])
    assert backend.released == ["b"]
    assert manager._prefetch_release_queue.pending_count() == 1
    backend.failed = False
    assert manager.retry_prefetch_releases()
    assert backend.released == ["b", "a"]
