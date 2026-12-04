# SPDX-License-Identifier: Apache-2.0
import asyncio

import pytest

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
