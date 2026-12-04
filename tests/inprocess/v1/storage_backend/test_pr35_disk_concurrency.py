# SPDX-License-Identifier: Apache-2.0
# Standard
import asyncio

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.storage_backend.local_disk_backend import LocalDiskBackend
from tests.inprocess.v1.storage_backend.test_local_disk_partial_get import (
    _CPU,
    _key,
    _Mem,
    _meta,
)


def test_disk_prefetch_default_limit(tmp_path):
    async def run():
        config = LMCacheEngineConfig.from_defaults(
            local_disk=f"file://{tmp_path}", local_cpu=True
        )
        backend = LocalDiskBackend(config, asyncio.get_running_loop(), _CPU([]))
        try:
            assert backend._disk_prefetch_slots._value == 128
        finally:
            await asyncio.to_thread(backend.close)

    asyncio.run(run())


@pytest.mark.parametrize("limit", [1, 2])
def test_disk_prefetch_limits_concurrent_batches(tmp_path, limit):
    async def run():
        config = LMCacheEngineConfig.from_defaults(
            local_disk=f"file://{tmp_path}",
            local_cpu=True,
            extra_config={"disk_prefetch_concurrency": limit},
        )
        cpu = _CPU([_Mem(), _Mem(), _Mem()])
        backend = LocalDiskBackend(config, asyncio.get_running_loop(), cpu)
        keys = [_key(i) for i in range(3)]
        backend.dict.update({key: _meta(str(i)) for i, key in enumerate(keys)})
        entered = asyncio.Event()
        gate = asyncio.Event()
        active = 0
        peak = 0
        started = 0

        async def submit(_task_type, _task, **kwargs):
            nonlocal active, peak, started
            active += 1
            started += 1
            peak = max(peak, active)
            if started >= limit:
                entered.set()
            await gate.wait()
            active -= 1
            return kwargs["memory_objs"]

        backend.disk_worker.submit_task = submit
        tasks = [
            asyncio.create_task(backend.batched_get_non_blocking(str(i), [key]))
            for i, key in enumerate(keys)
        ]
        try:
            await asyncio.wait_for(entered.wait(), 3)
            await asyncio.sleep(0.05)
            assert started == limit
            assert peak == limit
            gate.set()
            results = await asyncio.gather(*tasks)
            assert len(results) == 3 and started == 3
        finally:
            gate.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.to_thread(backend.close)

    asyncio.run(run())


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "bad"])
def test_disk_prefetch_invalid_limit_fails_before_start(tmp_path, value):
    config = LMCacheEngineConfig.from_defaults(
        local_disk=f"file://{tmp_path}",
        local_cpu=True,
        extra_config={"disk_prefetch_concurrency": value},
    )
    loop = asyncio.new_event_loop()
    try:
        with pytest.raises(ValueError, match="disk_prefetch_concurrency"):
            LocalDiskBackend(config, loop, _CPU([]))
    finally:
        loop.close()
