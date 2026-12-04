# SPDX-License-Identifier: Apache-2.0
import asyncio
import threading

import pytest

from tests.inprocess.utils import create_test_memory_obj
from tests.inprocess.v1.storage_backend.test_local_disk_partial_get import (
    _backend,
    _key,
    _meta,
)


@pytest.mark.parametrize("outcome", ["submit_failure", "queued", "reading", "success"])
def test_disk_prefetch_keeps_ownership_until_background_read_finishes(outcome):
    key = _key(300)
    meta = _meta("old")
    meta.pin()
    memory = create_test_memory_obj()
    memory.ref_count_up()
    memory.pin()
    disk, _ = _backend({key: meta}, [memory])
    disk.keys_in_request = []
    disk._disk_prefetch_slots = asyncio.Semaphore(1)
    reading, release_thread = threading.Event(), threading.Event()

    def read(_key, _buffer, _path):
        reading.set()
        assert release_thread.wait(3)

    disk.read_file = read

    async def run():
        submitted, proceed = asyncio.Event(), asyncio.Event()

        class Worker:
            async def submit_task(self, _kind, task, **kwargs):
                submitted.set()
                if outcome == "submit_failure":
                    raise RuntimeError("injected submit failure")
                await proceed.wait()
                return await asyncio.to_thread(task, **kwargs)

        disk.disk_worker = Worker()
        _, leases = await disk.batched_async_contains_with_pin_lease("r", [key])
        task = asyncio.create_task(
            disk.batched_get_non_blocking("r", [key], {"lookup_pin_lease": leases})
        )
        try:
            await asyncio.wait_for(submitted.wait(), 3)
            if outcome == "submit_failure":
                with pytest.raises(RuntimeError, match="submit failure"):
                    await task
            else:
                if outcome != "queued":
                    proceed.set()
                    assert await asyncio.to_thread(reading.wait, 3)
                if outcome != "success":
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    assert memory.get_ref_count() == 2
                    assert memory.metadata.pin_count == 2
                    assert meta.pin_count == 3
                    assert disk._disk_prefetch_slots.locked()
                proceed.set()
                release_thread.set()
                if outcome == "success":
                    assert await task == [memory]
                    memory.unpin()
                    memory.ref_count_down()
                else:
                    for _ in range(100):
                        if memory.get_ref_count() == 1:
                            break
                        await asyncio.sleep(0.01)
            assert memory.get_ref_count() == 1
            assert memory.metadata.pin_count == 1
            assert meta.pin_count == 1
            assert not disk._disk_prefetch_slots.locked()
        finally:
            proceed.set()
            release_thread.set()

    try:
        asyncio.run(run())
    finally:
        release_thread.set()
        disk._read_thread_pool.shutdown(wait=True)
        meta.unpin()
        while memory.is_pinned:
            memory.unpin()
        while memory.get_ref_count():
            memory.ref_count_down()
