# SPDX-License-Identifier: Apache-2.0
import asyncio
import threading

import pytest

from lmcache.inprocess.v1.storage_backend.local_disk_backend import LocalDiskWorker
from tests.inprocess.utils import create_test_memory_obj
from tests.inprocess.v1.storage_backend.test_disk_prefetch_prefix import (
    _backend,
    _key,
    _meta,
)


@pytest.mark.parametrize("outcome", ["submit_failure", "queued", "reading", "success"])
def test_cancelled_disk_read_retains_buffers_until_completion(outcome):
    key, meta = _key(300), _meta("path")
    meta.pin()  # Independent lookup owner.
    memory = create_test_memory_obj()
    memory.ref_count_up()
    memory.pin()
    backend = _backend({key: meta}, [memory])
    reading, release_thread = threading.Event(), threading.Event()

    def read(_key, _buffer, _path):
        reading.set()
        assert release_thread.wait(3)

    backend.read_file = read

    async def run():
        submitted, proceed = asyncio.Event(), asyncio.Event()

        class Worker:
            async def submit_task(self, _kind, task, **kwargs):
                submitted.set()
                if outcome == "submit_failure":
                    raise RuntimeError("injected submit failure")
                await proceed.wait()
                return await asyncio.to_thread(task, **kwargs)

        backend.disk_worker = Worker()
        task = asyncio.create_task(backend.batched_get_non_blocking("r", [key]))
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
                    assert meta.pin_count == 2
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
        finally:
            proceed.set()
            release_thread.set()

    try:
        asyncio.run(run())
    finally:
        release_thread.set()
        meta.unpin()
        while memory.is_pinned:
            memory.unpin()
        while memory.get_ref_count():
            memory.ref_count_down()


def test_real_worker_reports_base_exception_and_accepts_next_job():
    class WorkerAbort(BaseException):
        pass

    key, meta = _key(400), _meta("path")
    meta.pin()
    memory = create_test_memory_obj()
    memory.ref_count_up()
    memory.pin()
    backend = _backend({key: meta}, [memory])
    backend.read_file.side_effect = WorkerAbort("injected")

    async def run():
        worker = LocalDiskWorker(asyncio.get_running_loop(), max_workers=1)
        backend.disk_worker = worker
        try:
            with pytest.raises(RuntimeError, match="worker terminated") as error:
                await asyncio.wait_for(backend.batched_get_non_blocking("r", [key]), 3)
            assert isinstance(error.value.__cause__, WorkerAbort)
            assert memory.get_ref_count() == 1
            assert memory.metadata.pin_count == 1
            assert meta.pin_count == 1
            assert (
                await asyncio.wait_for(
                    worker.submit_task("prefetch", lambda: "still running"), 3
                )
                == "still running"
            )
        finally:
            await asyncio.wait_for(worker.executor.shutdown_async(), 3)

    try:
        asyncio.run(run())
    finally:
        meta.unpin()
        while memory.is_pinned:
            memory.unpin()
        while memory.get_ref_count():
            memory.ref_count_down()
