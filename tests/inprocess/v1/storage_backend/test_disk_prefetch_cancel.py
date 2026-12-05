# SPDX-License-Identifier: Apache-2.0
# Standard
import asyncio
import threading

# Third Party
import pytest

# First Party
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
                    await asyncio.sleep(0)
                    assert not task.done()
                    task.cancel()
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
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(task, 3)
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


@pytest.mark.parametrize("failure", ["pin", "reference"])
def test_cancelled_disk_read_retries_buffer_release(failure, patch_review_method):
    key, meta = _key(500), _meta("path")
    meta.pin()
    obj = create_test_memory_obj()
    obj.ref_count_up()
    obj.pin()
    backend = _backend({key: meta}, [obj])
    old_unpin, old_down = type(obj).unpin, type(obj).ref_count_down
    failing = {"value": True}

    def unpin(value):
        if failing["value"] and failure == "pin":
            raise RuntimeError("buffer pin")
        return old_unpin(value)

    def down(value):
        if failing["value"] and failure == "reference":
            raise RuntimeError("buffer reference")
        return old_down(value)

    patch_review_method(type(obj), "unpin", unpin)
    patch_review_method(type(obj), "ref_count_down", down)

    async def run():
        entered, proceed = asyncio.Event(), asyncio.Event()

        class Worker:
            async def submit_task(self, _kind, task, **kwargs):
                entered.set()
                await proceed.wait()
                return task(**kwargs)

        backend.disk_worker = Worker()
        task = asyncio.create_task(backend.batched_get_non_blocking("r", [key]))
        await asyncio.wait_for(entered.wait(), 3)
        task.cancel()
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert backend._rollback_release_queue.pending_count() == 1
        if failure == "pin":
            assert obj.get_ref_count() == 2
        failing["value"] = False
        assert backend._rollback_release_queue.retry()
        assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 1

    try:
        asyncio.run(run())
    finally:
        failing["value"] = False
        while meta.pin_count:
            meta.unpin()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()
