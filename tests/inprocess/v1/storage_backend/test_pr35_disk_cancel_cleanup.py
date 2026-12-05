# SPDX-License-Identifier: Apache-2.0
# Standard
from concurrent.futures import CancelledError, ThreadPoolExecutor
from unittest.mock import MagicMock
import asyncio
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.storage_backend.local_disk_backend import LocalDiskWorker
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
                    await asyncio.sleep(0)
                    assert not task.done()
                    assert memory.get_ref_count() == 2
                    assert memory.metadata.pin_count == 2
                    assert meta.pin_count == 3
                    assert disk._disk_prefetch_slots.locked()
                proceed.set()
                release_thread.set()
                if outcome != "success":
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(task, 3)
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


def test_parallel_worker_failure_waits_for_other_reads_and_reclaims():
    class WorkerAbort(BaseException):
        pass

    keys = [_key(901), _key(902)]
    metas = {key: _meta(str(i)) for i, key in enumerate(keys)}
    objects = [create_test_memory_obj() for _ in keys]
    for key, obj in zip(keys, objects, strict=True):
        metas[key].pin()
        metas[key].pin()
        obj.pin()
        obj.pin()
        obj.ref_count_up()
    disk, _ = _backend(metas, objects)
    entered, release, failed = threading.Event(), threading.Event(), threading.Event()

    def read(key, _buffer, _path):
        if key == keys[1]:
            entered.set()
            assert release.wait(3)
        else:
            assert entered.wait(3)
            failed.set()
            raise WorkerAbort("injected")

    disk.read_file = read
    errors = []

    def run():
        try:
            disk.batched_async_load_bytes_from_disk(
                ["a", "b"],
                keys,
                objects,
                pinned_metas=[metas[key] for key in keys],
            )
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    try:
        thread.start()
        assert failed.wait(3)
        assert thread.is_alive()
        assert objects[1].get_ref_count() == 2
        assert objects[1].metadata.pin_count == 2
        assert metas[keys[1]].pin_count == 2
        release.set()
        thread.join(3)
        assert not thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
        assert isinstance(errors[0].__cause__, WorkerAbort)
        assert [obj.get_ref_count() for obj in objects] == [1, 1]
        assert [obj.metadata.pin_count for obj in objects] == [1, 1]
        assert [metas[key].pin_count for key in keys] == [1, 1]
    finally:
        release.set()
        thread.join(3)
        disk._read_thread_pool.shutdown(wait=True)
        for meta in metas.values():
            while meta.pin_count:
                meta.unpin()
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_failed_tail_cleanup_continues_to_other_buffers(monkeypatch, caplog):
    keys = [_key(910), _key(911), _key(912)]
    metas = {key: _meta(str(i)) for i, key in enumerate(keys)}
    objects = [create_test_memory_obj() for _ in keys]
    for key, obj in zip(keys, objects, strict=True):
        metas[key].pin()
        metas[key].pin()
        obj.pin()
        obj.pin()
        obj.ref_count_up()
    disk, _ = _backend(metas, objects)
    original = objects[1].unpin
    monkeypatch.setattr(objects[1], "unpin", MagicMock(side_effect=RuntimeError("pin")))

    def read(key, _buffer, _path):
        if key == keys[0]:
            raise OSError("injected read error")

    disk.read_file = read
    try:
        assert (
            disk.batched_async_load_bytes_from_disk(
                ["a", "b", "c"],
                keys,
                objects,
                pinned_metas=[metas[key] for key in keys],
            )
            == []
        )
        assert "Failed to release prefetch pin" in caplog.text
        assert [obj.get_ref_count() for obj in objects] == [1, 2, 1]
        assert [obj.metadata.pin_count for obj in objects] == [1, 2, 1]
        assert [metas[key].pin_count for key in keys] == [1, 1, 1]
        queue = disk._disk_release_queue()
        assert queue.pending_count() == 1
        monkeypatch.setattr(objects[1], "unpin", original)
        assert queue.retry()
        assert [obj.get_ref_count() for obj in objects] == [1, 1, 1]
        assert [obj.metadata.pin_count for obj in objects] == [1, 1, 1]
    finally:
        monkeypatch.setattr(objects[1], "unpin", original)
        disk._read_thread_pool.shutdown(wait=True)
        for meta in metas.values():
            while meta.pin_count:
                meta.unpin()
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_parallel_failure_is_reported_by_real_priority_worker():
    class WorkerAbort(BaseException):
        pass

    key, meta = _key(920), _meta("a")
    meta.pin()
    memory = create_test_memory_obj()
    memory.pin()
    memory.ref_count_up()
    disk, _ = _backend({key: meta}, [memory])

    def read(_key, _buffer, _path):
        raise WorkerAbort("injected")

    disk.read_file = read

    async def run():
        worker = LocalDiskWorker(asyncio.get_running_loop(), max_workers=1)
        disk.disk_worker = worker
        try:
            with pytest.raises(RuntimeError, match="worker terminated") as error:
                await asyncio.wait_for(disk.batched_get_non_blocking("r", [key]), 3)
            assert isinstance(error.value.__cause__, WorkerAbort)
            assert memory.get_ref_count() == 1
            assert memory.metadata.pin_count == 1 and meta.pin_count == 1
            assert (
                await asyncio.wait_for(
                    worker.submit_task("prefetch", lambda: "ready"), 3
                )
                == "ready"
            )
        finally:
            await asyncio.wait_for(worker.executor.shutdown_async(), 3)
            worker._write_pool.shutdown(wait=True)

    try:
        asyncio.run(run())
    finally:
        disk._read_thread_pool.shutdown(wait=True)
        meta.unpin()
        while memory.is_pinned:
            memory.unpin()
        while memory.get_ref_count():
            memory.ref_count_down()


@pytest.mark.parametrize("failed_index", [0, 1])
def test_parallel_partial_submission_failure_waits_and_reclaims(failed_index):
    keys = [_key(930), _key(931)]
    metas = {key: _meta(str(i)) for i, key in enumerate(keys)}
    objects = [create_test_memory_obj() for _ in keys]
    for key, obj in zip(keys, objects, strict=True):
        metas[key].pin()
        metas[key].pin()
        obj.pin()
        obj.pin()
        obj.ref_count_up()
    disk, _ = _backend(metas, objects)
    entered, release, failed = threading.Event(), threading.Event(), threading.Event()
    original_submit = disk._read_thread_pool.submit
    submission_count = 0

    def read(_key, _buffer, _path):
        entered.set()
        assert release.wait(3)

    def submit(*args, **kwargs):
        nonlocal submission_count
        index = submission_count
        submission_count += 1
        if index == failed_index:
            if failed_index:
                assert entered.wait(3)
            failed.set()
            raise RuntimeError("injected submission failure")
        return original_submit(*args, **kwargs)

    disk.read_file = read
    disk._read_thread_pool.submit = submit
    errors = []

    def run():
        try:
            disk.batched_async_load_bytes_from_disk(
                ["a", "b"],
                keys,
                objects,
                pinned_metas=[metas[key] for key in keys],
            )
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    try:
        thread.start()
        assert failed.wait(3)
        if failed_index:
            assert thread.is_alive()
            assert objects[0].get_ref_count() == 2
            assert objects[0].metadata.pin_count == 2
            assert metas[keys[0]].pin_count == 2
        release.set()
        thread.join(3)
        assert not thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
        assert str(errors[0].__cause__) == "injected submission failure"
        assert [obj.get_ref_count() for obj in objects] == [1, 1]
        assert [obj.metadata.pin_count for obj in objects] == [1, 1]
        assert [metas[key].pin_count for key in keys] == [1, 1]
    finally:
        release.set()
        thread.join(3)
        disk._read_thread_pool.shutdown(wait=True)
        for meta in metas.values():
            while meta.pin_count:
                meta.unpin()
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_cancelled_queued_read_reclaims_after_running_read_finishes():
    keys = [_key(940), _key(941)]
    metas = {key: _meta(str(i)) for i, key in enumerate(keys)}
    objects = [create_test_memory_obj() for _ in keys]
    for key, obj in zip(keys, objects, strict=True):
        metas[key].pin()
        metas[key].pin()
        obj.pin()
        obj.pin()
        obj.ref_count_up()
    disk, _ = _backend(metas, objects)
    disk._read_thread_pool.shutdown(wait=True)
    disk._read_thread_pool = ThreadPoolExecutor(max_workers=1)
    original_submit = disk._read_thread_pool.submit
    entered, release, cancelled = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    seen, errors = [], []

    def read(key, _buffer, _path):
        seen.append(key)
        entered.set()
        assert release.wait(3)

    def submit(*args, **kwargs):
        if entered.is_set():
            future = original_submit(*args, **kwargs)
            assert future.cancel()
            cancelled.set()
            return future
        future = original_submit(*args, **kwargs)
        assert entered.wait(3)
        return future

    disk.read_file = read
    disk._read_thread_pool.submit = submit

    def run():
        try:
            disk.batched_async_load_bytes_from_disk(
                ["a", "b"],
                keys,
                objects,
                pinned_metas=[metas[key] for key in keys],
            )
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    try:
        thread.start()
        assert cancelled.wait(3)
        assert thread.is_alive() and seen == keys[:1]
        assert objects[0].get_ref_count() == 2
        assert objects[0].metadata.pin_count == 2 and metas[keys[0]].pin_count == 2
        release.set()
        thread.join(3)
        assert not thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
        assert isinstance(errors[0].__cause__, CancelledError)
        assert seen == keys[:1]
        assert [obj.get_ref_count() for obj in objects] == [1, 1]
        assert [obj.metadata.pin_count for obj in objects] == [1, 1]
        assert [metas[key].pin_count for key in keys] == [1, 1]
    finally:
        release.set()
        thread.join(3)
        disk._read_thread_pool.shutdown(wait=True)
        for meta in metas.values():
            while meta.pin_count:
                meta.unpin()
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()
