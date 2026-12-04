# SPDX-License-Identifier: Apache-2.0
"""Disk writes and prefetches share backend shutdown ownership."""

# Standard
from concurrent.futures import CancelledError, ThreadPoolExecutor
import asyncio
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.inprocess.v1.storage_backend.local_disk_backend import LocalDiskBackend
from lmcache.v1.memory_allocators.ad_hoc_memory_allocator import AdHocMemoryAllocator
from lmcache.v1.memory_management import MemoryFormat
from tests.inprocess.utils import create_test_memory_obj
from tests.inprocess.v1.storage_backend.test_local_disk_backend import (
    create_test_config,
    create_test_key,
)


@pytest.mark.parametrize("cancel", [False, True])
def test_close_waits_for_real_write_and_prefetch(tmp_path, cancel):
    async def run():
        config = create_test_config(str(tmp_path))
        cpu = LocalCPUBackend(
            config, memory_allocator=AdHocMemoryAllocator(device="cpu")
        )
        disk = LocalDiskBackend(
            config, asyncio.get_running_loop(), cpu, dst_device="cpu"
        )
        read_key, write_key = create_test_key(901), create_test_key(902)
        shape = torch.Size([2, 4, 1, 1])
        read_payload = bytes([17]) * (shape.numel() * torch.bfloat16.itemsize)
        with open(disk._key_to_path(read_key), "wb") as stream:
            stream.write(read_payload)
        disk.insert_key(
            read_key,
            size=len(read_payload),
            shape=shape,
            dtype=torch.bfloat16,
            fmt=MemoryFormat.KV_T2D,
        )
        write_obj = create_test_memory_obj(shape=shape)
        write_obj.byte_array.cast("B")[:] = bytes([29]) * len(write_obj.byte_array)
        read_entered, write_entered, release = (threading.Event() for _ in range(3))
        real_read, real_write = disk.read_file, disk.write_file

        def read(key, buffer, path):
            read_entered.set()
            if not release.wait(5):
                raise TimeoutError("read gate")
            return real_read(key, buffer, path)

        def write(buffer, path):
            write_entered.set()
            if not release.wait(5):
                raise TimeoutError("write gate")
            return real_write(buffer, path)

        disk.read_file, disk.write_file = read, write
        allocated = []
        original_allocate = cpu.allocate

        def allocate(*args, **kwargs):
            obj = original_allocate(*args, **kwargs)
            if obj is not None:
                allocated.append(obj)
            return obj

        cpu.allocate = allocate
        prefetch = asyncio.create_task(disk.batched_get_non_blocking("r", [read_key]))
        close = None
        try:
            disk.submit_put_task(write_key, write_obj)
            assert await asyncio.to_thread(read_entered.wait, 5)
            assert await asyncio.to_thread(write_entered.wait, 5)
            if cancel:
                prefetch.cancel()
                await asyncio.sleep(0)
                prefetch.cancel()
                await asyncio.sleep(0)
                assert not prefetch.done()
            close = asyncio.create_task(asyncio.to_thread(disk.close))
            await asyncio.sleep(0.05)
            assert not close.done()
            release.set()
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(prefetch, 5)
                assert len(allocated) == 1
                assert allocated[0].get_ref_count() == 0
                assert allocated[0].metadata.pin_count == 0
            else:
                objects = await asyncio.wait_for(prefetch, 5)
                assert [bytes(obj.byte_array) for obj in objects] == [read_payload]
                for obj in objects:
                    obj.unpin()
                    obj.ref_count_down()
            await asyncio.wait_for(close, 5)
            with open(disk._key_to_path(write_key), "rb") as stream:
                assert stream.read() == bytes([29]) * len(write_obj.byte_array)
            assert disk.dict[read_key].pin_count == 0
            assert write_obj.get_ref_count() == 1
        finally:
            release.set()
            await asyncio.gather(prefetch, return_exceptions=True)
            if close is not None:
                await asyncio.gather(close, return_exceptions=True)
            else:
                await asyncio.to_thread(disk.close)
            while write_obj.get_ref_count():
                write_obj.ref_count_down()
            cpu.close()

    asyncio.run(run())


def test_close_waits_for_accepted_prefetch_before_worker_submission(tmp_path):
    async def run():
        config = create_test_config(str(tmp_path))
        cpu = LocalCPUBackend(
            config, memory_allocator=AdHocMemoryAllocator(device="cpu")
        )
        disk = LocalDiskBackend(
            config, asyncio.get_running_loop(), cpu, dst_device="cpu"
        )
        key = create_test_key(903)
        shape = torch.Size([2, 4, 1, 1])
        payload = bytes([11]) * (shape.numel() * torch.bfloat16.itemsize)
        with open(disk._key_to_path(key), "wb") as stream:
            stream.write(payload)
        disk.insert_key(
            key,
            size=len(payload),
            shape=shape,
            dtype=torch.bfloat16,
            fmt=MemoryFormat.KV_T2D,
        )
        entered, proceed = asyncio.Event(), asyncio.Event()
        original = disk._batched_get_with_leases

        async def delayed(*args):
            entered.set()
            await proceed.wait()
            return await original(*args)

        disk._batched_get_with_leases = delayed
        count, leases = await disk.batched_async_contains_with_pin_lease("late", [key])
        assert count == 1 and disk.dict[key].pin_count == 1
        task = asyncio.create_task(disk.batched_get_non_blocking("first", [key]))
        close = None
        try:
            await asyncio.wait_for(entered.wait(), 3)
            close = asyncio.create_task(asyncio.to_thread(disk.close))
            for _ in range(100):
                with disk._lifecycle_condition:
                    started = disk._close_started
                if started:
                    break
                await asyncio.sleep(0.01)
            assert started and not close.done()
            with pytest.raises(RuntimeError, match="closing"):
                await disk.batched_get_non_blocking(
                    "late", [key], {"lookup_pin_lease": leases}
                )
            assert not leases[0].active and disk.dict[key].pin_count == 0
            proceed.set()
            result = await asyncio.wait_for(task, 5)
            assert [bytes(obj.byte_array) for obj in result] == [payload]
            for obj in result:
                obj.unpin()
                obj.ref_count_down()
            await asyncio.wait_for(close, 5)
            assert disk.dict[key].pin_count == 0
        finally:
            proceed.set()
            await asyncio.gather(task, return_exceptions=True)
            if close is not None:
                await asyncio.gather(close, return_exceptions=True)
            else:
                await asyncio.to_thread(disk.close)
            cpu.close()

    asyncio.run(run())


def test_prefetch_worker_cannot_close_its_own_backend(tmp_path):
    async def run():
        config = create_test_config(str(tmp_path))
        cpu = LocalCPUBackend(
            config, memory_allocator=AdHocMemoryAllocator(device="cpu")
        )
        disk = LocalDiskBackend(
            config, asyncio.get_running_loop(), cpu, dst_device="cpu"
        )
        key = create_test_key(904)
        shape = torch.Size([2, 4, 1, 1])
        payload = bytes([12]) * (shape.numel() * torch.bfloat16.itemsize)
        with open(disk._key_to_path(key), "wb") as stream:
            stream.write(payload)
        disk.insert_key(
            key,
            size=len(payload),
            shape=shape,
            dtype=torch.bfloat16,
            fmt=MemoryFormat.KV_T2D,
        )
        original = disk.read_file
        rejected = []

        def read(*args):
            try:
                disk.close()
            except RuntimeError as exc:
                rejected.append(str(exc))
            return original(*args)

        disk.read_file = read
        try:
            result = await asyncio.wait_for(
                disk.batched_get_non_blocking("r", [key]), 5
            )
            assert [bytes(obj.byte_array) for obj in result] == [payload]
            assert rejected == ["Cannot close disk backend from its prefetch thread"]
            for obj in result:
                obj.unpin()
                obj.ref_count_down()
        finally:
            await asyncio.to_thread(disk.close)
            cpu.close()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["single", "batch", "nested"])
def test_close_waits_for_accepted_synchronous_reads(tmp_path, mode):
    async def run():
        config = create_test_config(str(tmp_path))
        cpu = LocalCPUBackend(
            config, memory_allocator=AdHocMemoryAllocator(device="cpu")
        )
        disk = LocalDiskBackend(
            config, asyncio.get_running_loop(), cpu, dst_device="cpu"
        )
        keys = [create_test_key(910), create_test_key(911)]
        shape = torch.Size([2, 4, 1, 1])
        payloads = [bytes([i + 1]) * (shape.numel() * 2) for i in range(2)]
        for key, payload in zip(keys, payloads, strict=True):
            with open(disk._key_to_path(key), "wb") as stream:
                stream.write(payload)
            disk.insert_key(
                key,
                size=len(payload),
                shape=shape,
                dtype=torch.bfloat16,
                fmt=MemoryFormat.KV_T2D,
            )
        entered, release = threading.Event(), threading.Event()
        read_file, get_blocking = disk.read_file, disk.get_blocking

        def slow_read(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("read gate")
            return read_file(*args)

        def delayed_nested(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("nested gate")
            return get_blocking(*args)

        if mode == "nested":
            disk.get_blocking = delayed_nested
        else:
            disk.read_file = slow_read

        def read():
            if mode == "single":
                return [disk.get_blocking(keys[0])]
            return disk.batched_get_blocking(keys if mode == "batch" else keys[:1])

        task = asyncio.create_task(asyncio.to_thread(read))
        close = None
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            close = asyncio.create_task(asyncio.to_thread(disk.close))
            for _ in range(100):
                with disk._lifecycle_condition:
                    started = disk._close_started
                if started:
                    break
                await asyncio.sleep(0.01)
            assert started and not close.done()
            with pytest.raises(RuntimeError, match="closing"):
                await asyncio.to_thread(get_blocking, keys[0])
            release.set()
            objects = await asyncio.wait_for(task, 5)
            expected = payloads if mode == "batch" else payloads[:1]
            assert [bytes(obj.byte_array) for obj in objects] == expected
            for obj in objects:
                obj.ref_count_down()
            await asyncio.wait_for(close, 5)
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            if close is not None:
                await asyncio.gather(close, return_exceptions=True)
            else:
                await asyncio.to_thread(disk.close)
            cpu.close()

    asyncio.run(run())


@pytest.mark.parametrize("batch", [False, True])
def test_sync_read_thread_cannot_close_its_own_backend(tmp_path, batch):
    async def run():
        config = create_test_config(str(tmp_path))
        cpu = LocalCPUBackend(
            config, memory_allocator=AdHocMemoryAllocator(device="cpu")
        )
        disk = LocalDiskBackend(
            config, asyncio.get_running_loop(), cpu, dst_device="cpu"
        )
        keys = [create_test_key(920), create_test_key(921)]
        shape = torch.Size([2, 4, 1, 1])
        payload = bytes([3]) * (shape.numel() * 2)
        for key in keys:
            with open(disk._key_to_path(key), "wb") as stream:
                stream.write(payload)
            disk.insert_key(
                key,
                size=len(payload),
                shape=shape,
                dtype=torch.bfloat16,
                fmt=MemoryFormat.KV_T2D,
            )
        original = disk.read_file
        rejected = []

        def read(*args):
            try:
                disk.close()
            except RuntimeError as exc:
                rejected.append(str(exc))
            return original(*args)

        disk.read_file = read
        try:
            objects = await asyncio.wait_for(
                asyncio.to_thread(
                    disk.batched_get_blocking if batch else disk.get_blocking,
                    keys if batch else keys[0],
                ),
                5,
            )
            if not batch:
                objects = [objects]
            assert [bytes(obj.byte_array) for obj in objects] == [payload] * len(
                objects
            )
            expected = (
                "Cannot close disk backend from its sync read thread"
                if batch
                else "Cannot close disk backend from an active sync read"
            )
            assert rejected == [expected] * len(objects)
            for obj in objects:
                obj.ref_count_down()
        finally:
            await asyncio.to_thread(disk.close)
            cpu.close()

    asyncio.run(run())


@pytest.mark.parametrize("stage", ["allocate", "submit"])
@pytest.mark.parametrize("failed_index", [0, 1])
def test_sync_batch_prepare_failure_reclaims_allocations(tmp_path, stage, failed_index):
    async def run():
        config = create_test_config(str(tmp_path))
        cpu = LocalCPUBackend(
            config, memory_allocator=AdHocMemoryAllocator(device="cpu")
        )
        disk = LocalDiskBackend(
            config, asyncio.get_running_loop(), cpu, dst_device="cpu"
        )
        keys = [create_test_key(930), create_test_key(931)]
        shape = torch.Size([2, 4, 1, 1])
        payload = bytes([6]) * (shape.numel() * 2)
        for key in keys:
            with open(disk._key_to_path(key), "wb") as stream:
                stream.write(payload)
            disk.insert_key(
                key,
                size=len(payload),
                shape=shape,
                dtype=torch.bfloat16,
                fmt=MemoryFormat.KV_T2D,
            )
        entered, release, failed = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        allocated, alloc_count, submit_count = [], 0, 0
        original_allocate, original_submit = cpu.allocate, disk._read_thread_pool.submit
        original_read = disk.read_file

        def allocate(*args, **kwargs):
            nonlocal alloc_count
            index = alloc_count
            alloc_count += 1
            if stage == "allocate" and index == failed_index:
                failed.set()
                raise RuntimeError("injected allocate failure")
            obj = original_allocate(*args, **kwargs)
            obj.ref_count_up()  # Independent holder.
            allocated.append(obj)
            return obj

        def read(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("read gate")
            return original_read(*args)

        def submit(*args, **kwargs):
            nonlocal submit_count
            index = submit_count
            submit_count += 1
            if stage == "submit" and index == failed_index:
                if index:
                    assert entered.wait(5)
                failed.set()
                raise RuntimeError("injected submit failure")
            return original_submit(*args, **kwargs)

        cpu.allocate = allocate
        disk.read_file = read
        disk._read_thread_pool.submit = submit
        task = asyncio.create_task(asyncio.to_thread(disk.batched_get_blocking, keys))
        try:
            assert await asyncio.to_thread(failed.wait, 5)
            if stage == "submit" and failed_index:
                assert not task.done()
                assert allocated[0].get_ref_count() == 2
            release.set()
            with pytest.raises(RuntimeError, match=f"injected {stage}"):
                await asyncio.wait_for(task, 5)
            assert all(obj.get_ref_count() == 1 for obj in allocated)
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.to_thread(disk.close)
            for obj in allocated:
                while obj.get_ref_count():
                    obj.ref_count_down()
            cpu.close()

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["cancel", "fatal", "interrupt"])
def test_sync_batch_cancel_or_fatal_waits_and_reclaims(tmp_path, outcome):
    class WorkerAbort(BaseException):
        pass

    async def run():
        config = create_test_config(str(tmp_path))
        cpu = LocalCPUBackend(
            config, memory_allocator=AdHocMemoryAllocator(device="cpu")
        )
        disk = LocalDiskBackend(
            config, asyncio.get_running_loop(), cpu, dst_device="cpu"
        )
        disk._read_thread_pool.shutdown(wait=True)
        disk._read_thread_pool = ThreadPoolExecutor(
            max_workers=1 if outcome == "cancel" else 2
        )
        keys = [create_test_key(940), create_test_key(941)]
        shape = torch.Size([2, 4, 1, 1])
        payload = bytes([4]) * (shape.numel() * 2)
        for key in keys:
            with open(disk._key_to_path(key), "wb") as stream:
                stream.write(payload)
            disk.insert_key(
                key,
                size=len(payload),
                shape=shape,
                dtype=torch.bfloat16,
                fmt=MemoryFormat.KV_T2D,
            )
        entered, release, failed = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        original_allocate, original_submit, original_read = (
            cpu.allocate,
            disk._read_thread_pool.submit,
            disk.read_file,
        )
        allocated, seen, errors = [], [], []
        submitted = 0

        def allocate(*args, **kwargs):
            obj = original_allocate(*args, **kwargs)
            obj.ref_count_up()  # Independent holder.
            allocated.append(obj)
            return obj

        def read(key, *args):
            seen.append(key)
            if key == keys[0]:
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("read gate")
            else:
                if not entered.wait(5):
                    raise TimeoutError("first read did not start")
                if outcome == "fatal":
                    failed.set()
                    raise WorkerAbort("injected worker failure")
            return original_read(key, *args)

        def submit(*args, **kwargs):
            nonlocal submitted
            index = submitted
            submitted += 1
            future = original_submit(*args, **kwargs)
            if index == 0:
                assert entered.wait(5)
                if outcome == "interrupt":

                    class InterruptedFuture:
                        def __init__(self, wrapped):
                            self.wrapped = wrapped
                            self.interrupted = False

                        def result(self):
                            if not self.interrupted:
                                self.interrupted = True
                                failed.set()
                                raise WorkerAbort("injected interrupted wait")
                            return self.wrapped.result()

                        def done(self):
                            return self.wrapped.done()

                        def cancelled(self):
                            return self.wrapped.cancelled()

                        def exception(self):
                            return self.wrapped.exception()

                    return InterruptedFuture(future)
            elif outcome == "cancel":
                assert future.cancel()
                failed.set()
            return future

        cpu.allocate = allocate
        disk.read_file = read
        disk._read_thread_pool.submit = submit

        def invoke():
            try:
                disk.batched_get_blocking(keys)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=invoke)
        try:
            thread.start()
            assert await asyncio.to_thread(failed.wait, 5)
            assert thread.is_alive()
            assert allocated[0].get_ref_count() == 2
            release.set()
            await asyncio.to_thread(thread.join, 5)
            assert not thread.is_alive() and len(errors) == 1
            assert isinstance(
                errors[0], CancelledError if outcome == "cancel" else WorkerAbort
            )
            assert seen == (keys[:1] if outcome == "cancel" else keys)
            assert [obj.get_ref_count() for obj in allocated] == [1, 1]
        finally:
            release.set()
            await asyncio.to_thread(thread.join, 5)
            await asyncio.to_thread(disk.close)
            for obj in allocated:
                while obj.get_ref_count():
                    obj.ref_count_down()
            cpu.close()

    asyncio.run(run())
