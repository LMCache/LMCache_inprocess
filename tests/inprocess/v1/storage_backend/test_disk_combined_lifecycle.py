# SPDX-License-Identifier: Apache-2.0
"""Disk writes and prefetches share backend shutdown ownership."""

import asyncio
import threading

import torch

from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.inprocess.v1.storage_backend.local_disk_backend import LocalDiskBackend
from lmcache.v1.memory_allocators.ad_hoc_memory_allocator import AdHocMemoryAllocator
from lmcache.v1.memory_management import MemoryFormat
from tests.inprocess.utils import create_test_memory_obj
from tests.inprocess.v1.storage_backend.test_local_disk_backend import (
    create_test_config,
    create_test_key,
)


def test_close_waits_for_real_write_and_prefetch(tmp_path):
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
        prefetch = asyncio.create_task(disk.batched_get_non_blocking("r", [read_key]))
        close = None
        try:
            disk.submit_put_task(write_key, write_obj)
            assert await asyncio.to_thread(read_entered.wait, 5)
            assert await asyncio.to_thread(write_entered.wait, 5)
            close = asyncio.create_task(asyncio.to_thread(disk.close))
            await asyncio.sleep(0.05)
            assert not close.done()
            release.set()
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
