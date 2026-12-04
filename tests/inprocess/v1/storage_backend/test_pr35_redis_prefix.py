# SPDX-License-Identifier: Apache-2.0
"""Redis prefetch keeps positional and reference ownership."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import asyncio
import os
import shutil
import socket
import subprocess
import time

# Third Party
import pytest
import redis.asyncio as redis

# First Party
from lmcache.inprocess.v1.event_manager import PrefetchReleaseQueue
from lmcache.inprocess.v1.protocol import RemoteMetadata, init_remote_metadata_info
from lmcache.inprocess.v1.storage_backend.connector.redis_connector import (
    RedisConnector,
)
from tests.inprocess.utils import create_test_memory_obj
from tests.inprocess.v1.storage_backend.test_disk_prefetch_prefix import _key


@pytest.fixture
def mock_redis():
    # This module exercises the real client instead of the suite-wide mock.
    yield


@pytest.fixture
def redis_endpoint(tmp_path):
    executable = os.environ.get("LMCACHE_TEST_REDIS_SERVER") or shutil.which(
        "redis-server"
    )
    if not executable:
        pytest.skip("redis-server is unavailable")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen(
        [
            executable,
            "--bind",
            "127.0.0.1",
            "--port",
            str(port),
            "--save",
            "",
            "--appendonly",
            "no",
            "--dir",
            str(tmp_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("redis-server exited during startup")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    break
            except OSError:
                time.sleep(0.01)
        else:
            raise RuntimeError("redis-server did not start")
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@pytest.mark.parametrize("mode", ["missing", "short"])
@pytest.mark.parametrize("fail_release", [False, True])
def test_real_redis_missing_data_preserves_prefix_and_releases(
    redis_endpoint, mode, fail_release, patch_review_method, monkeypatch
):
    keys = [_key(i + 6000) for i in range(3)]
    objs = [create_test_memory_obj() for _ in keys]
    queue = PrefetchReleaseQueue()
    original_down = type(objs[0]).ref_count_down
    failing = {"value": fail_release}

    def down(obj):
        if obj is objs[1] and failing["value"]:
            raise RuntimeError("injected reference release failure")
        return original_down(obj)

    patch_review_method(type(objs[0]), "ref_count_down", down)
    # First Party
    import lmcache.inprocess.v1.protocol as protocol

    monkeypatch.setattr(protocol, "REMOTE_METADATA_FMT", protocol.REMOTE_METADATA_FMT)
    monkeypatch.setattr(
        protocol, "REMOTE_METADATA_BYTES", protocol.REMOTE_METADATA_BYTES
    )
    init_remote_metadata_info(len(objs[0].get_shapes()))
    connector = RedisConnector.__new__(RedisConnector)
    connector.sem = asyncio.Semaphore(1)
    connector.local_cpu_backend = SimpleNamespace(
        allocate=MagicMock(side_effect=objs), prefetch_release_queue=queue
    )

    async def run():
        connector.connection = redis.from_url(redis_endpoint)
        try:
            for index, (key, obj) in enumerate(zip(keys, objs, strict=True)):
                data = bytes([index + 1]) * len(obj.byte_array)
                metadata = RemoteMetadata(
                    len(data),
                    obj.get_shapes(),
                    obj.get_dtypes(),
                    obj.get_memory_format(),
                ).serialize()
                await connector.connection.set(key.to_string() + "metadata", metadata)
                if index != 1 or mode == "short":
                    await connector.connection.set(
                        key.to_string() + "kv_bytes", data[:-1] if index == 1 else data
                    )
            result = await connector._batched_get_non_blocking("r", keys)
            assert result == [objs[0]]
            assert bytes(objs[0].byte_array) == bytes([1]) * len(objs[0].byte_array)
            assert [obj.get_ref_count() for obj in objs] == [1, int(fail_release), 0]
            assert queue.pending_count() == int(fail_release)
            failing["value"] = False
            assert queue.retry()
            assert [obj.get_ref_count() for obj in objs] == [1, 0, 0]
            metadata = await connector.connection.get(keys[1].to_string() + "metadata")
            assert (metadata is None) is (mode == "missing")
        finally:
            await connector.connection.aclose()

    try:
        asyncio.run(run())
    finally:
        failing["value"] = False
        for obj in objs:
            while obj.get_ref_count():
                obj.ref_count_down()


def test_cancelled_redis_batch_waits_and_releases():
    keys = [_key(6100), _key(6101)]
    objs = [create_test_memory_obj() for _ in keys]
    connector = RedisConnector.__new__(RedisConnector)
    queue = PrefetchReleaseQueue()
    connector.local_cpu_backend = SimpleNamespace(prefetch_release_queue=queue)

    async def run():
        entered, proceed = asyncio.Event(), asyncio.Event()

        async def get(key):
            if key == keys[1]:
                entered.set()
                await proceed.wait()
                return objs[1]
            return objs[0]

        connector._get = get
        task = asyncio.create_task(connector._batched_get_non_blocking("r", keys))
        await asyncio.wait_for(entered.wait(), 3)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert [obj.get_ref_count() for obj in objs] == [1, 1]
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert [obj.get_ref_count() for obj in objs] == [0, 0]

    try:
        asyncio.run(run())
    finally:
        for obj in objs:
            while obj.get_ref_count():
                obj.ref_count_down()
