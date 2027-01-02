# SPDX-License-Identifier: Apache-2.0
"""Mooncake reports failures through integer results, even without exceptions."""

# Standard
from unittest.mock import Mock, patch
import asyncio
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.storage_backend.connector import mooncakestore_connector as mc
from lmcache.inprocess.v1.storage_backend.connector.instrumented_connector import (
    InstrumentedRemoteConnector,
)
from lmcache.v1.memory_allocators.tensor_memory_allocator import TensorMemoryAllocator

# These tests only use a fake store and do not need the 5 GiB allocator.
pytestmark = pytest.mark.no_shared_allocator


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("status", [0, -600])
def test_setup_status(legacy, status):
    store = Mock()
    store.setup.side_effect = [TypeError(), status] if legacy else [status]
    config = mc.MooncakeStoreConfig({})
    if status == 0:
        mc.setup_mooncake_store(store, config)
    else:
        with pytest.raises(RuntimeError, match="-600"):
            mc.setup_mooncake_store(store, config)
    assert store.setup.call_count == 1 + int(legacy)


@pytest.fixture
def connector():
    client = mc.MooncakestoreConnector.__new__(mc.MooncakestoreConnector)
    client.config = mc.MooncakeStoreConfig({})
    client.store = Mock()
    client.replica_config = Mock()
    return client


def key(chunk):
    return CacheEngineKey(
        "model", 1, 0, chunk, torch.float16, {"lmcache.tag.tenant": "private"}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [1, 0, -600])
async def test_exists_status(connector, status):
    connector.store.is_exist.return_value = status
    assert connector.exists_sync(key(1)) is (status == 1)
    assert await connector.exists(key(1)) is (status == 1)


@pytest.mark.asyncio
async def test_prefix_stops_at_error(connector):
    connector.store.is_exist.side_effect = [1, -600, 1]
    keys = [key(i) for i in range(3)]
    with patch.object(mc.logger, "warning") as warn:
        assert await connector.batched_async_contains("req", keys) == 1
    assert connector.store.is_exist.call_count == 2
    assert "-600" in str(warn.call_args)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["put_from", "put_parts", "batch_put_from"])
@pytest.mark.parametrize("status", [0, -500])
async def test_put_status(connector, operation, status):
    connector.save_chunk_meta = operation == "put_parts"
    connector.remote_metadata_bytes = 4
    obj = Mock(byte_array=b"data")
    batch = operation == "batch_put_from"
    put = getattr(connector.store, operation)
    put.return_value = [0, status] if batch else status

    with (
        patch.object(mc, "RemoteMetadata") as meta,
        patch.object(mc.logger, "warning") as warn,
    ):
        meta.return_value.serialize.return_value = b"meta"
        if batch:
            await connector.batched_put([key(0x1234), key(0xABCD)], [obj, obj])
        else:
            await connector.put(key(0xABCD), obj)
        put.assert_called_once()
        if status == 0:
            warn.assert_not_called()
            return
        warn.assert_called_once()
        message = warn.call_args.args[0] % warn.call_args.args[1:]
        assert operation in message and "-500" in message
        assert "abcd" in message and "1234" not in message
        assert "private" not in message


@pytest.mark.parametrize("operation", ["put_from", "put_parts", "batch_put_from"])
@pytest.mark.parametrize("cancel", [False, True])
def test_put_keeps_buffers_until_store_returns(connector, operation, cancel):
    """A timed-out write can outlive the instrumented connector's reference."""
    batch = operation == "batch_put_from"
    count = 2 if batch else 1
    pool = TensorMemoryAllocator(torch.empty(count * 4096, dtype=torch.uint8))
    objs = [pool.allocate(torch.Size([4096]), torch.uint8) for _ in range(count)]
    assert all(obj is not None for obj in objs)
    connector.save_chunk_meta = operation == "put_parts"
    connector.remote_metadata_bytes = 4
    connector.config.transfer_timeout = 10 if cancel else 0.25
    wrapped = InstrumentedRemoteConnector.__new__(InstrumentedRemoteConnector)
    wrapped._connector = connector
    wrapped._stats_monitor = Mock()
    wrapped.name = "test"
    started = threading.Event()
    finish = threading.Event()

    def write(*args):
        started.set()
        assert finish.wait(5)
        return [0] * count if batch else 0

    getattr(connector.store, operation).side_effect = write

    async def exercise():
        op = (
            wrapped.batched_put([key(i) for i in range(count)], objs)
            if batch
            else wrapped.put(key(0), objs[0])
        )
        task = asyncio.create_task(op)
        try:
            assert await asyncio.to_thread(started.wait, 3)
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                await task
            assert pool.total_allocated_size == count * 4096
        finally:
            finish.set()

    with patch.object(mc, "RemoteMetadata") as meta:
        meta.return_value.serialize.return_value = b"meta"
        # asyncio.run joins the default executor before returning.
        asyncio.run(exercise())
    assert pool.total_allocated_size == 0
