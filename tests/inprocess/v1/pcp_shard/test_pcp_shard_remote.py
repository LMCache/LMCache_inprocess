# SPDX-License-Identifier: Apache-2.0
"""RemoteBackend puts in PCP shard store mode."""

# Standard
from typing import List
from unittest import mock
import asyncio
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.metadata import LMCacheMetadata
from lmcache.inprocess.v1.storage_backend.connector import RemoteConnector
from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.inprocess.v1.storage_backend.remote_backend import RemoteBackend
from lmcache.v1.memory_allocators.ad_hoc_memory_allocator import AdHocMemoryAllocator

WORLD = 4


class MockConnector(RemoteConnector):
    def __init__(self):
        self.storage = {}

    async def exists(self, key):
        return key in self.storage

    def exists_sync(self, key):
        return key in self.storage

    async def put(self, key, value):
        self.storage[key] = value

    async def get(self, key):
        return self.storage.get(key)

    async def close(self):
        pass

    async def list(self) -> List[str]:
        return []


def make_key(worker_id):
    return CacheEngineKey(
        model_name="test-model",
        world_size=WORLD,
        worker_id=worker_id,
        chunk_hash="test_hash",
        dtype=torch.float32,
    )


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop

    async def cancel_tasks():
        tasks = [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run_coroutine_threadsafe(cancel_tasks(), loop).result(timeout=10)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


def make_backend(loop, worker_id, extra_config, connector):
    """A RemoteBackend of one MLA rank with its own LocalCPUBackend."""
    config = LMCacheEngineConfig(
        chunk_size=256,
        local_cpu=True,
        max_local_cpu_size=5.0,
        local_disk=None,
        max_local_disk_size=0.0,
        remote_url="lm://localhost:65432",
        remote_serde="naive",
        use_layerwise=False,
        save_decode_cache=False,
        enable_blending=False,
        extra_config=dict(extra_config, remote_enable_mla_worker_id_as0=True),
    )
    metadata = LMCacheMetadata(
        model_name="test-model",
        kv_dtype=torch.float16,
        kv_shape=(32, 1, 256, 64, 128),
        use_mla=True,
        world_size=WORLD,
        local_world_size=WORLD,
        worker_id=worker_id,
        local_worker_id=worker_id,
    )
    local_cpu_backend = LocalCPUBackend(
        config, metadata, memory_allocator=AdHocMemoryAllocator()
    )
    backend = RemoteBackend(
        config=config,
        metadata=metadata,
        loop=loop,
        local_cpu_backend=local_cpu_backend,
    )
    backend.connection = connector
    return backend, local_cpu_backend


@mock.patch("torch.cuda.Stream")
def test_pcp_shard_store_every_rank_puts_remote(mock_stream, loop):
    """Every MLA rank owns different chunks, so worker 2 must put its chunk to
    the remote backend, under the worker-0 key."""
    connector = MockConnector()
    extra = {"pcp_shard_store": True}
    backend, local_cpu_backend = make_backend(loop, 2, extra, connector)
    backend0, _ = make_backend(loop, 0, extra, connector)
    key, key0 = make_key(2), make_key(0)

    assert not backend.contains(key)
    assert not backend0.contains(key0)

    memory_obj = local_cpu_backend.allocate(torch.Size([10, 10]), torch.float32)
    future = backend.submit_put_task(key, memory_obj)
    if future is not None:
        future.result()

    assert backend.contains(key)
    assert backend0.contains(key0)
    assert list(connector.storage) == [key0]

    # any rank reads it back
    for reader, reader_key in ((backend0, key0), (backend, key)):
        retrieved = reader.get_blocking(reader_key)
        assert retrieved is not None
        assert retrieved.get_shape() == torch.Size([10, 10])


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"pcp_shard_store": "false"},
        {"pcp_shard_store": "0"},
        # requested, but inactive without save_only_first_rank
        {"pcp_shard_store": True, "save_only_first_rank": False},
    ],
)
@mock.patch("torch.cuda.Stream")
def test_inactive_mode_keeps_non_first_ranks_from_putting(mock_stream, loop, extra):
    """When shard mode is not active a non-first MLA rank must not write to
    the remote backend: the values above do not turn the mode on."""
    connector = MockConnector()
    backend, local_cpu_backend = make_backend(loop, 2, extra, connector)

    memory_obj = local_cpu_backend.allocate(torch.Size([10, 10]), torch.float32)
    future = backend.submit_put_task(make_key(2), memory_obj)
    if future is not None:
        future.result()
    backend.batched_submit_put_task([make_key(2)], [memory_obj])

    assert connector.storage == {}
