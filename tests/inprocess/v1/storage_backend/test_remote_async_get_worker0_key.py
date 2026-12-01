# SPDX-License-Identifier: Apache-2.0
"""In MLA worker-id-as-0 mode the chunks are stored under worker 0.
The async get of another worker must find them, as its async contains does."""

# Standard
from collections.abc import Iterator
from typing import Any, List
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

WORLD_SIZE = 4


class _Connector(RemoteConnector):
    """Keeps chunks in a dict and serves the async lookup and get from it."""

    def __init__(self) -> None:
        self.storage: dict[CacheEngineKey, Any] = {}

    async def exists(self, key: CacheEngineKey) -> bool:
        return key in self.storage

    def exists_sync(self, key: CacheEngineKey) -> bool:
        return key in self.storage

    async def put(self, key: CacheEngineKey, memory_obj: Any) -> None:
        self.storage[key] = memory_obj

    async def get(self, key: CacheEngineKey) -> Any:
        return self.storage.get(key)

    async def list(self) -> List[str]:
        return []

    async def close(self) -> None:
        self.storage.clear()

    def support_batched_async_contains(self) -> bool:
        return True

    async def batched_async_contains(
        self, lookup_id: str, keys: List[CacheEngineKey], pin: bool = False
    ) -> int:
        count = 0
        for key in keys:
            if key not in self.storage:
                break
            count += 1
        return count

    def support_batched_get_non_blocking(self) -> bool:
        return True

    async def batched_get_non_blocking(
        self, lookup_id: str, keys: List[CacheEngineKey]
    ) -> List[Any]:
        memory_objs = []
        for key in keys:
            if key not in self.storage:
                break
            memory_objs.append(self.storage[key])
        return memory_objs


@pytest.fixture
def loop() -> Iterator[asyncio.AbstractEventLoop]:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5.0)
    loop.close()


def _backend(
    loop: asyncio.AbstractEventLoop,
    connector: _Connector,
    worker_id: int,
    worker_id_as0: bool,
) -> RemoteBackend:
    config = LMCacheEngineConfig(
        chunk_size=256,
        local_cpu=True,
        max_local_cpu_size=5.0,
        remote_url="mock://100",
        remote_serde="naive",
        extra_config={"remote_enable_mla_worker_id_as0": worker_id_as0},
    )
    metadata = LMCacheMetadata(
        model_name="test-model",
        kv_dtype=torch.float16,
        kv_shape=(32, 1, 256, 64, 128),
        use_mla=True,
        world_size=WORLD_SIZE,
        local_world_size=WORLD_SIZE,
        worker_id=worker_id,
        local_worker_id=worker_id,
    )
    backend = RemoteBackend(
        config=config,
        metadata=metadata,
        loop=loop,
        local_cpu_backend=LocalCPUBackend(
            config, metadata, memory_allocator=AdHocMemoryAllocator()
        ),
    )
    backend.connection = connector
    return backend


def _key(worker_id: int, chunk_hash: int) -> CacheEngineKey:
    return CacheEngineKey(
        "test-model", WORLD_SIZE, worker_id, chunk_hash, torch.float16
    )


def _run(coro: Any, loop: asyncio.AbstractEventLoop) -> Any:
    return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=10.0)


def test_async_get_finds_the_chunks_stored_under_worker_0(
    loop: asyncio.AbstractEventLoop,
) -> None:
    connector = _Connector()
    connector.storage = {_key(0, 11): "chunk-11", _key(0, 22): "chunk-22"}
    backend = _backend(loop, connector, worker_id=2, worker_id_as0=True)
    keys = [_key(2, 11), _key(2, 22)]

    assert _run(backend.batched_async_contains("req", keys), loop) == 2
    assert _run(backend.batched_get_non_blocking("req", keys), loop) == [
        "chunk-11",
        "chunk-22",
    ]


def test_async_get_keeps_the_worker_id_outside_as0_mode(
    loop: asyncio.AbstractEventLoop,
) -> None:
    connector = _Connector()
    connector.storage = {_key(0, 11): "worker-0-chunk", _key(2, 11): "worker-2-chunk"}
    backend = _backend(loop, connector, worker_id=2, worker_id_as0=False)

    assert _run(backend.batched_get_non_blocking("req", [_key(2, 11)]), loop) == [
        "worker-2-chunk"
    ]
