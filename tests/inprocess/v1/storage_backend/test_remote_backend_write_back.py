# SPDX-License-Identifier: Apache-2.0
"""RemoteBackend prefetch with ``remote_prefetch_write_back``."""

# Standard
from typing import List
import asyncio

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.metadata import LMCacheMetadata
from lmcache.inprocess.v1.storage_backend.connector import RemoteConnector
from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.inprocess.v1.storage_backend.remote_backend import RemoteBackend
from lmcache.v1.memory_allocators.pin_memory_allocator import PinMemoryAllocator
from tests.inprocess.utils import (
    close_asyncio_loop,
    dumb_cache_engine_key,
    init_asyncio_loop,
)

CHUNK_SHAPE = torch.Size([2, 4, 256, 128])
CHUNK_DTYPE = torch.bfloat16


class PrefetchConnector(RemoteConnector):
    """Holds a set of keys and hands out a freshly allocated chunk per hit."""

    def __init__(self, local_cpu_backend):
        self.local_cpu_backend = local_cpu_backend
        self.stored = set()
        self.fetches: List[list] = []
        # The chunk handed out for each key, by the last fetch.
        self.handed_out: dict = {}
        # Set to make every fetch wait until the test cancels it.
        self.hang = False
        # Called while a fetch is in flight.
        self.during_fetch = None
        # Set to leave the missing keys out of the result instead of
        # returning None for them.
        self.drop_misses = False

    async def exists(self, key):
        return key in self.stored

    def exists_sync(self, key):
        return key in self.stored

    async def get(self, key):
        return None

    async def put(self, key, memory_obj):
        self.stored.add(key)

    async def list(self) -> List[str]:
        return []

    async def close(self):
        pass

    def support_batched_get_non_blocking(self) -> bool:
        return True

    async def batched_get_non_blocking(self, lookup_id, keys):
        self.fetches.append(list(keys))
        if self.hang:
            await asyncio.Future()
        if self.during_fetch is not None:
            self.during_fetch()
        result = []
        for key in keys:
            if key in self.stored:
                memory_obj = self.local_cpu_backend.allocate(CHUNK_SHAPE, CHUNK_DTYPE)
                self.handed_out[key] = memory_obj
                result.append(memory_obj)
            elif not self.drop_misses:
                result.append(None)
        return result


@pytest.fixture
def async_loop():
    loop, thread = init_asyncio_loop()
    yield loop
    close_asyncio_loop(loop, thread)


def _create_remote_backend(loop, write_back, local_cpu=True):
    extra_config = {"remote_prefetch_write_back": True} if write_back else {}
    config = LMCacheEngineConfig.from_defaults(
        chunk_size=256,
        local_cpu=local_cpu,
        max_local_cpu_size=1.0,
        remote_url="mock://100",
        remote_serde="naive",
        extra_config=extra_config,
    )
    metadata = LMCacheMetadata(
        model_name="test_model",
        world_size=1,
        local_world_size=1,
        worker_id=0,
        local_worker_id=0,
        kv_dtype=CHUNK_DTYPE,
        kv_shape=(4, 2, 256, 8, 16),
    )
    local_cpu_backend = LocalCPUBackend(
        config, metadata, memory_allocator=PinMemoryAllocator(1024 * 1024 * 1024)
    )
    backend = RemoteBackend(
        config=config,
        metadata=metadata,
        loop=loop,
        local_cpu_backend=local_cpu_backend,
    )
    backend.connection = PrefetchConnector(local_cpu_backend)
    return backend


def _prefetch(backend, loop, keys):
    return asyncio.run_coroutine_threadsafe(
        backend.batched_get_non_blocking("lookup", keys), loop
    ).result(timeout=10)


def test_prefetched_chunks_are_fetched_once(async_loop):
    backend = _create_remote_backend(async_loop, write_back=True)
    connector = backend.connection
    local_cpu_backend = backend.local_cpu_backend
    keys = [dumb_cache_engine_key(i) for i in range(3)]
    connector.stored.update(keys)

    first = _prefetch(backend, async_loop, keys)
    assert len(first) == 3
    assert connector.fetches == [keys]
    assert all(local_cpu_backend.contains(key) for key in keys)
    # One reference for the caller, one for the local CPU backend.
    assert [memory_obj.get_ref_count() for memory_obj in first] == [2, 2, 2]

    second = _prefetch(backend, async_loop, keys)
    assert connector.fetches == [keys]
    assert [id(memory_obj) for memory_obj in second] == [
        id(memory_obj) for memory_obj in first
    ]

    for memory_obj in first + second:
        memory_obj.ref_count_down()
    assert [memory_obj.get_ref_count() for memory_obj in first] == [1, 1, 1]


def test_chunks_are_written_back_last_chunk_first(async_loop):
    backend = _create_remote_backend(async_loop, write_back=True)
    keys = [dumb_cache_engine_key(i) for i in range(3)]
    backend.connection.stored.update(keys)

    for memory_obj in _prefetch(backend, async_loop, keys):
        memory_obj.ref_count_down()

    # The oldest entry is evicted first: a suffix goes before its prefix.
    assert list(backend.local_cpu_backend.hot_cache) == keys[::-1]


def test_local_chunk_between_fetched_chunks(async_loop):
    backend = _create_remote_backend(async_loop, write_back=True)
    connector = backend.connection
    keys = [dumb_cache_engine_key(i) for i in range(3)]
    connector.stored.update(keys)

    (local_chunk,) = _prefetch(backend, async_loop, keys[1:2])
    local_chunk.ref_count_down()
    memory_objs = _prefetch(backend, async_loop, keys)

    assert connector.fetches == [keys[1:2], [keys[0], keys[2]]]
    assert memory_objs[0] is connector.handed_out[keys[0]]
    assert memory_objs[1] is local_chunk
    assert memory_objs[2] is connector.handed_out[keys[2]]
    for key, memory_obj in zip(keys, memory_objs, strict=True):
        held = backend.local_cpu_backend.get_blocking(key)
        assert held is memory_obj
        held.ref_count_down()
        memory_obj.ref_count_down()


def test_only_missing_chunks_are_fetched(async_loop):
    backend = _create_remote_backend(async_loop, write_back=True)
    connector = backend.connection
    keys = [dumb_cache_engine_key(i) for i in range(3)]
    connector.stored.update(keys)

    for memory_obj in _prefetch(backend, async_loop, keys[:1]):
        memory_obj.ref_count_down()
    memory_objs = _prefetch(backend, async_loop, keys)

    assert len(memory_objs) == 3
    assert connector.fetches == [keys[:1], keys[1:]]
    for memory_obj in memory_objs:
        memory_obj.ref_count_down()


def test_chunks_after_a_remote_miss_are_released(async_loop):
    backend = _create_remote_backend(async_loop, write_back=True)
    connector = backend.connection
    local_cpu_backend = backend.local_cpu_backend
    keys = [dumb_cache_engine_key(i) for i in range(3)]
    connector.stored.update([keys[0], keys[2]])

    memory_objs = _prefetch(backend, async_loop, keys)

    assert len(memory_objs) == 1
    assert memory_objs[0].get_ref_count() == 2
    # The chunk after the gap is not handed out; the local CPU backend
    # holds its only reference.
    after_gap = local_cpu_backend.get_blocking(keys[2])
    assert after_gap is not None
    assert after_gap.get_ref_count() == 2
    after_gap.ref_count_down()
    memory_objs[0].ref_count_down()


def test_cancelled_prefetch_releases_local_chunks(async_loop):
    backend = _create_remote_backend(async_loop, write_back=True)
    connector = backend.connection
    keys = [dumb_cache_engine_key(i) for i in range(2)]
    connector.stored.update(keys)

    (local_chunk,) = _prefetch(backend, async_loop, keys[:1])
    local_chunk.ref_count_down()
    assert local_chunk.get_ref_count() == 1

    connector.hang = True

    async def prefetch_then_cancel():
        task = asyncio.ensure_future(backend.batched_get_non_blocking("lookup", keys))
        while len(connector.fetches) < 2:
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run_coroutine_threadsafe(prefetch_then_cancel(), async_loop).result(
        timeout=10
    )
    assert local_chunk.get_ref_count() == 1


def test_write_back_follows_the_hot_cache_switch(async_loop):
    backend = _create_remote_backend(async_loop, write_back=True)
    connector = backend.connection
    local_cpu_backend = backend.local_cpu_backend
    keys = [dumb_cache_engine_key(i) for i in range(2)]
    connector.stored.update(keys)

    # What StorageManager.set_hot_cache(False) does.
    local_cpu_backend.clear()
    local_cpu_backend.use_hot = False
    memory_objs = _prefetch(backend, async_loop, keys)
    assert len(memory_objs) == 2
    assert not any(local_cpu_backend.contains(key) for key in keys)
    for memory_obj in memory_objs:
        assert memory_obj.get_ref_count() == 1
        memory_obj.ref_count_down()

    local_cpu_backend.use_hot = True
    for memory_obj in _prefetch(backend, async_loop, keys):
        memory_obj.ref_count_down()
    assert all(local_cpu_backend.contains(key) for key in keys)


def test_write_back_starts_when_the_hot_cache_is_enabled_later(async_loop):
    backend = _create_remote_backend(async_loop, write_back=True, local_cpu=False)
    local_cpu_backend = backend.local_cpu_backend
    keys = [dumb_cache_engine_key(i) for i in range(2)]
    backend.connection.stored.update(keys)

    local_cpu_backend.use_hot = True
    for memory_obj in _prefetch(backend, async_loop, keys):
        memory_obj.ref_count_down()

    assert all(local_cpu_backend.contains(key) for key in keys)


def test_hot_cache_disabled_during_a_fetch_gets_no_write_back(async_loop):
    backend = _create_remote_backend(async_loop, write_back=True)
    connector = backend.connection
    local_cpu_backend = backend.local_cpu_backend
    keys = [dumb_cache_engine_key(i) for i in range(2)]
    connector.stored.update(keys)

    def disable_hot_cache():
        local_cpu_backend.use_hot = False

    connector.during_fetch = disable_hot_cache
    memory_objs = _prefetch(backend, async_loop, keys)

    assert len(memory_objs) == 2
    assert not any(local_cpu_backend.contains(key) for key in keys)
    for memory_obj in memory_objs:
        assert memory_obj.get_ref_count() == 1
        memory_obj.ref_count_down()


def test_short_fetch_result_is_not_written_back(async_loop):
    backend = _create_remote_backend(async_loop, write_back=True)
    connector = backend.connection
    local_cpu_backend = backend.local_cpu_backend
    keys = [dumb_cache_engine_key(i) for i in range(3)]
    connector.stored.update([keys[0], keys[2]])

    # A connector that leaves out a missing chunk does not say which key each
    # returned chunk belongs to.
    connector.drop_misses = True
    memory_objs = _prefetch(backend, async_loop, keys)

    assert not any(local_cpu_backend.contains(key) for key in keys)
    for memory_obj in memory_objs:
        memory_obj.ref_count_down()


@pytest.mark.parametrize(
    "write_back, local_cpu", [(False, True), (True, False)], ids=["off", "no-hot-cache"]
)
def test_prefetch_returns_only_the_chunks_before_a_miss(
    async_loop, write_back, local_cpu
):
    backend = _create_remote_backend(
        async_loop, write_back=write_back, local_cpu=local_cpu
    )
    connector = backend.connection
    keys = [dumb_cache_engine_key(i) for i in range(3)]

    # Nothing fetched: no None is handed to the caller.
    assert _prefetch(backend, async_loop, keys) == []

    connector.stored.update([keys[0], keys[2]])
    memory_objs = _prefetch(backend, async_loop, keys)

    assert memory_objs == [connector.handed_out[keys[0]]]
    # The chunk after the gap is released.
    assert connector.handed_out[keys[2]].get_ref_count() == 0
    memory_objs[0].ref_count_down()


def test_prefetch_is_unchanged_without_the_option(async_loop):
    backend = _create_remote_backend(async_loop, write_back=False)
    connector = backend.connection
    local_cpu_backend = backend.local_cpu_backend
    keys = [dumb_cache_engine_key(i) for i in range(2)]
    connector.stored.update(keys)

    first = _prefetch(backend, async_loop, keys)
    second = _prefetch(backend, async_loop, keys)

    assert connector.fetches == [keys, keys]
    assert not any(local_cpu_backend.contains(key) for key in keys)
    for memory_obj in first + second:
        assert memory_obj.get_ref_count() == 1
        memory_obj.ref_count_down()
