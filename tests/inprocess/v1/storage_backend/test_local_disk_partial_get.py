# SPDX-License-Identifier: Apache-2.0
"""Local disk GET must release disk_lock when host allocation stops early."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import asyncio
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.storage_backend.local_disk_backend import (
    LocalDiskBackend,
)
from lmcache.v1.distributed.utils import DiskCacheMetadata
from lmcache.v1.memory_management import MemoryFormat
from tests.inprocess.utils import create_test_memory_obj


def _key(chunk_hash: int) -> CacheEngineKey:
    return CacheEngineKey("m", 1, 0, chunk_hash, torch.float16)


def _meta(path: str) -> DiskCacheMetadata:
    return DiskCacheMetadata(
        path=path,
        size=1,
        shape=torch.Size([1]),
        dtype=torch.uint8,
        fmt=MemoryFormat.BINARY,
    )


class _Mem:
    def __init__(self) -> None:
        self.metadata = SimpleNamespace(cached_positions=None)
        self.byte_array = bytearray(1)
        self.pins = 0

    @property
    def is_pinned(self) -> bool:
        return self.pins > 0

    def pin(self) -> None:
        self.pins += 1

    def unpin(self) -> None:
        self.pins -= 1


class _Policy:
    def __init__(self) -> None:
        self.hits: list = []

    def update_on_hit(self, key, mapping) -> None:
        self.hits.append(key)


class _CPU:
    def __init__(self, results: list) -> None:
        self._results = list(results)

    def allocate(
        self, shape, dtype, fmt, busy_loop: bool = False, purpose: str = "store"
    ):
        del purpose
        assert busy_loop is False
        return self._results.pop(0)


class _Worker:
    def __init__(self, backend: LocalDiskBackend) -> None:
        self.backend = backend
        self.calls: list[dict] = []

    async def submit_task(self, task_type, task, **kwargs):
        self.calls.append({"task_type": task_type, **kwargs})
        return task(**kwargs)


def _backend(metas: dict, alloc_results: list) -> tuple[LocalDiskBackend, _Worker]:
    backend = object.__new__(LocalDiskBackend)
    backend.disk_lock = threading.Lock()
    backend._lifecycle_condition = threading.Condition()
    backend._close_started = False
    backend._active_prefetches = 0
    backend._prefetch_worker_context = threading.local()
    backend._active_sync_reads = 0
    backend._sync_read_threads = {}
    backend._sync_read_worker_context = threading.local()
    backend._disk_prefetch_slots = asyncio.Semaphore(128)
    backend.dict = metas
    backend.cache_policy = _Policy()
    backend.local_cpu_backend = _CPU(alloc_results)
    worker = _Worker(backend)
    backend.disk_worker = worker
    backend.read_file = lambda key, buffer, path: None
    backend._read_thread_pool = ThreadPoolExecutor(max_workers=4)
    return backend, worker


def _lock_is_free(lock: threading.Lock) -> bool:
    if not lock.acquire(blocking=False):
        return False
    lock.release()
    return True


def test_second_key_alloc_failure_reads_only_the_prefix() -> None:
    first, second = _key(1), _key(2)
    metas = {first: _meta("a"), second: _meta("b")}
    backend, worker = _backend(metas, [_Mem(), None])

    result = asyncio.run(backend.batched_get_non_blocking("lookup", [first, second]))

    assert len(result) == 1
    assert result[0].pins == 1
    assert len(worker.calls) == 1
    call = worker.calls[0]
    assert call["task_type"] == "prefetch"
    assert call["keys"] == [first]
    assert len(call["paths"]) == len(call["keys"]) == len(call["memory_objs"]) == 1
    assert metas[first].pin_count == 0
    assert metas[second].pin_count == 0
    assert _lock_is_free(backend.disk_lock)
    backend._read_thread_pool.shutdown(wait=True)


def test_first_key_alloc_failure_skips_disk_read() -> None:
    first, second = _key(1), _key(2)
    metas = {first: _meta("a"), second: _meta("b")}
    backend, worker = _backend(metas, [None])

    result = asyncio.run(backend.batched_get_non_blocking("lookup", [first, second]))

    assert result == []
    assert worker.calls == []
    assert metas[first].pin_count == 0
    assert metas[second].pin_count == 0
    assert _lock_is_free(backend.disk_lock)
    backend._read_thread_pool.shutdown(wait=True)


def test_async_load_reads_on_the_pool_and_keeps_order(patch_review_method) -> None:
    """Several chunks are read at once. A hole ends the returned prefix."""
    width = 4
    keys = [_key(i) for i in range(8)]
    metas = {key: _meta(f"p{i}") for i, key in enumerate(keys)}
    for meta in metas.values():
        meta.pin()
    current = {"n": 0, "max": 0}
    gate = threading.Barrier(width)
    lock = threading.Lock()

    def read_file(key, buffer, path):
        del key, buffer
        with lock:
            current["n"] += 1
            current["max"] = max(current["max"], current["n"])
        try:
            gate.wait(timeout=2)
        finally:
            with lock:
                current["n"] -= 1
        if path == "p3":
            raise OSError("read failed")

    mems = []
    released = []
    for _ in keys:
        memory_obj = _Mem()

        def _down(obj=memory_obj):
            released.append(obj)

        patch_review_method(memory_obj, "ref_count_down", _down, create=True)
        mems.append(memory_obj)
    backend, _worker = _backend(metas, [])
    backend.read_file = read_file
    try:
        result = backend.batched_async_load_bytes_from_disk(
            [metas[key].path for key in keys],
            keys,
            mems,
        )
    finally:
        backend._read_thread_pool.shutdown(wait=True)
    assert current["max"] >= width
    assert result == mems[:3]
    assert mems[3] in released
    assert all(obj in released for obj in mems[4:])
    assert all(meta.pin_count == 0 for meta in metas.values())


@pytest.mark.parametrize("missing_first", [False, True])
def test_missing_key_returns_prepared_prefix(missing_first) -> None:
    first, second = _key(1), _key(2)
    metas = {} if missing_first else {first: _meta("a")}
    memory = create_test_memory_obj()
    memory.ref_count_up()
    backend, worker = _backend(metas, [memory])
    try:
        result = asyncio.run(
            backend.batched_get_non_blocking("lookup", [first, second])
        )
        assert result == ([] if missing_first else [memory])
        assert len(worker.calls) == (0 if missing_first else 1)
        if not missing_first:
            assert metas[first].pin_count == 0
            assert memory.metadata.pin_count == 1
            memory.unpin()
            memory.ref_count_down()
        assert memory.get_ref_count() == (2 if missing_first else 1)
        assert _lock_is_free(backend.disk_lock)
    finally:
        backend._read_thread_pool.shutdown(wait=True)
        while memory.is_pinned:
            memory.unpin()
        while memory.get_ref_count():
            memory.ref_count_down()


@pytest.mark.parametrize("failure", ["allocate", "policy", "dtype", "shape"])
def test_preparation_failure_releases_owned_buffers_and_io_pins(failure):
    first, second = _key(1), _key(2)
    metas = {first: _meta("a"), second: _meta("b")}
    metas[first].pin()  # A separate lookup owner.
    memory = create_test_memory_obj()
    memory.ref_count_up()
    memory.pin()  # A separate holder's pin must survive rollback.
    backend, worker = _backend(metas, [memory])
    try:
        if failure == "allocate":
            original = backend.local_cpu_backend.allocate
            calls = 0

            def allocate(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("injected preparation failure")
                return original(*args, **kwargs)

            backend.local_cpu_backend.allocate = allocate
        elif failure == "policy":

            def fail_policy(*_args):
                raise RuntimeError("injected preparation failure")

            backend.cache_policy.update_on_hit = fail_policy
        else:
            setattr(metas[second], failure, None)
        error = ValueError if failure in ("dtype", "shape") else RuntimeError
        message = (
            "Disk metadata lacks"
            if error is ValueError
            else "injected preparation failure"
        )
        with pytest.raises(error, match=message):
            asyncio.run(backend.batched_get_non_blocking("lookup", [first, second]))
        assert worker.calls == []
        assert memory.get_ref_count() == 1 and memory.metadata.pin_count == 1
        assert metas[first].pin_count == 1
        assert _lock_is_free(backend.disk_lock)
    finally:
        backend._read_thread_pool.shutdown(wait=True)
        metas[first].unpin()
        while memory.is_pinned:
            memory.unpin()
        while memory.get_ref_count():
            memory.ref_count_down()


@pytest.mark.parametrize("failure", ["read", "replace", "remove"])
def test_discarded_disk_buffers_release_only_their_own_pins(failure):
    keys = [_key(i) for i in range(3)]
    metas = {key: _meta(str(i)) for i, key in enumerate(keys)}
    memories = [create_test_memory_obj() for _ in keys]
    for memory in memories:
        memory.pin()
        memory.ref_count_up()
    old_meta = metas[keys[1]]
    old_meta.pin()  # Another holder's pin.
    replacement = _meta("replacement")
    backend, _ = _backend(metas, memories)

    def read(key, _buffer, _path):
        if key == keys[1]:
            if failure == "read":
                raise OSError("injected read failure")
            with backend.disk_lock:
                if failure == "remove":
                    del backend.dict[key]
                else:
                    backend.dict[key] = replacement

    backend.read_file = read
    try:
        result = asyncio.run(backend.batched_get_non_blocking("lookup", keys))
        assert result == [memories[0]]
        assert memories[0].get_ref_count() == 2
        assert memories[0].metadata.pin_count == 2
        for memory in memories[1:]:
            assert memory.get_ref_count() == 1
            assert memory.metadata.pin_count == 1
        assert old_meta.pin_count == 1
        assert replacement.pin_count == 0
        assert metas[keys[0]].pin_count == 0
        assert metas[keys[2]].pin_count == 0
    finally:
        backend._read_thread_pool.shutdown(wait=True)
        old_meta.unpin()
        for memory in memories:
            while memory.is_pinned:
                memory.unpin()
            while memory.get_ref_count():
                memory.ref_count_down()


@pytest.mark.parametrize("mode", ["single", "batch", "async"])
@pytest.mark.parametrize("file_state", ["complete", "short", "missing"])
def test_real_disk_reads_do_not_return_incomplete_buffers(tmp_path, mode, file_state):
    key = _key(101)
    path = tmp_path / "chunk"
    memory = create_test_memory_obj()
    memory.ref_count_up()
    memory.pin()  # Independent holder.
    size = len(memory.byte_array)
    if file_state != "missing":
        path.write_bytes(bytes([42]) * (size if file_state == "complete" else size - 1))
    meta = _meta(str(path))
    backend, _ = _backend({key: meta}, [memory])
    backend.os_disk_bs = 4096
    backend.use_odirect = False
    backend.read_file = LocalDiskBackend.read_file.__get__(backend)
    try:
        if mode == "single":
            result = backend.get_blocking(key)
        elif mode == "batch":
            result = backend._load_chunk_into_memory(key, str(path), memory)
        else:
            results = asyncio.run(backend.batched_get_non_blocking("lookup", [key]))
            result = results[0] if results else None
        if file_state == "complete":
            assert result is memory
            assert bytes(memory.byte_array) == bytes([42]) * size
            assert memory.get_ref_count() == 2
            assert memory.metadata.pin_count == (2 if mode == "async" else 1)
        else:
            assert result is None
            assert memory.get_ref_count() == 1
            assert memory.metadata.pin_count == 1
            assert backend.dict[key] is meta
        assert meta.pin_count == 0
    finally:
        backend._read_thread_pool.shutdown(wait=True)
        while memory.is_pinned:
            memory.unpin()
        while memory.get_ref_count():
            memory.ref_count_down()
