# SPDX-License-Identifier: Apache-2.0
# Standard
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock
import asyncio
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.storage_backend.local_disk_backend import LocalDiskBackend
from lmcache.v1.distributed.utils import DiskCacheMetadata
from lmcache.v1.memory_management import MemoryFormat
from tests.inprocess.utils import create_test_memory_obj


def _key(index):
    return CacheEngineKey("model", 1, 0, index, torch.float16)


def _meta(path):
    return DiskCacheMetadata(
        path=path,
        size=1,
        shape=torch.Size([1]),
        dtype=torch.uint8,
        fmt=MemoryFormat.BINARY,
    )


def _backend(metas, allocations):
    backend = LocalDiskBackend.__new__(LocalDiskBackend)
    backend.disk_lock = threading.Lock()
    backend._lifecycle_condition = threading.Condition()
    backend._close_started = False
    backend._active_prefetches = 0
    backend._active_sync_reads = 0
    backend._sync_read_threads = {}
    backend._sync_read_worker_context = threading.local()
    backend._prefetch_worker_context = threading.local()
    backend._disk_prefetch_slots = asyncio.Semaphore(128)
    backend.dict = metas
    backend.cache_policy = MagicMock()
    backend.keys_in_request = []
    backend.local_cpu_backend = SimpleNamespace(
        allocate=MagicMock(side_effect=allocations)
    )
    backend.read_file = MagicMock()

    class InlineExecutor:
        def submit(self, fn, *args):
            future = Future()
            try:
                future.set_result(fn(*args))
            except BaseException as exc:
                future.set_exception(exc)
            return future

    backend._read_thread_pool = InlineExecutor()

    async def submit(_kind, fn, **kwargs):
        return fn(**kwargs)

    backend.disk_worker = SimpleNamespace(submit_task=MagicMock(side_effect=submit))
    return backend


@pytest.mark.parametrize(
    "failure", ["missing_first", "missing_second", "alloc_first", "alloc_second"]
)
def test_disk_prefetch_returns_only_read_prefix_and_releases_lock(failure):
    first, second = _key(1), _key(2)
    meta = _meta("first")
    meta.pin()  # Independent holder.
    metas = {} if failure == "missing_first" else {first: meta}
    if failure.startswith("alloc"):
        metas[second] = _meta("second")
    memory = create_test_memory_obj()
    memory.pin()
    memory.ref_count_up()
    allocations = [None] if failure == "alloc_first" else [memory, None]
    backend = _backend(metas, allocations)
    try:
        result = asyncio.run(backend.batched_get_non_blocking("r", [first, second]))
        has_prefix = failure in ("missing_second", "alloc_second")
        assert result == ([memory] if has_prefix else [])
        assert backend.disk_lock.acquire(blocking=False)
        backend.disk_lock.release()
        if has_prefix:
            assert backend.disk_worker.submit_task.call_args.kwargs["keys"] == [first]
            backend.read_file.assert_called_once()
            assert memory.metadata.pin_count == 2 and memory.get_ref_count() == 2
            memory.unpin()
            memory.ref_count_down()
        else:
            backend.disk_worker.submit_task.assert_not_called()
            backend.read_file.assert_not_called()
        assert meta.pin_count == 1
    finally:
        meta.unpin()
        while memory.is_pinned:
            memory.unpin()
        while memory.get_ref_count():
            memory.ref_count_down()


def test_preparation_exception_rolls_back_prior_pins_and_reference():
    key = _key(1)
    meta = _meta("first")
    meta.pin()
    memory = create_test_memory_obj()
    memory.pin()
    memory.ref_count_up()
    backend = _backend({key: meta}, [memory])
    backend.cache_policy.update_on_hit.side_effect = RuntimeError("injected")
    try:
        with pytest.raises(RuntimeError, match="injected"):
            asyncio.run(backend.batched_get_non_blocking("r", [key]))
        assert memory.metadata.pin_count == 1 and memory.get_ref_count() == 1
        assert meta.pin_count == 1
        assert backend.disk_lock.acquire(blocking=False)
        backend.disk_lock.release()
        backend.disk_worker.submit_task.assert_not_called()
    finally:
        meta.unpin()
        while memory.is_pinned:
            memory.unpin()
        while memory.get_ref_count():
            memory.ref_count_down()


@pytest.mark.parametrize("failure_index", [0, 1])
@pytest.mark.parametrize("failure", ["missing", "short", "replace"])
def test_read_failure_returns_only_complete_prefix(tmp_path, failure_index, failure):
    keys = [_key(i) for i in range(3)]
    objects = [create_test_memory_obj() for _ in keys]
    paths = [tmp_path / f"chunk-{i}" for i in range(3)]
    metas = {key: _meta(str(path)) for key, path in zip(keys, paths, strict=True)}
    for i, (key, obj, path) in enumerate(zip(keys, objects, paths, strict=True)):
        obj.pin()
        obj.ref_count_up()
        metas[key].pin()  # An independent holder.
        size = len(obj.byte_array)
        if i != failure_index or failure != "missing":
            path.write_bytes(
                bytes([i + 1])
                * (size - 1 if i == failure_index and failure == "short" else size)
            )
    backend = _backend(metas.copy(), objects)
    backend.os_disk_bs = 4096
    backend.use_odirect = False
    real_read = LocalDiskBackend.read_file.__get__(backend)
    replacement = _meta(str(paths[failure_index]))

    def read(key, buffer, path):
        real_read(key, buffer, path)
        if failure == "replace" and key == keys[failure_index]:
            with backend.disk_lock:
                backend.dict[key] = replacement

    backend.read_file = read
    try:
        result = asyncio.run(backend.batched_get_non_blocking("r", keys))
        assert result == objects[:failure_index]
        for index, obj in enumerate(objects):
            assert obj.get_ref_count() == (2 if index < failure_index else 1)
            assert obj.metadata.pin_count == (2 if index < failure_index else 1)
        assert all(meta.pin_count == 1 for meta in metas.values())
        assert replacement.pin_count == 0
    finally:
        for meta in metas.values():
            meta.unpin()
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("failure", ["missing", "short"])
def test_sync_disk_read_failure_releases_allocated_reference(tmp_path, failure):
    key = _key(9)
    obj = create_test_memory_obj()
    obj.ref_count_up()
    path = tmp_path / "chunk"
    if failure == "short":
        path.write_bytes(bytes(len(obj.byte_array) - 1))
    meta = _meta(str(path))
    backend = _backend({key: meta}, [obj])
    backend.os_disk_bs = 4096
    backend.use_odirect = False
    backend.read_file = LocalDiskBackend.read_file.__get__(backend)
    try:
        assert backend.get_blocking(key) is None
        assert obj.get_ref_count() == 1
        assert backend.dict[key] is meta
    finally:
        while obj.get_ref_count():
            obj.ref_count_down()


@pytest.mark.parametrize("failure_index", [0, 1])
def test_worker_base_exception_reclaims_all_undelivered_buffers(failure_index):
    class WorkerAbort(BaseException):
        pass

    keys = [_key(i + 1000) for i in range(3)]
    objects = [create_test_memory_obj() for _ in keys]
    metas = {key: _meta(str(i)) for i, key in enumerate(keys)}
    for key, obj in zip(keys, objects, strict=True):
        obj.pin()
        obj.pin()
        obj.ref_count_up()
        metas[key].pin()
        metas[key].pin()
    backend = _backend(metas, objects)

    def read(key, _buffer, _path):
        if key == keys[failure_index]:
            raise WorkerAbort("injected")

    backend.read_file = read
    try:
        with pytest.raises(RuntimeError, match="worker terminated") as error:
            backend.batched_async_load_bytes_from_disk(
                [str(i) for i in range(3)],
                keys,
                objects,
                pinned_metas=[metas[key] for key in keys],
            )
        assert isinstance(error.value.__cause__, WorkerAbort)
        assert [metas[key].pin_count for key in keys] == [1, 1, 1]
        assert [obj.metadata.pin_count for obj in objects] == [1, 1, 1]
        assert [obj.get_ref_count() for obj in objects] == [1, 1, 1]
    finally:
        for meta in metas.values():
            while meta.pin_count:
                meta.unpin()
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_cleanup_failure_does_not_block_later_objects(monkeypatch, caplog):
    keys = [_key(i + 1100) for i in range(3)]
    objects = [create_test_memory_obj() for _ in keys]
    metas = {key: _meta(str(i)) for i, key in enumerate(keys)}
    for key, obj in zip(keys, objects, strict=True):
        obj.pin()
        obj.pin()
        obj.ref_count_up()
        metas[key].pin()
        metas[key].pin()
    backend = _backend(metas, objects)
    backend.read_file.side_effect = OSError("injected read failure")
    original = objects[0].unpin
    monkeypatch.setattr(objects[0], "unpin", MagicMock(side_effect=RuntimeError("pin")))
    try:
        assert (
            backend.batched_async_load_bytes_from_disk(
                [str(i) for i in range(3)],
                keys,
                objects,
                pinned_metas=[metas[key] for key in keys],
            )
            == []
        )
        assert "Failed to release prefetch pin" in caplog.text
        assert objects[0].get_ref_count() == 2
        assert [obj.get_ref_count() for obj in objects[1:]] == [1, 1]
        assert [obj.metadata.pin_count for obj in objects[1:]] == [1, 1]
        assert [metas[key].pin_count for key in keys] == [1, 1, 1]
    finally:
        monkeypatch.setattr(objects[0], "unpin", original)
        assert backend._rollback_release_queue.retry()
        for meta in metas.values():
            while meta.pin_count:
                meta.unpin()
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("scenario", ["read", "tail", "submit"])
@pytest.mark.parametrize("failure", ["disk_pin", "buffer_pin", "reference"])
def test_disk_prefetch_failed_release_is_retried(
    scenario, failure, patch_review_method
):
    keys = [_key(2000), _key(2001)]
    objects = [create_test_memory_obj() for _ in keys]
    metas = [_meta(str(i)) for i in range(2)]
    for obj, meta in zip(objects, metas, strict=True):
        obj.pin()  # Independent pin and reference.
        obj.pin()  # Prefetch pin and reference.
        obj.ref_count_up()
        meta.pin()
        meta.pin()
    backend = _backend(dict(zip(keys, metas, strict=True)), [])
    target = 0 if scenario in ("read", "submit") else 1
    original_meta_unpin = type(metas[0]).unpin
    original_obj_unpin = type(objects[0]).unpin
    original_down = type(objects[0]).ref_count_down
    enabled = {"value": True}

    def meta_unpin(meta):
        if meta is metas[target] and enabled["value"] and failure == "disk_pin":
            raise RuntimeError("disk pin")
        return original_meta_unpin(meta)

    def obj_unpin(obj):
        if obj is objects[target] and enabled["value"] and failure == "buffer_pin":
            raise RuntimeError("buffer pin")
        return original_obj_unpin(obj)

    def down(obj):
        if obj is objects[target] and enabled["value"] and failure == "reference":
            raise RuntimeError("reference")
        return original_down(obj)

    def read(key, _buffer, _path):
        if scenario == "read" or (scenario == "tail" and key == keys[0]):
            raise OSError("read failed")

    patch_review_method(type(metas[0]), "unpin", meta_unpin)
    patch_review_method(type(objects[0]), "unpin", obj_unpin)
    patch_review_method(type(objects[0]), "ref_count_down", down)
    backend.read_file = read
    if scenario == "submit":
        backend._read_thread_pool.submit = MagicMock(side_effect=RuntimeError("submit"))
    try:
        if scenario == "submit":
            with pytest.raises(RuntimeError, match="worker terminated"):
                backend.batched_async_load_bytes_from_disk(
                    ["0", "1"], keys, objects, pinned_metas=metas
                )
        else:
            assert (
                backend.batched_async_load_bytes_from_disk(
                    ["0", "1"], keys, objects, pinned_metas=metas
                )
                == []
            )
        queue = backend._rollback_release_queue
        assert queue.pending_count() >= 1
        enabled["value"] = False
        assert queue.retry()
        assert [meta.pin_count for meta in metas] == [1, 1]
        assert [obj.metadata.pin_count for obj in objects] == [1, 1]
        assert [obj.get_ref_count() for obj in objects] == [1, 1]
    finally:
        enabled["value"] = False
        for meta in metas:
            while meta.pin_count:
                meta.unpin()
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("scenario", ["preparation", "submit"])
@pytest.mark.parametrize("failure", ["disk_pin", "buffer_pin", "reference"])
def test_disk_preparation_release_failure_is_retried(
    scenario, failure, patch_review_method
):
    key, meta = _key(3000), _meta("path")
    meta.pin()
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    backend = _backend({key: meta}, [obj])
    if scenario == "preparation":
        backend.cache_policy.update_on_hit.side_effect = RuntimeError("preparation")
    else:

        async def fail(*_args, **_kwargs):
            raise RuntimeError("submit")

        backend.disk_worker.submit_task.side_effect = fail
    old_meta, old_unpin, old_down = (
        type(meta).unpin,
        type(obj).unpin,
        type(obj).ref_count_down,
    )
    enabled = {"value": True}

    def meta_unpin(value):
        if enabled["value"] and failure == "disk_pin":
            raise RuntimeError("disk pin")
        return old_meta(value)

    def obj_unpin(value):
        if enabled["value"] and failure == "buffer_pin":
            raise RuntimeError("buffer pin")
        return old_unpin(value)

    def down(value):
        if enabled["value"] and failure == "reference":
            raise RuntimeError("reference")
        return old_down(value)

    patch_review_method(type(meta), "unpin", meta_unpin)
    patch_review_method(type(obj), "unpin", obj_unpin)
    patch_review_method(type(obj), "ref_count_down", down)
    try:
        with pytest.raises(RuntimeError, match=scenario):
            asyncio.run(backend.batched_get_non_blocking("r", [key]))
        queue = backend._rollback_release_queue
        if failure == "buffer_pin" and scenario == "preparation":
            assert queue.pending_count() == 0  # This buffer was never pinned.
        else:
            assert queue.pending_count() == 1
        if failure == "buffer_pin" and scenario == "submit":
            assert obj.get_ref_count() == 2
        enabled["value"] = False
        assert queue.retry()
        assert meta.pin_count == 1
        assert obj.metadata.pin_count == 1 and obj.get_ref_count() == 1
    finally:
        enabled["value"] = False
        while meta.pin_count:
            meta.unpin()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()
