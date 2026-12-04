# SPDX-License-Identifier: Apache-2.0
# Standard
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, PropertyMock, patch
import asyncio
import errno
import mmap
import os
import tempfile
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.storage_backend.cache_policy import get_cache_policy
from lmcache.inprocess.v1.storage_backend.local_disk_backend import (
    LocalDiskBackend,
    LocalDiskWorker,
)
from lmcache.v1.memory_management import MemoryObj


def _create_key(key_id: int) -> CacheEngineKey:
    return CacheEngineKey(
        model_name="test_model",
        world_size=1,
        worker_id=0,
        chunk_hash=hash(key_id),
        dtype=torch.bfloat16,
    )


def _create_worker(patch_review_method) -> LocalDiskWorker:
    worker = object.__new__(LocalDiskWorker)
    worker._put_thread = threading.local()
    worker.check_close_context = MagicMock()
    worker.put_lock = threading.Lock()
    worker.put_tasks = set()
    worker.submit_task = MagicMock(  # type: ignore[method-assign]
        return_value=object()
    )
    patch_review_method(worker, "submit_put", MagicMock())
    return worker


def _create_backend(
    patch_review_method,
    *,
    current_cache_size: int,
    max_cache_size: int,
    entries: dict[CacheEngineKey, SimpleNamespace],
) -> LocalDiskBackend:
    backend = object.__new__(LocalDiskBackend)
    backend._lifecycle_condition = threading.Condition()
    backend._active_put_submissions = 0
    backend._put_submission_threads = {}
    backend._close_started = False
    backend._closing = False
    backend._closed = False
    backend.disk_worker = _create_worker(
        patch_review_method,
    )
    backend.current_cache_size = current_cache_size
    backend.max_cache_size = max_cache_size
    backend.dict = entries
    backend.disk_lock = threading.Lock()
    backend.cache_policy = MagicMock()
    backend.batched_remove = MagicMock()  # type: ignore[method-assign]
    backend.loop = MagicMock()
    return backend


def _create_memory_obj(size: int) -> MemoryObj:
    memory_obj = MagicMock(spec=MemoryObj)
    memory_obj.tensor = torch.empty(1, dtype=torch.uint8)
    memory_obj.get_physical_size.return_value = size
    return memory_obj


def _metadata(size: int, *, can_evict: bool) -> SimpleNamespace:
    return SimpleNamespace(size=size, can_evict=can_evict)


def test_try_insert_put_task_is_atomic(patch_review_method) -> None:
    worker = _create_worker(
        patch_review_method,
    )
    key = _create_key(1)
    num_threads = 8
    barrier = threading.Barrier(num_threads)
    results = [False] * num_threads

    def register(index: int) -> None:
        barrier.wait()
        results[index] = worker.try_insert_put_task(key)

    threads = [
        threading.Thread(target=register, args=(index,)) for index in range(num_threads)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results.count(True) == 1
    assert worker.put_tasks == {key}


def test_submit_failure_releases_reservation_and_reference(patch_review_method) -> None:
    key = _create_key(12)
    backend = _create_backend(
        patch_review_method, current_cache_size=7, max_cache_size=100, entries={}
    )
    backend.cache_policy = get_cache_policy("LFU")
    memory_obj = _create_memory_obj(10)
    cast(MagicMock, backend.disk_worker.submit_put).side_effect = RuntimeError(
        "injected submit failure"
    )

    backend.submit_put_task(key, memory_obj)

    assert backend.current_cache_size == 7
    assert key not in backend.disk_worker.put_tasks
    assert key not in backend.dict
    assert key not in backend.cache_policy.key_to_freq
    assert not backend.cache_policy.freq_to_keys
    cast(MagicMock, memory_obj.ref_count_up).assert_called_once_with()
    cast(MagicMock, memory_obj.ref_count_down).assert_called_once_with()


def test_ref_acquisition_failure_rolls_back_and_allows_retry(
    patch_review_method,
) -> None:
    key = _create_key(13)
    backend = _create_backend(
        patch_review_method, current_cache_size=7, max_cache_size=100, entries={}
    )
    backend.cache_policy = get_cache_policy("LFU")
    memory_obj = _create_memory_obj(10)
    cast(MagicMock, memory_obj.ref_count_up).side_effect = RuntimeError("ref failed")

    backend.submit_put_task(key, memory_obj)

    assert backend.current_cache_size == 7
    assert key not in backend.disk_worker.put_tasks
    assert key not in backend.cache_policy.key_to_freq
    cast(MagicMock, memory_obj.ref_count_down).assert_not_called()
    cast(MagicMock, backend.disk_worker.submit_put).assert_not_called()
    cast(MagicMock, memory_obj.ref_count_up).side_effect = None
    backend.submit_put_task(key, memory_obj)
    assert backend.current_cache_size == 17
    assert key in backend.disk_worker.put_tasks
    cast(MagicMock, backend.disk_worker.submit_put).assert_called_once()


def test_rejected_put_can_be_retried_after_capacity_is_released(
    patch_review_method,
) -> None:
    blocker = _create_key(1)
    key = _create_key(2)
    backend = _create_backend(
        patch_review_method,
        current_cache_size=100,
        max_cache_size=100,
        entries={blocker: _metadata(100, can_evict=False)},
    )
    memory_obj = _create_memory_obj(10)

    with patch(
        "lmcache.inprocess.v1.storage_backend.local_disk_backend.asyncio.run_coroutine_threadsafe"
    ) as schedule:
        backend.submit_put_task(key, memory_obj)

    assert key not in backend.disk_worker.put_tasks
    assert backend.current_cache_size == 100
    cast(MagicMock, backend.cache_policy.get_evict_candidates).assert_not_called()
    cast(MagicMock, backend.batched_remove).assert_not_called()
    cast(MagicMock, memory_obj.ref_count_up).assert_not_called()
    schedule.assert_not_called()
    cast(MagicMock, backend.disk_worker.submit_put).assert_not_called()

    backend.current_cache_size = 0
    backend.dict.clear()
    with patch(
        "lmcache.inprocess.v1.storage_backend.local_disk_backend.asyncio.run_coroutine_threadsafe"
    ) as schedule:
        backend.submit_put_task(key, memory_obj)

    assert key in backend.disk_worker.put_tasks
    cast(MagicMock, backend.cache_policy.update_on_put).assert_called_once_with(key)
    cast(MagicMock, memory_obj.ref_count_up).assert_called_once_with()
    schedule.assert_not_called()
    cast(MagicMock, backend.disk_worker.submit_put).assert_called_once()


def test_insufficient_evictable_capacity_does_not_remove_resident_keys(
    patch_review_method,
) -> None:
    evictable = _create_key(1)
    pinned = _create_key(2)
    key = _create_key(3)
    entries = {
        evictable: _metadata(20, can_evict=True),
        pinned: _metadata(80, can_evict=False),
    }
    original_entries = entries.copy()
    backend = _create_backend(
        patch_review_method,
        current_cache_size=100,
        max_cache_size=100,
        entries=entries,
    )
    memory_obj = _create_memory_obj(60)

    with patch(
        "lmcache.inprocess.v1.storage_backend.local_disk_backend.asyncio.run_coroutine_threadsafe"
    ) as schedule:
        backend.submit_put_task(key, memory_obj)

    assert backend.dict == original_entries
    assert backend.current_cache_size == 100
    assert key not in backend.disk_worker.put_tasks
    cast(MagicMock, backend.cache_policy.get_evict_candidates).assert_not_called()
    cast(MagicMock, backend.batched_remove).assert_not_called()
    cast(MagicMock, backend.cache_policy.update_on_put).assert_not_called()
    cast(MagicMock, memory_obj.ref_count_up).assert_not_called()
    schedule.assert_not_called()
    cast(MagicMock, backend.disk_worker.submit_put).assert_not_called()


def test_oversized_put_fails_before_registering_or_evicting(
    patch_review_method,
) -> None:
    resident = _create_key(1)
    key = _create_key(2)
    entries = {resident: _metadata(80, can_evict=True)}
    original_entries = entries.copy()
    backend = _create_backend(
        patch_review_method,
        current_cache_size=80,
        max_cache_size=100,
        entries=entries,
    )
    memory_obj = _create_memory_obj(120)

    with patch(
        "lmcache.inprocess.v1.storage_backend.local_disk_backend.asyncio.run_coroutine_threadsafe"
    ) as schedule:
        backend.submit_put_task(key, memory_obj)

    assert backend.dict == original_entries
    assert backend.current_cache_size == 80
    assert backend.disk_worker.put_tasks == set()
    cast(MagicMock, backend.cache_policy.get_evict_candidates).assert_not_called()
    cast(MagicMock, backend.batched_remove).assert_not_called()
    cast(MagicMock, backend.cache_policy.update_on_put).assert_not_called()
    cast(MagicMock, memory_obj.ref_count_up).assert_not_called()
    schedule.assert_not_called()
    cast(MagicMock, backend.disk_worker.submit_put).assert_not_called()


def test_put_completion_handoff_does_not_reregister_resident_key(
    patch_review_method,
) -> None:
    key = _create_key(4)
    entries: dict[CacheEngineKey, SimpleNamespace] = {}
    backend = _create_backend(
        patch_review_method,
        current_cache_size=10,
        max_cache_size=100,
        entries=entries,
    )
    backend.disk_worker.put_tasks = {key}
    memory_obj = _create_memory_obj(10)
    resident_metadata = _metadata(10, can_evict=True)

    def complete_first_put() -> int:
        with backend.disk_lock:
            entries[key] = resident_metadata
        backend.disk_worker.remove_put_task(key)
        return 10

    cast(MagicMock, memory_obj.get_physical_size).side_effect = complete_first_put

    with patch.object(
        backend.disk_worker,
        "try_insert_put_task",
        side_effect=AssertionError("resident key was re-registered"),
    ):
        with patch(
            "lmcache.inprocess.v1.storage_backend.local_disk_backend.asyncio.run_coroutine_threadsafe"
        ) as schedule:
            result = backend.submit_put_task(key, memory_obj)

    assert result is None
    assert backend.dict[key] is resident_metadata
    assert backend.current_cache_size == 10
    assert backend.disk_worker.put_tasks == set()
    cast(MagicMock, backend.cache_policy.update_on_hit).assert_called_once_with(
        key, backend.dict
    )
    cast(MagicMock, backend.disk_worker.submit_put).assert_not_called()
    cast(MagicMock, backend.cache_policy.update_on_put).assert_not_called()
    cast(MagicMock, memory_obj.ref_count_up).assert_not_called()
    schedule.assert_not_called()


def _save_memory_obj(size: int) -> MagicMock:
    memory_obj = MagicMock()
    memory_obj.tensor = torch.empty(1, dtype=torch.uint8)
    memory_obj.byte_array = bytes(size)
    memory_obj.get_physical_size.return_value = size
    memory_obj.metadata.shape = torch.Size([1])
    memory_obj.metadata.dtype = torch.uint8
    memory_obj.metadata.fmt = None
    memory_obj.metadata.cached_positions = None
    return memory_obj


def _save_backend(worker: LocalDiskWorker) -> LocalDiskBackend:
    backend = object.__new__(LocalDiskBackend)
    backend._lifecycle_condition = threading.Condition()
    backend._active_put_submissions = 0
    backend._put_submission_threads = {}
    backend._close_started = False
    backend._closing = False
    backend._closed = False
    backend.disk_worker = worker
    backend.disk_lock = threading.Lock()
    backend.dict = {}
    backend._test_tempdir = tempfile.TemporaryDirectory()
    backend.path = backend._test_tempdir.name
    backend.usage = 0
    backend.current_cache_size = 0
    backend.stats_monitor = MagicMock()
    backend.batched_msg_sender = None
    backend.cache_policy = MagicMock()
    return backend


def _wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


@pytest.mark.parametrize("failure", ["buffer", "path", "monitor"])
def test_put_preparation_failure_releases_reservation(
    patch_review_method, failure: str
) -> None:
    worker = _create_worker(
        patch_review_method,
    )
    backend = _save_backend(worker)
    backend.current_cache_size = 10
    backend.usage = 4
    key = _create_key(98)
    worker.put_tasks.add(key)
    memory_obj = _save_memory_obj(10)
    if failure == "buffer":
        type(memory_obj).byte_array = PropertyMock(side_effect=RuntimeError("buffer"))
    elif failure == "monitor":
        backend.stats_monitor.update_local_storage_usage.side_effect = RuntimeError(
            "monitor"
        )
    with patch.object(
        backend,
        "_key_to_path",
        side_effect=RuntimeError("path") if failure == "path" else None,
        return_value="/tmp/disk-put-test/fake",
    ):
        with patch.object(backend, "write_file") as write_file:
            backend.async_save_bytes_to_disk(key, memory_obj)

    assert backend.current_cache_size == 0
    assert backend.usage == 4
    assert key not in worker.put_tasks
    backend.cache_policy.update_on_force_evict.assert_called_once_with(key)
    memory_obj.ref_count_down.assert_called_once_with()
    write_file.assert_not_called()


def test_admit_notification_failure_keeps_completed_put(
    patch_review_method, caplog
) -> None:
    worker = _create_worker(
        patch_review_method,
    )
    backend = _save_backend(worker)
    backend.current_cache_size = 10
    backend.batched_msg_sender = MagicMock()
    backend.batched_msg_sender.add_kv_op.side_effect = RuntimeError("disconnected")
    key = _create_key(99)
    worker.put_tasks.add(key)
    memory_obj = _save_memory_obj(10)
    callback = MagicMock()
    with patch.object(backend, "write_file"):
        backend.async_save_bytes_to_disk(key, memory_obj, callback)

    assert backend.contains(key)
    assert backend.usage == 10
    assert backend.current_cache_size == 10
    assert key not in worker.put_tasks
    memory_obj.ref_count_down.assert_called_once_with()
    callback.assert_called_once_with(key)
    assert "disconnected" in caplog.text


def test_thread_pool_puts_write_real_files(tmp_path) -> None:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    worker = LocalDiskWorker(loop, max_workers=4)
    backend = _save_backend(worker)
    backend.path = str(tmp_path)
    backend.max_cache_size = 4 * 4096
    backend.os_disk_bs = 4096
    backend.use_odirect = False
    keys = [_create_key(i + 100) for i in range(4)]
    objs = [_save_memory_obj(4096) for _ in keys]
    contents = [bytes([i + 1]) * 4096 for i in range(4)]
    for obj, content in zip(objs, contents, strict=True):
        obj.byte_array = content
    try:
        for key, obj in zip(keys, objs, strict=True):
            backend.submit_put_task(key, obj)
        _wait_until(lambda: not worker.put_tasks)
    finally:
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()
    for key, obj, content in zip(keys, objs, contents, strict=True):
        assert backend.contains(key)
        assert Path(backend._key_to_path(key)).read_bytes() == content
        obj.ref_count_up.assert_called_once_with()
        obj.ref_count_down.assert_called_once_with()
    assert backend.current_cache_size == 4 * 4096
    assert backend.usage == 4 * 4096


def test_direct_disk_put_stages_and_publishes_real_file(tmp_path) -> None:
    if not hasattr(os, "O_DIRECT"):
        pytest.skip("O_DIRECT is unavailable")
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend.path = str(tmp_path)
    backend.os_disk_bs = os.statvfs(tmp_path).f_bsize
    backend.use_odirect = True
    size = backend.os_disk_bs
    backend.max_cache_size = size
    data = bytes((index % 251 for index in range(size)))
    mapping = mmap.mmap(-1, size)
    view = memoryview(mapping)
    view[:] = data
    obj = _save_memory_obj(size)
    obj.byte_array = view
    key = _create_key(512)
    callback = threading.Event()
    probe = tmp_path / "direct-probe"
    try:
        try:
            backend.write_file(view, str(probe))
        except OSError as exc:
            if exc.errno in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOTSUP):
                pytest.skip(f"O_DIRECT unavailable on test filesystem: {exc}")
            raise
        probe.unlink()
        backend.submit_put_task(key, obj, on_complete_callback=lambda _: callback.set())
        assert callback.wait(5)
        _wait_until(lambda: not worker.put_tasks)
        final = Path(backend._key_to_path(key))
        assert final.read_bytes() == data
        assert list(tmp_path.iterdir()) == [final]
        assert backend.contains(key)
        assert backend.current_cache_size == size and backend.usage == size
        obj.ref_count_up.assert_called_once()
        obj.ref_count_down.assert_called_once()
    finally:
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(5)
        loop.close()
        view.release()
        mapping.close()


@pytest.mark.parametrize("raise_write", [False, True])
def test_direct_disk_short_write_closes_descriptor(tmp_path, monkeypatch, raise_write):
    backend = object.__new__(LocalDiskBackend)
    backend.os_disk_bs = 4096
    backend.use_odirect = True
    opened = []
    original_open = os.open

    def capture_open(path, flags, mode=0o777):
        fd = original_open(path, flags & ~os.O_DIRECT, mode)
        opened.append(fd)
        return fd

    def failing_write(_fd, _buffer):
        if raise_write:
            raise OSError("injected write failure")
        return 2048

    monkeypatch.setattr(os, "open", capture_open)
    monkeypatch.setattr(os, "write", failing_write)
    with pytest.raises(OSError):
        backend.write_file(bytes(4096), str(tmp_path / "direct"))
    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])


def test_direct_disk_write_reads_back_on_supported_filesystem(tmp_path):
    if not hasattr(os, "O_DIRECT"):
        pytest.skip("O_DIRECT is unavailable")
    backend = object.__new__(LocalDiskBackend)
    backend.os_disk_bs = os.statvfs(tmp_path).f_bsize
    backend.use_odirect = True
    size = backend.os_disk_bs
    data = bytes((index % 251 for index in range(size)))
    mapping = mmap.mmap(-1, size)
    view = memoryview(mapping)
    view[:] = data
    path = tmp_path / "direct"
    try:
        try:
            backend.write_file(view, str(path))
        except OSError as exc:
            if exc.errno in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOTSUP):
                pytest.skip(f"O_DIRECT unavailable on test filesystem: {exc}")
            raise
        assert path.read_bytes() == data
    finally:
        view.release()
        mapping.close()


def test_put_failure_before_open_preserves_preexisting_file(
    patch_review_method, tmp_path
) -> None:
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend.path = str(tmp_path)
    backend.max_cache_size = 4096
    key = _create_key(508)
    path = Path(backend._key_to_path(key))
    path.write_bytes(b"preexisting")
    obj = _save_memory_obj(4096)

    def fail_before_open(_buffer, _path):
        raise OSError("injected failure before file open")

    patch_review_method(backend, "write_file", fail_before_open)
    try:
        backend.submit_put_task(key, obj)
        _wait_until(lambda: not worker.put_tasks)
        assert path.read_bytes() == b"preexisting"
        assert key not in backend.dict
        assert backend.current_cache_size == 0 and backend.usage == 0
        obj.ref_count_down.assert_called_once()
    finally:
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(5)
        loop.close()


@pytest.mark.parametrize("appears_during_write", [False, True])
def test_disk_put_does_not_overwrite_existing_destination(
    patch_review_method, tmp_path, appears_during_write
):
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend.path = str(tmp_path)
    backend.max_cache_size = 4096
    key = _create_key(509)
    final_path = Path(backend._key_to_path(key))
    if not appears_during_write:
        final_path.write_bytes(b"existing")
    obj = _save_memory_obj(4096)

    def write_file(buffer, path):
        Path(path).write_bytes(buffer)
        if appears_during_write:
            final_path.write_bytes(b"existing")

    patch_review_method(backend, "write_file", write_file)
    try:
        backend.submit_put_task(key, obj)
        _wait_until(lambda: not worker.put_tasks)
        assert final_path.read_bytes() == b"existing"
        assert key not in backend.dict
        assert backend.current_cache_size == 0 and backend.usage == 0
        assert list(tmp_path.iterdir()) == [final_path]
        obj.ref_count_down.assert_called_once()
    finally:
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(5)
        loop.close()


def test_unsupported_hardlink_rolls_back_without_publishing(
    patch_review_method, tmp_path, monkeypatch
):
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend.path = str(tmp_path)
    backend.max_cache_size = 4096
    key = _create_key(511)
    obj = _save_memory_obj(4096)
    patch_review_method(
        backend, "write_file", lambda buffer, path: Path(path).write_bytes(buffer)
    )

    def fail_link(*_args):
        raise OSError("hard links unavailable")

    monkeypatch.setattr(os, "link", fail_link)
    try:
        backend.submit_put_task(key, obj)
        _wait_until(lambda: not worker.put_tasks)
        assert list(tmp_path.iterdir()) == []
        assert key not in backend.dict
        assert backend.current_cache_size == 0 and backend.usage == 0
        obj.ref_count_down.assert_called_once()
    finally:
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(5)
        loop.close()


def test_failed_metadata_insertion_removes_only_new_link(patch_review_method, tmp_path):
    class FailingDict(dict):
        def __setitem__(self, key, value):
            raise RuntimeError("injected metadata insertion failure")

    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend.path = str(tmp_path)
    backend.max_cache_size = 4096
    backend.dict = FailingDict()
    key = _create_key(510)
    obj = _save_memory_obj(4096)
    patch_review_method(
        backend, "write_file", lambda buffer, path: Path(path).write_bytes(buffer)
    )
    try:
        backend.submit_put_task(key, obj)
        _wait_until(lambda: not worker.put_tasks)
        assert list(tmp_path.iterdir()) == []
        assert key not in backend.dict
        assert backend.current_cache_size == 0 and backend.usage == 0
        obj.ref_count_down.assert_called_once()
    finally:
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(5)
        loop.close()


def test_partial_disk_write_is_removed_and_same_key_can_retry(
    patch_review_method, tmp_path
) -> None:
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend.path = str(tmp_path)
    backend.max_cache_size = 4096
    key = _create_key(507)
    obj = _save_memory_obj(4096)
    attempts = 0

    def write_file(buffer, path):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            Path(path).write_bytes(buffer[:64])
            raise OSError("injected partial write")
        Path(path).write_bytes(buffer)

    patch_review_method(backend, "write_file", write_file)
    try:
        backend.submit_put_task(key, obj)
        _wait_until(lambda: not worker.put_tasks)
        path = Path(backend._key_to_path(key))
        assert not path.exists() and key not in backend.dict
        assert backend.current_cache_size == 0 and backend.usage == 0
        obj.ref_count_down.assert_called_once()
        retry = _save_memory_obj(4096)
        backend.submit_put_task(key, retry)
        _wait_until(lambda: not worker.put_tasks)
        assert path.read_bytes() == bytes(4096)
        assert key in backend.dict
        assert backend.current_cache_size == 4096 and backend.usage == 4096
        retry.ref_count_down.assert_called_once()
    finally:
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(5)
        loop.close()


@pytest.mark.parametrize("after_publish", [False, True])
def test_disk_publish_failure_preserves_correct_file_and_accounting(
    patch_review_method, tmp_path, monkeypatch, after_publish: bool
) -> None:
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend.path = str(tmp_path)
    backend.max_cache_size = 4096
    key = _create_key(506)
    obj = _save_memory_obj(4096)
    callback = MagicMock()
    original_insert = backend.insert_key

    def write_file(buffer, path):
        Path(path).write_bytes(buffer)

    def fail_publish(*args, **kwargs):
        if after_publish:
            original_insert(*args, **kwargs)
        raise RuntimeError("injected publication failure")

    patch_review_method(backend, "write_file", write_file)
    monkeypatch.setattr(backend, "insert_key", fail_publish)
    try:
        backend.submit_put_task(key, obj, on_complete_callback=callback)
        _wait_until(lambda: not worker.put_tasks)
        path = Path(backend._key_to_path(key))
        obj.ref_count_up.assert_called_once()
        obj.ref_count_down.assert_called_once()
        callback.assert_not_called()
        if after_publish:
            assert key in backend.dict
            assert path.read_bytes() == bytes(4096)
            assert backend.current_cache_size == 4096 and backend.usage == 4096
        else:
            assert key not in backend.dict and not path.exists()
            assert backend.current_cache_size == 0 and backend.usage == 0
            monkeypatch.setattr(backend, "insert_key", original_insert)
            retry = _save_memory_obj(4096)
            backend.submit_put_task(key, retry)
            _wait_until(lambda: not worker.put_tasks)
            assert key in backend.dict and path.read_bytes() == bytes(4096)
            assert backend.current_cache_size == 4096 and backend.usage == 4096
            retry.ref_count_down.assert_called_once()
    finally:
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(5)
        loop.close()


def test_close_waits_for_put_before_closing_sender(patch_review_method) -> None:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend.max_cache_size = 4096
    backend._read_thread_pool = MagicMock()
    backend.batched_msg_sender = MagicMock()
    write_started = threading.Event()
    finish_write = threading.Event()
    closing = threading.Event()
    sender_closed = threading.Event()
    notifications = []
    backend._read_thread_pool.shutdown.side_effect = lambda **kwargs: closing.set()
    backend.batched_msg_sender.close.side_effect = sender_closed.set
    backend.batched_msg_sender.add_kv_op.side_effect = lambda **kwargs: (
        notifications.append(sender_closed.is_set())
    )

    def write_file(_buffer, _path):
        write_started.set()
        assert finish_write.wait(5)

    patch_review_method(backend, "write_file", write_file)  # type: ignore[method-assign]
    key = _create_key(110)
    obj = _save_memory_obj(4096)
    closer = None
    try:
        backend.submit_put_task(key, obj)
        assert write_started.wait(5)
        closer = threading.Thread(target=backend.close)
        closer.start()
        assert closing.wait(5)
        assert not sender_closed.is_set()
        finish_write.set()
        closer.join(timeout=5)
        assert not closer.is_alive()
        assert notifications == [False]
        assert sender_closed.is_set()
        assert key not in worker.put_tasks
        obj.ref_count_down.assert_called_once_with()
    finally:
        finish_write.set()
        if closer is not None:
            closer.join(timeout=5)
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


def test_close_waits_for_submission_and_rejects_callback_reentry(
    patch_review_method,
) -> None:
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend.max_cache_size = 4096
    backend._read_thread_pool = MagicMock()
    patch_review_method(backend, "write_file", MagicMock())
    backend.batched_msg_sender = None
    first, later, callback_obj = (_save_memory_obj(4096) for _ in range(3))
    entered, proceed, callback_done = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    failures = []

    def acquire():
        entered.set()
        if not proceed.wait(5):
            raise TimeoutError("submission did not resume")

    first.ref_count_up.side_effect = acquire

    def on_complete(_key):
        backend.submit_put_task(_create_key(502), callback_obj)
        callback_done.set()

    def submit():
        try:
            backend.submit_put_task(
                _create_key(500), first, on_complete_callback=on_complete
            )
        except BaseException as exc:
            failures.append(exc)

    def close():
        try:
            backend.close()
        except BaseException as exc:
            failures.append(exc)

    submit_thread = threading.Thread(target=submit)
    closers = [threading.Thread(target=close) for _ in range(2)]
    try:
        submit_thread.start()
        assert entered.wait(5)
        for closer in closers:
            closer.start()
        _wait_until(lambda: backend._closing)
        backend.submit_put_task(_create_key(501), later)
        later.ref_count_up.assert_not_called()
        backend._read_thread_pool.shutdown.assert_not_called()
        proceed.set()
        submit_thread.join(5)
        for closer in closers:
            closer.join(5)
        assert not submit_thread.is_alive()
        assert all(not closer.is_alive() for closer in closers)
        assert not failures
        assert callback_done.is_set()
        callback_obj.ref_count_up.assert_not_called()
        first.ref_count_down.assert_called_once()
        assert backend._closed and backend._active_put_submissions == 0
        assert not worker.put_tasks
        backend._read_thread_pool.shutdown.assert_called_once_with(wait=True)
    finally:
        proceed.set()
        submit_thread.join(5)
        for closer in closers:
            if closer.ident is not None:
                closer.join(5)
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(5)
        loop.close()


def test_close_rejected_from_active_submission_thread(patch_review_method) -> None:
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend.max_cache_size = 4096
    backend._read_thread_pool = MagicMock()
    patch_review_method(backend, "write_file", MagicMock())
    obj = _save_memory_obj(4096)
    errors = []

    def acquire():
        try:
            backend.close()
        except RuntimeError as exc:
            errors.append(str(exc))

    obj.ref_count_up.side_effect = acquire
    thread = threading.Thread(
        target=backend.submit_put_task, args=(_create_key(505), obj), daemon=True
    )
    try:
        thread.start()
        thread.join(5)
        assert not thread.is_alive()
        assert errors and "active put submission" in errors[0]
        assert not backend._close_started
        assert not backend._put_submission_threads
        backend.close()
        assert backend._closed
        obj.ref_count_down.assert_called_once()
    finally:
        if not thread.is_alive() and not worker._closed:
            worker.close()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(5)
        loop.close()


@pytest.mark.parametrize("close_concurrently", [False, True])
def test_put_callback_cannot_close_its_own_backend(
    patch_review_method, close_concurrently: bool
) -> None:
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend.max_cache_size = 4096
    backend._read_thread_pool = MagicMock()
    started, proceed, callback_done = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    failures = []
    patch_review_method(
        backend, "write_file", lambda *_args: (started.set(), proceed.wait(5))
    )

    def callback(_key):
        for close_method in (backend.close, worker.close):
            try:
                close_method()
            except RuntimeError as exc:
                failures.append(str(exc))
        callback_done.set()

    closer = None
    obj = _save_memory_obj(4096)
    try:
        backend.submit_put_task(_create_key(504), obj, on_complete_callback=callback)
        assert started.wait(5)
        if close_concurrently:
            closer = threading.Thread(target=backend.close)
            closer.start()
            _wait_until(lambda: backend._closing)
        proceed.set()
        assert callback_done.wait(5)
        if closer is not None:
            closer.join(5)
            assert not closer.is_alive()
        else:
            assert not backend._close_started
            backend.close()
        assert len(failures) == 2
        assert all("put thread" in message for message in failures)
        assert backend._closed and worker._closed
        assert not worker.put_tasks
        obj.ref_count_down.assert_called_once()
    finally:
        proceed.set()
        if closer is not None:
            closer.join(5)
        if not worker._closed:
            worker.close()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(5)
        loop.close()


def test_disk_close_rejects_stopped_and_current_loop_then_retries() -> None:
    loop = asyncio.new_event_loop()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend._read_thread_pool = MagicMock()
    try:
        with pytest.raises(RuntimeError, match="storage loop is stopped"):
            backend.close()
        assert not backend._close_started
        backend._read_thread_pool.shutdown.assert_not_called()

        async def run():
            with pytest.raises(RuntimeError, match="storage loop thread"):
                backend.close()
            assert not backend._close_started
            await asyncio.to_thread(backend.close)

        loop.run_until_complete(run())
        assert backend._closed and worker._closed
        backend.close()
    finally:
        if not worker._closed:
            loop.run_until_complete(asyncio.to_thread(worker.close))
        loop.close()


def test_disk_worker_retries_partial_shutdown(monkeypatch) -> None:
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    original_shutdown = worker.executor.shutdown
    calls = 0

    def fail_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("injected executor shutdown failure")
        return original_shutdown(*args, **kwargs)

    monkeypatch.setattr(worker.executor, "shutdown", fail_once)
    try:
        with pytest.raises(RuntimeError, match="executor shutdown failure"):
            worker.close()
        assert worker._write_shutdown
        assert not worker._executor_shutdown and not worker._closed
        with pytest.raises(RuntimeError, match="closed"):
            worker.submit_put(lambda: None)
        worker.close()
        assert worker._closed and worker._executor_shutdown
        assert calls == 2
        worker.close()
        assert calls == 2
    finally:
        if not worker._closed:
            worker.close()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(5)
        loop.close()


def test_close_failure_can_be_retried(patch_review_method) -> None:
    backend = _create_backend(
        patch_review_method, current_cache_size=0, max_cache_size=100, entries={}
    )
    backend._read_thread_pool = MagicMock()
    backend._read_thread_pool.shutdown.side_effect = [
        RuntimeError("shutdown failed"),
        None,
    ]
    backend.disk_worker.close = MagicMock()
    backend.batched_msg_sender = MagicMock()

    with pytest.raises(RuntimeError, match="shutdown failed"):
        backend.close()
    assert not backend._closing and not backend._closed
    backend.disk_worker.close.assert_not_called()
    late = _create_memory_obj(10)
    backend.submit_put_task(_create_key(503), late)
    late.ref_count_up.assert_not_called()
    backend.close()
    assert backend._closed and not backend._closing
    backend.disk_worker.close.assert_called_once()
    backend.batched_msg_sender.close.assert_called_once()


def test_four_puts_overlap_inside_write_file(patch_review_method) -> None:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    worker = LocalDiskWorker(loop, max_workers=4)
    backend = _save_backend(worker)
    barrier = threading.Barrier(4)
    inside = 0
    peak = 0
    count_lock = threading.Lock()

    def overlapping_write(buffer, path) -> None:
        nonlocal inside, peak
        with count_lock:
            inside += 1
            peak = max(peak, inside)
        try:
            barrier.wait(timeout=5)
        finally:
            with count_lock:
                inside -= 1

    patch_review_method(backend, "write_file", overlapping_write)  # type: ignore[method-assign]
    keys = [_create_key(index) for index in range(4)]
    objs = [_save_memory_obj(4096) for _ in keys]
    for key in keys:
        assert worker.try_insert_put_task(key)
    try:
        for key, memory_obj in zip(keys, objs, strict=True):
            worker.submit_put(
                backend.async_save_bytes_to_disk,
                key=key,
                memory_obj=memory_obj,
            )
        _wait_until(lambda: worker.put_tasks == set())
    finally:
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)

    assert peak == 4
    for key in keys:
        assert key in backend.dict
    for memory_obj in objs:
        memory_obj.ref_count_down.assert_called_once_with()


def test_concurrent_writes_keep_usage_and_failed_rollback_consistent(
    patch_review_method,
) -> None:
    class SlowCounter(int):
        def __add__(self, value):
            time.sleep(0.01)
            return SlowCounter(int(self) + value)

        def __sub__(self, value):
            time.sleep(0.01)
            return SlowCounter(int(self) - value)

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    worker = LocalDiskWorker(loop, max_workers=4)
    backend = _save_backend(worker)
    backend.usage = SlowCounter(0)
    backend.current_cache_size = 4 * 4096
    backend.cache_policy = get_cache_policy("LFU")
    keys = [_create_key(index + 30) for index in range(4)]
    objects = [_save_memory_obj(4096) for _ in keys]
    failed = {backend._key_to_path(key) for key in keys[2:]}
    barrier = threading.Barrier(4)

    def write(_buffer, path):
        barrier.wait(timeout=5)
        if any(path.startswith(target + ".") for target in failed):
            raise OSError("injected disk failure")

    patch_review_method(backend, "write_file", write)  # type: ignore[method-assign]
    for key in keys:
        backend.cache_policy.update_on_put(key)
        assert worker.try_insert_put_task(key)
    try:
        for key, obj in zip(keys, objects, strict=True):
            worker.submit_put(backend.async_save_bytes_to_disk, key=key, memory_obj=obj)
        _wait_until(lambda: not worker.put_tasks)
    finally:
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()

    assert backend.usage == 2 * 4096
    assert backend.current_cache_size == 2 * 4096
    assert set(backend.dict) == set(keys[:2])
    assert set(backend.cache_policy.key_to_freq) == set(keys[:2])
    assert backend.stats_monitor.update_local_storage_usage.call_args.args == (
        2 * 4096,
    )
    for obj in objects:
        obj.ref_count_down.assert_called_once_with()


def test_failed_write_drops_ref_and_put_task(patch_review_method) -> None:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend.cache_policy = get_cache_policy("LFU")
    backend.current_cache_size = 4096
    key = _create_key(9)
    backend.cache_policy.update_on_put(key)
    memory_obj = _save_memory_obj(4096)

    def failing_write(buffer, path) -> None:
        raise OSError("disk full")

    patch_review_method(backend, "write_file", failing_write)  # type: ignore[method-assign]
    assert worker.try_insert_put_task(key)
    try:
        worker.submit_put(
            backend.async_save_bytes_to_disk,
            key=key,
            memory_obj=memory_obj,
        )
        _wait_until(lambda: worker.put_tasks == set())
    finally:
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)

    assert key not in backend.dict
    assert backend.current_cache_size == 0
    assert backend.usage == 0
    assert key not in backend.cache_policy.key_to_freq
    assert not backend.cache_policy.freq_to_keys
    memory_obj.ref_count_down.assert_called_once_with()


def test_missing_tensor_rolls_back_disk_put(patch_review_method, caplog):
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    worker = LocalDiskWorker(loop, max_workers=1)
    backend = _save_backend(worker)
    backend.current_cache_size = 4096
    key = _create_key(998)
    memory_obj = _save_memory_obj(4096)
    memory_obj.tensor = None
    assert worker.try_insert_put_task(key)
    try:
        worker.submit_put(
            backend.async_save_bytes_to_disk, key=key, memory_obj=memory_obj
        )
        _wait_until(lambda: worker.put_tasks == set())
    finally:
        worker.close()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
    assert key not in backend.dict
    assert backend.current_cache_size == backend.usage == 0
    assert not list(Path(backend.path).iterdir())
    assert "without a tensor" in caplog.text
    memory_obj.ref_count_down.assert_called_once_with()


def test_submit_failure_keeps_failed_reference_for_retry(patch_review_method):
    key = _create_key(800)
    backend = _create_backend(
        patch_review_method, current_cache_size=7, max_cache_size=100, entries={}
    )
    backend._read_thread_pool = MagicMock()
    backend.disk_worker.close = MagicMock()
    backend.batched_msg_sender = None
    obj = _create_memory_obj(10)
    obj.is_pinned = True
    obj.ref_count_down.side_effect = RuntimeError("release")
    backend.disk_worker.submit_put.side_effect = RuntimeError("submit")

    backend.submit_put_task(key, obj)

    assert backend.current_cache_size == 7
    assert key not in backend.disk_worker.put_tasks
    assert backend._rollback_release_queue.pending_count() == 1
    obj.unpin.assert_not_called()
    with pytest.raises(RuntimeError, match="failed disk pin releases"):
        backend.close()
    backend.disk_worker.close.assert_not_called()
    obj.ref_count_down.side_effect = None
    backend.close()
    assert backend._rollback_release_queue.pending_count() == 0
    obj.unpin.assert_not_called()


def test_disk_put_policy_failure_rolls_back_capacity(patch_review_method):
    key = _create_key(801)
    backend = _create_backend(
        patch_review_method, current_cache_size=7, max_cache_size=100, entries={}
    )
    obj = _create_memory_obj(10)
    backend.cache_policy.update_on_put.side_effect = RuntimeError("policy")
    backend.cache_policy.update_on_force_evict.side_effect = RuntimeError("rollback")
    with pytest.raises(RuntimeError, match="policy"):
        backend.submit_put_task(key, obj)
    assert backend.current_cache_size == 7
    assert key not in backend.disk_worker.put_tasks
    obj.ref_count_up.assert_not_called()


def test_disk_close_rechecks_releases_after_put_worker_stops(patch_review_method):
    key = _create_key(802)
    backend = _create_backend(
        patch_review_method, current_cache_size=0, max_cache_size=100, entries={}
    )
    backend._read_thread_pool = MagicMock()
    backend.batched_msg_sender = None
    obj = _create_memory_obj(10)
    obj.ref_count_down.side_effect = RuntimeError("release")
    backend.disk_worker.close = MagicMock(
        side_effect=lambda: backend._release_disk_reference(key, obj)
    )
    with pytest.raises(RuntimeError, match="failed disk pin releases"):
        backend.close()
    assert not backend._closed
    assert backend._rollback_release_queue.pending_count() == 1
    obj.ref_count_down.side_effect = None
    backend.disk_worker.close.side_effect = None
    backend.close()
    assert backend._closed
    assert backend._rollback_release_queue.pending_count() == 0


@pytest.mark.parametrize("write_fails", [False, True])
def test_completed_disk_put_retains_failed_reference(patch_review_method, write_fails):
    worker = _create_worker(patch_review_method)
    backend = _save_backend(worker)
    backend.current_cache_size = 10
    key = _create_key(803)
    worker.put_tasks.add(key)
    obj = _save_memory_obj(10)
    obj.ref_count_down.side_effect = RuntimeError("release")
    with patch.object(
        backend,
        "write_file",
        side_effect=RuntimeError("write") if write_fails else None,
    ):
        backend.async_save_bytes_to_disk(key, obj)
    assert key not in worker.put_tasks
    assert (key in backend.dict) is (not write_fails)
    assert backend._rollback_release_queue.pending_count() == 1
    obj.ref_count_down.side_effect = None
    assert backend._rollback_release_queue.retry()
