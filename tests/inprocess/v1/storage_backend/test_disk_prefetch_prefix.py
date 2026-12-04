# SPDX-License-Identifier: Apache-2.0
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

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
    backend.dict = metas
    backend.cache_policy = MagicMock()
    backend.local_cpu_backend = SimpleNamespace(
        allocate=MagicMock(side_effect=allocations)
    )
    backend.read_file = MagicMock()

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
