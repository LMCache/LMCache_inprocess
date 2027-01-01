# SPDX-License-Identifier: Apache-2.0
"""Unit tests for EICConnector.get_data allocation under a full staging buffer.

EICConnector._batched_get runs concurrent retrieves through asyncio.gather on
a single event loop, and each retrieve calls get_data ->
LocalCPUBackend.allocate. When the CPU staging buffer is full, a busy-looping
allocator deadlocks the batch: every retrieve blocks the event-loop thread
waiting for space that no store will free. These tests pin the contract that
get_data must allocate with ``busy_loop=False`` so a full buffer degrades to
a cache miss instead of hanging.
"""

# Standard
import asyncio
import sys
import types

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1.protocol import RemoteMetadata
from lmcache.v1.memory_management import MemoryFormat
from tests.inprocess.utils import close_asyncio_loop, init_asyncio_loop

_FUTURE_TIMEOUT_SECONDS = 30.0


class _FullStagingBufferAllocator:
    """LocalCPUBackend.allocate stand-in with a permanently full buffer.

    Mirrors the public allocate signature and records the ``busy_loop`` flag
    of every call. Allocation always fails, which is what
    LocalCPUBackend.allocate does when ``busy_loop=False`` and eviction
    cannot free space.
    """

    def __init__(self) -> None:
        self.busy_loop_flags: list[bool] = []

    def allocate(
        self,
        shapes,
        dtypes,
        fmt,
        eviction: bool = True,
        busy_loop: bool = True,
    ):
        self.busy_loop_flags.append(busy_loop)
        return None


@pytest.fixture
def eic_connector_module(monkeypatch):
    """Load eic_connector, stubbing the eic client module when unavailable.

    EICConnector.__init__ needs a live EIC endpoint and libcudart, so these
    tests build instances with object.__new__ and only exercise get_data,
    which touches neither.
    """
    connector_mod = "lmcache.inprocess.v1.storage_backend.connector.eic_connector"
    if connector_mod not in sys.modules and "eic" not in sys.modules:
        monkeypatch.setitem(sys.modules, "eic", types.ModuleType("eic"))

    # First Party
    from lmcache.inprocess.v1.storage_backend.connector import eic_connector

    return eic_connector


def _make_connector(allocator: _FullStagingBufferAllocator, connector_cls):
    connector = object.__new__(connector_cls)
    connector.memory_allocator = allocator
    return connector


def _make_meta() -> RemoteMetadata:
    return RemoteMetadata(
        length=4096,
        shapes=[torch.Size([2, 2, 1, 8])],
        dtypes=[torch.bfloat16],
        fmt=MemoryFormat.KV_2LTD,
    )


def _run_on_loop(coro, timeout: float = _FUTURE_TIMEOUT_SECONDS):
    async_loop, async_thread = init_asyncio_loop()
    try:
        return asyncio.run_coroutine_threadsafe(coro, async_loop).result(
            timeout=timeout
        )
    finally:
        close_asyncio_loop(async_loop, async_thread)


def test_get_data_allocates_without_busy_loop(eic_connector_module):
    """get_data must not request busy-loop allocation.

    A busy-looping allocate blocks its caller's thread until space appears.
    get_data runs under concurrent batches (see _batched_get), where no store
    may ever run to free the staging buffer, so a full buffer must fail fast
    as a cache miss.
    """
    allocator = _FullStagingBufferAllocator()
    connector = _make_connector(allocator, eic_connector_module.EICConnector)

    result = _run_on_loop(connector.get_data("key-0", _make_meta()))

    assert result is None
    assert allocator.busy_loop_flags == [False]


def test_concurrent_get_data_degrades_to_misses_when_buffer_full(
    eic_connector_module,
):
    """Concurrent get_data calls under a full buffer must all become misses.

    This mirrors _batched_get: one gather of several get_data coroutines on a
    single event loop. If any allocation busy-looped, it would block the loop
    thread and deadlock the whole batch, so every call must allocate with
    busy_loop=False and return None.
    """
    allocator = _FullStagingBufferAllocator()
    connector = _make_connector(allocator, eic_connector_module.EICConnector)
    num_keys = 8

    async def batch():
        return await asyncio.gather(
            *(connector.get_data(f"key-{i}", _make_meta()) for i in range(num_keys))
        )

    results = _run_on_loop(batch())

    assert results == [None] * num_keys
    assert allocator.busy_loop_flags == [False] * num_keys
