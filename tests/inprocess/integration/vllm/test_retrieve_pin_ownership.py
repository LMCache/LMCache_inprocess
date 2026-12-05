# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for lookup-pin ownership during non-layerwise retrieval.

Blocking LocalCPUBackend reads acquire references, not pins. Only lookup_unpin
may release the pins recorded by synchronous lookup, even when another request
retrieves the same chunk. Async prefetch and passive-rank cleanup retain their
separate ownership contracts.
"""

# Standard
from collections import OrderedDict
from collections.abc import Generator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal, cast
from unittest.mock import MagicMock, call
import asyncio
import copy
import inspect
import logging
import os
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.observability import LMCStatsMonitor, PrometheusLogger
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.event_manager import (
    LOADING_EPOCH_ATTR,
    PREFETCH_PIN_OWNERSHIP_ATTR,
    EventStatus,
    EventType,
    PrefetchEntry,
)
from lmcache.inprocess.v1.gpu_connector import GPUConnectorInterface
from lmcache.inprocess.v1.metadata import LMCacheMetadata
from lmcache.inprocess.v1.retrieval_leases import RetrievalLeases
from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.inprocess.v1.storage_backend.local_disk_backend import LocalDiskBackend
from lmcache.inprocess.v1.storage_backend.pd_backend import PDBackend
from lmcache.inprocess.v1.storage_backend.pd_backend_async import PDBackendAsync
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
from lmcache.inprocess.v1.tier_pipeline import TierLoad, TierRead, TierWorkerQueue
from lmcache.inprocess.v1.token_database import ChunkedTokenDatabase
from lmcache.v1.memory_allocators.ad_hoc_memory_allocator import AdHocMemoryAllocator
from lmcache.v1.memory_management import MemoryFormat, MemoryObj
from tests.inprocess.utils import create_test_memory_obj
import lmcache.inprocess.v1.cache_engine as cache_engine_module
import lmcache.inprocess.v1.storage_backend.storage_manager as storage_manager_module

pytestmark = pytest.mark.no_shared_allocator

CHUNK_SIZE = 4
LOCATION = "LocalCPUBackend"


# Helpers


def _assert_counts(
    memory_objs: Sequence[MemoryObj], pins: Sequence[int], refs: int = 1
) -> None:
    """Check actual object ownership, rather than warning suppression.

    Args:
        memory_objs: Objects in token order.
        pins: Expected pin counts in the same order.
        refs: Expected reference count for every object.

    Raises:
        AssertionError: If either ownership count differs.
    """
    assert [obj.metadata.pin_count for obj in memory_objs] == list(pins)
    assert [obj.get_ref_count() for obj in memory_objs] == [refs] * len(memory_objs)


def _complete_prefetch(
    engine: LMCacheEngine, pairs: list[tuple[CacheEngineKey, MemoryObj]]
) -> None:
    """Publish a completed backend result through the real EventManager.

    Args:
        engine: Engine whose async retrieve or cancellation will consume A.
        pairs: Key/object pairs with their prefetch references already acquired.
            Event results contain one such list per backend.
    """
    loop = asyncio.new_event_loop()
    try:
        future: asyncio.Future[list[list[tuple[CacheEngineKey, MemoryObj]]]] = (
            loop.create_future()
        )
        future.set_result([pairs])
        engine.event_manager.add_event(EventType.LOADING, "A", future)
        engine.event_manager.update_event_status(
            EventType.LOADING, "A", EventStatus.DONE
        )
    finally:
        loop.close()


class _SynchronousStorageManager(StorageManager):
    """Keep production routing/get/unpin methods without starting storage threads."""

    def __init__(self, backend: LocalCPUBackend) -> None:
        """Initialize only state needed by the synchronous storage interfaces.

        Args:
            backend: Real CPU backend used by all normal test requests.
        """
        self.storage_backends = OrderedDict([(LOCATION, backend)])
        self._freeze = False
        self._freeze_lock = threading.RLock()
        self._bypassed_backends: set[str] = set()
        self._bypass_lock = threading.RLock()
        self._tier_release_lock = threading.Lock()


@dataclass
class _CacheCase:
    """Real engine/cache objects and the recording-only GPU connector."""

    engine: LMCacheEngine
    backend: LocalCPUBackend
    connector: MagicMock
    tokens: list[int]
    keys: list[CacheEngineKey]
    memory_objs: list[MemoryObj]


# Fixtures


@pytest.fixture
def cache_case(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[_CacheCase, None, None]:
    """Build three tiny CPU chunks with one cache reference apiece.

    GPU copies, telemetry and stats are mocked; token hashing, lookup, blocking
    retrieval, backend pinning and request cleanup are production code. No
    allocator pool, storage worker, GPU stream or engine post_init is created.

    Args:
        monkeypatch: Restores the isolated dependency replacements after the test.
    Yields:
        The engine, backend, copy recorder, tokens, keys and corresponding objects.
    """
    stats = MagicMock(spec=LMCStatsMonitor)
    stats.on_retrieve_request.return_value.time_to_retrieve.return_value = 0.0
    monkeypatch.setattr(LMCStatsMonitor, "GetOrCreate", MagicMock(return_value=stats))
    monkeypatch.setattr(PrometheusLogger, "GetOrCreate", MagicMock())
    monkeypatch.setattr(cache_engine_module, "InitializeUsageContext", MagicMock())
    monkeypatch.setattr(
        cache_engine_module.multiprocessing, "set_start_method", MagicMock()
    )
    config = LMCacheEngineConfig.from_defaults(
        chunk_size=CHUNK_SIZE,
        local_cpu=True,
        enable_async_loading=False,
        use_layerwise=False,
        py_enable_gc=True,
        lmcache_instance_id="test_retrieve_pin_ownership",
    )
    metadata = LMCacheMetadata(
        model_name="test_model",
        world_size=1,
        local_world_size=1,
        worker_id=0,
        local_worker_id=0,
        kv_dtype=torch.bfloat16,
        kv_shape=(1, 2, CHUNK_SIZE, 1, 1),
        chunk_size=CHUNK_SIZE,
    )
    token_database = ChunkedTokenDatabase(config, metadata)
    connector = MagicMock(spec=GPUConnectorInterface)
    engine = LMCacheEngine(
        config, metadata, token_database, connector, MagicMock(), MagicMock()
    )
    backend = LocalCPUBackend(
        config, dst_device="cpu", memory_allocator=AdHocMemoryAllocator(device="cpu")
    )
    engine.storage_manager = _SynchronousStorageManager(backend)
    tokens = list(range(3 * CHUNK_SIZE))
    keys: list[CacheEngineKey] = []
    memory_objs: list[MemoryObj] = []
    try:
        for _, _, key in token_database.process_tokens(tokens=tokens):
            assert isinstance(key, CacheEngineKey)
            memory_obj = create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1]))
            keys.append(key)
            memory_objs.append(memory_obj)
            backend.submit_put_task(key, memory_obj)
            memory_obj.ref_count_down()  # Transfer allocation ownership to the cache.
        _assert_counts(memory_objs, [0, 0, 0])
        yield _CacheCase(engine, backend, connector, tokens, keys, memory_objs)
    finally:
        # Failed baseline assertions must not leak pins into the next test. Tests
        # assert counts before this final safety cleanup, which is not the oracle.
        for memory_obj in memory_objs:
            while memory_obj.metadata.pin_count > 0:
                memory_obj.unpin()
            while memory_obj.get_ref_count() > 0:
                memory_obj.ref_count_down()
        backend.hot_cache.clear()


# Active synchronous retrieval


def test_single_request_retains_lookup_pins(cache_case: _CacheCase) -> None:
    """Retrieve releases get references; request cleanup alone releases lookup pins.

    Args:
        cache_case: Real CPU cache with three chunks.
    """
    engine = cache_case.engine
    assert engine.lookup(cache_case.tokens, lookup_id="A", pin=True) == 12
    _assert_counts(cache_case.memory_objs, [1, 1, 1])

    retrieved = engine.retrieve(cache_case.tokens, req_id="A")

    assert retrieved.tolist() == [True] * 12
    cache_case.connector.batched_to_gpu.assert_called_once_with(
        cache_case.memory_objs, [0, 4, 8], [4, 8, 12], req_id="A"
    )
    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    assert engine.lookup_pins == {"A": {LOCATION: cache_case.keys}}
    engine.lookup_unpin("A")
    _assert_counts(cache_case.memory_objs, [0, 0, 0])
    assert not engine.lookup_pins


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("action", ["get", "cleanup"])
@pytest.mark.parametrize("changed", [0, 1, 2])
def test_cpu_lookup_replacement_does_not_unpin_new_object(
    cache_case, split, action, changed
):
    engine, backend = cache_case.engine, cache_case.backend
    manager = engine.storage_manager
    engine.async_loading = True
    manager.config = SimpleNamespace(
        split_metadata_lookup=split, enable_async_loading=True
    )
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager._tier_active_epochs = {}
    manager.tier_queue = TierWorkerQueue()
    manager._schedule_tier_drain = lambda: None
    for key in cache_case.keys:
        assert backend.pin(key)
    replacement = create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1]))
    replacement.pin()

    async def run():
        waiting, gate, done = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def serialize(coro, _chunks):
            waiting.set()
            await gate.wait()
            return await coro

        responses = []

        def respond(_lookup_id, tokens, kind="", *_args, **_kwargs):
            if not split or kind == "preloaded":
                responses.append(tokens)
                done.set()

        manager.async_serializer = SimpleNamespace(run=serialize)
        manager.async_lookup_server = SimpleNamespace(
            send_response_to_scheduler=respond
        )
        await manager.async_lookup_and_prefetch(
            "A", cache_case.keys, [0, 4, 8, 12], pin=True, epoch=1
        )
        if split and action == "get":
            item = manager.tier_queue.take_next_fitting(lambda _: True)
            assert item is not None
            manager._launch_tier_get(*item)
        if not split or action == "get":
            await asyncio.wait_for(waiting.wait(), 3)
        with backend.cpu_lock:
            backend.hot_cache[cache_case.keys[changed]] = replacement
        try:
            if split and action == "cleanup":
                engine.cleanup_memory_objs("A", epoch=1)
            else:
                if action == "cleanup":
                    engine.cleanup_memory_objs("A", epoch=1)
                gate.set()
                await asyncio.wait_for(done.wait(), 3)
                assert responses == [0]
                engine.cleanup_memory_objs("A", epoch=1)
            _assert_counts(cache_case.memory_objs, [1, 1, 1])
            assert replacement.metadata.pin_count == 1
        finally:
            gate.set()
            with backend.cpu_lock:
                backend.hot_cache[cache_case.keys[changed]] = cache_case.memory_objs[
                    changed
                ]

    try:
        asyncio.run(run())
        for key in cache_case.keys:
            assert backend.unpin(key)
    finally:
        while replacement.is_pinned:
            replacement.unpin()
        while replacement.get_ref_count():
            replacement.ref_count_down()


def test_cpu_unstarted_get_cancellation_releases_lookup_lease(cache_case):
    backend = cache_case.backend
    manager = cache_case.engine.storage_manager
    for key in cache_case.keys:
        assert backend.pin(key)

    async def run():
        waiting = asyncio.Event()
        gate = asyncio.Event()
        count, leases = await backend.batched_async_contains_with_pin_lease(
            "req", cache_case.keys
        )
        assert count == 3

        async def serialize(coro, _chunks):
            waiting.set()
            await gate.wait()
            return await coro

        manager.async_serializer = SimpleNamespace(run=serialize)
        task = manager._schedule_prefetch_get(
            backend, "req", cache_case.keys, {"lookup_pin_lease": leases}, 3, leases
        )
        await asyncio.wait_for(waiting.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        _assert_counts(cache_case.memory_objs, [1, 1, 1])
        assert not backend._lookup_pin_leases

    asyncio.run(run())
    for key in cache_case.keys:
        assert backend.unpin(key)


@pytest.mark.parametrize("force_remove", [False, True])
def test_cpu_get_can_transfer_lookup_lease_without_identity_gap(
    cache_case, force_remove
):
    backend = cache_case.backend
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    count, leases = asyncio.run(
        backend.batched_async_contains_with_pin_lease("A", [key])
    )
    assert count == 1
    result = asyncio.run(
        backend.batched_get_non_blocking(
            "A",
            [key],
            {"lookup_pin_lease": leases, "retain_lookup_pin_lease": True},
        )
    )
    assert result == [obj]
    assert leases[0].active
    if force_remove:
        obj.ref_count_up()
        assert backend.remove(key, force=True)
        assert not leases[0].active
        obj.pin()
    backend.release_lookup_pin_lease(leases)
    backend.release_lookup_pin_lease(leases)
    assert obj.metadata.pin_count == int(force_remove)
    result[0].ref_count_down()
    if force_remove:
        obj.unpin()
        obj.ref_count_down()
    else:
        assert not leases[0].active
        assert backend.remove(key, force=True)


def test_forced_remove_invalidates_cpu_lease_before_key_reuse(cache_case):
    backend = cache_case.backend
    key = cache_case.keys[0]
    count, leases = asyncio.run(
        backend.batched_async_contains_with_pin_lease("req", [key])
    )
    assert count == 1
    assert backend.remove(key, force=True)
    replacement = create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1]))
    backend.submit_put_task(key, replacement)
    replacement.ref_count_down()
    assert backend.pin(key)
    try:
        backend.release_lookup_pin_lease(leases)
        assert replacement.metadata.pin_count == 1
        assert not backend._lookup_pin_leases
    finally:
        backend.unpin(key)
        backend.remove(key, force=True)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("failure", ["missing", "raises"])
def test_cpu_get_startup_failure_rolls_back_lookup_lease(cache_case, split, failure):
    backend = cache_case.backend
    manager = cache_case.engine.storage_manager
    manager.config = SimpleNamespace(
        split_metadata_lookup=split, enable_async_loading=True
    )
    manager.event_manager = cache_case.engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager._tier_active_epochs = {}
    manager.tier_queue = TierWorkerQueue()
    manager._schedule_tier_drain = lambda: None
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    for key in cache_case.keys:
        assert backend.pin(key)

    def fail(*_args):
        raise RuntimeError("injected serializer failure")

    manager.async_serializer = (
        None if failure == "missing" else SimpleNamespace(run=fail)
    )

    async def run():
        with pytest.raises(RuntimeError):
            if split:
                await start_split()
            else:
                await manager.async_lookup_and_prefetch(
                    "req", cache_case.keys, [0, 4, 8, 12], pin=True, epoch=1
                )

    async def start_split():
        await manager.async_lookup_and_prefetch(
            "req", cache_case.keys, [0, 4, 8, 12], pin=True, epoch=1
        )
        item = manager.tier_queue.take_next_fitting(lambda _: True)
        assert item is not None
        manager._launch_tier_get(*item)

    asyncio.run(run())
    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    assert not backend._lookup_pin_leases
    if split:
        assert not manager.tier_queue.is_reading("req")
    for key in cache_case.keys:
        assert backend.unpin(key)


def test_shared_chunk_keeps_other_request_pinned(cache_case: _CacheCase) -> None:
    """A's retrieve and cleanup must not steal B's pin on their shared chunk.

    Args:
        cache_case: Real CPU cache; A and B both use its first chunk.
    """
    engine = cache_case.engine
    tokens = cache_case.tokens[:CHUNK_SIZE]
    memory_objs = cache_case.memory_objs[:1]
    assert engine.lookup(tokens, lookup_id="A", pin=True) == CHUNK_SIZE
    assert engine.lookup(tokens, lookup_id="B", pin=True) == CHUNK_SIZE
    _assert_counts(memory_objs, [2])

    assert engine.retrieve(tokens, req_id="A").all()
    _assert_counts(memory_objs, [2])
    engine.lookup_unpin("A")
    _assert_counts(memory_objs, [1])
    assert engine.lookup_pins == {"B": {LOCATION: cache_case.keys[:1]}}

    assert engine.retrieve(tokens, req_id="B").all()
    _assert_counts(memory_objs, [1])
    engine.lookup_unpin("B")
    _assert_counts(memory_objs, [0])
    assert not engine.lookup_pins


@pytest.mark.parametrize("request_id", [None, "no-own-lookup"])
@pytest.mark.parametrize("pin_owner", ["lookup", "controller"])
def test_retrieve_without_own_lookup_preserves_foreign_pins(
    cache_case: _CacheCase,
    request_id: str | None,
    pin_owner: Literal["lookup", "controller"],
) -> None:
    """Neither missing req_id nor missing lookup records confer pin ownership.

    Args:
        cache_case: Real CPU cache with three chunks.
        request_id: Omitted from retrieve when None; otherwise an unrelated ID.
        pin_owner: Whether another lookup or a backend/controller owns the pins.
    """
    engine = cache_case.engine
    if pin_owner == "lookup":
        assert engine.lookup(cache_case.tokens, lookup_id="owner", pin=True) == 12
    else:
        for key in cache_case.keys:
            assert cache_case.backend.pin(key)
    kwargs = {} if request_id is None else {"req_id": request_id}

    assert engine.retrieve(cache_case.tokens, **kwargs).all()

    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    if pin_owner == "lookup":
        assert engine.lookup_pins == {"owner": {LOCATION: cache_case.keys}}
        engine.lookup_unpin("owner")
    else:
        assert not engine.lookup_pins
        for key in cache_case.keys:
            assert cache_case.backend.unpin(key)
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


@pytest.mark.parametrize("skipped_chunks", [1, 2, 3])
def test_masked_prefix_remains_owned_until_lookup_cleanup(
    cache_case: _CacheCase, skipped_chunks: int
) -> None:
    """Cleanup releases all lookup pins, including masked chunks never retrieved.

    Args:
        cache_case: Real CPU cache with three chunks shared by A and B.
        skipped_chunks: Number of whole prefix chunks already present on the GPU.
    """
    engine = cache_case.engine
    for request_id in ("A", "B"):
        assert engine.lookup(cache_case.tokens, lookup_id=request_id, pin=True) == 12
    mask = torch.arange(12) >= skipped_chunks * CHUNK_SIZE

    assert torch.equal(engine.retrieve(cache_case.tokens, mask, req_id="A"), mask)

    if skipped_chunks == 3:
        cache_case.connector.batched_to_gpu.assert_not_called()
    else:
        cache_case.connector.batched_to_gpu.assert_called_once_with(
            cache_case.memory_objs[skipped_chunks:],
            [0, 4, 8][skipped_chunks:],
            [4, 8, 12][skipped_chunks:],
            req_id="A",
        )
    _assert_counts(cache_case.memory_objs, [2, 2, 2])
    assert engine.lookup_pins == {
        "A": {LOCATION: cache_case.keys},
        "B": {LOCATION: cache_case.keys},
    }
    engine.lookup_unpin("A")
    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    engine.lookup_unpin("B")
    _assert_counts(cache_case.memory_objs, [0, 0, 0])
    assert not engine.lookup_pins


def test_middle_get_miss_releases_unused_refs_not_lookup_pins(
    cache_case: _CacheCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A middle read failure also returns the acquired, unused suffix reference.

    Args:
        cache_case: Three cached chunks whose lookup succeeds for A and B.
        monkeypatch: Injects one transient get failure without removing lookup pins.
    """
    engine = cache_case.engine
    for request_id in ("A", "B"):
        assert engine.lookup(cache_case.tokens, lookup_id=request_id, pin=True) == 12
    get_blocking = cache_case.backend.get_blocking

    def fail_middle_get(key: CacheEngineKey) -> MemoryObj | None:
        """Leave the cached middle chunk pinned but fail to read it once."""
        return None if key == cache_case.keys[1] else get_blocking(key)

    get_spy = MagicMock(side_effect=fail_middle_get)
    monkeypatch.setattr(cache_case.backend, "get_blocking", get_spy)

    retrieved = engine.retrieve(cache_case.tokens, req_id="A")

    assert retrieved.tolist() == [True] * 4 + [False] * 8
    assert get_spy.call_args_list == [call(key) for key in cache_case.keys]
    cache_case.connector.batched_to_gpu.assert_called_once_with(
        cache_case.memory_objs[:1], [0], [4], req_id="A"
    )
    _assert_counts(cache_case.memory_objs, [2, 2, 2])
    engine.lookup_unpin("A")
    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    assert engine.lookup_pins == {"B": {LOCATION: cache_case.keys}}
    engine.lookup_unpin("B")
    _assert_counts(cache_case.memory_objs, [0, 0, 0])
    assert not engine.lookup_pins


def test_cancel_and_repeated_unpin_preserve_other_request(
    cache_case: _CacheCase, caplog: pytest.LogCaptureFixture
) -> None:
    """Cancelled lookups clean once, without consuming another request's pins.

    Args:
        cache_case: Real CPU cache shared by A and B.
        caplog: Captures double-unpin warnings in addition to the count assertions.
    """
    engine = cache_case.engine
    caplog.set_level(logging.WARNING, logger="lmcache")
    for request_id in ("A", "B"):
        assert engine.lookup(cache_case.tokens, lookup_id=request_id, pin=True) == 12
    _assert_counts(cache_case.memory_objs, [2, 2, 2])

    engine.lookup_unpin("A")
    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    engine.lookup_unpin("A")
    engine.lookup_unpin("unknown")
    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    assert engine.lookup_pins == {"B": {LOCATION: cache_case.keys}}
    engine.lookup_unpin("B")
    engine.lookup_unpin("B")
    _assert_counts(cache_case.memory_objs, [0, 0, 0])
    assert not engine.lookup_pins
    assert "Double unpin" not in caplog.text


def test_targeted_clear_during_retrieve_releases_lookup_pin(
    cache_case: _CacheCase,
) -> None:
    """Force-deleting a key during retrieval releases the lookup pins it holds.

    The lookup ledger stores keys, so a later ``lookup_unpin`` cannot reach an
    object whose key has already been dropped from the cache. Forced removal
    therefore releases those pins itself. This deterministic transfer-boundary
    interleaving does not use real threads.

    Args:
        cache_case: Real CPU engine and backend with a recording GPU boundary.
    """
    engine = cache_case.engine
    tokens = cache_case.tokens[:CHUNK_SIZE]
    memory_obj = cache_case.memory_objs[0]
    assert engine.lookup(tokens, lookup_id="A", pin=True) == CHUNK_SIZE

    def clear_during_transfer(
        memory_objs: list[MemoryObj],
        starts: list[int],
        ends: list[int],
        **kwargs: object,
    ) -> None:
        """Force-delete the real cache key while retrieval owns its get reference."""
        assert memory_objs == [memory_obj]
        _assert_counts(memory_objs, [1], refs=2)
        assert engine.clear(tokens=tokens) == 1

    cache_case.connector.batched_to_gpu.side_effect = clear_during_transfer
    assert engine.retrieve(tokens, req_id="A").all()
    engine.lookup_unpin("A")

    assert not engine.lookup_pins
    assert cache_case.keys[0] not in cache_case.backend.hot_cache
    _assert_counts([memory_obj], [0], refs=0)


def test_targeted_clear_releases_pins_of_every_lookup(
    cache_case: _CacheCase, caplog: pytest.LogCaptureFixture
) -> None:
    """Forced removal releases the whole pin count, not just one holder's share.

    Both lookups recorded the same key, so neither ``lookup_unpin`` can reach the
    object once the key is gone. Releasing every pin at removal keeps the count
    from being over-released later, which would log a double-unpin warning.

    Args:
        cache_case: Real CPU cache whose first chunk is pinned by A and B.
        caplog: Captures double-unpin warnings in addition to the count assertions.
    """
    engine = cache_case.engine
    caplog.set_level(logging.WARNING, logger="lmcache")
    tokens = cache_case.tokens[:CHUNK_SIZE]
    memory_obj = cache_case.memory_objs[0]
    for request_id in ("A", "B"):
        assert engine.lookup(tokens, lookup_id=request_id, pin=True) == CHUNK_SIZE
    _assert_counts([memory_obj], [2])

    assert engine.clear(tokens=tokens) == 1
    _assert_counts([memory_obj], [0], refs=0)

    engine.lookup_unpin("A")
    engine.lookup_unpin("B")

    assert not engine.lookup_pins
    assert cache_case.keys[0] not in cache_case.backend.hot_cache
    _assert_counts([memory_obj], [0], refs=0)
    assert "Double unpin" not in caplog.text


def test_unforced_remove_keeps_lookup_pin(cache_case: _CacheCase) -> None:
    """Eviction-path removal must not drop pins recorded by an active lookup.

    ``remove(force=False)`` is the internal eviction path, which pre-filters
    pinned objects through ``can_evict``. A pinned object reaching it means the
    caller is confused, so the pin is preserved rather than silently released.

    Args:
        cache_case: Real CPU cache with three chunks.
    """
    backend = cache_case.backend
    engine = cache_case.engine
    tokens = cache_case.tokens[:CHUNK_SIZE]
    memory_obj = cache_case.memory_objs[0]
    assert engine.lookup(tokens, lookup_id="A", pin=True) == CHUNK_SIZE
    _assert_counts([memory_obj], [1])

    assert backend.remove(cache_case.keys[0], force=False)

    assert cache_case.keys[0] not in backend.hot_cache
    _assert_counts([memory_obj], [1], refs=0)


# Existing cleanup contracts outside active synchronous retrieval


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("pin", [False, True])
@pytest.mark.parametrize("completion", ["cleanup", "retrieve", "partial"])
def test_async_cpu_prefetch_preserves_other_holder_pins(
    cache_case, split, pin, completion
):
    engine, backend = cache_case.engine, cache_case.backend
    manager = engine.storage_manager
    engine.async_loading = True
    manager.config = SimpleNamespace(
        split_metadata_lookup=split, enable_async_loading=True
    )
    manager.event_manager = engine.event_manager
    manager.async_serializer = SimpleNamespace(run=lambda coro, _chunks: coro)
    manager._tier_state_lock = threading.RLock()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager._tier_active_epochs = {}
    manager.tier_queue = TierWorkerQueue()
    manager._schedule_tier_drain = lambda: None
    for key in cache_case.keys:
        assert backend.pin(key)

    async def prefetch():
        responded = asyncio.Event()

        def respond(_lookup_id, _tokens, kind="", *_args, **_kwargs):
            if not split or kind == "preloaded":
                responded.set()

        manager.async_lookup_server = SimpleNamespace(
            send_response_to_scheduler=respond
        )
        await manager.async_lookup_and_prefetch(
            "A", cache_case.keys, [0, 4, 8, 12], pin=pin, epoch=1
        )
        if split:
            item = manager.tier_queue.take_next_fitting(lambda _: True)
            assert item is not None
            manager._launch_tier_get(*item)
        await asyncio.wait_for(responded.wait(), 3)

    asyncio.run(prefetch())
    _assert_counts(cache_case.memory_objs, [2 if pin else 1] * 3, refs=2)
    if completion == "cleanup":
        engine.cleanup_memory_objs("A")
    else:
        tokens = cache_case.tokens[:4] if completion == "partial" else cache_case.tokens
        assert engine.retrieve(tokens, req_id="A").all()
    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    for key in cache_case.keys:
        assert backend.unpin(key)


@pytest.mark.parametrize("pin", [False, True])
@pytest.mark.parametrize("abandoned", [False, True])
def test_cpu_prefetch_gap_cleanup_preserves_other_holder_pins(
    cache_case, pin, abandoned
):
    engine, backend = cache_case.engine, cache_case.backend
    manager = engine.storage_manager
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager._tier_abort = {}
    manager._tier_epoch_inflight = {}
    manager._tier_open = set()
    manager.tier_queue = TierWorkerQueue()
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    manager._split_metadata_lookup_enabled = lambda: False
    for key in cache_case.keys[:2]:
        assert backend.pin(key)
        if pin:
            assert backend.pin(key)
    objects = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys[:2]))
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result(
            [[(cache_case.keys[0], objects[0])], [(cache_case.keys[1], objects[1])]]
        )
        setattr(
            future,
            PREFETCH_PIN_OWNERSHIP_ATTR,
            {key: pin for key in cache_case.keys[:2]},
        )
        engine.event_manager.add_event(EventType.LOADING, "A", future)
        if abandoned:
            engine.cleanup_memory_objs("A")
        manager.prefetch_all_done_callback(future, "A", [0, 4, 8, 12], [2, 1])
        if not abandoned:
            engine.cleanup_memory_objs("A")
        _assert_counts(cache_case.memory_objs, [1, 1, 0])
        for key in cache_case.keys[:2]:
            assert backend.unpin(key)
    finally:
        loop.close()


@pytest.mark.parametrize("completion", ["retrieve", "cancel"])
def test_async_cleanup_releases_one_prefetch_pin(
    cache_case: _CacheCase,
    completion: Literal["retrieve", "cancel"],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One prefetch is released once, by retrieve or by an abort cleanup.

    Retrieve pops the loading event and drops its own references. A later
    ``lookup_unpin`` is what ``wait_for_save`` does, and it must not drop
    them again. An abort calls ``cleanup_memory_objs``; a second call finds
    nothing left to release.

    Args:
        cache_case: Three CPU objects returned through a real completed event.
        completion: Whether successful retrieval or cancellation consumes the result.
        caplog: Captures double-unpin and double-free warnings.
    """
    engine = cache_case.engine
    engine.async_loading = True
    caplog.set_level(logging.WARNING, logger="lmcache")
    # Chunk 0 has a prefetch pin; chunk 1 models a backend returning no pin;
    # chunk 2 has both a prefetch pin and a separate controller-owned pin.
    for key, pins in zip(cache_case.keys, [1, 0, 2], strict=True):
        for _ in range(pins):
            assert cache_case.backend.pin(key)
    prefetched = asyncio.run(
        cache_case.backend.batched_get_non_blocking("A", cache_case.keys)
    )
    _assert_counts(prefetched, [1, 0, 2], refs=2)
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))

    if completion == "retrieve":
        assert engine.retrieve(cache_case.tokens, req_id="A").all()
        engine.lookup_unpin("A")
        engine.cleanup_memory_objs("A")
    else:
        engine.cleanup_memory_objs("A")
        engine.cleanup_memory_objs("A")
        engine.lookup_unpin("A")

    _assert_counts(cache_case.memory_objs, [0, 0, 1])
    assert engine.event_manager.get_event_status(EventType.LOADING, "A") == (
        EventStatus.NOT_FOUND
    )
    assert not engine.lookup_pins
    assert cache_case.backend.unpin(cache_case.keys[2])
    _assert_counts(cache_case.memory_objs, [0, 0, 0])
    assert "Double unpin" not in caplog.text
    assert "is negative" not in caplog.text


def test_async_retrieve_twice_consumes_prefetch_only_once(cache_case):
    engine = cache_case.engine
    engine.async_loading = True
    for key in cache_case.keys:
        assert cache_case.backend.pin(key)
    prefetched = asyncio.run(
        cache_case.backend.batched_get_non_blocking("A", cache_case.keys)
    )
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))

    first = engine.retrieve(cache_case.tokens, req_id="A")
    second = engine.retrieve(cache_case.tokens, req_id="A")

    assert first.tolist() == [True] * len(cache_case.tokens)
    assert second.tolist() == [False] * len(cache_case.tokens)
    cache_case.connector.batched_to_gpu.assert_called_once()
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


def test_repeatable_lease_copies_to_each_target_and_preserves_other_pins(cache_case):
    engine = cache_case.engine
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    for key in cache_case.keys:
        assert cache_case.backend.pin(key)
        assert cache_case.backend.pin(key)
    prefetched = asyncio.run(
        cache_case.backend.batched_get_non_blocking("A", cache_case.keys)
    )
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))

    first = engine.retrieve(cache_case.tokens, req_id="A", target="first")
    second = engine.retrieve(cache_case.tokens, req_id="A", target="second")
    assert first.tolist() == second.tolist() == [True] * len(cache_case.tokens)
    assert cache_case.connector.batched_to_gpu.call_count == 2
    assert (
        cache_case.connector.batched_to_gpu.call_args_list[0].kwargs["target"]
        == "first"
    )
    assert (
        cache_case.connector.batched_to_gpu.call_args_list[1].kwargs["target"]
        == "second"
    )
    _assert_counts(cache_case.memory_objs, [2, 2, 2], refs=2)
    engine.lookup_unpin("A")
    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    for key in cache_case.keys:
        assert cache_case.backend.unpin(key)
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


def test_repeatable_lease_respects_new_mask(cache_case):
    engine = cache_case.engine
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    for key in cache_case.keys:
        assert cache_case.backend.pin(key)
    prefetched = asyncio.run(
        cache_case.backend.batched_get_non_blocking("A", cache_case.keys)
    )
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))
    first = engine.retrieve(cache_case.tokens, req_id="A")
    mask = torch.tensor([False] * CHUNK_SIZE + [True] * (2 * CHUNK_SIZE))
    second = engine.retrieve(cache_case.tokens, mask=mask, req_id="A")
    assert first.tolist() == [True] * len(cache_case.tokens)
    assert second.tolist() == mask.tolist()
    assert cache_case.connector.batched_to_gpu.call_count == 2
    assert cache_case.connector.batched_to_gpu.call_args.args[1:3] == (
        [CHUNK_SIZE, 2 * CHUNK_SIZE],
        [2 * CHUNK_SIZE, 3 * CHUNK_SIZE],
    )
    engine.cleanup_memory_objs("A")
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


def test_repeatable_lease_preserves_independent_pins_with_remove_after(cache_case):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    engine.config.enable_pd = True
    engine.config.pd_backend_mode = "async"
    engine.remove_after_retrieve = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    for key in cache_case.keys:
        assert backend.pin(key)
        assert backend.pin(key)
    prefetched = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))
    first = engine.retrieve(cache_case.tokens, req_id="A")
    second = engine.retrieve(cache_case.tokens, req_id="A")
    assert first.tolist() == second.tolist() == [True] * len(cache_case.tokens)
    assert [obj.metadata.pin_count for obj in cache_case.memory_objs] == [2, 2, 2]
    engine.lookup_unpin("A")
    assert [obj.metadata.pin_count for obj in cache_case.memory_objs] == [1, 1, 1]
    for key in cache_case.keys:
        assert backend.unpin(key)
        assert not backend.contains(key)


def test_repeatable_lease_removes_cpu_entries_without_other_pins(cache_case):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    engine.config.enable_pd = True
    engine.remove_after_retrieve = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    for key in cache_case.keys:
        assert backend.pin(key)
    prefetched = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))
    assert engine.retrieve(cache_case.tokens, req_id="A").all()
    engine.lookup_unpin("A")
    assert all(not backend.contains(key) for key in cache_case.keys)
    _assert_counts(cache_case.memory_objs, [0, 0, 0], refs=0)


@pytest.mark.parametrize("cleanup", ["unpin", "cancel"])
@pytest.mark.parametrize("force_before_claim", [False, True])
def test_claimed_cpu_pin_invalidation_preserves_later_owner(
    cache_case, cleanup, force_before_claim
):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    key, old = cache_case.keys[0], cache_case.memory_objs[0]
    assert backend.pin(key)
    prefetched = asyncio.run(backend.batched_get_non_blocking("A", [key]))
    _complete_prefetch(engine, [(key, prefetched[0])])
    future = engine.event_manager.get_event_future(EventType.LOADING, "A")
    setattr(future, PREFETCH_PIN_OWNERSHIP_ATTR, {key: True})
    if not force_before_claim:
        assert engine.retrieve(cache_case.tokens[:CHUNK_SIZE], req_id="A").all()
    old.ref_count_up()  # Independent holder of the detached object.
    assert backend.remove(key, force=True)
    old.pin()  # A later independent pin must not be consumed by the old lease.
    replacement = create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1]))
    with backend.cpu_lock:
        backend.hot_cache[key] = replacement
    if force_before_claim:
        assert engine.retrieve(cache_case.tokens[:CHUNK_SIZE], req_id="A").all()
    if cleanup == "unpin":
        engine.lookup_unpin("A")
    else:
        engine.cleanup_memory_objs("A")
    assert old.metadata.pin_count == 1 and old.get_ref_count() == 1
    assert backend.hot_cache[key] is replacement and replacement.get_ref_count() == 1
    old.unpin()
    old.ref_count_down()
    assert backend.remove(key, force=True)
    assert replacement.get_ref_count() == 0


def test_claimed_cpu_pin_handle_is_removed_after_normal_retirement(cache_case):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    assert backend.pin(key)
    prefetched = asyncio.run(backend.batched_get_non_blocking("A", [key]))
    _complete_prefetch(engine, [(key, prefetched[0])])
    future = engine.event_manager.get_event_future(EventType.LOADING, "A")
    setattr(future, PREFETCH_PIN_OWNERSHIP_ATTR, {key: True})
    assert engine.retrieve(cache_case.tokens[:CHUNK_SIZE], req_id="A").all()
    assert len(backend._lookup_pin_leases[id(obj)]) == 1
    engine.lookup_unpin("A")
    assert id(obj) not in backend._lookup_pin_leases
    assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 0


def test_claimed_cpu_pin_release_can_retry_after_failure(cache_case, monkeypatch):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    assert backend.pin(key)
    prefetched = asyncio.run(backend.batched_get_non_blocking("A", [key]))
    _complete_prefetch(engine, [(key, prefetched[0])])
    future = engine.event_manager.get_event_future(EventType.LOADING, "A")
    setattr(future, PREFETCH_PIN_OWNERSHIP_ATTR, {key: True})
    assert engine.retrieve(cache_case.tokens[:CHUNK_SIZE], req_id="A").all()
    original = obj.unpin
    attempts = 0

    def fail_once():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("unpin failed")
        original()

    monkeypatch.setattr(obj, "unpin", fail_once)
    with pytest.raises(RuntimeError, match="Failed to retire"):
        engine.lookup_unpin("A")
    assert obj.metadata.pin_count == 1 and obj.get_ref_count() == 2
    assert backend._lookup_pin_leases[id(obj)][0].active
    engine.lookup_unpin("A")
    assert obj.metadata.pin_count == 0 and obj.get_ref_count() == 1
    assert id(obj) not in backend._lookup_pin_leases


def test_cpu_deferred_removal_reaps_after_direct_unpin(cache_case):
    backend = cache_case.backend
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    assert backend.pin(key)
    assert backend.request_remove_if_owned(key, obj)
    assert backend.contains(key)
    obj.unpin()
    backend.reap_deferred_removals()
    assert not backend.contains(key)
    assert obj.get_ref_count() == 0


def test_cpu_deferred_removal_does_not_remove_replacement(cache_case):
    backend = cache_case.backend
    key, old = cache_case.keys[0], cache_case.memory_objs[0]
    new = create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1]))
    assert backend.pin(key)
    old.ref_count_up()
    assert backend.request_remove_if_owned(key, old)
    with backend.cpu_lock:
        assert backend.hot_cache.pop(key) is old
        old.ref_count_down()  # The old cache entry gives up its reference.
        backend.hot_cache[key] = new
    backend.reap_deferred_removals()
    assert backend.hot_cache[key] is new and new.get_ref_count() == 1
    assert not backend.has_deferred_removals()
    old.unpin()
    old.ref_count_down()
    assert backend.remove(key)
    assert new.get_ref_count() == 0


def test_close_waits_for_independent_cpu_pin_before_deferred_removal(cache_case):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    engine.config.enable_pd = True
    engine.remove_after_retrieve = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    for key in cache_case.keys:
        assert backend.pin(key)
        assert backend.pin(key)
    prefetched = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))
    assert engine.retrieve(cache_case.tokens, req_id="A").all()
    engine.storage_manager.close = MagicMock()
    with pytest.raises(RuntimeError, match="CPU removals are pinned"):
        engine.close()
    engine.storage_manager.close.assert_not_called()
    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    assert backend.has_deferred_removals()
    for key in cache_case.keys:
        assert backend.unpin(key)
    assert not backend.has_deferred_removals()
    engine.close()
    engine.storage_manager.close.assert_called_once()
    _assert_counts(cache_case.memory_objs, [0, 0, 0], refs=0)


@pytest.mark.parametrize("backend_type", [PDBackend, PDBackendAsync])
@pytest.mark.parametrize("retire_during_copy", [False, True])
def test_repeatable_pd_lease_removes_owner_by_identity(
    cache_case, backend_type, retire_during_copy
):
    engine = cache_case.engine
    engine.async_loading = True
    engine.config.enable_pd = True
    engine.config.pd_backend_mode = "sync" if backend_type is PDBackend else "async"
    engine.remove_after_retrieve = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    key = cache_case.keys[0]
    obj = create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1]))
    backend = backend_type.__new__(backend_type)
    backend.data_lock = threading.Lock()
    backend.data = {key: obj}
    engine.storage_manager.storage_backends = OrderedDict([("PDBackend", backend)])
    obj.ref_count_up()  # Prefetch event owns a separate reference.
    _complete_prefetch(engine, [(key, obj)])
    future = engine.event_manager.get_event_future(EventType.LOADING, "A")
    setattr(future, PREFETCH_PIN_OWNERSHIP_ATTR, {key: False})
    if retire_during_copy:

        def retire_during_transfer(*args, **kwargs):
            engine.lookup_unpin("A")
            assert key not in backend.data
            assert obj.get_ref_count() == 1

        cache_case.connector.batched_to_gpu.side_effect = retire_during_transfer
        assert engine.retrieve(cache_case.tokens[:CHUNK_SIZE], req_id="A").all()
    else:
        for _ in range(2):
            assert engine.retrieve(cache_case.tokens[:CHUNK_SIZE], req_id="A").all()
        assert obj.get_ref_count() == 2 and backend.data[key] is obj
        engine.lookup_unpin("A")
    assert key not in backend.data
    assert obj.get_ref_count() == 0


@pytest.mark.parametrize("backend_type", [PDBackend, PDBackendAsync])
def test_repeatable_pd_lease_does_not_remove_replacement(cache_case, backend_type):
    engine = cache_case.engine
    engine.async_loading = True
    engine.config.enable_pd = True
    engine.remove_after_retrieve = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    key = cache_case.keys[0]
    old = create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1]))
    new = create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1]))
    backend = backend_type.__new__(backend_type)
    backend.data_lock = threading.Lock()
    backend.data = {key: old}
    engine.storage_manager.storage_backends = OrderedDict([("PDBackend", backend)])
    old.ref_count_up()
    _complete_prefetch(engine, [(key, old)])
    future = engine.event_manager.get_event_future(EventType.LOADING, "A")
    setattr(future, PREFETCH_PIN_OWNERSHIP_ATTR, {key: False})
    assert engine.retrieve(cache_case.tokens[:CHUNK_SIZE], req_id="A").all()
    old.ref_count_down()  # Model the old backend owner releasing on replacement.
    backend.data[key] = new
    engine.lookup_unpin("A")
    assert old.get_ref_count() == 0
    assert backend.data[key] is new and new.get_ref_count() == 1
    backend.data.clear()
    new.ref_count_down()


@pytest.mark.parametrize("fail_extra_ref", [False, True])
def test_repeatable_lease_handles_duplicate_key_and_positions(
    cache_case, monkeypatch, fail_extra_ref
):
    engine = cache_case.engine
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    key = cache_case.keys[0]
    obj = cache_case.memory_objs[0]
    assert cache_case.backend.pin(key)
    assert cache_case.backend.pin(key)
    prefetched = asyncio.run(
        cache_case.backend.batched_get_non_blocking("A", [key, key])
    )
    _complete_prefetch(engine, list(zip([key, key], prefetched, strict=True)))
    monkeypatch.setattr(
        engine.token_database,
        "process_tokens",
        lambda **kwargs: iter(
            [(0, CHUNK_SIZE, key), (CHUNK_SIZE, 2 * CHUNK_SIZE, key)]
        ),
    )
    if fail_extra_ref:
        original = obj.ref_count_up
        calls = 0

        def fail_on_extra_reference():
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("extra ref failure")
            original()

        monkeypatch.setattr(obj, "ref_count_up", fail_on_extra_reference)
        with pytest.raises(RuntimeError, match="extra ref failure"):
            engine.retrieve(cache_case.tokens[: 2 * CHUNK_SIZE], req_id="A")
        cache_case.connector.batched_to_gpu.assert_not_called()
    else:
        for _ in range(2):
            result = engine.retrieve(cache_case.tokens[: 2 * CHUNK_SIZE], req_id="A")
            assert result.tolist() == [True] * (2 * CHUNK_SIZE)
        assert cache_case.connector.batched_to_gpu.call_count == 2
    assert obj.get_ref_count() == 3 and obj.metadata.pin_count == 2
    engine.lookup_unpin("A")
    assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 0


def test_repeatable_lease_old_epoch_cleanup_keeps_new_epoch(cache_case):
    engine = cache_case.engine
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    for epoch in (1, 2):
        for key in cache_case.keys:
            assert cache_case.backend.pin(key)
        prefetched = asyncio.run(
            cache_case.backend.batched_get_non_blocking("A", cache_case.keys)
        )
        _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))
        future = engine.event_manager.get_event_future(EventType.LOADING, "A")
        setattr(future, LOADING_EPOCH_ATTR, epoch)
        result = engine.retrieve(cache_case.tokens, req_id="A", lookup_epoch=epoch)
        assert result.tolist() == [True] * len(cache_case.tokens)
    engine.cleanup_memory_objs("A", epoch=1)
    _assert_counts(cache_case.memory_objs, [1, 1, 1], refs=2)
    result = engine.retrieve(cache_case.tokens, req_id="A", lookup_epoch=2)
    assert result.tolist() == [True] * len(cache_case.tokens)
    engine.lookup_unpin("A", epoch=2)
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


def test_engine_close_retires_injected_lease(cache_case):
    engine = cache_case.engine
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    for key in cache_case.keys:
        assert cache_case.backend.pin(key)
    prefetched = asyncio.run(
        cache_case.backend.batched_get_non_blocking("A", cache_case.keys)
    )
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))
    assert engine.retrieve(cache_case.tokens, req_id="A").all()
    engine.storage_manager = MagicMock()
    engine.close()
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


def test_engine_close_rejects_ongoing_prefetch_and_retries(cache_case):
    engine = cache_case.engine
    engine._repeat_retrieval_leases = RetrievalLeases()
    engine.storage_manager = MagicMock()
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        assert engine.event_manager.add_event(EventType.LOADING, "A", future)[0]
        with pytest.raises(RuntimeError, match="prefetch events are ongoing"):
            engine.close()
        engine.storage_manager.close.assert_not_called()
        assert engine.event_manager.get_event_status(EventType.LOADING, "A") == (
            EventStatus.ONGOING
        )
        future.set_result([])
        engine.event_manager.update_event_status(
            EventType.LOADING, "A", EventStatus.DONE
        )
        engine.close()
        engine.storage_manager.close.assert_called_once()
        assert engine.event_manager.get_event_status(EventType.LOADING, "A") == (
            EventStatus.NOT_FOUND
        )
    finally:
        loop.close()


def test_engine_close_reclaims_unclaimed_event_and_existing_lease(cache_case):
    engine, backend = cache_case.engine, cache_case.backend
    engine._repeat_retrieval_leases = RetrievalLeases()
    for key in cache_case.keys[:2]:
        assert backend.pin(key)
        assert backend.pin(key)
    prefetched = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys[:2]))
    assert engine._repeat_retrieval_leases.publish(
        "other", 1, [(cache_case.keys[0], prefetched[0], True)]
    )
    _complete_prefetch(engine, [(cache_case.keys[1], prefetched[1])])
    engine.storage_manager = MagicMock()
    engine.close()
    engine.storage_manager.close.assert_called_once()
    _assert_counts(cache_case.memory_objs, [1, 1, 0])
    assert engine.event_manager.get_event_status(EventType.LOADING, "A") == (
        EventStatus.NOT_FOUND
    )
    for key in cache_case.keys[:2]:
        assert backend.unpin(key)
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


@pytest.mark.parametrize("ending", ["cancel", "close", "retrieve"])
def test_legacy_prefetch_preserves_cpu_pin_identity_until_retirement(
    cache_case, ending
):
    engine, backend = cache_case.engine, cache_case.backend
    manager = engine.storage_manager
    leases = RetrievalLeases()
    engine._repeat_retrieval_leases = leases
    engine.async_loading = True
    manager.config = SimpleNamespace(
        split_metadata_lookup=False, enable_async_loading=True
    )
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager.async_serializer = SimpleNamespace(run=lambda coro, n: coro)
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]

    async def run():
        token = leases.begin_lookup("A", 0)
        assert token is not None
        await manager.async_lookup_and_prefetch(
            "A", [key], [0, CHUNK_SIZE], pin=True, repeat_lookup=(leases, token)
        )
        for _ in range(50):
            if (
                engine.event_manager.get_event_status(EventType.LOADING, "A")
                == EventStatus.DONE
            ):
                break
            await asyncio.sleep(0.001)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "A")
            == EventStatus.DONE
        )
        leases.finish_lookup("A", 0, token)

    asyncio.run(run())
    obj.ref_count_up()
    assert backend.remove(key, force=True)
    obj.pin()
    if ending == "cancel":
        engine.cleanup_memory_objs("A")
    elif ending == "close":
        engine.storage_manager = MagicMock()
        engine.close()
    else:
        assert engine.retrieve(cache_case.tokens[:CHUNK_SIZE], req_id="A").all()
        engine.lookup_unpin("A")
    assert obj.metadata.pin_count == 1
    assert obj.get_ref_count() == 1
    obj.unpin()
    obj.ref_count_down()


@pytest.mark.parametrize("ending", ["cancel", "close", "retrieve"])
def test_split_prefetch_preserves_cpu_pin_identity_until_retirement(cache_case, ending):
    engine, backend = cache_case.engine, cache_case.backend
    manager = engine.storage_manager
    engine._repeat_retrieval_leases = RetrievalLeases()
    engine.async_loading = True
    manager.config = SimpleNamespace(
        split_metadata_lookup=True, enable_async_loading=True
    )
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager._tier_active_epochs = {}
    manager._schedule_tier_drain = lambda: None
    manager.async_serializer = SimpleNamespace(run=lambda coro, n: coro)
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]

    async def run():
        await manager.async_lookup_and_prefetch(
            "A",
            [key],
            [0, CHUNK_SIZE],
            pin=True,
            epoch=1,
            retain_cpu_pin_leases=True,
        )
        item = manager.tier_queue.take_next_fitting(lambda _: True)
        assert item is not None
        manager._launch_tier_get(*item)
        for _ in range(50):
            if (
                engine.event_manager.get_event_status(EventType.LOADING, "A")
                == EventStatus.DONE
            ):
                break
            await asyncio.sleep(0.001)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "A")
            == EventStatus.DONE
        )

    asyncio.run(run())
    obj.ref_count_up()
    assert backend.remove(key, force=True)
    obj.pin()
    if ending == "cancel":
        engine.cleanup_memory_objs("A", epoch=1)
    elif ending == "close":
        engine.storage_manager = MagicMock()
        engine.close()
    else:
        assert engine.retrieve(
            cache_case.tokens[:CHUNK_SIZE], req_id="A", lookup_epoch=1
        ).all()
        engine.lookup_unpin("A", epoch=1)
    assert obj.metadata.pin_count == 1
    assert obj.get_ref_count() == 1
    obj.unpin()
    obj.ref_count_down()


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("ending", ["cancel", "close", "retrieve"])
def test_duplicate_cpu_prefetch_pins_keep_per_result_identity(
    cache_case, split, ending
):
    engine, backend = cache_case.engine, cache_case.backend
    manager = engine.storage_manager
    tracker = RetrievalLeases()
    engine._repeat_retrieval_leases = tracker
    engine.async_loading = True
    manager.config = SimpleNamespace(
        split_metadata_lookup=split, enable_async_loading=True
    )
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager._tier_active_epochs = {}
    manager._schedule_tier_drain = lambda: None
    manager.async_serializer = SimpleNamespace(run=lambda coro, n: coro)
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]

    async def run():
        token = None if split else tracker.begin_lookup("A", 1)
        kwargs = (
            {"retain_cpu_pin_leases": True}
            if split
            else {"repeat_lookup": (tracker, token)}
        )
        await manager.async_lookup_and_prefetch(
            "A",
            [key, key],
            [0, CHUNK_SIZE, 2 * CHUNK_SIZE],
            pin=True,
            epoch=1,
            **kwargs,
        )
        if split:
            item = manager.tier_queue.take_next_fitting(lambda _: True)
            assert item is not None
            manager._launch_tier_get(*item)
        for _ in range(50):
            if (
                engine.event_manager.get_event_status(EventType.LOADING, "A")
                == EventStatus.DONE
            ):
                break
            await asyncio.sleep(0.001)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "A")
            == EventStatus.DONE
        )
        if token is not None:
            tracker.finish_lookup("A", 1, token)

    asyncio.run(run())
    assert obj.metadata.pin_count == 2 and obj.get_ref_count() == 3
    obj.ref_count_up()
    assert backend.remove(key, force=True)
    obj.pin()
    if ending == "cancel":
        engine.cleanup_memory_objs("A", epoch=1)
    elif ending == "close":
        engine.storage_manager = MagicMock()
        engine.close()
    else:
        assert engine.retrieve(
            cache_case.tokens[:CHUNK_SIZE], req_id="A", lookup_epoch=1
        ).all()
        assert engine.retrieve(
            cache_case.tokens[:CHUNK_SIZE], req_id="A", lookup_epoch=1
        ).all()
        engine.lookup_unpin("A", epoch=1)
    assert obj.metadata.pin_count == 1 and obj.get_ref_count() == 1
    obj.unpin()
    obj.ref_count_down()


def test_duplicate_prefetch_pin_failure_retries_each_entry(cache_case, monkeypatch):
    engine, backend = cache_case.engine, cache_case.backend
    engine._repeat_retrieval_leases = RetrievalLeases()
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    assert backend.pin(key)  # Separate request.
    count, pins = asyncio.run(
        backend.batched_async_contains_with_pin_lease("A", [key, key])
    )
    assert count == 2
    objects = asyncio.run(
        backend.batched_get_non_blocking(
            "A", [key, key], {"lookup_pin_lease": pins, "retain_lookup_pin_lease": True}
        )
    )
    entries = [
        PrefetchEntry(key, value, pin) for value, pin in zip(objects, pins, strict=True)
    ]
    _complete_prefetch(engine, entries)
    original = obj.unpin
    calls = 0

    def fail_once():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("injected duplicate pin release failure")
        original()

    monkeypatch.setattr(obj, "unpin", fail_once)
    engine.cleanup_memory_objs("A")
    assert [pin.active for pin in pins] == [True, False]
    assert obj.metadata.pin_count == 2 and obj.get_ref_count() == 2
    engine.cleanup_memory_objs("A")
    assert [pin.active for pin in pins] == [False, False]
    assert obj.metadata.pin_count == 1 and obj.get_ref_count() == 1
    engine.cleanup_memory_objs("A")
    assert calls == 3
    assert backend.unpin(key)


def test_duplicate_prefetch_tail_releases_only_its_own_pin(cache_case):
    engine, backend = cache_case.engine, cache_case.backend
    manager = engine.storage_manager
    engine._repeat_retrieval_leases = RetrievalLeases()
    manager.config = SimpleNamespace(
        split_metadata_lookup=False, enable_async_loading=True
    )
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    count, pins = asyncio.run(
        backend.batched_async_contains_with_pin_lease("A", [key] * 3)
    )
    assert count == 3
    objects = asyncio.run(
        backend.batched_get_non_blocking(
            "A", [key] * 3, {"lookup_pin_lease": pins, "retain_lookup_pin_lease": True}
        )
    )
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result(
            [
                [
                    PrefetchEntry(key, value, pin)
                    for value, pin in zip(objects, pins, strict=True)
                ]
            ]
        )
        assert engine.event_manager.add_event(EventType.LOADING, "A", future)[0]
        manager.prefetch_all_done_callback(
            future, "A", [0, 4, 8], [2], keys_per_chunk=2
        )
        assert obj.metadata.pin_count == 2 and obj.get_ref_count() == 3
        assert [pin.active for pin in pins] == [True, True, False]
        engine.cleanup_memory_objs("A")
        assert obj.metadata.pin_count == 0 and obj.get_ref_count() == 1
    finally:
        loop.close()


def test_engine_close_retries_unclaimed_event_release(cache_case, monkeypatch):
    engine, backend = cache_case.engine, cache_case.backend
    engine._repeat_retrieval_leases = RetrievalLeases()
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    assert backend.pin(key)
    assert backend.pin(key)
    prefetched = asyncio.run(backend.batched_get_non_blocking("A", [key]))
    _complete_prefetch(engine, [(key, prefetched[0])])
    other_key, other_obj = cache_case.keys[1], cache_case.memory_objs[1]
    assert backend.pin(other_key)
    other_prefetched = asyncio.run(backend.batched_get_non_blocking("B", [other_key]))
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result([[(other_key, other_prefetched[0])]])
        assert engine.event_manager.add_event(EventType.LOADING, "B", future)[0]
        engine.event_manager.update_event_status(
            EventType.LOADING, "B", EventStatus.DONE
        )
    finally:
        loop.close()
    original_unpin = obj.unpin
    calls = 0

    def fail_once():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("unpin unavailable")
        original_unpin()

    monkeypatch.setattr(obj, "unpin", fail_once)
    engine.storage_manager = MagicMock()
    with pytest.raises(RuntimeError, match="Failed to retire"):
        engine.close()
    engine.storage_manager.close.assert_not_called()
    assert obj.get_ref_count() == 2 and obj.metadata.pin_count == 2
    assert (
        engine.event_manager.get_event_status(EventType.LOADING, "B")
        == EventStatus.DONE
    )
    engine.close()
    engine.storage_manager.close.assert_called_once()
    assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 1
    assert backend.unpin(key)
    assert obj.metadata.pin_count == 0
    assert other_obj.get_ref_count() == 1 and other_obj.metadata.pin_count == 0


def test_cancel_unclaimed_event_retries_failed_pin_release(cache_case, monkeypatch):
    engine, backend = cache_case.engine, cache_case.backend
    engine._repeat_retrieval_leases = RetrievalLeases()
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    assert backend.pin(key)
    prefetched = asyncio.run(backend.batched_get_non_blocking("A", [key]))
    _complete_prefetch(engine, [(key, prefetched[0])])
    original = obj.unpin
    calls = 0

    def fail_once():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("injected release failure")
        original()

    monkeypatch.setattr(obj, "unpin", fail_once)
    engine.cleanup_memory_objs("A")
    assert obj.metadata.pin_count == 1 and obj.get_ref_count() == 2
    assert ("A", 0) in engine._repeat_retrieval_leases._retiring
    engine.cleanup_memory_objs("A")
    assert obj.metadata.pin_count == 0 and obj.get_ref_count() == 1
    assert ("A", 0) not in engine._repeat_retrieval_leases._retiring
    engine.cleanup_memory_objs("A")
    assert calls == 2


def test_injected_lease_cancel_before_retrieve_releases_event(cache_case):
    engine = cache_case.engine
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    for key in cache_case.keys:
        assert cache_case.backend.pin(key)
    prefetched = asyncio.run(
        cache_case.backend.batched_get_non_blocking("A", cache_case.keys)
    )
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))
    engine.cleanup_memory_objs("A")
    assert engine.retrieve(cache_case.tokens, req_id="A").tolist() == [False] * len(
        cache_case.tokens
    )
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


def test_split_second_get_start_failure_cancels_first_and_finishes_tracking(
    cache_case, monkeypatch
):
    backend, manager = cache_case.backend, cache_case.engine.storage_manager
    tracker = RetrievalLeases()
    manager.config = SimpleNamespace(
        split_metadata_lookup=True, enable_async_loading=True
    )
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    monkeypatch.setattr(manager, "_send_tier_ack", lambda *_args: None)
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    count, pins = asyncio.run(backend.batched_async_contains_with_pin_lease("A", [key]))
    assert count == 1
    other = MagicMock()
    tiers = [
        TierRead(
            backend=backend, keys=[key], num_chunks=1, cum_chunk_lengths=[0, CHUNK_SIZE]
        ),
        TierRead(
            backend=other, keys=[], num_chunks=1, cum_chunk_lengths=[0, CHUNK_SIZE]
        ),
    ]
    load = TierLoad(
        num_chunks=2,
        tiers=tiers,
        cum_chunk_lengths_total=[0, CHUNK_SIZE, 2 * CHUNK_SIZE],
        tier_expected_chunks=[1, 1],
        keys_per_chunk=1,
        epoch=1,
        lookup_pin_leases={backend: pins},
        shutdown_leases=tracker,
    )
    assert manager.tier_queue.note_lookup("A", 2 * CHUNK_SIZE, load)[0]
    assert manager.tier_queue.take_next_fitting(lambda _: True) is not None
    tasks = []

    def schedule(*_args):
        if tasks:
            raise RuntimeError("second tier startup failed")

        async def wait_forever():
            await asyncio.Event().wait()

        task = asyncio.create_task(wait_forever())
        tasks.append(task)
        return task

    monkeypatch.setattr(manager, "_schedule_prefetch_get", schedule)

    async def run():
        with pytest.raises(RuntimeError, match="second tier startup failed"):
            manager._launch_tier_get("A", load)
        for _ in range(10):
            await asyncio.sleep(0)
            if tracker._background == 0:
                break
        assert tasks[0].cancelled()
        assert tracker._background == 0

    asyncio.run(run())
    tracker.stop_and_wait(timeout=0)
    assert not pins[0].active and obj.metadata.pin_count == 0
    assert not manager.tier_queue.is_reading("A")


@pytest.mark.parametrize("cancel_count", [1, 2])
def test_cancelled_disk_get_waits_for_internal_read_and_reclaims_buffer(
    cache_case, monkeypatch, cancel_count
):
    backend = object.__new__(LocalDiskBackend)
    backend.local_cpu_backend = cache_case.backend
    backend._lifecycle_condition = threading.Condition()
    backend._active_prefetches = 0
    backend._close_started = False
    obj = create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1]))
    obj.pin()

    async def run():
        entered, proceed = asyncio.Event(), asyncio.Event()

        async def delayed_read(_lookup_id, _keys, _leases):
            entered.set()
            await proceed.wait()
            return [obj]

        monkeypatch.setattr(backend, "_batched_get_with_leases", delayed_read)
        task = asyncio.create_task(
            backend.batched_get_non_blocking("A", cache_case.keys[:1])
        )
        await asyncio.wait_for(entered.wait(), 3)
        for _ in range(cancel_count):
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert obj.metadata.pin_count == 1 and obj.get_ref_count() == 1
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert obj.metadata.pin_count == 0 and obj.get_ref_count() == 0


@pytest.mark.parametrize("fail_reference_release", [False, True])
def test_split_start_failure_reclaims_completed_cpu_result(
    cache_case, monkeypatch, fail_reference_release
):
    backend, manager = cache_case.backend, cache_case.engine.storage_manager
    tracker = RetrievalLeases()
    manager.config = SimpleNamespace(
        split_metadata_lookup=True, enable_async_loading=True
    )
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    monkeypatch.setattr(manager, "_send_tier_ack", lambda *_args: None)
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    assert backend.pin(key)  # A separate request.
    count, pins = asyncio.run(backend.batched_async_contains_with_pin_lease("A", [key]))
    assert count == 1
    first = TierRead(
        backend=backend, keys=[key], num_chunks=1, cum_chunk_lengths=[0, CHUNK_SIZE]
    )
    second = TierRead(
        backend=MagicMock(), keys=[], num_chunks=1, cum_chunk_lengths=[0, CHUNK_SIZE]
    )
    load = TierLoad(
        num_chunks=2,
        tiers=[first, second],
        cum_chunk_lengths_total=[0, CHUNK_SIZE, 2 * CHUNK_SIZE],
        tier_expected_chunks=[1, 1],
        keys_per_chunk=1,
        epoch=1,
        lookup_pin_leases={backend: pins},
        retain_cpu_pin_leases=True,
        shutdown_leases=tracker,
    )
    assert manager.tier_queue.note_lookup("A", 2 * CHUNK_SIZE, load)[0]
    assert manager.tier_queue.take_next_fitting(lambda _: True) is not None
    calls = 0

    def schedule(*_args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second tier startup failed")
        obj.ref_count_up()
        future = asyncio.get_running_loop().create_future()
        future.set_result([obj])
        return future

    monkeypatch.setattr(manager, "_schedule_prefetch_get", schedule)

    original_release = obj.ref_count_down
    release_attempts = 0

    def release_once_fails():
        nonlocal release_attempts
        release_attempts += 1
        if fail_reference_release and release_attempts == 1:
            raise RuntimeError("injected reference release failure")
        return original_release()

    monkeypatch.setattr(obj, "ref_count_down", release_once_fails)

    async def run():
        with pytest.raises(RuntimeError, match="second tier startup failed"):
            manager._launch_tier_get("A", load)
        for _ in range(10):
            await asyncio.sleep(0)
            if tracker._background == 0:
                break
        assert tracker._background == 0

    asyncio.run(run())
    if fail_reference_release:
        assert manager._prefetch_release_queue.pending_count() == 1
        assert obj.get_ref_count() == 2 and obj.metadata.pin_count == 1
        assert manager.retry_prefetch_releases()
    assert release_attempts == (2 if fail_reference_release else 1)
    assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 1
    assert not pins[0].active
    assert backend.unpin(key)


def test_aggregate_task_creation_failure_closes_coroutine(cache_case, monkeypatch):
    manager = cache_case.engine.storage_manager
    observed = []

    def fail_create(coroutine):
        observed.append(coroutine)
        raise RuntimeError("injected task creation failure")

    monkeypatch.setattr(asyncio, "create_task", fail_create)
    with pytest.raises(RuntimeError, match="injected task creation failure"):
        manager._aggregate_prefetch([], [])
    assert len(observed) == 1
    assert inspect.getcoroutinestate(observed[0]) == inspect.CORO_CLOSED


def test_split_aggregate_creation_failure_cancels_get_and_finishes_tracking(
    cache_case, monkeypatch
):
    backend, manager = cache_case.backend, cache_case.engine.storage_manager
    tracker = RetrievalLeases()
    manager.config = SimpleNamespace(
        split_metadata_lookup=True, enable_async_loading=True
    )
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager.async_serializer = SimpleNamespace(run=lambda coro, n: coro)
    monkeypatch.setattr(manager, "_send_tier_ack", lambda *_args: None)
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    count, pins = asyncio.run(backend.batched_async_contains_with_pin_lease("A", [key]))
    assert count == 1
    tier = TierRead(
        backend=backend, keys=[key], num_chunks=1, cum_chunk_lengths=[0, CHUNK_SIZE]
    )
    load = TierLoad(
        num_chunks=1,
        tiers=[tier],
        cum_chunk_lengths_total=[0, CHUNK_SIZE],
        tier_expected_chunks=[1],
        keys_per_chunk=1,
        epoch=1,
        lookup_pin_leases={backend: pins},
        retain_cpu_pin_leases=True,
        shutdown_leases=tracker,
    )
    assert manager.tier_queue.note_lookup("A", CHUNK_SIZE, load)[0]
    assert manager.tier_queue.take_next_fitting(lambda _: True) is not None
    started = []
    original_schedule = manager._schedule_prefetch_get

    def schedule(*args):
        task = original_schedule(*args)
        started.append(task)
        return task

    def fail_aggregate(*_args):
        raise RuntimeError("injected aggregate creation failure")

    monkeypatch.setattr(manager, "_schedule_prefetch_get", schedule)
    monkeypatch.setattr(manager, "_aggregate_prefetch", fail_aggregate)

    async def run():
        with pytest.raises(RuntimeError, match="aggregate creation failure"):
            manager._launch_tier_get("A", load)
        for _ in range(10):
            await asyncio.sleep(0)
            if tracker._background == 0:
                break
        assert started[0].cancelled()
        assert tracker._background == 0

    asyncio.run(run())
    tracker.stop_and_wait(timeout=0)
    assert not pins[0].active and obj.metadata.pin_count == 0
    assert obj.get_ref_count() == 1
    assert not manager.tier_queue.is_reading("A")


@pytest.mark.parametrize("after_registration", [False, True])
def test_split_event_registration_failure_reclaims_prefetch(
    cache_case, monkeypatch, after_registration
):
    engine, backend = cache_case.engine, cache_case.backend
    manager = engine.storage_manager
    tracker = RetrievalLeases()
    manager.config = SimpleNamespace(
        split_metadata_lookup=True, enable_async_loading=True
    )
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager.async_serializer = SimpleNamespace(run=lambda coro, n: coro)
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    manager._schedule_tier_drain = lambda: None
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    count, pins = asyncio.run(backend.batched_async_contains_with_pin_lease("A", [key]))
    assert count == 1
    tier = TierRead(
        backend=backend, keys=[key], num_chunks=1, cum_chunk_lengths=[0, CHUNK_SIZE]
    )
    load = TierLoad(
        num_chunks=1,
        tiers=[tier],
        cum_chunk_lengths_total=[0, CHUNK_SIZE],
        tier_expected_chunks=[1],
        keys_per_chunk=1,
        epoch=1,
        lookup_pin_leases={backend: pins},
        retain_cpu_pin_leases=True,
        shutdown_leases=tracker,
    )
    assert manager.tier_queue.note_lookup("A", CHUNK_SIZE, load)[0]
    assert manager.tier_queue.take_next_fitting(lambda _: True) is not None
    original_register = manager._register_prefetch_event

    def fail_register(*args, **kwargs):
        if after_registration:
            original_register(*args, **kwargs)
        raise RuntimeError("injected event registration failure")

    monkeypatch.setattr(manager, "_register_prefetch_event", fail_register)

    async def run():
        with pytest.raises(RuntimeError, match="event registration failure"):
            manager._launch_tier_get("A", load)
        for _ in range(50):
            await asyncio.sleep(0)
            if tracker._background == 0:
                break
        assert tracker._background == 0

    asyncio.run(run())
    assert (
        engine.event_manager.get_event_status(EventType.LOADING, "A")
        == EventStatus.NOT_FOUND
    )
    assert not pins[0].active and obj.metadata.pin_count == 0
    assert obj.get_ref_count() == 1
    assert not manager.tier_queue.is_reading("A")


def test_split_get_start_and_ack_failure_finishes_background(cache_case, monkeypatch):
    backend, manager = cache_case.backend, cache_case.engine.storage_manager
    tracker = RetrievalLeases()
    manager.config = SimpleNamespace(
        split_metadata_lookup=True, enable_async_loading=True
    )
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager.async_serializer = None
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    count, pins = asyncio.run(backend.batched_async_contains_with_pin_lease("A", [key]))
    assert count == 1
    tier = TierRead(
        backend=backend, keys=[key], num_chunks=1, cum_chunk_lengths=[0, CHUNK_SIZE]
    )
    load = TierLoad(
        num_chunks=1,
        tiers=[tier],
        cum_chunk_lengths_total=[0, CHUNK_SIZE],
        tier_expected_chunks=[1],
        keys_per_chunk=1,
        epoch=1,
        lookup_pin_leases={backend: pins},
        retain_cpu_pin_leases=True,
        shutdown_leases=tracker,
    )
    assert manager.tier_queue.note_lookup("A", CHUNK_SIZE, load)[0]
    assert manager.tier_queue.take_next_fitting(lambda _: True) is not None

    def fail_ack(*_args):
        raise RuntimeError("injected ack failure")

    monkeypatch.setattr(manager, "_send_tier_ack", fail_ack)

    async def run():
        with pytest.raises(RuntimeError, match="Async serializer is not initialized"):
            manager._launch_tier_get("A", load)

    asyncio.run(run())
    assert tracker._background == 0
    tracker.stop_and_wait(timeout=0)
    assert not pins[0].active and obj.metadata.pin_count == 0
    assert not manager.tier_queue.is_reading("A")


def test_close_waits_for_split_prefetch_completion_callback(cache_case, monkeypatch):
    engine, backend = cache_case.engine, cache_case.backend
    manager = engine.storage_manager
    tracker = RetrievalLeases()
    engine._repeat_retrieval_leases = tracker
    manager.config = SimpleNamespace(
        split_metadata_lookup=True, enable_async_loading=True
    )
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager._tier_active_epochs = {}
    manager._schedule_tier_drain = lambda: None
    manager.async_serializer = SimpleNamespace(run=lambda coro, n: coro)
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    manager.close = MagicMock()
    manager.loop = asyncio.new_event_loop()
    monkeypatch.setattr(engine, "_drain_after_host_return", lambda: None)
    entered, proceed = threading.Event(), threading.Event()
    original_callback = manager.prefetch_all_done_callback

    def blocked_callback(*args, **kwargs):
        entered.set()
        assert proceed.wait(5)
        return original_callback(*args, **kwargs)

    monkeypatch.setattr(manager, "prefetch_all_done_callback", blocked_callback)
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    count, pins = asyncio.run(backend.batched_async_contains_with_pin_lease("A", [key]))
    assert count == 1
    tier = TierRead(
        backend=backend, keys=[key], num_chunks=1, cum_chunk_lengths=[0, CHUNK_SIZE]
    )
    load = TierLoad(
        num_chunks=1,
        tiers=[tier],
        cum_chunk_lengths_total=[0, CHUNK_SIZE],
        tier_expected_chunks=[1],
        keys_per_chunk=1,
        epoch=1,
        lookup_pin_leases={backend: pins},
        retain_cpu_pin_leases=True,
        shutdown_leases=tracker,
    )
    assert manager.tier_queue.note_lookup("A", CHUNK_SIZE, load)[0]
    item = manager.tier_queue.take_next_fitting(lambda _: True)
    assert item is not None
    loop_thread = threading.Thread(target=manager.loop.run_forever, daemon=True)
    loop_thread.start()
    failures = []

    def close_engine():
        try:
            engine.close()
        except BaseException as exc:
            failures.append(exc)

    try:
        manager.loop.call_soon_threadsafe(manager._launch_tier_get, *item)
        assert entered.wait(5)
        close_thread = threading.Thread(target=close_engine)
        close_thread.start()
        for _ in range(100):
            with tracker._lock:
                if tracker._closing:
                    break
            threading.Event().wait(0.01)
        assert tracker._closing
        manager.close.assert_not_called()
        proceed.set()
        close_thread.join(5)
        assert not close_thread.is_alive()
        assert not failures
        manager.close.assert_called_once()
        assert obj.metadata.pin_count == 0 and obj.get_ref_count() == 1
    finally:
        proceed.set()
        manager.loop.call_soon_threadsafe(manager.loop.stop)
        loop_thread.join(5)
        manager.loop.close()


@pytest.mark.parametrize("fail_first", [False, True])
def test_close_releases_waiting_cpu_tier_with_retry(
    cache_case, monkeypatch, fail_first
):
    engine, backend = cache_case.engine, cache_case.backend
    manager = engine.storage_manager
    engine._repeat_retrieval_leases = RetrievalLeases()
    manager.config = SimpleNamespace(
        split_metadata_lookup=True, enable_async_loading=True
    )
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager.close = MagicMock()
    monkeypatch.setattr(engine, "_drain_after_host_return", lambda: None)
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    count, pins = asyncio.run(backend.batched_async_contains_with_pin_lease("A", [key]))
    assert count == 1
    tier = TierRead(
        backend=backend, keys=[key], num_chunks=1, cum_chunk_lengths=[0, CHUNK_SIZE]
    )
    load = TierLoad(
        num_chunks=1,
        tiers=[tier],
        cum_chunk_lengths_total=[0, CHUNK_SIZE],
        tier_expected_chunks=[1],
        keys_per_chunk=1,
        epoch=1,
        lookup_pin_leases={backend: pins},
        retain_cpu_pin_leases=True,
    )
    assert manager.tier_queue.note_lookup("A", CHUNK_SIZE, load)[0]
    original = obj.unpin
    calls = 0

    def unpin():
        nonlocal calls
        calls += 1
        if fail_first and calls == 1:
            raise RuntimeError("injected queued unpin failure")
        original()

    monkeypatch.setattr(obj, "unpin", unpin)
    if fail_first:
        with pytest.raises(RuntimeError, match="queued tier pins"):
            engine.close()
        manager.close.assert_not_called()
        assert manager.tier_queue.has_waiting()
        assert pins[0].active and obj.metadata.pin_count == 1
    engine.close()
    manager.close.assert_called_once()
    assert not manager.tier_queue.has_waiting()
    assert not pins[0].active and obj.metadata.pin_count == 0
    assert calls == 1 + int(fail_first)


def test_close_waits_for_split_metadata_lookup_before_queue(cache_case, monkeypatch):
    engine, backend = cache_case.engine, cache_case.backend
    manager = engine.storage_manager
    engine._repeat_retrieval_leases = RetrievalLeases()
    manager.config = SimpleNamespace(
        split_metadata_lookup=True, enable_async_loading=True
    )
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager._tier_active_epochs = {}
    manager._schedule_tier_drain = lambda: None
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    manager.loop = asyncio.new_event_loop()
    entered, proceed, closed = threading.Event(), threading.Event(), threading.Event()
    original_contains = backend.batched_async_contains_with_pin_lease

    async def delayed_contains(*args):
        result = await original_contains(*args)
        entered.set()
        assert await asyncio.to_thread(proceed.wait, 5)
        return result

    monkeypatch.setattr(
        backend, "batched_async_contains_with_pin_lease", delayed_contains
    )
    monkeypatch.setattr(manager, "close", closed.set)
    monkeypatch.setattr(engine, "_drain_after_host_return", lambda: None)
    loop_thread = threading.Thread(target=manager.loop.run_forever, daemon=True)
    loop_thread.start()
    close_errors = []

    def close_engine():
        try:
            engine.close()
        except BaseException as exc:
            close_errors.append(exc)

    try:
        engine.async_lookup_and_prefetch(
            "A", tokens=cache_case.tokens, pin=True, epoch=1
        )
        assert entered.wait(5)
        close_thread = threading.Thread(target=close_engine)
        close_thread.start()
        for _ in range(100):
            with engine._repeat_retrieval_leases._lock:
                if engine._repeat_retrieval_leases._closing:
                    break
            threading.Event().wait(0.01)
        assert engine._repeat_retrieval_leases._closing
        assert not closed.is_set()
        proceed.set()
        close_thread.join(5)
        assert not close_thread.is_alive()
        assert not close_errors
        assert closed.is_set()
        assert not manager.tier_queue.has_waiting()
        _assert_counts(cache_case.memory_objs, [0, 0, 0])
    finally:
        proceed.set()
        manager.loop.call_soon_threadsafe(manager.loop.stop)
        loop_thread.join(5)
        manager.loop.close()


def test_legacy_lookup_cancelled_before_event_registration(cache_case, monkeypatch):
    engine, backend = cache_case.engine, cache_case.backend
    manager = engine.storage_manager
    engine.async_loading = True
    leases = RetrievalLeases()
    engine._repeat_retrieval_leases = leases
    manager.config = SimpleNamespace(
        split_metadata_lookup=False, enable_async_loading=True
    )
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager.async_serializer = SimpleNamespace(run=lambda coro, n: coro)
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    manager.loop = asyncio.new_event_loop()
    entered, proceed, released, finished, callback_done = (
        threading.Event() for _ in range(5)
    )
    original_contains = backend.batched_async_contains_with_pin_lease
    original_release = manager._release_prefetch_result
    original_finish = leases.finish_lookup
    original_finish_event = leases.finish_lookup_event

    async def delayed_contains(*args):
        result = await original_contains(*args)
        entered.set()
        assert await asyncio.to_thread(proceed.wait, 5)
        return result

    def record_release(results, *args):
        has_objects = any(bool(tier) for tier in results)
        original_release(results, *args)
        if has_objects:
            released.set()

    def record_finish(*args):
        original_finish(*args)
        finished.set()

    def record_finish_event(*args):
        original_finish_event(*args)
        callback_done.set()

    monkeypatch.setattr(
        backend, "batched_async_contains_with_pin_lease", delayed_contains
    )
    monkeypatch.setattr(manager, "_release_prefetch_result", record_release)
    monkeypatch.setattr(leases, "finish_lookup", record_finish)
    monkeypatch.setattr(leases, "finish_lookup_event", record_finish_event)
    thread = threading.Thread(target=manager.loop.run_forever, daemon=True)
    thread.start()
    try:
        engine.async_lookup_and_prefetch("A", tokens=cache_case.tokens, pin=True)
        assert entered.wait(5)
        engine.cleanup_memory_objs("A")
        proceed.set()
        assert finished.wait(5)
        assert released.wait(5)
        assert callback_done.wait(5)
        _assert_counts(cache_case.memory_objs, [0, 0, 0])
        assert not leases._pending
        assert engine.event_manager.get_event_status(EventType.LOADING, "A") == (
            EventStatus.NOT_FOUND
        )
    finally:
        proceed.set()
        manager.loop.call_soon_threadsafe(manager.loop.stop)
        thread.join(timeout=5)
        manager.loop.close()


def test_legacy_lookup_scheduling_failure_clears_pending_token(cache_case, monkeypatch):
    engine = cache_case.engine
    engine.async_loading = True
    leases = RetrievalLeases()
    engine._repeat_retrieval_leases = leases
    engine.storage_manager.config = SimpleNamespace(
        split_metadata_lookup=False, enable_async_loading=True
    )
    engine.storage_manager._tier_state_lock = threading.RLock()
    engine.storage_manager.loop = MagicMock()
    monkeypatch.setattr(
        cache_engine_module.asyncio,
        "run_coroutine_threadsafe",
        MagicMock(side_effect=RuntimeError("schedule failed")),
    )
    with pytest.raises(RuntimeError, match="schedule failed"):
        engine.async_lookup_and_prefetch("A", tokens=cache_case.tokens, pin=True)
    assert not leases._pending
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


@pytest.mark.parametrize("stage", ["contains", "get"])
def test_close_waits_for_legacy_lookup_and_prefetch_callback(
    cache_case, monkeypatch, stage
):
    engine, backend = cache_case.engine, cache_case.backend
    manager = engine.storage_manager
    engine.async_loading = True
    leases = RetrievalLeases()
    engine._repeat_retrieval_leases = leases
    manager.config = SimpleNamespace(
        split_metadata_lookup=False, enable_async_loading=True
    )
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager.async_serializer = SimpleNamespace(run=lambda coro, n: coro)
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    manager.loop = asyncio.new_event_loop()
    manager.close = MagicMock()
    entered, proceed = threading.Event(), threading.Event()
    original_contains = backend.batched_async_contains_with_pin_lease
    original_get = backend.batched_get_non_blocking

    async def delayed_contains(*args):
        result = await original_contains(*args)
        if stage == "contains":
            entered.set()
            assert await asyncio.to_thread(proceed.wait, 5)
        return result

    async def delayed_get(*args, **kwargs):
        result = await original_get(*args, **kwargs)
        if stage == "get":
            entered.set()
            assert await asyncio.to_thread(proceed.wait, 5)
        return result

    monkeypatch.setattr(
        backend, "batched_async_contains_with_pin_lease", delayed_contains
    )
    monkeypatch.setattr(backend, "batched_get_non_blocking", delayed_get)
    loop_thread = threading.Thread(target=manager.loop.run_forever, daemon=True)
    closer = threading.Thread(target=engine.close)
    loop_thread.start()
    try:
        engine.async_lookup_and_prefetch("A", tokens=cache_case.tokens, pin=True)
        assert entered.wait(5)
        closer.start()
        with leases._condition:
            assert leases._condition.wait_for(lambda: leases._closing, timeout=5)
        manager.close.assert_not_called()
        proceed.set()
        closer.join(timeout=5)
        assert not closer.is_alive()
        manager.close.assert_called_once()
        _assert_counts(cache_case.memory_objs, [0, 0, 0])
        assert not leases._pending
        assert engine.event_manager.get_event_status(EventType.LOADING, "A") == (
            EventStatus.NOT_FOUND
        )
    finally:
        proceed.set()
        if closer.ident is not None:
            closer.join(timeout=5)
        manager.loop.call_soon_threadsafe(manager.loop.stop)
        loop_thread.join(timeout=5)
        manager.loop.close()


@pytest.mark.parametrize("fails", [False, True])
def test_legacy_lookup_coroutine_completion_clears_token(
    cache_case, monkeypatch, fails
):
    engine = cache_case.engine
    engine.async_loading = True
    leases = RetrievalLeases()
    engine._repeat_retrieval_leases = leases
    manager = engine.storage_manager
    manager.config = SimpleNamespace(
        split_metadata_lookup=False, enable_async_loading=True
    )
    manager._tier_state_lock = threading.RLock()
    manager.loop = asyncio.new_event_loop()
    finished = threading.Event()
    original_finish = leases.finish_lookup

    async def complete(*args, **kwargs):
        if fails:
            raise RuntimeError("lookup failed")

    def record_finish(*args):
        original_finish(*args)
        finished.set()

    monkeypatch.setattr(manager, "async_lookup_and_prefetch", complete)
    monkeypatch.setattr(leases, "finish_lookup", record_finish)
    thread = threading.Thread(target=manager.loop.run_forever, daemon=True)
    thread.start()
    try:
        engine.async_lookup_and_prefetch("A", tokens=cache_case.tokens, pin=True)
        assert finished.wait(5)
        assert not leases._pending
        _assert_counts(cache_case.memory_objs, [0, 0, 0])
    finally:
        manager.loop.call_soon_threadsafe(manager.loop.stop)
        thread.join(timeout=5)
        manager.loop.close()


@pytest.mark.parametrize("sync_fails", [False, True])
def test_repeatable_lease_holds_borrow_until_device_sync(
    cache_case, monkeypatch, sync_fails
):
    engine = cache_case.engine
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    for key in cache_case.keys:
        assert cache_case.backend.pin(key)
    prefetched = asyncio.run(
        cache_case.backend.batched_get_non_blocking("A", cache_case.keys)
    )
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))
    monkeypatch.setattr(engine, "_capture_failed_transfer_devices", lambda: ("gpu",))
    events = []

    def copy(*args, **kwargs):
        events.append("copy")
        engine.lookup_unpin("A")
        _assert_counts(cache_case.memory_objs, [0, 0, 0], refs=2)

    attempts = 0

    def synchronize(devices):
        nonlocal attempts
        attempts += 1
        events.append("sync")
        assert devices == ("gpu",)
        _assert_counts(cache_case.memory_objs, [0, 0, 0], refs=2)
        if sync_fails and attempts <= 2:
            raise RuntimeError("device busy")

    cache_case.connector.batched_to_gpu.side_effect = copy
    monkeypatch.setattr(engine, "_synchronize_failed_transfer", synchronize)
    if sync_fails:
        with pytest.raises(RuntimeError, match="device busy"):
            engine.retrieve(cache_case.tokens, req_id="A")
        assert len(engine._failed_transfers) == 1
        _assert_counts(cache_case.memory_objs, [0, 0, 0], refs=2)
        assert engine._reclaim_failed_transfers()
        assert events == ["copy", "sync", "sync", "sync"]
    else:
        assert engine.retrieve(cache_case.tokens, req_id="A").all()
        assert events == ["copy", "sync"]
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


def test_close_waits_for_active_repeatable_retrieve(cache_case):
    engine = cache_case.engine
    engine.async_loading = True
    leases = RetrievalLeases()
    engine._repeat_retrieval_leases = leases
    for key in cache_case.keys:
        assert cache_case.backend.pin(key)
    prefetched = asyncio.run(
        cache_case.backend.batched_get_non_blocking("A", cache_case.keys)
    )
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))
    engine.storage_manager = MagicMock()
    entered = threading.Event()
    release = threading.Event()
    result = []

    def copy(*args, **kwargs):
        entered.set()
        assert release.wait(5)

    def read():
        result.append(engine.retrieve(cache_case.tokens, req_id="A"))

    cache_case.connector.batched_to_gpu.side_effect = copy
    reader = threading.Thread(target=read)
    closer = threading.Thread(target=engine.close)
    try:
        reader.start()
        assert entered.wait(5)
        closer.start()
        with leases._condition:
            assert leases._condition.wait_for(lambda: leases._closing, timeout=5)
        engine.storage_manager.close.assert_not_called()
        with pytest.raises(RuntimeError, match="closing"):
            engine.retrieve(cache_case.tokens, req_id="other")
        release.set()
        reader.join(timeout=5)
        closer.join(timeout=5)
        assert not reader.is_alive() and not closer.is_alive()
        assert len(result) == 1 and result[0].all()
        engine.storage_manager.close.assert_called_once()
        _assert_counts(cache_case.memory_objs, [0, 0, 0])
    finally:
        release.set()
        reader.join(timeout=5)
        if closer.ident is not None:
            closer.join(timeout=5)


def test_close_retries_quarantined_repeatable_transfer(cache_case, monkeypatch):
    engine = cache_case.engine
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    for key in cache_case.keys:
        assert cache_case.backend.pin(key)
    prefetched = asyncio.run(
        cache_case.backend.batched_get_non_blocking("A", cache_case.keys)
    )
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))
    engine.storage_manager = MagicMock()
    monkeypatch.setattr(engine, "_capture_failed_transfer_devices", lambda: ("gpu",))
    sync = MagicMock(side_effect=RuntimeError("device busy"))
    monkeypatch.setattr(engine, "_synchronize_failed_transfer", sync)
    with pytest.raises(RuntimeError, match="device busy"):
        engine.retrieve(cache_case.tokens, req_id="A")
    with pytest.raises(RuntimeError, match="failed device transfers"):
        engine.close()
    engine.storage_manager.close.assert_not_called()
    with pytest.raises(RuntimeError, match="closing"):
        engine.retrieve(cache_case.tokens, req_id="A")
    sync.side_effect = None
    engine.close()
    engine.storage_manager.close.assert_called_once()
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


def test_close_from_storage_event_loop_rejects_without_deadlock(cache_case):
    engine = cache_case.engine
    leases = RetrievalLeases()
    engine._repeat_retrieval_leases = leases
    token = leases.begin_lookup("A", 0)
    assert token is not None
    loop = asyncio.new_event_loop()
    engine.storage_manager = MagicMock()
    engine.storage_manager.loop = loop
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    async def close_on_loop():
        engine.close()

    try:
        future = asyncio.run_coroutine_threadsafe(close_on_loop(), loop)
        with pytest.raises(RuntimeError, match="storage event loop"):
            future.result(timeout=5)
        assert not leases._closing
        with leases.read_operation():
            pass
        engine.storage_manager.close.assert_not_called()
        leases.finish_lookup("A", 0, token)
        engine.close()
        engine.storage_manager.close.assert_called_once()
    finally:
        leases.finish_lookup("A", 0, token)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


def test_engine_close_timeout_preserves_storage_for_retry(cache_case):
    engine = cache_case.engine
    leases = RetrievalLeases()
    engine._repeat_retrieval_leases = leases
    token = leases.begin_lookup("A", 0)
    assert token is not None
    engine.config.blocking_timeout_secs = 0
    engine.storage_manager = MagicMock()
    with pytest.raises(TimeoutError, match="retrieval work"):
        engine.close()
    engine.storage_manager.close.assert_not_called()
    assert leases._pending[("A", 0)] is token
    leases.finish_lookup("A", 0, token)
    engine.close()
    engine.storage_manager.close.assert_called_once()


def test_async_retrieve_only_consumes_matching_lookup_epoch(cache_case):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    for key in cache_case.keys:
        assert backend.pin(key)
    prefetched = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))
    future = engine.event_manager.get_event_future(EventType.LOADING, "A")
    setattr(future, LOADING_EPOCH_ATTR, 2)

    assert not engine.retrieve(cache_case.tokens, req_id="A", lookup_epoch=1).any()
    engine.cleanup_memory_objs("A", epoch=1)
    assert engine.event_manager.get_event_future(EventType.LOADING, "A") is future
    _assert_counts(cache_case.memory_objs, [1, 1, 1], refs=2)
    assert engine.retrieve(cache_case.tokens, req_id="A", lookup_epoch=2).all()
    _assert_counts(cache_case.memory_objs, [0, 0, 0])
    assert "lookup_epoch" not in cache_case.connector.batched_to_gpu.call_args.kwargs


@pytest.mark.parametrize("owns_pin", [False, True])
@pytest.mark.parametrize("after_first", [False, True])
def test_async_retrieve_releases_prefetch_when_token_processing_fails(
    cache_case, monkeypatch, owns_pin, after_first
):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    for key in cache_case.keys:
        assert backend.pin(key)  # A different request's pin.
        if owns_pin:
            assert backend.pin(key)
    prefetched = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))
    future = engine.event_manager.get_event_future(EventType.LOADING, "A")
    setattr(
        future, PREFETCH_PIN_OWNERSHIP_ATTR, dict.fromkeys(cache_case.keys, owns_pin)
    )
    original_chunks = list(
        engine.token_database.process_tokens(tokens=cache_case.tokens)
    )

    def fail_processing(**_kwargs):
        if after_first:
            yield original_chunks[0]
        raise RuntimeError("injected token processing failure")

    monkeypatch.setattr(engine.token_database, "process_tokens", fail_processing)
    drain = MagicMock()
    monkeypatch.setattr(engine, "_drain_after_host_return", drain)
    with pytest.raises(RuntimeError, match="injected token processing failure"):
        engine.retrieve(cache_case.tokens, req_id="A")
    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    cache_case.connector.batched_to_gpu.assert_not_called()
    drain.assert_called_once()
    engine.cleanup_memory_objs("A")
    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    for key in cache_case.keys:
        assert backend.unpin(key)


@pytest.mark.parametrize("owns_pin", [False, True])
@pytest.mark.parametrize("synchronize_later", [False, True])
def test_copy_failure_releases_only_after_device_synchronization(
    cache_case, monkeypatch, owns_pin, synchronize_later
):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    for key in cache_case.keys:
        assert backend.pin(key)  # Another request's pin.
        if owns_pin:
            assert backend.pin(key)
    objs = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, objs, strict=True)))
    future = engine.event_manager.get_event_future(EventType.LOADING, "A")
    setattr(
        future, PREFETCH_PIN_OWNERSHIP_ATTR, dict.fromkeys(cache_case.keys, owns_pin)
    )
    sync = MagicMock(
        side_effect=[RuntimeError("device busy"), None] if synchronize_later else None
    )
    monkeypatch.setattr(engine, "_synchronize_failed_transfer", sync)
    cache_case.connector.batched_to_gpu.side_effect = RuntimeError("copy failed")

    with pytest.raises(RuntimeError, match="copy failed"):
        engine.retrieve(cache_case.tokens, req_id="A")
    if synchronize_later:
        _assert_counts(cache_case.memory_objs, [2 if owns_pin else 1] * 3, refs=2)
        assert len(engine._failed_transfers) == 1
    else:
        _assert_counts(cache_case.memory_objs, [1, 1, 1])
    engine.lookup_unpin("A")
    engine.lookup_unpin("A")
    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    assert not engine._failed_transfers
    assert sync.call_count == (2 if synchronize_later else 1)
    for key in cache_case.keys:
        assert backend.unpin(key)


def test_broadcast_failure_releases_prefetch_after_sync(cache_case, monkeypatch):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    engine.save_only_first_rank = True
    engine.broadcast_stream = MagicMock()
    monkeypatch.setattr(
        cache_engine_module.torch_dev, "stream", lambda _: nullcontext()
    )
    monkeypatch.setattr(engine, "_synchronize_failed_transfer", MagicMock())
    monkeypatch.setattr(
        engine,
        "_broadcast_or_receive_memory_objs",
        MagicMock(side_effect=RuntimeError("broadcast failed")),
    )
    for key in cache_case.keys:
        assert backend.pin(key)
    objs = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, objs, strict=True)))
    with pytest.raises(RuntimeError, match="broadcast failed"):
        engine.retrieve(cache_case.tokens, req_id="A")
    _assert_counts(cache_case.memory_objs, [0, 0, 0])
    cache_case.connector.batched_to_gpu.assert_not_called()


def test_sync_copy_failure_keeps_lookup_pins_until_unpin(cache_case, monkeypatch):
    engine = cache_case.engine
    assert engine.lookup(cache_case.tokens, lookup_id="A", pin=True) == len(
        cache_case.tokens
    )
    monkeypatch.setattr(engine, "_synchronize_failed_transfer", MagicMock())
    cache_case.connector.batched_to_gpu.side_effect = RuntimeError("copy failed")
    with pytest.raises(RuntimeError, match="copy failed"):
        engine.retrieve(cache_case.tokens, req_id="A")
    _assert_counts(cache_case.memory_objs, [1, 1, 1])
    engine.lookup_unpin("A")
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


def test_engine_does_not_close_allocator_when_failed_transfer_cannot_sync(
    cache_case, monkeypatch
):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    for key in cache_case.keys:
        assert backend.pin(key)
    objs = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, objs, strict=True)))
    synchronize = MagicMock(side_effect=RuntimeError("device unavailable"))
    monkeypatch.setattr(engine, "_synchronize_failed_transfer", synchronize)
    cache_case.connector.batched_to_gpu.side_effect = RuntimeError("copy failed")
    with pytest.raises(RuntimeError, match="copy failed"):
        engine.retrieve(cache_case.tokens, req_id="A")
    with pytest.raises(RuntimeError, match="Cannot close engine"):
        engine.close()
    _assert_counts(cache_case.memory_objs, [1, 1, 1], refs=2)
    assert len(engine._failed_transfers) == 1
    synchronize.side_effect = None
    engine.lookup_unpin("A")
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


def test_failed_transfer_retries_original_devices_not_cleanup_thread_device(
    cache_case, monkeypatch
):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    for key in cache_case.keys:
        assert backend.pin(key)
    objs = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, objs, strict=True)))
    current = [2]
    sync = MagicMock(side_effect=[None, RuntimeError("device busy")])
    device_api = SimpleNamespace(current_device=lambda: current[0], synchronize=sync)
    monkeypatch.setattr(cache_engine_module, "torch_device_type", "cuda")
    monkeypatch.setattr(cache_engine_module, "torch_dev", device_api)
    engine.gpu_connector.device = torch.device("cuda:1")
    engine.gpu_connector.load_stream = SimpleNamespace(device=torch.device("cuda:1"))
    cache_case.connector.batched_to_gpu.side_effect = RuntimeError("copy failed")

    with pytest.raises(RuntimeError, match="copy failed"):
        engine.retrieve(cache_case.tokens, req_id="A")
    _assert_counts(cache_case.memory_objs, [1, 1, 1], refs=2)
    assert [str(item.args[0]) for item in sync.call_args_list] == ["cuda:1", "cuda:2"]
    current[0] = 3
    sync.side_effect = None
    sync.reset_mock()
    engine.lookup_unpin("A")
    assert [str(item.args[0]) for item in sync.call_args_list] == ["cuda:1", "cuda:2"]
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


@pytest.mark.parametrize("reason", ["unknown", "different_device_type"])
def test_unknown_failed_transfer_device_keeps_objects(cache_case, monkeypatch, reason):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    for key in cache_case.keys:
        assert backend.pin(key)
    objs = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, objs, strict=True)))
    current_device = MagicMock(
        side_effect=RuntimeError("unknown device") if reason == "unknown" else None,
        return_value=0,
    )
    device_api = SimpleNamespace(current_device=current_device, synchronize=MagicMock())
    monkeypatch.setattr(cache_engine_module, "torch_device_type", "cuda")
    monkeypatch.setattr(cache_engine_module, "torch_dev", device_api)
    if reason == "different_device_type":
        engine.gpu_connector.device = "xpu:0"
    cache_case.connector.batched_to_gpu.side_effect = RuntimeError("copy failed")
    with pytest.raises(RuntimeError, match="copy failed"):
        engine.retrieve(cache_case.tokens, req_id="A")
    engine.lookup_unpin("A")
    _assert_counts(cache_case.memory_objs, [1, 1, 1], refs=2)
    assert len(engine._failed_transfers) == 1
    device_api.synchronize.assert_not_called()
    # The fixture explicitly disposes its CPU test objects after this assertion.


@pytest.mark.parametrize("received_pins", [0, 1])
def test_passive_retrieve_keeps_received_object_cleanup(
    cache_case: _CacheCase,
    monkeypatch: pytest.MonkeyPatch,
    received_pins: int,
) -> None:
    """Passive ranks still release their temporary broadcast object's pin and ref.

    Args:
        cache_case: Engine whose broadcast transport is replaced by CPU operations.
        monkeypatch: Substitutes only device/transport boundaries, not token cleanup.
        received_pins: Temporary transport pin acquired on the received object.
    """
    engine = cache_case.engine
    engine.save_only_first_rank = True
    engine.metadata.worker_id = 1
    engine.broadcast_stream = MagicMock()
    device = MagicMock()
    device.stream.return_value = nullcontext()
    device.device_count.return_value = 1
    monkeypatch.setattr(cache_engine_module, "torch_dev", device)
    monkeypatch.setattr(cache_engine_module, "torch_device_type", "cpu")
    metadata = cache_case.memory_objs[0].metadata.to_dict()
    engine.broadcast_object_fn = MagicMock(side_effect=[1, (0, 4, metadata)])

    def copy_received_objects(
        memory_objs: list[MemoryObj],
        starts: list[int],
        ends: list[int],
        **kwargs: object,
    ) -> None:
        """Model a transport pin while observing the real broadcast-created object.

        Args:
            memory_objs: Temporary received objects passed to the GPU connector.
            starts: Start token offsets supplied by retrieve.
            ends: End token offsets supplied by retrieve.
            **kwargs: Connector options; req_id identifies this passive request.
        """
        assert starts == [0] and ends == [CHUNK_SIZE]
        assert kwargs == {"req_id": "passive"}
        _assert_counts(memory_objs, [0])
        for _ in range(received_pins):
            memory_objs[0].pin()
        _assert_counts(memory_objs, [received_pins])

    cache_case.connector.batched_to_gpu.side_effect = copy_received_objects

    assert engine.retrieve(cache_case.tokens, req_id="passive").tolist() == (
        [True] * 4 + [False] * 8
    )

    cache_case.connector.batched_to_gpu.assert_called_once()
    received = cast(
        list[MemoryObj], cache_case.connector.batched_to_gpu.call_args.args[0]
    )
    assert received[0] is not cache_case.memory_objs[0]
    _assert_counts(received, [0], refs=0)
    _assert_counts(cache_case.memory_objs, [0, 0, 0])


@pytest.mark.parametrize("pd_mode", ["sync", "async"])
def test_remove_after_retrieve_preserves_pd_ref_cleanup(
    cache_case: _CacheCase,
    monkeypatch: pytest.MonkeyPatch,
    pd_mode: Literal["sync", "async"],
) -> None:
    """PD removal keeps exactly one final reference release in either backend mode.

    Args:
        cache_case: Engine using real token processing and storage routing.
        monkeypatch: Replaces only PD-specific get/remove semantics, without transport.
        pd_mode: Sync removal leaves ref release to retrieve; async removal owns it.
    """
    engine = cache_case.engine
    engine.config.enable_pd = True
    engine.config.pd_backend_mode = pd_mode
    engine.remove_after_retrieve = True
    # PD's blocking get returns its existing buffer without a new reference.
    get_spy = MagicMock(side_effect=cache_case.backend.hot_cache.get)
    monkeypatch.setattr(cache_case.backend, "get_blocking", get_spy)

    def remove_buffer(key: CacheEngineKey) -> bool:
        """Model PD buffer deletion, including async removal's reference release."""
        memory_obj = cache_case.backend.hot_cache.pop(key)
        if pd_mode == "async":
            memory_obj.ref_count_down()
        return True

    remove_spy = MagicMock(side_effect=remove_buffer)
    monkeypatch.setattr(cache_case.backend, "remove", remove_spy)

    assert engine.retrieve(cache_case.tokens, req_id="pd").all()

    assert remove_spy.call_args_list == [call(key) for key in cache_case.keys]
    _assert_counts(cache_case.memory_objs, [0, 0, 0], refs=0)
    assert not engine.lookup_pins


def test_repeatable_lease_same_key_across_tiers_keeps_each_owner(
    cache_case, monkeypatch
):
    engine = cache_case.engine
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    key = cache_case.keys[0]
    first, second = cache_case.memory_objs[:2]
    for obj in (first, second):
        obj.pin()  # independent holder
        obj.pin()  # this prefetch result
        obj.ref_count_up()
    loop = asyncio.new_event_loop()
    try:
        future = loop.create_future()
        future.set_result(
            [[PrefetchEntry(key, first, True)], [PrefetchEntry(key, second, True)]]
        )
        assert engine.event_manager.add_event(EventType.LOADING, "A", future)[0]
        engine.event_manager.update_event_status(
            EventType.LOADING, "A", EventStatus.DONE
        )
    finally:
        loop.close()
    monkeypatch.setattr(
        engine.token_database,
        "process_tokens",
        lambda **kwargs: iter([(0, CHUNK_SIZE, key)]),
    )
    for _ in range(2):
        assert engine.retrieve(cache_case.tokens[:CHUNK_SIZE], req_id="A").all()
    assert cache_case.connector.batched_to_gpu.call_count == 2
    assert all(
        call.args[0] == [second]
        for call in cache_case.connector.batched_to_gpu.call_args_list
    )
    assert [obj.get_ref_count() for obj in (first, second)] == [2, 2]
    assert [obj.metadata.pin_count for obj in (first, second)] == [2, 2]
    engine.lookup_unpin("A")
    assert [obj.get_ref_count() for obj in (first, second)] == [1, 1]
    assert [obj.metadata.pin_count for obj in (first, second)] == [1, 1]


def test_configured_repeat_retrieval_uses_engine_constructor(cache_case, monkeypatch):
    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.extra_config = {"experimental_repeat_retrieval": True}
    engine = LMCacheEngine(
        config,
        original.metadata,
        original.token_database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    assert isinstance(engine._repeat_retrieval_leases, RetrievalLeases)
    engine.storage_manager = original.storage_manager
    monkeypatch.setattr(engine.storage_manager, "close", MagicMock())
    for key in cache_case.keys:
        assert cache_case.backend.pin(key)
    prefetched = asyncio.run(
        cache_case.backend.batched_get_non_blocking("A", cache_case.keys)
    )
    _complete_prefetch(engine, list(zip(cache_case.keys, prefetched, strict=True)))
    for _ in range(2):
        assert engine.retrieve(cache_case.tokens, req_id="A").all()
    assert cache_case.connector.batched_to_gpu.call_count == 2
    _assert_counts(cache_case.memory_objs, [1, 1, 1], refs=2)
    engine.lookup_unpin("A")
    _assert_counts(cache_case.memory_objs, [0, 0, 0])
    engine.close()
    engine.storage_manager.close.assert_called_once()


@pytest.mark.parametrize(
    "field,value",
    [
        ("enable_async_loading", False),
        ("local_cpu", False),
        ("enable_blending", True),
        ("enable_pd", True),
        ("gds_path", "/tmp/gds"),
        ("gds_path", ""),
        ("maru_path", "/tmp/maru"),
        ("maru_path", ""),
        ("remote_url", "rediss://unsupported"),
        ("remote_url", ""),
        ("storage_plugins", ["plugin"]),
        ("remote_storage_plugins", ["plugin"]),
    ],
)
def test_repeat_retrieval_rejects_unvalidated_modes(cache_case, field, value):
    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.extra_config = {"experimental_repeat_retrieval": True}
    setattr(config, field, value)
    with pytest.raises(ValueError, match="experimental_repeat_retrieval"):
        LMCacheEngine(
            config,
            original.metadata,
            original.token_database,
            cache_case.connector,
            MagicMock(),
            MagicMock(),
        )


@pytest.mark.parametrize("value", ["true", 1, None])
def test_repeat_retrieval_rejects_nonboolean_config(cache_case, value):
    original = cache_case.engine
    config = copy.copy(original.config)
    config.extra_config = {"experimental_repeat_retrieval": value}
    with pytest.raises(ValueError, match="must be a boolean"):
        LMCacheEngine(
            config,
            original.metadata,
            original.token_database,
            cache_case.connector,
            MagicMock(),
            MagicMock(),
        )


def test_repeat_retrieval_remains_disabled_for_synchronous_config(cache_case):
    assert cache_case.engine._repeat_retrieval_leases is None


def test_repeat_retrieval_rejects_nixl_storage(cache_case):
    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.extra_config = {
        "experimental_repeat_retrieval": True,
        "enable_nixl_storage": True,
    }
    with pytest.raises(ValueError, match="experimental_repeat_retrieval"):
        LMCacheEngine(
            config,
            original.metadata,
            original.token_database,
            cache_case.connector,
            MagicMock(),
            MagicMock(),
        )


def test_configured_repeat_retrieval_with_real_legacy_cpu_prefetch(
    cache_case, monkeypatch
):
    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.extra_config = {"experimental_repeat_retrieval": True}
    engine = LMCacheEngine(
        config,
        original.metadata,
        original.token_database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    manager = original.storage_manager
    engine.storage_manager = manager
    manager.config = config
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager.async_serializer = SimpleNamespace(run=lambda coro, n: coro)
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    manager.loop = asyncio.new_event_loop()
    monkeypatch.setattr(manager, "close", MagicMock())
    thread = threading.Thread(target=manager.loop.run_forever, daemon=True)
    thread.start()
    try:
        engine.async_lookup_and_prefetch("A", tokens=cache_case.tokens, pin=True)
        for _ in range(500):
            if engine.event_manager.get_event_status(EventType.LOADING, "A") == (
                EventStatus.DONE
            ):
                break
            threading.Event().wait(0.01)
        assert engine.event_manager.get_event_status(EventType.LOADING, "A") == (
            EventStatus.DONE
        )
        for _ in range(2):
            assert engine.retrieve(cache_case.tokens, req_id="A").all()
        assert cache_case.connector.batched_to_gpu.call_count == 2
        engine.lookup_unpin("A")
        _assert_counts(cache_case.memory_objs, [0, 0, 0])
        engine.close()
        manager.close.assert_called_once()
        manager.async_lookup_server.send_response_to_scheduler.assert_called_once_with(
            "A", len(cache_case.tokens), epoch=0
        )
    finally:
        manager.loop.call_soon_threadsafe(manager.loop.stop)
        thread.join(5)
        manager.loop.close()


def test_configured_repeat_retrieval_with_real_split_cpu_prefetch(
    cache_case, monkeypatch
):
    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.split_metadata_lookup = True
    config.extra_config = {"experimental_repeat_retrieval": True}
    engine = LMCacheEngine(
        config,
        original.metadata,
        original.token_database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    manager = original.storage_manager
    engine.storage_manager = manager
    manager.config = config
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager._tier_active_epochs = {}
    manager._tier_drain_task = None
    manager._tier_drain_again = False
    manager.async_serializer = SimpleNamespace(run=lambda coro, n: coro)
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    manager.loop = asyncio.new_event_loop()
    monkeypatch.setattr(manager, "_aligned_chunk_bytes", lambda: None)
    monkeypatch.setattr(manager, "close", MagicMock())
    thread = threading.Thread(target=manager.loop.run_forever, daemon=True)
    thread.start()
    try:
        engine.async_lookup_and_prefetch(
            "A", tokens=cache_case.tokens, pin=True, epoch=9
        )
        for _ in range(500):
            if engine.event_manager.get_event_status(EventType.LOADING, "A") == (
                EventStatus.DONE
            ):
                break
            threading.Event().wait(0.01)
        assert engine.event_manager.get_event_status(EventType.LOADING, "A") == (
            EventStatus.DONE
        )
        for _ in range(2):
            assert engine.retrieve(cache_case.tokens, req_id="A", lookup_epoch=9).all()
        assert cache_case.connector.batched_to_gpu.call_count == 2
        engine.lookup_unpin("A", epoch=9)
        _assert_counts(cache_case.memory_objs, [0, 0, 0])
        engine.close()
        manager.close.assert_called_once()
        assert (
            manager.async_lookup_server.send_response_to_scheduler.call_args_list
            == [
                call("A", len(cache_case.tokens), "lookup", 9),
                call("A", 0, "reading", 9),
                call("A", len(cache_case.tokens), "preloaded", 9),
            ]
        )
    finally:
        manager.loop.call_soon_threadsafe(manager.loop.stop)
        thread.join(5)
        manager.loop.close()


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("fault", [None, "missing", "short"])
def test_repeat_retrieval_with_real_disk_prefetch(
    cache_case, monkeypatch, tmp_path, split, fault
):
    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.split_metadata_lookup = split
    config.extra_config = {"experimental_repeat_retrieval": True}
    engine = LMCacheEngine(
        config,
        original.metadata,
        original.token_database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    manager = original.storage_manager
    engine.storage_manager = manager
    manager.config = config
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager._tier_active_epochs = {}
    manager._tier_drain_task = None
    manager._tier_drain_again = False
    manager.async_serializer = SimpleNamespace(run=lambda coro, n: coro)
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    manager.loop = asyncio.new_event_loop()
    monkeypatch.setattr(manager, "close", MagicMock())
    monkeypatch.setattr(manager, "_aligned_chunk_bytes", lambda: None)
    thread = threading.Thread(target=manager.loop.run_forever, daemon=True)
    thread.start()
    disk = None
    try:
        disk_config = copy.copy(config)
        disk_config.local_disk = str(tmp_path)
        disk_config.max_local_disk_size = 1.0
        disk = LocalDiskBackend(
            disk_config,
            manager.loop,
            cache_case.backend,
            dst_device="cpu",
            metadata=engine.metadata,
        )
        manager.storage_backends = OrderedDict([("LocalDiskBackend", disk)])
        shape = torch.Size([2, CHUNK_SIZE, 1, 1])
        payloads = []
        for index, key in enumerate(cache_case.keys):
            payload = bytes([index + 1]) * (shape.numel() * torch.bfloat16.itemsize)
            payloads.append(payload)
            path = disk._key_to_path(key)
            with open(path, "wb") as stream:
                stream.write(
                    payload[:-1] if index == 1 and fault == "short" else payload
                )
            if index == 1 and fault == "missing":
                os.unlink(path)
            disk.insert_key(
                key,
                size=len(payload),
                shape=shape,
                dtype=torch.bfloat16,
                fmt=MemoryFormat.KV_T2D,
            )
        copies, allocated = [], []
        original_allocate = cache_case.backend.allocate

        def allocate(*args, **kwargs):
            obj = original_allocate(*args, **kwargs)
            if obj is not None:
                allocated.append(obj)
            return obj

        monkeypatch.setattr(cache_case.backend, "allocate", allocate)

        def record_copy(objects, *_args, **_kwargs):
            copies.append([bytes(obj.byte_array) for obj in objects])

        cache_case.connector.batched_to_gpu.side_effect = record_copy
        epoch = 9 if split else 0
        engine.async_lookup_and_prefetch(
            "A", tokens=cache_case.tokens, pin=True, epoch=epoch
        )
        for _ in range(500):
            if engine.event_manager.get_event_status(EventType.LOADING, "A") == (
                EventStatus.DONE
            ):
                break
            threading.Event().wait(0.01)
        assert engine.event_manager.get_event_status(EventType.LOADING, "A") == (
            EventStatus.DONE
        )
        expected_chunks = 3 if fault is None else 1
        expected_tokens = expected_chunks * CHUNK_SIZE
        for _ in range(2):
            mask = engine.retrieve(cache_case.tokens, req_id="A", lookup_epoch=epoch)
            assert mask.tolist() == [True] * expected_tokens + [False] * (
                len(cache_case.tokens) - expected_tokens
            )
        assert copies == [payloads[:expected_chunks]] * 2
        engine.lookup_unpin("A", epoch=epoch)
        assert len(allocated) == 3
        assert [obj.get_ref_count() for obj in allocated] == [0, 0, 0]
        assert [obj.metadata.pin_count for obj in allocated] == [0, 0, 0]
        assert [disk.dict[key].pin_count for key in cache_case.keys] == [0, 0, 0]
        engine.close()
        responses = (
            manager.async_lookup_server.send_response_to_scheduler.call_args_list
        )
        if split:
            assert responses == [
                call("A", len(cache_case.tokens), "lookup", epoch),
                call("A", 0, "reading", epoch),
                call("A", expected_tokens, "preloaded", epoch),
            ]
        else:
            assert responses == [call("A", expected_tokens, epoch=epoch)]
    finally:
        if disk is not None:
            disk.close()
        manager.loop.call_soon_threadsafe(manager.loop.stop)
        thread.join(5)
        manager.loop.close()


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("use_default", [False, True])
def test_configured_repeat_retrieval_initializes_real_disk_manager(
    cache_case, monkeypatch, tmp_path, split, short, use_default
):
    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.split_metadata_lookup = split
    config.local_disk = str(tmp_path)
    config.max_local_disk_size = 1.0
    config.extra_config = {} if use_default else {"experimental_repeat_retrieval": True}
    monkeypatch.setattr(
        LocalCPUBackend,
        "initialize_allocator",
        lambda self, config, metadata: AdHocMemoryAllocator(device="cpu"),
    )
    engine = LMCacheEngine(
        config,
        original.metadata,
        original.token_database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    response = SimpleNamespace(send_response_to_scheduler=MagicMock())
    manager = None
    closed = False
    try:
        engine.post_init(async_lookup_server=response)
        manager = engine.storage_manager
        assert manager is not None
        disk = manager.storage_backends["LocalDiskBackend"]
        cpu = manager.storage_backends["LocalCPUBackend"]
        assert isinstance(disk, LocalDiskBackend)
        assert isinstance(cpu, LocalCPUBackend)
        assert manager._prefetch_release_queue is cpu.prefetch_release_queue
        shape = torch.Size([2, CHUNK_SIZE, 1, 1])
        payloads = []
        for index, key in enumerate(cache_case.keys):
            payload = bytes([index + 1]) * (shape.numel() * torch.bfloat16.itemsize)
            payloads.append(payload)
            with open(disk._key_to_path(key), "wb") as stream:
                stream.write(payload[:-1] if short and index == 1 else payload)
            disk.insert_key(
                key,
                size=len(payload),
                shape=shape,
                dtype=torch.bfloat16,
                fmt=MemoryFormat.KV_T2D,
            )
        allocated, copies = [], []
        original_allocate = cpu.allocate

        def allocate(*args, **kwargs):
            obj = original_allocate(*args, **kwargs)
            if obj is not None:
                allocated.append(obj)
            return obj

        def record_copy(objects, *_args, **_kwargs):
            copies.append([bytes(obj.byte_array) for obj in objects])

        monkeypatch.setattr(cpu, "allocate", allocate)
        cache_case.connector.batched_to_gpu.side_effect = record_copy
        epoch = 9 if split else 0
        engine.async_lookup_and_prefetch(
            "A", tokens=cache_case.tokens, pin=True, epoch=epoch
        )
        for _ in range(500):
            if engine.event_manager.get_event_status(EventType.LOADING, "A") == (
                EventStatus.DONE
            ):
                break
            threading.Event().wait(0.01)
        assert engine.event_manager.get_event_status(EventType.LOADING, "A") == (
            EventStatus.DONE
        )
        expected_chunks = 1 if short else 3
        expected_tokens = expected_chunks * CHUNK_SIZE
        for _ in range(2):
            mask = engine.retrieve(cache_case.tokens, req_id="A", lookup_epoch=epoch)
            assert mask.tolist() == [True] * expected_tokens + [False] * (
                len(cache_case.tokens) - expected_tokens
            )
        assert copies == [payloads[:expected_chunks]] * 2
        engine.lookup_unpin("A", epoch=epoch)
        assert len(allocated) == 3
        assert [obj.get_ref_count() for obj in allocated] == [0, 0, 0]
        assert [obj.metadata.pin_count for obj in allocated] == [0, 0, 0]
        assert [disk.dict[key].pin_count for key in cache_case.keys] == [0, 0, 0]
        engine.close()
        closed = True
        assert not manager.thread.is_alive()
        if split:
            assert response.send_response_to_scheduler.call_args_list == [
                call("A", len(cache_case.tokens), "lookup", epoch),
                call("A", 0, "reading", epoch),
                call("A", expected_tokens, "preloaded", epoch),
            ]
        else:
            response.send_response_to_scheduler.assert_called_once_with(
                "A", expected_tokens, epoch=epoch
            )
    finally:
        if manager is not None and not closed:
            engine.close()


@pytest.mark.parametrize("action", ["create", "recreate"])
@pytest.mark.parametrize("change", ["remote", "disable", "enable", "invalid_type"])
def test_dynamic_backends_reject_incompatible_repeat_mode(
    cache_case, monkeypatch, action, change
):
    manager = cache_case.engine.storage_manager
    config = copy.copy(cache_case.engine.config)
    config.enable_async_loading = True
    config.extra_config = {"experimental_repeat_retrieval": True}
    manager.config = config
    manager._repeat_retrieval_enabled = True
    manager.manager_lock = threading.Lock()
    manager.metadata = cache_case.engine.metadata
    manager.loop = MagicMock()
    manager.lmcache_worker = None
    backend = MagicMock()
    manager.storage_backends["Existing"] = backend
    factory = MagicMock(return_value=OrderedDict())
    monkeypatch.setattr(storage_manager_module, "CreateStorageBackends", factory)
    if change == "remote":
        config.remote_url = "rediss://unsupported"
    elif change == "disable":
        config.extra_config = {"experimental_repeat_retrieval": False}
    elif change == "enable":
        manager._repeat_retrieval_enabled = False
    else:
        config.extra_config = {"experimental_repeat_retrieval": "true"}
    with pytest.raises(ValueError, match="experimental_repeat_retrieval"):
        if action == "create":
            manager.create_backends()
        else:
            manager.recreate_backend("Existing")
    factory.assert_not_called()
    backend.close.assert_not_called()
    assert manager.storage_backends["Existing"] is backend


def test_dynamic_backends_keep_disabled_mode_behavior(cache_case, monkeypatch):
    manager = cache_case.engine.storage_manager
    config = copy.copy(cache_case.engine.config)
    config.extra_config = {}
    config.remote_url = "redis://localhost"
    manager.config = config
    manager._repeat_retrieval_enabled = False
    manager.manager_lock = threading.Lock()
    manager.metadata = cache_case.engine.metadata
    manager.loop = MagicMock()
    manager.lmcache_worker = None
    factory = MagicMock(return_value=OrderedDict())
    monkeypatch.setattr(storage_manager_module, "CreateStorageBackends", factory)
    assert manager.create_backends() == {}
    factory.assert_called_once()


def test_config_validation_rejects_repeat_without_async():
    config = LMCacheEngineConfig.from_defaults(
        enable_async_loading=False,
        extra_config={"experimental_repeat_retrieval": True},
    )
    with pytest.raises(ValueError, match="experimental_repeat_retrieval"):
        config.validate()


def test_repeat_mode_cannot_change_before_post_init(cache_case, monkeypatch):
    engine = cache_case.engine
    config = copy.copy(engine.config)
    config.enable_async_loading = True
    config.extra_config = {"experimental_repeat_retrieval": True}
    engine.config = config
    factory = MagicMock()
    monkeypatch.setattr(cache_engine_module, "StorageManager", factory)
    with pytest.raises(ValueError, match="cannot change at runtime"):
        engine.post_init()
    factory.assert_not_called()


def test_host_return_notifies_storage_after_deferred_removal():
    engine = LMCacheEngine.__new__(LMCacheEngine)
    storage = MagicMock(spec=StorageManager)
    engine.storage_manager = storage
    engine._repeat_retrieval_leases = object()

    engine._drain_after_host_return()

    assert storage.mock_calls == [
        call.reap_deferred_cpu_removals(),
        call.notify_host_memory_returned(),
    ]
    engine.storage_manager = None
    engine._drain_after_host_return()


def test_cpu_async_leases_do_not_accumulate_sync_lookup_keys(cache_case):
    backend = cache_case.backend
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    marker = cache_case.keys[1]
    backend.keys_in_request = [marker]
    original_pins = obj.metadata.pin_count

    async def run():
        for _ in range(100):
            count, leases = await backend.batched_async_contains_with_pin_lease(
                "r", [key]
            )
            assert count == 1
            backend.release_lookup_pin_lease(leases)
        assert backend.keys_in_request == [marker]
        assert obj.metadata.pin_count == original_pins
        assert not backend._lookup_pin_leases

    asyncio.run(run())


@pytest.mark.parametrize("selection", ["default", "explicit_false"])
def test_local_async_repeat_default_and_explicit_opt_out(cache_case, selection):
    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.extra_config = (
        {} if selection == "default" else {"experimental_repeat_retrieval": False}
    )
    engine = LMCacheEngine(
        config,
        original.metadata,
        original.token_database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    assert (engine._repeat_retrieval_leases is not None) is (selection == "default")


@pytest.mark.parametrize(
    "field,value",
    [
        ("local_cpu", False),
        ("enable_blending", True),
        ("enable_pd", True),
        ("gds_path", "/tmp/gds"),
        ("gds_path", ""),
        ("maru_path", "/tmp/maru"),
        ("maru_path", ""),
        ("remote_url", "rediss://unsupported"),
        ("remote_url", ""),
    ],
)
def test_unvalidated_backends_do_not_auto_enable_repeat(cache_case, field, value):
    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.extra_config = {}
    setattr(config, field, value)
    # First Party
    from lmcache.inprocess.v1.config import validate_repeat_retrieval_config

    assert validate_repeat_retrieval_config(config) is False


@pytest.mark.parametrize("hits", [1, 2])
def test_p2p_real_get_objects_are_repeatable_under_controlled_peer(cache_case, hits):
    # Third Party
    import msgspec

    # First Party
    from lmcache.inprocess.v1.storage_backend.p2p_backend import (
        BatchedLookupAndGetRetMsg,
        P2PBackend,
    )

    engine = cache_case.engine
    engine.async_loading = True
    engine.remove_after_retrieve = False
    engine._repeat_retrieval_leases = RetrievalLeases()
    keys = cache_case.keys[:2]
    objects = [
        create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1])) for _ in keys
    ]
    backend = P2PBackend.__new__(P2PBackend)
    backend.lookup_id_to_peer_mapping = {"A": ("peer", "location")}
    backend._lookup_mapping_lock = threading.Lock()
    backend.config = SimpleNamespace(save_unfull_chunk=False)
    backend.full_size_shapes = [torch.Size([2, CHUNK_SIZE, 1, 1])]
    backend.dtypes = [torch.bfloat16]
    backend.fmt = MemoryFormat.KV_T2D
    backend.local_cpu_backend = SimpleNamespace(allocate=MagicMock(side_effect=objects))
    backend.transfer_channel = SimpleNamespace(
        get_local_mem_indices=lambda objs: list(range(len(objs)))
    )
    backend.peer_init_url = "local"
    backend.max_retry_count = 1

    class Socket:
        async def send(self, _message):
            pass

        async def recv(self):
            return msgspec.msgpack.encode(
                BatchedLookupAndGetRetMsg(num_hit_chunks=hits)
            )

    async def load():
        backend.target_peer_info_mapping = {
            "peer": SimpleNamespace(lookup_lock=asyncio.Lock(), lookup_socket=Socket())
        }
        return await backend.batched_get_non_blocking(
            "A", keys, {"cum_chunk_lengths": [0, CHUNK_SIZE, 2 * CHUNK_SIZE]}
        )

    try:
        prefetched = asyncio.run(load())
        assert prefetched == objects[:hits]
        assert [obj.get_ref_count() for obj in objects] == [1] * hits + [0] * (2 - hits)
        assert [obj.metadata.pin_count for obj in objects] == [1] * hits + [0] * (
            2 - hits
        )
        _complete_prefetch(engine, list(zip(keys[:hits], prefetched, strict=True)))
        tokens = cache_case.tokens[: 2 * CHUNK_SIZE]
        cache_case.connector.batched_to_gpu.reset_mock()
        first = engine.retrieve(tokens, req_id="A")
        second = engine.retrieve(tokens, req_id="A")
        assert torch.equal(first, second)
        assert int(first.sum()) == hits * CHUNK_SIZE
        assert cache_case.connector.batched_to_gpu.call_count == 2
        for transfer in cache_case.connector.batched_to_gpu.call_args_list:
            assert transfer.args[0] == objects[:hits]
        engine.lookup_unpin("A")
        assert [obj.get_ref_count() for obj in objects] == [0, 0]
        assert [obj.metadata.pin_count for obj in objects] == [0, 0]
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("failure", ["socket", "remote"])
def test_p2p_get_failure_reclaims_allocated_objects(cache_case, failure):
    # Third Party
    import msgspec

    # First Party
    from lmcache.inprocess.v1.storage_backend.p2p_backend import (
        P2PBackend,
        P2PErrorCode,
        P2PErrorMsg,
    )

    objects = [create_test_memory_obj() for _ in range(2)]
    backend = P2PBackend.__new__(P2PBackend)
    backend.lookup_id_to_peer_mapping = {"A": ("peer", "location")}
    backend._lookup_mapping_lock = threading.Lock()
    backend.config = SimpleNamespace(save_unfull_chunk=False)
    backend.full_size_shapes = [torch.Size([2, CHUNK_SIZE, 1, 1])]
    backend.dtypes = [torch.bfloat16]
    backend.fmt = MemoryFormat.KV_T2D
    backend.local_cpu_backend = SimpleNamespace(allocate=MagicMock(side_effect=objects))
    backend.transfer_channel = SimpleNamespace(
        get_local_mem_indices=lambda objs: list(range(len(objs)))
    )
    backend.peer_init_url = "local"
    backend.max_retry_count = 1

    class Socket:
        async def send(self, _message):
            if failure == "socket":
                raise RuntimeError("injected send failure")

        async def recv(self):
            return msgspec.msgpack.encode(
                P2PErrorMsg(error_code=P2PErrorCode.P2P_SERVER_ERROR)
            )

    async def load():
        backend.target_peer_info_mapping = {
            "peer": SimpleNamespace(lookup_lock=asyncio.Lock(), lookup_socket=Socket())
        }
        return await backend.batched_get_non_blocking(
            "A",
            cache_case.keys[:2],
            {"cum_chunk_lengths": [0, CHUNK_SIZE, 2 * CHUNK_SIZE]},
        )

    try:
        assert asyncio.run(load()) == []
        assert [obj.get_ref_count() for obj in objects] == [0, 0]
        assert [obj.metadata.pin_count for obj in objects] == [0, 0]
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("peer_result", ["missing", "no_retry", "unexpected", -1, 3, 0])
def test_p2p_rejects_missing_peer_and_invalid_hit_count(cache_case, peer_result):
    # Third Party
    import msgspec

    # First Party
    from lmcache.inprocess.v1.storage_backend.p2p_backend import (
        BatchedLookupAndGetRetMsg,
        BatchedLookupAndPutRetMsg,
        P2PBackend,
    )

    objects = [create_test_memory_obj() for _ in range(2)]
    backend = P2PBackend.__new__(P2PBackend)
    backend.lookup_id_to_peer_mapping = {"A": ("peer", "location")}
    backend._lookup_mapping_lock = threading.Lock()
    backend.config = SimpleNamespace(save_unfull_chunk=False)
    backend.full_size_shapes = [torch.Size([2, CHUNK_SIZE, 1, 1])]
    backend.dtypes = [torch.bfloat16]
    backend.fmt = MemoryFormat.KV_T2D
    backend.local_cpu_backend = SimpleNamespace(allocate=MagicMock(side_effect=objects))
    backend.transfer_channel = SimpleNamespace(
        get_local_mem_indices=lambda values: list(range(len(values)))
    )
    backend.peer_init_url = "local"
    backend.max_retry_count = 0 if peer_result == "no_retry" else 1

    class Socket:
        async def send(self, _message):
            pass

        async def recv(self):
            response = (
                BatchedLookupAndPutRetMsg(num_read_chunks=0)
                if peer_result == "unexpected"
                else BatchedLookupAndGetRetMsg(num_hit_chunks=peer_result)
            )
            return msgspec.msgpack.encode(response)

    async def load():
        backend.target_peer_info_mapping = (
            {}
            if peer_result == "missing"
            else {
                "peer": SimpleNamespace(
                    lookup_lock=asyncio.Lock(), lookup_socket=Socket()
                )
            }
        )
        return await backend.batched_get_non_blocking(
            "A",
            cache_case.keys[:2],
            {"cum_chunk_lengths": [0, CHUNK_SIZE, 2 * CHUNK_SIZE]},
        )

    try:
        assert asyncio.run(load()) == []
        if peer_result in ("missing", "no_retry"):
            backend.local_cpu_backend.allocate.assert_not_called()
        else:
            assert [obj.get_ref_count() for obj in objects] == [0, 0]
            assert [obj.metadata.pin_count for obj in objects] == [0, 0]
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("hits", [1, 2])
@pytest.mark.parametrize("timing", ["normal", "during_transfer"])
def test_repeat_p2p_through_engine_and_storage_manager(
    cache_case, monkeypatch, hits, timing
):
    # Third Party
    import msgspec

    # First Party
    from lmcache.inprocess.v1.cache_controller.message import BatchedP2PLookupRetMsg
    from lmcache.inprocess.v1.storage_backend.p2p_backend import (
        BatchedLookupAndGetRetMsg,
        P2PBackend,
    )

    engine = cache_case.engine
    engine.async_loading = True
    engine.remove_after_retrieve = False
    engine._repeat_retrieval_leases = RetrievalLeases()
    config = copy.copy(engine.config)
    config.enable_async_loading = True
    config.split_metadata_lookup = False
    engine.config = config
    manager = engine.storage_manager
    manager.config = config
    manager.event_manager = engine.event_manager
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager.async_serializer = SimpleNamespace(run=lambda coro, _chunks: coro)
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    manager.loop = asyncio.new_event_loop()
    objects = [
        create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1]))
        for _ in range(2)
    ]
    payloads = [
        bytes([index + 21]) * len(obj.byte_array) for index, obj in enumerate(objects)
    ]
    peer = P2PBackend.__new__(P2PBackend)
    peer.lookup_id_to_peer_mapping = {}
    peer._lookup_mapping_lock = threading.Lock()
    peer.lmcache_instance_id = "local"
    peer.tp_rank = 0
    peer.config = SimpleNamespace(save_unfull_chunk=False)
    peer.full_size_shapes = [torch.Size([2, CHUNK_SIZE, 1, 1])]
    peer.dtypes = [torch.bfloat16]
    peer.fmt = MemoryFormat.KV_T2D
    peer.local_cpu_backend = SimpleNamespace(allocate=MagicMock(side_effect=objects))
    peer.transfer_channel = SimpleNamespace(
        get_local_mem_indices=lambda objs: list(range(len(objs)))
    )
    peer.peer_init_url = "local"
    peer.max_retry_count = 1

    async def controller(_message):
        return BatchedP2PLookupRetMsg(layout_info=[("remote", "cpu", 2, "peer")])

    async def connect(_url):
        return None

    transfer_entered, transfer_release = threading.Event(), threading.Event()
    if timing == "normal":
        transfer_release.set()

    class Socket:
        async def send(self, _message):
            pass

        async def recv(self):
            transfer_entered.set()
            if not await asyncio.to_thread(transfer_release.wait, 5):
                raise TimeoutError("transfer gate")
            for obj, payload in zip(objects[:hits], payloads[:hits], strict=True):
                obj.byte_array.cast("B")[:] = payload
            return msgspec.msgpack.encode(
                BatchedLookupAndGetRetMsg(num_hit_chunks=hits)
            )

    peer.lmcache_worker = SimpleNamespace(async_put_and_wait_msg=controller)
    peer._ensure_peer_connection = connect
    peer.target_peer_info_mapping = {
        "peer": SimpleNamespace(lookup_lock=asyncio.Lock(), lookup_socket=Socket())
    }
    manager.storage_backends = OrderedDict([("P2PBackend", peer)])
    monkeypatch.setattr(manager, "close", MagicMock())
    thread = threading.Thread(target=manager.loop.run_forever, daemon=True)
    thread.start()
    copies = []

    def record_copy(values, *_args, **_kwargs):
        copies.append([bytes(value.byte_array) for value in values])

    cache_case.connector.batched_to_gpu.side_effect = record_copy
    tokens = cache_case.tokens[: 2 * CHUNK_SIZE]
    try:
        engine.async_lookup_and_prefetch("A", tokens=tokens, pin=True)
        if timing == "during_transfer":
            assert transfer_entered.wait(5)
            engine.cleanup_memory_objs("A")
            engine.cleanup_memory_objs("A")
            assert [obj.get_ref_count() for obj in objects] == [1, 1]
            assert [obj.metadata.pin_count for obj in objects] == [0, 0]
            transfer_release.set()
            for _ in range(500):
                if manager.async_lookup_server.send_response_to_scheduler.called:
                    break
                threading.Event().wait(0.01)
            manager.async_lookup_server.send_response_to_scheduler.assert_called_once_with(
                "A", 0, epoch=0
            )
            assert (
                engine.event_manager.get_event_status(EventType.LOADING, "A")
                == EventStatus.NOT_FOUND
            )
            assert [obj.get_ref_count() for obj in objects] == [0, 0]
            assert [obj.metadata.pin_count for obj in objects] == [0, 0]
            engine.close()
            return
        for _ in range(500):
            if (
                engine.event_manager.get_event_status(EventType.LOADING, "A")
                == EventStatus.DONE
            ):
                break
            threading.Event().wait(0.01)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "A")
            == EventStatus.DONE
        )
        for _ in range(2):
            mask = engine.retrieve(tokens, req_id="A")
            assert mask.tolist() == [True] * (hits * CHUNK_SIZE) + [False] * (
                (2 - hits) * CHUNK_SIZE
            )
        assert copies == [payloads[:hits], payloads[:hits]]
        engine.lookup_unpin("A")
        assert [obj.get_ref_count() for obj in objects] == [0, 0]
        assert [obj.metadata.pin_count for obj in objects] == [0, 0]
        manager.async_lookup_server.send_response_to_scheduler.assert_called_once_with(
            "A", hits * CHUNK_SIZE, epoch=0
        )
        engine.close()
    finally:
        transfer_release.set()
        manager.loop.call_soon_threadsafe(manager.loop.stop)
        thread.join(5)
        manager.loop.close()
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("copy_fails", [False, True])
@pytest.mark.parametrize("release_failure", ["pin", "reference"])
def test_transfer_release_failure_is_retained_for_retry(
    cache_case, patch_review_method, copy_fails, release_failure
):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    for key in cache_case.keys:
        assert backend.pin(key)  # Independent request's pin.
        assert backend.pin(key)  # This prefetch's pin.
    objects = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, objects, strict=True)))
    first = objects[0]
    original_unpin = type(first).unpin
    original_down = type(first).ref_count_down
    failing = {"value": True}

    def unpin(obj):
        if obj is first and failing["value"] and release_failure == "pin":
            raise RuntimeError("injected pin failure")
        return original_unpin(obj)

    def down(obj):
        if obj is first and failing["value"] and release_failure == "reference":
            raise RuntimeError("injected reference failure")
        return original_down(obj)

    patch_review_method(type(first), "unpin", unpin)
    patch_review_method(type(first), "ref_count_down", down)
    sync = MagicMock()
    patch_review_method(engine, "_synchronize_failed_transfer", sync)
    if copy_fails:
        cache_case.connector.batched_to_gpu.side_effect = RuntimeError("copy failed")
    try:
        if copy_fails:
            with pytest.raises(RuntimeError, match="copy failed"):
                engine.retrieve(cache_case.tokens, req_id="A")
            sync.assert_called_once()
        else:
            assert int(engine.retrieve(cache_case.tokens, req_id="A").sum()) > 0
        assert engine._fallback_release_queue.pending_count() == 1
        assert first.get_ref_count() == 2
        assert first.metadata.pin_count == (2 if release_failure == "pin" else 1)
        assert [obj.metadata.pin_count for obj in objects[1:]] == [1, 1]
        assert [obj.get_ref_count() for obj in objects[1:]] == [1, 1]
        failing["value"] = False
        engine.lookup_unpin("A")
        assert not engine._fallback_release_queue.pending_count()
        _assert_counts(objects, [1, 1, 1])
        if copy_fails:
            sync.assert_called_once()  # Release retry does not repeat device sync.
    finally:
        failing["value"] = False
        for key in cache_case.keys:
            backend.unpin(key)


@pytest.mark.parametrize("copy_fails", [False, True])
def test_transfer_release_uses_exact_cpu_pin_lease(cache_case, copy_fails):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    engine._repeat_retrieval_leases = None
    for key in cache_case.keys:
        assert backend.pin(key)  # Independent request.

    async def prepare():
        count, pins = await backend.batched_async_contains_with_pin_lease(
            "A", cache_case.keys
        )
        assert count == len(cache_case.keys)
        objects = await backend.batched_get_non_blocking(
            "A",
            cache_case.keys,
            {"lookup_pin_lease": pins, "retain_lookup_pin_lease": True},
        )
        return pins, objects

    pins, objects = asyncio.run(prepare())
    _complete_prefetch(engine, list(zip(cache_case.keys, objects, strict=True)))
    future = engine.event_manager.get_event_future(EventType.LOADING, "A")
    setattr(
        future,
        PREFETCH_PIN_OWNERSHIP_ATTR,
        dict(zip(cache_case.keys, pins, strict=True)),
    )
    if copy_fails:
        cache_case.connector.batched_to_gpu.side_effect = RuntimeError("copy failed")
    try:
        if copy_fails:
            with pytest.raises(RuntimeError, match="copy failed"):
                engine.retrieve(cache_case.tokens, req_id="A")
        else:
            assert int(engine.retrieve(cache_case.tokens, req_id="A").sum()) > 0
        assert not any(pin.active for pin in pins)
        _assert_counts(objects, [1, 1, 1])
    finally:
        for key in cache_case.keys:
            backend.unpin(key)


def test_transfer_release_retry_waits_for_device_sync(cache_case, patch_review_method):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    for key in cache_case.keys:
        assert backend.pin(key)
        assert backend.pin(key)
    objects = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, objects, strict=True)))
    sync = MagicMock(side_effect=[RuntimeError("busy"), None])
    patch_review_method(engine, "_synchronize_failed_transfer", sync)
    first = objects[0]
    original = type(first).unpin
    failing = {"value": True}

    def unpin(obj):
        if obj is first and failing["value"]:
            raise RuntimeError("injected pin failure")
        return original(obj)

    patch_review_method(type(first), "unpin", unpin)
    cache_case.connector.batched_to_gpu.side_effect = RuntimeError("copy failed")
    try:
        with pytest.raises(RuntimeError, match="copy failed"):
            engine.retrieve(cache_case.tokens, req_id="A")
        assert len(engine._failed_transfers) == 1
        assert engine._fallback_release_queue.pending_count() == 0
        _assert_counts(objects, [2, 2, 2], refs=2)
        engine.lookup_unpin("A")
        assert not engine._failed_transfers
        assert engine._fallback_release_queue.pending_count() == 1
        assert first.metadata.pin_count == 2 and first.get_ref_count() == 2
        failing["value"] = False
        engine.lookup_unpin("A")
        assert engine._fallback_release_queue.pending_count() == 0
        _assert_counts(objects, [1, 1, 1])
        assert sync.call_count == 2
    finally:
        failing["value"] = False
        for key in cache_case.keys:
            backend.unpin(key)


@pytest.mark.parametrize("failure", ["pin", "reference"])
def test_token_processing_failure_retries_unfinished_release(
    cache_case, patch_review_method, failure
):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    for key in cache_case.keys:
        assert backend.pin(key)
        assert backend.pin(key)
    objects = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, objects, strict=True)))
    first = objects[0]
    original_unpin = type(first).unpin
    original_down = type(first).ref_count_down
    failing = {"value": True}

    def unpin(obj):
        if obj is first and failing["value"] and failure == "pin":
            raise RuntimeError("injected pin failure")
        return original_unpin(obj)

    def down(obj):
        if obj is first and failing["value"] and failure == "reference":
            raise RuntimeError("injected reference failure")
        return original_down(obj)

    def fail_processing(**_kwargs):
        raise RuntimeError("injected token failure")
        yield  # Make this a generator, like the real token database.

    patch_review_method(type(first), "unpin", unpin)
    patch_review_method(type(first), "ref_count_down", down)
    patch_review_method(engine.token_database, "process_tokens", fail_processing)
    try:
        with pytest.raises(RuntimeError, match="injected token failure"):
            engine.retrieve(cache_case.tokens, req_id="A")
        assert engine._fallback_release_queue.pending_count() == 1
        assert first.get_ref_count() == 2
        assert first.metadata.pin_count == (2 if failure == "pin" else 1)
        _assert_counts(objects[1:], [1, 1])
        failing["value"] = False
        assert engine._fallback_release_queue.retry()
        _assert_counts(objects, [1, 1, 1])
    finally:
        failing["value"] = False
        for key in cache_case.keys:
            backend.unpin(key)


def test_superseded_prefetch_respects_per_entry_pin_ownership(
    cache_case, patch_review_method
):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    key = cache_case.keys[0]
    selected = cache_case.memory_objs[0]
    assert backend.pin(key)  # Independent owner; selected entry has no pin.
    selected.ref_count_up()
    discarded = create_test_memory_obj(shape=selected.get_shape())
    discarded.pin()  # The discarded entry owns this pin and its reference.
    entries = [PrefetchEntry(key, discarded, True), PrefetchEntry(key, selected, False)]
    _complete_prefetch(engine, entries)
    original_chunks = list(
        engine.token_database.process_tokens(tokens=cache_case.tokens)
    )
    patch_review_method(
        engine.token_database,
        "process_tokens",
        lambda **_kwargs: iter(original_chunks[:1]),
    )
    try:
        assert int(engine.retrieve(cache_case.tokens, req_id="A").sum()) == CHUNK_SIZE
        assert discarded.metadata.pin_count == 0
        assert discarded.get_ref_count() == 0
        assert selected.metadata.pin_count == 1
        assert selected.get_ref_count() == 1
    finally:
        while discarded.is_pinned:
            discarded.unpin()
        while discarded.get_ref_count():
            discarded.ref_count_down()
        backend.unpin(key)


@pytest.mark.parametrize("failure", ["pin", "reference"])
def test_unused_prefetch_release_failure_is_retried(
    cache_case, patch_review_method, failure
):
    engine, backend = cache_case.engine, cache_case.backend
    engine.async_loading = True
    for key in cache_case.keys:
        assert backend.pin(key)
        assert backend.pin(key)
    objects = asyncio.run(backend.batched_get_non_blocking("A", cache_case.keys))
    _complete_prefetch(engine, list(zip(cache_case.keys, objects, strict=True)))
    selected = objects[1]
    original_unpin = type(selected).unpin
    original_down = type(selected).ref_count_down
    failing = {"value": True}

    def unpin(obj):
        if obj is selected and failing["value"] and failure == "pin":
            raise RuntimeError("injected pin failure")
        return original_unpin(obj)

    def down(obj):
        if obj is selected and failing["value"] and failure == "reference":
            raise RuntimeError("injected reference failure")
        return original_down(obj)

    original_chunks = list(
        engine.token_database.process_tokens(tokens=cache_case.tokens)
    )
    patch_review_method(type(selected), "unpin", unpin)
    patch_review_method(type(selected), "ref_count_down", down)
    patch_review_method(
        engine.token_database,
        "process_tokens",
        lambda **_kwargs: iter(original_chunks[:1]),
    )
    try:
        assert int(engine.retrieve(cache_case.tokens, req_id="A").sum()) == CHUNK_SIZE
        assert engine._fallback_release_queue.pending_count() == 1
        assert selected.get_ref_count() == 2
        assert selected.metadata.pin_count == (2 if failure == "pin" else 1)
        assert objects[2].get_ref_count() == 1 and objects[2].metadata.pin_count == 1
        failing["value"] = False
        assert engine._fallback_release_queue.retry()
        _assert_counts(objects, [1, 1, 1])
    finally:
        failing["value"] = False
        for key in cache_case.keys:
            backend.unpin(key)


def test_repeated_borrowed_reference_failure_is_retained(
    cache_case, patch_review_method
):
    engine, backend = cache_case.engine, cache_case.backend
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    assert backend.pin(key)  # The lease or another owner retains this pin.
    obj.ref_count_up()  # Borrowed reference returned by the lease.
    engine._repeat_retrieval_leases = SimpleNamespace(
        take_or_borrow=MagicMock(return_value=[(key, obj)])
    )
    original_chunk = list(
        engine.token_database.process_tokens(tokens=cache_case.tokens)
    )[0]
    original_down = type(obj).ref_count_down
    failing = {"value": True}

    def down(value):
        if value is obj and failing["value"]:
            raise RuntimeError("injected reference failure")
        return original_down(value)

    def chunks(**_kwargs):
        yield original_chunk
        yield original_chunk
        raise RuntimeError("injected token failure")

    patch_review_method(type(obj), "ref_count_down", down)
    patch_review_method(engine.token_database, "process_tokens", chunks)
    try:
        with pytest.raises(RuntimeError, match="injected token failure"):
            engine._async_process_tokens_internal(
                cache_case.tokens,
                None,
                torch.zeros(len(cache_case.tokens), dtype=torch.bool),
                req_id="A",
            )
        assert obj.get_ref_count() == 3
        assert obj.metadata.pin_count == 1
        assert engine._fallback_release_queue.pending_count() == 2
        failing["value"] = False
        assert engine._fallback_release_queue.retry()
        assert obj.get_ref_count() == 1
        assert obj.metadata.pin_count == 1
    finally:
        failing["value"] = False
        engine._repeat_retrieval_leases = None
        backend.unpin(key)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("hits", [1, 2])
def test_p2p_repeat_through_engine_and_storage_manager(
    cache_case, monkeypatch, split, hits
):
    # Third Party
    import msgspec

    # First Party
    from lmcache.inprocess.v1.cache_controller.message import BatchedP2PLookupRetMsg
    from lmcache.inprocess.v1.storage_backend.p2p_backend import (
        BatchedLookupAndGetRetMsg,
    )
    from tests.inprocess.v1.storage_backend.test_p2p_lookup_lease import make_peer

    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.split_metadata_lookup = split
    config.extra_config = {}
    monkeypatch.setattr(
        LocalCPUBackend,
        "initialize_allocator",
        lambda self, config, metadata: AdHocMemoryAllocator(device="cpu"),
    )
    engine = LMCacheEngine(
        config,
        original.metadata,
        original.token_database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    response = SimpleNamespace(send_response_to_scheduler=MagicMock())
    engine.post_init(async_lookup_server=response)
    manager = engine.storage_manager
    cpu = manager.storage_backends["LocalCPUBackend"]
    peer = make_peer()
    peer.config = SimpleNamespace(save_unfull_chunk=False)
    peer.full_size_shapes = [torch.Size([2, CHUNK_SIZE, 1, 1])]
    peer.dtypes = [torch.bfloat16]
    peer.fmt = MemoryFormat.KV_T2D
    peer.local_cpu_backend = cpu
    peer.transfer_channel = SimpleNamespace(
        get_local_mem_indices=lambda objects: list(range(len(objects)))
    )
    peer.peer_init_url = "local"
    peer.max_retry_count = 1

    async def controller(_message):
        return BatchedP2PLookupRetMsg(layout_info=[("remote", "cpu", 2, "peer")])

    sent = []

    class Socket:
        async def send(self, message):
            sent.append(message)

        async def recv(self):
            return msgspec.msgpack.encode(
                BatchedLookupAndGetRetMsg(num_hit_chunks=hits)
            )

    peer.lmcache_worker = SimpleNamespace(async_put_and_wait_msg=controller)
    peer.target_peer_info_mapping = {
        "peer": SimpleNamespace(lookup_lock=asyncio.Lock(), lookup_socket=Socket())
    }
    manager.storage_backends["P2PBackend"] = peer
    allocated = []
    allocate = cpu.allocate

    def recording_allocate(*args, **kwargs):
        obj = allocate(*args, **kwargs)
        if obj is not None:
            allocated.append(obj)
        return obj

    monkeypatch.setattr(cpu, "allocate", recording_allocate)
    cache_case.connector.batched_to_gpu.reset_mock()
    epoch = 9 if split else 0
    try:
        engine.async_lookup_and_prefetch(
            "A",
            tokens=cache_case.tokens[: 2 * CHUNK_SIZE],
            search_range=["P2PBackend"],
            pin=True,
            epoch=epoch,
        )
        for _ in range(500):
            if (
                engine.event_manager.get_event_status(EventType.LOADING, "A")
                == EventStatus.DONE
            ):
                break
            threading.Event().wait(0.01)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "A")
            == EventStatus.DONE
        )
        masks = [
            engine.retrieve(
                cache_case.tokens[: 2 * CHUNK_SIZE], req_id="A", lookup_epoch=epoch
            )
            for _ in range(2)
        ]
        assert (
            masks[0].tolist()
            == masks[1].tolist()
            == [True] * (hits * CHUNK_SIZE) + [False] * ((2 - hits) * CHUNK_SIZE)
        )
        assert cache_case.connector.batched_to_gpu.call_count == 2
        for transfer in cache_case.connector.batched_to_gpu.call_args_list:
            assert transfer.args[0] == allocated[:hits]
        assert len(sent) == 1
        engine.lookup_unpin("A", epoch=epoch)
        assert len(allocated) == 2
        assert [obj.get_ref_count() for obj in allocated] == [0, 0]
        assert [obj.metadata.pin_count for obj in allocated] == [0, 0]
        assert not peer.lookup_id_to_peer_mapping
    finally:
        manager.storage_backends.pop("P2PBackend", None)
        engine.close()


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("hits", [1, 2])
def test_p2p_configuration_initializes_repeat_retrieval(
    cache_case, monkeypatch, split, hits
):
    # Third Party
    import msgspec

    # First Party
    from lmcache.inprocess.v1.cache_controller.message import BatchedP2PLookupRetMsg
    from lmcache.inprocess.v1.memory_allocators.paged_cpu_gpu_memory_allocator import (
        PagedCpuGpuMemoryAllocator,
    )
    from lmcache.inprocess.v1.storage_backend.p2p_backend import (
        BatchedLookupAndGetRetMsg,
    )
    import lmcache.inprocess.v1.storage_backend.p2p_backend as p2p_module

    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.enable_p2p = True
    config.split_metadata_lookup = split
    config.extra_config = {}
    config.p2p_host = "127.0.0.1"
    config.p2p_init_ports = [10101]
    config.p2p_lookup_ports = [10102]
    objects = [
        create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1]))
        for _ in range(2)
    ]
    allocator = MagicMock(spec=PagedCpuGpuMemoryAllocator)
    allocator.cpu_allocator = SimpleNamespace(
        shapes=[torch.Size([2, CHUNK_SIZE, 1, 1])],
        dtypes=[torch.bfloat16],
        buffer_ptr=0,
        buffer_size=1024,
        align_bytes=64,
    )
    allocator.allocate.side_effect = objects
    monkeypatch.setattr(
        LocalCPUBackend, "initialize_allocator", lambda *_args: allocator
    )
    channel = MagicMock()
    channel.get_local_mem_indices.side_effect = lambda values: list(range(len(values)))
    monkeypatch.setattr(
        p2p_module, "CreateTransferChannel", MagicMock(return_value=channel)
    )

    async def no_handler(_self):
        return None

    async def connect(_self, _url, **_kwargs):
        return None

    monkeypatch.setattr(
        p2p_module.P2PBackend, "_run_peer_request_handler_with_recovery", no_handler
    )
    monkeypatch.setattr(p2p_module.P2PBackend, "_ensure_peer_connection", connect)
    worker = MagicMock()
    worker.__bool__.return_value = False

    async def controller(_message):
        return BatchedP2PLookupRetMsg(layout_info=[("remote", "cpu", 2, "peer")])

    worker.async_put_and_wait_msg = controller
    engine = LMCacheEngine(
        config,
        original.metadata,
        original.token_database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    engine.lmcache_worker = worker
    response = SimpleNamespace(send_response_to_scheduler=MagicMock())
    manager = None
    try:
        engine.post_init(async_lookup_server=response)
        manager = engine.storage_manager
        peer = manager.storage_backends["P2PBackend"]
        assert isinstance(peer, p2p_module.P2PBackend)
        assert engine._repeat_retrieval_leases is not None

        class Socket:
            async def send(self, _message):
                pass

            async def recv(self):
                return msgspec.msgpack.encode(
                    BatchedLookupAndGetRetMsg(num_hit_chunks=hits)
                )

            def close(self, **_kwargs):
                pass

        peer.target_peer_info_mapping["peer"] = SimpleNamespace(
            lookup_lock=asyncio.Lock(), lookup_socket=Socket()
        )
        epoch = 9 if split else 0
        engine.async_lookup_and_prefetch(
            "A",
            tokens=cache_case.tokens[: 2 * CHUNK_SIZE],
            search_range=["P2PBackend"],
            pin=True,
            epoch=epoch,
        )
        for _ in range(500):
            if (
                engine.event_manager.get_event_status(EventType.LOADING, "A")
                == EventStatus.DONE
            ):
                break
            threading.Event().wait(0.01)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "A")
            == EventStatus.DONE
        )
        masks = [
            engine.retrieve(
                cache_case.tokens[: 2 * CHUNK_SIZE], req_id="A", lookup_epoch=epoch
            )
            for _ in range(2)
        ]
        assert (
            masks[0].tolist()
            == masks[1].tolist()
            == [True] * (hits * CHUNK_SIZE) + [False] * ((2 - hits) * CHUNK_SIZE)
        )
        engine.lookup_unpin("A", epoch=epoch)
        assert [obj.get_ref_count() for obj in objects] == [0, 0]
        assert [obj.metadata.pin_count for obj in objects] == [0, 0]
    finally:
        if manager is not None:
            engine.close()
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("selection", ["default", "explicit_true", "explicit_false"])
@pytest.mark.parametrize("layerwise", [False, True])
def test_p2p_repeat_configuration_and_opt_out(cache_case, selection, layerwise):
    # First Party
    from lmcache.inprocess.v1.config import validate_repeat_retrieval_config

    config = copy.copy(cache_case.engine.config)
    config.enable_async_loading = True
    config.use_layerwise = layerwise
    config.enable_p2p = True
    config.extra_config = (
        {}
        if selection == "default"
        else {"experimental_repeat_retrieval": selection == "explicit_true"}
    )
    assert validate_repeat_retrieval_config(config) is (selection != "explicit_false")


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("hits,partial", [(1, False), (1, True), (2, False)])
@pytest.mark.parametrize("layerwise", [False, True])
def test_p2p_repeat_copies_actual_sender_bytes(
    cache_case, monkeypatch, split, hits, partial, layerwise
):
    if partial and not layerwise:
        pytest.skip("partial layer applies only to layerwise retrieval")
    # Third Party
    import msgspec

    # First Party
    from lmcache.inprocess.v1.cache_controller.message import BatchedP2PLookupRetMsg
    from lmcache.inprocess.v1.storage_backend.p2p_backend import BatchedLookupAndGetMsg
    from tests.inprocess.v1.storage_backend.test_p2p_lookup_lease import (
        make_peer,
        sender_cpu,
    )

    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.use_layerwise = layerwise
    config.split_metadata_lookup = split
    config.extra_config = {}
    monkeypatch.setattr(
        LocalCPUBackend,
        "initialize_allocator",
        lambda self, config, metadata: AdHocMemoryAllocator(device="cpu"),
    )
    engine = LMCacheEngine(
        config,
        original.metadata,
        original.token_database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    if layerwise:
        engine.num_layers = 2
        monkeypatch.setattr(
            cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
        )
    response = SimpleNamespace(send_response_to_scheduler=MagicMock())
    engine.post_init(async_lookup_server=response)
    manager = engine.storage_manager
    cpu = manager.storage_backends["LocalCPUBackend"]
    config.enable_p2p = True  # The real backends below use a controlled channel.
    keys = (
        [layer for key in cache_case.keys[:2] for layer in key.split_layers(2)]
        if layerwise
        else cache_case.keys[:2]
    )
    num_hits = hits * (2 if layerwise else 1) + int(partial)
    source = [
        create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1]))
        for _ in range(num_hits)
    ]
    payloads = []
    for index, obj in enumerate(source):
        data = bytes([index + 21]) * len(obj.byte_array)
        obj.byte_array.cast("B")[:] = data
        obj.pin()  # Independent owner at the sender.
        payloads.append(data)
    sender = make_peer()
    sender.local_cpu_backend = sender_cpu(keys[:num_hits], source)
    receiver = make_peer()
    receiver.config = SimpleNamespace(save_unfull_chunk=False)
    receiver.full_size_shapes = [torch.Size([2, CHUNK_SIZE, 1, 1])]
    receiver.dtypes = [torch.bfloat16]
    receiver.fmt = MemoryFormat.KV_T2D
    receiver.local_cpu_backend = cpu
    receiver.peer_init_url = "local"
    receiver.max_retry_count = 1
    allocated, copied = [], []
    allocate = cpu.allocate

    def recording_allocate(*args, **kwargs):
        obj = allocate(*args, **kwargs)
        if obj is not None:
            allocated.append(obj)
        return obj

    async def transfer(*, objects, transfer_spec):
        for obj, index in zip(objects, transfer_spec["remote_indexes"], strict=True):
            allocated[index].byte_array.cast("B")[:] = bytes(obj.byte_array)
        return len(objects)

    sender.transfer_channel = SimpleNamespace(
        remote_xfer_handler_exists=lambda _receiver: True,
        async_batched_write=transfer,
    )
    receiver.transfer_channel = SimpleNamespace(
        get_local_mem_indices=lambda objects: list(range(len(objects)))
    )

    async def controller(_message):
        return BatchedP2PLookupRetMsg(
            layout_info=[("remote", "cpu", len(keys), "peer")]
        )

    class Socket:
        def __init__(self):
            self.requests = []

        async def send(self, message):
            self.requests.append(
                msgspec.msgpack.decode(message, type=BatchedLookupAndGetMsg)
            )

        async def recv(self):
            return msgspec.msgpack.encode(
                await sender._handle_batched_lookup_and_get(self.requests[-1])
            )

    socket = Socket()
    receiver.lmcache_worker = SimpleNamespace(async_put_and_wait_msg=controller)
    receiver.target_peer_info_mapping = {
        "peer": SimpleNamespace(lookup_lock=asyncio.Lock(), lookup_socket=socket)
    }
    manager.storage_backends["P2PBackend"] = receiver
    monkeypatch.setattr(cpu, "allocate", recording_allocate)
    if layerwise:

        def consumer(*_args, **_kwargs):
            for _ in range(2):
                objects = yield
                copied.append([bytes(obj.byte_array) for obj in objects])
            yield
            yield

        cache_case.connector.batched_to_gpu.side_effect = consumer
    else:
        cache_case.connector.batched_to_gpu.side_effect = (
            lambda objs, *_args, **_kwargs: copied.append(
                [bytes(obj.byte_array) for obj in objs]
            )
        )
    epoch = 9 if split else 0
    try:
        engine.async_lookup_and_prefetch(
            "A",
            tokens=cache_case.tokens[: 2 * CHUNK_SIZE],
            search_range=["P2PBackend"],
            pin=True,
            epoch=epoch,
        )
        for _ in range(500):
            if (
                engine.event_manager.get_event_status(EventType.LOADING, "A")
                == EventStatus.DONE
            ):
                break
            threading.Event().wait(0.01)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "A")
            == EventStatus.DONE
        )
        for _ in range(2):
            if layerwise:
                mask = list(
                    engine.retrieve_layer(
                        cache_case.tokens[: 2 * CHUNK_SIZE],
                        req_id="A",
                        lookup_epoch=epoch,
                    )
                )[-1]
            else:
                mask = engine.retrieve(
                    cache_case.tokens[: 2 * CHUNK_SIZE], req_id="A", lookup_epoch=epoch
                )
            assert mask.tolist() == [True] * (hits * CHUNK_SIZE) + [False] * (
                (2 - hits) * CHUNK_SIZE
            )
        expected = (
            [
                [payloads[layer + 2 * chunk] for chunk in range(hits)]
                for layer in range(2)
            ]
            if layerwise
            else [payloads]
        )
        assert copied == expected * 2
        assert len(socket.requests) == 1
        assert [obj.metadata.pin_count for obj in source] == [1] * num_hits
        assert [obj.get_ref_count() for obj in source] == [1] * num_hits
        assert not sender.local_cpu_backend._lookup_pin_leases
        engine.lookup_unpin("A", epoch=epoch)
        assert all(obj.metadata.pin_count == 0 for obj in allocated)
        assert all(obj.get_ref_count() == 0 for obj in allocated)
    finally:
        manager.storage_backends.pop("P2PBackend", None)
        engine.close()
        for obj in source:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("action", ["retrieve", "cleanup"])
def test_remote_prefetch_preserves_independent_pin(
    cache_case, monkeypatch, split, action
):
    # First Party
    from lmcache.inprocess.v1.storage_backend.remote_backend import RemoteBackend

    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.split_metadata_lookup = split
    config.extra_config = {}
    monkeypatch.setattr(
        LocalCPUBackend,
        "initialize_allocator",
        lambda self, config, metadata: AdHocMemoryAllocator(device="cpu"),
    )
    engine = LMCacheEngine(
        config,
        original.metadata,
        original.token_database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    response = SimpleNamespace(send_response_to_scheduler=MagicMock())
    engine.post_init(async_lookup_server=response)
    manager = engine.storage_manager
    obj = create_test_memory_obj(shape=torch.Size([2, CHUNK_SIZE, 1, 1]))
    obj.pin()  # Independent owner holds the original reference and pin.

    class Connection:
        def support_batched_async_contains(self):
            return True

        async def batched_async_contains(self, _lookup_id, _keys, _pin):
            return 1

        async def batched_get_non_blocking(self, _lookup_id, _keys):
            obj.ref_count_up()
            return [obj]  # Remote read transfers a reference, not a pin.

    remote = RemoteBackend.__new__(RemoteBackend)
    remote.config = config
    remote.connection = Connection()
    remote.local_cpu_backend = manager.local_cpu_backend
    remote._mla_worker_id_as0_mode = False
    manager.storage_backends["RemoteBackend-test"] = remote
    epoch = 9 if split else 0
    try:
        engine.async_lookup_and_prefetch(
            "A",
            tokens=cache_case.tokens[:CHUNK_SIZE],
            search_range=["RemoteBackend-test"],
            pin=True,
            epoch=epoch,
        )
        for _ in range(500):
            if (
                engine.event_manager.get_event_status(EventType.LOADING, "A")
                == EventStatus.DONE
            ):
                break
            threading.Event().wait(0.01)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "A")
            == EventStatus.DONE
        )
        if action == "retrieve":
            assert engine.retrieve(
                cache_case.tokens[:CHUNK_SIZE], req_id="A", lookup_epoch=epoch
            ).all()
            engine.lookup_unpin("A", epoch=epoch)
        else:
            assert engine.cleanup_memory_objs("A", epoch=epoch)
        assert obj.metadata.pin_count == 1
        assert obj.get_ref_count() == 1
    finally:
        manager.storage_backends.pop("RemoteBackend-test", None)
        engine.close()
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_split_start_failure_preserves_remote_independent_pin(cache_case, monkeypatch):
    # First Party
    from lmcache.inprocess.v1.storage_backend.remote_backend import RemoteBackend

    manager = cache_case.engine.storage_manager
    manager.config = SimpleNamespace(
        split_metadata_lookup=True, enable_async_loading=True
    )
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    monkeypatch.setattr(manager, "_send_tier_ack", lambda *_args: None)
    key, obj = cache_case.keys[0], cache_case.memory_objs[0]
    assert cache_case.backend.pin(key)
    remote = RemoteBackend.__new__(RemoteBackend)
    first = TierRead(
        backend=remote, keys=[key], num_chunks=1, cum_chunk_lengths=[0, CHUNK_SIZE]
    )
    second = TierRead(
        backend=MagicMock(), keys=[], num_chunks=1, cum_chunk_lengths=[0, CHUNK_SIZE]
    )
    load = TierLoad(
        num_chunks=2,
        tiers=[first, second],
        cum_chunk_lengths_total=[0, CHUNK_SIZE, 2 * CHUNK_SIZE],
        tier_expected_chunks=[1, 1],
        keys_per_chunk=1,
        epoch=1,
    )
    assert manager.tier_queue.note_lookup("A", 2 * CHUNK_SIZE, load)[0]
    assert manager.tier_queue.take_next_fitting(lambda _: True) is not None
    calls = 0

    def schedule(*_args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second tier startup failed")
        obj.ref_count_up()
        future = asyncio.get_running_loop().create_future()
        future.set_result([obj])
        return future

    monkeypatch.setattr(manager, "_schedule_prefetch_get", schedule)

    async def run():
        with pytest.raises(RuntimeError, match="second tier startup failed"):
            manager._launch_tier_get("A", load)
        await asyncio.sleep(0)

    asyncio.run(run())
    assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 1
    assert cache_case.backend.unpin(key)


@pytest.mark.parametrize("num_layers", [2, 4])
@pytest.mark.parametrize("empty_input", [False, True])
def test_layerwise_empty_lookup_returns_mask_without_gpu_transfer(
    cache_case, monkeypatch, num_layers, empty_input
):
    engine = cache_case.engine
    engine.num_layers = num_layers
    tokens = [] if empty_input else cache_case.tokens
    monkeypatch.setattr(
        engine.storage_manager, "contains", MagicMock(return_value=None)
    )
    monkeypatch.setattr(engine, "_drain_after_host_return", MagicMock())
    cache_case.connector.batched_to_gpu.reset_mock()

    steps = list(engine.retrieve_layer(tokens, req_id="missing"))

    assert len(steps) == num_layers + 2
    assert all(step is None for step in steps[:-1])
    assert steps[-1].tolist() == [False] * len(tokens)
    cache_case.connector.batched_to_gpu.assert_not_called()


@pytest.mark.parametrize("owns_pin", [False, True])
@pytest.mark.parametrize("failure", ["none", "release"])
def test_layerwise_retains_ownership_until_device_sync(
    cache_case, monkeypatch, owns_pin, failure
):
    # Standard
    from concurrent.futures import Future

    engine = cache_case.engine
    engine.num_layers = 2
    monkeypatch.setattr(
        engine.storage_manager, "contains", MagicMock(return_value="test")
    )
    monkeypatch.setattr(engine, "_drain_after_host_return", MagicMock())
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    objects = [create_test_memory_obj() for _ in range(2)]
    for obj in objects:
        obj.pin()  # Independent holder.
        obj.ref_count_up()  # Layer GET reference.
        if owns_pin:
            obj.pin()  # Disk staging pin.
    original_down = type(objects[0]).ref_count_down
    failing = {"value": failure == "release"}

    def down(obj):
        if obj is objects[0] and failing["value"]:
            raise RuntimeError("injected reference failure")
        return original_down(obj)

    monkeypatch.setattr(type(objects[0]), "ref_count_down", down)

    def layerwise(_keys, location=None):
        for obj in objects:
            future = Future()
            future.lmcache_pin_owner = owns_pin
            future.set_result([obj])
            yield future

    def consumer(*_args, **_kwargs):
        for _ in objects:
            yield
        yield
        assert [obj.get_ref_count() for obj in objects] == [2, 2]
        assert [obj.metadata.pin_count for obj in objects] == [1 + int(owns_pin)] * 2
        yield

    monkeypatch.setattr(engine.storage_manager, "layerwise_batched_get", layerwise)
    cache_case.connector.batched_to_gpu.side_effect = consumer
    try:
        steps = list(engine.retrieve_layer(cache_case.tokens[:CHUNK_SIZE], req_id="A"))
        assert steps[-1].all()
        assert [obj.metadata.pin_count for obj in objects] == [1, 1]
        assert [obj.get_ref_count() for obj in objects] == [
            1 + int(failure == "release"),
            1,
        ]
        failing["value"] = False
        assert engine._fallback_release_queue.retry()
        assert [obj.get_ref_count() for obj in objects] == [1, 1]
    finally:
        failing["value"] = False
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("owns_pin", [False, True])
def test_layerwise_closed_generator_reclaims_pending_result(
    cache_case, monkeypatch, owns_pin
):
    # Standard
    from concurrent.futures import Future

    engine = cache_case.engine
    engine.num_layers = 1
    monkeypatch.setattr(
        engine.storage_manager, "contains", MagicMock(return_value="test")
    )
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    future = Future()
    future.lmcache_pin_owner = owns_pin
    monkeypatch.setattr(
        engine.storage_manager,
        "layerwise_batched_get",
        lambda *_args, **_kwargs: iter([future]),
    )
    cache_case.connector.batched_to_gpu.side_effect = lambda *_args, **_kwargs: iter(
        [None]
    )
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    if owns_pin:
        obj.pin()
    try:
        generator = engine.retrieve_layer(cache_case.tokens[:CHUNK_SIZE], req_id="A")
        assert next(generator) is None
        generator.close()
        future.set_result([obj])
        assert obj.metadata.pin_count == 1 and obj.get_ref_count() == 1
    finally:
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_layerwise_failed_sync_quarantines_until_safe(cache_case, monkeypatch):
    # Standard
    from concurrent.futures import Future

    engine = cache_case.engine
    engine.num_layers = 1
    monkeypatch.setattr(
        engine.storage_manager, "contains", MagicMock(return_value="test")
    )
    monkeypatch.setattr(engine, "_drain_after_host_return", MagicMock())
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    monkeypatch.setattr(engine, "_capture_failed_transfer_devices", lambda: ())
    safe = {"value": False}

    def synchronize(_devices):
        if not safe["value"]:
            raise RuntimeError("device still busy")

    monkeypatch.setattr(engine, "_synchronize_failed_transfer", synchronize)
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    future = Future()
    future.lmcache_pin_owner = False
    future.set_result([obj])
    monkeypatch.setattr(
        engine.storage_manager,
        "layerwise_batched_get",
        lambda *_args, **_kwargs: iter([future]),
    )

    def consumer(*_args, **_kwargs):
        yield
        yield
        raise RuntimeError("device synchronization failed")

    cache_case.connector.batched_to_gpu.side_effect = consumer
    try:
        with pytest.raises(RuntimeError, match="device synchronization failed"):
            list(engine.retrieve_layer(cache_case.tokens[:CHUNK_SIZE], req_id="A"))
        assert obj.get_ref_count() == 2 and obj.metadata.pin_count == 1
        assert len(engine._failed_transfers) == 1
        safe["value"] = True
        assert engine._reclaim_failed_transfers()
        assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 1
        assert not engine._failed_transfers
    finally:
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_layerwise_pending_read_blocks_storage_shutdown(cache_case, monkeypatch):
    # Standard
    from concurrent.futures import Future

    engine = cache_case.engine
    manager = engine.storage_manager
    manager._prefetch_lifecycle_lock = threading.Lock()
    manager._prefetch_inflight = 0
    manager._prefetch_closing = False
    engine.num_layers = 1
    monkeypatch.setattr(manager, "contains", MagicMock(return_value="test"))
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    future = Future()
    future.lmcache_pin_owner = False
    monkeypatch.setattr(
        manager, "layerwise_batched_get", lambda *_args, **_kwargs: iter([future])
    )
    cache_case.connector.batched_to_gpu.side_effect = lambda *_args, **_kwargs: iter(
        [None]
    )
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    try:
        generator = engine.retrieve_layer(cache_case.tokens[:CHUNK_SIZE], req_id="A")
        assert next(generator) is None
        with pytest.raises(RuntimeError, match="prefetch queries are active"):
            manager.begin_prefetch_shutdown()
        generator.close()
        assert manager._prefetch_inflight == 1
        future.set_result([obj])
        assert manager._prefetch_inflight == 0
        manager.begin_prefetch_shutdown()
        assert obj.get_ref_count() == 1 and obj.metadata.pin_count == 1
    finally:
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


@pytest.mark.parametrize(
    "backend_name,expected", [("cpu", False), ("remote", False), ("disk", True)]
)
def test_layerwise_manager_marks_backend_pin_ownership(
    cache_case, monkeypatch, backend_name, expected
):
    # Standard
    from concurrent.futures import Future

    # First Party
    from lmcache.inprocess.v1.storage_backend.remote_backend import RemoteBackend

    manager = cache_case.engine.storage_manager
    backends = {
        "cpu": cache_case.backend,
        "remote": RemoteBackend.__new__(RemoteBackend),
        "disk": LocalDiskBackend.__new__(LocalDiskBackend),
    }
    backend = backends[backend_name]
    monkeypatch.setattr(
        backend, "batched_get_non_blocking", MagicMock(return_value=asyncio.sleep(0))
    )
    monkeypatch.setattr(manager, "loop", object(), raising=False)
    manager.storage_backends["test"] = backend

    def schedule(coro, _loop):
        coro.close()
        return Future()

    monkeypatch.setattr(
        storage_manager_module.asyncio, "run_coroutine_threadsafe", schedule
    )
    try:
        future = next(
            manager.layerwise_batched_get([[cache_case.keys[0]]], location="test")
        )
        assert future.lmcache_pin_owner is expected
    finally:
        manager.storage_backends.pop("test")


def test_layerwise_cpu_repeats_actual_reads_without_losing_pins(
    cache_case, monkeypatch
):
    engine, backend = cache_case.engine, cache_case.backend
    engine.num_layers = 2
    manager = engine.storage_manager
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever)
    manager.loop = loop
    monkeypatch.setattr(engine, "_drain_after_host_return", MagicMock())
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    thread.start()
    keys = cache_case.keys[0].split_layers(2)
    objects = [create_test_memory_obj() for _ in keys]
    payloads, copied = [], []
    try:
        for index, (key, obj) in enumerate(zip(keys, objects, strict=True)):
            data = bytes([70 + index]) * len(obj.byte_array)
            obj.byte_array.cast("B")[:] = data
            payloads.append(data)
            backend.submit_put_task(key, obj)
            obj.ref_count_down()  # The cache owns its reference.
            assert backend.pin(key)  # Independent request owns this pin.

        def consumer(*_args, **_kwargs):
            layers = []
            copied.append(layers)
            for _ in keys:
                mem_objs = yield
                layers.append([bytes(obj.byte_array) for obj in mem_objs])
            yield
            yield

        cache_case.connector.batched_to_gpu.side_effect = consumer
        for _ in range(2):
            steps = list(
                engine.retrieve_layer(cache_case.tokens[:CHUNK_SIZE], req_id="A")
            )
            assert steps[-1].tolist() == [True] * CHUNK_SIZE
            assert [obj.get_ref_count() for obj in objects] == [1, 1]
            assert [obj.metadata.pin_count for obj in objects] == [1, 1]
        assert copied == [[[payloads[0]], [payloads[1]]]] * 2
    finally:
        for key, obj in zip(keys, objects, strict=True):
            if obj.is_pinned:
                backend.unpin(key)
            backend.remove(key)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        assert not thread.is_alive()
        loop.close()


def test_layerwise_disk_repeats_actual_reads_and_reclaims_buffers(
    cache_case, monkeypatch, tmp_path
):
    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.use_layerwise = True
    config.local_disk = str(tmp_path)
    config.max_local_disk_size = 1.0
    config.extra_config = {"experimental_repeat_retrieval": False}
    monkeypatch.setattr(
        LocalCPUBackend,
        "initialize_allocator",
        lambda self, config, metadata: AdHocMemoryAllocator(device="cpu"),
    )
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    engine = LMCacheEngine(
        config,
        original.metadata,
        original.token_database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    engine.num_layers = 2
    engine.post_init(
        async_lookup_server=SimpleNamespace(send_response_to_scheduler=MagicMock())
    )
    manager = engine.storage_manager
    disk = manager.storage_backends["LocalDiskBackend"]
    cpu = manager.storage_backends["LocalCPUBackend"]
    keys = cache_case.keys[0].split_layers(2)
    shape = torch.Size([2, CHUNK_SIZE, 1, 1])
    payloads, copied, allocated = [], [], []
    allocate = cpu.allocate

    def recording_allocate(*args, **kwargs):
        obj = allocate(*args, **kwargs)
        if obj is not None:
            allocated.append(obj)
        return obj

    monkeypatch.setattr(cpu, "allocate", recording_allocate)
    try:
        for index, key in enumerate(keys):
            data = bytes([80 + index]) * (shape.numel() * torch.bfloat16.itemsize)
            payloads.append(data)
            with open(disk._key_to_path(key), "wb") as stream:
                stream.write(data)
            disk.insert_key(key, len(data), shape, torch.bfloat16, MemoryFormat.KV_T2D)
            assert disk.pin(key)  # Independent lookup owner.

        def consumer(*_args, **_kwargs):
            layers = []
            copied.append(layers)
            for _ in keys:
                mem_objs = yield
                layers.append([bytes(obj.byte_array) for obj in mem_objs])
            yield
            yield

        cache_case.connector.batched_to_gpu.side_effect = consumer
        for _ in range(2):
            steps = list(
                engine.retrieve_layer(cache_case.tokens[:CHUNK_SIZE], req_id="A")
            )
            assert steps[-1].tolist() == [True] * CHUNK_SIZE
            assert [disk.dict[key].pin_count for key in keys] == [1, 1]
        assert copied == [[[payloads[0]], [payloads[1]]]] * 2
        assert len(allocated) == 4
        assert [obj.get_ref_count() for obj in allocated] == [0, 0, 0, 0]
        assert [obj.metadata.pin_count for obj in allocated] == [0, 0, 0, 0]
    finally:
        for key in keys:
            if key in disk.dict and disk.dict[key].pin_count:
                disk.unpin(key)
        engine.close()


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_layerwise_async_prefetch_repeated_without_backend_read(
    cache_case, monkeypatch, tmp_path, disk, split
):
    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.use_layerwise = True
    config.split_metadata_lookup = split
    config.local_disk = str(tmp_path) if disk else None
    config.max_local_disk_size = 1.0 if disk else 0
    config.extra_config = {}
    monkeypatch.setattr(
        LocalCPUBackend,
        "initialize_allocator",
        lambda self, config, metadata: AdHocMemoryAllocator(device="cpu"),
    )
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    engine = LMCacheEngine(
        config,
        original.metadata,
        original.token_database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    engine.num_layers = 2
    engine.post_init(
        async_lookup_server=SimpleNamespace(send_response_to_scheduler=MagicMock())
    )
    manager = engine.storage_manager
    keys = cache_case.keys[0].split_layers(2)
    shape = torch.Size([2, CHUNK_SIZE, 1, 1])
    payloads, copied = [], []
    try:
        for index, key in enumerate(keys):
            data = bytes([90 + index]) * (shape.numel() * torch.bfloat16.itemsize)
            payloads.append(data)
            if disk:
                backend = manager.storage_backends["LocalDiskBackend"]
                with open(backend._key_to_path(key), "wb") as stream:
                    stream.write(data)
                backend.insert_key(
                    key, len(data), shape, torch.bfloat16, MemoryFormat.KV_T2D
                )
            else:
                backend = manager.local_cpu_backend
                obj = create_test_memory_obj(shape=shape)
                obj.byte_array.cast("B")[:] = data
                backend.submit_put_task(key, obj)
                obj.ref_count_down()

        def consumer(*_args, **_kwargs):
            layers = []
            copied.append(layers)
            for _ in keys:
                objects = yield
                layers.append([bytes(obj.byte_array) for obj in objects])
            yield
            yield

        cache_case.connector.batched_to_gpu.side_effect = consumer
        epoch = 7 if split else 0
        engine.async_lookup_and_prefetch(
            "A",
            tokens=cache_case.tokens[:CHUNK_SIZE],
            search_range=["LocalDiskBackend" if disk else "LocalCPUBackend"],
            pin=True,
            epoch=epoch,
        )
        for _ in range(500):
            if (
                engine.event_manager.get_event_status(EventType.LOADING, "A")
                == EventStatus.DONE
            ):
                break
            threading.Event().wait(0.01)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "A")
            == EventStatus.DONE
        )
        monkeypatch.setattr(
            manager,
            "contains",
            MagicMock(side_effect=AssertionError("unexpected backend lookup")),
        )
        monkeypatch.setattr(
            manager,
            "layerwise_batched_get",
            MagicMock(side_effect=AssertionError("unexpected backend read")),
        )
        for _ in range(2):
            steps = list(
                engine.retrieve_layer(
                    cache_case.tokens[:CHUNK_SIZE], req_id="A", lookup_epoch=epoch
                )
            )
            assert steps[-1].tolist() == [True] * CHUNK_SIZE
        assert copied == [[[payloads[0]], [payloads[1]]]] * 2
        engine.lookup_unpin("A", epoch=epoch)
        assert not engine._repeat_retrieval_leases._entries
    finally:
        engine.close()


@pytest.mark.parametrize(
    "case", ["missing_layer", "close_after_send", "sync_failure", "cancel_during_read"]
)
def test_layerwise_prefetch_reclaims_on_incomplete_or_failed_transfer(
    cache_case, monkeypatch, case
):
    engine = cache_case.engine
    engine.num_layers = 2
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    monkeypatch.setattr(engine, "_drain_after_host_return", MagicMock())
    monkeypatch.setattr(engine, "_capture_failed_transfer_devices", lambda: ())
    safe = {"value": False}

    def synchronize(_devices):
        if not safe["value"]:
            raise RuntimeError("device busy")

    monkeypatch.setattr(engine, "_synchronize_failed_transfer", synchronize)
    keys = cache_case.keys[0].split_layers(2)
    objects = [create_test_memory_obj() for _ in keys]
    count = 1 if case == "missing_layer" else 2
    for obj in objects[:count]:
        obj.pin()
        obj.pin()  # Another holder owns this pin.
        obj.ref_count_up()  # The prefetch owns this reference.
    _complete_prefetch(engine, list(zip(keys[:count], objects[:count], strict=True)))

    def consumer(*_args, **_kwargs):
        for _ in keys:
            yield
        yield
        if case == "sync_failure":
            raise RuntimeError("device synchronization failed")
        yield

    cache_case.connector.batched_to_gpu.side_effect = consumer
    try:
        generator = engine.retrieve_layer(cache_case.tokens[:CHUNK_SIZE], req_id="A")
        if case == "missing_layer":
            steps = list(generator)
            assert steps[-1].tolist() == [False] * CHUNK_SIZE
            cache_case.connector.batched_to_gpu.assert_not_called()
        elif case == "cancel_during_read":
            next(generator)
            engine.lookup_unpin("A")
            assert all(
                obj.get_ref_count() == 2 and obj.metadata.pin_count == 1
                for obj in objects
            )
            steps = list(generator)
            assert steps[-1].tolist() == [True] * CHUNK_SIZE
            assert all(
                obj.get_ref_count() == 1 and obj.metadata.pin_count == 1
                for obj in objects
            )
        elif case == "close_after_send":
            next(generator)
            next(generator)
            generator.close()
            assert len(engine._failed_transfers) == 1
            assert [obj.get_ref_count() for obj in objects] == [3, 3]
        else:
            with pytest.raises(RuntimeError, match="device synchronization failed"):
                list(generator)
            assert len(engine._failed_transfers) == 1
            assert [obj.get_ref_count() for obj in objects] == [3, 3]
        if case in ("close_after_send", "sync_failure"):
            safe["value"] = True
            assert engine._reclaim_failed_transfers()
            assert [obj.get_ref_count() for obj in objects] == [2, 2]
        engine.lookup_unpin("A")
        assert all(
            obj.get_ref_count() == 1 and obj.metadata.pin_count == 1
            for obj in objects[:count]
        )
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_layerwise_prefetch_mask_retains_only_requested_token_range(
    cache_case, monkeypatch
):
    engine = cache_case.engine
    engine.num_layers = 2
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    monkeypatch.setattr(engine, "_drain_after_host_return", MagicMock())
    keys = [layer for key in cache_case.keys[:2] for layer in key.split_layers(2)]
    objects = [create_test_memory_obj() for _ in keys]
    for obj in objects:
        obj.pin()
        obj.ref_count_up()
    _complete_prefetch(engine, list(zip(keys, objects, strict=True)))
    copied = []

    def consumer(starts, ends, **_kwargs):
        assert starts == [CHUNK_SIZE] and ends == [2 * CHUNK_SIZE]
        for _ in range(2):
            copied.append((yield))
        yield
        yield

    cache_case.connector.batched_to_gpu.side_effect = consumer
    try:
        mask = torch.tensor([False] * CHUNK_SIZE + [True] * CHUNK_SIZE)
        for _ in range(2):
            result = list(
                engine.retrieve_layer(
                    cache_case.tokens[: 2 * CHUNK_SIZE], mask=mask, req_id="A"
                )
            )
            assert result[-1].tolist() == mask.tolist()
        assert copied == [[objects[2]], [objects[3]], [objects[2]], [objects[3]]]
        engine.lookup_unpin("A")
        assert all(obj.get_ref_count() == 1 and not obj.is_pinned for obj in objects)
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_layerwise_prefetch_failed_borrow_release_is_retried(cache_case, monkeypatch):
    engine = cache_case.engine
    engine.num_layers = 1
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    monkeypatch.setattr(engine, "_drain_after_host_return", MagicMock())
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    key = cache_case.keys[0].split_layers(1)[0]
    _complete_prefetch(engine, [(key, obj)])
    original = obj.ref_count_down
    attempts = 0

    def release():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("injected borrowed release failure")
        return original()

    monkeypatch.setattr(obj, "ref_count_down", release)

    def consumer(*_args, **_kwargs):
        yield
        yield
        yield

    cache_case.connector.batched_to_gpu.side_effect = consumer
    try:
        assert list(engine.retrieve_layer(cache_case.tokens[:CHUNK_SIZE], req_id="A"))[
            -1
        ].all()
        queue = engine._fallback_queue()
        assert queue.pending_count() == 1 and obj.get_ref_count() == 3
        assert queue.retry() and obj.get_ref_count() == 2
        engine.lookup_unpin("A")
        assert obj.get_ref_count() == 1 and not obj.is_pinned
    finally:
        monkeypatch.setattr(obj, "ref_count_down", original)
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_layerwise_prefetch_repeated_chunk_key_reuses_borrowed_objects(
    cache_case, monkeypatch
):
    engine = cache_case.engine
    engine.num_layers = 2
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    monkeypatch.setattr(engine, "_drain_after_host_return", MagicMock())
    key = cache_case.keys[0]
    monkeypatch.setattr(
        engine.token_database,
        "process_tokens",
        lambda **_kwargs: iter([(0, 4, key), (4, 8, key)]),
    )
    keys = key.split_layers(2)
    objects = [create_test_memory_obj() for _ in keys]
    for obj in objects:
        obj.pin()
        obj.ref_count_up()
    _complete_prefetch(engine, list(zip(keys, objects, strict=True)))
    copied = []

    def consumer(*_args, **_kwargs):
        for _ in keys:
            copied.append((yield))
        yield
        yield

    cache_case.connector.batched_to_gpu.side_effect = consumer
    try:
        assert list(engine.retrieve_layer(cache_case.tokens[:8], req_id="A"))[-1].all()
        assert copied == [[objects[0], objects[0]], [objects[1], objects[1]]]
        engine.lookup_unpin("A")
        assert all(obj.get_ref_count() == 1 and not obj.is_pinned for obj in objects)
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_layerwise_prefetch_generator_keeps_lease_open_until_closed(
    cache_case, monkeypatch
):
    engine = cache_case.engine
    engine.num_layers = 1
    engine.async_loading = True
    leases = engine._repeat_retrieval_leases = RetrievalLeases()
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    monkeypatch.setattr(engine, "_drain_after_host_return", MagicMock())
    obj = create_test_memory_obj()
    obj.pin()
    obj.ref_count_up()
    _complete_prefetch(engine, [(cache_case.keys[0].split_layers(1)[0], obj)])

    def consumer(*_args, **_kwargs):
        yield
        yield
        yield

    cache_case.connector.batched_to_gpu.side_effect = consumer
    generator = engine.retrieve_layer(cache_case.tokens[:CHUNK_SIZE], req_id="A")
    stopped = threading.Event()
    thread = threading.Thread(target=lambda: (leases.stop_and_wait(), stopped.set()))
    try:
        next(generator)
        thread.start()
        assert not stopped.wait(0.2)
        generator.close()
        thread.join(3)
        assert stopped.is_set()
        engine.lookup_unpin("A")
        assert obj.get_ref_count() == 1 and not obj.is_pinned
    finally:
        generator.close()
        if thread.ident is not None:
            thread.join(3)
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


@pytest.mark.parametrize("epoch", [0, 7])
def test_vllm_layerwise_adapter_uses_request_prefetch_identity(
    cache_case, monkeypatch, epoch
):
    # First Party
    from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
        LMCacheConnectorMetadata,
        LMCacheConnectorV1Impl,
    )

    engine = cache_case.engine
    engine.num_layers = 2
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    monkeypatch.setattr(engine, "_drain_after_host_return", MagicMock())
    keys = cache_case.keys[0].split_layers(2)
    objects = [create_test_memory_obj() for _ in keys]
    payloads = []
    for index, obj in enumerate(objects):
        data = bytes([101 + index]) * len(obj.byte_array)
        obj.byte_array.cast("B")[:] = data
        payloads.append(data)
        obj.pin()
        obj.ref_count_up()
    assert engine._repeat_retrieval_leases.publish(
        "real-request",
        epoch,
        [(key, obj, True) for key, obj in zip(keys, objects, strict=True)],
    )
    request = SimpleNamespace(
        req_id="real-request",
        token_ids=cache_case.tokens[:CHUNK_SIZE],
        request_configs={},
        slot_mapping=torch.arange(CHUNK_SIZE),
        load_spec=SimpleNamespace(
            can_load=True,
            vllm_cached_tokens=0,
            lmcache_cached_tokens=CHUNK_SIZE,
            lookup_epoch=epoch,
        ),
    )
    metadata = LMCacheConnectorMetadata(requests=[request])
    adapter = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    adapter._parent = SimpleNamespace(_get_connector_metadata=lambda: metadata)
    adapter._manager = SimpleNamespace(lmcache_engine=engine)
    adapter._stats_monitor = MagicMock()
    adapter.kv_caches = {"layer": torch.empty(1)}
    adapter.device = "cpu"
    adapter._lmcache_chunk_size = CHUNK_SIZE
    adapter.use_layerwise = True
    adapter.enable_blending = False
    adapter.async_loading = True
    copied = []

    def consumer(_starts, _ends, **kwargs):
        assert kwargs["req_id"] == "real-request"
        assert kwargs["request_configs"] == {}
        for _ in keys:
            copied.append([bytes(obj.byte_array) for obj in (yield)])
        yield
        yield

    cache_case.connector.batched_to_gpu.side_effect = consumer
    try:
        adapter.start_load_kv(SimpleNamespace(attn_metadata=object()))
        assert len(adapter.layerwise_retrievers) == 1
        result = list(adapter.layerwise_retrievers[0])[-1]
        assert result.tolist() == [True] * CHUNK_SIZE
        assert copied == [[payloads[0]], [payloads[1]]]
        engine.lookup_unpin("real-request", epoch=epoch)
        assert all(obj.get_ref_count() == 1 and not obj.is_pinned for obj in objects)
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_vllm_layerwise_reports_missing_blocks_per_request(cache_case, monkeypatch):
    # First Party
    from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
        LMCacheConnectorMetadata,
        LMCacheConnectorV1Impl,
    )

    engine = cache_case.engine
    engine.num_layers = 2
    engine.async_loading = True
    engine._repeat_retrieval_leases = RetrievalLeases()
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    monkeypatch.setattr(engine, "_drain_after_host_return", MagicMock())
    first, second = [key.split_layers(2) for key in cache_case.keys[:2]]
    objects = [create_test_memory_obj() for _ in range(4)]
    for obj in objects:
        obj.pin()
        obj.ref_count_up()
    assert engine._repeat_retrieval_leases.publish(
        "complete",
        1,
        [(key, obj, True) for key, obj in zip(second, objects[:2], strict=True)],
    )
    assert engine._repeat_retrieval_leases.publish(
        "partial",
        2,
        [(key, obj, True) for key, obj in zip(first, objects[2:], strict=True)],
    )

    def request(name, cached, start, epoch):
        return SimpleNamespace(
            req_id=name,
            token_ids=cache_case.tokens[:8],
            request_configs={},
            slot_mapping=torch.arange(start, start + 8),
            load_spec=SimpleNamespace(
                can_load=True,
                vllm_cached_tokens=cached,
                lmcache_cached_tokens=8,
                lookup_epoch=epoch,
            ),
        )

    requests = [request("complete", 4, 100, 1), request("partial", 0, 200, 2)]
    metadata = LMCacheConnectorMetadata(requests=requests)
    adapter = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    adapter._parent = SimpleNamespace(_get_connector_metadata=lambda: metadata)
    adapter._manager = SimpleNamespace(lmcache_engine=engine)
    adapter._stats_monitor = MagicMock()
    adapter.kv_caches = {"layer": torch.empty(1)}
    adapter.device = "cpu"
    adapter._lmcache_chunk_size = 4
    adapter._block_size = 4
    adapter._invalid_block_ids = set()
    adapter.num_layers = 2
    adapter.use_layerwise = True
    adapter.enable_blending = False
    adapter.async_loading = True

    def consumer(*_args, **_kwargs):
        for _ in range(2):
            yield
        yield
        yield

    cache_case.connector.batched_to_gpu.side_effect = consumer
    try:
        adapter.start_load_kv(SimpleNamespace(attn_metadata=object()))
        adapter.wait_for_layer_load("first")
        adapter.wait_for_layer_load("second")
        assert adapter.get_block_ids_with_load_errors() == {51}
        assert adapter.get_block_ids_with_load_errors() == set()
        assert not adapter._layerwise_load_context
        engine.lookup_unpin("complete", epoch=1)
        engine.lookup_unpin("partial", epoch=2)
        assert all(obj.get_ref_count() == 1 and not obj.is_pinned for obj in objects)
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("epoch", [0, 7])
def test_vllm_blending_passes_request_context(cache_case, epoch):
    # First Party
    from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
        LMCacheConnectorMetadata,
        LMCacheConnectorV1Impl,
    )

    request = SimpleNamespace(
        req_id="blend-request",
        token_ids=cache_case.tokens[:CHUNK_SIZE],
        request_configs={"tenant": "one"},
        slot_mapping=torch.arange(CHUNK_SIZE),
        load_spec=SimpleNamespace(
            can_load=True,
            vllm_cached_tokens=0,
            lmcache_cached_tokens=CHUNK_SIZE,
            lookup_epoch=epoch,
        ),
    )
    adapter = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    adapter._parent = SimpleNamespace(
        _get_connector_metadata=lambda: LMCacheConnectorMetadata(requests=[request])
    )
    adapter._manager = SimpleNamespace(lmcache_engine=cache_case.engine)
    adapter._stats_monitor = MagicMock()
    adapter.kv_caches = {"layer": torch.empty(1)}
    adapter.device = "cpu"
    adapter._lmcache_chunk_size = CHUNK_SIZE
    adapter.use_layerwise = True
    adapter.enable_blending = True
    adapter._invalid_block_ids = set()
    adapter._block_size = 1
    adapter.blender = SimpleNamespace(
        blend=MagicMock(return_value=torch.ones(CHUNK_SIZE, dtype=torch.bool))
    )

    adapter.start_load_kv(SimpleNamespace(attn_metadata=object()))

    kwargs = adapter.blender.blend.call_args.kwargs
    assert kwargs["req_id"] == "blend-request"
    assert kwargs["request_configs"] == {"tenant": "one"}
    assert kwargs.get("lookup_epoch", 0) == epoch


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize("missing_layer", [False, True])
@pytest.mark.parametrize("wire", [False, True])
def test_blending_segment_prefetch_retrieves_twice(
    cache_case, monkeypatch, tmp_path, split, disk, missing_layer, wire
):
    # First Party
    from lmcache.inprocess.v1.token_database import SegmentTokenDatabase

    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.use_layerwise = True
    config.enable_blending = True
    config.split_metadata_lookup = split
    config.local_disk = str(tmp_path) if disk else None
    config.max_local_disk_size = 1.0 if disk else 0
    config.extra_config = {}
    monkeypatch.setattr(
        LocalCPUBackend,
        "initialize_allocator",
        lambda self, config, metadata: AdHocMemoryAllocator(device="cpu"),
    )
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    database = SegmentTokenDatabase.__new__(SegmentTokenDatabase)
    database.__dict__.update(original.token_database.__dict__)
    database.sep_tokens = torch.tensor([99])
    database.sep_len = 1
    tokens = [1, 2, 99, 3, 4]
    request_configs = {"lmcache.tag.test": "tenant"}
    keys = [
        key
        for _, _, key in database.process_tokens(
            tokens=tokens, request_configs=request_configs
        )
    ]
    assert len(keys) == 2
    engine = LMCacheEngine(
        config,
        original.metadata,
        database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    engine.num_layers = 2
    engine.post_init(
        async_lookup_server=SimpleNamespace(send_response_to_scheduler=MagicMock())
    )
    manager = engine.storage_manager
    layer_keys = [key.split_layers(2) for key in keys]
    payloads = {}
    copied = []
    try:
        for chunk, row in enumerate(layer_keys):
            for layer, key in enumerate(row):
                if missing_layer and chunk == 1 and layer == 1:
                    continue
                shape = torch.Size([2, 2, 1, 1])
                obj = create_test_memory_obj(shape=shape)
                data = bytes([70 + chunk * 2 + layer]) * len(obj.byte_array)
                payloads[key] = data
                if disk:
                    backend = manager.storage_backends["LocalDiskBackend"]
                    with open(backend._key_to_path(key), "wb") as stream:
                        stream.write(data)
                    backend.insert_key(
                        key, len(data), shape, torch.bfloat16, MemoryFormat.KV_2TD
                    )
                else:
                    obj.byte_array.cast("B")[:] = data
                    manager.local_cpu_backend.submit_put_task(key, obj)
                obj.ref_count_down()

        def consumer(starts, ends, **kwargs):
            assert starts == ([0] if missing_layer else [0, 3])
            assert ends == ([2] if missing_layer else [2, 5])
            assert kwargs["request_configs"] == request_configs
            layers = []
            copied.append(layers)
            for _ in range(2):
                objects = yield
                layers.append([bytes(obj.byte_array) for obj in objects])
            yield
            yield

        cache_case.connector.batched_to_gpu.side_effect = consumer
        epoch = 7 if split else 0
        segments = list(database.process_tokens(tokens=tokens, make_key=False))
        wire_query = {
            "hashes": [item[2] for item in segments],
            "offsets": [segments[0][1], segments[1][1] - segments[0][1]],
            "chunk_lengths": [end - start for start, end, _ in segments],
        }
        engine.async_lookup_and_prefetch(
            "blend",
            **(wire_query if wire else {"tokens": tokens}),
            request_configs=request_configs,
            search_range=["LocalDiskBackend" if disk else "LocalCPUBackend"],
            pin=True,
            epoch=epoch,
        )
        for _ in range(500):
            if (
                engine.event_manager.get_event_status(EventType.LOADING, "blend")
                == EventStatus.DONE
            ):
                break
            threading.Event().wait(0.01)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "blend")
            == EventStatus.DONE
        )
        monkeypatch.setattr(
            manager,
            "contains",
            MagicMock(side_effect=AssertionError("unexpected lookup")),
        )
        monkeypatch.setattr(
            manager,
            "layerwise_batched_get",
            MagicMock(side_effect=AssertionError("unexpected read")),
        )
        for _ in range(2):
            steps = list(
                engine.retrieve_layer(
                    tokens,
                    req_id="blend",
                    lookup_epoch=epoch,
                    request_configs=request_configs,
                )
            )
            assert steps[-1].tolist() == (
                [True, True, False, False, False]
                if missing_layer
                else [True, True, False, True, True]
            )
        rows = layer_keys[:1] if missing_layer else layer_keys
        expected = [[payloads[row[layer]] for row in rows] for layer in range(2)]
        assert copied == [expected, expected]

        # First Party
        from lmcache.inprocess.v1.compute.blend.blender import LMCBlender

        blender = LMCBlender.__new__(LMCBlender)
        blender.cache_engine = engine
        blender.num_layers = 2
        blender.layerwise_model = SimpleNamespace(
            compute_layer=lambda _tokens: iter(range(2))
        )
        blender.metadata = SimpleNamespace(clean=MagicMock())
        for _ in range(2):
            steps = list(
                blender.blend_layer(
                    torch.tensor(tokens),
                    req_id="blend",
                    lookup_epoch=epoch,
                    request_configs=request_configs,
                )
            )
            assert len(steps) == 4
            assert steps[-1].tolist() == (
                [True, True, False, False, False]
                if missing_layer
                else [True, True, False, True, True]
            )
        assert copied == [expected] * 4
        assert blender.metadata.clean.call_count == 2
        engine.lookup_unpin("blend", epoch=epoch)
        assert not engine._repeat_retrieval_leases._entries
        if disk:
            backend = manager.storage_backends["LocalDiskBackend"]
            assert all(backend.dict[key].pin_count == 0 for key in payloads)
        else:
            backend = manager.local_cpu_backend
            assert all(
                backend.hot_cache[key].metadata.pin_count == 0 for key in payloads
            )
    finally:
        engine.close()


@pytest.mark.parametrize(
    ("cached", "returned", "expected_blocks"),
    [
        (0, [True, True, False, True, True], set()),
        (0, [True, True, False, False, False], {13, 14}),
        (2, [False, False, False, False, False], {13, 14}),
        (0, None, {10, 11, 13, 14}),
        (0, [True], {10, 11, 13, 14}),
    ],
)
def test_blending_reports_missing_segment_blocks(
    cache_case, cached, returned, expected_blocks
):
    # First Party
    from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
        LMCacheConnectorMetadata,
        LMCacheConnectorV1Impl,
    )
    from lmcache.inprocess.v1.token_database import SegmentTokenDatabase

    database = SegmentTokenDatabase.__new__(SegmentTokenDatabase)
    database.__dict__.update(cache_case.engine.token_database.__dict__)
    database.sep_tokens = torch.tensor([99])
    database.sep_len = 1
    request = SimpleNamespace(
        req_id="segment",
        token_ids=[1, 2, 99, 3, 4],
        request_configs={"lmcache.tag.test": "tenant"},
        slot_mapping=torch.tensor([10, 11, 12, 13, 14]),
        load_spec=SimpleNamespace(
            can_load=True, vllm_cached_tokens=cached, lmcache_cached_tokens=5
        ),
    )
    second_request = SimpleNamespace(
        req_id="other",
        token_ids=[1, 2, 99, 3, 4],
        request_configs=request.request_configs,
        slot_mapping=torch.tensor([20, 21, 22, 23, 24]),
        load_spec=SimpleNamespace(
            can_load=True, vllm_cached_tokens=0, lmcache_cached_tokens=5
        ),
    )
    adapter = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    adapter._parent = SimpleNamespace(
        _get_connector_metadata=lambda: LMCacheConnectorMetadata(
            requests=[request, second_request]
        )
    )
    adapter._manager = SimpleNamespace(
        lmcache_engine=SimpleNamespace(token_database=database)
    )
    adapter._stats_monitor = MagicMock()
    adapter.kv_caches = {"layer": torch.empty(1)}
    adapter.device = "cpu"
    adapter._lmcache_chunk_size = 1
    adapter._block_size = 1
    adapter._invalid_block_ids = set()
    adapter.use_layerwise = True
    adapter.enable_blending = True
    result = None if returned is None else torch.tensor(returned, dtype=torch.bool)
    adapter.blender = SimpleNamespace(
        blend=MagicMock(
            side_effect=[result, torch.tensor([True, True, False, True, True])]
        )
    )

    adapter.start_load_kv(SimpleNamespace(attn_metadata=object()))
    assert adapter._invalid_block_ids == expected_blocks


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("hits", [1, 2])
def test_segment_p2p_prefetch_repeats_through_engine(
    cache_case, monkeypatch, split, hits
):
    # Third Party
    import msgspec

    # First Party
    from lmcache.inprocess.v1.cache_controller.message import BatchedP2PLookupRetMsg
    from lmcache.inprocess.v1.storage_backend.p2p_backend import (
        BatchedLookupAndGetRetMsg,
    )
    from lmcache.inprocess.v1.token_database import SegmentTokenDatabase
    from tests.inprocess.v1.storage_backend.test_p2p_lookup_lease import make_peer

    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.use_layerwise = True
    config.enable_blending = True
    config.split_metadata_lookup = split
    config.extra_config = {}
    monkeypatch.setattr(
        LocalCPUBackend,
        "initialize_allocator",
        lambda self, config, metadata: AdHocMemoryAllocator(device="cpu"),
    )
    monkeypatch.setattr(
        cache_engine_module, "assert_layerwise_gpu_connector", lambda _: None
    )
    database = SegmentTokenDatabase.__new__(SegmentTokenDatabase)
    database.__dict__.update(original.token_database.__dict__)
    database.sep_tokens = torch.tensor([99])
    database.sep_len = 1
    tokens = [1, 2, 99, 3, 4, 5]
    segments = list(database.process_tokens(tokens=tokens, make_key=False))
    engine = LMCacheEngine(
        config,
        original.metadata,
        database,
        cache_case.connector,
        MagicMock(),
        MagicMock(),
    )
    engine.num_layers = 2
    response = SimpleNamespace(send_response_to_scheduler=MagicMock())
    engine.post_init(async_lookup_server=response)
    manager = engine.storage_manager
    cpu = manager.storage_backends["LocalCPUBackend"]
    peer = make_peer()
    peer.config = SimpleNamespace(save_unfull_chunk=True, enable_blending=True)
    peer.full_size_shapes = [torch.Size([8, 2, 1, 1])]
    peer.dtypes = [torch.bfloat16]
    peer.fmt = MemoryFormat.KV_2TD
    peer.local_cpu_backend = cpu
    peer.transfer_channel = SimpleNamespace(
        get_local_mem_indices=lambda objects: list(range(len(objects)))
    )
    peer.peer_init_url = "local"
    peer.max_retry_count = 1

    async def controller(_message):
        return BatchedP2PLookupRetMsg(layout_info=[("remote", "cpu", 4, "peer")])

    peer.lmcache_worker = SimpleNamespace(async_put_and_wait_msg=controller)
    sent = []

    class Socket:
        async def send(self, message):
            sent.append(message)

        async def recv(self):
            return msgspec.msgpack.encode(
                BatchedLookupAndGetRetMsg(num_hit_chunks=hits * 2)
            )

    peer.target_peer_info_mapping = {
        "peer": SimpleNamespace(lookup_lock=asyncio.Lock(), lookup_socket=Socket())
    }
    manager.storage_backends["P2PBackend"] = peer
    allocations = []
    allocate = cpu.allocate

    def record_allocate(*args, **kwargs):
        obj = allocate(*args, **kwargs)
        allocations.append((args[0], obj))
        return obj

    monkeypatch.setattr(cpu, "allocate", record_allocate)
    copied = []

    def consumer(starts, ends, **kwargs):
        assert starts == ([0] if hits == 1 else [0, 3])
        assert ends == ([2] if hits == 1 else [2, 6])
        layers = []
        copied.append(layers)
        for _ in range(2):
            layers.append([obj for obj in (yield)])
        yield
        yield

    cache_case.connector.batched_to_gpu.side_effect = consumer
    epoch = 9 if split else 0
    try:
        engine.async_lookup_and_prefetch(
            "segment",
            hashes=[item[2] for item in segments],
            offsets=[2, 4],
            chunk_lengths=[2, 3],
            search_range=["P2PBackend"],
            pin=True,
            epoch=epoch,
        )
        for _ in range(500):
            if (
                engine.event_manager.get_event_status(EventType.LOADING, "segment")
                == EventStatus.DONE
            ):
                break
            threading.Event().wait(0.01)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "segment")
            == EventStatus.DONE
        )
        for _ in range(500):
            replies = response.send_response_to_scheduler.call_args_list
            if any(
                call.args[1] == (2 if hits == 1 else 6)
                and (not split or len(call.args) > 2 and call.args[2] == "preloaded")
                for call in replies
            ):
                break
            threading.Event().wait(0.01)
        else:
            raise AssertionError("worker did not report the retrieved token position")
        for _ in range(2):
            mask = list(
                engine.retrieve_layer(tokens, req_id="segment", lookup_epoch=epoch)
            )[-1]
            assert mask.tolist() == (
                [True, True, False, False, False, False]
                if hits == 1
                else [True, True, False, True, True, True]
            )
        assert len(sent) == 1 and len(copied) == 2
        assert [shapes for shapes, _obj in allocations] == [
            [torch.Size([2, 2, 1, 1])],
            [torch.Size([2, 2, 1, 1])],
            [torch.Size([3, 2, 1, 1])],
            [torch.Size([3, 2, 1, 1])],
        ]
        engine.lookup_unpin("segment", epoch=epoch)
        assert all(
            obj.get_ref_count() == 0 and obj.metadata.pin_count == 0
            for _, obj in allocations
        )
        assert not peer.lookup_id_to_peer_mapping
    finally:
        manager.storage_backends.pop("P2PBackend", None)
        engine.close()
