# SPDX-License-Identifier: Apache-2.0
"""LMCacheEngine.store with ``store_skip_chunks_in_local_cpu``."""

# Standard
from typing import Any, Callable, Iterator, List, Optional, Tuple
import uuid

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.utils import mock_up_broadcast_fn, mock_up_broadcast_object_fn
from lmcache.inprocess.v1.cache_engine import LMCacheEngine, LMCacheEngineBuilder
from lmcache.inprocess.v1.gpu_connector.mock_gpu_connector import MockGPUConnector
from lmcache.v1.memory_management import MemoryObj
from tests.inprocess.utils import create_test_config, create_test_metadata

CHUNK = 256


class RecordingGPUConnector(MockGPUConnector):
    """Records which token ranges a store copies from the GPU."""

    def __init__(self, kv_shape: Tuple[int, ...]) -> None:
        super().__init__(kv_shape)
        self.copied: List[List[Tuple[int, int]]] = []

    def batched_from_gpu(
        self,
        memory_objs: List[MemoryObj],
        starts: List[int],
        ends: List[int],
        **kwargs: Any,
    ) -> None:
        self.copied.append(list(zip(starts, ends, strict=True)))


@pytest.fixture
def make_engine() -> Iterator[Callable[..., LMCacheEngine]]:
    instance_ids: List[str] = []

    def _make(
        extra_config: Optional[dict] = None, kv_events: bool = False
    ) -> LMCacheEngine:
        instance_id = f"test_store_skip_{uuid.uuid4().hex[:8]}"
        metadata = create_test_metadata()
        config = create_test_config(instance_id=instance_id, extra_config=extra_config)
        config.enable_kv_events = kv_events
        engine = LMCacheEngineBuilder.get_or_create(
            instance_id=instance_id,
            config=config,
            metadata=metadata,
            gpu_connector=RecordingGPUConnector(kv_shape=metadata.kv_shape),
            broadcast_fn=mock_up_broadcast_fn,
            broadcast_object_fn=mock_up_broadcast_object_fn,
        )
        engine.post_init()
        instance_ids.append(instance_id)
        return engine

    yield _make
    for instance_id in instance_ids:
        LMCacheEngineBuilder.destroy(instance_id)


def _tokens(num_tokens: int) -> torch.Tensor:
    return torch.arange(num_tokens)


def test_store_copies_held_chunks_again_by_default(make_engine):
    engine = make_engine()
    tokens = _tokens(3 * CHUNK)

    engine.store(tokens=tokens)
    engine.store(tokens=tokens)

    whole = [(0, CHUNK), (CHUNK, 2 * CHUNK), (2 * CHUNK, 3 * CHUNK)]
    assert engine.gpu_connector.copied == [whole, whole]


def test_store_skips_chunks_the_local_cpu_backend_holds(make_engine):
    engine = make_engine({"store_skip_chunks_in_local_cpu": True})
    tokens = _tokens(3 * CHUNK)

    engine.store(tokens=tokens[: 2 * CHUNK])
    engine.store(tokens=tokens)
    engine.store(tokens=tokens)

    assert engine.gpu_connector.copied == [
        [(0, CHUNK), (CHUNK, 2 * CHUNK)],
        [(2 * CHUNK, 3 * CHUNK)],
    ]
    assert engine.lookup(tokens) == 3 * CHUNK


def test_store_skip_does_not_apply_to_another_store_location(make_engine):
    engine = make_engine({"store_skip_chunks_in_local_cpu": True})
    tokens = _tokens(CHUNK)
    engine.store(tokens=tokens)

    engine.store_location = "RemoteBackend"
    engine.store(tokens=tokens)

    assert engine.gpu_connector.copied == [[(0, CHUNK)], [(0, CHUNK)]]


def test_store_copies_only_the_chunk_missing_between_held_chunks(make_engine):
    engine = make_engine({"store_skip_chunks_in_local_cpu": True})
    tokens = _tokens(3 * CHUNK)
    engine.store(tokens=tokens)
    keys = [key for _, _, key in engine.token_database.process_tokens(tokens)]
    local_cpu_backend = engine.storage_manager.storage_backends["LocalCPUBackend"]
    assert local_cpu_backend.remove(keys[1])

    engine.store(tokens=tokens)

    assert engine.gpu_connector.copied[1] == [(CHUNK, 2 * CHUNK)]
    assert engine.lookup(tokens) == 3 * CHUNK


def test_kv_event_after_a_skipped_chunk_keeps_its_parent(make_engine):
    engine = make_engine({"store_skip_chunks_in_local_cpu": True}, kv_events=True)
    tokens = _tokens(3 * CHUNK)

    engine.store(tokens=tokens[: 2 * CHUNK])
    engine.store(tokens=tokens)

    assert len(engine.kv_events) == 3
    second, third = engine.kv_events[1], engine.kv_events[2]
    assert third.block_size == CHUNK
    assert third.parent_block_hash == second.block_hashes[0]


def test_store_with_every_chunk_held_finishes_its_stats(make_engine):
    engine = make_engine({"store_skip_chunks_in_local_cpu": True})
    tokens = _tokens(2 * CHUNK)
    engine.store(tokens=tokens)
    engine.stats_monitor.get_stats_and_clear()
    pending = set(engine.stats_monitor.store_requests)

    for _ in range(5):
        engine.store(tokens=tokens)
    assert len(engine.gpu_connector.copied) == 1

    # get_stats_and_clear only drops the store requests that finished.
    engine.stats_monitor.get_stats_and_clear()
    assert set(engine.stats_monitor.store_requests) == pending
