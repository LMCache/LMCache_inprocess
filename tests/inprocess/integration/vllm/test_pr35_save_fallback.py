# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorMetadata,
    LMCacheConnectorV1Impl,
    SaveSpec,
)
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.inprocess.v1.storage_backend.pd_backend import PDBackend
from lmcache.inprocess.v1.token_database import ChunkedTokenDatabase


@pytest.mark.parametrize("save_unfull,expected", [(False, [4]), (True, [4, 2])])
def test_chunk_database_partial_tail_semantics(save_unfull, expected):
    database = ChunkedTokenDatabase.__new__(ChunkedTokenDatabase)
    database.chunk_size = 4
    database.config = SimpleNamespace(save_unfull_chunk=save_unfull)
    assert [len(chunk) for chunk in database._chunk_tokens(list(range(6)))] == expected


@pytest.mark.parametrize("mode", ["no_api", "no_hot", "single_pool", "disabled"])
def test_admission_unavailable_returns_unknown(mode):
    backend = object.__new__(LocalCPUBackend)
    backend.use_hot = mode != "no_hot"
    backend._split_pools = mode != "single_pool"
    backend.ensure_free_chunks = MagicMock(return_value=1)
    if mode == "no_api":
        backend = object()
    engine = SimpleNamespace(
        storage_manager=SimpleNamespace(allocator_backend=backend),
        config=SimpleNamespace(
            split_metadata_lookup=mode != "disabled", enable_async_loading=True
        ),
    )
    assert LMCacheEngine.pre_evict_for_save(engine, 1, 4) is None


@pytest.mark.parametrize("capacity", [None, 0, 2])
def test_engine_preserves_actual_or_unknown_capacity(capacity):
    backend = SimpleNamespace(
        supports_store_admission=lambda: True,
        ensure_free_chunks=MagicMock(return_value=capacity),
    )
    engine = SimpleNamespace(
        storage_manager=SimpleNamespace(allocator_backend=backend),
        config=SimpleNamespace(split_metadata_lookup=True, enable_async_loading=True),
    )
    assert LMCacheEngine.pre_evict_for_save(engine, 2, 4) == capacity
    backend.ensure_free_chunks.assert_called_once_with(2, span_bytes=4)


@pytest.mark.parametrize("capacity", [None, 0, 1])
@pytest.mark.parametrize("layerwise", [False, True])
def test_adapter_store_falls_back_only_when_capacity_unknown(capacity, layerwise):
    req = SimpleNamespace(
        req_id="A",
        token_ids=[1, 2, 3, 4],
        slot_mapping=torch.arange(4),
        save_spec=SaveSpec(skip_leading_tokens=0, can_save=True),
        is_last_prefill=True,
        disagg_spec=None,
        request_configs=None,
    )
    meta = LMCacheConnectorMetadata(requests=[req])
    engine = SimpleNamespace(
        lookup_unpin=MagicMock(),
        store=MagicMock(),
        store_layer=MagicMock(side_effect=lambda *args, **kwargs: iter([None])),
        pre_evict_for_save=MagicMock(return_value=capacity),
    )
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._parent = SimpleNamespace(
        _connector_metadata=meta, _get_connector_metadata=lambda: meta
    )
    connector._manager = SimpleNamespace(lmcache_engine=engine)
    connector.kv_role = "kv_both"
    connector.use_layerwise = layerwise
    connector.enable_blending = False
    connector.config = SimpleNamespace(pd_bidirectional=False)
    connector.num_layers = 1
    connector._lmcache_chunk_size = 4
    connector.device = "cpu"
    connector.kv_caches = {"layer0": torch.zeros(1)}
    connector._layerwise_save_storers = {}
    if layerwise:
        connector.save_kv_layer("layer0", torch.zeros(1), None)
        store = engine.store_layer
    else:
        connector.wait_for_save()
        store = engine.store
    if capacity == 0:
        store.assert_not_called()
    else:
        store.assert_called_once()
        assert store.call_args.kwargs["drop_on_alloc_miss"] is (capacity is not None)


def test_large_batch_is_not_limited_to_32_chunks():
    req = SimpleNamespace(
        req_id="large",
        token_ids=list(range(260)),
        slot_mapping=torch.arange(260),
        save_spec=SaveSpec(skip_leading_tokens=0, can_save=True),
        is_last_prefill=True,
        disagg_spec=None,
        request_configs=None,
    )
    meta = LMCacheConnectorMetadata(requests=[req])
    engine = SimpleNamespace(
        lookup_unpin=MagicMock(),
        store=MagicMock(),
        pre_evict_for_save=MagicMock(side_effect=lambda chunks, **_: chunks),
    )
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._parent = SimpleNamespace(_get_connector_metadata=lambda: meta)
    connector._manager = SimpleNamespace(lmcache_engine=engine)
    connector.kv_role = "kv_both"
    connector.use_layerwise = False
    connector.enable_blending = False
    connector.config = SimpleNamespace(pd_bidirectional=False)
    connector.num_layers = 1
    connector._lmcache_chunk_size = 4
    connector.device = "cpu"
    connector.kv_caches = {"layer0": torch.zeros(1)}
    connector.wait_for_save()
    assert engine.pre_evict_for_save.call_args.args[0] == 65
    engine.store.assert_called_once()


@pytest.mark.parametrize(
    "layerwise,last,save_unfull,length,expected",
    [
        (False, True, True, 2, 1),
        (False, True, True, 6, 2),
        (False, True, False, 6, 1),
        (False, False, True, 6, 1),
        (True, False, True, 6, 2),
    ],
)
def test_partial_chunk_store_budget(layerwise, last, save_unfull, length, expected):
    req = SimpleNamespace(
        req_id="partial",
        token_ids=list(range(length)),
        slot_mapping=torch.arange(length),
        save_spec=SaveSpec(skip_leading_tokens=0, can_save=True),
        is_last_prefill=last,
        disagg_spec=None,
        request_configs=None,
    )
    meta = LMCacheConnectorMetadata(requests=[req])
    engine = SimpleNamespace(
        lookup_unpin=MagicMock(),
        store=MagicMock(),
        store_layer=MagicMock(side_effect=lambda *args, **kwargs: iter([None])),
        pre_evict_for_save=MagicMock(side_effect=lambda chunks, **_: chunks),
    )
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._parent = SimpleNamespace(
        _connector_metadata=meta, _get_connector_metadata=lambda: meta
    )
    connector._manager = SimpleNamespace(lmcache_engine=engine)
    connector.kv_role = "kv_both"
    connector.use_layerwise = layerwise
    connector.enable_blending = False
    connector.config = SimpleNamespace(
        pd_bidirectional=False, save_unfull_chunk=save_unfull
    )
    connector.num_layers = 1
    connector._lmcache_chunk_size = 4
    connector.device = "cpu"
    connector.kv_caches = {"layer0": torch.zeros(1)}
    connector._layerwise_save_storers = {}
    if layerwise:
        connector.save_kv_layer("layer0", torch.zeros(1), None)
        store = engine.store_layer
    else:
        connector.wait_for_save()
        store = engine.store
    assert engine.pre_evict_for_save.call_args.args[0] == expected
    store.assert_called_once()


def test_blending_skips_fixed_chunk_admission_budget():
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector.enable_blending = True
    connector._manager = SimpleNamespace(
        lmcache_engine=SimpleNamespace(pre_evict_for_save=MagicMock())
    )
    assert connector._pre_evict_save_batch([], layerwise=False) is None
    connector.lmcache_engine.pre_evict_for_save.assert_not_called()


@pytest.mark.parametrize(
    "mode",
    ["pd", "cpu_disabled", "single_pool", "split_disabled", "known_zero", "known_one"],
)
@pytest.mark.parametrize("layerwise", [False, True])
def test_real_admission_engine_preserves_adapter_save_fallback(mode, layerwise):
    request = SimpleNamespace(
        req_id="request",
        token_ids=[1, 2, 3, 4],
        slot_mapping=torch.arange(4),
        save_spec=SaveSpec(skip_leading_tokens=0, can_save=True),
        is_last_prefill=True,
        disagg_spec=None,
        request_configs=None,
    )
    metadata = LMCacheConnectorMetadata(requests=[request])
    if mode == "pd":
        backend = PDBackend.__new__(PDBackend)
    else:
        backend = LocalCPUBackend.__new__(LocalCPUBackend)
        backend.use_hot = mode != "cpu_disabled"
        backend._split_pools = mode != "single_pool"
        backend.aligned_store_slot_bytes = MagicMock(return_value=4)
        backend.ensure_free_chunks = MagicMock(return_value=int(mode == "known_one"))
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.config = SimpleNamespace(
        split_metadata_lookup=mode != "split_disabled", enable_async_loading=True
    )
    engine.storage_manager = SimpleNamespace(allocator_backend=backend)
    engine.lookup_unpin = MagicMock()
    engine.store = MagicMock()
    engine.store_layer = MagicMock(side_effect=lambda *args, **kwargs: iter([None]))
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._parent = SimpleNamespace(
        _connector_metadata=metadata, _get_connector_metadata=lambda: metadata
    )
    connector._manager = SimpleNamespace(lmcache_engine=engine)
    connector.kv_role = "kv_both"
    connector.use_layerwise = layerwise
    connector.enable_blending = False
    connector.config = SimpleNamespace(pd_bidirectional=False)
    connector.num_layers = 1
    connector._lmcache_chunk_size = 4
    connector.device = "cpu"
    connector.kv_caches = {"layer0": torch.zeros(1)}
    connector._layerwise_save_storers = {}
    if layerwise:
        connector.save_kv_layer("layer0", torch.zeros(1), None)
        store = engine.store_layer
    else:
        connector.wait_for_save()
        store = engine.store
    if mode == "known_zero":
        store.assert_not_called()
    else:
        store.assert_called_once()
        assert store.call_args.kwargs["drop_on_alloc_miss"] is (mode == "known_one")
    if mode in ("known_zero", "known_one"):
        backend.ensure_free_chunks.assert_called_once()
    elif mode != "pd":
        backend.ensure_free_chunks.assert_not_called()
