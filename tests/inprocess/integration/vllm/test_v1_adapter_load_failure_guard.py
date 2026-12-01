# SPDX-License-Identifier: Apache-2.0
"""Tests that a failed KV load is reported to vLLM and not promised again,
and that repeated lookups keep their pins."""

# Standard
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock
import logging

# Third Party
import pytest
import torch

pytest.importorskip("vllm")

# Third Party
from vllm.v1.request import RequestStatus  # noqa: E402

# First Party
from lmcache.inprocess.integration.vllm.lmcache_connector_v1 import (  # noqa: E402
    LMCacheConnectorV1Dynamic,
)
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (  # noqa: E402
    LMCacheConnectorMetadata,
    LMCacheConnectorV1Impl,
    LoadSpec,
    ReqMeta,
)
from lmcache.inprocess.observability import LMCStatsMonitor  # noqa: E402
from lmcache.inprocess.utils import CacheEngineKey  # noqa: E402
from lmcache.inprocess.v1.cache_engine import LMCacheEngine  # noqa: E402


class _FakeLookupClient:
    def __init__(self, hit_tokens: int) -> None:
        self.hit_tokens = hit_tokens
        self.lookups: list[str] = []

    def lookup_cache(self, lookup_id: str) -> int:
        return -1

    def lookup(self, token_ids, lookup_id: str, request_configs=None) -> int:
        self.lookups.append(lookup_id)
        return self.hit_tokens


def _make_scheduler_connector(hit_tokens: int) -> LMCacheConnectorV1Impl:
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector.kv_role = "kv_both"
    # ``lookup_client`` is a read-only property backed by ``self._manager``.
    connector._manager = SimpleNamespace(  # type: ignore[assignment]
        lookup_client=_FakeLookupClient(hit_tokens)
    )
    connector.load_specs = {}
    connector._load_failed_req_ids = set()
    connector._request_trackers = {
        "req-a": SimpleNamespace(allocated_block_ids=[10, 11, 12]),
        "req-b": SimpleNamespace(allocated_block_ids=[20, 21]),
    }
    connector._requests_priority = {}
    connector.skip_last_n_tokens = 0
    connector._max_tokens_per_load = 0
    connector._lmcache_chunk_size = 256
    connector.config = SimpleNamespace(
        min_retrieve_tokens=0,
        get_extra_config_value=lambda key, default=None: default,
    )
    connector.use_layerwise = False
    return connector


def _make_request(req_id: str, num_tokens: int = 1024) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=req_id,
        all_token_ids=list(range(num_tokens)),
        prompt_token_ids=list(range(num_tokens)),
        num_tokens=num_tokens,
        sampling_params=None,
        mm_features=None,
        status=RequestStatus.FINISHED_STOPPED,
        kv_transfer_params=None,
    )


def test_record_load_failures_marks_only_owners_of_failed_blocks() -> None:
    connector = _make_scheduler_connector(hit_tokens=512)

    connector.record_load_failures({11, 99})

    assert connector._load_failed_req_ids == {"req-a"}


def test_failed_load_is_not_promised_again() -> None:
    connector = _make_scheduler_connector(hit_tokens=512)
    connector.record_load_failures({12})

    num_external = connector.get_num_new_matched_tokens(
        _make_request("req-a"), num_computed_tokens=448
    )

    assert num_external == 0
    assert connector.lookup_client.lookups == []
    load_spec = connector.load_specs["req-a"]
    assert load_spec.vllm_cached_tokens == 448
    assert load_spec.lmcache_cached_tokens == 448
    assert load_spec.can_load is False


def test_repeated_call_for_a_marked_request_is_idempotent() -> None:
    connector = _make_scheduler_connector(hit_tokens=512)
    connector.record_load_failures({12})
    request = _make_request("req-a")

    first = connector.get_num_new_matched_tokens(request, num_computed_tokens=448)
    first_spec = connector.load_specs["req-a"]
    second = connector.get_num_new_matched_tokens(request, num_computed_tokens=448)

    assert first == second == 0
    assert connector.load_specs["req-a"] == first_spec
    assert connector.lookup_client.lookups == []


def test_other_requests_still_load() -> None:
    connector = _make_scheduler_connector(hit_tokens=512)
    connector.record_load_failures({12})

    num_external = connector.get_num_new_matched_tokens(
        _make_request("req-b"), num_computed_tokens=256
    )

    assert num_external == 256
    assert connector.lookup_client.lookups == ["req-b"]


def test_request_finished_drops_the_mark() -> None:
    connector = _make_scheduler_connector(hit_tokens=512)
    connector.record_load_failures({10})

    connector.request_finished(_make_request("req-a"), block_ids=[])

    assert "req-a" not in connector._load_failed_req_ids


def test_build_connector_meta_drops_the_mark_of_a_finished_request() -> None:
    # A failed load reported after request_finished (the tracker is only
    # dropped by the next build_connector_meta) must not leave a mark behind.
    connector = _make_scheduler_connector(hit_tokens=512)
    connector.request_finished(_make_request("req-a"), block_ids=[])
    connector.record_load_failures({10})
    assert connector._load_failed_req_ids == {"req-a"}
    connector.force_skip_save = False
    connector._unfinished_requests = {}

    connector.build_connector_meta(
        SimpleNamespace(
            finished_req_ids={"req-a"},
            scheduled_new_reqs=[],
            scheduled_cached_reqs=[],
        )
    )

    assert connector._load_failed_req_ids == set()
    assert "req-a" not in connector._request_trackers


def test_dynamic_connector_forwards_invalid_blocks() -> None:
    connector = LMCacheConnectorV1Dynamic.__new__(LMCacheConnectorV1Dynamic)
    connector._lmcache_engine = _make_scheduler_connector(hit_tokens=512)

    connector.update_connector_output(SimpleNamespace(invalid_block_ids=set()))
    # vLLM versions whose connector output has no invalid block ids
    connector.update_connector_output(SimpleNamespace())
    assert connector._lmcache_engine._load_failed_req_ids == set()

    connector.update_connector_output(SimpleNamespace(invalid_block_ids={21}))
    assert connector._lmcache_engine._load_failed_req_ids == {"req-b"}


def test_lookup_keeps_pins_of_an_earlier_lookup_with_the_same_id() -> None:
    engine = MagicMock()
    engine.is_healthy.return_value = True
    engine.use_layerwise = False
    engine.retrieve_locations = ["LocalCPUBackend"]
    engine.lookup_pins = defaultdict(lambda: defaultdict(list))
    k0 = CacheEngineKey("test", 1, 0, 0, torch.bfloat16)
    k1 = CacheEngineKey("test", 1, 0, 1, torch.bfloat16)
    engine.token_database.process_tokens.side_effect = [
        [(0, 256, k0)],
        [(0, 256, k0), (256, 512, k1)],
    ]
    engine.storage_manager.batched_contains.side_effect = [
        (1, {"LocalCPUBackend": [k0]}),
        (2, {"LocalCPUBackend": [k0, k1]}),
    ]

    LMCacheEngine.lookup(engine, tokens=list(range(256)), lookup_id="req", pin=True)
    LMCacheEngine.lookup(engine, tokens=list(range(512)), lookup_id="req", pin=True)

    # Every pin taken by contains() is recorded, so lookup_unpin releases all.
    assert engine.lookup_pins["req"]["LocalCPUBackend"] == [k0, k0, k1]


def test_blocks_in_token_range() -> None:
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._block_size = 64
    block_ids = list(range(100, 140))

    # [192, 256) is block 3; [200, 300) touches blocks 3..4
    assert connector._blocks_in_token_range(block_ids, 192, 256) == {103}
    assert connector._blocks_in_token_range(block_ids, 200, 300) == {103, 104}
    assert connector._blocks_in_token_range(block_ids, 256, 256) == set()


def test_blocks_in_token_range_logs_blocks_it_cannot_name() -> None:
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._block_size = 64
    block_ids = list(range(100, 140))
    # init_logger disables propagation, so attach a handler to the logger.
    records: list[logging.LogRecord] = []
    handler = logging.Handler(level=logging.ERROR)
    handler.emit = records.append  # type: ignore[method-assign]
    adapter_logger = logging.getLogger(
        "lmcache.inprocess.integration.vllm.vllm_v1_adapter"
    )
    adapter_logger.addHandler(handler)
    try:
        # [2496, 2624) is blocks 39..40, but only 40 blocks exist
        assert connector._blocks_in_token_range(block_ids, 2496, 2624) == {139}
        # [2880, 2944) is block 45
        assert connector._blocks_in_token_range(block_ids, 2880, 2944) == set()
        assert len(records) == 2
        assert connector._blocks_in_token_range(block_ids, 2496, 2560) == {139}
        assert len(records) == 2
    finally:
        adapter_logger.removeHandler(handler)


def _make_tracker() -> SimpleNamespace:
    return SimpleNamespace(
        req_id="req-a",
        token_ids=list(range(1000)),
        prompt_len=1000,
        num_saved_tokens=0,
        skip_save=False,
        is_decode_phase=False,
        request_configs=None,
        disagg_spec=None,
        mm_hashes=None,
        mm_positions=None,
        allocated_block_ids=list(range(20, 36)),
    )


def test_req_meta_carries_block_ids_past_the_truncated_token_list() -> None:
    meta = ReqMeta.from_request_tracker(
        _make_tracker(),
        block_size=64,
        lmcache_chunk_size=256,
        load_spec=LoadSpec(
            vllm_cached_tokens=0, lmcache_cached_tokens=1024, can_load=True
        ),
        discard_partial_chunks=True,
    )

    # The load token list stops at the last whole chunk ...
    assert len(meta.token_ids) == 768
    assert meta.slot_mapping.shape[0] == 768
    # ... but every allocated block is still known to the worker.
    assert meta.block_ids == list(range(20, 36))


@pytest.mark.parametrize(
    "load_spec",
    [
        None,
        LoadSpec(vllm_cached_tokens=0, lmcache_cached_tokens=1024, can_load=False),
    ],
)
def test_req_meta_has_no_block_ids_without_a_load(load_spec) -> None:
    meta = ReqMeta.from_request_tracker(
        _make_tracker(),
        block_size=64,
        lmcache_chunk_size=256,
        load_spec=load_spec,
        discard_partial_chunks=True,
    )

    assert meta.block_ids == []


_BLOCK_SIZE = 16
_CHUNK_SIZE = 64


def _load(
    num_listed_tokens: int,
    vllm_cached_tokens: int,
    lmcache_cached_tokens: int,
    retrieved: torch.Tensor,
) -> set[int]:
    """Run start_load_kv for one request and return the blocks it reports.

    The request owns blocks 100, 101, ... in token order. Its load token list
    has ``num_listed_tokens`` tokens and ``retrieved`` is the mask the engine
    returns for it.
    """
    num_blocks = lmcache_cached_tokens // _BLOCK_SIZE
    block_ids = list(range(100, 100 + num_blocks))
    slot_mapping = (
        torch.tensor(block_ids).reshape(-1, 1) * _BLOCK_SIZE
        + torch.arange(_BLOCK_SIZE).reshape(1, -1)
    ).flatten()[:num_listed_tokens]
    request = ReqMeta(
        req_id="req-a",
        token_ids=list(range(num_listed_tokens)),
        slot_mapping=slot_mapping,
        load_spec=LoadSpec(
            vllm_cached_tokens=vllm_cached_tokens,
            lmcache_cached_tokens=lmcache_cached_tokens,
            can_load=True,
        ),
        block_ids=block_ids,
    )
    engine = MagicMock(spec=LMCacheEngine)
    engine.retrieve.return_value = retrieved

    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    metadata = LMCacheConnectorMetadata(requests=[request])
    connector._parent = MagicMock(**{"_get_connector_metadata.return_value": metadata})
    connector._manager = MagicMock(lmcache_engine=engine)
    connector._stats_monitor = MagicMock(spec=LMCStatsMonitor)
    connector._lmcache_chunk_size = _CHUNK_SIZE
    connector._block_size = _BLOCK_SIZE
    connector._invalid_block_ids = set()
    connector.device = "cpu"
    connector.kv_caches = {"layer0": torch.zeros(1)}
    connector.async_loading = False
    connector.use_layerwise = False
    connector.enable_blending = False

    connector.start_load_kv(MagicMock(attn_metadata=object()))

    return connector.get_block_ids_with_load_errors()


def test_load_reports_only_the_blocks_past_the_load_list() -> None:
    # 256 tokens promised, the load list has 192 and all of them load.
    reported = _load(
        num_listed_tokens=192,
        vllm_cached_tokens=0,
        lmcache_cached_tokens=256,
        retrieved=torch.ones(192, dtype=torch.bool),
    )

    # Tokens [192, 256) are blocks 12..15; blocks 0..11 loaded.
    assert reported == {112, 113, 114, 115}


def test_load_reports_blocks_past_a_load_list_that_ends_before_vllm_tokens() -> None:
    # vLLM already holds 200 tokens, the load list has 192, 256 are promised.
    reported = _load(
        num_listed_tokens=192,
        vllm_cached_tokens=200,
        lmcache_cached_tokens=256,
        retrieved=torch.zeros(192, dtype=torch.bool),
    )

    # Tokens [200, 256) are blocks 12..15.
    assert reported == {112, 113, 114, 115}


def test_load_reports_failed_blocks_in_and_past_the_load_list() -> None:
    # The third chunk [128, 192) of the load list fails as well.
    retrieved = torch.ones(192, dtype=torch.bool)
    retrieved[128:] = False

    reported = _load(
        num_listed_tokens=192,
        vllm_cached_tokens=0,
        lmcache_cached_tokens=256,
        retrieved=retrieved,
    )

    assert reported == {108, 109, 110, 111, 112, 113, 114, 115}


def test_load_reports_only_failed_blocks_when_the_list_covers_the_promise() -> None:
    retrieved = torch.ones(256, dtype=torch.bool)
    retrieved[192:] = False

    reported = _load(
        num_listed_tokens=256,
        vllm_cached_tokens=0,
        lmcache_cached_tokens=256,
        retrieved=retrieved,
    )

    assert reported == {112, 113, 114, 115}
