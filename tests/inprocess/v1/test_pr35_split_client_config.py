# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.integration.vllm import vllm_v1_adapter as adapter_module
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl
from lmcache.inprocess.v1 import config as config_module
from lmcache.inprocess.v1.lookup_client.chunk_statistics_lookup_client import (
    ChunkStatisticsLookupClient,
)
from lmcache.inprocess.v1.lookup_client.factory import LookupClientFactory
from lmcache.inprocess.v1.lookup_client.hit_limit_lookup_client import (
    HitLimitLookupClient,
)
from tests.inprocess.integration.vllm.test_pr35_public_schedule_hook import (
    Client,
    make_impl,
    request,
)


def config(**kwargs):
    values = dict(
        split_metadata_lookup=True,
        enable_async_loading=True,
        enable_scheduler_bypass_lookup=False,
        enable_chunk_statistics=False,
        hit_miss_ratio=None,
        external_lookup_client=None,
    )
    values.update(kwargs)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    "option,value",
    [
        ("enable_scheduler_bypass_lookup", True),
        ("external_lookup_client", "plugin"),
    ],
)
def test_split_rejects_unsupported_lookup_client_before_creation(option, value):
    cfg = config(**{option: value})
    with pytest.raises(ValueError, match="split_metadata_lookup"):
        LookupClientFactory.create_lookup_client(cfg, MagicMock())
    with pytest.raises(ValueError, match="split_metadata_lookup") as error:
        config_module.validate_split_lookup_config(cfg)
    assert "scheduler bypass" in str(error.value)
    assert "external lookup clients" in str(error.value)
    assert "statistics" not in str(error.value)
    assert "hit/miss" not in str(error.value)
    with pytest.raises(ValueError, match="split_metadata_lookup"):
        LookupClientFactory.create_lookup_server(
            SimpleNamespace(config=cfg), MagicMock()
        )


@pytest.mark.parametrize("flags", [(False, True), (True, False), (False, False)])
def test_legacy_config_does_not_reject_wrappers(flags):
    config_module.validate_split_lookup_config(
        config(
            split_metadata_lookup=flags[0],
            enable_async_loading=flags[1],
            enable_chunk_statistics=True,
            hit_miss_ratio=0.5,
        )
    )


def test_scheduler_rejects_incomplete_client_capabilities():
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._manager = SimpleNamespace(
        lookup_client=SimpleNamespace(lookup_phase=lambda _: "pending")
    )
    with pytest.raises(ValueError, match="compatible lookup client"):
        connector._validate_split_lookup_client()


def test_scheduler_accepts_client_with_all_split_capabilities():
    methods = (
        "lookup_phase",
        "lookup_offered_at",
        "preloaded_tokens",
        "submit_lookup",
        "cancel_lookup",
        "retire_lookup",
    )
    admission = SimpleNamespace(
        **{
            name: MagicMock()
            for name in (
                "inflight",
                "queued",
                "phase",
                "retire",
                "has_ready",
                "generation",
                "mark_unoffered_miss",
            )
        }
    )
    client = SimpleNamespace(
        tier_admission=admission, **{name: MagicMock() for name in methods}
    )
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._manager = SimpleNamespace(lookup_client=client)
    connector._validate_split_lookup_client()


def test_incompatible_scheduler_client_closes_manager_before_start(monkeypatch):
    cfg = config_module.LMCacheEngineConfig.from_defaults(
        split_metadata_lookup=True, enable_async_loading=True
    )
    manager = SimpleNamespace(
        lookup_client=SimpleNamespace(),
        stop_services=MagicMock(),
        start_services=MagicMock(),
    )
    monkeypatch.setattr(adapter_module, "lmcache_get_or_create_config", lambda: cfg)
    monkeypatch.setattr(adapter_module, "print_banner_once", lambda *_: None)
    monkeypatch.setattr(adapter_module, "VllmServiceFactory", lambda *_: object())
    monkeypatch.setattr(adapter_module, "LMCacheManager", lambda *_, **__: manager)
    monkeypatch.setattr(LMCacheConnectorV1Impl, "_apply_extra_config", lambda *_: None)
    vllm_config = SimpleNamespace(
        device_config=SimpleNamespace(device="cpu"),
        kv_transfer_config=SimpleNamespace(kv_role="kv_both"),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    with pytest.raises(ValueError, match="compatible lookup client"):
        LMCacheConnectorV1Impl(
            vllm_config, adapter_module.KVConnectorRole.SCHEDULER, object()
        )
    manager.stop_services.assert_called_once()
    manager.start_services.assert_not_called()


def test_split_allows_statistics_wrapper_config():
    config_module.validate_split_lookup_config(
        config(enable_chunk_statistics=True, hit_miss_ratio=0.5)
    )


def statistics_wrapper(inner):
    wrapper = ChunkStatisticsLookupClient.__new__(ChunkStatisticsLookupClient)
    wrapper.actual_lookup_client = inner
    wrapper.lock = threading.RLock()
    wrapper.enabled = True
    wrapper.request_seen = set()
    wrapper.lookup_time = 0.0
    wrapper.record_time = 0.0
    wrapper.check_exit_time = 0.0
    wrapper.recorder = SimpleNamespace(record_async=MagicMock())
    wrapper._check_exit_conditions = MagicMock()
    return wrapper


def test_split_statistics_wrapper_records_once_through_scheduler_hook():
    inner = Client()
    wrapper = statistics_wrapper(inner)
    connector = make_impl(wrapper)
    connector._validate_split_lookup_client()
    req = request("wrapped")
    assert connector.get_num_new_matched_tokens(req, 0) is None
    assert connector.get_num_new_matched_tokens(req, 0) is None
    assert inner.sent == ["wrapped"]
    wrapper.recorder.record_async.assert_called_once_with(req.all_token_ids, "wrapped")
    inner.tier_admission.note("wrapped", "preloaded", 8)
    assert connector.get_num_new_matched_tokens(req, 0) == 8
    assert connector.get_num_new_matched_tokens(req, 0) == 8
    wrapper.retire_lookup("wrapped")
    assert inner.retired == ["wrapped"]
    assert wrapper.lookup_phase("wrapped") == "absent"


def test_split_statistics_submit_failure_is_not_recorded():
    inner = SimpleNamespace(
        submit_lookup=MagicMock(side_effect=RuntimeError("send failed"))
    )
    wrapper = statistics_wrapper(inner)
    with pytest.raises(RuntimeError, match="send failed"):
        wrapper.submit_lookup([1, 2], "r")
    wrapper.recorder.record_async.assert_not_called()
    assert not wrapper.request_seen


def test_split_statistics_forwards_cancel_and_duplicate_submission():
    inner = Client()
    wrapper = statistics_wrapper(inner)
    assert wrapper.submit_lookup([1, 2], "r") is True
    assert wrapper.submit_lookup([1, 2], "r") is False
    wrapper.recorder.record_async.assert_called_once_with([1, 2], "r")
    wrapper.cancel_lookup("r")
    assert inner.cancelled == ["r"]
    assert wrapper.lookup_phase("r") == "miss"


@pytest.mark.parametrize("hit_ratio", [None, 0.5])
def test_factory_creates_real_statistics_wrapper_for_split(monkeypatch, hit_ratio):
    # First Party
    from lmcache.inprocess.v1.lookup_client import lmcache_async_lookup_client

    inner = Client()
    inner.close = MagicMock()
    monkeypatch.setattr(
        lmcache_async_lookup_client, "LMCacheAsyncLookupClient", lambda *_args: inner
    )
    cfg = config_module.LMCacheEngineConfig.from_defaults(
        split_metadata_lookup=True,
        enable_async_loading=True,
        enable_chunk_statistics=True,
        hit_miss_ratio=hit_ratio,
        extra_config={
            "chunk_statistics_mem_bf_expected_chunks": 1000,
            "chunk_statistics_mem_bf_false_positive_rate": 0.01,
        },
    )
    wrapper = LookupClientFactory.create_lookup_client(cfg, None)
    assert isinstance(wrapper, ChunkStatisticsLookupClient)
    try:
        wrapper.start_statistics()
        assert wrapper.submit_lookup(list(range(16)), "r")
        assert not wrapper.submit_lookup(list(range(16)), "r")
        assert wrapper.get_statistics()["total_requests"] == 1
        assert wrapper.tier_admission is inner.tier_admission
    finally:
        wrapper.close()
    inner.close.assert_called_once_with()


def test_statistics_wrapper_cannot_mask_missing_inner_split_method():
    inner = Client()
    inner.cancel_lookup = None
    wrapper = statistics_wrapper(inner)
    connector = make_impl(wrapper)
    with pytest.raises(ValueError, match="actual_lookup_client.cancel_lookup"):
        connector._validate_split_lookup_client()


@pytest.mark.parametrize("ratio,expected", [(0.0, 8), (0.5, 4), (1.0, 0)])
def test_split_hit_limit_keeps_results_stable_and_cleans_zero(ratio, expected):
    inner = Client()
    wrapper = HitLimitLookupClient(
        inner, SimpleNamespace(hit_miss_ratio=ratio, chunk_size=4)
    )
    connector = make_impl(wrapper)
    connector._validate_split_lookup_client()
    req = request("limited")
    assert connector.get_num_new_matched_tokens(req, 0) is None
    inner.tier_admission.note("limited", "preloaded", 8)
    assert connector.get_num_new_matched_tokens(req, 0) == expected
    assert connector.get_num_new_matched_tokens(req, 0) == expected
    assert inner.sent == ["limited"]
    if expected == 0:
        assert inner.retired == ["limited"]
        assert wrapper._request_lengths == {}
    else:
        assert inner.retired == []
        wrapper.retire_lookup("limited")
        assert wrapper._request_lengths == {}


def test_hit_limit_does_not_replace_length_for_duplicate_or_keep_failed_submit():
    inner = Client()
    wrapper = HitLimitLookupClient(
        inner, SimpleNamespace(hit_miss_ratio=0.5, chunk_size=4)
    )
    assert wrapper.submit_lookup(list(range(12)), "r")
    assert not wrapper.submit_lookup(list(range(100)), "r")
    inner.tier_admission.note("r", "preloaded", 8)
    assert wrapper.preloaded_tokens("r") == 4
    wrapper.cancel_lookup("r")
    assert wrapper._request_lengths == {}
    inner.submit_lookup = MagicMock(side_effect=RuntimeError("send failed"))
    with pytest.raises(RuntimeError, match="send failed"):
        wrapper.submit_lookup([1], "new")
    assert wrapper._request_lengths == {}


def test_split_nested_statistics_and_hit_limit():
    inner = Client()
    limited = HitLimitLookupClient(
        inner, SimpleNamespace(hit_miss_ratio=0.5, chunk_size=4)
    )
    wrapper = statistics_wrapper(limited)
    connector = make_impl(wrapper)
    connector._validate_split_lookup_client()
    req = request("nested")
    assert connector.get_num_new_matched_tokens(req, 0) is None
    inner.tier_admission.note("nested", "preloaded", 8)
    assert connector.get_num_new_matched_tokens(req, 0) == 4
    assert connector.get_num_new_matched_tokens(req, 0) == 4
    wrapper.recorder.record_async.assert_called_once_with(req.all_token_ids, "nested")
    wrapper.retire_lookup("nested")
    assert not limited._request_lengths


def test_nested_wrapper_cannot_hide_incomplete_base_client():
    inner = Client()
    inner.retire_lookup = None
    limited = HitLimitLookupClient(
        inner, SimpleNamespace(hit_miss_ratio=0.5, chunk_size=4)
    )
    connector = make_impl(statistics_wrapper(limited))
    with pytest.raises(ValueError, match="actual_lookup_client.retire_lookup"):
        connector._validate_split_lookup_client()


def test_zero_capped_ready_then_skip_does_not_retire_twice():
    inner = Client()
    wrapper = HitLimitLookupClient(
        inner, SimpleNamespace(hit_miss_ratio=1.0, chunk_size=4)
    )
    connector = make_impl(wrapper)
    req = request("r")
    assert connector.get_num_new_matched_tokens(req, 0) is None
    inner.tier_admission.note("r", "preloaded", 8)
    assert connector.get_num_new_matched_tokens(req, 0) == 0
    req.skip_reading_prefix_cache = True
    assert connector.get_num_new_matched_tokens(req, 0) == 0
    assert inner.retired == ["r"]


def test_concurrent_duplicate_submissions_keep_accepted_length():
    entered, release = threading.Event(), threading.Event()
    calls = []
    results = []

    def submit(tokens, _lookup_id, _configs=None):
        calls.append(len(tokens))
        if len(calls) == 1:
            entered.set()
            assert release.wait(3)
            return True
        return False

    inner = SimpleNamespace(submit_lookup=submit, preloaded_tokens=lambda _id: 8)
    wrapper = HitLimitLookupClient(
        inner, SimpleNamespace(hit_miss_ratio=0.5, chunk_size=4)
    )
    first = threading.Thread(
        target=lambda: results.append(wrapper.submit_lookup(list(range(12)), "r"))
    )
    second = threading.Thread(
        target=lambda: results.append(wrapper.submit_lookup(list(range(100)), "r"))
    )
    try:
        first.start()
        assert entered.wait(3)
        second.start()
        assert calls == [12]
        release.set()
        first.join(3)
        second.join(3)
        assert not first.is_alive() and not second.is_alive()
        assert results == [True, False]
        assert wrapper.preloaded_tokens("r") == 4
        assert wrapper._request_lengths == {"r": 12}
    finally:
        release.set()
        first.join(3)
        if second.ident is not None:
            second.join(3)
