# SPDX-License-Identifier: Apache-2.0
"""Legacy cleanup and result lifetime through lookup wrappers."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorV1Impl,
    RequestStatus,
)
from lmcache.inprocess.v1.lookup_client.chunk_statistics_lookup_client import (
    ChunkStatisticsLookupClient,
)
from lmcache.inprocess.v1.lookup_client.hit_limit_lookup_client import (
    HitLimitLookupClient,
)
from tests.inprocess.v1.lookup_client.test_split_lookup_send_failure import make_client


def wrap(client, mode):
    if mode in ("hit", "both"):
        client = HitLimitLookupClient(
            client, SimpleNamespace(hit_miss_ratio=0.5, chunk_size=4)
        )
    if mode in ("stats", "both"):
        wrapper = ChunkStatisticsLookupClient.__new__(ChunkStatisticsLookupClient)
        wrapper.actual_lookup_client = client
        client = wrapper
    return client


def adapter(client):
    impl = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    impl._manager = SimpleNamespace(lookup_client=client, lmcache_engine=None)
    impl.config = SimpleNamespace(
        split_metadata_lookup=False,
        enable_async_loading=True,
        get_extra_config_value=lambda _key, default: default,
    )
    impl.kv_role = "kv_both"
    impl.async_loading = True
    impl.use_layerwise = False
    impl.load_specs = {}
    impl._request_trackers = {}
    return impl


@pytest.mark.parametrize("mode", ["plain", "hit", "stats", "both"])
@pytest.mark.parametrize("finished", [False, True])
def test_skip_reading_retires_or_abandons_wrapped_legacy_lookup(mode, finished):
    client = make_client()
    client.tier_admission = None
    client.reqs_status["r"] = 8 if finished else None
    client._send_cleanup_message = MagicMock()
    impl = adapter(wrap(client, mode))
    request = SimpleNamespace(
        request_id="r", num_tokens=12, skip_reading_prefix_cache=True
    )
    assert impl.get_num_new_matched_tokens(request, 0) == 0
    if finished:
        assert "r" not in client.reqs_status
        assert client._send_cleanup_message.call_count == 2
    else:
        assert client.reqs_status["r"] is None
        assert "r" in client.aborted_lookups
        client._send_cleanup_message.assert_not_called()


@pytest.mark.parametrize("mode", ["plain", "hit", "stats", "both"])
@pytest.mark.parametrize("aborted", [False, True])
def test_request_finished_forgets_miss_without_dropping_pending_cleanup(mode, aborted):
    client = make_client()
    client.tier_admission = None
    client._legacy_misses = {"r", "other"}
    client.reqs_status["r"] = None
    client.aborted_lookups.add("r")
    impl = adapter(wrap(client, mode))
    request = SimpleNamespace(
        request_id="r", status=RequestStatus.FINISHED_ABORTED if aborted else object()
    )
    assert impl.request_finished(request, []) == (False, None)
    assert impl.request_finished(request, []) == (False, None)
    assert client._legacy_misses == {"other"}
    assert client.reqs_status["r"] is None
    assert "r" in client.aborted_lookups


@pytest.mark.parametrize("mode", ["hit", "stats", "both"])
def test_legacy_wrapper_optional_methods_accept_clients_without_support(mode):
    wrapped = wrap(SimpleNamespace(), mode)
    assert not wrapped.abandon_pending_legacy_lookup("r")
    assert not wrapped.retire_completed_legacy_lookup("r")
    wrapped.drain_completed_legacy_aborts()
    wrapped.forget_legacy_miss("r")


@pytest.mark.parametrize("mode", ["plain", "hit", "stats", "both"])
def test_wrapped_client_drains_completed_legacy_abort(mode):
    client = make_client()
    client.tier_admission = None
    client.reqs_status["r"] = 8
    client.aborted_lookups.add("r")
    client._send_cleanup_message = MagicMock()
    wrap(client, mode).drain_completed_legacy_aborts()
    assert "r" not in client.reqs_status
    assert client._send_cleanup_message.call_count == 2


def test_failed_wrapped_close_preserves_state_for_retry():
    base = SimpleNamespace(close=MagicMock(side_effect=[RuntimeError("pending"), None]))
    hit = HitLimitLookupClient(base, SimpleNamespace(hit_miss_ratio=0.5, chunk_size=4))
    hit._request_lengths["r"] = 12
    stats = ChunkStatisticsLookupClient.__new__(ChunkStatisticsLookupClient)
    stats.actual_lookup_client = hit
    stats.enabled = True
    stats.stop_statistics = MagicMock()
    stats.recorder = SimpleNamespace(close=MagicMock())
    with pytest.raises(RuntimeError, match="pending"):
        stats.close()
    assert hit._request_lengths == {"r": 12}
    stats.stop_statistics.assert_not_called()
    stats.recorder.close.assert_not_called()
    stats.close()
    assert not hit._request_lengths
    stats.stop_statistics.assert_called_once()
    stats.recorder.close.assert_called_once()


@pytest.mark.parametrize("statistics", [False, True])
def test_legacy_async_hit_limit_applies_to_repeated_cached_results(statistics):
    base = SimpleNamespace(
        lookup=MagicMock(return_value=None),
        lookup_cache=MagicMock(side_effect=[-1, None, 8, 8]),
        clear_lookup_status=MagicMock(),
    )
    limited = HitLimitLookupClient(
        base, SimpleNamespace(hit_miss_ratio=0.5, chunk_size=4)
    )
    client = limited
    if statistics:
        stats = ChunkStatisticsLookupClient.__new__(ChunkStatisticsLookupClient)
        stats.actual_lookup_client = limited
        stats._record_lookup = MagicMock()
        client = stats
    assert client.lookup_cache("r") == -1
    assert client.lookup(list(range(8)), "r") is None
    assert client.lookup_cache("r") is None
    assert client.lookup_cache("r") == 4
    assert client.lookup_cache("r") == 4
    assert limited._request_lengths == {"r": 8}
    client.clear_lookup_status("r")
    assert not limited._request_lengths
    base.clear_lookup_status.assert_called_once_with("r")


def test_legacy_hit_limit_retains_timeout_and_clears_on_finish():
    base = SimpleNamespace(
        lookup=MagicMock(return_value=0),
        lookup_cache=MagicMock(return_value=0),
        forget_legacy_miss=MagicMock(),
    )
    limited = HitLimitLookupClient(
        base, SimpleNamespace(hit_miss_ratio=0.5, chunk_size=4)
    )
    assert limited.lookup(list(range(8)), "r") == 0
    assert limited.lookup_cache("r") == 0
    limited.forget_legacy_miss("r")
    assert not limited._request_lengths
    base.forget_legacy_miss.assert_called_once_with("r")


def test_legacy_hit_limit_removes_length_after_lookup_error():
    base = SimpleNamespace(lookup=MagicMock(side_effect=RuntimeError("failed")))
    limited = HitLimitLookupClient(
        base, SimpleNamespace(hit_miss_ratio=0.5, chunk_size=4)
    )
    with pytest.raises(RuntimeError, match="failed"):
        limited.lookup(list(range(8)), "r")
    assert not limited._request_lengths


def test_legacy_hit_limit_still_applies_to_synchronous_result():
    base = SimpleNamespace(lookup=MagicMock(return_value=8))
    limited = HitLimitLookupClient(
        base, SimpleNamespace(hit_miss_ratio=0.5, chunk_size=4)
    )
    assert limited.lookup(list(range(8)), "r") == 4
    limited.forget_legacy_miss("r")
    assert not limited._request_lengths


@pytest.mark.parametrize("statistics", [False, True])
def test_legacy_hit_limit_caps_repeated_scheduler_results(monkeypatch, statistics):
    # First Party
    from lmcache.inprocess.v1.lookup_client.async_lookup_message import (
        LookupResponseMsg,
    )
    import lmcache.inprocess.integration.vllm.vllm_v1_adapter as adapter_module

    monkeypatch.setattr(
        adapter_module, "extract_mm_features", lambda _request: (None, None)
    )
    monkeypatch.setattr(adapter_module, "extract_request_configs", lambda _params: None)
    base = make_client()
    base.tier_admission = None
    base.config = SimpleNamespace(lookup_timeout_ms=10000)
    base.lookup_backoff_time = 0
    limited = HitLimitLookupClient(
        base, SimpleNamespace(hit_miss_ratio=0.5, chunk_size=4)
    )
    client = limited
    if statistics:
        stats = ChunkStatisticsLookupClient.__new__(ChunkStatisticsLookupClient)
        stats.actual_lookup_client = limited
        stats._record_lookup = MagicMock()
        client = stats
    impl = adapter(client)
    impl.config.min_retrieve_tokens = 0
    impl._requests_priority = {}
    impl._max_tokens_per_load = 0
    impl.skip_last_n_tokens = 0
    request = SimpleNamespace(
        request_id="r",
        num_tokens=8,
        all_token_ids=list(range(8)),
        sampling_params=None,
        priority=0,
    )
    assert impl.get_num_new_matched_tokens(request, 0) is None
    for rank in range(2):
        base._collect_legacy_response(LookupResponseMsg("r", 8, worker_id=rank))
    assert impl.get_num_new_matched_tokens(request, 0) == 4
    assert impl.get_num_new_matched_tokens(request, 0) == 4
    assert all(socket.send.call_count == 1 for socket in base.push_sockets)
    assert impl.load_specs["r"].lmcache_cached_tokens == 4


def test_legacy_hit_limit_preserves_cap_during_concurrent_clear():
    entered, release = threading.Event(), threading.Event()

    def cached(_lookup_id):
        entered.set()
        assert release.wait(5)
        return 8

    base = SimpleNamespace(lookup_cache=cached, clear_lookup_status=MagicMock())
    limited = HitLimitLookupClient(
        base, SimpleNamespace(hit_miss_ratio=0.5, chunk_size=4)
    )
    limited._request_lengths["r"] = 8
    results = []
    reader = threading.Thread(target=lambda: results.append(limited.lookup_cache("r")))
    clearer = threading.Thread(target=limited.clear_lookup_status, args=("r",))
    reader.start()
    try:
        assert entered.wait(5)
        clearer.start()
        release.set()
        reader.join(5)
        clearer.join(5)
    finally:
        release.set()
        reader.join(5)
        if clearer.ident is not None:
            clearer.join(5)
    assert not reader.is_alive() and not clearer.is_alive()
    assert results == [4]
    assert not limited._request_lengths


def test_hit_limit_preserves_cached_result_when_original_length_unknown():
    base = SimpleNamespace(lookup_cache=MagicMock(return_value=8))
    limited = HitLimitLookupClient(
        base, SimpleNamespace(hit_miss_ratio=0.5, chunk_size=4)
    )
    assert limited.lookup_cache("external") == 8
