# SPDX-License-Identifier: Apache-2.0
"""Legacy cleanup and result lifetime through lookup wrappers."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock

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
