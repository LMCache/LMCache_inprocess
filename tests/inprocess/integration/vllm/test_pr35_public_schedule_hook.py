# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import threading

# Third Party
import pytest
import zmq

# First Party
from lmcache.inprocess.integration.vllm.lmcache_connector_v1 import (
    LMCacheConnectorV1Dynamic,
)
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl
from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupClient,
)
from lmcache.inprocess.v1.tier_pipeline import TierAdmission


class Client:
    def __init__(self):
        self.tier_admission = TierAdmission()
        self.sent = []
        self.retired = []
        self.cancelled = []

    def submit_lookup(self, _tokens, lookup_id, request_configs=None):
        if not self.tier_admission.offer(lookup_id):
            return False
        self.sent.append(lookup_id)
        return True

    def retire_lookup(self, request_id):
        self.retired.append(request_id)
        self.tier_admission.retire(request_id)

    def cancel_lookup(self, request_id):
        self.cancelled.append(request_id)
        self.tier_admission.mark_miss(request_id)

    def lookup_phase(self, request_id):
        return self.tier_admission.phase(request_id)

    def lookup_offered_at(self, request_id):
        return self.tier_admission.offered_at(request_id)

    def preloaded_tokens(self, request_id):
        return self.tier_admission.preloaded_tokens(request_id)


def make_impl(client, max_num_seqs=2):
    impl = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    impl._manager = SimpleNamespace(lookup_client=client)
    impl.config = SimpleNamespace(
        split_metadata_lookup=True,
        enable_async_loading=True,
        lookup_timeout_ms=0,
        min_retrieve_tokens=0,
    )
    impl._vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs)
    )
    impl._tier_preempt_seen = {}
    impl._tier_block_pool = None
    impl._prepare_lookup_tokens = lambda request: (request.all_token_ids, None)
    impl.kv_role = "kv_both"
    impl._max_tokens_per_load = 0
    impl.load_specs = {}
    return impl


def request(name):
    return SimpleNamespace(
        request_id=name,
        all_token_ids=list(range(12)),
        num_tokens=12,
        num_preemptions=0,
    )


def test_request_hook_starts_once_and_admits_ready():
    client = Client()
    impl = make_impl(client)
    req = request("a")
    assert impl.get_num_new_matched_tokens(req, 0) is None
    assert impl.get_num_new_matched_tokens(req, 0) is None
    assert client.sent == ["a"]
    client.tier_admission.note("a", "preloaded", 8)
    assert impl.get_num_new_matched_tokens(req, 0) == 8
    assert client.sent == ["a"]


def test_skip_prefix_cache_does_not_start_lookup():
    client = Client()
    impl = make_impl(client)
    req = request("skip")
    req.skip_reading_prefix_cache = True
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert client.sent == []
    assert client.cancelled == []


@pytest.mark.parametrize("ready", [False, True])
def test_skip_prefix_cache_retires_existing_lookup_once(ready):
    client = Client()
    impl = make_impl(client)
    req = request("skip")
    other = request("other")
    assert impl.get_num_new_matched_tokens(req, 0) is None
    assert impl.get_num_new_matched_tokens(other, 0) is None
    if ready:
        client.tier_admission.note("skip", "preloaded", 8)
    req.skip_reading_prefix_cache = True
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert client.retired == ["skip"]
    assert client.lookup_phase("other") == "pending"


def test_skip_prefix_cache_in_legacy_mode():
    client = Client()
    impl = make_impl(client)
    impl.config.split_metadata_lookup = False
    req = request("skip")
    req.skip_reading_prefix_cache = True
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert client.sent == [] and client.retired == []


@pytest.mark.parametrize("status", [8, 0, None, -1])
def test_legacy_skip_retires_only_completed_existing_lookup(status):
    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.world_size = 1
    client.tier_admission = None
    client.lock = threading.Lock()
    client.reqs_status = {} if status == -1 else {"skip": status}
    client.first_lookup_time = {"skip": 1.0}
    client.aborted_lookups = set()
    client._legacy_retiring = set()
    client._send_cleanup_message = MagicMock()
    impl = make_impl(client)
    impl.config.split_metadata_lookup = False
    req = request("skip")
    req.skip_reading_prefix_cache = True
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    if status in (8, 0):
        client._send_cleanup_message.assert_called_once_with(
            "skip", flags=0, ranks=(0,)
        )
        assert "skip" not in client.reqs_status
    else:
        client._send_cleanup_message.assert_not_called()
        if status is None:
            assert client.reqs_status["skip"] is None


def test_legacy_skip_retries_failed_completed_cleanup():
    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.world_size = 1
    client.tier_admission = None
    client.lock = threading.Lock()
    client.reqs_status = {"skip": 8}
    client.first_lookup_time = {"skip": 1.0}
    client.aborted_lookups = set()
    client._legacy_retiring = set()
    client._send_cleanup_message = MagicMock(
        side_effect=[RuntimeError("offline"), RuntimeError("offline"), None]
    )
    impl = make_impl(client)
    impl.config.split_metadata_lookup = False
    req = request("skip")
    req.skip_reading_prefix_cache = True
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert client.reqs_status["skip"] == 8
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert "skip" not in client.reqs_status
    assert client._send_cleanup_message.call_count == 3


@pytest.mark.parametrize("complete_before_finish", [False, True])
def test_legacy_pending_skip_keeps_cleanup_until_scheduler_can_send(
    complete_before_finish,
):
    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.world_size = 1
    client.tier_admission = None
    client.lock = threading.Lock()
    client.reqs_status = {"skip": None}
    client.first_lookup_time = {"skip": 1.0}
    client.aborted_lookups = set()
    client._legacy_retiring = set()
    client._send_cleanup_message = MagicMock()
    impl = make_impl(client)
    impl.config.split_metadata_lookup = False
    impl.config.get_extra_config_value = lambda *_args: False
    req = request("skip")
    req.skip_reading_prefix_cache = True
    req.status = None

    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert client.aborted_lookups == {"skip"}
    client.clear_lookup_status("skip")
    assert "skip" in client.reqs_status
    if complete_before_finish:
        client.reqs_status["skip"] = 8
    impl.request_finished(req, [])
    if complete_before_finish:
        client._send_cleanup_message.assert_called_once_with(
            "skip", flags=0, ranks=(0,)
        )
        assert "skip" not in client.reqs_status
    else:
        client._send_cleanup_message.assert_not_called()
        assert client.reqs_status["skip"] is None
        assert "skip" in client.aborted_lookups
        client.reqs_status["skip"] = 8
        client.drain_completed_legacy_aborts()
        client._send_cleanup_message.assert_called_once_with(
            "skip", flags=0, ranks=(0,)
        )
    assert client.lookup_cache("skip") == -1


def test_legacy_cleanup_blocks_id_reuse_until_send_finishes():
    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.world_size = 1
    client.tier_admission = None
    client.lock = threading.Lock()
    client.reqs_status = {"skip": 8}
    client.first_lookup_time = {"skip": 1.0}
    client.aborted_lookups = {"skip"}
    client._legacy_retiring = set()

    def send(_req_id, *, flags, ranks):
        assert flags == 0 and ranks == (0,)
        assert client.lookup_cache("skip") is None
        client.clear_lookup_status("skip")
        assert client.reqs_status["skip"] == 8

    client._send_cleanup_message = send
    assert client.retire_completed_legacy_lookup("skip")
    assert "skip" not in client.reqs_status
    assert client.lookup_cache("skip") == -1


def test_binding_and_window_are_per_connector():
    first, second = Client(), Client()
    impl = make_impl(first, max_num_seqs=1)
    other = make_impl(second)
    first_req, blocked = request("first"), request("blocked")
    assert impl.get_num_new_matched_tokens(first_req, 0) is None
    assert impl.get_num_new_matched_tokens(blocked, 0) is None
    assert first.sent == ["first"]
    pool = SimpleNamespace(get_num_free_blocks=lambda: 1)
    connector = LMCacheConnectorV1Dynamic.__new__(LMCacheConnectorV1Dynamic)
    connector._lmcache_engine = impl
    connector.bind_gpu_block_pool(pool)
    assert impl._tier_block_pool is pool and other._tier_block_pool is None
    assert impl.get_num_new_matched_tokens(first_req, 0) == 0
    assert first.cancelled == ["first"]
    assert other.get_num_new_matched_tokens(request("first"), 0) is None
    assert second.sent == ["first"]


def test_preemption_retires_old_generation_and_reoffers():
    client = Client()
    impl = make_impl(client, max_num_seqs=1)
    req = request("a")
    assert impl.get_num_new_matched_tokens(req, 0) is None
    epoch = client.tier_admission.generation("a")
    req.num_preemptions = 1
    assert impl.get_num_new_matched_tokens(req, 0) is None
    assert client.retired == ["a"] and client.sent == ["a", "a"]
    assert client.tier_admission.generation("a") > epoch


def test_unoffered_miss_remains_stable_when_window_later_opens():
    client = Client()
    impl = make_impl(client, max_num_seqs=1)
    first, blocked = request("first"), request("blocked")
    assert impl.get_num_new_matched_tokens(first, 0) is None
    impl.bind_gpu_block_pool(SimpleNamespace(get_num_free_blocks=lambda: 1))
    assert impl.get_num_new_matched_tokens(blocked, 0) == 0
    client.cancel_lookup("first")
    assert impl.get_num_new_matched_tokens(blocked, 0) == 0
    assert client.sent == ["first"]


def test_free_hbm_does_not_cancel_a_just_sent_lookup():
    client = Client()
    impl = make_impl(client)
    impl.bind_gpu_block_pool(SimpleNamespace(get_num_free_blocks=lambda: 1))
    req = request("a")
    assert impl.get_num_new_matched_tokens(req, 0) is None
    assert client.sent == ["a"] and client.cancelled == []
    client.tier_admission.note("a", "preloaded", 8)
    assert impl.get_num_new_matched_tokens(req, 0) == 8
    assert client.cancelled == []


def test_free_hbm_recomputes_if_lookup_still_pending_on_next_call():
    client = Client()
    impl = make_impl(client)
    impl.bind_gpu_block_pool(SimpleNamespace(get_num_free_blocks=lambda: 1))
    req = request("slow")
    assert impl.get_num_new_matched_tokens(req, 0) is None
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert client.sent == ["slow"] and client.cancelled == ["slow"]


def test_immediate_ready_response_does_not_wait_an_extra_turn():
    class ImmediateClient(Client):
        def submit_lookup(self, tokens, lookup_id, request_configs=None):
            sent = super().submit_lookup(tokens, lookup_id, request_configs)
            self.tier_admission.note(lookup_id, "preloaded", 8)
            return sent

    client = ImmediateClient()
    impl = make_impl(client)
    impl.bind_gpu_block_pool(SimpleNamespace(get_num_free_blocks=lambda: 1))
    assert impl.get_num_new_matched_tokens(request("ready"), 0) == 8
    assert client.cancelled == []


def test_legacy_failed_cleanup_keeps_id_reserved_until_retry():
    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.world_size = 1
    client.tier_admission = None
    client.lock = threading.Lock()
    client.reqs_status = {"skip": 8}
    client.first_lookup_time = {"skip": 1.0}
    client.aborted_lookups = {"skip"}
    client._legacy_retiring = set()
    client._send_cleanup_message = MagicMock(
        side_effect=[RuntimeError("offline"), RuntimeError("offline"), None]
    )
    client._cleanup_finished_aborted_lookups(nonblocking=True)
    assert client.reqs_status["skip"] == 8
    assert client.lookup_cache("skip") is None
    assert client.reqs_status["skip"] == 8
    client._cleanup_finished_aborted_lookups(nonblocking=True)
    assert "skip" not in client.reqs_status
    assert "skip" not in client.aborted_lookups


def test_split_send_timeout_is_stable_miss_without_affecting_other_request():
    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.world_size = 1
    client.lock = threading.Lock()
    client.tier_admission = TierAdmission()
    client._tier_epoch = {}
    client._tier_parts = {}
    client.world_size = 2
    first = MagicMock()
    second = MagicMock(side_effect=zmq.Again())
    client.push_sockets = [SimpleNamespace(send=first), SimpleNamespace(send=second)]
    client.token_database = SimpleNamespace(
        process_tokens=lambda _tokens, make_key: [(0, 4, 123)]
    )
    impl = make_impl(client)
    req = request("failed")
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert client.lookup_phase("failed") == "miss"
    assert client.tier_admission.inflight() == 0
    assert first.call_count == 2  # query and cleanup for accepted request
    assert second.call_count == 1  # Again means this rank did not accept it
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert first.call_count == 2
    second.side_effect = None
    assert impl.get_num_new_matched_tokens(request("other"), 0) is None
    assert client.lookup_phase("other") == "pending"


def test_split_other_submission_errors_are_not_hidden():
    client = Client()
    client.submit_lookup = MagicMock(side_effect=ValueError("broken"))
    with pytest.raises(ValueError, match="broken"):
        make_impl(client).get_num_new_matched_tokens(request("req"), 0)


def test_worker_failure_is_cleaned_by_scheduler_on_next_request():
    client = Client()
    impl = make_impl(client)
    req = request("failed")
    assert impl.get_num_new_matched_tokens(req, 0) is None
    client.tier_admission.note("failed", "failed", 0)
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert client.cancelled == ["failed"]
    assert impl.get_num_new_matched_tokens(req, 0) == 0
    assert client.cancelled == ["failed"]
