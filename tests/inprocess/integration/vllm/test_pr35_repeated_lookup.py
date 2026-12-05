# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import threading
import time

# Third Party
import pytest

# First Party
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl
from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupClient,
)
from lmcache.inprocess.v1.tier_pipeline import TierAdmission


@pytest.mark.parametrize("state", ["pending", "queued", "timeout", "ready", "miss"])
def test_repeated_lookup_does_not_repeat_cleanup(state):
    admission = TierAdmission()
    assert admission.offer("request")
    assert admission.offer("other")
    if state == "queued":
        admission.note("request", "lookup", 8)
    elif state == "ready":
        admission.note("request", "preloaded", 8)
    elif state == "miss":
        admission.note("request", "lookup", 0)
    elif state == "timeout":
        admission._offered_at["request"] = time.monotonic() - 10
    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.world_size = 1
    client.tier_admission = admission
    client._tier_epoch = {"request": admission.generation("request")}
    client._tier_parts = {}
    client.reqs_status = {}
    client.first_lookup_time = {}
    client.lock = threading.Lock()
    client._send_cleanup_message = MagicMock()
    impl = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    impl._manager = SimpleNamespace(lookup_client=client)
    impl.config = SimpleNamespace(
        split_metadata_lookup=True,
        enable_async_loading=True,
        lookup_timeout_ms=1 if state == "timeout" else 0,
        min_retrieve_tokens=0,
    )
    impl.kv_role = "kv_both"

    class Scheduler:
        pass

    scheduler = Scheduler()
    scheduler.kv_cache_manager = SimpleNamespace(
        block_pool=SimpleNamespace(
            get_num_free_blocks=lambda: int(state in ("pending", "queued"))
        )
    )
    impl._tier_block_pool = scheduler.kv_cache_manager.block_pool
    impl._tier_preempt_seen = {}
    impl._max_tokens_per_load = 0
    impl.load_specs = {}
    request = SimpleNamespace(request_id="request", num_tokens=12)

    first = impl.get_num_new_matched_tokens(request, 0)
    second = impl.get_num_new_matched_tokens(request, 0)

    assert first == second == (8 if state == "ready" else 0)
    assert client._send_cleanup_message.call_count == (
        1 if state in ("pending", "queued", "timeout") else 0
    )
    assert admission.phase("other") == "pending"
    if state == "ready":
        epoch = admission.generation("request")
        assert impl.load_specs["request"].lookup_epoch == epoch
        client.clear_lookup_status("request")
        assert impl.load_specs["request"].lookup_epoch == epoch


@pytest.mark.parametrize("missing", ["zero", "error", "gone"])
def test_same_schedule_pass_uses_current_hbm_availability(missing):
    admission = TierAdmission()
    assert admission.offer("first") and admission.offer("second")
    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.world_size = 1
    client.tier_admission = admission
    client._tier_epoch = {key: admission.generation(key) for key in ("first", "second")}
    client._tier_parts = {}
    client.lock = threading.Lock()
    client._send_cleanup_message = MagicMock()
    impl = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    impl._manager = SimpleNamespace(lookup_client=client)
    impl.config = SimpleNamespace(
        split_metadata_lookup=True,
        enable_async_loading=True,
        lookup_timeout_ms=0,
        min_retrieve_tokens=0,
    )
    impl.kv_role = "kv_both"
    impl._max_tokens_per_load = 0
    impl.load_specs = {}
    impl._tier_preempt_seen = {}

    class Scheduler:
        waiting = []
        skipped_waiting = []

    free = [1]

    def free_blocks():
        if free[0] is None:
            raise RuntimeError("block pool unavailable")
        return free[0]

    scheduler = Scheduler()
    scheduler.kv_cache_manager = SimpleNamespace(
        block_pool=SimpleNamespace(get_num_free_blocks=free_blocks)
    )
    impl._tier_block_pool = scheduler.kv_cache_manager.block_pool
    assert (
        impl.get_num_new_matched_tokens(
            SimpleNamespace(request_id="first", num_tokens=12), 0
        )
        == 0
    )
    if missing == "gone":
        impl._tier_block_pool = None
    else:
        free[0] = None if missing == "error" else 0
    assert (
        impl.get_num_new_matched_tokens(
            SimpleNamespace(request_id="second", num_tokens=12), 0
        )
        is None
    )
    assert admission.phase("second") == "pending"
    client._send_cleanup_message.assert_called_once()


def test_legacy_timeout_repeated_scheduler_lookup_stays_miss():
    # First Party
    from tests.inprocess.v1.lookup_client.test_split_lookup_send_failure import (
        make_client,
    )

    client = make_client()
    client.tier_admission = None
    client.config = SimpleNamespace(lookup_timeout_ms=1)
    client.lookup_backoff_time = 0
    client.reqs_status["request"] = None
    client.first_lookup_time["request"] = time.time() - 1
    impl = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    impl._manager = SimpleNamespace(lookup_client=client)
    impl.config = SimpleNamespace(
        split_metadata_lookup=False, enable_async_loading=True, min_retrieve_tokens=0
    )
    impl.kv_role = "kv_both"
    impl._max_tokens_per_load = 0
    impl.load_specs = {}
    request = SimpleNamespace(request_id="request", num_tokens=12)

    assert impl.get_num_new_matched_tokens(request, 0) == 0
    assert impl.get_num_new_matched_tokens(request, 0) == 0
    assert all(socket.send.call_count == 0 for socket in client.push_sockets)
