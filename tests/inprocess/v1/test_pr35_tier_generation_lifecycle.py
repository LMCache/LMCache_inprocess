# SPDX-License-Identifier: Apache-2.0
# Standard
from concurrent.futures import ThreadPoolExecutor
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.lookup_client.async_lookup_message import LookupResponseMsg
from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupClient,
)
from lmcache.inprocess.v1.tier_pipeline import PHASE_PENDING, PHASE_READY, TierAdmission


@pytest.mark.parametrize("finish", ["clear", "retire"])
def test_completed_ids_do_not_leave_generation_entries(finish):
    admission = TierAdmission()
    for index in range(1000):
        req_id = f"req-{index}"
        assert admission.offer(req_id)
        getattr(admission, finish)(req_id)
    assert not admission._generation
    assert not admission._phase
    assert not admission._offered_at
    assert not admission._preloaded


def test_reused_id_ignores_old_ack_after_clear():
    admission = TierAdmission()
    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.tier_admission = admission
    client._tier_epoch = {}
    client._tier_parts = {}
    client.reqs_status = {}
    client.first_lookup_time = {}
    client.lock = threading.Lock()
    client.world_size = 1
    assert admission.offer("req")
    old = admission.generation("req")
    client._tier_epoch["req"] = old
    client.clear_lookup_status("req")
    assert admission.offer("req")
    new = admission.generation("req")
    client._tier_epoch["req"] = new
    assert new > old
    client._collect_tier_response(
        LookupResponseMsg(
            lookup_id="req", num_hit_tokens=4, kind="preloaded", epoch=old, worker_id=0
        )
    )
    assert admission.phase("req") == PHASE_PENDING
    client._collect_tier_response(
        LookupResponseMsg(
            lookup_id="req", num_hit_tokens=4, kind="preloaded", epoch=new, worker_id=0
        )
    )
    assert admission.phase("req") == PHASE_READY


def test_concurrent_offers_have_unique_generations():
    admission = TierAdmission()

    def offer(index):
        req_id = str(index)
        assert admission.offer(req_id)
        return admission.generation(req_id)

    with ThreadPoolExecutor(max_workers=8) as pool:
        generations = list(pool.map(offer, range(200)))
    assert len(set(generations)) == 200
