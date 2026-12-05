# SPDX-License-Identifier: Apache-2.0
# Standard
from unittest.mock import MagicMock
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.lookup_client.async_lookup_message import LookupResponseMsg
from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupClient,
)
from lmcache.inprocess.v1.tier_pipeline import PHASE_PENDING, PHASE_READY, TierAdmission


@pytest.mark.parametrize("action", ["clear", "retire", "cancel"])
def test_response_fragment_and_epoch_retirement_are_atomic(action):
    entered, resume, done = threading.Event(), threading.Event(), threading.Event()

    class PausingEpochs(dict):
        def get(self, key, default=None):
            value = super().get(key, default)
            if not entered.is_set():
                entered.set()
                assert resume.wait(3)
            return value

    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.lock = threading.Lock()
    client.world_size = 2
    client.tier_admission = TierAdmission()
    assert client.tier_admission.offer("r")
    old_epoch = client.tier_admission.generation("r")
    client._tier_epoch = PausingEpochs({"r": old_epoch})
    client._tier_parts = {}
    client.reqs_status = {}
    client.first_lookup_time = {}
    client._send_cleanup_message = MagicMock()
    msg = LookupResponseMsg("r", 8, kind="preloaded", epoch=old_epoch, worker_id=0)
    collector = threading.Thread(target=client._collect_tier_response, args=(msg,))

    def cleanup():
        if action == "clear":
            client.clear_lookup_status("r")
        elif action == "retire":
            client.retire_lookup("r")
        else:
            client.cancel_lookup("r")
        done.set()

    cleaner = threading.Thread(target=cleanup)
    try:
        collector.start()
        assert entered.wait(3)
        cleaner.start()
        assert not done.wait(0.05)
        resume.set()
        collector.join(3)
        cleaner.join(3)
        assert not collector.is_alive() and not cleaner.is_alive()
        assert client._tier_parts == {} and "r" not in client._tier_epoch
        client.clear_lookup_status("r")
        assert client.tier_admission.offer("r")
        new_epoch = client.tier_admission.generation("r")
        client._tier_epoch["r"] = new_epoch
        client._collect_tier_response(msg)
        fresh = LookupResponseMsg(
            "r", 4, kind="preloaded", epoch=new_epoch, worker_id=0
        )
        client._collect_tier_response(fresh)
        assert client.tier_admission.phase("r") == PHASE_PENDING
        other = LookupResponseMsg(
            "r", 4, kind="preloaded", epoch=new_epoch, worker_id=1
        )
        client._collect_tier_response(other)
        assert client.tier_admission.phase("r") == PHASE_READY
        assert client.tier_admission.preloaded_tokens("r") == 4
    finally:
        resume.set()
        collector.join(3)
        if cleaner.ident is not None:
            cleaner.join(3)


def test_unregistered_zero_epoch_response_is_ignored():
    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.lock = threading.Lock()
    client.world_size = 2
    client.tier_admission = TierAdmission()
    client._tier_epoch = {}
    client._tier_parts = {}
    client._collect_tier_response(
        LookupResponseMsg("r", 4, kind="lookup", epoch=0, worker_id=0)
    )
    assert client._tier_parts == {}
