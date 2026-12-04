# SPDX-License-Identifier: Apache-2.0
import logging
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgspec
import pytest
import zmq

from lmcache.inprocess.v1.lookup_client.async_lookup_message import LookupResponseMsg
from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupClient,
)
from lmcache.inprocess.v1.tier_pipeline import (
    PHASE_ABSENT,
    PHASE_PENDING,
    TierAdmission,
)


def make_client():
    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.lock = threading.Lock()
    client.tier_admission = TierAdmission()
    client._tier_epoch = {}
    client._tier_parts = {}
    client.world_size = 2
    client.push_sockets = [SimpleNamespace(send=MagicMock()) for _ in range(2)]
    client.token_database = SimpleNamespace(
        process_tokens=lambda _tokens, make_key: [(0, 4, 123)]
    )
    return client


@pytest.mark.parametrize("failure", ["hash", "encode"])
def test_lookup_preparation_failure_releases_window_without_cleanup(
    failure, monkeypatch
):
    client = make_client()
    if failure == "hash":
        client.token_database.process_tokens = MagicMock(
            side_effect=RuntimeError("hash")
        )
    else:
        monkeypatch.setattr(
            msgspec.msgpack, "encode", MagicMock(side_effect=RuntimeError("encode"))
        )
    with pytest.raises(RuntimeError, match=failure):
        client.submit_lookup([1, 2, 3, 4], "r")
    assert client.tier_admission.phase("r") == PHASE_ABSENT
    assert client.tier_admission.inflight() == 0
    assert client._tier_epoch == {} and client._tier_parts == {}
    for socket in client.push_sockets:
        socket.send.assert_not_called()


@pytest.mark.parametrize("failed_rank", [0, 1])
def test_partial_send_attempts_all_worker_cleanup_and_keeps_original_error(
    failed_rank, caplog
):
    client = make_client()
    seen = []

    def sender(rank):
        def send(payload, **kwargs):
            msg = msgspec.msgpack.decode(payload)
            seen.append((rank, msg, kwargs))
            if msg["type"] == "LookupRequestMsg" and rank == failed_rank:
                raise RuntimeError("request send failed")
            if msg["type"] == "LookupCleanupMsg" and rank == 0:
                raise RuntimeError("cleanup send failed")

        return send

    for rank, socket in enumerate(client.push_sockets):
        socket.send.side_effect = sender(rank)
    caplog.set_level(logging.WARNING, logger="lmcache")
    with pytest.raises(RuntimeError, match="request send failed"):
        client.submit_lookup([1, 2, 3, 4], "r")
    cleanup = [
        (rank, msg, kw) for rank, msg, kw in seen if msg["type"] == "LookupCleanupMsg"
    ]
    assert [rank for rank, _, _ in cleanup] == [0, 1]
    assert all(
        msg["epoch"] == 1 and kw["flags"] == zmq.NOBLOCK for _, msg, kw in cleanup
    )
    assert "Failed to send partial lookup cleanup to rank 0" in caplog.text
    assert client.tier_admission.phase("r") == PHASE_ABSENT
    assert client._tier_epoch == {} and client._tier_parts == {}
    client._collect_tier_response(LookupResponseMsg("r", 8, kind="lookup", epoch=1))
    assert client._tier_parts == {}


def test_failure_of_old_send_does_not_clear_new_generation():
    client = make_client()
    new_epoch = []
    seen_cleanup = []

    def send(payload, **_kwargs):
        msg = msgspec.msgpack.decode(payload)
        if msg["type"] == "LookupCleanupMsg":
            seen_cleanup.append(msg["epoch"])
            return
        with client.lock:
            client.tier_admission.retire("r")
            assert client.tier_admission.offer("r")
            new_epoch.append(client.tier_admission.generation("r"))
            client._tier_epoch["r"] = new_epoch[0]
        raise RuntimeError("old send failed")

    client.push_sockets[0].send.side_effect = send
    with pytest.raises(RuntimeError, match="old send failed"):
        client.submit_lookup([1, 2, 3, 4], "r")
    assert new_epoch[0] > 1 and client._tier_epoch["r"] == new_epoch[0]
    assert client.tier_admission.phase("r") == PHASE_PENDING
    assert seen_cleanup == [1]
