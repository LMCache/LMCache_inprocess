# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import logging
import threading
import time

# Third Party
import msgspec
import pytest
import zmq

# First Party
from lmcache.inprocess.v1.lookup_client.async_lookup_message import (
    LookupCleanupAckMsg,
    LookupResponseMsg,
)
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
    client.reqs_status = {}
    client.first_lookup_time = {}
    client.res_for_each_worker = {}
    client.aborted_lookups = set()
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
    assert "Failed to send tier cleanup for r epoch 1 to rank 0" in caplog.text
    assert client._tier_cleanup_pending == {("r", 1): {0, 1}}
    assert client.tier_admission.phase("r") == PHASE_ABSENT
    assert client._tier_epoch == {} and client._tier_parts == {}
    client._collect_tier_response(
        LookupResponseMsg("r", 8, kind="lookup", epoch=1, worker_id=0)
    )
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


@pytest.mark.parametrize("failed_rank", [0, 1])
@pytest.mark.parametrize("early_response", [False, True])
def test_legacy_partial_timeout_retires_only_successful_workers(
    failed_rank, early_response
):
    client = make_client()
    client.tier_admission = None
    client.reqs_status = {"r": None}
    client.res_for_each_worker = {}
    client.aborted_lookups = set()
    client._legacy_retiring = set()
    client._legacy_partial_ranks = {}
    client.first_lookup_time = {"r": 1.0}
    client.lookup_backoff_time = 0
    seen = []

    def send(rank):
        def inner(payload, **kwargs):
            message = msgspec.msgpack.decode(payload)
            seen.append((rank, message["type"]))
            if message["type"] == "LookupRequestMsg" and rank == failed_rank:
                if early_response and rank == 1:
                    with client.lock:
                        client.res_for_each_worker["r"] = [8]
                raise zmq.Again()

        return inner

    for rank in range(2):
        client.push_sockets[rank].send.side_effect = send(rank)
    assert client.lookup([1, 2, 3, 4], "r") == 0
    assert "r" in client.aborted_lookups
    if failed_rank == 1 and not early_response:
        client.running = True
        client._push_dispatcher = object()

        def recv(**_kwargs):
            client.running = False
            return msgspec.msgpack.encode(LookupResponseMsg("r", 8))

        client.pull_socket = SimpleNamespace(recv=recv)
        client.process_responses_from_workers()
    else:
        client._cleanup_finished_aborted_lookups(nonblocking=True)
    assert "r" not in client.reqs_status
    assert "r" not in client.aborted_lookups
    assert "r" not in client._legacy_partial_ranks
    cleanup_ranks = [rank for rank, typ in seen if typ == "LookupCleanupMsg"]
    assert cleanup_ranks == list(range(failed_rank))


def test_legacy_partial_timeout_keeps_id_until_response_and_cleanup():
    client = make_client()
    client.tier_admission = None
    client.reqs_status = {"r": None}
    client.res_for_each_worker = {}
    client.aborted_lookups = set()
    client._legacy_retiring = set()
    client._legacy_partial_ranks = {}
    client.first_lookup_time = {"r": 1.0}
    client.push_sockets[1].send.side_effect = zmq.Again()
    assert client.lookup([1, 2, 3, 4], "r") == 0
    client.clear_lookup_status("r")
    assert client.lookup_cache("r") is None
    assert client.reqs_status["r"] is None
    assert client._legacy_partial_ranks["r"] == (0,)


def test_legacy_partial_cleanup_failure_retains_id_for_retry():
    client = make_client()
    client.tier_admission = None
    client.reqs_status = {"r": 8}
    client.res_for_each_worker = {}
    client.aborted_lookups = {"r"}
    client._legacy_retiring = set()
    client._legacy_partial_ranks = {"r": (0,)}
    client.first_lookup_time = {"r": 1.0}
    client.push_sockets[0].send.side_effect = [zmq.Again(), None]
    client._cleanup_finished_aborted_lookups(nonblocking=True)
    assert client.reqs_status["r"] == 8
    assert client.lookup_cache("r") == -1
    assert "r" not in client.aborted_lookups
    assert client.push_sockets[0].send.call_count == 2
    client.push_sockets[1].send.assert_not_called()


def test_legacy_preparation_again_is_not_treated_as_send_timeout():
    client = make_client()
    client.tier_admission = None
    client._legacy_partial_ranks = {}
    client.token_database.process_tokens = MagicMock(side_effect=zmq.Again())
    with pytest.raises(zmq.Again):
        client.lookup([1, 2, 3, 4], "r")
    assert client._legacy_partial_ranks == {}


def test_legacy_timeout_still_falls_back_if_cleanup_wins_race():
    client = make_client()
    client.tier_admission = None
    client.reqs_status = {"r": None}
    client.res_for_each_worker = {}
    client.aborted_lookups = set()
    client._legacy_retiring = set()
    client._legacy_partial_ranks = {}
    client.first_lookup_time = {"r": 1.0}
    client.push_sockets[0].send.side_effect = zmq.Again()
    submit = client.submit_lookup

    def submit_with_concurrent_cleanup(*args, **kwargs):
        try:
            return submit(*args, **kwargs)
        except zmq.Again:
            client._cleanup_finished_aborted_lookups(nonblocking=True)
            assert "r" not in client._legacy_partial_ranks
            raise

    client.submit_lookup = submit_with_concurrent_cleanup
    assert client.lookup([1, 2, 3, 4], "r") == 0


@pytest.mark.parametrize("end", ["clear", "retire", "cancel"])
def test_scheduler_tier_metrics_follow_partial_response_lifecycle(end):
    client = make_client()
    client.first_lookup_time = {}
    client.reqs_status = {}
    client._tier_metrics = {"epochs": MagicMock(), "partial_responses": MagicMock()}
    assert client.submit_lookup([1, 2, 3, 4], "r")
    client._tier_metrics["epochs"].set.assert_called_with(1)
    client._collect_tier_response(
        LookupResponseMsg("r", 8, kind="lookup", epoch=1, worker_id=0)
    )
    client._tier_metrics["partial_responses"].set.assert_called_with(1)
    if end == "clear":
        client.clear_lookup_status("r")
    elif end == "retire":
        client.retire_lookup("r")
    else:
        client.cancel_lookup("r")
    client._tier_metrics["epochs"].set.assert_called_with(0)
    client._tier_metrics["partial_responses"].set.assert_called_with(0)


def test_scheduler_tier_metrics_recover_after_send_failure():
    client = make_client()
    client._tier_metrics = {"epochs": MagicMock(), "partial_responses": MagicMock()}
    client.push_sockets[0].send.side_effect = RuntimeError("send")
    with pytest.raises(RuntimeError, match="send"):
        client.submit_lookup([1, 2, 3, 4], "r")
    assert client._tier_metrics["epochs"].set.call_args_list[0].args == (1,)
    client._tier_metrics["epochs"].set.assert_called_with(0)
    client._tier_metrics["partial_responses"].set.assert_called_with(0)


def test_legacy_ignores_untracked_and_duplicate_responses():
    client = make_client()
    client.tier_admission = None
    client.reqs_status = {}
    client.first_lookup_time = {}
    client.res_for_each_worker = {}
    client.aborted_lookups = set()
    assert client.submit_lookup([1, 2, 3, 4], "active")
    messages = iter(
        [
            LookupResponseMsg("unknown", 8),
            LookupResponseMsg("active", 8),
            LookupResponseMsg("active", 4),
            LookupResponseMsg("active", 2),
        ]
    )

    def recv(copy=False):
        try:
            return msgspec.msgpack.encode(next(messages))
        except StopIteration:
            client.running = False
            raise zmq.Again() from None

    client.pull_socket = SimpleNamespace(recv=recv)
    client.running = True
    client.process_responses_from_workers()
    assert client.reqs_status == {"active": 4}
    assert client.res_for_each_worker == {}


def test_legacy_clear_discards_partial_responses():
    client = make_client()
    client.tier_admission = None
    client.reqs_status = {"r": None}
    client.first_lookup_time = {"r": 0}
    client.res_for_each_worker = {"r": [8]}
    client.clear_lookup_status("r")
    assert not client.reqs_status
    assert not client.res_for_each_worker


def test_direct_legacy_preparation_failure_removes_registration():
    client = make_client()
    client.tier_admission = None
    client.token_database.process_tokens = MagicMock(side_effect=ValueError("hash"))
    with pytest.raises(ValueError, match="hash"):
        client.submit_lookup([1], "r")
    assert "r" not in client.reqs_status
    assert "r" not in client.first_lookup_time


@pytest.mark.parametrize("failed_rank", [0, 1])
@pytest.mark.parametrize("early_response", [False, True])
def test_legacy_ambiguous_send_keeps_failing_worker_until_cleanup(
    failed_rank, early_response
):
    client = make_client()
    client.tier_admission = None
    client._legacy_partial_ranks = {}
    client._legacy_retiring = set()
    sent = []

    def send(rank):
        def inner(payload, **_kwargs):
            message = msgspec.msgpack.decode(payload)
            sent.append((rank, message["type"]))
            if message["type"] == "LookupRequestMsg" and rank == failed_rank:
                if early_response:
                    client._collect_legacy_response(
                        LookupResponseMsg("r", 8, worker_id=rank)
                    )
                raise ValueError("injected ambiguous send error")

        return inner

    for rank in range(2):
        client.push_sockets[rank].send.side_effect = send(rank)
    with pytest.raises(ValueError, match="injected ambiguous send error"):
        client.submit_lookup([1, 2, 3, 4], "r")
    assert client._legacy_partial_ranks["r"] == tuple(range(failed_rank + 1))
    assert "r" in client.aborted_lookups
    client._cleanup_finished_aborted_lookups(nonblocking=True)
    if not early_response or failed_rank:
        assert "r" in client.reqs_status
        assert not [item for item in sent if item[1] == "LookupCleanupMsg"]
    for rank in range(failed_rank + 1):
        if not early_response or rank != failed_rank:
            client._collect_legacy_response(LookupResponseMsg("r", 8, worker_id=rank))
    client._cleanup_finished_aborted_lookups(nonblocking=True)
    assert "r" not in client.reqs_status
    assert "r" not in client.aborted_lookups
    assert "r" not in client._legacy_partial_ranks
    assert [rank for rank, typ in sent if typ == "LookupCleanupMsg"] == list(
        range(failed_rank + 1)
    )


@pytest.mark.parametrize("prior", ["pending", "partial", "queued"])
def test_one_worker_failure_marks_failed_and_cleanup_cancels_every_rank(prior):
    # First Party
    from lmcache.inprocess.v1.tier_pipeline import PHASE_FAILED, PHASE_MISS

    client = make_client()
    assert client.submit_lookup([1, 2, 3, 4], "r")
    epoch = client._tier_epoch["r"]
    if prior in ("partial", "queued"):
        client._collect_tier_response(
            LookupResponseMsg("r", 4, kind="lookup", epoch=epoch, worker_id=0)
        )
    if prior == "queued":
        client._collect_tier_response(
            LookupResponseMsg("r", 4, kind="lookup", epoch=epoch, worker_id=1)
        )
        assert client.lookup_phase("r") == "queued"
    client._collect_tier_response(
        LookupResponseMsg("r", 0, kind="failed", epoch=epoch, worker_id=0)
    )
    assert client.lookup_phase("r") == PHASE_FAILED
    assert not client._tier_parts
    client._collect_tier_response(
        LookupResponseMsg("r", 4, kind="preloaded", epoch=epoch, worker_id=0)
    )
    assert client.lookup_phase("r") == PHASE_FAILED
    assert not client._tier_parts
    client.cancel_lookup("r")
    assert client.lookup_phase("r") == PHASE_MISS
    for socket in client.push_sockets:
        sent = [
            msgspec.msgpack.decode(call.args[0]) for call in socket.send.call_args_list
        ]
        assert sent[-1]["type"] == "LookupCleanupMsg"
        assert sent[-1]["epoch"] == epoch
    client._collect_tier_response(
        LookupResponseMsg("r", 0, kind="failed", epoch=epoch, worker_id=0)
    )
    assert client.lookup_phase("r") == PHASE_MISS
    assert not client._tier_parts


def test_stale_worker_failure_cannot_cancel_new_epoch():
    client = make_client()
    assert client.submit_lookup([1, 2, 3, 4], "r")
    old = client._tier_epoch["r"]
    client.retire_lookup("r")
    assert client.submit_lookup([1, 2, 3, 4], "r")
    current = client._tier_epoch["r"]
    assert current != old
    client._collect_tier_response(
        LookupResponseMsg("r", 0, kind="failed", epoch=old, worker_id=0)
    )
    assert client.lookup_phase("r") == PHASE_PENDING
    assert client._tier_epoch["r"] == current


@pytest.mark.parametrize("action", ["cancel", "retire"])
@pytest.mark.parametrize("failed_rank", [0, 1])
def test_tier_cleanup_retries_only_unsent_rank(action, failed_rank):
    client = make_client()
    metrics = {
        name: MagicMock()
        for name in ("epochs", "partial_responses", "pending_cleanups")
    }
    client._tier_metrics = metrics
    assert client.submit_lookup([1, 2, 3, 4], "r")
    epoch = client._tier_epoch["r"]
    for socket in client.push_sockets:
        socket.send.reset_mock()
    client.push_sockets[failed_rank].send.side_effect = [RuntimeError("blocked"), None]
    getattr(client, f"{action}_lookup")("r")
    assert client._tier_cleanup_pending == {("r", epoch): {0, 1}}
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, 1 - failed_rank))
    assert client._tier_cleanup_pending == {("r", epoch): {failed_rank}}
    metrics["pending_cleanups"].set.assert_called_with(1)
    assert all(socket.send.call_count == 1 for socket in client.push_sockets)
    client._retry_tier_cleanups(force=True)
    assert client._tier_cleanup_pending == {("r", epoch): {failed_rank}}
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, failed_rank))
    assert not client._tier_cleanup_pending
    metrics["pending_cleanups"].set.assert_called_with(0)
    assert client.push_sockets[failed_rank].send.call_count == 2
    assert client.push_sockets[1 - failed_rank].send.call_count == 1
    for socket in client.push_sockets:
        message = msgspec.msgpack.decode(socket.send.call_args.args[0])
        assert message["type"] == "LookupCleanupMsg" and message["epoch"] == epoch


def test_tier_cleanup_encoding_failure_is_retained(monkeypatch):
    client = make_client()
    assert client.submit_lookup([1, 2, 3, 4], "r")
    epoch = client._tier_epoch["r"]
    with monkeypatch.context() as patch:
        patch.setattr(
            msgspec.msgpack, "encode", MagicMock(side_effect=ValueError("bad"))
        )
        client.cancel_lookup("r")
    assert client._tier_cleanup_pending == {("r", epoch): {0, 1}}
    client._retry_tier_cleanups(force=True)
    assert client._tier_cleanup_pending == {("r", epoch): {0, 1}}
    for rank in (0, 1):
        client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, rank))
    assert not client._tier_cleanup_pending


def test_pending_old_cleanup_keeps_original_epoch_after_id_reuse():
    client = make_client()
    assert client.submit_lookup([1, 2, 3, 4], "r")
    old_epoch = client._tier_epoch["r"]
    client.push_sockets[0].send.side_effect = RuntimeError("blocked")
    client.retire_lookup("r")
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", old_epoch, 1))
    assert client._tier_cleanup_pending == {("r", old_epoch): {0}}
    client.push_sockets[0].send.side_effect = None
    assert client.submit_lookup([1, 2, 3, 4], "r")
    new_epoch = client._tier_epoch["r"]
    assert new_epoch != old_epoch
    client._retry_tier_cleanups(force=True)
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", old_epoch, 0))
    assert not client._tier_cleanup_pending
    client._collect_tier_response(
        LookupResponseMsg("r", 0, kind="failed", epoch=old_epoch, worker_id=0)
    )
    assert client._tier_epoch["r"] == new_epoch
    assert client.lookup_phase("r") == PHASE_PENDING


def test_tier_cleanup_retry_is_serialized_across_threads():
    client = make_client()
    assert client.submit_lookup([1, 2, 3, 4], "r")
    client.push_sockets[0].send.side_effect = RuntimeError("blocked")
    epoch = client._tier_epoch["r"]
    client.cancel_lookup("r")
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, 1))
    assert len(client._tier_cleanup_pending) == 1
    client.push_sockets[0].send.reset_mock(side_effect=True)
    client.push_sockets[0].send.side_effect = lambda *_a, **_k: (
        client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, 0))
    )
    threads = [
        threading.Thread(target=client._retry_tier_cleanups, kwargs={"force": True})
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(3)
        assert not thread.is_alive()
    assert not client._tier_cleanup_pending
    client.push_sockets[0].send.assert_called_once()


def test_client_close_refuses_pending_cleanup_and_can_retry():
    client = make_client()
    assert client.submit_lookup([1, 2, 3, 4], "r")
    client.push_sockets[0].send.side_effect = RuntimeError("blocked")
    epoch = client._tier_epoch["r"]
    client.cancel_lookup("r")
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, 1))
    client.running = True
    client.thread = MagicMock()
    client.thread.is_alive.return_value = False
    client.pull_socket = MagicMock()
    client.ctx = MagicMock()
    for socket in client.push_sockets:
        socket.close = MagicMock()
    with pytest.raises(RuntimeError, match="pending tier cleanups"):
        client.close()
    client.pull_socket.close.assert_not_called()
    client.ctx.term.assert_not_called()
    assert client.running
    client.push_sockets[0].send.side_effect = None
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, 0))
    client.close()
    client.pull_socket.close.assert_called_once_with(linger=0)
    client.ctx.term.assert_called_once()


def test_tier_cleanup_retries_in_response_thread_without_new_requests():
    client = make_client()
    assert client.submit_lookup([1, 2, 3, 4], "r")
    client.push_sockets[0].send.side_effect = RuntimeError("blocked")
    epoch = client._tier_epoch["r"]
    client.cancel_lookup("r")
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, 1))
    assert len(client._tier_cleanup_pending) == 1
    delivered = threading.Event()

    def deliver(*_args, **_kwargs):
        client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, 0))
        delivered.set()

    client.push_sockets[0].send.side_effect = deliver
    client._tier_cleanup_next_retry = 0
    client._push_dispatcher = object()
    client.running = True

    def no_response(**_kwargs):
        time.sleep(0.01)
        raise zmq.Again()

    client.pull_socket = SimpleNamespace(recv=no_response)
    thread = threading.Thread(target=client.process_responses_from_workers)
    thread.start()
    try:
        assert delivered.wait(3)
        for _ in range(300):
            with client.lock:
                if not client._tier_cleanup_pending:
                    break
            time.sleep(0.01)
        assert not client._tier_cleanup_pending
    finally:
        client.running = False
        thread.join(3)
        assert not thread.is_alive()


def test_close_cannot_overtake_tier_cleanup_registration(patch_review_method):
    client = make_client()
    assert client.submit_lookup([1, 2, 3, 4], "r")
    client.push_sockets[0].send.side_effect = RuntimeError("blocked")
    client.thread = MagicMock()
    client.thread.is_alive.return_value = False
    client.pull_socket = MagicMock()
    client.ctx = MagicMock()
    for socket in client.push_sockets:
        socket.close = MagicMock()
    entered, resume = threading.Event(), threading.Event()
    original = client._record_tier_cleanup_locked

    def record(lookup_id, epoch):
        entered.set()
        assert resume.wait(3)
        original(lookup_id, epoch)

    patch_review_method(client, "_record_tier_cleanup_locked", record)
    cancel = threading.Thread(target=client.cancel_lookup, args=("r",))
    errors = []

    def close():
        try:
            client.close()
        except Exception as error:
            errors.append(error)

    closer = threading.Thread(target=close)
    cancel.start()
    try:
        assert entered.wait(3)
        closer.start()
        time.sleep(0.05)
        assert closer.is_alive()
        resume.set()
        cancel.join(3)
        closer.join(3)
        assert not cancel.is_alive() and not closer.is_alive()
        assert len(errors) == 1 and "pending tier cleanups" in str(errors[0])
        client.pull_socket.close.assert_not_called()
        client.ctx.term.assert_not_called()
    finally:
        resume.set()
        cancel.join(3)
        if closer.ident is not None:
            closer.join(3)


def test_cleanup_ack_requires_matching_epoch_and_actual_worker_rank():
    client = make_client()
    client._tier_worker_ranks = (3, 7)
    assert client.submit_lookup([1, 2, 3, 4], "r")
    epoch = client._tier_epoch["r"]
    client.cancel_lookup("r")
    assert client._tier_cleanup_pending == {("r", epoch): {0, 1}}
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch + 1, 3))
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, 0))
    assert client._tier_cleanup_pending == {("r", epoch): {0, 1}}
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, 7))
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, 7))
    assert client._tier_cleanup_pending == {("r", epoch): {0}}
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, 3))
    assert not client._tier_cleanup_pending


@pytest.mark.parametrize("failed_rank", [0, 1])
def test_split_send_again_cleans_only_accepted_ranks(failed_rank):
    client = make_client()

    def send(payload, **_kwargs):
        message = msgspec.msgpack.decode(payload)
        if message["type"] == "LookupRequestMsg":
            raise zmq.Again()

    client.push_sockets[failed_rank].send.side_effect = send
    with pytest.raises(zmq.Again):
        client.submit_lookup([1, 2, 3, 4], "r")
    if failed_rank == 0:
        assert not getattr(client, "_tier_cleanup_pending", {})
    else:
        assert client._tier_cleanup_pending == {("r", 1): {0}}
        cleanup = msgspec.msgpack.decode(client.push_sockets[0].send.call_args.args[0])
        assert cleanup["type"] == "LookupCleanupMsg"
        client._collect_cleanup_ack(LookupCleanupAckMsg("r", 1, 0))
        assert not client._tier_cleanup_pending
    assert client.push_sockets[failed_rank].send.call_count == 1


def test_ack_during_cleanup_send_skips_already_acknowledged_rank():
    client = make_client()
    assert client.submit_lookup([1, 2, 3, 4], "r")
    epoch = client._tier_epoch["r"]
    for socket in client.push_sockets:
        socket.send.reset_mock()

    def first_send(*_args, **_kwargs):
        client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, 1))

    client.push_sockets[0].send.side_effect = first_send
    client.cancel_lookup("r")
    client.push_sockets[0].send.assert_called_once()
    client.push_sockets[1].send.assert_not_called()
    assert client._tier_cleanup_pending == {("r", epoch): {0}}
    client._collect_cleanup_ack(LookupCleanupAckMsg("r", epoch, 0))
    assert not client._tier_cleanup_pending


def test_untracked_legacy_aborts_are_bounded_without_losing_active(monkeypatch):
    # First Party
    from lmcache.inprocess.v1.lookup_client import lmcache_async_lookup_client

    monkeypatch.setattr(lmcache_async_lookup_client, "_LEGACY_UNTRACKED_ABORT_LIMIT", 3)
    client = make_client()
    client.tier_admission = None
    client.reqs_status["active"] = None
    client.cancel_lookup("active")
    for name in ("old", "one", "two", "three"):
        client.cancel_lookup(name)
    assert client.aborted_lookups == {"active", "one", "two", "three"}
    assert len(client._legacy_untracked_aborts) == 3
    client._legacy_untracked_aborts["one"] -= 301
    client._cleanup_finished_aborted_lookups()
    assert "one" not in client.aborted_lookups
    assert "active" in client.aborted_lookups
    assert client.reqs_status["active"] is None


def test_legacy_abort_before_submission_retained_until_cleanup():
    client = make_client()
    client.tier_admission = None
    client._send_cleanup_message = MagicMock()
    client.cancel_lookup("r")
    assert "r" in client._legacy_untracked_aborts
    assert client.submit_lookup([1, 2, 3, 4], "r")
    assert "r" not in client._legacy_untracked_aborts
    assert "r" in client.aborted_lookups
    client._cleanup_finished_aborted_lookups()
    client._send_cleanup_message.assert_not_called()
    client.reqs_status["r"] = 4
    client._cleanup_finished_aborted_lookups()
    assert [
        call.kwargs["ranks"] for call in client._send_cleanup_message.call_args_list
    ] == [(0,), (1,)]
    assert "r" not in client.aborted_lookups
    assert "r" not in client.reqs_status


def test_legacy_aborted_preparation_failure_returns_to_bounded_set():
    client = make_client()
    client.tier_admission = None
    client.cancel_lookup("r")
    client.token_database.process_tokens = MagicMock(side_effect=RuntimeError("hash"))
    with pytest.raises(RuntimeError, match="hash"):
        client.submit_lookup([1, 2, 3, 4], "r")
    assert "r" not in client.reqs_status
    assert "r" in client.aborted_lookups
    assert "r" in client._legacy_untracked_aborts
    client._legacy_untracked_aborts["r"] -= 301
    client._cleanup_finished_aborted_lookups()
    assert "r" not in client.aborted_lookups


def test_split_responses_require_distinct_configured_workers():
    client = make_client()
    client._tier_worker_ranks = (2, 7)
    assert client.submit_lookup([1, 2, 3, 4], "r")
    epoch = client._tier_epoch["r"]
    first = LookupResponseMsg("r", 8, kind="preloaded", epoch=epoch, worker_id=2)
    client._collect_tier_response(first)
    client._collect_tier_response(first)
    client._collect_tier_response(
        LookupResponseMsg("r", 0, kind="failed", epoch=epoch, worker_id=99)
    )
    client._collect_tier_response(
        LookupResponseMsg("r", 4, kind="preloaded", epoch=epoch)
    )
    assert client.lookup_phase("r") == PHASE_PENDING
    assert client._tier_parts[("r", "preloaded")] == {2: 8}
    client._collect_tier_response(
        LookupResponseMsg("r", 4, kind="preloaded", epoch=epoch, worker_id=7)
    )
    assert client.lookup_phase("r") == "ready"
    assert client.preloaded_tokens("r") == 4
    client._collect_tier_response(
        LookupResponseMsg("r", 0, kind="failed", epoch=epoch, worker_id=2)
    )
    client._collect_tier_response(first)
    assert client.lookup_phase("r") == "ready"
    assert not client._tier_parts
    client.clear_lookup_status("r")
    assert not client._tier_completed


def test_legacy_identified_responses_deduplicate_and_reject_unknown_worker():
    client = make_client()
    client.tier_admission = None
    client._tier_worker_ranks = (2, 7)
    assert client.submit_lookup([1, 2, 3, 4], "r")
    first = LookupResponseMsg("r", 8, worker_id=2)
    client._collect_legacy_response(first)
    client._collect_legacy_response(first)
    client._collect_legacy_response(LookupResponseMsg("r", 1, worker_id=99))
    assert client.reqs_status["r"] is None
    client._collect_legacy_response(LookupResponseMsg("r", 4, worker_id=7))
    assert client.reqs_status["r"] == 4
    client.clear_lookup_status("r")
    assert not client._legacy_worker_responses
    assert "r" not in client.reqs_status


def test_legacy_mixed_responses_do_not_count_unidentified_as_a_worker():
    client = make_client()
    client.tier_admission = None
    assert client.submit_lookup([1, 2, 3, 4], "r")
    client._collect_legacy_response(LookupResponseMsg("r", 9))
    client._collect_legacy_response(LookupResponseMsg("r", 8, worker_id=0))
    client._collect_legacy_response(LookupResponseMsg("r", 9))
    assert client.reqs_status["r"] is None
    assert not client.res_for_each_worker
    client._collect_legacy_response(LookupResponseMsg("r", 4, worker_id=1))
    assert client.reqs_status["r"] == 4
    client.clear_lookup_status("r")
    assert not client._legacy_worker_responses


def test_legacy_partial_send_counts_only_successfully_sent_worker():
    client = make_client()
    client.tier_admission = None
    client._tier_worker_ranks = (2, 7)
    client.push_sockets[1].send.side_effect = zmq.Again()
    with pytest.raises(zmq.Again):
        client.submit_lookup([1, 2, 3, 4], "r")
    assert client._legacy_partial_ranks["r"] == (0,)
    client._collect_legacy_response(LookupResponseMsg("r", 1, worker_id=7))
    assert client.reqs_status["r"] is None
    client._collect_legacy_response(LookupResponseMsg("r", 8, worker_id=2))
    assert client.reqs_status["r"] == 8
    client.aborted_lookups.clear()
    client.clear_lookup_status("r")
    assert not client._legacy_worker_responses


def test_legacy_partial_send_discards_early_response_from_unsent_worker():
    client = make_client()
    client.tier_admission = None
    client._tier_worker_ranks = (2, 7)

    def fail(_payload, **_kwargs):
        client._collect_legacy_response(LookupResponseMsg("r", 1, worker_id=7))
        raise zmq.Again()

    client.push_sockets[1].send.side_effect = fail
    with pytest.raises(zmq.Again):
        client.submit_lookup([1, 2, 3, 4], "r")
    assert client.reqs_status["r"] is None
    assert client._legacy_worker_responses["r"] == {}
    client._collect_legacy_response(LookupResponseMsg("r", 8, worker_id=2))
    assert client.reqs_status["r"] == 8


def test_legacy_partial_failure_recalculates_early_complete_response():
    client = make_client()
    client.tier_admission = None
    client._tier_worker_ranks = (2, 7)

    def first(_payload, **_kwargs):
        client._collect_legacy_response(LookupResponseMsg("r", 8, worker_id=2))

    def second(_payload, **_kwargs):
        client._collect_legacy_response(LookupResponseMsg("r", 1, worker_id=7))
        assert client.reqs_status["r"] == 1
        raise zmq.Again()

    client.push_sockets[0].send.side_effect = first
    client.push_sockets[1].send.side_effect = second
    with pytest.raises(zmq.Again):
        client.submit_lookup([1, 2, 3, 4], "r")
    assert client._legacy_partial_ranks["r"] == (0,)
    assert client.reqs_status["r"] == 8
    assert client._legacy_worker_responses["r"] == {2: 8}


@pytest.mark.parametrize(
    ("tokens", "separator", "expected_ends"),
    [([1, 2, 99, 3, 4], [99], [2, 5]), ([1, 2, 99, 100, 3], [99, 100], [2, 5])],
)
def test_segment_lookup_preserves_token_positions(tokens, separator, expected_ends):
    # Third Party
    import torch

    # First Party
    from lmcache.inprocess.v1.token_database import SegmentTokenDatabase

    database = SegmentTokenDatabase.__new__(SegmentTokenDatabase)
    database.sep_tokens = torch.tensor(separator)
    database.sep_len = len(separator)
    database._hash_tokens = lambda chunk: int(chunk.sum())
    client = make_client()
    client.token_database = database

    assert client.submit_lookup(tokens, "segment-request")
    payload = client.push_sockets[0].send.call_args.args[0]
    message = msgspec.msgpack.decode(payload)
    rebuilt = list(
        database.process_tokens(
            hashes=message["hashes"], offsets=message["offsets"], make_key=False
        )
    )
    assert [end for _, end, _ in rebuilt] == expected_ends
    assert message["chunk_lengths"] == [
        2,
        len(tokens) - expected_ends[0] - len(separator),
    ]
    assert message["offsets"] == [expected_ends[0], expected_ends[1] - expected_ends[0]]


def test_contiguous_lookup_offsets_remain_chunk_lengths():
    client = make_client()
    client.token_database.process_tokens = lambda *_args, **_kwargs: [
        (0, 4, 11),
        (4, 8, 22),
    ]
    assert client.submit_lookup(list(range(8)), "chunks")
    message = msgspec.msgpack.decode(client.push_sockets[0].send.call_args.args[0])
    assert message["offsets"] == [4, 4]
    assert message["chunk_lengths"] is None


@pytest.mark.parametrize("failure", [zmq.Again(), RuntimeError("ambiguous send")])
def test_legacy_cleanup_retries_only_unsent_workers(failure):
    client = make_client()
    client.tier_admission = None
    client.reqs_status["r"] = 8
    client.aborted_lookups.add("r")
    client.push_sockets[1].send.side_effect = [failure, None]

    client._cleanup_finished_aborted_lookups(nonblocking=True)
    assert client._legacy_cleanup_remaining["r"] == {1}
    assert "r" in client.reqs_status
    assert client.push_sockets[0].send.call_count == 1
    assert client.push_sockets[1].send.call_count == 1

    client._cleanup_finished_aborted_lookups(nonblocking=True)
    assert client.push_sockets[0].send.call_count == 1
    assert client.push_sockets[1].send.call_count == 2
    assert "r" not in client.reqs_status
    assert "r" not in client._legacy_cleanup_remaining


def test_legacy_concurrent_cleanup_has_one_sender():
    client = make_client()
    client.tier_admission = None
    client.reqs_status["r"] = 8
    client.aborted_lookups.add("r")
    entered = threading.Event()
    release = threading.Event()

    def first_send(*_args, **_kwargs):
        entered.set()
        assert release.wait(5)

    client.push_sockets[0].send.side_effect = first_send
    results = []
    worker = threading.Thread(
        target=lambda: results.append(client.retire_completed_legacy_lookup("r"))
    )
    worker.start()
    try:
        assert entered.wait(5)
        assert not client.retire_completed_legacy_lookup("r")
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert results == [True]
    assert all(socket.send.call_count == 1 for socket in client.push_sockets)
    assert "r" not in client.reqs_status


def _legacy_client_ready_to_close():
    client = make_client()
    client.tier_admission = None
    client.running = True
    client.thread = MagicMock()
    client.thread.is_alive.return_value = False
    client.pull_socket = MagicMock()
    client.ctx = MagicMock()
    for socket in client.push_sockets:
        socket.close = MagicMock()
    return client


def test_legacy_close_waits_for_aborted_lookup_response():
    client = _legacy_client_ready_to_close()
    client.reqs_status["r"] = None
    client.aborted_lookups.add("r")
    with pytest.raises(RuntimeError, match="pending legacy cleanups"):
        client.close()
    assert client.running
    client.ctx.term.assert_not_called()
    for rank in range(2):
        client._collect_legacy_response(LookupResponseMsg("r", 8, worker_id=rank))
    client.close()
    assert not client.running
    assert all(socket.send.call_count == 1 for socket in client.push_sockets)
    client.ctx.term.assert_called_once()
    with pytest.raises(RuntimeError, match="client has stopped"):
        client.cancel_lookup("late")


def test_legacy_close_retry_preserves_cleanup_send_progress():
    client = _legacy_client_ready_to_close()
    client.reqs_status["r"] = 8
    client.aborted_lookups.add("r")
    client.push_sockets[1].send.side_effect = [zmq.Again(), None]
    with pytest.raises(RuntimeError, match="pending legacy cleanups"):
        client.close()
    assert client.running and client._legacy_cleanup_remaining["r"] == {1}
    client.close()
    assert client.push_sockets[0].send.call_count == 1
    assert client.push_sockets[1].send.call_count == 2
    client.ctx.term.assert_called_once()


def test_legacy_close_ignores_untracked_abort():
    client = _legacy_client_ready_to_close()
    client.cancel_lookup("not-sent")
    client.close()
    client.ctx.term.assert_called_once()


def test_legacy_close_cannot_overtake_cleanup_in_progress():
    client = _legacy_client_ready_to_close()
    client.reqs_status["r"] = 8
    client.aborted_lookups.add("r")
    entered, release = threading.Event(), threading.Event()

    def send(*_args, **_kwargs):
        entered.set()
        assert release.wait(5)

    client.push_sockets[0].send.side_effect = send
    worker = threading.Thread(target=client.retire_completed_legacy_lookup, args=("r",))
    worker.start()
    try:
        assert entered.wait(5)
        with pytest.raises(RuntimeError, match="pending legacy cleanups"):
            client.close()
        assert client.running
        client.ctx.term.assert_not_called()
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    client.close()
    client.ctx.term.assert_called_once()


def test_blending_single_segment_sends_actual_length_without_gap():
    client = make_client()
    client.config = SimpleNamespace(enable_blending=True)
    assert client.submit_lookup([1, 2, 3, 4], "single")
    message = msgspec.msgpack.decode(client.push_sockets[0].send.call_args.args[0])
    assert message["offsets"] == [4]
    assert message["chunk_lengths"] == [4]


def test_legacy_response_timeout_stays_miss_through_late_cleanup():
    client = make_client()
    client.tier_admission = None
    client.config = SimpleNamespace(lookup_timeout_ms=1)
    client.lookup_backoff_time = 0
    client.reqs_status["r"] = None
    client.first_lookup_time["r"] = time.time() - 1

    assert client.lookup_cache("r") == 0
    assert client.lookup_cache("r") == 0
    assert client.lookup([1, 2, 3, 4], "r") == 0
    assert all(socket.send.call_count == 0 for socket in client.push_sockets)
    for rank in range(2):
        client._collect_legacy_response(LookupResponseMsg("r", 8, worker_id=rank))
    assert client.lookup_cache("r") == 0
    assert "r" not in client.reqs_status
    assert client.lookup_cache("r") == 0
    client.clear_lookup_status("r")
    assert client.lookup_cache("r") == -1


@pytest.mark.parametrize("failed_rank", [0, 1])
def test_legacy_send_timeout_stays_miss_until_scheduler_advances(failed_rank):
    client = make_client()
    client.tier_admission = None
    client.lookup_backoff_time = 0
    client.push_sockets[failed_rank].send.side_effect = zmq.Again()
    assert client.lookup([1, 2, 3, 4], "r") == 0
    counts = [socket.send.call_count for socket in client.push_sockets]
    client.push_sockets[failed_rank].send.side_effect = None
    assert client.lookup_cache("r") == 0
    assert client.lookup([1, 2, 3, 4], "r") == 0
    assert [socket.send.call_count for socket in client.push_sockets] == counts
    for rank in range(failed_rank):
        client._collect_legacy_response(LookupResponseMsg("r", 8, worker_id=rank))
    client._cleanup_finished_aborted_lookups()
    assert client.lookup_cache("r") == 0
    client.clear_lookup_status("r")
    assert client.lookup_cache("r") == -1


def test_legacy_timeout_advance_keeps_cleanup_until_late_response():
    client = make_client()
    client.tier_admission = None
    client.config = SimpleNamespace(lookup_timeout_ms=1)
    client.lookup_backoff_time = 0
    client.reqs_status["r"] = None
    client.first_lookup_time["r"] = time.time() - 1
    assert client.lookup_cache("r") == 0
    client.clear_lookup_status("r")
    assert client.lookup_cache("r") is None
    for rank in range(2):
        client._collect_legacy_response(LookupResponseMsg("r", 8, worker_id=rank))
    client._cleanup_finished_aborted_lookups()
    assert client.lookup_cache("r") == -1


def test_legacy_timeout_abort_releases_result_marker():
    client = make_client()
    client.tier_admission = None
    client.config = SimpleNamespace(lookup_timeout_ms=1)
    client.lookup_backoff_time = 0
    client.reqs_status["r"] = None
    client.first_lookup_time["r"] = time.time() - 1
    assert client.lookup_cache("r") == 0
    client.cancel_lookup("r")
    assert "r" not in client._legacy_misses
    assert "r" in client.aborted_lookups
