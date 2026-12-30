# SPDX-License-Identifier: Apache-2.0
# Standard
from unittest.mock import Mock, patch

# Third Party
import msgspec
import pytest
import zmq

# First Party
from lmcache.inprocess.v1.lookup_client import lmcache_async_lookup_client
from lmcache.inprocess.v1.lookup_client.async_lookup_message import LookupResponseMsg
from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupClient,
)
from tests.inprocess.utils import create_test_config, create_test_metadata


@pytest.fixture
def client():
    # Use the real client state, but drive replies synchronously without IPC.
    config = create_test_config(extra_config={"lookup_backoff_time": 0})
    config.lookup_timeout_ms = 500
    with (
        patch.object(lmcache_async_lookup_client, "get_zmq_context"),
        patch.object(lmcache_async_lookup_client, "get_zmq_socket"),
        patch("threading.Thread.start"),
    ):
        client = LMCacheAsyncLookupClient(config, create_test_metadata())
    client.push_sockets = [Mock(), Mock()]
    return client


def cleanups(client):
    """Check that every worker received the same cleanup IDs in order."""
    sent = []
    for socket in client.push_sockets[: client.world_size]:
        frames = [msgspec.msgpack.decode(c.args[0]) for c in socket.send.call_args_list]
        sent.append([m["lookup_id"] for m in frames if m["type"] == "LookupCleanupMsg"])
    assert all(ids == sent[0] for ids in sent)
    return sent[0]


def receive(client, lookup_id, hits):
    def recv(*, copy):
        client.running = False  # Exit the real response loop after this frame.
        return msgspec.msgpack.encode(LookupResponseMsg(lookup_id, hits))

    client.pull_socket.recv.side_effect = recv
    client.running = True
    client.process_responses_from_workers()


@pytest.mark.no_shared_allocator
def test_cancel_only_tracks_outstanding_lookups(client):
    client.reqs_status = {"allocated": 128, "miss": 0}
    assert client.lookup_cache("pending") == -1
    # update_state_after_alloc clears the result before a later abort.
    client.clear_lookup_status("allocated")
    for lookup_id in ("allocated", "never-started", "pending", "miss", "miss"):
        client.cancel_lookup(lookup_id)

    # No further scheduler poll is needed once the answer is known.
    assert cleanups(client) == ["miss"]
    assert client.lookup_cache("next") == -1
    assert client.aborted_lookups == {"pending"}

    receive(client, "pending", 64)
    assert client.lookup_cache("another") == -1
    assert cleanups(client) == ["miss", "pending"]
    assert not client.aborted_lookups


@pytest.mark.no_shared_allocator
def test_cancel_direct_lookup_before_worker_reply(client):
    client.token_database = Mock()
    client.token_database.process_tokens.return_value = [(0, 2, 42)]
    client.push_sockets = [Mock()]

    # A direct caller can submit without a preceding lookup_cache poll.
    client.lookup([1, 2], "direct")
    client.cancel_lookup("direct")
    assert client.aborted_lookups == {"direct"}
    receive(client, "direct", 2)
    client.lookup_cache("next")
    assert cleanups(client) == ["direct"]
    assert "direct" not in client.first_lookup_time


@pytest.mark.no_shared_allocator
@pytest.mark.parametrize("clear_after", [0, 1, 2])
@pytest.mark.parametrize("hits", [0, 128])
def test_timeout_cleanup_survives_allocation(client, clear_after, hits):
    client.world_size = 2
    assert client.lookup_cache("slow") == -1
    client.first_lookup_time["slow"] -= 1
    assert client.lookup_cache("slow") == 0

    # Allocation can clear the scheduler result before, between or after replies.
    for index, result in enumerate((256, hits)):
        if clear_after == index:
            client.clear_lookup_status("slow")
        receive(client, "slow", result)
        if index == 0:
            client.lookup_cache("other")
            assert cleanups(client) == []
    if clear_after == 2:
        client.clear_lookup_status("slow")
        assert cleanups(client) == ["slow"]
    else:
        assert cleanups(client) == []
    client.lookup_cache("next")
    client.lookup_cache("again")
    assert cleanups(client) == ["slow"]
    assert "slow" not in client.reqs_status
    assert "slow" not in client.aborted_lookups


@pytest.mark.no_shared_allocator
@pytest.mark.parametrize("abort", [False, True])
@pytest.mark.parametrize("reply_during_poll", [False, True])
def test_timeout_stays_a_miss_until_allocation_or_abort(
    client, abort, reply_during_poll
):
    assert client.lookup_cache("slow") == -1
    client.first_lookup_time["slow"] -= 1
    assert client.lookup_cache("slow") == 0

    if reply_during_poll:
        # A reply can arrive between draining cleanups and reading the status.
        drain = client._cleanup_finished_aborted_lookups

        def drain_then_reply():
            client._cleanup_finished_aborted_lookups = drain
            drain()
            receive(client, "slow", 128)

        client._cleanup_finished_aborted_lookups = drain_then_reply
    else:
        receive(client, "slow", 128)

    # The scheduler has not allocated blocks yet. It must neither consume
    # the late hit nor submit a new lookup for the same request.
    assert client.lookup_cache("slow") == 0
    assert client.lookup_cache("slow") == 0
    if abort:
        client.cancel_lookup("slow")
    else:
        client.clear_lookup_status("slow")
    assert client.lookup_cache("other") == -1
    assert cleanups(client) == ["slow"]
    assert "slow" not in client.aborted_lookups
    assert "slow" not in client.reqs_status
    assert client.lookup_cache("slow") == -1


@pytest.mark.no_shared_allocator
def test_preempted_request_does_not_mix_lookup_replies(client):
    client.world_size = 2
    assert client.lookup_cache("preempted") == -1
    receive(client, "preempted", 128)
    client.first_lookup_time["preempted"] -= 1
    assert client.lookup_cache("preempted") == 0
    client.clear_lookup_status("preempted")

    # A new scheduling attempt cannot reuse the ID until the old ranks drain.
    assert client.lookup_cache("preempted") == 0
    receive(client, "preempted", 64)
    assert client.lookup_cache("preempted") == 0
    assert cleanups(client) == ["preempted"]
    client.clear_lookup_status("preempted")
    assert client.lookup_cache("preempted") == -1
    receive(client, "preempted", 256)
    receive(client, "preempted", 192)
    assert client.lookup_cache("preempted") == 192


@pytest.mark.no_shared_allocator
@pytest.mark.parametrize("hits", [0, 128])
@pytest.mark.parametrize("timed_out", [False, True])
def test_abort_after_last_reply_needs_no_further_poll(client, hits, timed_out):
    client.world_size = 2
    assert client.lookup_cache("last") == -1
    if timed_out:
        client.first_lookup_time["last"] -= 1
        assert client.lookup_cache("last") == 0
    receive(client, "last", 256)
    receive(client, "last", hits)
    client.cancel_lookup("last")
    client.cancel_lookup("last")
    assert cleanups(client) == ["last"]
    assert not client.aborted_lookups and not client._ready_for_cleanup


@pytest.mark.no_shared_allocator
def test_full_worker_queue_retries_only_unsent_cleanups(client):
    client.world_size = 3
    client.push_sockets = [Mock() for _ in range(3)]
    first, busy, last = client.push_sockets
    busy.send.side_effect = [zmq.Again(), zmq.Again(), None]
    client.reqs_status["last"] = 128

    client.cancel_lookup("last")
    first.send.assert_called_once()
    last.send.assert_called_once()
    assert client.lookup_cache("last") == 0
    client.clear_lookup_status("last")
    assert client.lookup_cache("last") == -1

    assert [s.send.call_count for s in client.push_sockets] == [1, 3, 1]
    for sock in client.push_sockets:
        for call in sock.send.call_args_list:
            assert call.kwargs["flags"] == zmq.NOBLOCK
            assert msgspec.msgpack.decode(call.args[0])["lookup_id"] == "last"
    assert not client._ready_for_cleanup


@pytest.mark.no_shared_allocator
def test_backpressure_is_local_to_each_worker(client):
    client.world_size = 3
    client.push_sockets = [Mock() for _ in range(3)]
    first, second, third = client.push_sockets
    first.send.side_effect = zmq.Again()
    second.send.side_effect = zmq.Again()

    for key in ("a", "b"):
        assert client.lookup_cache(key) == -1
        client.cancel_lookup(key)
        for _ in client.push_sockets:
            receive(client, key, 128)
    client.lookup_cache("probe")

    def sent(socket):
        return [
            msgspec.msgpack.decode(c.args[0])["lookup_id"]
            for c in socket.send.call_args_list
        ]

    # Even with two full queues, the last worker can release both prefetches.
    assert sent(third) == ["a", "b"]
    first.reset_mock()
    second.reset_mock()
    second.send.side_effect = None
    assert client.lookup_cache("a") == 0
    assert sent(second) == ["a", "b"]
    # Only the oldest pending cleanup on a blocked socket is retried per poll.
    assert sent(first) == ["a"]
    first.reset_mock()
    first.send.side_effect = None
    client.lookup_cache("next")
    assert cleanups(client) == ["a", "b"]
    assert not client._ready_for_cleanup


@pytest.mark.no_shared_allocator
def test_direct_lookup_does_not_overtake_cleanup(client):
    client.token_database = Mock()
    client.token_database.process_tokens.return_value = [(0, 2, 42)]
    socket = client.push_sockets[0]
    assert client.lookup([1, 2], "reuse") is None
    client.cancel_lookup("reuse")
    assert client.lookup([3, 4], "reuse") == 0
    socket.send.assert_called_once()

    receive(client, "reuse", 2)
    socket.send.side_effect = zmq.Again()
    assert client.lookup([3, 4], "reuse") == 0
    socket.send.side_effect = None
    assert client.lookup([3, 4], "reuse") is None
    frames = [msgspec.msgpack.decode(c.args[0]) for c in socket.send.call_args_list]
    assert [m["type"] for m in frames] == [
        "LookupRequestMsg",
        "LookupCleanupMsg",  # Full queue
        "LookupCleanupMsg",  # Retry
        "LookupRequestMsg",
    ]
    receive(client, "reuse", 1)
    assert client.lookup_cache("reuse") == 1
