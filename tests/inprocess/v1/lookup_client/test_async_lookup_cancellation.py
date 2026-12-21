# SPDX-License-Identifier: Apache-2.0
# Standard
from unittest.mock import Mock, patch

# Third Party
import msgspec
import pytest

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
    client._send_cleanup_message = Mock()
    return client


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

    assert client.lookup_cache("next") == -1
    client._send_cleanup_message.assert_called_once_with("miss")
    assert client.aborted_lookups == {"pending"}

    receive(client, "pending", 64)
    assert client.lookup_cache("another") == -1
    client._send_cleanup_message.assert_called_with("pending")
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
    client._send_cleanup_message.assert_called_once_with("direct")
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
            client._send_cleanup_message.assert_not_called()
    if clear_after == 2:
        client.clear_lookup_status("slow")

    client._send_cleanup_message.assert_not_called()
    client.lookup_cache("next")
    client.lookup_cache("again")
    client._send_cleanup_message.assert_called_once_with("slow")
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
    client._send_cleanup_message.assert_called_once_with("slow")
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
    client._send_cleanup_message.assert_called_once_with("preempted")
    client.clear_lookup_status("preempted")
    assert client.lookup_cache("preempted") == -1
    receive(client, "preempted", 256)
    receive(client, "preempted", 192)
    assert client.lookup_cache("preempted") == 192
