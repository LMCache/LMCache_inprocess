# SPDX-License-Identifier: Apache-2.0
# Standard
from unittest.mock import Mock
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupClient,
)


@pytest.fixture
def client():
    # Exercise the scheduler state without starting sockets or a response thread.
    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.lock = threading.Lock()
    client.first_lookup_time = {}
    client.reqs_status = {}
    client.aborted_lookups = set()
    client._send_cleanup_message = Mock()
    return client


@pytest.mark.no_shared_allocator
def test_cancel_only_tracks_outstanding_lookups(client):
    client.reqs_status = {"allocated": 128, "pending": None, "miss": 0}
    # update_state_after_alloc clears the result before a later abort.
    client.clear_lookup_status("allocated")
    for lookup_id in ("allocated", "never-started", "pending", "miss"):
        client.cancel_lookup(lookup_id)

    assert client.lookup_cache("next") == -1
    client._send_cleanup_message.assert_called_once_with("miss")
    assert client.aborted_lookups == {"pending"}

    client.reqs_status["pending"] = 64
    assert client.lookup_cache("another") == -1
    client._send_cleanup_message.assert_called_with("pending")
    assert not client.aborted_lookups


@pytest.mark.no_shared_allocator
def test_cancel_direct_lookup_before_worker_reply(client):
    client.token_database = Mock()
    client.token_database.process_tokens.return_value = [(0, 2, 42)]
    client.world_size = 1
    client.push_sockets = [Mock()]
    client.lookup_backoff_time = 0

    # A direct caller can submit without a preceding lookup_cache poll.
    client.lookup([1, 2], "direct")
    client.cancel_lookup("direct")
    assert client.aborted_lookups == {"direct"}
    client.reqs_status["direct"] = 2
    client.lookup_cache("next")
    client._send_cleanup_message.assert_called_once_with("direct")
    assert "direct" not in client.first_lookup_time
