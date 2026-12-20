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


@pytest.mark.no_shared_allocator
def test_cancel_only_tracks_outstanding_lookups():
    # Exercise the scheduler state without starting sockets or a response thread.
    client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
    client.lock = threading.Lock()
    client.first_lookup_time = {}
    client.reqs_status = {"allocated": 128, "pending": None, "miss": 0}
    client.aborted_lookups = set()
    client._send_cleanup_message = Mock()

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
