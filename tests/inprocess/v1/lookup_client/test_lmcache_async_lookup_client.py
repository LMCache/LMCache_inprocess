# SPDX-License-Identifier: Apache-2.0
"""Backoff of LMCacheAsyncLookupClient while lookups are in progress."""

# Standard
from unittest.mock import MagicMock, patch
import uuid

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.lookup_client import lmcache_async_lookup_client
from lmcache.inprocess.v1.lookup_client.abstract_client import LookupClientInterface
from lmcache.inprocess.v1.lookup_client.chunk_statistics_lookup_client import (
    ChunkStatisticsLookupClient,
)
from lmcache.inprocess.v1.lookup_client.hit_limit_lookup_client import (
    HitLimitLookupClient,
)
from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupClient,
)
from tests.inprocess.utils import create_test_config, create_test_metadata

BACKOFF = 0.01


def _scheduling_pass(client, lookup_ids, work_secs=0.0):
    """
    What the scheduler does in one pass: poll every waiting request, with
    work_secs of its own work per request, then end the pass.
    """
    results = []
    for lookup_id in lookup_ids:
        lmcache_async_lookup_client.time.now += work_secs
        results.append(client.lookup_cache(lookup_id))
    client.end_scheduling_pass()
    return results


class FakeClock:
    """Stands in for the time module: sleeping only moves the clock."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def time(self):
        return self.now

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock():
    fake = FakeClock()
    with patch.object(lmcache_async_lookup_client, "time", fake):
        yield fake


@pytest.fixture
def make_client():
    clients = []

    def _make(once_per_pass):
        extra_config = {"lookup_backoff_time": BACKOFF}
        if once_per_pass is not None:
            extra_config["lookup_backoff_once_per_pass"] = once_per_pass
        client = LMCacheAsyncLookupClient(
            create_test_config(extra_config=extra_config),
            create_test_metadata(engine_id=f"test_engine_{uuid.uuid4().hex[:8]}"),
        )
        clients.append(client)
        return client

    yield _make
    for client in clients:
        # The response thread is blocked in recv() on the pull socket, and a
        # socket must not be closed under a thread that is using it. It is a
        # daemon thread: leave it and its socket to process exit.
        client.running = False
        for socket in client.push_sockets:
            socket.close(linger=0)


def test_backoff_once_per_scheduling_pass(clock, make_client):
    client = make_client(once_per_pass=True)
    lookup_ids = [f"req-{i}" for i in range(5)]

    # The first poll of a request registers it and does not wait.
    assert _scheduling_pass(client, lookup_ids) == [-1] * 5
    assert clock.sleeps == []

    assert _scheduling_pass(client, lookup_ids) == [None] * 5
    assert clock.sleeps == [BACKOFF]

    # The next pass waits again, once, also when it follows at once.
    assert _scheduling_pass(client, lookup_ids) == [None] * 5
    assert clock.sleeps == [BACKOFF, BACKOFF]


def test_backoff_once_in_a_pass_that_takes_time(clock, make_client):
    client = make_client(once_per_pass=True)
    lookup_ids = [f"req-{i}" for i in range(64)]
    _scheduling_pass(client, lookup_ids)

    # 3 ms of scheduler work per request: the pass takes far longer than
    # one backoff.
    assert _scheduling_pass(client, lookup_ids, work_secs=0.003) == [None] * 64
    assert clock.sleeps == [BACKOFF]


def test_backoff_once_covers_new_lookups(clock, make_client):
    client = make_client(once_per_pass=True)

    for i in range(5):
        # Hashing a long prompt takes time before the lookup is sent.
        clock.now += 0.005
        assert client.lookup_cache(f"req-{i}") == -1
        assert client.lookup([1, 2, 3], f"req-{i}") is None
    # Requests that were already waiting are polled in the same pass.
    assert _scheduling_pass(client, ["req-0", "req-1"]) == [None, None]

    assert clock.sleeps == [BACKOFF]


def test_backoff_without_end_of_pass_waits_once(clock, make_client):
    client = make_client(once_per_pass=True)
    client.lookup_cache("req-0")

    for _ in range(3):
        assert client.lookup_cache("req-0") is None

    assert clock.sleeps == [BACKOFF]


@pytest.mark.parametrize("once_per_pass", [None, False, "false", "0"])
def test_backoff_per_request_by_default(clock, make_client, once_per_pass):
    client = make_client(once_per_pass=once_per_pass)
    lookup_ids = [f"req-{i}" for i in range(5)]

    _scheduling_pass(client, lookup_ids)
    assert _scheduling_pass(client, lookup_ids) == [None] * 5

    assert clock.sleeps == [BACKOFF] * 5


def test_backoff_once_per_pass_from_a_string(clock, make_client):
    client = make_client(once_per_pass="true")
    lookup_ids = [f"req-{i}" for i in range(5)]

    _scheduling_pass(client, lookup_ids)
    assert _scheduling_pass(client, lookup_ids) == [None] * 5

    assert clock.sleeps == [BACKOFF]


def test_finished_lookup_is_returned_without_waiting(clock, make_client):
    client = make_client(once_per_pass=True)
    _scheduling_pass(client, ["req-0", "req-1"])
    with client.lock:
        client.reqs_status["req-1"] = 512

    assert _scheduling_pass(client, ["req-0", "req-1"]) == [None, 512]
    assert clock.sleeps == [BACKOFF]


def test_hit_limit_client_passes_end_of_pass_to_the_wrapped_client():
    inner = MagicMock(spec=LookupClientInterface)
    config = create_test_config()
    config.hit_miss_ratio = 0.5

    HitLimitLookupClient(inner, config).end_scheduling_pass()

    inner.end_scheduling_pass.assert_called_once_with()


def test_chunk_statistics_client_passes_end_of_pass_to_the_wrapped_client():
    inner = MagicMock(spec=LookupClientInterface)
    client = ChunkStatisticsLookupClient(inner, create_test_config())

    client.end_scheduling_pass()
    client.close()

    inner.end_scheduling_pass.assert_called_once_with()
