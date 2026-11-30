# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side pieces of the PCP shard store mode: lookup server placement
(config getters) and the lookup client's min-combination."""

# Standard
from unittest import mock
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1 import config as config_module
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.lookup_client import lmcache_lookup_client as llc
from lmcache.inprocess.v1.metadata import LMCacheMetadata


def make(extra, world=8, use_mla=True, **flags):
    config = LMCacheEngineConfig.from_defaults(chunk_size=16, local_cpu=True)
    config.extra_config = dict(extra)
    for k, v in flags.items():
        setattr(config, k, v)
    metadata = LMCacheMetadata(
        model_name="m",
        world_size=world,
        local_world_size=world,
        worker_id=0,
        local_worker_id=0,
        kv_dtype=torch.float32,
        kv_shape=(2, 1, 16, 1, 8),
        use_mla=use_mla,
        role="scheduler",
    )
    return config, metadata


def test_lookup_servers_on_every_rank():
    c, _ = make({"pcp_shard_store": True})
    assert c.get_lookup_server_worker_ids(True, 8) == list(range(8))
    c.lookup_server_worker_ids = [0]  # an explicit subset would be wrong
    assert c.get_lookup_server_worker_ids(True, 8) == list(range(8))
    c, _ = make({})
    assert c.get_lookup_server_worker_ids(True, 8) == [0]  # default unchanged
    assert c.get_lookup_server_worker_ids(False, 8) == list(range(8))
    c, _ = make({"pcp_shard_store": True})
    assert c.get_lookup_server_worker_ids(False, 8) == list(range(8))  # non-MLA


def test_overridden_lookup_server_ids_are_reported():
    c, _ = make({"pcp_shard_store": True})
    with mock.patch.object(config_module.logger, "warning") as warn:
        c.get_lookup_server_worker_ids(True, 8)
        assert not warn.called  # nothing configured, nothing overridden
        c.lookup_server_worker_ids = [0]
        assert c.get_lookup_server_worker_ids(True, 8) == list(range(8))
        assert warn.called


def test_lmcache_worker_ids():
    c, _ = make({"pcp_shard_store": True})
    assert c.get_lmcache_worker_ids(True, 8) == list(range(8))
    c.lmcache_worker_ids = [0]  # explicit choice respected
    assert c.get_lmcache_worker_ids(True, 8) == [0]
    c, _ = make({})
    assert c.get_lmcache_worker_ids(True, 8) == [0]


def test_unsupported_combination_is_loud():
    c, _ = make({"pcp_shard_store": True}, enable_p2p=True)
    with pytest.raises(ValueError, match="enable_p2p"):
        c.get_lookup_server_worker_ids(True, 8)
    c, _ = make({}, enable_p2p=True)
    assert c.get_lookup_server_worker_ids(True, 8) == [0]


def test_async_loading_supported():
    # Every rank runs an (async) lookup server and prefetches its own chunks.
    c, _ = make({"pcp_shard_store": True}, enable_async_loading=True)
    assert c.get_lookup_server_worker_ids(True, 8) == list(range(8))
    c, _ = make({}, enable_async_loading=True)
    assert c.get_lookup_server_worker_ids(True, 8) == [0]


def test_kv_events_are_rejected():
    """vLLM publishes an event only when every reporting worker reports it,
    and a sharded chunk is reported by its owner alone."""
    c, _ = make({"pcp_shard_store": True}, enable_kv_events=True)
    with pytest.raises(ValueError, match="enable_kv_events"):
        c.get_lookup_server_worker_ids(True, 8)
    c, _ = make({}, enable_kv_events=True)
    assert c.get_lookup_server_worker_ids(True, 8) == [0]


def test_maru_is_rejected():
    """MaruBackend writes from rank 0 only."""
    c, _ = make({"pcp_shard_store": True}, maru_path="/dev/dax0.0")
    with pytest.raises(ValueError, match="maru_path"):
        c.get_lookup_server_worker_ids(True, 8)


@pytest.mark.parametrize("shard", [True, False])
def test_lookup_server_asks_the_engine_for_the_sharded_answer(shard):
    """The lookup server calls shard_lookup() in shard mode and lookup()
    otherwise; lookup() keeps its meaning for its other callers."""
    engine = mock.Mock()
    engine.pcp_shard_store = shard
    engine.config.enable_blending = False
    engine.shard_lookup.return_value = 48
    engine.lookup.return_value = 16
    answered = threading.Event()
    requests = [(b"id", [[1, 2, 3], [16, 16, 16], b"req", b""])]

    class Transport:
        response = None

        def recv_request(self):
            if requests:
                return requests.pop()
            time.sleep(0.01)
            return None

        def send_response(self, identity, response):
            self.response = response
            answered.set()

        def close(self):
            pass

    transport = Transport()
    with llc.LMCacheLookupServer(engine, mock.Mock(), transport):
        assert answered.wait(timeout=5)

    called, other = (
        (engine.shard_lookup, engine.lookup)
        if shard
        else (engine.lookup, engine.shard_lookup)
    )
    called.assert_called_once()
    other.assert_not_called()
    called.assert_called_once_with(
        hashes=[1, 2, 3],
        offsets=[16, 16, 16],
        lookup_id="req",
        pin=True,
        request_configs=None,
    )
    assert transport.response == (48 if shard else 16).to_bytes(4, "big")


@pytest.mark.parametrize("value,on", [("false", False), ("0", False), ("True", True)])
def test_string_values(value, on):
    c, _ = make({"pcp_shard_store": value})
    expect = list(range(8)) if on else [0]
    assert c.get_lookup_server_worker_ids(True, 8) == expect


class FakeTransport:
    def __init__(self, answers):
        self.answers = answers
        self.world_size = len(answers)

    def send_and_recv_all(self, msg):
        return [a.to_bytes(4, "big") for a in self.answers]

    def close(self):
        pass


@pytest.mark.parametrize("shard,warns", [(True, False), (False, True)])
def test_client_min_and_warning(shard, warns):
    extra = {"pcp_shard_store": True} if shard else {}
    config, metadata = make(extra)
    answers = [160, 80, 160, 160, 160, 160, 160, 160]
    client = llc.LMCacheLookupClient(config, metadata, FakeTransport(answers))
    with mock.patch.object(llc.logger, "warning") as warn:
        got = client.lookup(list(range(170)), "req")
    assert got == 80
    assert warn.called == warns
