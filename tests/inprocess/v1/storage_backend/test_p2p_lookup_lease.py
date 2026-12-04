# SPDX-License-Identifier: Apache-2.0
"""P2P deferred lookup mappings belong to the attempt that created them."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.cache_controller.message import BatchedP2PLookupRetMsg
from lmcache.inprocess.v1.event_manager import EventManager
from lmcache.inprocess.v1.storage_backend.p2p_backend import P2PBackend
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
from lmcache.inprocess.v1.tier_pipeline import TierWorkerQueue


def make_peer():
    peer = P2PBackend.__new__(P2PBackend)
    peer.lookup_id_to_peer_mapping = {}
    peer._lookup_mapping_lock = threading.Lock()
    peer.lmcache_instance_id = "local"
    peer.tp_rank = 0

    async def controller(_message):
        return BatchedP2PLookupRetMsg(layout_info=[("remote", "cpu", 1, "peer")])

    async def connect(_url):
        return None

    peer.lmcache_worker = SimpleNamespace(async_put_and_wait_msg=controller)
    peer._ensure_peer_connection = connect
    return peer


def make_manager(peer, split):
    manager = StorageManager.__new__(StorageManager)
    manager.config = SimpleNamespace(
        split_metadata_lookup=split, enable_async_loading=True
    )
    manager.event_manager = EventManager()
    manager._tier_state_lock = threading.RLock()
    manager.tier_queue = TierWorkerQueue()
    manager._tier_abort = {}
    manager._tier_cancelled = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager._tier_active_epochs = {}
    manager.get_active_storage_backends = lambda search_range=None: [("p2p", peer)]
    manager.async_lookup_server = SimpleNamespace(
        send_response_to_scheduler=MagicMock()
    )
    manager._schedule_tier_drain = lambda: None
    return manager


@pytest.mark.parametrize("pin", [False, True])
def test_cancel_queued_p2p_lookup_removes_mapping(pin):
    peer = make_peer()
    manager = make_manager(peer, split=True)
    key = CacheEngineKey("test", 1, 0, 1, torch.bfloat16)

    async def run():
        await manager.async_lookup_and_prefetch("r", [key], [0, 4], pin=pin, epoch=3)
        assert "r" not in peer.lookup_id_to_peer_mapping
        assert manager.tier_queue.has_waiting()
        assert manager.abort_tier_load("r", 3)
        assert "r" not in peer.lookup_id_to_peer_mapping
        assert not manager.tier_queue.has_waiting()

    asyncio.run(run())


def test_releasing_old_mapping_does_not_remove_newer_attempt():
    peer = make_peer()
    key = CacheEngineKey("test", 1, 0, 1, torch.bfloat16)

    async def run():
        _, old = await peer.batched_async_contains_with_pin_lease("r", [key])
        _, new = await peer.batched_async_contains_with_pin_lease("r", [key])
        assert old[0].mapping is not new[0].mapping
        peer.release_lookup_pin_lease(old)
        assert new[0].active
        assert "r" not in peer.lookup_id_to_peer_mapping
        peer.release_lookup_pin_lease(new)
        assert "r" not in peer.lookup_id_to_peer_mapping

    asyncio.run(run())


def test_p2p_mapping_released_when_serializer_unavailable():
    peer = make_peer()
    manager = make_manager(peer, split=False)
    manager.async_serializer = None
    key = CacheEngineKey("test", 1, 0, 1, torch.bfloat16)

    async def run():
        with pytest.raises(RuntimeError, match="serializer"):
            await manager.async_lookup_and_prefetch("r", [key], [0, 4], pin=False)
        assert "r" not in peer.lookup_id_to_peer_mapping

    asyncio.run(run())


def test_old_get_cannot_consume_newer_peer_mapping():
    peer = make_peer()
    key = CacheEngineKey("test", 1, 0, 1, torch.bfloat16)

    async def run():
        _, old = await peer.batched_async_contains_with_pin_lease("r", [key])
        _, new = await peer.batched_async_contains_with_pin_lease("r", [key])
        peer.release_lookup_pin_lease(old)
        with pytest.raises(RuntimeError, match="not active"):
            await peer.batched_get_non_blocking(
                "r", [key], {"lookup_pin_lease": old, "cum_chunk_lengths": [0, 4]}
            )
        assert new[0].active
        assert "r" not in peer.lookup_id_to_peer_mapping
        peer.release_lookup_pin_lease(new)
        assert not peer.lookup_id_to_peer_mapping

    asyncio.run(run())


@pytest.mark.parametrize("pin", [False, True])
def test_incomplete_layer_chunk_releases_mapping(pin):
    peer = make_peer()
    manager = make_manager(peer, split=True)
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in (1, 2)]

    async def run():
        await manager.async_lookup_and_prefetch(
            "r", keys, [0, 4], pin=pin, epoch=3, keys_per_chunk=2
        )
        assert not peer.lookup_id_to_peer_mapping
        assert not manager.tier_queue.has_waiting()

    asyncio.run(run())


def test_out_of_order_same_id_lookups_keep_distinct_peer_leases():
    peer = make_peer()
    key = CacheEngineKey("test", 1, 0, 1, torch.bfloat16)

    async def run():
        old_waiting, release_old = asyncio.Event(), asyncio.Event()
        calls = 0

        async def controller(_message):
            nonlocal calls
            calls += 1
            name = "old" if calls == 1 else "new"
            return BatchedP2PLookupRetMsg(layout_info=[("remote", "cpu", 1, name)])

        async def connect(name):
            if name == "old":
                old_waiting.set()
                await release_old.wait()

        peer.lmcache_worker = SimpleNamespace(async_put_and_wait_msg=controller)
        peer._ensure_peer_connection = connect
        old_task = asyncio.create_task(
            peer.batched_async_contains_with_pin_lease("r", [key])
        )
        await asyncio.wait_for(old_waiting.wait(), 3)
        _, new = await peer.batched_async_contains_with_pin_lease("r", [key])
        release_old.set()
        _, old = await asyncio.wait_for(old_task, 3)
        assert old[0].mapping[0] == "old" and new[0].mapping[0] == "new"
        assert not peer.lookup_id_to_peer_mapping
        peer.release_lookup_pin_lease(old)
        assert new[0].active
        peer.release_lookup_pin_lease(new)

    asyncio.run(run())
