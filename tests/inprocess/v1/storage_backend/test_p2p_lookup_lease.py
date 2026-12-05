# SPDX-License-Identifier: Apache-2.0
"""P2P deferred lookup mappings belong to the attempt that created them."""

# Standard
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call
import asyncio
import threading

# Third Party
import msgspec
import pytest
import torch

# First Party
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.cache_controller.message import BatchedP2PLookupRetMsg
from lmcache.inprocess.v1.event_manager import EventManager, PrefetchReleaseQueue
from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.inprocess.v1.storage_backend.p2p_backend import (
    BatchedLookupAndGetMsg,
    BatchedLookupAndGetRetMsg,
    BatchedLookupAndPutMsg,
    P2PBackend,
    P2PErrorCode,
    P2PErrorMsg,
)
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
from lmcache.inprocess.v1.tier_pipeline import TierRead, TierWorkerQueue
from lmcache.v1.memory_management import MemoryFormat
from tests.inprocess.utils import create_test_memory_obj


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


@pytest.mark.parametrize("outcome", ["full", "partial", "failure"])
def test_cancelled_p2p_get_waits_for_transfer_and_reclaims(outcome):
    peer = make_peer()
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in (1, 2)]
    objects = [create_test_memory_obj() for _ in keys]
    for obj in objects:
        obj.ref_count_up()  # An independent holder.
    peer.config = SimpleNamespace(save_unfull_chunk=False)
    peer.full_size_shapes = [torch.Size([1])]
    peer.dtypes = [torch.bfloat16]
    peer.fmt = MemoryFormat.BINARY
    peer.local_cpu_backend = SimpleNamespace(allocate=MagicMock(side_effect=objects))
    peer.transfer_channel = SimpleNamespace(
        get_local_mem_indices=lambda objs: list(range(len(objs)))
    )
    peer.peer_init_url = "local"
    peer.max_retry_count = 1

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        class Socket:
            async def send(self, _message):
                pass

            async def recv(self):
                entered.set()
                await release.wait()
                if outcome == "failure":
                    raise RuntimeError("injected peer failure")
                count = 2 if outcome == "full" else 1
                return msgspec.msgpack.encode(
                    BatchedLookupAndGetRetMsg(num_hit_chunks=count)
                )

        peer.target_peer_info_mapping = {
            "peer": SimpleNamespace(lookup_lock=asyncio.Lock(), lookup_socket=Socket())
        }
        _, leases = await peer.batched_async_contains_with_pin_lease("r", keys)
        task = asyncio.create_task(
            peer.batched_get_non_blocking(
                "r", keys, {"lookup_pin_lease": leases, "cum_chunk_lengths": [0, 4, 8]}
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), 3)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert [obj.get_ref_count() for obj in objects] == [2, 2]
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 3)
            assert [obj.get_ref_count() for obj in objects] == [1, 1]
            assert [obj.metadata.pin_count for obj in objects] == [0, 0]
            assert not leases[0].active
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)

    try:
        asyncio.run(run())
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_p2p_task_creation_failure_releases_lookup_lease(monkeypatch):
    peer = make_peer()
    key = CacheEngineKey("test", 1, 0, 1, torch.bfloat16)

    async def run():
        _, leases = await peer.batched_async_contains_with_pin_lease("r", [key])

        def fail(_coro):
            raise RuntimeError("task creation failed")

        monkeypatch.setattr(asyncio, "create_task", fail)
        with pytest.raises(RuntimeError, match="task creation failed"):
            await peer.batched_get_non_blocking(
                "r", [key], {"lookup_pin_lease": leases}
            )
        assert not leases[0].active

    asyncio.run(run())


@pytest.mark.parametrize(
    "stage", ["none_first", "none_second", "raise_second", "index", "key"]
)
def test_p2p_preparation_failure_releases_only_acquired_buffers(stage):
    peer = make_peer()
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in (1, 2)]
    objects = [create_test_memory_obj() for _ in keys]
    for obj in objects:
        obj.ref_count_up()  # Independent owner.
    peer.config = SimpleNamespace(save_unfull_chunk=False)
    peer.full_size_shapes = [torch.Size([1])]
    peer.dtypes = [torch.bfloat16]
    peer.fmt = MemoryFormat.BINARY
    peer.peer_init_url = "local"
    peer.max_retry_count = 1
    peer.target_peer_info_mapping = {"peer": object()}
    values = {
        "none_first": [None],
        "none_second": [objects[0], None],
        "raise_second": [objects[0], RuntimeError("allocation failed")],
        "index": objects,
        "key": objects,
    }[stage]
    peer.local_cpu_backend = SimpleNamespace(allocate=MagicMock(side_effect=values))
    indices = MagicMock(
        side_effect=RuntimeError("index failed") if stage == "index" else None
    )
    peer.transfer_channel = SimpleNamespace(get_local_mem_indices=indices)

    class BrokenKey:
        chunk_hash = 2

        def to_string(self):
            raise RuntimeError("key encoding failed")

    if stage == "key":
        keys[1] = BrokenKey()

    async def run():
        _, leases = await peer.batched_async_contains_with_pin_lease("r", keys)
        spec = {"lookup_pin_lease": leases, "cum_chunk_lengths": [0, 4, 8]}
        if stage.startswith("none"):
            assert await peer.batched_get_non_blocking("r", keys, spec) == []
        else:
            with pytest.raises(RuntimeError, match="failed"):
                await peer.batched_get_non_blocking("r", keys, spec)
        expected = {
            "none_first": [2, 2],
            "none_second": [1, 2],
            "raise_second": [1, 2],
            "index": [1, 1],
            "key": [1, 1],
        }[stage]
        assert [obj.get_ref_count() for obj in objects] == expected
        assert not leases[0].active
        if stage != "index":
            indices.assert_not_called()

    try:
        asyncio.run(run())
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("failure", ["unpin", "reference"])
def test_cancelled_p2p_release_is_retained_for_retry(failure, patch_review_method):
    peer = make_peer()
    queue = PrefetchReleaseQueue()
    peer.local_cpu_backend = SimpleNamespace(prefetch_release_queue=queue)
    obj = SimpleNamespace(is_pinned=True, unpin=MagicMock(), ref_count_down=MagicMock())
    failing = obj.unpin if failure == "unpin" else obj.ref_count_down
    failing.side_effect = RuntimeError("release failed")

    async def run():
        entered, done = asyncio.Event(), asyncio.Event()

        async def get(*_args):
            entered.set()
            await done.wait()
            return [obj]

        patch_review_method(peer, "_batched_get_owned", get)
        pending = asyncio.create_task(peer.batched_get_non_blocking("r", []))
        await entered.wait()
        pending.cancel()
        await asyncio.sleep(0)
        done.set()
        with pytest.raises(asyncio.CancelledError):
            await pending

    asyncio.run(run())
    assert queue.pending_count() == 1
    if failure == "unpin":
        obj.ref_count_down.assert_not_called()
    else:
        obj.unpin.assert_called_once()
    failing.side_effect = None
    assert queue.retry()
    assert queue.pending_count() == 0
    assert obj.unpin.call_count == (2 if failure == "unpin" else 1)
    assert obj.ref_count_down.call_count == (1 if failure == "unpin" else 2)


def test_p2p_preparation_cleanup_preserves_failed_reference_for_retry():
    peer = make_peer()
    queue = PrefetchReleaseQueue()
    peer.local_cpu_backend = SimpleNamespace(prefetch_release_queue=queue)
    obj = SimpleNamespace(ref_count_down=MagicMock(side_effect=RuntimeError("failed")))
    peer._cleanup_memory_objects([obj])
    assert queue.pending_count() == 1
    obj.ref_count_down.side_effect = None
    assert queue.retry()
    assert queue.pending_count() == 0
    assert obj.ref_count_down.call_count == 2


def test_p2p_partial_miss_release_is_retained_for_retry():
    peer = make_peer()
    queue = PrefetchReleaseQueue()
    hit = SimpleNamespace(pin=MagicMock())
    miss = SimpleNamespace(ref_count_down=MagicMock(side_effect=RuntimeError("failed")))
    peer.local_cpu_backend = SimpleNamespace(
        prefetch_release_queue=queue, allocate=MagicMock(side_effect=[hit, miss])
    )
    peer.lookup_id_to_peer_mapping = {"r": ("peer", "cpu")}
    peer.config = SimpleNamespace(save_unfull_chunk=False)
    peer.full_size_shapes = [torch.Size([1])]
    peer.dtypes = [torch.bfloat16]
    peer.fmt = MemoryFormat.BINARY
    peer.peer_init_url = "local"
    peer.max_retry_count = 1
    peer.transfer_channel = SimpleNamespace(get_local_mem_indices=lambda _: [0, 1])
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in (1, 2)]

    class Socket:
        async def send(self, _message):
            pass

        async def recv(self):
            return msgspec.msgpack.encode(BatchedLookupAndGetRetMsg(num_hit_chunks=1))

    async def run():
        peer.target_peer_info_mapping = {
            "peer": SimpleNamespace(lookup_lock=asyncio.Lock(), lookup_socket=Socket())
        }
        return await peer.batched_get_non_blocking(
            "r", keys, {"cum_chunk_lengths": [0, 4, 8]}
        )

    assert asyncio.run(run()) == [hit]
    hit.pin.assert_called_once()
    assert queue.pending_count() == 1
    miss.ref_count_down.side_effect = None
    assert queue.retry()
    assert queue.pending_count() == 0
    assert miss.ref_count_down.call_count == 2


def sender_cpu(keys, objects):
    cpu = LocalCPUBackend.__new__(LocalCPUBackend)
    cpu.cpu_lock = threading.RLock()
    cpu.hot_cache = dict(zip(keys, objects, strict=True))
    cpu._lookup_pin_leases = {}
    cpu.prefetch_release_queue = PrefetchReleaseQueue()
    return cpu


@pytest.mark.parametrize("written", [0, 1, 2, 3, -1])
def test_p2p_sender_only_reports_fully_written_hits(written):
    peer = make_peer()
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in (1, 2)]
    objects = [create_test_memory_obj() for _ in keys]
    for obj in objects:
        obj.pin()  # An independent holder owns this pin.
    peer.local_cpu_backend = sender_cpu(keys, objects)
    peer.transfer_channel = SimpleNamespace(
        remote_xfer_handler_exists=lambda _peer: True,
        async_batched_write=AsyncMock(return_value=written),
    )
    request = BatchedLookupAndGetMsg(
        lookup_id="r",
        receiver_id="receiver",
        keys=[key.to_string() for key in keys],
        mem_indexes=[0, 1],
    )
    try:
        result = asyncio.run(peer._handle_batched_lookup_and_get(request))
        if written == 2:
            assert isinstance(result, BatchedLookupAndGetRetMsg)
            assert result.num_hit_chunks == 2
        else:
            assert isinstance(result, P2PErrorMsg)
            assert result.error_code == P2PErrorCode.P2P_SERVER_ERROR
        assert [obj.get_ref_count() for obj in objects] == [1, 1]
        assert [obj.metadata.pin_count for obj in objects] == [1, 1]
        assert not peer.local_cpu_backend._lookup_pin_leases
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_p2p_sender_rejects_mismatched_remote_indexes():
    peer = make_peer()
    key = CacheEngineKey("test", 1, 0, 1, torch.bfloat16)
    peer.local_cpu_backend = SimpleNamespace(
        batched_async_contains_with_pin_lease=AsyncMock()
    )
    peer.transfer_channel = SimpleNamespace(
        remote_xfer_handler_exists=lambda _peer: True,
        async_batched_write=AsyncMock(),
    )
    request = BatchedLookupAndGetMsg(
        lookup_id="r",
        receiver_id="receiver",
        keys=[key.to_string()],
        mem_indexes=[],
    )
    result = asyncio.run(peer._handle_batched_lookup_and_get(request))
    assert isinstance(result, P2PErrorMsg)
    peer.local_cpu_backend.batched_async_contains_with_pin_lease.assert_not_awaited()
    peer.transfer_channel.async_batched_write.assert_not_awaited()


@pytest.mark.parametrize("failure", ["raise", "partial"])
def test_p2p_sender_read_failure_releases_only_own_pins(failure, patch_review_method):
    peer = make_peer()
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in (1, 2)]
    objects = [create_test_memory_obj() for _ in keys]
    for obj in objects:
        obj.pin()  # Unrelated pin must remain held.
    cpu = peer.local_cpu_backend = sender_cpu(keys, objects)

    async def read(**_kwargs):
        if failure == "raise":
            raise RuntimeError("injected read failure")
        objects[0].ref_count_up()
        return objects[:1]

    patch_review_method(cpu, "batched_get_non_blocking", read)
    peer.transfer_channel = SimpleNamespace(
        remote_xfer_handler_exists=lambda _peer: True, async_batched_write=AsyncMock()
    )
    request = BatchedLookupAndGetMsg(
        lookup_id="r",
        receiver_id="receiver",
        keys=[key.to_string() for key in keys],
        mem_indexes=[0, 1],
    )
    try:
        result = asyncio.run(peer._handle_batched_lookup_and_get(request))
        assert isinstance(result, P2PErrorMsg)
        peer.transfer_channel.async_batched_write.assert_not_awaited()
        assert [obj.get_ref_count() for obj in objects] == [1, 1]
        assert [obj.metadata.pin_count for obj in objects] == [1, 1]
        assert not cpu._lookup_pin_leases
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_p2p_sender_failed_pin_release_is_retried(patch_review_method):
    peer = make_peer()
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in (1, 2)]
    objects = [create_test_memory_obj() for _ in keys]
    cpu = peer.local_cpu_backend = sender_cpu(keys, objects)
    original = type(objects[0]).unpin
    failing = {"enabled": True}

    def unpin(obj):
        if obj is objects[0] and failing["enabled"]:
            raise RuntimeError("injected unpin failure")
        return original(obj)

    patch_review_method(type(objects[0]), "unpin", unpin)
    peer.transfer_channel = SimpleNamespace(
        remote_xfer_handler_exists=lambda _peer: True,
        async_batched_write=AsyncMock(return_value=2),
    )
    request = BatchedLookupAndGetMsg(
        lookup_id="r",
        receiver_id="receiver",
        keys=[key.to_string() for key in keys],
        mem_indexes=[0, 1],
    )
    try:
        result = asyncio.run(peer._handle_batched_lookup_and_get(request))
        assert isinstance(result, BatchedLookupAndGetRetMsg)
        assert cpu.prefetch_release_queue.pending_count() == 1
        assert [obj.get_ref_count() for obj in objects] == [2, 1]
        assert [obj.metadata.pin_count for obj in objects] == [1, 0]
        failing["enabled"] = False
        assert cpu.prefetch_release_queue.retry()
        assert [obj.get_ref_count() for obj in objects] == [1, 1]
        assert [obj.metadata.pin_count for obj in objects] == [0, 0]
        assert not cpu._lookup_pin_leases
    finally:
        failing["enabled"] = False
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_p2p_sender_pin_only_failure_retries_without_releasing_cache_reference(
    patch_review_method,
):
    peer = make_peer()
    key = CacheEngineKey("test", 1, 0, 1, torch.bfloat16)
    obj = create_test_memory_obj()
    cpu = peer.local_cpu_backend = sender_cpu([key], [obj])
    original = type(obj).unpin
    failing = {"enabled": True}

    def unpin(value):
        if value is obj and failing["enabled"]:
            raise RuntimeError("injected unpin failure")
        return original(value)

    async def read(**_kwargs):
        raise RuntimeError("injected read failure")

    patch_review_method(type(obj), "unpin", unpin)
    patch_review_method(cpu, "batched_get_non_blocking", read)
    peer.transfer_channel = SimpleNamespace(
        remote_xfer_handler_exists=lambda _peer: True,
        async_batched_write=AsyncMock(),
    )
    request = BatchedLookupAndGetMsg(
        lookup_id="r",
        receiver_id="receiver",
        keys=[key.to_string()],
        mem_indexes=[0],
    )
    try:
        result = asyncio.run(peer._handle_batched_lookup_and_get(request))
        assert isinstance(result, P2PErrorMsg)
        assert cpu.prefetch_release_queue.pending_count() == 1
        assert obj.get_ref_count() == 1
        assert obj.metadata.pin_count == 1
        failing["enabled"] = False
        assert cpu.prefetch_release_queue.retry()
        assert obj.get_ref_count() == 1
        assert obj.metadata.pin_count == 0
        assert not cpu._lookup_pin_leases
    finally:
        failing["enabled"] = False
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_p2p_sender_cancel_waits_for_write_before_release():
    peer = make_peer()
    key = CacheEngineKey("test", 1, 0, 1, torch.bfloat16)
    obj = create_test_memory_obj()
    cpu = peer.local_cpu_backend = sender_cpu([key], [obj])
    request = BatchedLookupAndGetMsg(
        lookup_id="r",
        receiver_id="receiver",
        keys=[key.to_string()],
        mem_indexes=[0],
    )

    async def run():
        started, complete = asyncio.Event(), asyncio.Event()

        async def write(**_kwargs):
            started.set()
            await complete.wait()
            return 1

        peer.transfer_channel = SimpleNamespace(
            remote_xfer_handler_exists=lambda _peer: True,
            async_batched_write=write,
        )
        task = asyncio.create_task(peer._handle_batched_lookup_and_get(request))
        await asyncio.wait_for(started.wait(), 3)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert obj.get_ref_count() == 2
        assert obj.metadata.pin_count == 1
        complete.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        assert obj.get_ref_count() == 1
        assert obj.metadata.pin_count == 0
        assert not cpu._lookup_pin_leases

    try:
        asyncio.run(run())
    finally:
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_p2p_sender_real_cpu_read_failure_rolls_back(patch_review_method):
    peer = make_peer()
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in (1, 2)]
    objects = [create_test_memory_obj() for _ in keys]
    for obj in objects:
        obj.pin()  # Independent pins survive the failed lookup.
    cpu = peer.local_cpu_backend = sender_cpu(keys, objects)
    original = type(objects[0]).ref_count_up

    def acquire(obj):
        if obj is objects[1]:
            raise RuntimeError("injected read failure")
        return original(obj)

    patch_review_method(type(objects[0]), "ref_count_up", acquire)
    peer.transfer_channel = SimpleNamespace(
        remote_xfer_handler_exists=lambda _peer: True,
        async_batched_write=AsyncMock(),
    )
    request = BatchedLookupAndGetMsg(
        lookup_id="r",
        receiver_id="receiver",
        keys=[key.to_string() for key in keys],
        mem_indexes=[0, 1],
    )
    try:
        result = asyncio.run(peer._handle_batched_lookup_and_get(request))
        assert isinstance(result, P2PErrorMsg)
        peer.transfer_channel.async_batched_write.assert_not_awaited()
        assert [obj.get_ref_count() for obj in objects] == [1, 1]
        assert [obj.metadata.pin_count for obj in objects] == [1, 1]
        assert not cpu._lookup_pin_leases
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("failure", ["reference", "pin", "both"])
def test_cpu_read_rollback_failures_are_retried_outside_lock(
    failure, patch_review_method
):
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in (1, 2)]
    objects = [create_test_memory_obj() for _ in keys]
    for obj in objects:
        obj.pin()  # The request must preserve these independently held pins.
    cpu = sender_cpu(keys, objects)
    cpu.cpu_lock = threading.Lock()
    cpu.batched_msg_sender = None
    cpu.use_hot = False
    original_up = type(objects[0]).ref_count_up
    original_down = type(objects[0]).ref_count_down
    original_unpin = type(objects[0]).unpin
    enabled = {"value": True}

    def up(obj):
        if obj is objects[1]:
            raise RuntimeError("injected acquisition failure")
        return original_up(obj)

    def down(obj):
        if obj is objects[0] and enabled["value"] and failure in ("reference", "both"):
            raise RuntimeError("injected reference failure")
        return original_down(obj)

    def unpin(obj):
        if obj is objects[0] and enabled["value"] and failure in ("pin", "both"):
            raise RuntimeError("injected pin failure")
        return original_unpin(obj)

    patch_review_method(type(objects[0]), "ref_count_up", up)
    patch_review_method(type(objects[0]), "ref_count_down", down)
    patch_review_method(type(objects[0]), "unpin", unpin)
    queue = cpu.prefetch_release_queue
    original_add = queue.add

    def checked_add(*args, **kwargs):
        assert not cpu.cpu_lock.locked()
        return original_add(*args, **kwargs)

    patch_review_method(queue, "add", checked_add)

    async def run():
        count, leases = await cpu.batched_async_contains_with_pin_lease("r", keys)
        assert count == 2
        with pytest.raises(RuntimeError, match="injected acquisition failure"):
            await cpu.batched_get_non_blocking(
                "r", keys, {"lookup_pin_lease": leases, "retain_lookup_pin_lease": True}
            )

    try:
        asyncio.run(run())
        assert queue.pending_count() == 1
        assert objects[0].get_ref_count() == (
            2 if failure in ("reference", "both") else 1
        )
        assert objects[0].metadata.pin_count == (2 if failure in ("pin", "both") else 1)
        with pytest.raises(RuntimeError, match="failed prefetch releases"):
            cpu.close()
        enabled["value"] = False
        assert queue.retry()
        cpu.close()
        assert [obj.get_ref_count() for obj in objects] == [1, 1]
        assert [obj.metadata.pin_count for obj in objects] == [1, 1]
        assert not cpu._lookup_pin_leases
    finally:
        enabled["value"] = False
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_cpu_close_rejects_rollback_handoff(patch_review_method):
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in (1, 2)]
    objects = [create_test_memory_obj() for _ in keys]
    cpu = sender_cpu(keys, objects)
    cpu.cpu_lock = threading.Lock()
    cpu.batched_msg_sender = None
    cpu.use_hot = False
    entered, resume = threading.Event(), threading.Event()
    enabled = {"value": True}
    original_up = type(objects[0]).ref_count_up
    original_down = type(objects[0]).ref_count_down
    original_add = cpu.prefetch_release_queue.add

    def up(obj):
        if obj is objects[1]:
            raise RuntimeError("injected acquisition failure")
        return original_up(obj)

    def down(obj):
        if obj is objects[0] and enabled["value"]:
            raise RuntimeError("injected release failure")
        return original_down(obj)

    def add(*args, **kwargs):
        entered.set()
        assert resume.wait(5)
        return original_add(*args, **kwargs)

    patch_review_method(type(objects[0]), "ref_count_up", up)
    patch_review_method(type(objects[0]), "ref_count_down", down)
    patch_review_method(cpu.prefetch_release_queue, "add", add)
    errors = []

    def run():
        try:
            asyncio.run(cpu.batched_get_non_blocking("r", keys))
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert entered.wait(5)
        with pytest.raises(RuntimeError, match="rollback handoff"):
            cpu.close()
        resume.set()
        thread.join(5)
        assert not thread.is_alive()
        assert len(errors) == 1 and "acquisition failure" in str(errors[0])
        assert cpu.prefetch_release_queue.pending_count() == 1
        enabled["value"] = False
        assert cpu.prefetch_release_queue.retry()
        cpu.close()
        assert [obj.get_ref_count() for obj in objects] == [1, 1]
    finally:
        enabled["value"] = False
        resume.set()
        thread.join(5)
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_deferred_p2p_lease_failure_is_retained(patch_review_method):
    peer = make_peer()
    manager = make_manager(peer, True)
    key = CacheEngineKey("test", 1, 0, 1, torch.bfloat16)
    original = peer.release_lookup_pin_lease
    failing = {"value": True}

    def release(leases):
        if failing["value"]:
            raise RuntimeError("injected lease failure")
        return original(leases)

    patch_review_method(peer, "release_lookup_pin_lease", release)

    async def run():
        _, leases = await peer.batched_async_contains_with_pin_lease("r", [key])
        manager._unpin_deferred([TierRead(peer, [key], 1, [0, 4])], {peer: leases})
        assert leases[0].active
        assert manager._prefetch_release_queue.pending_count() == 1
        failing["value"] = False
        assert manager.retry_prefetch_releases()
        assert not leases[0].active

    asyncio.run(run())


def test_deferred_cpu_lease_failure_preserves_other_pin(patch_review_method):
    key = CacheEngineKey("test", 1, 0, 1, torch.bfloat16)
    obj = create_test_memory_obj()
    obj.pin()  # Independent owner.
    cpu = sender_cpu([key], [obj])
    manager = make_manager(cpu, True)
    original = type(obj).unpin
    failing = {"value": True}

    def unpin(value):
        if value is obj and failing["value"]:
            raise RuntimeError("injected pin failure")
        return original(value)

    patch_review_method(type(obj), "unpin", unpin)

    async def run():
        _, leases = await cpu.batched_async_contains_with_pin_lease("r", [key])
        manager._unpin_deferred([TierRead(cpu, [key], 1, [0, 4])], {cpu: leases})
        assert leases[0].active and obj.metadata.pin_count == 2
        assert manager._prefetch_release_queue.pending_count() == 1
        failing["value"] = False
        assert manager.retry_prefetch_releases()
        assert not leases[0].active and obj.metadata.pin_count == 1

    try:
        asyncio.run(run())
    finally:
        failing["value"] = False
        while obj.is_pinned:
            obj.unpin()
        while obj.get_ref_count():
            obj.ref_count_down()


def test_cpu_contains_failed_pin_rollback_is_retried(patch_review_method):
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in (1, 2)]
    objects = [create_test_memory_obj() for _ in keys]
    for obj in objects:
        obj.pin()  # Independently held pins must survive this request.
    cpu = sender_cpu(keys, objects)
    cpu.cpu_lock = threading.Lock()
    cpu.batched_msg_sender = None
    cpu.use_hot = False
    original_pin = type(objects[0]).pin
    original_unpin = type(objects[0]).unpin
    enabled = {"value": True}

    def pin(obj):
        if obj is objects[1]:
            raise RuntimeError("injected pin acquisition failure")
        return original_pin(obj)

    def unpin(obj):
        if obj is objects[0] and enabled["value"]:
            raise RuntimeError("injected pin release failure")
        return original_unpin(obj)

    patch_review_method(type(objects[0]), "pin", pin)
    patch_review_method(type(objects[0]), "unpin", unpin)
    queue = cpu.prefetch_release_queue
    original_add = queue.add

    def checked_add(*args, **kwargs):
        assert not cpu.cpu_lock.locked()
        return original_add(*args, **kwargs)

    patch_review_method(queue, "add", checked_add)
    try:
        with pytest.raises(RuntimeError, match="pin acquisition failure"):
            asyncio.run(cpu.batched_async_contains_with_pin_lease("r", keys))
        assert queue.pending_count() == 1
        assert objects[0].metadata.pin_count == 2
        assert objects[1].metadata.pin_count == 1
        with pytest.raises(RuntimeError, match="failed prefetch releases"):
            cpu.close()
        enabled["value"] = False
        assert queue.retry()
        assert [obj.metadata.pin_count for obj in objects] == [1, 1]
        assert not cpu._lookup_pin_leases
        cpu.close()
    finally:
        enabled["value"] = False
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_cpu_contains_close_rejects_pin_rollback_handoff(patch_review_method):
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in (1, 2)]
    objects = [create_test_memory_obj() for _ in keys]
    cpu = sender_cpu(keys, objects)
    cpu.cpu_lock = threading.Lock()
    cpu.batched_msg_sender = None
    cpu.use_hot = False
    entered, resume = threading.Event(), threading.Event()
    enabled = {"value": True}
    original_pin = type(objects[0]).pin
    original_unpin = type(objects[0]).unpin
    original_add = cpu.prefetch_release_queue.add

    def pin(obj):
        if obj is objects[1]:
            raise RuntimeError("injected acquisition failure")
        return original_pin(obj)

    def unpin(obj):
        if enabled["value"]:
            raise RuntimeError("injected release failure")
        return original_unpin(obj)

    def add(*args, **kwargs):
        entered.set()
        assert resume.wait(5)
        return original_add(*args, **kwargs)

    patch_review_method(type(objects[0]), "pin", pin)
    patch_review_method(type(objects[0]), "unpin", unpin)
    patch_review_method(cpu.prefetch_release_queue, "add", add)
    errors = []

    def run():
        try:
            asyncio.run(cpu.batched_async_contains_with_pin_lease("r", keys))
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert entered.wait(5)
        with pytest.raises(RuntimeError, match="rollback handoff"):
            cpu.close()
        resume.set()
        thread.join(5)
        assert not thread.is_alive()
        assert len(errors) == 1 and "acquisition failure" in str(errors[0])
        assert cpu.prefetch_release_queue.pending_count() == 1
        enabled["value"] = False
        assert cpu.prefetch_release_queue.retry()
        cpu.close()
    finally:
        enabled["value"] = False
        resume.set()
        thread.join(5)
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_p2p_put_decodes_regular_and_layer_keys_with_tags():
    peer = make_peer()
    normal = CacheEngineKey(
        "test", 1, 0, 12, torch.bfloat16, request_configs={"lmcache.tag.tenant": "blue"}
    )
    layer = normal.split_layers(2)[1]
    peer.local_cpu_backend = SimpleNamespace(
        contains=MagicMock(return_value=True), batched_submit_put_task=MagicMock()
    )
    peer.transfer_channel = SimpleNamespace(async_batched_read=AsyncMock())
    msg = BatchedLookupAndPutMsg(
        sender_id="sender",
        keys=[normal.to_string(), layer.to_string()],
        offsets=[4, 4],
        mem_indexes=[1, 2],
    )
    result = asyncio.run(peer._handle_batched_lookup_and_put(msg))
    assert result.num_read_chunks == 0
    assert [
        call.args[0] for call in peer.local_cpu_backend.contains.call_args_list
    ] == [normal, layer]
    peer.transfer_channel.async_batched_read.assert_awaited_once()


def test_p2p_layerwise_short_final_chunk_allocates_each_layer():
    peer = make_peer()
    peer.config = SimpleNamespace(save_unfull_chunk=True)
    peer.full_size_shapes = [torch.Size([4])]
    peer.dtypes = [torch.bfloat16]
    peer.fmt = MemoryFormat.BINARY
    peer.peer_init_url = "local"
    peer.max_retry_count = 1
    peer._get_unfull_chunk_shapes = MagicMock(return_value=[torch.Size([2])])
    objects = [create_test_memory_obj() for _ in range(4)]
    peer.local_cpu_backend = SimpleNamespace(allocate=MagicMock(side_effect=objects))
    peer.transfer_channel = SimpleNamespace(
        get_local_mem_indices=lambda objs: list(range(len(objs)))
    )
    keys = [
        layer
        for chunk in (1, 2)
        for layer in CacheEngineKey("test", 1, 0, chunk, torch.bfloat16).split_layers(2)
    ]

    class Socket:
        async def send(self, _message):
            pass

        async def recv(self):
            return msgspec.msgpack.encode(BatchedLookupAndGetRetMsg(num_hit_chunks=4))

    async def run():
        peer.lookup_id_to_peer_mapping["r"] = ("peer", "cpu")
        peer.target_peer_info_mapping = {
            "peer": SimpleNamespace(lookup_lock=asyncio.Lock(), lookup_socket=Socket())
        }
        return await peer.batched_get_non_blocking(
            "r", keys, {"cum_chunk_lengths": [0, 4, 6], "keys_per_chunk": 2}
        )

    try:
        assert asyncio.run(run()) == objects
        assert peer._get_unfull_chunk_shapes.call_args_list == [call(2), call(2)]
        shapes = [
            entry.args[0] for entry in peer.local_cpu_backend.allocate.call_args_list
        ]
        assert shapes == [
            [torch.Size([4])],
            [torch.Size([4])],
            [torch.Size([2])],
            [torch.Size([2])],
        ]
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


def test_p2p_blending_allocates_actual_segment_lengths_per_layer():
    peer = make_peer()
    peer.config = SimpleNamespace(save_unfull_chunk=True, enable_blending=True)
    peer.full_size_shapes = [torch.Size([8, 2, 1, 1])]
    peer.dtypes = [torch.bfloat16]
    peer.fmt = MemoryFormat.KV_2TD
    peer.peer_init_url = "local"
    peer.max_retry_count = 1
    peer._get_unfull_chunk_shapes = MagicMock(wraps=peer._get_unfull_chunk_shapes)
    objects = [create_test_memory_obj() for _ in range(4)]
    peer.local_cpu_backend = SimpleNamespace(allocate=MagicMock(side_effect=objects))
    peer.transfer_channel = SimpleNamespace(
        get_local_mem_indices=lambda objs: list(range(len(objs)))
    )
    keys = [
        layer
        for chunk in (1, 2)
        for layer in CacheEngineKey("test", 1, 0, chunk, torch.bfloat16).split_layers(2)
    ]

    class Socket:
        async def send(self, _message):
            pass

        async def recv(self):
            return msgspec.msgpack.encode(BatchedLookupAndGetRetMsg(num_hit_chunks=4))

    async def run():
        peer.lookup_id_to_peer_mapping["r"] = ("peer", "cpu")
        peer.target_peer_info_mapping = {
            "peer": SimpleNamespace(lookup_lock=asyncio.Lock(), lookup_socket=Socket())
        }
        return await peer.batched_get_non_blocking(
            "r",
            keys,
            {
                "cum_chunk_lengths": [0, 2, 6],
                "chunk_lengths": [2, 3],
                "keys_per_chunk": 2,
            },
        )

    try:
        assert asyncio.run(run()) == objects
        assert peer._get_unfull_chunk_shapes.call_args_list == [
            call(2),
            call(2),
            call(3),
            call(3),
        ]
        assert [
            entry.args[0] for entry in peer.local_cpu_backend.allocate.call_args_list
        ] == [
            [torch.Size([2, 2, 1, 1])],
            [torch.Size([2, 2, 1, 1])],
            [torch.Size([3, 2, 1, 1])],
            [torch.Size([3, 2, 1, 1])],
        ]
    finally:
        for obj in objects:
            while obj.is_pinned:
                obj.unpin()
            while obj.get_ref_count():
                obj.ref_count_down()


@pytest.mark.parametrize("lengths", [None, [2], [2, 0], [2, True], [3, 3]])
def test_p2p_blending_rejects_missing_or_invalid_segment_lengths(lengths):
    peer = make_peer()
    peer.config = SimpleNamespace(save_unfull_chunk=True, enable_blending=True)
    peer.max_retry_count = 1
    peer.local_cpu_backend = SimpleNamespace(allocate=MagicMock())
    keys = [CacheEngineKey("test", 1, 0, chunk, torch.bfloat16) for chunk in (1, 2)]

    async def run():
        peer.lookup_id_to_peer_mapping["r"] = ("peer", "cpu")
        peer.target_peer_info_mapping = {"peer": SimpleNamespace()}
        with pytest.raises(ValueError, match="actual segment lengths"):
            await peer.batched_get_non_blocking(
                "r", keys, {"cum_chunk_lengths": [0, 2, 6], "chunk_lengths": lengths}
            )

    asyncio.run(run())
    peer.local_cpu_backend.allocate.assert_not_called()


def test_split_tiers_preserve_segment_lengths_across_backends():
    manager = make_manager(None, split=True)

    class Backend:
        def __init__(self):
            self.batched_async_contains = AsyncMock(return_value=2)

    first, second = Backend(), Backend()
    manager.get_active_storage_backends = lambda search_range=None: [
        ("first", first),
        ("second", second),
    ]
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in range(4)]

    async def run():
        await manager.async_lookup_and_prefetch(
            "r", keys, [0, 2, 6], keys_per_chunk=2, chunk_lengths=[2, 3], epoch=4
        )
        _, load = manager.tier_queue.take_next_fitting(lambda _: True)
        assert [tier.chunk_lengths for tier in load.tiers] == [[2], [3]]
        assert [tier.cum_chunk_lengths for tier in load.tiers] == [[0, 2], [2, 6]]

    asyncio.run(run())


@pytest.mark.parametrize("split", [False, True])
def test_segment_lengths_follow_each_backend_to_get(split):
    manager = make_manager(None, split=split)

    class Backend:
        def __init__(self):
            self.batched_async_contains = AsyncMock(return_value=2)

    first, second = Backend(), Backend()
    manager.get_active_storage_backends = lambda search_range=None: [
        ("first", first),
        ("second", second),
    ]
    manager._register_prefetch_event = MagicMock()
    manager.prefetch_single_done_callback = MagicMock()
    manager.prefetch_all_done_callback = MagicMock()
    observed = []

    def schedule(backend, lookup_id, keys, spec, chunks, lease):
        observed.append((backend, spec["chunk_lengths"]))
        return asyncio.create_task(asyncio.sleep(0, result=[]))

    manager._schedule_prefetch_get = schedule
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in range(4)]

    async def run():
        await manager.async_lookup_and_prefetch(
            "r", keys, [0, 2, 6], keys_per_chunk=2, chunk_lengths=[2, 3], epoch=4
        )
        if split:
            _, load = manager.tier_queue.take_next_fitting(lambda _: True)
            manager._launch_tier_get("r", load)
        await asyncio.sleep(0.01)
        assert observed == [(first, [2]), (second, [3])]

    asyncio.run(run())


def test_long_segment_budget_counts_layers_and_rounded_segment_size():
    manager = make_manager(None, split=True)
    manager.config.chunk_size = 4

    class Backend:
        def __init__(self):
            self.batched_async_contains = AsyncMock(return_value=4)

    backend = Backend()
    manager.get_active_storage_backends = lambda search_range=None: [("peer", backend)]
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in range(4)]

    async def run():
        await manager.async_lookup_and_prefetch(
            "r", keys, [0, 3, 13], keys_per_chunk=2, chunk_lengths=[3, 9], epoch=4
        )
        _, load = manager.tier_queue.take_next_fitting(lambda _: True)
        assert load.num_chunks == 2
        assert load.allocation_slots() == 8

    asyncio.run(run())


@pytest.mark.parametrize("include_second_tier", [False, True])
def test_segment_budget_excludes_resident_cpu_tier(include_second_tier):
    manager = make_manager(None, split=True)
    manager.config.chunk_size = 4
    cpu = LocalCPUBackend.__new__(LocalCPUBackend)
    cpu.batched_async_contains = AsyncMock(return_value=2)

    class Backend:
        def __init__(self):
            self.batched_async_contains = AsyncMock(return_value=2)

    other = Backend()
    manager.get_active_storage_backends = lambda search_range=None: (
        [("cpu", cpu), ("disk", other)] if include_second_tier else [("cpu", cpu)]
    )
    keys = [CacheEngineKey("test", 1, 0, i, torch.bfloat16) for i in range(4)]

    async def run():
        await manager.async_lookup_and_prefetch(
            "r", keys, [0, 3, 13], keys_per_chunk=2, chunk_lengths=[3, 9], epoch=4
        )
        _, load = manager.tier_queue.take_next_fitting(lambda _: True)
        assert load.allocation_slots() == (6 if include_second_tier else 0)

    asyncio.run(run())
