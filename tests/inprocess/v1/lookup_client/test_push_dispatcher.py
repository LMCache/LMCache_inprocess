# SPDX-License-Identifier: Apache-2.0
# Standard
import threading
import time
import uuid

# Third Party
import msgspec
import pytest
import torch
import zmq

# First Party
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.lookup_client.async_lookup_message import (
    LookupCleanupMsg,
    LookupRequestMsg,
)
from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupClient,
)
from lmcache.inprocess.v1.lookup_client.push_dispatcher import PushDispatcher
from lmcache.inprocess.v1.metadata import LMCacheMetadata
from lmcache.inprocess.v1.rpc_utils import get_zmq_rpc_path_lmcache


def test_dispatcher_owns_socket_and_preserves_order():
    operations = []

    class Socket:
        def __init__(self):
            self.owner = threading.get_ident()
            operations.append(("create", self.owner))

        def send(self, payload, *, flags, copy):
            operations.append((payload, threading.get_ident(), flags, copy))
            if payload == b"fail":
                raise ValueError("injected send failure")
            return payload

        def close(self, *, linger):
            operations.append(("close", threading.get_ident(), linger))

    dispatcher = PushDispatcher(["worker"], lambda _path: Socket())
    sender_id = dispatcher._thread.ident
    try:
        assert dispatcher.send(0, b"first", flags=7, copy=False) == b"first"
        with pytest.raises(ValueError, match="injected send failure"):
            dispatcher.send(0, b"fail")
        result = []
        thread = threading.Thread(
            target=lambda: result.append(dispatcher.send(0, b"last"))
        )
        thread.start()
        thread.join(5)
        assert not thread.is_alive() and result == [b"last"]
    finally:
        dispatcher.close()
    assert [item[0] for item in operations] == [
        "create",
        b"first",
        b"fail",
        b"last",
        "close",
    ]
    assert all(item[1] == sender_id for item in operations)
    with pytest.raises(RuntimeError, match="closed"):
        dispatcher.send(0, b"late")
    dispatcher.close()


def test_dispatcher_transmits_over_real_zmq_ipc(tmp_path):
    context = zmq.Context()
    receiver = context.socket(zmq.PULL)
    address = "ipc://" + str(tmp_path / "worker.sock")
    receiver.bind(address)

    def connect(path):
        socket = context.socket(zmq.PUSH)
        socket.connect(path)
        return socket

    dispatcher = PushDispatcher([address], connect)
    try:
        dispatcher.send(0, b"lookup")
        dispatcher.send(0, b"cleanup")
        assert receiver.poll(5000) and receiver.recv() == b"lookup"
        assert receiver.poll(5000) and receiver.recv() == b"cleanup"
    finally:
        dispatcher.close()
        receiver.close(linger=0)
        context.term()


def test_actual_lookup_client_dispatches_ipc_in_order_and_closes():
    engine_id = "pr35_dispatch_" + uuid.uuid4().hex[:12]
    context = zmq.Context()
    receiver = context.socket(zmq.PULL)
    worker_path = get_zmq_rpc_path_lmcache(engine_id, "lookup_worker", 0, 0)
    receiver.bind("ipc://" + worker_path)
    config = LMCacheEngineConfig.from_defaults(chunk_size=4)
    metadata = LMCacheMetadata(
        model_name="test_model",
        world_size=1,
        local_world_size=1,
        worker_id=0,
        local_worker_id=0,
        kv_dtype=torch.bfloat16,
        kv_shape=(1, 2, 4, 1, 1),
        chunk_size=4,
        engine_id=engine_id,
    )
    client = None
    try:
        client = LMCacheAsyncLookupClient(config, metadata)
        assert client.lookup_cache("req") == -1
        assert client.submit_lookup([1, 2, 3, 4], "req")
        client._send_cleanup_message("req")
        assert receiver.poll(5000)
        first = msgspec.msgpack.decode(receiver.recv(), type=LookupRequestMsg)
        assert receiver.poll(5000)
        second = msgspec.msgpack.decode(receiver.recv(), type=LookupCleanupMsg)
        assert first.lookup_id == second.lookup_id == "req"
        sender_thread = client._push_dispatcher._thread
        client.close()
        assert not sender_thread.is_alive()
        assert not client.thread.is_alive()
    finally:
        if client is not None and client._push_dispatcher._thread.is_alive():
            client.close()
        receiver.close(linger=0)
        context.term()


def test_dispatcher_closes_created_sockets_when_initialization_fails():
    closed = []

    class Socket:
        def close(self, *, linger):
            closed.append((threading.get_ident(), linger))

    def factory(path):
        if path == "bad":
            raise RuntimeError("injected setup failure")
        return Socket()

    with pytest.raises(RuntimeError, match="injected setup failure"):
        PushDispatcher(["good", "bad"], factory)
    assert len(closed) == 1 and closed[0][0] != threading.get_ident()


@pytest.mark.parametrize("timeout", [0, -1, True, 1.5, "100", 2**31])
def test_client_rejects_invalid_send_timeout(timeout):
    config = LMCacheEngineConfig.from_defaults(
        extra_config={"lookup_zmq_send_timeout_ms": timeout}
    )
    with pytest.raises(ValueError, match="positive integer"):
        LMCacheAsyncLookupClient(config, None)


@pytest.mark.parametrize("split", [False, True])
def test_actual_client_send_timeout_and_close_when_worker_unreachable(
    monkeypatch, split
):
    # First Party
    import lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client as module

    original_get_socket = module.get_zmq_socket

    def socket_with_unreachable_worker(context, path, protocol, role, action):
        if role != zmq.PUSH:
            return original_get_socket(context, path, protocol, role, action)
        socket = context.socket(role)
        # IMMEDIATE forces an unavailable IPC peer to expose the send timeout
        # immediately, instead of filling ZMQ's normal outgoing buffer first.
        socket.setsockopt(zmq.IMMEDIATE, 1)
        socket.connect(f"{protocol}://{path}")
        return socket

    monkeypatch.setattr(module, "get_zmq_socket", socket_with_unreachable_worker)
    config = LMCacheEngineConfig.from_defaults(
        chunk_size=4,
        enable_async_loading=split,
        split_metadata_lookup=split,
        extra_config={"lookup_zmq_send_timeout_ms": 100},
    )
    metadata = LMCacheMetadata(
        model_name="test_model",
        world_size=1,
        local_world_size=1,
        worker_id=0,
        local_worker_id=0,
        kv_dtype=torch.bfloat16,
        kv_shape=(1, 2, 4, 1, 1),
        chunk_size=4,
        engine_id="pr35_offline_" + uuid.uuid4().hex[:12],
    )
    client = LMCacheAsyncLookupClient(config, metadata)
    sender = client._push_dispatcher._thread
    start = time.monotonic()
    try:
        if split:
            # First Party
            from tests.inprocess.integration.vllm import (
                test_pr35_public_schedule_hook as hooks,
            )

            impl = hooks.make_impl(client)
            req = hooks.request("req")
            assert impl.get_num_new_matched_tokens(req, 0) == 0
            assert client.lookup_phase("req") == "miss"
            assert impl.get_num_new_matched_tokens(req, 0) == 0
        else:
            with pytest.raises(zmq.Again):
                client.submit_lookup([1, 2, 3, 4], "req")
            assert client.lookup_cache("fallback") == -1
            assert client.lookup([1, 2, 3, 4], "fallback") == 0
        assert time.monotonic() - start < 3
    finally:
        client.close()
    assert time.monotonic() - start < 4
    assert not sender.is_alive() and not client.thread.is_alive()
