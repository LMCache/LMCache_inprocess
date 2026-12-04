# SPDX-License-Identifier: Apache-2.0
import threading

import pytest
import zmq

from lmcache.inprocess.v1.lookup_client.push_dispatcher import PushDispatcher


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
