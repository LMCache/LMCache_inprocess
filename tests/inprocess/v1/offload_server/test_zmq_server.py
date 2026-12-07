# SPDX-License-Identifier: Apache-2.0
"""Check that the offload server answers failed requests and keeps serving.

The server binds a real IPC socket in a temporary directory. The cache engine
is mocked, so these tests need neither vLLM nor a GPU.
"""

# Standard
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import itertools
import tempfile

# Third Party
import msgspec
import pytest
import zmq

# First Party
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.offload_server import zmq_server
from lmcache.inprocess.v1.offload_server.message import OffloadMsg, OffloadRetMsg

VALID_REQUEST = msgspec.msgpack.encode(
    OffloadMsg(hashes=[123], slot_mapping=[0], offsets=[1])
)
NEXT_REQUEST = msgspec.msgpack.encode(
    OffloadMsg(hashes=[456], slot_mapping=[1], offsets=[2])
)


@pytest.fixture
def offload_rpc() -> Iterator[tuple[zmq.Socket, MagicMock]]:
    """Yield a REQ client of a running offload server and the server's engine."""
    engine = MagicMock(spec=LMCacheEngine)
    engine.metadata = SimpleNamespace(engine_id="offload-recovery-test")
    context = zmq.Context()
    clients: list[zmq.Socket] = []

    def connect(endpoint: str) -> zmq.Socket:
        client = context.socket(zmq.REQ)
        client.setsockopt(zmq.RCVTIMEO, 2000)
        client.setsockopt(zmq.SNDTIMEO, 2000)
        client.connect(f"ipc://{endpoint}")
        clients.append(client)
        return client

    # A directory under /tmp keeps the socket path within the IPC path limit
    # (103 bytes on macOS) even when TMPDIR is long.
    with tempfile.TemporaryDirectory(prefix="lmc-offload-", dir="/tmp") as directory:
        endpoint = str(Path(directory) / "offload.sock")
        with patch.object(
            zmq_server, "get_zmq_rpc_path_lmcache", return_value=endpoint
        ):
            server = zmq_server.ZMQOffloadServer(engine, 0)
        try:
            yield connect(endpoint), engine
        finally:
            # Closing the socket while the server thread blocks in recv can abort
            # libzmq. Send one more request to take the thread out of its loop,
            # and close the server only after the thread has stopped.
            server.running = False
            if server.thread.is_alive():
                connect(endpoint).send(VALID_REQUEST)
                server.thread.join(timeout=5)
            for client in clients:
                client.close(linger=0)
            context.term()
            assert not server.thread.is_alive()
            server.close()


# The engine is mocked, so the session's shared allocator is not needed.
@pytest.mark.no_shared_allocator
@pytest.mark.parametrize(
    ("request_frames", "store_error"),
    [
        # 0xc1 is reserved in MessagePack, so decoding fails.
        pytest.param([b"\xc1"], None, id="invalid-msgpack"),
        pytest.param(
            [
                msgspec.msgpack.encode(
                    {"hashes": "invalid", "slot_mapping": [0], "offsets": [1]}
                )
            ],
            None,
            id="invalid-field-type",
        ),
        pytest.param([VALID_REQUEST, VALID_REQUEST], None, id="multipart"),
        pytest.param([VALID_REQUEST], RuntimeError("store failed"), id="store-error"),
        pytest.param([VALID_REQUEST], zmq.ZMQError(zmq.EFSM), id="store-zmq-error"),
    ],
)
def test_failed_request_is_answered_and_next_request_succeeds(
    offload_rpc: tuple[zmq.Socket, MagicMock],
    request_frames: list[bytes],
    store_error: Exception | None,
) -> None:
    """A failed request gets ``success=False`` and the client can send again."""
    client, engine = offload_rpc
    # The first store call raises ``store_error`` when it is set. Later calls,
    # including the one from the fixture's wake-up request, return normally.
    engine.store.side_effect = itertools.chain([store_error], itertools.repeat(None))

    client.send_multipart(request_frames)
    assert msgspec.msgpack.decode(client.recv(), type=OffloadRetMsg).success is False

    client.send(NEXT_REQUEST)
    assert msgspec.msgpack.decode(client.recv(), type=OffloadRetMsg).success is True
    # Only a single-frame request that decodes reaches the engine.
    assert engine.store.call_count == (1 if store_error is None else 2)
    engine.store.assert_called_with(hashes=[456], slot_mapping=[1], offsets=[2])
