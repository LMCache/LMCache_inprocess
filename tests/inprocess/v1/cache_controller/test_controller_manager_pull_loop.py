# SPDX-License-Identifier: Apache-2.0
"""Tests for the controller manager's receive loops.

The PULL, REQ and heartbeat loops must keep receiving after a frame that
cannot be decoded or a message whose handler raises: a loop that ends stops
the controller from tracking its workers for the rest of its life.
"""

# Standard
from collections.abc import Iterator
from unittest.mock import AsyncMock
import asyncio

# Third Party
import msgspec
import pytest

# First Party
from lmcache.inprocess.v1.cache_controller import controller_manager as manager_mod
from lmcache.inprocess.v1.cache_controller.controller_manager import (
    LMCacheControllerManager,
)
from lmcache.inprocess.v1.cache_controller.message import (
    DeRegisterMsg,
    ErrorMsg,
    HeartbeatMsg,
    HeartbeatRetMsg,
    Msg,
    RegisterMsg,
    RegisterRetMsg,
)


class _FakePullSocket:
    """Minimal stand-in for a ZMQ PULL socket.

    Returns the queued multipart batches in order, then raises
    ``asyncio.CancelledError`` to end the receive loop.
    """

    def __init__(self, batches: list[list[bytes]]) -> None:
        self._batches = list(batches)

    async def recv_multipart(self) -> list[bytes]:
        """Return the next queued batch, or cancel once all are consumed."""
        if not self._batches:
            raise asyncio.CancelledError
        return self._batches.pop(0)


class _FakeRouterSocket(_FakePullSocket):
    """A ``_FakePullSocket`` that also records the replies sent on it."""

    def __init__(self, batches: list[list[bytes]]) -> None:
        super().__init__(batches)
        self.sent: list[list[bytes]] = []

    async def send_multipart(self, frames: list[bytes]) -> None:
        """Record a reply."""
        self.sent.append(frames)

    def replies(self) -> list[tuple[bytes, object]]:
        """Return the (identity, decoded message) of every reply, in order."""
        return [
            (frames[0], msgspec.msgpack.decode(frames[2], type=Msg))
            for frames in self.sent
        ]


def _deregister(worker_id: int) -> DeRegisterMsg:
    return DeRegisterMsg(
        instance_id="test_instance", worker_id=worker_id, ip="127.0.0.1", port=1
    )


@pytest.fixture
def manager() -> Iterator[LMCacheControllerManager]:
    controller_manager = LMCacheControllerManager(
        controller_urls={
            "pull": "127.0.0.1:0",
            "reply": "127.0.0.1:0",
        },
        health_check_interval=-1,
        lmcache_worker_timeout=30,
    )
    yield controller_manager
    controller_manager.close()


@pytest.mark.asyncio
async def test_pull_loop_skips_undecodable_frames(
    manager: LMCacheControllerManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    handler = AsyncMock()
    monkeypatch.setattr(manager, "handle_worker_message", handler)
    first, second = _deregister(0), _deregister(1)
    fake_socket = _FakePullSocket(
        [
            [
                # An HTTP request on the ZMQ port: "G" decodes as a msgpack int.
                b"GET /metrics HTTP/1.1\r\nHost: controller\r\n\r\n",
                b"{not json",
                # Starts like JSON but is not UTF-8: UnicodeDecodeError.
                b"{\xff",
                # Well-formed JSON that is not a message.
                b'{"type": "bogus"}',
                # Nested too deeply for the JSON decoder: RecursionError.
                b'{"a":' + b"[" * 100000,
                b"\xff\xfe\xfd",
                msgspec.msgpack.encode(first),
            ],
            [msgspec.json.encode(second)],
        ]
    )

    with pytest.raises(asyncio.CancelledError):
        await manager.handle_batched_push_request(fake_socket)

    assert [call.args[0] for call in handler.await_args_list] == [first, second]


@pytest.mark.asyncio
async def test_pull_loop_survives_handler_exception(
    manager: LMCacheControllerManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    handler = AsyncMock(side_effect=[RuntimeError("handler failed"), None])
    monkeypatch.setattr(manager, "handle_worker_message", handler)
    first, second = _deregister(0), _deregister(1)
    fake_socket = _FakePullSocket(
        [[msgspec.msgpack.encode(first)], [msgspec.msgpack.encode(second)]]
    )

    with pytest.raises(asyncio.CancelledError):
        await manager.handle_batched_push_request(fake_socket)

    assert [call.args[0] for call in handler.await_args_list] == [first, second]


def _register() -> RegisterMsg:
    return RegisterMsg(
        instance_id="test_instance",
        worker_id=0,
        ip="127.0.0.1",
        port=1,
        peer_init_url=None,
    )


def _heartbeat() -> HeartbeatMsg:
    return HeartbeatMsg(
        instance_id="test_instance",
        worker_id=0,
        ip="127.0.0.1",
        port=1,
        peer_init_url=None,
    )


# Frames that cannot be decoded, each from a different client.
_BAD_REQUESTS = [
    [b"a", b"", b"{not json"],
    [b"b", b"", b"{\xff"],
    [b"c", b"", b'{"a":' + b"[" * 100000],
    [b"d", b"", b"\xff\xfe\xfd"],
]


@pytest.mark.asyncio
async def test_req_loop_replies_after_undecodable_frames(
    manager: LMCacheControllerManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    ret = RegisterRetMsg()
    monkeypatch.setattr(
        manager, "handle_worker_req_message", AsyncMock(return_value=ret)
    )
    fake_socket = _FakeRouterSocket(
        [*_BAD_REQUESTS, [b"e", b"", msgspec.msgpack.encode(_register())]]
    )

    with pytest.raises(asyncio.CancelledError):
        await manager.handle_batched_req_request(fake_socket)

    replies = fake_socket.replies()
    assert [identity for identity, _ in replies] == [b"a", b"b", b"c", b"d", b"e"]
    assert all(isinstance(msg, ErrorMsg) for _, msg in replies[:4])
    assert replies[4][1] == ret


@pytest.mark.asyncio
async def test_req_loop_survives_handler_exception(
    manager: LMCacheControllerManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    ret = RegisterRetMsg()
    monkeypatch.setattr(
        manager,
        "handle_worker_req_message",
        AsyncMock(side_effect=[RuntimeError("handler failed"), ret]),
    )
    request = msgspec.msgpack.encode(_register())
    fake_socket = _FakeRouterSocket([[b"a", b"", request], [b"b", b"", request]])

    with pytest.raises(asyncio.CancelledError):
        await manager.handle_batched_req_request(fake_socket)

    assert fake_socket.replies() == [
        (b"a", ErrorMsg(error="handler failed")),
        (b"b", ret),
    ]


@pytest.mark.asyncio
async def test_heartbeat_loop_replies_after_undecodable_frames(
    manager: LMCacheControllerManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    ret = HeartbeatRetMsg()
    monkeypatch.setattr(
        manager.reg_controller, "heartbeat", AsyncMock(return_value=ret)
    )
    fake_socket = _FakeRouterSocket(
        [*_BAD_REQUESTS, [b"e", b"", msgspec.msgpack.encode(_heartbeat())]]
    )

    with pytest.raises(asyncio.CancelledError):
        await manager.handle_heartbeat_request(fake_socket)

    replies = fake_socket.replies()
    assert [identity for identity, _ in replies] == [b"a", b"b", b"c", b"d", b"e"]
    assert all(isinstance(msg, ErrorMsg) for _, msg in replies[:4])
    assert replies[4][1] == ret


@pytest.mark.asyncio
async def test_heartbeat_loop_survives_handler_exception(
    manager: LMCacheControllerManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    ret = HeartbeatRetMsg()
    monkeypatch.setattr(
        manager.reg_controller,
        "heartbeat",
        AsyncMock(side_effect=[RuntimeError("handler failed"), ret]),
    )
    request = msgspec.msgpack.encode(_heartbeat())
    fake_socket = _FakeRouterSocket([[b"a", b"", request], [b"b", b"", request]])

    with pytest.raises(asyncio.CancelledError):
        await manager.handle_heartbeat_request(fake_socket)

    assert fake_socket.replies() == [
        (b"a", ErrorMsg(error="handler failed")),
        (b"b", ret),
    ]


@pytest.mark.asyncio
async def test_loop_ending_with_an_exception_is_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged = []
    monkeypatch.setattr(
        manager_mod.logger, "exception", lambda msg, *args: logged.append(msg % args)
    )

    async def failing_loop() -> None:
        raise RuntimeError("socket closed")

    with pytest.raises(RuntimeError):
        await LMCacheControllerManager._log_loop_exit(failing_loop())

    assert len(logged) == 1
    assert "failing_loop" in logged[0]
