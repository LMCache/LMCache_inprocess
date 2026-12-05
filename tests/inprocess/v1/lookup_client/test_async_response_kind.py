# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import msgspec
import pytest

# First Party
from lmcache.inprocess.v1.lookup_client.async_lookup_message import (
    LookupCleanupAckMsg,
    LookupCleanupMsg,
    LookupRequestMsg,
    LookupResponseMsg,
)
from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupServer,
)


@pytest.mark.parametrize("kind", ["", "lookup", "reading", "preloaded", "failed"])
def test_response_kind_round_trips_without_changing_wire_fields(kind):
    payload = msgspec.msgpack.encode(LookupResponseMsg("r", 4, kind=kind, epoch=3))
    raw = msgspec.msgpack.decode(payload)
    assert raw["kind"] == kind and raw["epoch"] == 3
    result = msgspec.msgpack.decode(payload, type=LookupResponseMsg)
    assert result.lookup_id == "r" and result.num_hit_tokens == 4
    assert result.kind == kind and result.epoch == 3


def test_legacy_response_without_kind_and_epoch_still_decodes():
    raw = msgspec.msgpack.decode(msgspec.msgpack.encode(LookupResponseMsg("r", 4)))
    raw.pop("kind")
    raw.pop("epoch")
    raw.pop("worker_id")
    result = msgspec.msgpack.decode(msgspec.msgpack.encode(raw), type=LookupResponseMsg)
    assert result.kind == "" and result.epoch == 0 and result.worker_id is None


@pytest.mark.parametrize("kind", ["prelaoded", 1])
def test_invalid_response_kind_is_rejected_by_decoder(kind):
    raw = msgspec.msgpack.decode(msgspec.msgpack.encode(LookupResponseMsg("r", 4)))
    raw["kind"] = kind
    with pytest.raises(msgspec.ValidationError):
        msgspec.msgpack.decode(msgspec.msgpack.encode(raw), type=LookupResponseMsg)


def test_invalid_response_kind_is_not_sent():
    send = MagicMock()
    server = SimpleNamespace(push_socket=SimpleNamespace(send=send))
    with pytest.raises(ValueError, match="Unknown lookup response kind"):
        LMCacheAsyncLookupServer.send_response_to_scheduler(server, "r", 4, "prelaoded")
    send.assert_not_called()


def test_server_close_keeps_sockets_when_thread_does_not_stop():
    server = LMCacheAsyncLookupServer.__new__(LMCacheAsyncLookupServer)
    server.running = True
    server.thread = MagicMock()
    server.thread.is_alive.side_effect = [True, True, False, False]
    server.push_socket = MagicMock()
    server.pull_socket = MagicMock()
    server.ctx = MagicMock()
    with pytest.raises(RuntimeError, match="thread did not stop"):
        server.close()
    server.push_socket.close.assert_not_called()
    server.pull_socket.close.assert_not_called()
    server.ctx.term.assert_not_called()
    server.close()
    server.push_socket.close.assert_called_once_with(linger=0)
    server.pull_socket.close.assert_called_once_with(linger=0)
    server.ctx.term.assert_called_once()


def test_cleanup_ack_wire_round_trip():
    # Standard
    from typing import Union

    ack = LookupCleanupAckMsg("request", 7, 3)
    encoded = msgspec.msgpack.encode(ack)
    decoded = msgspec.msgpack.decode(
        encoded, type=Union[LookupResponseMsg, LookupCleanupAckMsg]
    )
    assert decoded == ack


@pytest.mark.parametrize("epoch", [0, 7])
@pytest.mark.parametrize("accepted", [True, False, None, "raise"])
def test_server_acknowledges_only_accepted_cleanup(epoch, accepted):
    # Third Party
    import zmq

    server = LMCacheAsyncLookupServer.__new__(LMCacheAsyncLookupServer)
    server.running = True
    server.worker_id = 3
    server.push_socket = MagicMock()
    cleanup = MagicMock(
        side_effect=RuntimeError("cleanup failed") if accepted == "raise" else None,
        return_value=accepted,
    )
    server.lmcache_engine = SimpleNamespace(cleanup_memory_objs=cleanup)
    request = msgspec.msgpack.encode(LookupCleanupMsg("request", epoch=epoch))
    calls = {"n": 0}

    def recv(**_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return request
        server.running = False
        raise zmq.Again()

    server.pull_socket = SimpleNamespace(recv=recv)
    server.process_requests_from_scheduler()
    cleanup.assert_called_once_with("request", epoch=epoch)
    if epoch and accepted is not False and accepted != "raise":
        server.push_socket.send.assert_called_once()
        ack = msgspec.msgpack.decode(
            server.push_socket.send.call_args.args[0], type=LookupCleanupAckMsg
        )
        assert ack == LookupCleanupAckMsg("request", epoch, 3)
    else:
        server.push_socket.send.assert_not_called()


def test_server_includes_worker_identity_in_split_response():
    server = SimpleNamespace(worker_id=7, push_socket=MagicMock())
    LMCacheAsyncLookupServer.send_response_to_scheduler(server, "r", 4, "lookup", 3)
    payload = server.push_socket.send.call_args.args[0]
    response = msgspec.msgpack.decode(payload, type=LookupResponseMsg)
    assert response.worker_id == 7 and response.epoch == 3


def test_older_response_reader_ignores_new_worker_field():
    class OldResponse(msgspec.Struct, tag="LookupResponseMsg"):
        lookup_id: str
        num_hit_tokens: int
        kind: str = ""
        epoch: int = 0

    payload = msgspec.msgpack.encode(
        LookupResponseMsg("r", 4, kind="lookup", epoch=3, worker_id=7)
    )
    old = msgspec.msgpack.decode(payload, type=OldResponse)
    assert old.lookup_id == "r" and old.num_hit_tokens == 4 and old.epoch == 3


@pytest.mark.parametrize("with_lengths", [False, True])
def test_server_passes_segment_lengths_and_accepts_old_messages(with_lengths):
    message = LookupRequestMsg("r", [11, 22], [2, 4], chunk_lengths=[2, 3])
    raw = msgspec.msgpack.decode(msgspec.msgpack.encode(message))
    if not with_lengths:
        raw.pop("chunk_lengths")
    encoded = msgspec.msgpack.encode(raw)
    decoded = msgspec.msgpack.decode(encoded, type=LookupRequestMsg)
    assert decoded.chunk_lengths == ([2, 3] if with_lengths else None)
    server = LMCacheAsyncLookupServer.__new__(LMCacheAsyncLookupServer)
    server.running = True
    server.lmcache_engine = SimpleNamespace(async_lookup_and_prefetch=MagicMock())

    def recv(**_kwargs):
        server.running = False
        return encoded

    server.pull_socket = SimpleNamespace(recv=recv)
    server.process_requests_from_scheduler()
    kwargs = server.lmcache_engine.async_lookup_and_prefetch.call_args.kwargs
    assert ("chunk_lengths" in kwargs) is with_lengths
    if with_lengths:
        assert kwargs["chunk_lengths"] == [2, 3]


def test_old_request_schema_ignores_optional_segment_lengths():
    class OldRequest(msgspec.Struct, tag="LookupRequestMsg"):
        lookup_id: str
        hashes: list[int]
        offsets: list[int]
        request_configs: dict | None = None
        epoch: int = 0

    encoded = msgspec.msgpack.encode(
        LookupRequestMsg("r", [11, 22], [2, 4], chunk_lengths=[2, 3])
    )
    decoded = msgspec.msgpack.decode(encoded, type=OldRequest)
    assert decoded.lookup_id == "r" and decoded.offsets == [2, 4]
