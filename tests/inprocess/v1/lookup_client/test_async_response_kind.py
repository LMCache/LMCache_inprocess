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
    result = msgspec.msgpack.decode(msgspec.msgpack.encode(raw), type=LookupResponseMsg)
    assert result.kind == "" and result.epoch == 0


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
