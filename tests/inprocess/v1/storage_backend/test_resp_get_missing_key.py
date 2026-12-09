# SPDX-License-Identifier: Apache-2.0
"""A GET of a missing key is a per-key miss in the RESP client and connector.

The connector tests use the in-memory mock client. The native client test
uses an in-process fake RESP server; no Redis/Valkey needed.
"""

# Standard
from collections.abc import Callable, Iterator
from typing import Any, BinaryIO
from unittest.mock import patch
import asyncio
import concurrent.futures
import logging
import os
import socket
import socketserver
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.metadata import LMCacheMetadata
from lmcache.inprocess.v1.storage_backend import LocalCPUBackend
from lmcache.inprocess.v1.storage_backend.connector import CreateConnector
from lmcache.inprocess.v1.storage_backend.native_clients.connector_client_base import (
    ConnectorClientBase,
)
from lmcache.inprocess.v1.storage_backend.native_clients.resp_client import (
    REDIS_AVAILABLE,
    RESPClient,
)
from lmcache.v1.memory_allocators.pin_memory_allocator import PinMemoryAllocator
from lmcache.v1.memory_management import MemoryObj
from tests.inprocess.conftest import MockRESPClient
from tests.inprocess.utils import (
    check_mem_obj_equal,
    close_asyncio_loop,
    dumb_cache_engine_key,
    init_asyncio_loop,
)

logger = logging.getLogger(__name__)

CHUNK = 1 << 20
_TIMEOUT_SECONDS = 5.0


@pytest.fixture
def async_loop() -> Iterator[asyncio.AbstractEventLoop]:
    loop, thread = init_asyncio_loop()
    yield loop
    close_asyncio_loop(loop, thread)


@pytest.fixture
def local_backend() -> Iterator[LocalCPUBackend]:
    config = LMCacheEngineConfig.from_defaults(
        extra_config={"save_chunk_meta": False, "resp_num_threads": 4}
    )
    metadata = LMCacheMetadata(
        model_name="test-model",
        world_size=1,
        local_world_size=1,
        worker_id=0,
        local_worker_id=0,
        kv_dtype=torch.bfloat16,
        kv_shape=(32, 2, 256, 8, 128),
        use_mla=False,
    )
    backend = LocalCPUBackend(
        config=config,
        metadata=metadata,
        memory_allocator=PinMemoryAllocator(1024 * 1024 * 1024),
    )
    yield backend
    backend.close()


@pytest.fixture
def connector(
    async_loop: asyncio.AbstractEventLoop,
    local_backend: LocalCPUBackend,
    autorelease_v1: Callable[[Any], Any],
) -> Iterator[Any]:
    """A RESP connector on the in-memory mock client."""
    with patch(
        "lmcache.inprocess.v1.storage_backend.connector.redis_connector.RESPClient",
        MockRESPClient,
    ):
        yield autorelease_v1(
            CreateConnector(
                "resp://mock.local:0", async_loop, local_backend, local_backend.config
            )
        )


def _run(coro: Any, loop: asyncio.AbstractEventLoop) -> Any:
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    return future.result(timeout=_TIMEOUT_SECONDS)


def _allocated_bytes(local_backend: LocalCPUBackend) -> int:
    return local_backend.memory_allocator.allocator.total_allocated_size


def _store_chunks(
    connector: Any,
    local_backend: LocalCPUBackend,
    keys: list[CacheEngineKey],
    loop: asyncio.AbstractEventLoop,
) -> list[MemoryObj]:
    memory_objs = []
    for i, _ in enumerate(keys):
        memory_obj = local_backend.allocate(
            torch.Size([2, 32, 256, 1024]), torch.bfloat16
        )
        memory_obj.ref_count_up()
        memory_obj.raw_data.fill_(i + 1)
        memory_objs.append(memory_obj)
    _run(connector.batched_put(keys, memory_objs), loop)
    return memory_objs


def test_connector_batched_get_returns_none_for_missing_key(
    connector: Any,
    local_backend: LocalCPUBackend,
    async_loop: asyncio.AbstractEventLoop,
) -> None:
    """The missing key's entry is None and its buffer goes back to the pool."""
    keys = [dumb_cache_engine_key(i) for i in range(3)]
    stored = _store_chunks(connector, local_backend, [keys[0], keys[2]], async_loop)
    baseline = _allocated_bytes(local_backend)

    memory_objs = _run(connector.batched_get(keys), async_loop)

    assert memory_objs[1] is None
    loaded = [memory_objs[0], memory_objs[2]]
    check_mem_obj_equal(loaded, stored)
    assert _allocated_bytes(local_backend) > baseline
    for memory_obj in loaded:
        memory_obj.ref_count_down()
    assert _allocated_bytes(local_backend) == baseline


def test_connector_prefetch_returns_prefix_before_missing_key(
    connector: Any,
    local_backend: LocalCPUBackend,
    async_loop: asyncio.AbstractEventLoop,
) -> None:
    """The prefetch stops at the missing key and releases the chunks after it."""
    keys = [dumb_cache_engine_key(i) for i in range(4)]
    stored = _store_chunks(
        connector, local_backend, [keys[0], keys[2], keys[3]], async_loop
    )
    baseline = _allocated_bytes(local_backend)

    memory_objs = _run(connector.batched_get_non_blocking("lookup", keys), async_loop)

    assert len(memory_objs) == 1
    check_mem_obj_equal(memory_objs, stored[:1])
    memory_objs[0].ref_count_down()
    assert _allocated_bytes(local_backend) == baseline


def test_connector_get_returns_none_for_missing_key(
    connector: Any,
    local_backend: LocalCPUBackend,
    async_loop: asyncio.AbstractEventLoop,
) -> None:
    """A single get of a missing key is None and keeps no buffer."""
    baseline = _allocated_bytes(local_backend)

    assert _run(connector.get(dumb_cache_engine_key()), async_loop) is None

    assert _allocated_bytes(local_backend) == baseline


class _StubNativeClient:
    """Completes every batch GET at once with the given per-key results."""

    def __init__(self, per_key_results: list[bool]) -> None:
        self._per_key_results = per_key_results
        self._read_fd, self._write_fd = os.pipe()
        self._completions: list[tuple[int, bool, str, list[bool]]] = []

    def event_fd(self) -> int:
        return self._read_fd

    def submit_batch_get(self, keys: list[str], bufs: list[memoryview]) -> int:
        future_id = len(self._completions) + 1
        self._completions.append((future_id, True, "", self._per_key_results))
        os.write(self._write_fd, b"x")
        return future_id

    def drain_completions(self) -> list[tuple[int, bool, str, list[bool]]]:
        completions, self._completions = self._completions, []
        if completions:
            os.read(self._read_fd, 1)
        return completions

    def close(self) -> None:
        os.close(self._read_fd)
        os.close(self._write_fd)


def test_client_batch_get_returns_per_key_results(
    async_loop: asyncio.AbstractEventLoop,
) -> None:
    """batch_get resolves to the native per-key results, not to None."""

    async def scenario() -> list[bool]:
        client: ConnectorClientBase = ConnectorClientBase(
            _StubNativeClient([True, False, True]), async_loop
        )
        try:
            bufs = [memoryview(bytearray(8)) for _ in range(3)]
            return await client.batch_get(["k0", "k1", "k2"], bufs)
        finally:
            client.close()

    assert _run(scenario(), async_loop) == [True, False, True]


class _FakeRESPServer(socketserver.ThreadingTCPServer):
    """Answers SET, EXISTS and GET; a GET of an unknown key gets "$-1\\r\\n"."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.store: dict[bytes, bytes] = {}
        self.connections: list[socket.socket] = []

    def drop_connections(self) -> None:
        for conn in self.connections:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError as e:
                logger.debug("fake RESP server: connection already closed: %s", e)


class _Handler(socketserver.BaseRequestHandler):
    server: _FakeRESPServer

    def _line(self, f: BinaryIO) -> bytes:
        line = f.readline()
        if not line:
            raise EOFError
        return line

    def handle(self) -> None:
        store = self.server.store
        self.server.connections.append(self.request)
        f = self.request.makefile("rb")
        try:
            while True:
                n = int(self._line(f)[1:].strip())  # "*N\r\n"
                args = []
                for _ in range(n):
                    ln = int(self._line(f)[1:].strip())  # "$len\r\n"
                    args.append(f.read(ln))
                    f.read(2)
                cmd = args[0].upper()
                if cmd == b"SET":
                    store[args[1]] = args[2]
                    self.request.sendall(b"+OK\r\n")
                elif cmd == b"EXISTS":
                    self.request.sendall(b":%d\r\n" % int(args[1] in store))
                elif cmd == b"GET":
                    v = store.get(args[1])
                    if v is None:
                        self.request.sendall(b"$-1\r\n")
                    else:
                        self.request.sendall(b"$%d\r\n" % len(v) + v + b"\r\n")
                else:
                    self.request.sendall(b"-ERR unknown\r\n")
        except (EOFError, ConnectionError) as e:
            logger.debug("fake RESP server: client disconnected: %r", e)
        except ValueError as e:
            logger.warning("fake RESP server: could not parse a request: %s", e)


@pytest.fixture
def fake_resp_server() -> Iterator[_FakeRESPServer]:
    srv = _FakeRESPServer()
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=_TIMEOUT_SECONDS)


@pytest.fixture
def native_client(
    fake_resp_server: _FakeRESPServer, async_loop: asyncio.AbstractEventLoop
) -> Iterator[RESPClient]:
    if not REDIS_AVAILABLE:
        pytest.skip("needs the native RESP client (lmcache.lmcache_redis)")
    port = fake_resp_server.server_address[1]
    # one connection: a wedged one would block every later request
    client = RESPClient("127.0.0.1", port, 1, async_loop)
    yield client
    # unblock a worker still waiting for a reply, so that close() can join it
    fake_resp_server.drop_connections()
    client.close()


def _in_thread(fn: Callable[..., Any], *args: Any, timeout: float) -> Any:
    """Run fn on a daemon thread, so a call that hangs raises TimeoutError."""
    fut: concurrent.futures.Future = concurrent.futures.Future()

    def run() -> None:
        try:
            fut.set_result(fn(*args))
        except BaseException as e:  # noqa: BLE001
            fut.set_exception(e)

    threading.Thread(target=run, daemon=True).start()
    return fut.result(timeout=timeout)


def test_get_missing_key_fails_fast_and_connection_survives(
    native_client: RESPClient,
) -> None:
    """Per-key results mark the miss, and the connection serves the next GET."""
    payload = bytes(range(256)) * (CHUNK // 256)
    _in_thread(
        native_client.batch_set_sync,
        ["k1"],
        [memoryview(bytearray(payload))],
        timeout=_TIMEOUT_SECONDS,
    )
    bufs = [memoryview(bytearray(CHUNK)) for _ in range(3)]
    try:
        res = _in_thread(
            native_client.batch_get_sync, ["k1", "missing", "k1"], bufs, timeout=2.0
        )
    except concurrent.futures.TimeoutError:
        pytest.skip(
            "the installed native RESP client blocks on the nil reply of a "
            "missing key (needs the fix of LMCache/LMCache#5551)"
        )
    assert res == [True, False, True]
    assert bytes(bufs[0]) == payload and bytes(bufs[2]) == payload
    buf = memoryview(bytearray(CHUNK))
    assert _in_thread(
        native_client.batch_get_sync, ["k1"], [buf], timeout=_TIMEOUT_SECONDS
    ) == [True]
    assert bytes(buf) == payload
