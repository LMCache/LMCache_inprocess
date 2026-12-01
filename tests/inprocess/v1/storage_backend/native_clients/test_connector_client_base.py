# SPDX-License-Identifier: Apache-2.0
"""
ConnectorClientBase must complete every future it registers: a completion that
the event-loop thread could drain between submit_*() and the registration of
the Python future (*_sync methods) is not lost, and no call waits on a client
that was closed or whose drain failed.

_FakeNative completes every request on submit and waits up to 50 ms for the loop
thread to drain it before returning the id, which forces that interleaving.
"""

# Standard
from typing import Any, Callable, Iterator
import asyncio
import concurrent.futures
import itertools
import os
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.storage_backend.native_clients.connector_client_base import (
    ConnectorClientBase,
)

TIMEOUT = 5


class _FakeNative:
    def __init__(self) -> None:
        # A pipe stands in for the native client's eventfd.
        self._rfd, self._wfd = os.pipe()
        os.set_blocking(self._rfd, False)
        self._ids = itertools.count(1)
        self._done: list[tuple[int, bool, str, list[bool]]] = []
        self._lock = threading.Lock()
        self._drained = threading.Condition(self._lock)
        # Set to make the request stay in flight forever.
        self.never_complete = False
        # Set to make drain_completions() raise.
        self.fail_drain = False
        # submit_*() sets `in_submit` and returns once `submit_gate` is set.
        self.in_submit = threading.Event()
        self.submit_gate = threading.Event()
        self.submit_gate.set()
        self.closed = False

    def event_fd(self) -> int:
        return self._rfd

    def _submit(self, n: int) -> int:
        fid = next(self._ids)
        self.in_submit.set()
        assert self.submit_gate.wait(TIMEOUT)
        if self.never_complete:
            return fid
        with self._lock:
            self._done.append((fid, True, "", [False] * n))
        os.write(self._wfd, b"\0")
        # Give the loop thread a chance to drain before the id is returned.
        with self._drained:
            self._drained.wait_for(
                lambda: all(d[0] != fid for d in self._done), timeout=0.05
            )
        return fid

    def submit_batch_exists(self, keys: list[str]) -> int:
        return self._submit(len(keys))

    def submit_batch_get(self, keys: list[str], bufs: list[memoryview]) -> int:
        return self._submit(len(keys))

    def submit_batch_set(self, keys: list[str], bufs: list[memoryview]) -> int:
        return self._submit(len(keys))

    def drain_completions(self) -> list[tuple[int, bool, str, list[bool]]]:
        try:
            os.read(self._rfd, 4096)
        except BlockingIOError:
            # NOTE: nothing left to read; the wake-up was already consumed.
            pass
        if self.fail_drain:
            raise RuntimeError("drain failed")
        with self._drained:
            items, self._done = self._done, []
            self._drained.notify_all()
        return items

    def close(self) -> None:
        self.closed = True
        os.close(self._rfd)
        os.close(self._wfd)


def _call(fn: Callable[..., Any], *args: Any) -> Any:
    """Run a blocking client call on a daemon thread.

    A call that never returns fails the test with TimeoutError instead of
    blocking the interpreter at exit.
    """
    result: concurrent.futures.Future = concurrent.futures.Future()

    def run() -> None:
        try:
            result.set_result(fn(*args))
        except BaseException as e:
            result.set_exception(e)

    threading.Thread(target=run, daemon=True).start()
    return result.result(timeout=TIMEOUT)


@pytest.fixture
def client() -> Iterator[ConnectorClientBase]:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    ready: concurrent.futures.Future = concurrent.futures.Future()
    loop.call_soon_threadsafe(
        lambda: ready.set_result(ConnectorClientBase(_FakeNative(), loop))
    )
    client = ready.result(TIMEOUT)
    yield client
    closed: concurrent.futures.Future = concurrent.futures.Future()

    def close() -> None:
        client.close()
        if not client._client.closed:
            client._client.close()
        closed.set_result(None)

    loop.call_soon_threadsafe(close)
    closed.result(TIMEOUT)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=TIMEOUT)
    loop.close()


def test_sync_calls_survive_forced_race(client: ConnectorClientBase) -> None:
    for i in range(5):
        assert _call(client.batch_exists_sync, [f"k{i}", "x"]) == [False, False]
        buf = memoryview(bytearray(1))
        assert _call(client.batch_get_sync, [f"k{i}"], [buf]) is None
        assert _call(client.batch_set_sync, [f"k{i}"], [buf]) is None


def test_async_path_unchanged(client: ConnectorClientBase) -> None:
    fut = asyncio.run_coroutine_threadsafe(
        client.batch_exists(["a", "b", "c"]), client.loop
    )
    assert fut.result(TIMEOUT) == [False, False, False]


def test_close_during_sync_submit_fails_the_call(client: ConnectorClientBase) -> None:
    native: _FakeNative = client._client
    native.never_complete = True
    native.submit_gate.clear()
    native.in_submit.clear()

    outcome: concurrent.futures.Future = concurrent.futures.Future()

    def call() -> None:
        try:
            outcome.set_result(client.batch_exists_sync(["k"]))
        except Exception as e:
            outcome.set_exception(e)

    threading.Thread(target=call, daemon=True).start()
    assert native.in_submit.wait(TIMEOUT)
    # close() arrives on the loop thread while the request is submitted but
    # its future is not registered yet.
    closed: concurrent.futures.Future = concurrent.futures.Future()
    client.loop.call_soon_threadsafe(lambda: closed.set_result(client.close()))
    concurrent.futures.wait([closed], timeout=0.2)
    native.submit_gate.set()

    with pytest.raises(RuntimeError, match="Client closed"):
        outcome.result(timeout=TIMEOUT)
    closed.result(timeout=TIMEOUT)


@pytest.mark.parametrize("op", ["exists", "get", "set"])
def test_sync_call_after_close_raises(client: ConnectorClientBase, op: str) -> None:
    client._client.never_complete = True
    _call(client.close)
    buf = memoryview(bytearray(1))
    with pytest.raises(RuntimeError, match="Client closed"):
        if op == "exists":
            _call(client.batch_exists_sync, ["k"])
        elif op == "get":
            _call(client.batch_get_sync, ["k"], [buf])
        else:
            _call(client.batch_set_sync, ["k"], [buf])


def test_async_call_after_close_raises(client: ConnectorClientBase) -> None:
    client._client.never_complete = True
    _call(client.close)
    fut = asyncio.run_coroutine_threadsafe(client.batch_exists(["k"]), client.loop)
    with pytest.raises(RuntimeError, match="Client closed"):
        fut.result(TIMEOUT)


def test_sync_call_after_failed_drain_raises(client: ConnectorClientBase) -> None:
    native: _FakeNative = client._client
    native.fail_drain = True
    # The request in flight when the drain fails is failed with its cause.
    with pytest.raises(RuntimeError, match="drain_completions failed"):
        _call(client.batch_exists_sync, ["k"])
    # Completions are no longer drained, so a later call must not wait.
    native.fail_drain = False
    with pytest.raises(RuntimeError, match="Client closed"):
        _call(client.batch_exists_sync, ["k"])


def test_close_is_idempotent(client: ConnectorClientBase) -> None:
    _call(client.close)
    _call(client.close)
    assert client._client.closed
