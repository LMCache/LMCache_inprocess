# SPDX-License-Identifier: Apache-2.0
"""Tests for the threads that touch the controller manager's ZMQ sockets.

ZMQ sockets are not thread-safe. The ``*_socket_has_pending`` gauges are read
from whichever thread serves the metrics scrape, so they must report a value
recorded by the receive loops instead of querying the sockets themselves. The
health check runs on its own thread, so it must hand the closing of a worker's
socket to the loop that uses the sockets.
"""

# Standard
from collections.abc import Iterator
from unittest import mock
import asyncio
import threading
import time

# Third Party
import msgspec
import pytest
import zmq

# First Party
from lmcache.inprocess.v1.cache_controller.controller_manager import (
    LMCacheControllerManager,
)
from lmcache.inprocess.v1.cache_controller.message import DeRegisterMsg
from lmcache.inprocess.v1.cache_controller.observability import PrometheusLogger


class _RecordingSocket:
    """Stand-in for a ZMQ socket that records which threads query it.

    ``recv_multipart`` returns the queued batches in order, then raises
    ``asyncio.CancelledError`` to end the receive loop. ``get`` returns the
    queued event masks in order (0 once exhausted) and records the calling
    thread.
    """

    def __init__(
        self, batches: list[list[bytes]] | None = None, events: list[int] | None = None
    ) -> None:
        self._batches = list(batches or [])
        self._events = list(events or [])
        self.get_thread_ids: list[int] = []

    async def recv_multipart(self) -> list[bytes]:
        """Return the next queued batch, or cancel once all are consumed."""
        if not self._batches:
            raise asyncio.CancelledError
        return self._batches.pop(0)

    def get(self, option: int) -> int:
        """Return the next queued event mask and record the calling thread."""
        self.get_thread_ids.append(threading.get_ident())
        return self._events.pop(0) if self._events else 0


def _gauge_value(gauge) -> float:
    """Read a gauge the way a metrics scrape does."""
    return gauge.collect()[0].samples[0].value


def _read_pending_gauges_in_thread() -> tuple[float, float]:
    """Read both has_pending gauges from a separate thread, like a scrape."""
    prometheus_logger = PrometheusLogger.GetInstance()
    values: list[float] = []

    def scrape() -> None:
        values.append(_gauge_value(prometheus_logger.pull_socket_has_pending))
        values.append(_gauge_value(prometheus_logger.reply_socket_has_pending))

    thread = threading.Thread(target=scrape)
    thread.start()
    thread.join()
    return values[0], values[1]


@pytest.fixture
def manager() -> Iterator[LMCacheControllerManager]:
    """Create a controller manager bound to OS-assigned ports."""
    controller_manager = LMCacheControllerManager(
        controller_urls={"pull": "127.0.0.1:0", "reply": "127.0.0.1:0"},
        health_check_interval=0,
        lmcache_worker_timeout=30,
    )
    pull_socket = controller_manager.controller_pull_socket
    reply_socket = controller_manager.controller_reply_socket

    yield controller_manager

    # Tests swap in recording sockets; close the real ones.
    controller_manager.controller_pull_socket = pull_socket
    controller_manager.controller_reply_socket = reply_socket
    controller_manager.close()


def test_scrape_does_not_touch_sockets(manager: LMCacheControllerManager) -> None:
    """Reading the gauges from another thread never queries a socket."""
    pull_socket = _RecordingSocket()
    reply_socket = _RecordingSocket()
    manager.controller_pull_socket = pull_socket
    manager.controller_reply_socket = reply_socket

    assert _read_pending_gauges_in_thread() == (0, 0)

    assert pull_socket.get_thread_ids == []
    assert reply_socket.get_thread_ids == []


def test_pull_loop_refreshes_pending_flag(manager: LMCacheControllerManager) -> None:
    """The PULL loop records the backlog on its own thread after each receive."""
    # One message still queued after the first receive.
    pull_socket = _RecordingSocket(
        batches=[[]],
        events=[zmq.POLLIN],  # type: ignore[attr-defined]
    )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(manager.handle_batched_push_request(pull_socket))

    assert manager.pull_socket_has_pending == 1
    assert _read_pending_gauges_in_thread() == (1, 0)
    assert pull_socket.get_thread_ids == [threading.get_ident()]


def test_reply_loop_refreshes_pending_flag(manager: LMCacheControllerManager) -> None:
    """The ROUTER loop records the backlog on its own thread after each receive."""
    # Frames shorter than [identity, empty, payload] are logged and skipped.
    reply_socket = _RecordingSocket(
        batches=[[b"id"]],
        events=[zmq.POLLIN],  # type: ignore[attr-defined]
    )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(manager.handle_batched_req_request(reply_socket))

    assert manager.reply_socket_has_pending == 1
    assert _read_pending_gauges_in_thread() == (0, 1)
    assert reply_socket.get_thread_ids == [threading.get_ident()]


def _deregister_msg(worker_id: int) -> DeRegisterMsg:
    return DeRegisterMsg(instance_id="i", worker_id=worker_id, ip="127.0.0.1", port=1)


class _LoopThread:
    """An event loop running on its own thread, as the one that runs
    ``start_all()`` does in a process that embeds the controller."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)
        self.loop.close()


def test_scrapes_do_not_stall_the_pull_loop(manager: LMCacheControllerManager) -> None:
    """With real sockets: every pushed message is handled while another thread
    scrapes the gauges.

    Reading ``ZMQ_EVENTS`` consumes the socket's wake-up. When the gauges read
    it from the scrape thread, a read that landed between a message's arrival
    and the loop's wake-up left the receive loop waiting with messages queued.
    """
    num_messages = 200
    handled: list[int] = []

    async def record(msg: DeRegisterMsg) -> None:
        handled.append(msg.worker_id)

    pull_socket = manager.controller_pull_socket
    endpoint = pull_socket.getsockopt_string(zmq.LAST_ENDPOINT)  # type: ignore[attr-defined]

    loop_thread = _LoopThread()
    prometheus_logger = PrometheusLogger.GetInstance()
    scraping = threading.Event()
    scraping.set()

    def scrape() -> None:
        while scraping.is_set():
            _gauge_value(prometheus_logger.pull_socket_has_pending)
            time.sleep(0.001)

    scraper = threading.Thread(target=scrape, daemon=True)
    push_context = zmq.Context()
    push_socket = push_context.socket(zmq.PUSH)  # type: ignore[attr-defined]
    patch = mock.patch.object(manager, "handle_worker_message", record)
    patch.start()
    receive = asyncio.run_coroutine_threadsafe(
        manager.handle_batched_push_request(pull_socket), loop_thread.loop
    )
    scraper.start()
    try:
        push_socket.connect(endpoint)
        for worker_id in range(num_messages):
            push_socket.send(msgspec.msgpack.encode(_deregister_msg(worker_id)))
            time.sleep(0.005)
        deadline = time.monotonic() + 5
        while len(handled) < num_messages and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        scraping.clear()
        scraper.join(timeout=5)
        receive.cancel()
        push_socket.close(0)
        push_context.term()
        loop_thread.stop()
        patch.stop()

    assert handled == list(range(num_messages))


def test_health_check_deregisters_on_the_socket_loop(
    manager: LMCacheControllerManager,
) -> None:
    """A worker's socket is closed by the loop that uses the sockets, not by
    the health check's thread."""
    deregister_threads: list[int] = []

    async def deregister(msg: DeRegisterMsg) -> None:
        deregister_threads.append(threading.get_ident())

    with mock.patch.object(manager.reg_controller, "deregister", deregister):
        # Before start_all() runs, no loop uses the sockets: called directly.
        asyncio.run(manager._deregister_on_socket_loop(_deregister_msg(0)))
        assert deregister_threads == [threading.get_ident()]

        loop_thread = _LoopThread()
        try:
            manager._socket_loop = loop_thread.loop
            asyncio.run(manager._deregister_on_socket_loop(_deregister_msg(1)))
        finally:
            loop_thread.stop()
        assert deregister_threads[1] == loop_thread.thread.ident

        # The socket loop has stopped: do not wait on it forever.
        asyncio.run(manager._deregister_on_socket_loop(_deregister_msg(2)))
        assert deregister_threads[2] == threading.get_ident()


def test_start_all_records_the_socket_loop(manager: LMCacheControllerManager) -> None:
    """start_all() remembers its loop, where the health check sends closes."""

    async def run() -> None:
        task = asyncio.ensure_future(manager.start_all())
        await asyncio.sleep(0.05)
        assert manager._socket_loop is asyncio.get_running_loop()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
