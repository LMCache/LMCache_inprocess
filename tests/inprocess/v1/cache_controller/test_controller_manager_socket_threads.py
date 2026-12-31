# SPDX-License-Identifier: Apache-2.0
"""Tests for the threads that touch the controller manager's ZMQ sockets.

ZMQ sockets are not thread-safe. The ``*_socket_has_pending`` gauges are read
from whichever thread serves the metrics scrape, so they must report a value
recorded by the receive loops instead of querying the sockets themselves. The
health check runs on its own thread, so it must hand the closing of a worker's
socket to the loop that uses the sockets.
"""

# Standard
from collections.abc import Callable, Iterator
from unittest import mock
import asyncio
import concurrent.futures
import logging
import threading
import time

# Third Party
import msgspec
import pytest
import zmq

# First Party
from lmcache.inprocess.v1.cache_controller import controller_manager
from lmcache.inprocess.v1.cache_controller.controller_manager import (
    LMCacheControllerManager,
)
from lmcache.inprocess.v1.cache_controller.message import DeRegisterMsg, RegisterMsg
from lmcache.inprocess.v1.cache_controller.observability import PrometheusLogger
from tests.inprocess.utils import LoopThread

HEALTH_CHECK_INTERVAL = 0.1
WAIT_TIMEOUT = 20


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


class _ListHandler(logging.Handler):
    """Collects records; lmcache loggers do not propagate to caplog."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def errors(self) -> list[str]:
        return [r.getMessage() for r in self.records if r.levelno == logging.ERROR]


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


def _deregister_msg(worker_id: int) -> DeRegisterMsg:
    return DeRegisterMsg(instance_id="i", worker_id=worker_id, ip="127.0.0.1", port=1)


def _wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT_TIMEOUT
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


def _start_all_on(
    manager: LMCacheControllerManager, loop_thread: LoopThread
) -> concurrent.futures.Future:
    """Run start_all() on the loop thread and return once it has started."""
    start_all = asyncio.run_coroutine_threadsafe(manager.start_all(), loop_thread.loop)
    asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop_thread.loop).result(
        WAIT_TIMEOUT
    )
    return start_all


async def _cancel_other_tasks() -> None:
    """Cancel the other tasks of the running loop and wait for them to end."""
    tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def _register_timed_out_worker(manager: LMCacheControllerManager) -> None:
    """Register a worker; with a worker timeout of 0 the health check finds
    it timed out on every pass."""
    asyncio.run(
        manager.handle_worker_req_message(
            RegisterMsg(
                instance_id="i",
                worker_id=0,
                ip="127.0.0.1",
                port=1,
                peer_init_url=None,
            )
        )
    )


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


@pytest.fixture
def health_checked_manager() -> Iterator[LMCacheControllerManager]:
    """Create a controller manager whose health check thread is running."""
    manager = LMCacheControllerManager(
        controller_urls={"pull": "127.0.0.1:0", "reply": "127.0.0.1:0"},
        health_check_interval=HEALTH_CHECK_INTERVAL,  # type: ignore[arg-type]
        lmcache_worker_timeout=0,
    )

    yield manager

    asyncio.run_coroutine_threadsafe(_cancel_other_tasks(), manager.loop).result(
        WAIT_TIMEOUT
    )
    manager.loop.call_soon_threadsafe(manager.loop.stop)
    manager.thread.join(timeout=10)
    manager.loop.close()
    manager.close()


@pytest.fixture
def deregister_threads(
    health_checked_manager: LMCacheControllerManager,
) -> Iterator[list[int]]:
    """Replace the deregistration with a recorder of the threads it runs on."""
    thread_ids: list[int] = []

    async def deregister(msg: DeRegisterMsg) -> None:
        thread_ids.append(threading.get_ident())

    with mock.patch.object(
        health_checked_manager.reg_controller, "deregister", deregister
    ):
        yield thread_ids


@pytest.fixture
def loop_thread() -> Iterator[LoopThread]:
    """An event loop on its own thread, as the one that runs ``start_all()``
    is in a process that embeds the controller."""
    lt = LoopThread()
    yield lt
    if not lt.loop.is_closed():
        lt.close()


@pytest.fixture
def manager_log() -> Iterator[_ListHandler]:
    handler = _ListHandler()
    controller_manager.logger.addHandler(handler)
    yield handler
    controller_manager.logger.removeHandler(handler)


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


def test_scrapes_do_not_stall_the_pull_loop(
    manager: LMCacheControllerManager, loop_thread: LoopThread
) -> None:
    """With real sockets: every pushed message is handled while another thread
    scrapes the gauges.

    Reading ``ZMQ_EVENTS`` consumes the socket's wake-up. When the gauges read
    it from the scrape thread, a read that landed between a message's arrival
    and the loop's wake-up left the receive loop waiting with messages queued.
    """
    num_messages = 100
    handled: list[int] = []

    async def record(msg: DeRegisterMsg) -> None:
        handled.append(msg.worker_id)

    pull_socket = manager.controller_pull_socket
    endpoint = pull_socket.getsockopt_string(zmq.LAST_ENDPOINT)  # type: ignore[attr-defined]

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
        deadline = time.monotonic() + WAIT_TIMEOUT
        while len(handled) < num_messages and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        scraping.clear()
        scraper.join(timeout=5)
        receive.cancel()
        # Let the cancellation reach the receive loop before its loop stops.
        concurrent.futures.wait([receive], timeout=5)
        push_socket.close(0)
        push_context.term()
        patch.stop()

    assert handled == list(range(num_messages))


def test_health_check_deregisters_directly_before_start_all(
    health_checked_manager: LMCacheControllerManager, deregister_threads: list[int]
) -> None:
    """Before start_all() runs, no loop uses the sockets."""
    _register_timed_out_worker(health_checked_manager)

    _wait_until(lambda: len(deregister_threads) > 0)

    assert set(deregister_threads) == {health_checked_manager.thread.ident}


def test_health_check_deregisters_on_the_start_all_loop(
    health_checked_manager: LMCacheControllerManager,
    deregister_threads: list[int],
    loop_thread: LoopThread,
) -> None:
    """A worker's socket is closed by the loop that uses the sockets, not by
    the health check's thread."""
    start_all = _start_all_on(health_checked_manager, loop_thread)
    try:
        _register_timed_out_worker(health_checked_manager)

        _wait_until(lambda: len(deregister_threads) > 0)

        assert set(deregister_threads) == {loop_thread.thread.ident}
    finally:
        start_all.cancel()
        concurrent.futures.wait([start_all], timeout=5)


def test_health_check_deregisters_directly_after_start_all_ends(
    health_checked_manager: LMCacheControllerManager,
    deregister_threads: list[int],
    loop_thread: LoopThread,
) -> None:
    """Once start_all() has ended, its loop no longer uses the sockets, even
    if it is still running."""
    start_all = _start_all_on(health_checked_manager, loop_thread)
    start_all.cancel()
    concurrent.futures.wait([start_all], timeout=5)
    # The cancelled start_all() has unwound once the loop gets to this.
    asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop_thread.loop).result(
        WAIT_TIMEOUT
    )
    _register_timed_out_worker(health_checked_manager)

    _wait_until(lambda: len(deregister_threads) > 0)

    assert set(deregister_threads) == {health_checked_manager.thread.ident}


def test_health_check_deregisters_directly_after_the_socket_loop_stops(
    health_checked_manager: LMCacheControllerManager,
    deregister_threads: list[int],
    loop_thread: LoopThread,
) -> None:
    """The health check does not wait on a loop that has stopped."""
    _start_all_on(health_checked_manager, loop_thread)
    loop_thread.loop.call_soon_threadsafe(loop_thread.loop.stop)
    loop_thread.thread.join(timeout=10)
    try:
        _register_timed_out_worker(health_checked_manager)

        _wait_until(lambda: len(deregister_threads) > 0)

        assert set(deregister_threads) == {health_checked_manager.thread.ident}
    finally:
        # End the suspended start_all() before its loop is closed.
        loop_thread.loop.run_until_complete(_cancel_other_tasks())


def test_health_check_does_not_hang_on_a_busy_socket_loop(
    health_checked_manager: LMCacheControllerManager,
    deregister_threads: list[int],
    loop_thread: LoopThread,
    manager_log: _ListHandler,
) -> None:
    """A deregistration that the socket loop does not get to is given up after
    the health check interval and tried again on the next pass."""
    start_all = _start_all_on(health_checked_manager, loop_thread)
    blocked = threading.Event()
    release = threading.Event()

    def block() -> None:
        blocked.set()
        release.wait(WAIT_TIMEOUT)

    loop_thread.loop.call_soon_threadsafe(block)
    try:
        assert blocked.wait(WAIT_TIMEOUT)
        _register_timed_out_worker(health_checked_manager)

        # Two passes time out: the health check is still running after the
        # first one.
        _wait_until(lambda: len(manager_log.errors()) >= 2)
        assert all("TimeoutError" in error for error in manager_log.errors())
        assert deregister_threads == []

        release.set()
        _wait_until(lambda: len(deregister_threads) > 0)
        assert set(deregister_threads) == {loop_thread.thread.ident}
    finally:
        release.set()
        start_all.cancel()
        concurrent.futures.wait([start_all], timeout=5)


def test_health_check_survives_a_failed_deregistration(
    health_checked_manager: LMCacheControllerManager, manager_log: _ListHandler
) -> None:
    """An error raised by one deregistration does not end the health check."""
    calls: list[int] = []

    async def deregister(msg: DeRegisterMsg) -> None:
        calls.append(msg.worker_id)
        if len(calls) == 1:
            raise RuntimeError("Event loop is closed")

    with mock.patch.object(
        health_checked_manager.reg_controller, "deregister", deregister
    ):
        _register_timed_out_worker(health_checked_manager)

        _wait_until(lambda: len(calls) >= 2)

    assert len(manager_log.errors()) == 1
    assert "Event loop is closed" in manager_log.errors()[0]
