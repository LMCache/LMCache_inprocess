# SPDX-License-Identifier: Apache-2.0
"""A caller that gives up on a job (e.g. its asyncio.wait_for times out) must
not take an executor worker down, and a result nobody receives is released.

CPU only: the executor runs on an event loop in a background thread.
"""

# Standard
from typing import Any, Callable, Coroutine, Iterator
from unittest.mock import MagicMock
import asyncio
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.storage_backend.job_executor.pq_executor import (
    AsyncPQExecutor,
    AsyncPQThreadPoolExecutor,
)
from lmcache.v1.memory_management import MemoryObj

WORKERS = 2
TIMEOUT = 10


class _GatedJob:
    """A job that blocks until `release()` and then returns `result`."""

    def __init__(self, kind: str, loop: asyncio.AbstractEventLoop, result: Any = None):
        self.started = threading.Event()
        self.finished = threading.Event()
        self._loop = loop
        self._result = result
        self._gate_sync = threading.Event()
        self._gate_async = asyncio.Event()
        self.fn: Callable[..., Any] = self._run if kind == "async" else self._run_sync

    def release(self) -> None:
        self._gate_sync.set()
        self._loop.call_soon_threadsafe(self._gate_async.set)

    async def _run(self) -> Any:
        self.started.set()
        await self._gate_async.wait()
        self.finished.set()
        return self._result

    def _run_sync(self) -> Any:
        self.started.set()
        assert self._gate_sync.wait(TIMEOUT)
        self.finished.set()
        return self._result


@pytest.fixture
def loop() -> Iterator[asyncio.AbstractEventLoop]:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop

    async def drain() -> None:
        # Let the workers cancelled by executor.shutdown(wait=False) exit.
        others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        await asyncio.gather(*others, return_exceptions=True)

    asyncio.run_coroutine_threadsafe(drain(), loop).result(timeout=5)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


def _run(
    loop: asyncio.AbstractEventLoop,
    coro: Coroutine[Any, Any, Any],
    timeout: float = TIMEOUT,
) -> Any:
    return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout)


def _make(kind: str, loop: asyncio.AbstractEventLoop) -> AsyncPQExecutor:
    if kind == "async":
        return AsyncPQExecutor(loop, max_workers=WORKERS)
    return AsyncPQThreadPoolExecutor(loop, max_workers=WORKERS)


def _probe(kind: str) -> Callable[..., Any]:
    async def probe() -> str:
        return "ok"

    def probe_sync() -> str:
        return "ok"

    return probe if kind == "async" else probe_sync


async def _started(job: _GatedJob) -> None:
    assert await asyncio.to_thread(job.started.wait, TIMEOUT)


async def _abandon(executor: AsyncPQExecutor, job: _GatedJob) -> None:
    """Start `job`, cancel its caller while it runs, then let it finish."""
    caller = asyncio.ensure_future(executor.submit_job(job.fn))
    await _started(job)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    job.release()
    assert await asyncio.to_thread(job.finished.wait, TIMEOUT)


def _memory_obj() -> tuple[MagicMock, threading.Event]:
    released = threading.Event()
    obj = MagicMock(spec=MemoryObj)
    obj.ref_count_down.side_effect = released.set
    return obj, released


@pytest.mark.parametrize("kind", ["async", "thread"])
def test_cancelled_callers_do_not_kill_workers(
    loop: asyncio.AbstractEventLoop, kind: str
) -> None:
    executor = _make(kind, loop)
    try:
        # More abandoned jobs than workers.
        for _ in range(WORKERS * 2):
            _run(loop, _abandon(executor, _GatedJob(kind, loop)))

        # Workers are still alive: a later job completes.
        assert _run(loop, executor.submit_job(_probe(kind))) == "ok"
    finally:
        executor.shutdown(wait=False)


@pytest.mark.parametrize("kind", ["async", "thread"])
def test_job_of_departed_caller_is_skipped(
    loop: asyncio.AbstractEventLoop, kind: str
) -> None:
    executor = _make(kind, loop)
    queued = _GatedJob(kind, loop)
    try:

        async def scenario() -> Any:
            # Occupy every worker, then queue a job whose caller gives up
            # while it is still waiting in the queue.
            blockers = [_GatedJob(kind, loop) for _ in range(WORKERS)]
            callers = [
                asyncio.ensure_future(executor.submit_job(b.fn)) for b in blockers
            ]
            for b in blockers:
                await _started(b)
            caller = asyncio.ensure_future(executor.submit_job(queued.fn))
            await asyncio.sleep(0)  # let submit_job enqueue it
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller
            for b in blockers:
                b.release()
            await asyncio.gather(*callers)
            # A later job still runs.
            return await executor.submit_job(_probe(kind))

        assert _run(loop, scenario()) == "ok"
        assert not queued.started.is_set()
    finally:
        executor.shutdown(wait=False)


@pytest.mark.parametrize("kind", ["async", "thread"])
def test_exceptions_still_reach_the_caller(
    loop: asyncio.AbstractEventLoop, kind: str
) -> None:
    executor = _make(kind, loop)

    async def boom() -> None:
        raise ValueError("boom")

    def boom_sync() -> None:
        raise ValueError("boom")

    try:
        with pytest.raises(ValueError, match="boom"):
            _run(loop, executor.submit_job(boom if kind == "async" else boom_sync))
        assert _run(loop, executor.submit_job(_probe(kind))) == "ok"
    finally:
        executor.shutdown(wait=False)


@pytest.mark.parametrize("kind", ["async", "thread"])
@pytest.mark.parametrize("batched", [False, True])
def test_result_of_departed_caller_is_released(
    loop: asyncio.AbstractEventLoop, kind: str, batched: bool
) -> None:
    executor = _make(kind, loop)
    obj, released = _memory_obj()
    # A batched get returns one entry per key, None for a miss.
    result = [obj, None] if batched else obj
    try:
        _run(loop, _abandon(executor, _GatedJob(kind, loop, result)))
        assert released.wait(TIMEOUT)
        obj.ref_count_down.assert_called_once_with()
    finally:
        executor.shutdown(wait=False)


@pytest.mark.parametrize("kind", ["async", "thread"])
def test_delivered_result_is_not_released(
    loop: asyncio.AbstractEventLoop, kind: str
) -> None:
    executor = _make(kind, loop)
    obj, _ = _memory_obj()
    job = _GatedJob(kind, loop, obj)
    job.release()
    try:
        assert _run(loop, executor.submit_job(job.fn)) is obj
        obj.ref_count_down.assert_not_called()
    finally:
        executor.shutdown(wait=False)


def test_result_stored_before_cancellation_is_released(
    loop: asyncio.AbstractEventLoop,
) -> None:
    executor = _make("async", loop)
    obj, released = _memory_obj()
    job = _GatedJob("async", loop, obj)
    try:

        async def scenario() -> None:
            caller = asyncio.ensure_future(executor.submit_job(job.fn))
            await _started(job)
            job.release()
            # Yield until the worker has stored the result; the caller is
            # scheduled to resume after this coroutine.
            while not job.finished.is_set():
                await asyncio.sleep(0)
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller

        _run(loop, scenario())
        assert released.wait(TIMEOUT)
        obj.ref_count_down.assert_called_once_with()
    finally:
        executor.shutdown(wait=False)
