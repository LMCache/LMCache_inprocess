# SPDX-License-Identifier: Apache-2.0
# Standard
from asyncio import CancelledError
from concurrent.futures import Future
from typing import Any, Awaitable, Callable
import asyncio
import itertools

# First Party
from lmcache.inprocess.v1.storage_backend.job_executor.base_executor import (
    BaseJobExecutor,
)

_SENTINEL = object()


class AsyncPQExecutor(BaseJobExecutor):
    """Execute async functions with a priority queue and using event loop"""

    def __init__(self, loop: asyncio.AbstractEventLoop, max_workers: int = 4):
        max_size = 0  # infinite
        self.loop = loop
        # (priority, time_id, fn, args, kwargs, done_future)
        self._queue: asyncio.PriorityQueue[
            tuple[
                int,
                int,
                Callable[..., Awaitable[Any]] | object,
                Any,
                dict[str, Any],
                asyncio.Future[Any] | None,
            ]
        ] = asyncio.PriorityQueue(maxsize=max_size)
        # counter breaks ties for equal priority items (FCFS)
        self._counter = itertools.count()
        self.max_workers = max_workers
        # we don't use asyncio.create_task so that PQ executor can be invoked
        # from sync code
        self._workers: list[Future] = [
            asyncio.run_coroutine_threadsafe(self._worker(), loop)
            for _ in range(max_workers)
        ]
        self._closed = False
        self._force_shutdown = False
        self._shutdown_task: asyncio.Task[None] | None = None

    async def submit_job(
        self,
        fn: Callable[..., Awaitable[Any]],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if self._closed:
            raise RuntimeError("Executor is shut down")
        # Assign highest priority by default
        priority = kwargs.pop("priority", 0)
        done: asyncio.Future[Any] = self.loop.create_future()
        await self._queue.put((priority, next(self._counter), fn, args, kwargs, done))
        return await done

    async def _worker(self):
        while True:
            try:
                item = await self._queue.get()
            except GeneratorExit:
                # GeneratorExit means the generator/coroutine is being closed,
                # likely during interpreter shutdown.
                # Just exit without calling task_done()
                break
            except CancelledError:
                # Task cancellation, we should exit cleanly
                break
            except Exception:
                # Any other exception, break the loop
                break

            # Detect sentinel both as raw object and wrapped tuple
            if item is _SENTINEL or (
                isinstance(item, tuple) and len(item) >= 3 and item[2] is _SENTINEL
            ):
                self._queue.task_done()
                break

            _, _, fn, args, kwargs, done = item
            job = None
            try:
                job = asyncio.ensure_future(fn(*args, **kwargs))
                result = await asyncio.shield(job)
                if not done.done():
                    done.set_result(result)
            except CancelledError:
                if not done.done():
                    done.cancel()
                # A cancelled job must not stop this worker. A cancellation
                # of the worker itself must also cancel its shielded job.
                if self._force_shutdown or (job is not None and not job.cancelled()):
                    if job is not None:
                        job.cancel()
                    raise
            except Exception as e:
                if not done.done():
                    done.set_exception(e)
            finally:
                # decrement task count
                # join needs to wait until task count is zero
                self._queue.task_done()

    async def shutdown_async(self, wait: bool = True) -> None:
        """Close once; waiting callers share the same protected shutdown task."""
        if self._shutdown_task is None:
            self._closed = True
            self._shutdown_task = self.loop.create_task(self._shutdown_impl(wait))
        await asyncio.shield(self._shutdown_task)

    async def _shutdown_impl(self, wait: bool) -> None:
        if wait:
            # Once submissions are blocked, all queued jobs must finish before
            # inserting sentinels, regardless of their integer priorities.
            await self._queue.join()
            for _ in range(self.max_workers):
                await self._queue.put(
                    (0, next(self._counter), _SENTINEL, None, {}, None)
                )
            await self._queue.join()
        else:
            self._force_shutdown = True
            for fut in self._workers:
                if not fut.done():
                    fut.cancel()
            while not self._queue.empty():
                _, _, _, _, _, done = self._queue.get_nowait()
                if done is not None and not done.done():
                    done.cancel()
                self._queue.task_done()

        await asyncio.gather(
            *[asyncio.wrap_future(fut, loop=self.loop) for fut in self._workers],
            return_exceptions=True,
        )

    def shutdown(self, wait: bool = True) -> None:
        """Sync shutdown — blocks the calling thread until shutdown is complete."""
        future = asyncio.run_coroutine_threadsafe(self.shutdown_async(wait), self.loop)
        if wait:
            # Propagate exceptions if any
            future.result()


class AsyncPQThreadPoolExecutor(AsyncPQExecutor):
    """Execute sync functions with a priority queue and using threadpool"""

    def __init__(self, loop: asyncio.AbstractEventLoop, max_workers: int = 4):
        max_size = 0  # infinite
        self.loop = loop
        self._queue: asyncio.PriorityQueue[
            tuple[
                int,
                int,
                Callable[..., Any] | object,
                Any,
                dict[str, Any],
                asyncio.Future[Any] | None,
            ]
        ] = asyncio.PriorityQueue(maxsize=max_size)
        # counter breaks ties for equal priority items (FCFS)
        self._counter = itertools.count()
        self.max_workers = max_workers
        self._workers = []
        for _ in range(max_workers):
            self._workers.append(
                asyncio.run_coroutine_threadsafe(self._worker(), self.loop)
            )
        self._closed = False
        self._force_shutdown = False
        self._shutdown_task: asyncio.Task[None] | None = None

    async def _worker(self):
        while True:
            try:
                item = await self._queue.get()
            except GeneratorExit:
                # GeneratorExit means the generator/coroutine is being closed,
                # likely during interpreter shutdown.
                # Just exit without calling task_done()
                break
            except CancelledError:
                # Task cancellation, we should exit cleanly
                break
            except Exception:
                # Any other exception, break the loop
                break

            # Detect sentinel both as raw object and wrapped tuple
            if item is _SENTINEL or (
                isinstance(item, tuple) and len(item) >= 3 and item[2] is _SENTINEL
            ):
                self._queue.task_done()
                break

            _, _, fn, args, kwargs, done = item
            job = None
            try:
                job = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
                result = await asyncio.shield(job)
                if not done.done():
                    done.set_result(result)
            except CancelledError:
                if not done.done():
                    done.cancel()
                # A cancelled job must not stop this worker. A cancellation
                # of the worker itself must also cancel its shielded job.
                if self._force_shutdown or (job is not None and not job.cancelled()):
                    if job is not None:
                        job.cancel()
                    raise
            except Exception as e:
                if not done.done():
                    done.set_exception(e)
            finally:
                # decrement task count
                # join needs to wait until task count is zero
                self._queue.task_done()
