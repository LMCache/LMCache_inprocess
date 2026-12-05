# SPDX-License-Identifier: Apache-2.0
# Standard
import asyncio
import threading

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.storage_backend.job_executor.pq_executor import (
    AsyncPQExecutor,
    AsyncPQThreadPoolExecutor,
)


@pytest.mark.parametrize("executor_type", [AsyncPQExecutor, AsyncPQThreadPoolExecutor])
def test_shutdown_drains_and_rejects_new_work(executor_type):
    async def run():
        loop = asyncio.get_running_loop()
        executor = executor_type(loop, max_workers=1)
        entered = threading.Event()
        release = threading.Event()

        def sync_job(value):
            entered.set()
            assert release.wait(3)
            return value

        async def async_job(value):
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.001)
            return value

        job = async_job if executor_type is AsyncPQExecutor else sync_job
        first = asyncio.create_task(executor.submit_job(job, 1))
        while not entered.is_set():
            await asyncio.sleep(0.001)
        second = asyncio.create_task(executor.submit_job(job, 2, priority=2**40))
        await asyncio.sleep(0)
        close1 = asyncio.create_task(executor.shutdown_async())
        close2 = asyncio.create_task(executor.shutdown_async())
        await asyncio.sleep(0.01)
        assert not close1.done()
        with pytest.raises(RuntimeError, match="shut down"):
            await executor.submit_job(job, 3)
        release.set()
        assert await asyncio.wait_for(asyncio.gather(first, second), 3) == [1, 2]
        await asyncio.wait_for(asyncio.gather(close1, close2), 3)

    asyncio.run(run())


@pytest.mark.parametrize("executor_type", [AsyncPQExecutor, AsyncPQThreadPoolExecutor])
def test_cancelled_submitter_does_not_kill_worker(executor_type):
    async def run():
        executor = executor_type(asyncio.get_running_loop(), max_workers=1)
        entered = threading.Event()
        release = threading.Event()

        def sync_job():
            entered.set()
            assert release.wait(3)
            return 1

        async def async_job():
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.001)
            return 1

        job = async_job if executor_type is AsyncPQExecutor else sync_job
        task = asyncio.create_task(executor.submit_job(job))
        while not entered.is_set():
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        assert await asyncio.wait_for(executor.submit_job(job), 3) == 1
        await asyncio.wait_for(executor.shutdown_async(), 3)

    asyncio.run(run())


def test_s3_close_awaits_async_shutdown():
    pytest.importorskip("awscrt")
    # First Party
    from lmcache.inprocess.v1.storage_backend.connector.s3_connector import S3Connector

    async def run():
        connector = S3Connector.__new__(S3Connector)
        connector.pq_executor = AsyncPQExecutor(asyncio.get_running_loop())
        await asyncio.wait_for(connector.close(), 3)

    asyncio.run(run())


def test_nonwaiting_shutdown_cancels_jobs():
    async def run():
        executor = AsyncPQExecutor(asyncio.get_running_loop(), max_workers=1)
        started = asyncio.Event()

        async def job():
            started.set()
            await asyncio.Event().wait()

        first = asyncio.create_task(executor.submit_job(job))
        await started.wait()
        second = asyncio.create_task(executor.submit_job(job))
        await asyncio.sleep(0)
        await asyncio.wait_for(executor.shutdown_async(wait=False), 3)
        results = await asyncio.wait_for(
            asyncio.gather(first, second, return_exceptions=True), 3
        )
        assert all(isinstance(result, asyncio.CancelledError) for result in results)

    asyncio.run(run())


def test_cancelled_shutdown_can_be_awaited_again():
    async def run():
        executor = AsyncPQExecutor(asyncio.get_running_loop(), max_workers=1)
        started = asyncio.Event()
        release = asyncio.Event()

        async def job():
            started.set()
            await release.wait()

        pending = asyncio.create_task(executor.submit_job(job))
        await started.wait()
        closing = asyncio.create_task(executor.shutdown_async())
        await asyncio.sleep(0)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        release.set()
        await pending
        await asyncio.wait_for(executor.shutdown_async(), 3)

    asyncio.run(run())


def test_remote_backend_propagates_close_error():
    # First Party
    from lmcache.inprocess.v1.storage_backend.remote_backend import RemoteBackend

    class FailingConnection:
        async def close(self):
            raise RuntimeError("close failed")

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever)
    thread.start()
    try:
        backend = RemoteBackend.__new__(RemoteBackend)
        backend.loop = loop
        backend.connection = FailingConnection()
        with pytest.raises(RuntimeError, match="close failed"):
            backend.close()
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join()
        loop.close()


@pytest.mark.parametrize("executor_type", [AsyncPQExecutor, AsyncPQThreadPoolExecutor])
def test_cancelled_job_does_not_stop_worker(executor_type):
    async def run():
        executor = executor_type(asyncio.get_running_loop(), max_workers=1)

        def sync_cancel():
            raise asyncio.CancelledError()

        async def async_cancel():
            raise asyncio.CancelledError()

        def sync_success():
            return 42

        async def async_success():
            return 42

        cancelled = async_cancel if executor_type is AsyncPQExecutor else sync_cancel
        success = async_success if executor_type is AsyncPQExecutor else sync_success
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(executor.submit_job(cancelled), 1)
        assert await asyncio.wait_for(executor.submit_job(success), 1) == 42
        await asyncio.wait_for(executor.shutdown_async(), 1)

    asyncio.run(run())
