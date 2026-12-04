# SPDX-License-Identifier: Apache-2.0
# Standard
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import asyncio

# Third Party
import pytest

pytest.importorskip("awscrt")

# First Party
from lmcache.inprocess.v1.event_manager import PrefetchReleaseQueue
from lmcache.inprocess.v1.storage_backend.connector.s3_connector import S3Connector


def make_connector():
    connector = S3Connector.__new__(S3Connector)
    connector.local_cpu_backend = SimpleNamespace(
        prefetch_release_queue=PrefetchReleaseQueue()
    )
    return connector


@pytest.mark.parametrize("missing", [None, 0, 1, 2])
def test_s3_partial_batch_returns_only_contiguous_prefix(missing):
    connector = make_connector()
    objects = [MagicMock(), MagicMock(), MagicMock()]
    results = list(objects)
    if missing is not None:
        results[missing] = None
    connector.batched_get = AsyncMock(return_value=results)
    result = asyncio.run(connector._batched_get_non_blocking("r", ["a", "b", "c"]))
    assert result == (objects if missing is None else objects[:missing])
    for index, obj in enumerate(objects):
        if missing is not None and index > missing:
            obj.ref_count_down.assert_called_once_with()
        else:
            obj.ref_count_down.assert_not_called()


def test_s3_multiple_gaps_release_each_returned_suffix_reference():
    connector = make_connector()
    repeated = MagicMock()
    connector.batched_get = AsyncMock(return_value=[None, repeated, None, repeated])
    assert asyncio.run(connector._batched_get_non_blocking("r", [1, 2, 3, 4])) == []
    assert repeated.ref_count_down.call_count == 2


def test_s3_suffix_release_error_does_not_skip_other_objects(caplog):
    # Standard
    import logging

    connector = make_connector()
    bad, good = MagicMock(), MagicMock()
    bad.ref_count_down.side_effect = RuntimeError("injected")
    connector.batched_get = AsyncMock(return_value=[None, bad, good])
    with caplog.at_level(logging.WARNING, logger="lmcache"):
        assert asyncio.run(connector._batched_get_non_blocking("r", [1, 2, 3])) == []
    good.ref_count_down.assert_called_once_with()
    assert "Failed to release prefetch reference" in caplog.text
    assert connector.local_cpu_backend.prefetch_release_queue.pending_count() == 1
    bad.ref_count_down.side_effect = None
    assert connector.local_cpu_backend.prefetch_release_queue.retry()
    assert bad.ref_count_down.call_count == 2
    good.ref_count_down.assert_called_once_with()


def test_cpu_backend_close_retries_shared_s3_suffix():
    # First Party
    from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend

    connector = make_connector()
    bad = MagicMock()
    bad.ref_count_down.side_effect = [
        RuntimeError("first"),
        RuntimeError("close"),
        None,
    ]
    connector.batched_get = AsyncMock(return_value=[None, bad])
    assert asyncio.run(connector._batched_get_non_blocking("r", ["a", "b"])) == []
    backend = LocalCPUBackend.__new__(LocalCPUBackend)
    backend.prefetch_release_queue = connector.local_cpu_backend.prefetch_release_queue
    backend.batched_msg_sender = None
    backend.memory_allocator = MagicMock()
    backend.clear = MagicMock()
    with pytest.raises(RuntimeError, match="failed prefetch releases"):
        backend.close()
    backend.memory_allocator.close.assert_not_called()
    backend.close()
    assert bad.ref_count_down.call_count == 3
    backend.memory_allocator.close.assert_called_once_with()


@pytest.mark.parametrize("failure", ["metadata", "download", "launch"])
@pytest.mark.parametrize("fail_release", [False, True])
def test_s3_interrupted_batch_waits_for_download_and_releases(failure, fail_release):
    connector = make_connector()
    connector.connection_disabled = False
    connector.object_size_cache = {}
    connector.meta_shapes = connector.meta_dtypes = connector.meta_fmt = None
    objects = [MagicMock(), MagicMock()]
    for obj in objects:
        obj.get_size.return_value = 4
    if fail_release:
        objects[0].ref_count_down.side_effect = [RuntimeError("release failed"), None]
    connector.local_cpu_backend.allocate = MagicMock(side_effect=objects)
    connector.local_cpu_backend.prefetch_release_queue._RETRY_INTERVAL = 60
    keys = [MagicMock(), MagicMock()]
    for index, key in enumerate(keys):
        key.to_string.return_value = str(index)
    native = Future()
    entered = asyncio.Event()
    proceed = asyncio.Event()

    async def get_size(key):
        if key == "1" and failure == "metadata":
            entered.set()
            await proceed.wait()
        return 4

    connector._get_object_size_async = get_size

    def download(key_str, mem_obj):
        if key_str == "1" and failure == "launch":
            raise RuntimeError("injected launch failure")
        entered.set()
        return SimpleNamespace(finished_future=native)

    connector._s3_download = download

    async def run():
        task = asyncio.create_task(connector.batched_get(keys))
        await asyncio.wait_for(entered.wait(), 3)
        if failure == "metadata":
            while connector.local_cpu_backend.allocate.call_count < 1:
                await asyncio.sleep(0)
            await asyncio.sleep(0)
        if failure != "launch":
            task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        objects[0].ref_count_down.assert_not_called()
        if failure != "launch":
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        native.set_result(None)
        with pytest.raises(
            RuntimeError if failure == "launch" else asyncio.CancelledError
        ):
            await task
        objects[0].ref_count_down.assert_called_once_with()
        if fail_release:
            assert (
                connector.local_cpu_backend.prefetch_release_queue.pending_count() == 1
            )
            assert connector.local_cpu_backend.prefetch_release_queue.retry()
            assert objects[0].ref_count_down.call_count == 2
        if failure == "launch":
            objects[1].ref_count_down.assert_called_once_with()

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["size", "download", "cancelled"])
def test_s3_failed_chunk_release_is_retried_and_other_result_survives(failure):
    connector = make_connector()
    connector.connection_disabled = False
    connector.object_size_cache = {"0": 4, "1": 4}
    connector.meta_shapes = connector.meta_dtypes = connector.meta_fmt = None
    connector._update_connection_failures = MagicMock(return_value=False)
    connector._reset_connection_failures = MagicMock()
    queue = connector.local_cpu_backend.prefetch_release_queue
    queue._RETRY_INTERVAL = 60
    bad, good = MagicMock(), MagicMock()
    bad.get_size.return_value = 3 if failure == "size" else 4
    good.get_size.return_value = 4
    bad.ref_count_down.side_effect = [RuntimeError("injected release failure"), None]
    connector.local_cpu_backend.allocate = MagicMock(side_effect=[bad, good])
    keys = [MagicMock(), MagicMock()]
    keys[0].to_string.return_value = "0"
    keys[1].to_string.return_value = "1"
    bad_future, good_future = Future(), Future()
    good_future.set_result(None)
    if failure == "download":
        bad_future.set_exception(OSError("injected download failure"))
    elif failure == "cancelled":
        bad_future.cancel()
    connector._s3_download = MagicMock(
        side_effect=lambda key_str, mem_obj: SimpleNamespace(
            finished_future=bad_future if key_str == "0" else good_future
        )
    )
    result = asyncio.run(connector.batched_get(keys))
    assert result == [None, good]
    bad.ref_count_down.assert_called_once_with()
    good.ref_count_down.assert_not_called()
    assert queue.pending_count() == 1
    assert queue.retry()
    assert bad.ref_count_down.call_count == 2
    good.ref_count_down.assert_not_called()
