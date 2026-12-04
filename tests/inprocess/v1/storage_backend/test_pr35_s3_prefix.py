# SPDX-License-Identifier: Apache-2.0
# Standard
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
