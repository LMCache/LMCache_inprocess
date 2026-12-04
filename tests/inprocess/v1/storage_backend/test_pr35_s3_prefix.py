# SPDX-License-Identifier: Apache-2.0
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("awscrt")

from lmcache.inprocess.v1.storage_backend.connector.s3_connector import S3Connector


@pytest.mark.parametrize("missing", [None, 0, 1, 2])
def test_s3_partial_batch_returns_only_contiguous_prefix(missing):
    connector = S3Connector.__new__(S3Connector)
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
    connector = S3Connector.__new__(S3Connector)
    repeated = MagicMock()
    connector.batched_get = AsyncMock(return_value=[None, repeated, None, repeated])
    assert asyncio.run(connector._batched_get_non_blocking("r", [1, 2, 3, 4])) == []
    assert repeated.ref_count_down.call_count == 2


def test_s3_suffix_release_error_does_not_skip_other_objects(caplog):
    import logging

    connector = S3Connector.__new__(S3Connector)
    bad, good = MagicMock(), MagicMock()
    bad.ref_count_down.side_effect = RuntimeError("injected")
    connector.batched_get = AsyncMock(return_value=[None, bad, good])
    with caplog.at_level(logging.WARNING, logger="lmcache"):
        assert asyncio.run(connector._batched_get_non_blocking("r", [1, 2, 3])) == []
    good.ref_count_down.assert_called_once_with()
    assert "Failed to release S3 result after gap" in caplog.text
