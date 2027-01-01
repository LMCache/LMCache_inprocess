# SPDX-License-Identifier: Apache-2.0
"""Regression for token accounting on capped, chunk-aligned KV loads."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("vllm")

from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorV1Impl,
)


@pytest.mark.parametrize(
    "prefix,cap,hit,prompt,expected",
    [
        (0, 512, 768, 963, 512),
        (64, 512, 768, 963, 448),
        (320, 512, 1024, 1088, 448),
        (256, 512, 1024, 1088, 512),
        (64, 128, 768, 963, 0),
        (64, 700, 1024, 1088, 448),
        (64, 0, 1024, 1024, 959),
        (64, 0, 0, 963, 0),
    ],
)
def test_capped_load_count_agrees_with_allocation(
    prefix: int, cap: int, hit: int, prompt: int, expected: int
) -> None:
    """The scheduler's load count must agree with the aligned load endpoint."""
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector.kv_role = "kv_consumer"
    connector.config = Mock(min_retrieve_tokens=0)
    connector._manager = SimpleNamespace(
        lookup_client=Mock(**{"lookup_cache.return_value": hit})
    )
    connector._max_tokens_per_load = cap
    connector._lmcache_chunk_size = 256
    connector.load_specs = {}
    connector._unfinished_requests = {}
    request = SimpleNamespace(
        request_id="capped-load", num_tokens=prompt, kv_transfer_params=None
    )

    count = connector.get_num_new_matched_tokens(request, prefix)
    connector.update_state_after_alloc(request, count)

    assert count == expected
    assert connector.load_specs[request.request_id].can_load == bool(expected)
