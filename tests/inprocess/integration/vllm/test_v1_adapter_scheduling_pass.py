# SPDX-License-Identifier: Apache-2.0
"""The scheduler-side connector tells the lookup client when a pass ends."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import pytest

pytest.importorskip("vllm")

# First Party
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorV1Impl,
)
from lmcache.inprocess.v1.lookup_client.abstract_client import LookupClientInterface


def _make_connector(lookup_client) -> LMCacheConnectorV1Impl:
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    # ``lookup_client`` is a read-only property backed by ``self._manager``.
    connector._manager = SimpleNamespace(  # type: ignore[assignment]
        lookup_client=lookup_client
    )
    connector.kv_role = "kv_both"
    connector.force_skip_save = False
    connector._request_trackers = {}
    connector._unfinished_requests = {}
    return connector


def _empty_scheduler_output() -> SimpleNamespace:
    return SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=[],
        num_scheduled_tokens={},
    )


def test_build_connector_meta_ends_the_scheduling_pass():
    lookup_client = MagicMock(spec=LookupClientInterface)
    connector = _make_connector(lookup_client)

    connector.build_connector_meta(_empty_scheduler_output())  # type: ignore[arg-type]
    lookup_client.end_scheduling_pass.assert_called_once_with()

    connector.build_connector_meta(_empty_scheduler_output())  # type: ignore[arg-type]
    assert lookup_client.end_scheduling_pass.call_count == 2
