# SPDX-License-Identifier: Apache-2.0
"""Which vLLM group LMCache broadcasts loaded KV over.

With TP 1 x PCP N the MLA KV cache is replicated on the PCP ranks, so the
broadcast must use the PCP group; the TP group has a single rank there.
"""

# Standard
from types import ModuleType, SimpleNamespace
from unittest import mock
import sys

# Third Party
import pytest

# First Party
from lmcache.inprocess.integration.vllm import vllm_service_factory as factory


def group(world_size):
    return SimpleNamespace(world_size=world_size)


def fake_vllm(get_pcp_group=None):
    """sys.modules entries for a vLLM whose parallel_state has (or lacks)
    get_pcp_group."""
    parallel_state = ModuleType("vllm.distributed.parallel_state")
    if get_pcp_group is not None:
        parallel_state.get_pcp_group = get_pcp_group  # type: ignore[attr-defined]
    return mock.patch.dict(
        sys.modules,
        {
            "vllm": ModuleType("vllm"),
            "vllm.distributed": ModuleType("vllm.distributed"),
            "vllm.distributed.parallel_state": parallel_state,
        },
    )


@pytest.mark.parametrize(
    "tp,pcp,expect_pcp",
    [
        (1, 4, True),  # TP1 x PCP4: KV replicated on the PCP ranks
        (1, 1, False),  # no context parallel
        (4, 1, False),  # plain TP
        (2, 4, False),  # TP > 1 keeps the TP group
    ],
)
def test_group_choice(tp, pcp, expect_pcp):
    tp_group, pcp_group = group(tp), group(pcp)
    with fake_vllm(lambda: pcp_group):
        chosen = factory._broadcast_group(tp_group)
    assert chosen is (pcp_group if expect_pcp else tp_group)


def test_vllm_without_pcp_keeps_tp_group():
    tp_group = group(1)
    with fake_vllm(), mock.patch.object(factory.logger, "warning") as warn:
        assert factory._broadcast_group(tp_group) is tp_group
    assert not warn.called


def test_uninitialized_pcp_group_is_reported():
    def get_pcp_group():
        raise AssertionError("prefill context parallel group is not initialized")

    tp_group = group(1)
    with fake_vllm(get_pcp_group), mock.patch.object(factory.logger, "warning") as warn:
        assert factory._broadcast_group(tp_group) is tp_group
    assert warn.called


def test_pcp_group_none_keeps_tp_group():
    """python -O drops vLLM's assert, so an uninitialized group comes back as None."""
    tp_group = group(1)
    with fake_vllm(lambda: None):
        assert factory._broadcast_group(tp_group) is tp_group
