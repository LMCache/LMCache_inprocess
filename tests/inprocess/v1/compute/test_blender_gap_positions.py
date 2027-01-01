# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
from unittest.mock import Mock

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1.compute.blend.blender import LMCBlender
from lmcache.inprocess.v1.compute.blend.metadata import (
    LMCBlendCommonMetadata,
    LMCBlendMetadata,
)


def _blender(gaps):
    # Identity RoPE and a fake layerwise loader with zero-filled separators.
    old_k = torch.ones(8, 4)
    old_v = torch.ones_like(old_k)
    if gaps is not None:
        old_k[gaps] = 0
        old_v[gaps] = 0
    blender = LMCBlender.__new__(LMCBlender)
    blender.gpu_connector = SimpleNamespace(
        get_kv=lambda layer_id: (old_k, old_v),
        current_gap_positions=gaps,
    )
    attn = SimpleNamespace(rotary_emb=lambda positions, q, k: (q, k))
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)] * 3)
    blender.layerwise_model = SimpleNamespace(vllm_model=SimpleNamespace(model=model))
    blender.common_metadata = LMCBlendCommonMetadata(
        check_layers=[1], recomp_ratios=[0.125]
    )
    blender.metadata = LMCBlendMetadata()
    return blender, old_k, old_v


def test_restore_gaps_before_selection():
    gaps = torch.tensor([3, 4])
    blender, old_k, old_v = _blender(gaps)
    k = torch.full_like(old_k, 2)
    v = torch.full_like(old_v, 3)
    blender.process_qkv(k, k, v, k, 0, None, Mock())
    assert torch.equal(old_k[gaps], k[gaps])
    assert torch.equal(old_v[gaps], v[gaps])
    keep = torch.tensor([0, 1, 2, 5, 6, 7])
    assert (old_k[keep] == 1).all()
    assert (old_v[keep] == 1).all()


@pytest.mark.parametrize(
    "gaps, expected",
    [
        (torch.tensor([3, 4]), [3, 4, 6]),
        (None, [6]),
        (torch.empty(0, dtype=torch.long), [6]),
    ],
)
def test_gap_selection_and_next_layer(gaps, expected):
    blender, old_k, old_v = _blender(gaps)
    k = torch.ones_like(old_k)
    k[6] += 100  # The single top-k pick.
    v = torch.full_like(old_v, 3)
    meta = Mock()
    q, _, _, residual, output, _ = blender.process_qkv(k, k, v, k, 1, None, meta)
    assert blender.metadata.imp_indices.tolist() == expected
    assert blender.metadata.positions.tolist() == expected
    assert meta.update_from_top_indices.call_args.args[0].tolist() == expected
    assert output.shape[0] == len(expected)
    assert torch.equal(old_k[expected], k[expected])
    assert torch.equal(old_v[expected], v[expected])

    # Later layers get compacted rows, but must write back at absolute positions.
    next_k = q + 1
    next_v = q + 2
    blender.process_qkv(q, next_k, next_v, residual, 2, None, meta)
    assert torch.equal(old_k[expected], next_k)
    assert torch.equal(old_v[expected], next_v)
