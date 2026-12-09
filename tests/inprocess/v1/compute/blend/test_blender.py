# SPDX-License-Identifier: Apache-2.0
"""Tests for the token ids LMCBlender.blend accepts."""

# Standard
from array import array
from types import SimpleNamespace

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1.compute.blend.blender import LMCBlender

NUM_LAYERS = 2
TOKEN_IDS = [101, 7, 150_000, 42, 9]


class _LayerwiseModel:
    """Stands in for the model executor, which embeds the ids it is given
    and so needs a tensor."""

    def __init__(self) -> None:
        self.input_ids: list[torch.Tensor] = []

    def compute_layer(self, input_ids: torch.Tensor):
        self.input_ids.append(input_ids.to("cpu"))
        for _ in range(NUM_LAYERS):
            yield


class _CacheEngine:
    def __init__(self) -> None:
        self.tokens: list[torch.Tensor] = []

    def retrieve_layer(self, tokens, mask=None, **kwargs):
        self.tokens.append(tokens)
        for _ in range(NUM_LAYERS + 2):
            yield


def _make_blender() -> LMCBlender:
    blender = LMCBlender.__new__(LMCBlender)
    blender.layerwise_model = _LayerwiseModel()
    blender.cache_engine = _CacheEngine()
    blender.num_layers = NUM_LAYERS
    blender.metadata = SimpleNamespace(clean=lambda: None)  # type: ignore[assignment]
    return blender


@pytest.mark.parametrize(
    "tokens",
    [TOKEN_IDS, array("i", TOKEN_IDS), torch.tensor(TOKEN_IDS)],
    ids=["list", "int32_buffer", "tensor"],
)
def test_blend_gives_the_model_a_tensor_of_the_ids(tokens) -> None:
    blender = _make_blender()

    blender.blend(tokens, torch.ones(len(TOKEN_IDS), dtype=torch.bool))

    expected = torch.tensor(TOKEN_IDS)
    (input_ids,) = blender.layerwise_model.input_ids
    assert input_ids.dtype == expected.dtype
    assert torch.equal(input_ids, expected)
    (retrieved,) = blender.cache_engine.tokens
    assert torch.equal(retrieved.to("cpu"), expected)
