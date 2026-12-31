# SPDX-License-Identifier: Apache-2.0
"""Verify tensor views after a headerless remote read into a full allocation."""

# Standard
from unittest.mock import Mock

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1.storage_backend.connector import RemoteConnector

# LMCache#7255 moved the allocator to server_common.
try:
    # First Party
    from lmcache.v1.server_common.memory.allocators.tensor_memory_allocator import (
        TensorMemoryAllocator,
    )
except ModuleNotFoundError:
    # First Party
    from lmcache.v1.memory_allocators.tensor_memory_allocator import (
        TensorMemoryAllocator,
    )


@pytest.mark.no_shared_allocator
@pytest.mark.parametrize(
    "full,partial",
    [
        ([(2, 2, 16, 8)], [(2, 2, 5, 8)]),
        ([(2, 2, 16, 8), (1, 1, 16, 8)], [(2, 2, 5, 8), (1, 1, 5, 8)]),
        ([(16, 2, 8)], [(5, 2, 8)]),
        ([(16, 8)], [(5, 8)]),
    ],
    ids=["single", "mixed-groups", "layerwise", "layerwise-mla"],
)
def test_reshape_partial_chunk_group_views(full, partial):
    shapes = [torch.Size(s) for s in full]
    dtypes = [torch.bfloat16, torch.float32][: len(shapes)]
    allocator = TensorMemoryAllocator(torch.empty(4096, dtype=torch.uint8))
    obj = allocator.allocate(shapes, dtypes)
    assert obj is not None
    try:
        full_size = obj.get_size()
        connector = Mock(
            spec=RemoteConnector,
            full_chunk_size_bytes=full_size,
            single_token_size=full_size // 16,
        )
        expected = [
            torch.full(shape, i + 1, dtype=dtype)
            for i, (shape, dtype) in enumerate(zip(partial, dtypes, strict=True))
        ]
        payload = torch.cat([t.view(torch.uint8).flatten() for t in expected])
        obj.raw_data[: payload.numel()].copy_(payload)
        RemoteConnector.reshape_partial_chunk(connector, obj, payload.numel())

        for i, tensor in enumerate(expected):
            torch.testing.assert_close(obj.get_tensor(i), tensor, rtol=0, atol=0)
        assert obj.get_shapes() == [t.shape for t in expected]
        assert obj.get_shape() == expected[0].shape
        assert obj.meta.get_size() == obj.get_size() == payload.numel()
        assert len(obj.byte_array) == payload.numel()
        assert shapes == full
    finally:
        obj.ref_count_down()
