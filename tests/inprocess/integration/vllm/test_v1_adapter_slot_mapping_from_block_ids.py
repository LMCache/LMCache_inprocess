# SPDX-License-Identifier: Apache-2.0
"""The vLLM connector sends a request's block ids instead of its slot mapping.

The tests check that a worker builds the slot mapping from the block ids it
receives, that the metadata it receives is small, and that a request with more
tokens than its blocks hold still carries the mapping.
"""

# Standard
from types import SimpleNamespace

# vLLM pickles the connector metadata from the scheduler to the workers: these
# tests measure and replay exactly that.
import pickle  # noqa: TID251

# Third Party
import pytest
import torch

pytest.importorskip("vllm")

# First Party
from lmcache.inprocess.integration.vllm import vllm_v1_adapter as adapter

BLOCK_SIZE = 16
CHUNK_SIZE = 256


def _block_ids(num_blocks: int) -> list[int]:
    # Not contiguous, as blocks come out of vLLM's pool.
    return [1000 + 7 * i % 4099 for i in range(num_blocks)]


def _tracker(num_tokens: int, num_blocks: int) -> "adapter.RequestTracker":
    return adapter.RequestTracker(
        req_id="req-0",
        prompt_len=num_tokens,
        token_ids=list(range(num_tokens)),
        allocated_block_ids=_block_ids(num_blocks),
    )


def _meta(num_tokens: int, num_blocks: int, **kwargs) -> "adapter.ReqMeta":
    meta = adapter.ReqMeta.from_request_tracker(
        _tracker(num_tokens, num_blocks), BLOCK_SIZE, CHUNK_SIZE, **kwargs
    )
    assert meta is not None
    return meta


def _expected_mapping(num_blocks: int, num_tokens: int) -> torch.Tensor:
    """The slot of token i: its block's first slot plus its offset in the block."""
    block_ids = _block_ids(num_blocks)
    return torch.tensor(
        [
            block_ids[i // BLOCK_SIZE] * BLOCK_SIZE + i % BLOCK_SIZE
            for i in range(num_tokens)
        ],
        dtype=torch.long,
    )


@pytest.mark.parametrize(
    ("num_tokens", "num_blocks", "discard_partial_chunks", "mapped_tokens"),
    [
        # Whole chunks only: 3,840 of 4,000 tokens, fewer blocks than allocated.
        (4000, 250, True, 3840),
        # Every token, the last block partly used.
        (4000, 250, False, 4000),
        # More blocks allocated than the prompt needs yet.
        (1024, 300, True, 1024),
    ],
)
def test_worker_builds_the_slot_mapping_from_block_ids(
    num_tokens: int, num_blocks: int, discard_partial_chunks: bool, mapped_tokens: int
) -> None:
    meta = _meta(num_tokens, num_blocks, discard_partial_chunks=discard_partial_chunks)
    assert meta.slot_mapping is None
    assert meta.block_size == BLOCK_SIZE
    # Only the blocks that hold the tokens travel.
    assert meta.block_ids == _block_ids(num_blocks)[: -(-mapped_tokens // BLOCK_SIZE)]

    # What a worker receives.
    received = pickle.loads(pickle.dumps(meta))
    built = adapter.request_slot_mapping(received)

    assert built.dtype == torch.long
    assert len(built) == len(received.token_ids) == mapped_tokens
    assert torch.equal(built, _expected_mapping(num_blocks, mapped_tokens))
    # Built once per request and worker.
    assert adapter.request_slot_mapping(received) is built


def test_mapping_is_built_on_the_requested_device() -> None:
    """The worker passes its device: the mapping is created there, so only the
    block ids are copied to it."""
    meta = _meta(4000, 250, discard_partial_chunks=True)
    device = torch.device("cpu")
    created_on = []
    real_tensor, real_arange = torch.tensor, torch.arange

    def tensor(*args, **kwargs):
        created_on.append(kwargs.get("device"))
        return real_tensor(*args, **kwargs)

    def arange(*args, **kwargs):
        created_on.append(kwargs.get("device"))
        return real_arange(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(adapter.torch, "tensor", tensor)
        patch.setattr(adapter.torch, "arange", arange)
        built = adapter.request_slot_mapping(meta, device)

    assert created_on == [device, device]
    assert built.device == device
    assert torch.equal(built, _expected_mapping(250, 3840))


def test_block_ids_are_smaller_than_a_slot_mapping() -> None:
    meta = _meta(64_000, 4000, discard_partial_chunks=True)
    meta.token_ids = []

    # One block id per 'BLOCK_SIZE' tokens, against 8 bytes per token.
    assert len(pickle.dumps(meta)) < 8 * 63_000 // BLOCK_SIZE


def test_tokens_beyond_the_allocated_blocks_send_the_mapping() -> None:
    """A desynced request (more tokens than its blocks can hold) is reported
    by the save path from the length of its mapping, so that mapping travels."""
    meta = _meta(4000, 100, discard_partial_chunks=False)

    assert meta.block_ids is None and meta.block_size is None
    assert meta.slot_mapping is not None
    assert torch.equal(meta.slot_mapping, _expected_mapping(100, 100 * BLOCK_SIZE))
    assert len(meta.slot_mapping) < len(meta.token_ids)
    # A mapping that was sent is used as it is.
    assert adapter.request_slot_mapping(meta) is meta.slot_mapping


def test_request_without_mapping_or_block_ids_is_rejected() -> None:
    meta = _meta(4000, 250, discard_partial_chunks=True)
    meta.block_ids = None
    with pytest.raises(ValueError, match="neither a slot mapping nor block ids"):
        adapter.request_slot_mapping(meta)


def test_wait_for_save_stores_with_the_built_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End of the path: the worker's save hands the cache engine the mapping
    built from the block ids it received."""
    monkeypatch.setattr(
        adapter, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
    )
    stored = []

    class _Engine:
        def lookup_unpin(self, req_id: str) -> None:
            pass

        def store(self, token_ids, **kwargs) -> None:
            stored.append(kwargs["slot_mapping"].clone())

    received = pickle.loads(pickle.dumps(_meta(4000, 250, discard_partial_chunks=True)))
    connector = adapter.LMCacheConnectorV1Impl.__new__(adapter.LMCacheConnectorV1Impl)
    connector._parent = SimpleNamespace(
        _get_connector_metadata=lambda: adapter.LMCacheConnectorMetadata(
            requests=[received]
        )
    )
    connector._manager = SimpleNamespace(  # type: ignore[assignment]
        lmcache_engine=_Engine()
    )
    connector.kv_role = "kv_both"
    connector.use_layerwise = False
    connector.enable_blending = False
    connector.device = "cpu"
    connector._lmcache_chunk_size = CHUNK_SIZE
    connector.kv_caches = {"layer0": torch.zeros(1)}
    connector.config = SimpleNamespace(  # type: ignore[assignment]
        pd_bidirectional=False
    )
    connector.wait_for_save()

    assert len(stored) == 1
    assert torch.equal(stored[0], _expected_mapping(250, 3840))
