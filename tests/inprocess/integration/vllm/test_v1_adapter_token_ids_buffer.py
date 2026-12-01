# SPDX-License-Identifier: Apache-2.0
"""Tests for ``request_token_ids_as_buffer``: what the connector derives from
token ids kept as an int32 buffer is what it derives from a list."""

# Standard
from array import array
from types import SimpleNamespace

# vLLM pickles the connector metadata from the scheduler to the workers: these
# tests measure and replay exactly that.
import pickle  # noqa: TID251
import random

# Third Party
import pytest
import torch

pytest.importorskip("vllm")

# First Party
from lmcache.inprocess.integration.vllm import vllm_v1_adapter as adapter
from lmcache.inprocess.v1.config import LMCacheEngineConfig

BLOCK_SIZE = 16
CHUNK_SIZE = 256
NUM_TOKENS = 4000


def _token_ids(seed: int = 0, n: int = NUM_TOKENS) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(0, 150_000) for _ in range(n)]


def _config(as_buffer: bool) -> LMCacheEngineConfig:
    return LMCacheEngineConfig.from_legacy(
        chunk_size=CHUNK_SIZE,
        backend="cpu",
        extra_config={"request_token_ids_as_buffer": as_buffer},
    )


def _new_request(token_ids) -> SimpleNamespace:
    return SimpleNamespace(
        req_id="req-0",
        prompt_token_ids=token_ids,
        block_ids=([*range(100, 100 + -(-len(token_ids) // BLOCK_SIZE))],),
        sampling_params=None,
        mm_features=None,
    )


def _tracker(as_buffer: bool, token_ids, num_tokens: int) -> "adapter.RequestTracker":
    return adapter.RequestTracker.from_new_request(
        _config(as_buffer),
        _new_request(token_ids),  # type: ignore[arg-type]
        num_tokens,
        0,
        False,
    )


def test_token_ids_buffer_copies_lists_and_vllm_token_buffers() -> None:
    ids = _token_ids()

    from_list = adapter.token_ids_buffer(ids, 1000)
    assert type(from_list) is array and from_list.typecode == "i"
    assert from_list.tolist() == ids[:1000]
    assert adapter.token_ids_buffer(ids).tolist() == ids

    token_buffer = pytest.importorskip("vllm.v1.token_buffer").TokenBuffer(ids)
    from_vllm = adapter.token_ids_buffer(token_buffer, 1000)
    # A plain array, not vLLM's subclass (whose slices are lists), and a copy.
    assert type(from_vllm) is array and from_vllm.typecode == "i"
    assert from_vllm.tolist() == ids[:1000]
    from_vllm[0] += 1
    assert token_buffer[0] == ids[0]


@pytest.mark.parametrize("as_buffer", [False, True])
def test_new_request_tracker_holds_the_same_ids(as_buffer: bool) -> None:
    ids = _token_ids()
    tracker = _tracker(as_buffer, ids, 3000)

    assert isinstance(tracker.token_ids, array if as_buffer else list)
    assert list(tracker.token_ids) == ids[:3000]


def test_tracker_updates_keep_the_buffer() -> None:
    ids = _token_ids()
    tracker = _tracker(True, ids, 2048)

    # A later prefill chunk appends ...
    tracker.update(ids[2048:3000], ([900, 901],))
    assert isinstance(tracker.token_ids, array)
    assert tracker.token_ids.tolist() == ids[:3000]

    # ... and a preempted request restarts from the request's ids.
    tracker.update(
        ids[1024:1500],
        ([7, 8, 9],),
        preempted=True,
        lmcache_cached_tokens=1024,
        vllm_cached_tokens=0,
        all_token_ids=ids,
    )
    assert isinstance(tracker.token_ids, array)
    assert tracker.token_ids.tolist() == ids[:1500]
    assert tracker.allocated_block_ids == [7, 8, 9]

    # The connector hands over vLLM's own token buffer, not a list of it.
    tracker.update(
        ids[1024:1500],
        ([7, 8, 9],),
        preempted=True,
        lmcache_cached_tokens=1024,
        vllm_cached_tokens=0,
        all_token_ids=array("i", ids),
    )
    assert type(tracker.token_ids) is array
    assert tracker.token_ids.tolist() == ids[:1500]


def test_request_metadata_is_the_same_and_pickles_smaller() -> None:
    ids = _token_ids()
    metas = {}
    for as_buffer in (False, True):
        tracker = _tracker(as_buffer, ids, NUM_TOKENS)
        metas[as_buffer] = adapter.ReqMeta.from_request_tracker(
            tracker, BLOCK_SIZE, CHUNK_SIZE, discard_partial_chunks=True
        )
    as_list, as_buffer_meta = metas[False], metas[True]
    assert as_list is not None and as_buffer_meta is not None

    assert isinstance(as_buffer_meta.token_ids, array)
    assert list(as_buffer_meta.token_ids) == list(as_list.token_ids)
    assert len(as_buffer_meta.token_ids) == NUM_TOKENS // CHUNK_SIZE * CHUNK_SIZE
    assert torch.equal(as_buffer_meta.slot_mapping, as_list.slot_mapping)
    assert as_buffer_meta.save_spec == as_list.save_spec
    assert as_buffer_meta.is_last_prefill == as_list.is_last_prefill

    restored = pickle.loads(pickle.dumps(as_buffer_meta))
    assert isinstance(restored.token_ids, array)
    assert restored.token_ids == as_buffer_meta.token_ids

    # The ids alone: 4 bytes per token instead of a pickled int per token.
    ids_as_list = len(pickle.dumps(list(as_list.token_ids)))
    ids_as_buffer = len(pickle.dumps(as_buffer_meta.token_ids))
    assert ids_as_buffer <= 4 * len(as_list.token_ids) + 200
    assert ids_as_buffer < ids_as_list
