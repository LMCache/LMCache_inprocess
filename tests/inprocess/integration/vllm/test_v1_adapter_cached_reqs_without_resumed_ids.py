# SPDX-License-Identifier: Apache-2.0
"""``build_connector_meta`` with each shape of vLLM's ``CachedRequestData``.

NOTE: vLLM >= 0.34 has neither ``resumed_req_ids`` nor
``resumed_from_preemption``: a cached request then advances its tracker and a
resumed request arrives in ``scheduled_new_reqs``. The two older shapes still
take the resumed path.
"""

# Standard
from types import SimpleNamespace
from typing import Optional

# Third Party
import pytest

pytest.importorskip("vllm")

# First Party
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorV1Impl,
    LoadSpec,
    RequestTracker,
)

BLOCK_SIZE = 4
CHUNK_SIZE = 8
REQ_ID = "req-0"


def _make_connector(
    prompt: list[int], num_computed: int
) -> tuple[LMCacheConnectorV1Impl, RequestTracker]:
    """A scheduler-side connector that has already scheduled the first
    ``num_computed`` prompt tokens of one request."""
    tracker = RequestTracker(
        req_id=REQ_ID,
        prompt_len=len(prompt),
        token_ids=prompt[:num_computed],
        allocated_block_ids=list(range(num_computed // BLOCK_SIZE)),
        skip_save=True,
    )
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    # ``lookup_client`` is a read-only property backed by ``self._manager``.
    connector._manager = SimpleNamespace(  # type: ignore[assignment]
        lookup_client=object()
    )
    connector.kv_role = "kv_both"
    connector.force_skip_save = False
    connector._request_trackers = {REQ_ID: tracker}
    connector._unfinished_requests = {  # type: ignore[assignment]
        REQ_ID: SimpleNamespace(num_computed_tokens=num_computed, all_token_ids=prompt)
    }
    connector.load_specs = {}
    connector._requests_priority = {}
    connector._block_size = BLOCK_SIZE
    connector._lmcache_chunk_size = CHUNK_SIZE
    connector._discard_partial_chunks = True
    connector.config = SimpleNamespace(  # type: ignore[assignment]
        save_decode_cache=False, priority_limit=None
    )
    return connector, tracker


def _scheduler_output(
    cached_reqs: SimpleNamespace,
    num_new_tokens: int,
    new_reqs: Optional[list[SimpleNamespace]] = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=new_reqs or [],
        scheduled_cached_reqs=cached_reqs,
        num_scheduled_tokens={REQ_ID: num_new_tokens},
    )


def test_cached_request_without_resumed_fields_is_not_resumed() -> None:
    """vLLM >= 0.34: no ``resumed_req_ids``, no ``resumed_from_preemption``."""
    prompt = list(range(100, 124))
    connector, tracker = _make_connector(prompt, num_computed=8)
    cached_reqs = SimpleNamespace(
        req_ids=[REQ_ID],
        new_token_ids=[[]],
        new_block_ids=[([2, 3],)],
        num_computed_tokens=[8],
        num_output_tokens=[0],
    )
    assert not hasattr(cached_reqs, "resumed_req_ids")
    assert not hasattr(cached_reqs, "resumed_from_preemption")

    connector.build_connector_meta(_scheduler_output(cached_reqs, 8))

    assert tracker.token_ids == prompt[:16]
    assert tracker.allocated_block_ids == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "resumed_fields",
    [
        {"resumed_req_ids": {REQ_ID}},
        {"resumed_from_preemption": [True]},
    ],
)
def test_older_cached_request_shapes_still_take_the_resumed_path(
    resumed_fields: dict[str, object],
) -> None:
    """vLLM < 0.34 reports a resumed request through the cached requests: the
    tracker restarts from the request's tokens and its new blocks."""
    prompt = list(range(100, 124))
    connector, tracker = _make_connector(prompt, num_computed=16)
    # Preemption reset the request; LMCache holds its first chunk.
    connector._unfinished_requests[REQ_ID].num_computed_tokens = 8
    connector.load_specs[REQ_ID] = LoadSpec(
        vllm_cached_tokens=0, lmcache_cached_tokens=8, can_load=True
    )
    cached_reqs = SimpleNamespace(
        req_ids=[REQ_ID],
        new_token_ids=[[]],
        new_block_ids=[([7, 8, 9, 10],)],
        num_computed_tokens=[8],
        num_output_tokens=[0],
        **resumed_fields,
    )

    connector.build_connector_meta(_scheduler_output(cached_reqs, 8))

    assert tracker.allocated_block_ids == [7, 8, 9, 10]
    assert tracker.token_ids == prompt[:16]


def _no_cached_reqs() -> SimpleNamespace:
    return SimpleNamespace(
        req_ids=[],
        new_token_ids=[],
        new_block_ids=[],
        num_computed_tokens=[],
        num_output_tokens=[],
    )


def test_resumed_request_in_new_reqs_keeps_its_generated_tokens() -> None:
    """vLLM >= 0.34 re-sends a request preempted during decode through
    ``scheduled_new_reqs``, with the prompt and the generated tokens in
    ``prefill_token_ids``."""
    prompt = list(range(100, 116))
    outputs = list(range(200, 208))
    all_token_ids = prompt + outputs
    connector, stale_tracker = _make_connector(prompt, num_computed=16)
    vllm_request = connector._unfinished_requests[REQ_ID]
    vllm_request.all_token_ids = all_token_ids
    # LMCache holds the prompt; the 8 generated tokens are prefilled again.
    connector.load_specs[REQ_ID] = LoadSpec(
        vllm_cached_tokens=0, lmcache_cached_tokens=16, can_load=True
    )
    resumed = SimpleNamespace(
        req_id=REQ_ID,
        prompt_token_ids=prompt,
        prefill_token_ids=all_token_ids,
        mm_features=[],
        sampling_params=None,
        block_ids=([10, 11, 12, 13, 14, 15],),
        num_computed_tokens=16,
    )

    meta = connector.build_connector_meta(
        _scheduler_output(_no_cached_reqs(), 8, new_reqs=[resumed])
    )

    tracker = connector._request_trackers[REQ_ID]
    assert tracker is not stale_tracker
    assert tracker.prompt_len == 16
    assert tracker.token_ids == all_token_ids
    assert tracker.allocated_block_ids == [10, 11, 12, 13, 14, 15]
    assert [r.token_ids for r in meta.requests] == [all_token_ids]

    # The next step decodes one token: the tracker follows the request.
    all_token_ids.append(208)
    vllm_request.num_computed_tokens = 24
    cached_reqs = SimpleNamespace(
        req_ids=[REQ_ID],
        new_token_ids=[[]],
        new_block_ids=[([16],)],
        num_computed_tokens=[24],
        num_output_tokens=[9],
    )
    connector.build_connector_meta(_scheduler_output(cached_reqs, 1))

    assert tracker.token_ids == prompt + outputs + [208]
    assert tracker.allocated_block_ids == [10, 11, 12, 13, 14, 15, 16]


@pytest.mark.parametrize("save_decode_cache", [False, True])
def test_resumed_request_saves_generated_tokens_only_with_save_decode_cache(
    save_decode_cache: bool,
) -> None:
    prompt = list(range(100, 116))
    all_token_ids = prompt + list(range(200, 208))
    connector, _ = _make_connector(prompt, num_computed=16)
    connector.config.save_decode_cache = save_decode_cache
    connector._unfinished_requests[REQ_ID].all_token_ids = all_token_ids
    connector.load_specs[REQ_ID] = LoadSpec(
        vllm_cached_tokens=0, lmcache_cached_tokens=16, can_load=True
    )
    resumed = SimpleNamespace(
        req_id=REQ_ID,
        prompt_token_ids=prompt,
        prefill_token_ids=all_token_ids,
        mm_features=[],
        sampling_params=None,
        block_ids=([10, 11, 12, 13, 14, 15],),
        num_computed_tokens=16,
    )

    meta = connector.build_connector_meta(
        _scheduler_output(_no_cached_reqs(), 8, new_reqs=[resumed])
    )

    tracker = connector._request_trackers[REQ_ID]
    assert tracker.is_decode_phase
    (req_meta,) = meta.requests
    assert req_meta.save_spec is not None
    assert req_meta.save_spec.can_save is save_decode_cache
    assert tracker.num_saved_tokens == (24 if save_decode_cache else 16)


def test_new_request_without_prefill_token_ids_uses_the_prompt() -> None:
    """vLLM < 0.34: ``NewRequestData`` has no ``prefill_token_ids``."""
    prompt = list(range(100, 116))
    connector, _ = _make_connector(prompt, num_computed=0)
    new_req = SimpleNamespace(
        req_id=REQ_ID,
        prompt_token_ids=prompt,
        mm_features=[],
        sampling_params=None,
        block_ids=([0, 1],),
        num_computed_tokens=0,
    )

    connector.build_connector_meta(
        _scheduler_output(_no_cached_reqs(), 8, new_reqs=[new_req])
    )

    tracker = connector._request_trackers[REQ_ID]
    assert tracker.token_ids == prompt[:8]
    assert not tracker.is_decode_phase
