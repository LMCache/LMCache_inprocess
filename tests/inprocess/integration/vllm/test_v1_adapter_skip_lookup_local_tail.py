# SPDX-License-Identifier: Apache-2.0
"""Tests for ``skip_lookup_local_tail_tokens``: a request with a short tail
after a vLLM prefix-cache hit is not looked up."""

# Standard
from types import SimpleNamespace
from typing import Any, Optional

# Third Party
import pytest

pytest.importorskip("vllm")

# First Party
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorV1Impl,
    ReqMeta,
    RequestTracker,
)

BLOCK_SIZE = 16
CHUNK_SIZE = 256
REQ_ID = "req-0"


class _LookupClient:
    """Counts lookups and answers them with ``hit_tokens``."""

    def __init__(self, hit_tokens: int = 0) -> None:
        self.hit_tokens = hit_tokens
        self.lookups: list[str] = []

    def lookup_cache(self, lookup_id: str) -> int:
        return -1

    def lookup(self, token_ids, lookup_id: str, request_configs=None) -> int:
        self.lookups.append(lookup_id)
        return self.hit_tokens

    def clear_lookup_status(self, lookup_id: str) -> None:
        pass


class _AsyncLookupClient:
    """Keeps the per-request state of the async lookup client: a lookup is
    in progress (``None``) until ``answer`` gives its result."""

    def __init__(self) -> None:
        self.reqs_status: dict[str, Optional[int]] = {}
        self.lookups: list[str] = []

    def lookup_cache(self, lookup_id: str) -> Optional[int]:
        if lookup_id not in self.reqs_status:
            self.reqs_status[lookup_id] = None
            return -1
        return self.reqs_status[lookup_id]

    def lookup(self, token_ids, lookup_id: str, request_configs=None) -> None:
        self.lookups.append(lookup_id)
        return None

    def answer(self, lookup_id: str, hit_tokens: int) -> None:
        self.reqs_status[lookup_id] = hit_tokens

    def clear_lookup_status(self, lookup_id: str) -> None:
        self.reqs_status.pop(lookup_id, None)


def _make_connector(
    skip_tail_tokens: int, hit_tokens: int = 0, client=None
) -> tuple[LMCacheConnectorV1Impl, Any]:
    if client is None:
        client = _LookupClient(hit_tokens)
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    # ``lookup_client`` is a read-only property backed by ``self._manager``.
    connector._manager = SimpleNamespace(  # type: ignore[assignment]
        lookup_client=client
    )
    connector.kv_role = "kv_both"
    connector.skip_last_n_tokens = 0
    connector._skip_lookup_local_tail_tokens = skip_tail_tokens
    connector._lmcache_chunk_size = CHUNK_SIZE
    connector._max_tokens_per_load = 0
    connector._requests_priority = {}
    connector.load_specs = {}
    connector.config = SimpleNamespace(  # type: ignore[assignment]
        min_retrieve_tokens=0
    )
    return connector, client


def _request(num_tokens: int, priority: int = 0) -> SimpleNamespace:
    token_ids = list(range(num_tokens))
    return SimpleNamespace(
        request_id=REQ_ID,
        num_tokens=num_tokens,
        all_token_ids=token_ids,
        prompt_token_ids=token_ids,
        sampling_params=None,
        priority=priority,
        mm_features=None,
    )


def test_short_tail_after_a_local_hit_is_not_looked_up() -> None:
    connector, client = _make_connector(skip_tail_tokens=512)
    request = _request(num_tokens=1500, priority=3)

    # vLLM's prefix cache holds 1,200 tokens: 300 are left to compute.
    assert connector.get_num_new_matched_tokens(request, 1200) == 0

    assert client.lookups == []
    load_spec = connector.load_specs[REQ_ID]
    assert load_spec.vllm_cached_tokens == 1200
    # Four whole chunks lie inside the locally cached prefix.
    assert load_spec.lmcache_cached_tokens == 1024
    assert load_spec.lmcache_cached_tokens % CHUNK_SIZE == 0
    assert load_spec.can_load is False
    # The priority a lookup would have recorded is still there for the save.
    assert connector._requests_priority[REQ_ID] == 3


def test_repeated_call_for_a_skipped_request_gives_the_same_answer() -> None:
    """vLLM asks again when it could not schedule the request."""
    client = _AsyncLookupClient()
    connector, _ = _make_connector(skip_tail_tokens=512, client=client)
    request = _request(num_tokens=1500, priority=3)

    assert connector.get_num_new_matched_tokens(request, 1200) == 0
    load_spec = connector.load_specs[REQ_ID]
    request.priority = 7
    assert connector.get_num_new_matched_tokens(request, 1200) == 0

    assert client.lookups == []
    # Nothing is left in the lookup client for a later call to wait on.
    assert client.reqs_status == {}
    assert connector.load_specs[REQ_ID] == load_spec
    assert connector._requests_priority[REQ_ID] == 3


def test_lookup_in_progress_is_not_abandoned() -> None:
    """A request looked up before vLLM's prefix cache held its prompt goes on
    with that lookup, whose result the workers keep memory for."""
    client = _AsyncLookupClient()
    connector, _ = _make_connector(skip_tail_tokens=512, client=client)
    request = _request(num_tokens=1500)

    # Nothing in vLLM's prefix cache yet: the lookup starts.
    assert connector.get_num_new_matched_tokens(request, 0) is None
    # Another request filled the prefix cache; the tail is now short.
    assert connector.get_num_new_matched_tokens(request, 1200) is None
    assert REQ_ID not in connector.load_specs

    client.answer(REQ_ID, 1280)
    assert connector.get_num_new_matched_tokens(request, 1200) == 80

    assert client.lookups == [REQ_ID]
    assert client.reqs_status == {REQ_ID: 1280}
    load_spec = connector.load_specs[REQ_ID]
    assert load_spec.vllm_cached_tokens == 1200
    assert load_spec.lmcache_cached_tokens == 1280


@pytest.mark.parametrize(
    ("skip_tail_tokens", "num_tokens", "num_computed_tokens"),
    [
        # Option off (the default): every request is looked up.
        (0, 1500, 1200),
        # Nothing in vLLM's prefix cache: LMCache may hold the prompt.
        (512, 300, 0),
        # The tail is longer than the option allows.
        (512, 4000, 1200),
    ],
)
def test_other_requests_are_looked_up(
    skip_tail_tokens: int, num_tokens: int, num_computed_tokens: int
) -> None:
    hit_tokens = 2048 if num_tokens > 2048 else 0
    connector, client = _make_connector(skip_tail_tokens, hit_tokens=hit_tokens)
    request = _request(num_tokens)

    result = connector.get_num_new_matched_tokens(request, num_computed_tokens)

    assert client.lookups == [REQ_ID]
    assert result == max(hit_tokens - num_computed_tokens, 0)
    assert connector.load_specs[REQ_ID].lmcache_cached_tokens == hit_tokens


def test_save_after_a_skipped_lookup_starts_at_the_recorded_chunk_boundary() -> None:
    """The save that follows stores from the chunk boundary the skipped lookup
    recorded: the chunks inside the locally cached prefix are not stored again,
    the chunk the tail completes is."""
    connector, _ = _make_connector(skip_tail_tokens=512)
    num_tokens, num_computed_tokens = 1500, 1200
    request = _request(num_tokens)
    assert connector.get_num_new_matched_tokens(request, num_computed_tokens) == 0
    load_spec = connector.load_specs[REQ_ID]

    tracker = RequestTracker(
        req_id=REQ_ID,
        prompt_len=num_tokens,
        token_ids=list(range(num_tokens)),
        allocated_block_ids=list(range(-(-num_tokens // BLOCK_SIZE))),
        num_saved_tokens=load_spec.lmcache_cached_tokens,
        num_lmcache_cached_tokens=load_spec.lmcache_cached_tokens,
    )
    req_meta = ReqMeta.from_request_tracker(
        tracker,
        BLOCK_SIZE,
        CHUNK_SIZE,
        load_spec=load_spec,
        discard_partial_chunks=True,
    )

    assert req_meta is not None
    assert req_meta.save_spec is not None
    assert req_meta.save_spec.can_save is True
    assert req_meta.save_spec.skip_leading_tokens == 1024
    # Chunk 5 (tokens 1024..1279) is complete; the partial sixth is left out.
    assert len(req_meta.token_ids) == 1280
    assert tracker.num_saved_tokens == 1280
