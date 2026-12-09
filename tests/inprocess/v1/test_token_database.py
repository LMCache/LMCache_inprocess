# SPDX-License-Identifier: Apache-2.0
# Standard
from array import array
from unittest.mock import patch
import hashlib
import os
import random

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1 import token_database
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.token_database import (
    ChunkedTokenDatabase,
    SegmentTokenDatabase,
)

# First Party (Tests)
from tests.inprocess.utils import (
    dumb_metadata,
    dumb_metadata_with_model_name,
    generate_tokens,
)


def hf_credentials_available() -> bool:
    token_env = os.getenv("HF_TOKEN")
    hf_home = os.getenv("HF_HOME")
    default_token_file = os.path.expanduser("~/.cache/huggingface/token")
    token_file = os.path.join(hf_home, "token") if hf_home else ""
    return bool(
        token_env or os.path.exists(default_token_file) or os.path.exists(token_file)
    )


@pytest.mark.parametrize("chunk_length", [16, 64, 256])
@pytest.mark.parametrize("save_unfull_chunk", [False, True])
def test_chunked_token_database(chunk_length, save_unfull_chunk):
    cfg = LMCacheEngineConfig.from_legacy(
        chunk_size=chunk_length, backend="cpu", save_unfull_chunk=save_unfull_chunk
    )
    metadata = dumb_metadata()

    test_length = 2500
    tokens = generate_tokens(test_length, "cpu")
    mask = torch.full([test_length], True, dtype=torch.bool, device="cpu")

    num_falses = [i * chunk_length for i in range(0, test_length // chunk_length)]

    db = ChunkedTokenDatabase(cfg, metadata)

    # Process without mask
    original_results = list(db.process_tokens(tokens=tokens))
    end = (
        test_length if save_unfull_chunk else (test_length - test_length % chunk_length)
    )
    for i in range(0, end, chunk_length):
        st, ed, key = original_results[i // chunk_length]
        assert st == i
        if save_unfull_chunk:
            assert ed == min(i + chunk_length, test_length)
        else:
            assert ed == i + chunk_length

    for i in range(0, test_length // chunk_length):
        mask[: num_falses[i]] = False
        new_results = list(db.process_tokens(tokens=tokens, mask=mask))
        assert len(new_results) == len(original_results) - i

        for j in range(len(new_results)):
            st, ed, key = new_results[j]
            assert st == original_results[j + i][0]
            assert ed == original_results[j + i][1]


@pytest.mark.parametrize("prefix_length", [0, 16, 64, 256])
@pytest.mark.parametrize("chunk_lengths", [[256, 512, 256], [1024, 512, 256]])
@pytest.mark.skipif(
    not hf_credentials_available(), reason="No Hugging Face credentials found"
)
def test_segment_token_database(prefix_length, chunk_lengths):
    cfg = LMCacheEngineConfig.from_legacy(blend_special_str=" # # ")
    metadata = dumb_metadata_with_model_name("facebook/opt-125m")

    db = SegmentTokenDatabase(cfg, metadata)
    sep_tokens = db.sep_tokens

    sys_length = 25
    query_length = 50
    sys_tokens = generate_tokens(sys_length, "cpu", fixed=True)
    query_tokens = generate_tokens(query_length, "cpu", fixed=True)

    token_chunks = []
    starts = [0]
    ends = [sys_length]
    sys_hash = db._hash_tokens(sys_tokens)
    hashes = [sys_hash]
    start = sys_length + len(sep_tokens)
    for idx, chunk_length in enumerate(chunk_lengths):
        token_chunk = generate_tokens(chunk_length, "cpu", fixed=True)

        token_hash = db._hash_tokens(token_chunk)
        hashes.append(token_hash)

        token_chunk = torch.cat([sep_tokens, token_chunk])
        token_chunks.append(token_chunk)
        starts.append(start)
        ends.append(start + chunk_length)
        start += chunk_length + len(sep_tokens)

    query_hash = db._hash_tokens(query_tokens)
    hashes.append(query_hash)
    starts.append(start)
    ends.append(start + query_length)

    tokens = torch.cat([sys_tokens, *token_chunks, sep_tokens, query_tokens])
    total_length = len(tokens)
    mask = torch.full([total_length], True, dtype=torch.bool, device="cpu")
    mask[:prefix_length] = False

    chunk_lists = [sys_tokens, *token_chunks, sep_tokens, query_tokens]
    skip_chunk_num = 0
    cum_length = 0
    for chunk in chunk_lists:
        if prefix_length > cum_length:
            skip_chunk_num += 1
        cum_length += len(chunk)

    starts = starts[skip_chunk_num:]
    ends = ends[skip_chunk_num:]
    hashes = hashes[skip_chunk_num:]

    original_results = list(db.process_tokens(tokens=tokens, mask=mask))
    for i in range(len(original_results)):
        st, ed, key = original_results[i]
        assert st == starts[i]
        assert ed == ends[i]
        assert key.chunk_hash == hashes[i]
        # print(st, starts[i])
        # print(ed, ends[i])


def test_process_tokens_returns_int_keys_for_bytes_hash_func() -> None:
    """process_tokens must produce int chunk_hash keys even when the underlying
    hash function returns bytes (e.g. sha256_cbor). This ensures downstream
    code such as msgpack serialisation always receives plain ints.
    """
    cfg = LMCacheEngineConfig.from_legacy(chunk_size=16, backend="cpu")
    metadata = dumb_metadata()
    db = ChunkedTokenDatabase(cfg, metadata)

    # Stub that returns bytes, mimicking sha256_cbor without requiring cbor2.
    db.hash_func = lambda x: hashlib.sha256(str(x).encode()).digest()

    tokens = generate_tokens(32, "cpu")
    results = list(db.process_tokens(tokens=tokens, make_key=False))

    assert len(results) > 0
    for _, _, hash_val in results:
        assert isinstance(hash_val, int), f"Expected int, got {type(hash_val)}"
        # Must fit in uint64 (msgpack range: 0 to 2**64 - 1)
        assert 0 <= hash_val <= 2**64 - 1


BUFFER_CHUNK_SIZE = 256


def _random_token_ids(seed: int, n: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(0, 150_000) for _ in range(n)]


@pytest.mark.parametrize("save_unfull_chunk", [False, True])
def test_chunk_hashes_and_keys_of_a_buffer_equal_those_of_a_list(
    save_unfull_chunk: bool,
) -> None:
    config = LMCacheEngineConfig.from_legacy(
        chunk_size=BUFFER_CHUNK_SIZE, backend="cpu", save_unfull_chunk=save_unfull_chunk
    )
    ids = _random_token_ids(0, 4000)
    reference_db = ChunkedTokenDatabase(config, dumb_metadata())
    reference = list(reference_db.process_tokens(tokens=ids, make_key=False))
    reference_keys = list(reference_db.process_tokens(tokens=ids))

    db = ChunkedTokenDatabase(config, dumb_metadata())
    first = list(db.process_tokens(tokens=array("i", ids), make_key=False))
    # The second pass takes every chunk hash from the memo.
    again = list(db.process_tokens(tokens=array("i", ids), make_key=False))
    keys = list(db.process_tokens(tokens=array("i", ids)))

    assert first == reference
    assert again == reference
    assert keys == reference_keys


def test_memoized_chunk_hashes_follow_the_prefix() -> None:
    """The memo is keyed by the previous hash too: the same chunk after a
    different prefix, and a different chunk after the same prefix, hash as the
    list path hashes them."""
    config = LMCacheEngineConfig.from_legacy(
        chunk_size=BUFFER_CHUNK_SIZE, backend="cpu"
    )
    shared, tail_a, tail_b = (
        _random_token_ids(1, 4 * BUFFER_CHUNK_SIZE),
        _random_token_ids(2, BUFFER_CHUNK_SIZE),
        _random_token_ids(3, BUFFER_CHUNK_SIZE),
    )
    other_prefix = _random_token_ids(4, 4 * BUFFER_CHUNK_SIZE)
    prompts = [shared + tail_a, shared + tail_b, other_prefix + tail_a]

    reference_db = ChunkedTokenDatabase(config, dumb_metadata())
    db = ChunkedTokenDatabase(config, dumb_metadata())
    hashes = []
    for prompt in prompts:
        reference = [
            h for _, _, h in reference_db.process_tokens(tokens=prompt, make_key=False)
        ]
        buffered = [
            h
            for _, _, h in db.process_tokens(tokens=array("i", prompt), make_key=False)
        ]
        assert buffered == reference
        hashes.append(buffered)

    # Shared prefix: same hashes for its chunks, different ones for the tails.
    assert hashes[0][:4] == hashes[1][:4]
    assert hashes[0][4] != hashes[1][4]
    # Same last chunk after another prefix: a different hash.
    assert hashes[0][4] != hashes[2][4]


def test_chunk_hash_of_a_buffer_seen_before_is_not_computed_again() -> None:
    config = LMCacheEngineConfig.from_legacy(
        chunk_size=BUFFER_CHUNK_SIZE, backend="cpu"
    )
    ids = _random_token_ids(0, 8 * BUFFER_CHUNK_SIZE)
    db = ChunkedTokenDatabase(config, dumb_metadata())
    first = list(db.process_tokens(tokens=array("i", ids), make_key=False))

    with patch.object(db, "hash_func", wraps=db.hash_func) as hash_func:
        again = list(db.process_tokens(tokens=array("i", ids), make_key=False))
        assert hash_func.call_count == 0
        # A list is hashed every time.
        as_list = list(db.process_tokens(tokens=ids, make_key=False))
        assert hash_func.call_count == 8

    assert again == first
    assert as_list == first


def test_chunk_hash_memo_drops_its_least_recently_used_entry_when_full() -> None:
    config = LMCacheEngineConfig.from_legacy(
        chunk_size=BUFFER_CHUNK_SIZE, backend="cpu"
    )
    hot = array("i", _random_token_ids(0, 2 * BUFFER_CHUNK_SIZE))
    cold = array("i", _random_token_ids(1, BUFFER_CHUNK_SIZE))
    new = array("i", _random_token_ids(2, BUFFER_CHUNK_SIZE))
    db = ChunkedTokenDatabase(config, dumb_metadata())

    with patch.object(token_database, "_BUFFER_CHUNK_HASHES_MAX", 3):
        first = list(db.process_tokens(tokens=hot, make_key=False))
        cold_first = list(db.process_tokens(tokens=cold, make_key=False))
        # ``hot`` is used again, then a new chunk needs room.
        list(db.process_tokens(tokens=hot, make_key=False))
        list(db.process_tokens(tokens=new, make_key=False))
        assert len(db._buffer_chunk_hashes) == 3

        with patch.object(db, "hash_func", wraps=db.hash_func) as hash_func:
            assert list(db.process_tokens(tokens=hot, make_key=False)) == first
            assert hash_func.call_count == 0
            # ``cold`` was dropped: it is hashed again, to the same hash.
            assert list(db.process_tokens(tokens=cold, make_key=False)) == cold_first
            assert hash_func.call_count == 1
