# SPDX-License-Identifier: Apache-2.0
"""Async loading helpers of the sharded PCP store (no GPU, no Redis)."""

# Standard
from unittest import mock
import random

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1 import cache_engine
from lmcache.inprocess.v1 import pcp_shard as ps
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.event_manager import EventStatus
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
from tests.inprocess.v1.pcp_shard.test_pcp_shard_logic import global_prefix_tokens


def _chunks(n_tokens, chunk_size=256):
    out, start = [], 0
    while start < n_tokens:
        end = min(start + chunk_size, n_tokens)
        out.append((start, end, f"key{start}"))
        start = end
    return out


def _reported(rank, chunks, present, world, chunk_size=256):
    """What the storage manager reports for this rank: cum[number of leading owned hits]
    (cum[0] when nothing hits, as patched)."""
    keys, cum = ps.async_lookup_keys(chunks, chunk_size, world, rank)
    by_key = {c[2]: ok for c, ok in zip(chunks, present, strict=False)}
    hits = 0
    for k in keys:
        if not by_key[k]:
            break
        hits += 1
    return cum[hits]


def test_min_over_ranks_is_sharded_prefix():
    rng = random.Random(0)
    for _ in range(3000):
        world = rng.randint(1, 8)
        n_tokens = rng.randint(0, 40 * 256 + 100)
        chunks = _chunks(n_tokens)
        present = [rng.random() < 0.85 for _ in chunks]
        got = min(_reported(r, chunks, present, world) for r in range(world))
        want = global_prefix_tokens([(s, e) for s, e, _ in chunks], present)
        assert got == want, (world, n_tokens, present, got, want)


def test_matches_sync_rank_answer():
    rng = random.Random(1)
    for _ in range(2000):
        world = rng.randint(2, 8)
        chunks = _chunks(rng.randint(1, 30 * 256))
        present = [rng.random() < 0.8 for _ in chunks]
        bounds = [(s, e) for s, e, _ in chunks]
        for r in range(world):
            owned = ps.owned_positions([s for s, _ in bounds], 256, world, r)
            hits = 0
            for pos in owned:
                if not present[pos]:
                    break
                hits += 1
            assert _reported(r, chunks, present, world) == ps.rank_lookup_tokens(
                bounds, owned, hits
            )


def test_rank_without_chunks_and_empty_request():
    chunks = _chunks(300)  # 2 chunks, world 8: ranks 2..7 own nothing
    keys, cum = ps.async_lookup_keys(chunks, 256, 8, 5)
    assert keys == [] and cum == [300]
    assert ps.async_lookup_keys([], 256, 8, 0) == ([], [0])


def test_select_prefetched():
    owned = [(1, "a", 256, 512), (3, "b", 768, 1024), (5, "c", 1280, 1536)]
    objs = {"a": object(), "b": object(), "c": object()}
    kept, first_fail, unused = ps.select_prefetched(owned, 8, dict(objs))
    assert (
        kept == {1: objs["a"], 3: objs["b"], 5: objs["c"]}
        and first_fail == 8
        and unused == []
    )
    partial = {"a": objs["a"], "c": objs["c"]}  # "b" missing: stop there, "c" unused
    kept, first_fail, unused = ps.select_prefetched(owned, 8, partial)
    assert kept == {1: objs["a"]} and first_fail == 3 and unused == [objs["c"]]
    kept, first_fail, unused = ps.select_prefetched(owned, 8, {})
    assert kept == {} and first_fail == 1 and unused == []


def _memory_obj():
    obj = mock.Mock()
    obj.is_pinned = True
    return obj


def _total_releases(obj):
    return obj.ref_count_down.call_count


@pytest.mark.parametrize("consumer", ["cleanup", "shard_load"])
def test_prefetch_callback_and_consumer_release_each_object_once(consumer):
    """A tier that returns fewer chunks than its lookup found: the callback
    releases the later tiers' objects and drops them from the result, so the
    load and the cleanup do not release them a second time."""
    kept, short_tail, later = _memory_obj(), _memory_obj(), _memory_obj()
    # Tier 0 found 2 chunks and got 1; tier 1 got its chunk.
    result = [[("k0", kept)], [("k2", later)]]
    task = mock.Mock()
    task.result.return_value = result

    manager = StorageManager.__new__(StorageManager)
    manager.async_lookup_server = mock.Mock()
    manager.event_manager = mock.Mock()
    manager.prefetch_all_done_callback(
        task,
        "req",
        cum_chunk_lengths_total=[0, 16, 32, 48],
        tier_expected_chunks=[2, 1],
    )
    manager.async_lookup_server.send_response_to_scheduler.assert_called_once_with(
        "req", 16
    )
    assert result == [[("k0", kept)], []]
    assert _total_releases(later) == 1

    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.metadata = mock.Mock(worker_id=0)
    engine.event_manager = mock.Mock()
    engine.event_manager.get_event_status.return_value = EventStatus.DONE
    engine.event_manager.pop_event.return_value = task
    if consumer == "cleanup":
        engine.cleanup_memory_objs("req")
        assert _total_releases(kept) == 1
    else:
        owned = [(0, "k0", 0, 16), (2, "k2", 32, 48)]
        got, first_fail = engine._pcp_shard_take_prefetched(owned, 3, "req")
        assert got == {0: kept} and first_fail == 2
        assert _total_releases(kept) == 0  # in use by the load
    assert _total_releases(later) == 1
    assert _total_releases(short_tail) == 0


def test_take_prefetched_reports_unusable_requests():
    """No request id, or a prefetch that is not done: the rank reports its
    first owned chunk as missing and does not raise."""
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.metadata = mock.Mock(worker_id=1)
    engine.event_manager = mock.Mock()
    owned = [(1, "k1", 16, 32)]
    with mock.patch.object(cache_engine.logger, "error") as error:
        assert engine._pcp_shard_take_prefetched(owned, 4, None) == ({}, 1)
    assert error.called
    engine.event_manager.get_event_status.return_value = EventStatus.ONGOING
    with mock.patch.object(cache_engine.logger, "warning") as warning:
        assert engine._pcp_shard_take_prefetched(owned, 4, "req") == ({}, 1)
    assert warning.called
    engine.event_manager.pop_event.assert_not_called()


def test_release_logs_and_goes_on():
    """A failing release must not keep the rank from the collectives."""
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.metadata = mock.Mock(worker_id=0)
    bad, good = _memory_obj(), _memory_obj()
    bad.ref_count_down.side_effect = RuntimeError("ref count")
    engine._pcp_shard_release([bad, good], unpin=True)
    good.unpin.assert_called_once()
    good.ref_count_down.assert_called_once()
