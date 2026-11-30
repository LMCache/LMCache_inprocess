# SPDX-License-Identifier: Apache-2.0
"""Sharded LMCache store/load across the ranks of an MLA model
whose KV cache is replicated on every rank (vLLM prefill context parallel,
TP1 x PCP N).

Default MLA mode (save_only_first_rank): rank 0 stores every chunk and, on a
hit, loads every chunk and broadcasts each one to the other ranks.

Shard mode (extra_config ``pcp_shard_store: true``):

* Store: chunk i (i = start // chunk_size, counted from token 0) is stored only
  by its owner rank ``i % world_size``.
* Lookup: every rank runs a lookup server and checks only the chunks it owns.
  Rank r answers with the start token of its first owned miss (or the end of
  the last chunk when all its owned chunks hit). The scheduler client already
  takes the minimum over ranks, and that minimum is exactly the longest prefix
  in which every chunk is present on its owner.
* Retrieve: every rank fetches the chunks it owns, then all ranks exchange one
  small message each (``world_size`` object broadcasts, the same order on every
  rank) carrying a fingerprint of the chunk list, the rank's first failed chunk
  and the metadata of its fetched chunks. From these identical messages every
  rank computes the same prefix, then chunk j < prefix is broadcast from its
  owner (``j % world_size``) in chunk order. Every rank therefore issues the
  same collectives in the same order, whatever each one found locally.

This module holds the pure logic (no engine state) so it can be unit tested
without GPUs. Design: docs/design/inprocess/v1/pcp_shard_store.md.
"""

# Standard
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)
import hashlib

if TYPE_CHECKING:
    # Third Party
    import torch

EXTRA_KEY = "pcp_shard_store"

_TRUE = {"1", "true", "yes", "on"}


class EngineConfig(Protocol):
    """The part of LMCacheEngineConfig this module reads. The config class is
    built at import time, so it cannot be named as a type; config.py also
    imports this module."""

    def get_extra_config_value(self, key: str, default_value: Any = None) -> Any:
        """Value of an extra_config key, or ``default_value``."""
        ...


@dataclass(frozen=True)
class ShardMsg:
    """What one rank tells the others before a sharded load.

    Attributes:
        fingerprint: fingerprint() of the chunk list this rank is loading.
        first_failed: index of the first chunk this rank owns and could not
            fetch, or the number of chunks when it fetched all of them.
        metas: chunk index -> MemoryObjMetadata.to_dict() of each chunk this
            rank fetched; receivers allocate their buffers from it.
    """

    fingerprint: str
    first_failed: int
    metas: Dict[int, Dict[str, Any]] = field(default_factory=dict)


def shard_store_requested(config: EngineConfig) -> bool:
    """Whether the config asks for shard mode.

    Args:
        config: the engine config; reads extra_config ``pcp_shard_store``.

    Returns:
        True for a true bool or one of the strings 1/true/yes/on (any case).
    """
    value = config.get_extra_config_value(EXTRA_KEY, False)
    if isinstance(value, str):
        return value.strip().lower() in _TRUE
    return bool(value)


def shard_store_enabled(config: EngineConfig, use_mla: bool, world_size: int) -> bool:
    """Whether shard mode is active for this engine / scheduler.

    Active only when requested, MLA with save_only_first_rank, and
    world_size > 1. A pure function of its arguments, so the scheduler (lookup
    client) and every worker reach the same answer.

    Args:
        config: the engine config.
        use_mla: whether the model's KV cache is MLA (replicated on every rank).
        world_size: number of ranks of the engine.

    Returns:
        True when chunk i is stored, looked up and loaded by rank
        ``i % world_size``.

    Raises:
        ValueError: shard mode is requested together with a feature it does
            not support. Raised instead of falling back, because the scheduler
            and the workers must never disagree on the mode.
    """
    if not shard_store_requested(config):
        return False
    save_only_first_rank = bool(
        config.get_extra_config_value("save_only_first_rank", use_mla) and use_mla
    )
    if not save_only_first_rank or world_size <= 1:
        return False
    unsupported = [
        name
        for name, on in (
            ("use_layerwise", getattr(config, "use_layerwise", False)),
            ("enable_blending", getattr(config, "enable_blending", False)),
            # vLLM publishes a KV event only when every worker that reports
            # events in a step reports that one, and here a chunk is stored
            # (and reported) by its owner alone.
            ("enable_kv_events", getattr(config, "enable_kv_events", False)),
            (
                "enable_scheduler_bypass_lookup",
                getattr(config, "enable_scheduler_bypass_lookup", False),
            ),
            ("enable_pd", getattr(config, "enable_pd", False)),
            ("enable_p2p", getattr(config, "enable_p2p", False)),
            (
                "external_lookup_client",
                getattr(config, "external_lookup_client", None) is not None,
            ),
        )
        if on
    ]
    if unsupported:
        raise ValueError(
            f"{EXTRA_KEY} does not support: {', '.join(unsupported)}. "
            f"Disable them or turn {EXTRA_KEY} off."
        )
    return True


def check_broadcast_group(
    broadcast_fn: Callable[..., Any], worker_id: int, world_size: int
) -> None:
    """Check that the broadcast group can address every chunk owner.

    The owner of a chunk is a worker_id, used as the broadcast src. That is
    only right when the broadcast group spans all world_size ranks and the
    group rank equals worker_id (TP1 x PCP N: the PCP group).

    Args:
        broadcast_fn: the engine's tensor broadcast function. Checked when it
            is a bound method of a vLLM GroupCoordinator; a plain function
            carries no group to check and is accepted.
        worker_id: this rank's LMCache worker id.
        world_size: number of LMCache ranks.

    Raises:
        ValueError: the group's size or this rank's position in it differs
            from the LMCache ranks.
    """
    group = getattr(broadcast_fn, "__self__", None)
    if group is None:
        return
    g_world = getattr(group, "world_size", None)
    g_rank = getattr(group, "rank_in_group", None)
    if g_world is None or g_rank is None:
        return
    if g_world != world_size or g_rank != worker_id:
        raise ValueError(
            f"{EXTRA_KEY}: broadcast group (world_size={g_world}, "
            f"rank_in_group={g_rank}) does not match the LMCache ranks "
            f"(world_size={world_size}, worker_id={worker_id}); shard mode needs "
            "the broadcast group to span every rank (TP1 x PCP N)."
        )


def chunk_owner(start: int, chunk_size: int, world_size: int) -> int:
    """Owner rank of a chunk.

    Args:
        start: first token of the chunk, counted from token 0 of the prompt.
        chunk_size: tokens per chunk.
        world_size: number of ranks.

    Returns:
        ``(start // chunk_size) % world_size``.
    """
    return (start // chunk_size) % world_size


def owned_positions(
    starts: Sequence[int], chunk_size: int, world_size: int, rank: int
) -> List[int]:
    """Positions of the chunks one rank owns.

    Args:
        starts: first token of every chunk of the request, in order.
        chunk_size: tokens per chunk.
        world_size: number of ranks.
        rank: the rank asked about.

    Returns:
        Ascending positions in ``starts`` whose chunk_owner() is ``rank``.
    """
    return [
        pos
        for pos, start in enumerate(starts)
        if chunk_owner(start, chunk_size, world_size) == rank
    ]


def rank_lookup_tokens(
    bounds: Sequence[Tuple[int, int]],
    owned: Sequence[int],
    owned_hits: int,
) -> int:
    """This rank's lookup answer.

    ``bounds``: (start, end) of every chunk of the request, from token 0.
    ``owned``: positions of the chunks this rank owns (ascending).
    ``owned_hits``: how many of the owned chunks hit, as a prefix of ``owned``.

    Returns the start token of the first owned miss, or the end of the last
    chunk when every owned chunk hit (a rank owning no chunk vouches for all).
    The minimum over ranks is the longest prefix whose every chunk is present
    on its owner.
    """
    if not bounds:
        return 0
    if owned_hits >= len(owned):
        return bounds[-1][1]
    return bounds[owned[owned_hits]][0]


def fingerprint(bounds: Sequence[Tuple[int, int]], chunk_hashes: Sequence[Any]) -> str:
    """Identify the chunk list a rank is about to load.

    Args:
        bounds: (start, end) of every chunk of the request.
        chunk_hashes: the chunk hash of every chunk, in the same order.

    Returns:
        A hex digest that is the same on every rank for the same inputs (it
        does not use the per-process salted ``hash()``).
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(repr((len(bounds), tuple(bounds), tuple(chunk_hashes))).encode())
    return h.hexdigest()


def agree_prefix(
    msgs: Sequence[Optional[ShardMsg]], n_chunks: int, owners: Sequence[int]
) -> int:
    """Number of chunks every rank will load. Deterministic in ``msgs`` (which
    are identical on every rank after the exchange), so all ranks agree.

    Args:
        msgs: one message per rank, indexed by rank; None for a rank whose
            message did not arrive.
        n_chunks: number of chunks of the request.
        owners: owner rank of every chunk.

    Returns:
        0 if any message is missing or the fingerprints differ (ranks were
        asked to load different chunk lists). Otherwise the smallest
        first-failed chunk over ranks, further cut at the first chunk whose
        owner did not send its metadata.
    """
    received = [m for m in msgs if m is not None]
    if not received or len(received) != len(msgs):
        return 0
    if len({m.fingerprint for m in received}) != 1:
        return 0
    prefix = min([n_chunks] + [int(m.first_failed) for m in received])
    prefix = max(prefix, 0)
    for j in range(prefix):
        if j not in received[owners[j]].metas:
            return j
    return prefix


def exchange(
    rank: int,
    world_size: int,
    my_msg: ShardMsg,
    broadcast_object_fn: Callable[[Any, int], Any],
) -> List[Optional[ShardMsg]]:
    """Give every rank every rank's message.

    Runs world_size object broadcasts, src 0..world_size-1, in the same order
    on every rank. One broadcast per rank is the only object collective the
    engine is given (broadcast_object_fn), so a single gather is not possible
    here.

    Args:
        rank: this rank.
        world_size: number of ranks.
        my_msg: this rank's message.
        broadcast_object_fn: ``(obj, src) -> obj``; returns the object the
            rank ``src`` passed in.

    Returns:
        The messages indexed by rank, identical on all ranks.
    """
    msgs: List[Optional[ShardMsg]] = []
    for src in range(world_size):
        obj = my_msg if src == rank else None
        msgs.append(broadcast_object_fn(obj, src))
    return msgs


def broadcast_chunks(
    rank: int,
    prefix: int,
    owners: Sequence[int],
    msgs: Sequence[Optional[ShardMsg]],
    local: Dict[int, "torch.Tensor"],
    make_recv_buffer: Callable[[Dict[str, Any]], "torch.Tensor"],
    broadcast_fn: Callable[["torch.Tensor", int], Any],
) -> Dict[int, "torch.Tensor"]:
    """Broadcast chunk j < prefix from its owner, in chunk order.

    Args:
        rank: this rank.
        prefix: number of chunks to load, from agree_prefix().
        owners: owner rank of every chunk.
        msgs: the exchanged messages, indexed by rank; agree_prefix() returned
            ``prefix`` for them, so none is None when prefix > 0.
        local: chunk index -> uint8 device tensor of shape [nbytes] for the
            chunks this rank owns and sends.
        make_recv_buffer: allocates the uint8 device tensor of shape [nbytes]
            that receives a chunk, from the owner's metadata dict.
        broadcast_fn: ``(tensor, src)``; fills ``tensor`` in place on every
            rank but ``src``.

    Returns:
        Chunk index -> uint8 device tensor of shape [nbytes], for every
        chunk < prefix.
    """
    out: Dict[int, "torch.Tensor"] = {}
    for j in range(prefix):
        src = owners[j]
        if src == rank:
            tensor = local[j]
        else:
            owner_msg = msgs[src]
            if owner_msg is None:
                raise ValueError(f"no message from rank {src}, owner of chunk {j}")
            tensor = make_recv_buffer(owner_msg.metas[j])
        broadcast_fn(tensor, src)
        out[j] = tensor
    return out


# ------------------------------------------------------------ async loading
def async_lookup_keys(
    chunks: Sequence[Tuple[int, int, Any]],
    chunk_size: int,
    world_size: int,
    rank: int,
) -> Tuple[List[Any], List[int]]:
    """Keys and cum_chunk_lengths for this rank's async lookup + prefetch.

    ``chunks``: (start, end, key) of every chunk of the request, from token 0.
    Returns (owned keys, cum) with cum[k] = start of this rank's k-th owned chunk
    and cum[len(owned)] = end of the last chunk, so cum[number of owned chunks
    found and prefetched] equals rank_lookup_tokens(): the async client's minimum
    over ranks is the sharded prefix. No chunks: ([], [0]).
    """
    bounds = [(start, end) for start, end, _ in chunks]
    if not bounds:
        return [], [0]
    owned = owned_positions(
        [start for start, _ in bounds], chunk_size, world_size, rank
    )
    keys = [chunks[pos][2] for pos in owned]
    cum = [bounds[pos][0] for pos in owned] + [bounds[-1][1]]
    return keys, cum


def select_prefetched(
    owned: Sequence[Tuple[int, Any, int, int]],
    n_chunks: int,
    by_key: Dict[Any, Any],
) -> Tuple[Dict[int, Any], int, List[Any]]:
    """This rank's prefetched chunks for a sharded load.

    ``owned``: (pos, key, start, end) of the chunks this rank owns, in order.
    ``by_key``: key -> memory object from this rank's prefetch.
    Returns ({pos: obj} for the owned chunks before the first owned miss,
    position of that miss or n_chunks, prefetched objects not kept).
    """
    kept: Dict[int, Any] = {}
    first_fail = n_chunks
    for pos, key, _, _ in owned:
        obj = by_key.get(key)
        if obj is None:
            first_fail = pos
            break
        kept[pos] = obj
    kept_ids = {id(obj) for obj in kept.values()}
    unused = [obj for obj in by_key.values() if id(obj) not in kept_ids]
    return kept, first_fail, unused
