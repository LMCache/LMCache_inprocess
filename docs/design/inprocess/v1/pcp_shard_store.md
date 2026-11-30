# PCP Shard Store

## Problem

An MLA model served by vLLM with tensor parallel size 1 and prefill context parallel (PCP) size N holds the same KV cache on each of its N ranks. LMCache handles a replicated KV cache with `save_only_first_rank`: rank 0 stores every chunk, and on a hit rank 0 loads every chunk and broadcasts each one to the other ranks.

Rank 0 then does all the work of a hit and of a store:

- it copies every chunk between its GPU and CPU memory, one rank's copy bandwidth for N ranks;
- it holds the whole local CPU cache, on one process and one NUMA placement;
- every chunk is broadcast from the same source.

The other N - 1 ranks wait.

## Solution: each chunk has an owner rank

With `extra_config: {pcp_shard_store: true}` chunk `i` of a prompt belongs to rank `i % world_size`, where `i = start_token // chunk_size` is counted from token 0 of the prompt. The owner is a function of the chunk's position only, so the scheduler and every rank compute it without talking to each other.

The pure logic lives in `lmcache/inprocess/v1/pcp_shard.py`; the engine side is `_pcp_shard_lookup`, `_pcp_shard_fetch_owned` and `_pcp_shard_retrieve` in `cache_engine.py`.

### When the mode is active

`pcp_shard.shard_store_enabled(config, use_mla, world_size)` decides, and everything that needs the answer calls it: the engine, the lookup client, the config getters for the lookup server and LMCache worker ranks, `LocalCPUBackend` and `RemoteBackend`. It is a pure function of its arguments, so the scheduler process and all worker processes agree.

The mode is active when it is requested, the model is MLA with `save_only_first_rank`, and `world_size > 1`. When it is requested together with a feature it does not support, the function raises `ValueError` instead of returning `False`: a silent fallback on one process and not on another would make the ranks disagree on who owns a chunk.

Unsupported: `use_layerwise`, `enable_blending`, `enable_scheduler_bypass_lookup`, `enable_pd`, `enable_p2p`, `external_lookup_client`, `enable_kv_events` and the Maru backend (`maru_path`). KV events are excluded because vLLM publishes a connector event only when every worker that reports events in a step reports that event, and a sharded chunk is stored, and so reported, by its owner alone. `MaruBackend` writes from rank 0 only, so the other ranks' chunks would never reach it.

### Store

Every rank runs the store path and skips the chunks it does not own. Each rank therefore copies about 1/N of the chunks from its GPU and puts them in its own storage.

### Lookup

Every rank runs a lookup server (`lookup_server_worker_ids` is overridden). The server calls `LMCacheEngine.shard_lookup()`, which checks only the chunks the rank owns. Rank `r` answers with the start token of its first owned miss, or with the end of the last chunk when all its owned chunks are present. A rank that owns no chunk of the prompt answers with the end of the last chunk.

The lookup client already takes the minimum of the answers. That minimum is the longest prefix in which every chunk is present on its owner:

```
world_size = 4, 10 chunks, chunk 6 missing on its owner (rank 2)

rank 0 owns 0, 4, 8   all present   -> end of chunk 9
rank 1 owns 1, 5, 9   all present   -> end of chunk 9
rank 2 owns 2, 6      6 missing     -> start of chunk 6
rank 3 owns 3, 7      all present   -> end of chunk 9

minimum = start of chunk 6 = 6 chunks hit
```

The client's warning about ranks answering differently is skipped in this mode, since different answers are expected.

`LMCacheEngine.lookup()` keeps its meaning, the prefix this rank itself holds. Its other callers (`move`, `compress`, `decompress`, the controller's pin) therefore see at most the first chunk of a prompt on rank 0 and nothing on the other ranks; these operations are not supported with the mode.

### Retrieve

A load issues collectives (broadcasts), and every rank must issue the same collectives in the same order or the group hangs. A rank cannot let what it found locally decide which collectives it runs. The protocol is therefore:

1. Every rank fetches the chunks it owns from its storage and copies them to its device. A storage error or a missing chunk is recorded, not raised.
2. Every rank builds a `ShardMsg`: a fingerprint of the chunk list it was asked to load, the index of its first owned chunk that failed (or the number of chunks), and the `MemoryObjMetadata` of each chunk it fetched.
3. `exchange()`: `world_size` object broadcasts, source 0 to `world_size - 1`. Afterwards every rank holds the same list of messages.
4. `agree_prefix()`: computed from that list, so the same on every rank. It is 0 if a message is missing or the fingerprints differ; otherwise the smallest first-failed index, cut at the first chunk whose owner sent no metadata.
5. `broadcast_chunks()`: for `j` in `0 .. prefix - 1`, one tensor broadcast from the owner of chunk `j`. The other ranks allocate their receive buffer from the owner's metadata.
6. Every rank passes the `prefix` chunks to its GPU connector.

The number and order of collectives depend only on `world_size` and on the agreed prefix, never on one rank's local result.

Failure handling follows from that rule:

- A rank whose LMCache is unhealthy still takes part. It reports its first owned chunk as failed, so every rank loads only the chunks before it.
- A rank that fails to fetch or stage a chunk reports that chunk as its first failure.
- Ranks that were asked for different chunk lists have different fingerprints; nobody loads anything.

Not handled: a rank that cannot allocate a device buffer to receive a chunk (out of GPU memory) leaves the sequence while the others wait in the broadcast. The default mode has the same exposure, since its non-first ranks also allocate a receive buffer per chunk.

The object broadcasts cost `world_size` small collectives per load. A single gather would do, but the engine is given only `broadcast` and `broadcast_object` functions.

### Async loading

With `enable_async_loading` each rank's async lookup checks and prefetches only the chunks it owns. `pcp_shard.async_lookup_keys()` gives the storage manager those keys together with a cumulative-length list built so that "k owned chunks found" maps to the same answer as the blocking lookup: the start of the rank's (k+1)-th owned chunk, or the end of the last chunk. A rank that finds none of its chunks answers with the start of its first owned chunk, not 0. The async lookup client takes the minimum, as the blocking client does.

On retrieve a rank takes its prefetched objects (`_pcp_shard_take_prefetched`, `pcp_shard.select_prefetched()`) instead of fetching, keeps the ones before its first owned miss and releases the rest. The exchange and the broadcasts are unchanged.

The remote backend's non-blocking get reads under the worker-0 key in `remote_enable_mla_worker_id_as0` mode, as the blocking get and the async contains already do.

### Storage

- Local CPU backend: every rank allocates. `max_local_cpu_size` stays the node's total; each rank gets it divided by `local_world_size`, and the cap from available system memory is divided the same way. `first_rank_max_local_cpu_size` is not used. All ranks are expected on one node: `calculate_local_rank_and_world_size` does not know about PCP ranks spread over nodes.
- Remote backend: every rank puts the chunks it owns. With `remote_enable_mla_worker_id_as0` they go under the worker-0 key, the key rank 0 uses in the default mode, so chunks written in either mode are readable in the other.
- Controller: unless `lmcache_worker_ids` is set, every rank runs an LMCache worker, because each rank holds different chunks.
- `clear` runs on every rank.

### vLLM broadcast group

The owner of a chunk is an LMCache worker id, and it is used as the broadcast source. That is only right if the broadcast group spans all ranks and a rank's position in the group equals its worker id. With TP 1 x PCP N that is vLLM's PCP group, not the TP group (which has one rank).

`vllm_service_factory._broadcast_group()` picks the PCP group when the TP group has one rank and the PCP group has more. This also corrects the default MLA mode under TP 1 x PCP N, where rank 0's broadcasts over a one-rank TP group reached nobody. The factory then calls `pcp_shard.check_broadcast_group()` with the group's size and this rank's position in it, which raises `ValueError` on a mismatch.

TP > 1 together with PCP > 1 is not handled: the TP group is kept, and shard mode refuses to start because that group does not span every rank.

## Tests

- `tests/inprocess/v1/pcp_shard/test_pcp_shard_logic.py`: the pure functions. The lookup rule is checked against a reference for every presence pattern of up to 10 chunks.
- `test_pcp_shard_config.py`: where the mode is active, the rejected combinations, the lookup client.
- `test_pcp_shard_remote.py`: remote puts of a non-first rank, with the mode on and off.
- `test_pcp_shard_gloo.py`: real processes on the gloo backend. `protocol_harness.py` runs the exchange and broadcast protocol with random failures, raising ranks and mismatched chunk lists; `engine_harness.py` runs a real `LMCacheEngine` per rank through store, lookup, retrieve, eviction, storage failures and an unhealthy rank.
- `test_pcp_shard_async_logic.py`: the async key and cumulative-length rule and the choice of prefetched chunks; the gloo engine harness has async scenarios.
- `tests/inprocess/integration/vllm/test_vllm_broadcast_group.py`: the choice of broadcast group.
