# In-process split metadata lookup

Split lookup is an optional extension of asynchronous loading. Both
`enable_async_loading` and `split_metadata_lookup` default to false. In the
legacy asynchronous path, a hit response follows prefetch. In split mode, the
lookup response identifies a cached prefix before slow-tier reads are admitted.

1. The scheduler offers a request through the asynchronous lookup client.
2. The worker checks cache metadata and reports the available prefix. The
   scheduler and worker track the request through lookup, queued, reading, and
   preloaded states. A miss, timeout or unavailable capacity can cause normal
   recomputation.
3. Once a prefix is admitted according to the available host-memory budget,
   the worker starts prefetch. Completion is reported back to the scheduler.
4. Retrieval consumes the prefetch result. Cancellation or request completion
   releases unconsumed buffers and pins; cleanup can be retried after failure.
   Split-mode generations distinguish responses from different attempts.

A zero `preload_pool_size` uses one CPU pool. A positive value reserves part
of the effective CPU capacity for prefetch, leaving the remainder for stores.
The reservation is explicit and must fit within the effective capacity; it is
not chosen from benchmark-specific sizes. Unsupported allocator combinations
are rejected. The free-span calculation currently relies on upstream private
allocator fields and falls back when they are unavailable.

Worker cleanup and protocol behavior have local regression coverage; real
GPU/vLLM and multi-host execution have not yet been validated. Legacy messages
do not carry split-mode generation protection. See the
[usage documentation](../../../source/legacy/kv_cache/async_loading.rst) and
[review audit](../../../pr35-review-audit.md) for configuration and current
limitations.
