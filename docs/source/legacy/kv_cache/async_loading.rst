Async Loading
=============

.. warning::

   This page documents the behavior of LMCache's in-process mode (deprecated). Please consider using :doc:`LMCache MP mode </mp/index>` for better feature support and performance.


.. contents:: Table of Contents
   :local:
   :depth: 2

Overview
--------

This document explains the principle, benefits, differences from vLLM PR `19330 <https://github.com/vllm-project/vllm/pull/19330>`_, and limitations of the LMCache ``async_loading`` feature.
It focuses on LMCache v1 integration with vLLM and the internal storage pipeline.

Key change of components in this feature include:

- LMCache async lookup client/server (ZMQ-based)
- Storage manager orchestrating backends and concurrency
- Cache engine async API entrypoints
- vLLM adapter integration points

Split metadata lookup
---------------------

The optional split mode reports the cached prefix before starting slow-tier
reads. It is disabled by default. Enable it in the LMCache YAML configuration:

.. code-block:: yaml

   local_cpu: true
   max_local_cpu_size: 20
   enable_async_loading: true
   split_metadata_lookup: true
   preload_pool_size: 0  # GiB; 0 keeps a single shared CPU pool

Set ``LMCACHE_CONFIG_FILE`` to the configuration file. A positive
``preload_pool_size`` reserves that many GiB within the effective CPU cache
capacity for preload and must be smaller than that capacity. It requires local
CPU storage and both flags above. P2P, CPU NIXL, io_uring and injected allocator
configurations do not support a separate pool. There is no automatic 8/12 GiB
split for a 20 GiB cache.

When both flags are enabled, scheduler bypass and external lookup clients are
rejected. Chunk-statistics and hit-rate-limit wrappers are supported. With
``split_metadata_lookup`` false, asynchronous loading uses the existing eager
prefetch behavior described below. Local disk prefetch batch concurrency is
controlled by ``extra_config.disk_prefetch_concurrency`` (default 128).

For supported async local CPU configurations, including optional local disk,
P2P, standard ``redis://`` or ``s3://`` storage, repeated retrieval is enabled
by default. Layerwise retrieval and layerwise blending are included. Set
``extra_config.experimental_repeat_retrieval`` to ``false`` for single-use
behavior. PD, GDS, Maru, NIXL, plugin storage, other remote protocols and
non-layerwise blending do not enable it automatically and reject an explicit
``true``. Real GPU/model, cross-host P2P and cloud S3 remain unverified.

``extra_config.lookup_zmq_send_timeout_ms`` sets the positive scheduler-to-worker send
timeout in milliseconds (default 1000). Unmatched split-mode cancellations
are retained for at most 300 seconds and 8192 entries by default; the positive
integer ``extra_config.tier_cancelled_epoch_ttl_seconds`` and
``extra_config.tier_cancelled_epoch_limit`` adjust those limits. A request
arriving after its cancellation record expires may run. In-flight cancellation
records remain until completion. Legacy cleanup messages have no delivery
acknowledgement or generation protection.

The scheduler waits for, admits or treats an unavailable prefix as a miss based
on its state and available capacity. When host capacity cannot be measured, the
worker attempts the GET without a capacity check; the full prefix may not fit.
A miss permits normal recomputation. The
implementation has not been validated with real vLLM/GPU execution or all
remote deployment configurations; see the repository README for current
limitations. The protocol and ownership model are described in the
`in-process split lookup design <../../../design/inprocess/v1/split_metadata_lookup.md>`_.

Principle and Theory
--------------------

With split metadata lookup disabled, ``async_loading`` decouples scheduler-side lookup from worker-side prefetch/retrieval, allowing overlap between I/O and computation while preserving prefix-based correctness.

- The scheduler sends lookup requests with token chunk hashes and offsets.
- Worker-side servers perform tiered ``batched_async_contains`` over available backends and eagerly launch non-blocking batched get operations for hit prefixes.
- Completion is tracked via an ``EventManager`` to safely deliver loaded memory objects back to the requesting path.
- A weighted semaphore with an ``AsyncSerializer`` prevents allocator deadlocks by shaping concurrency according to chunk budget.

The following Mermaid sequence diagram illustrates the end-to-end flow:

.. mermaid::

   sequenceDiagram
     autonumber
     participant S as Scheduler (vLLM)
     participant LC as LMCacheAsyncLookupClient
     participant WS as LMCacheAsyncLookupServer (Worker)
     participant SM as StorageManager
     participant BE as Backends (LocalCPU/LocalDisk/FSConnector)
     participant EM as EventManager

     S->>LC: lookup(token_ids, lookup_id, request_configs)
     note right of LC: Hashes + offsets via TokenDatabase
     LC->>WS: ZMQ PUSH multipart [lookup_id, hashes, offsets, configs]
     WS->>SM: async_lookup_and_prefetch(lookup_id, keys, cum_chunk_lengths)
     SM->>BE: batched_async_contains(lookup_id, keys, pin=True)
     alt prefix hit across tiers
       BE-->>SM: num_hit_chunks (per tier)
       SM->>BE: batched_get_non_blocking(lookup_id, hit_prefix)
       BE-->>SM: Future[List[MemoryObj]]
       SM->>EM: add_event(EventType.LOADING, lookup_id, gather_all)
       SM-->>WS: send_response_to_scheduler(lookup_id, retrieved_length)
       WS-->>LC: ZMQ PUSH [lookup_id, num_hit_tokens]
     else cache miss
       SM-->>WS: send_response_to_scheduler(lookup_id, 0)
       WS-->>LC: ZMQ PUSH [lookup_id, 0]
     end


Architecture (Worker Side)
--------------------------

.. mermaid::
   :align: center

   flowchart LR
       subgraph Worker
         direction TB
         A["LMCacheAsyncLookupServer<br/>ZMQ PULL/PUSH"]
         B["StorageManager<br/>Async loop (thread)"]
         C["AsyncSerializer<br/>WeightedSemaphore"]
         D["EventManager<br/>EventType.LOADING"]
       end

       subgraph Backends
         E["LocalCPUBackend<br/>contains/get"]
         F["LocalDiskBackend<br/>async contains/get"]
         G["FSConnector<br/>remote FS"]
       end

       A --> B
       B --> C
       B --> D
       B -.contains/get.-> E
       B -.contains/get.-> F
       B -.contains/get.-> G

       style E fill:#dff,stroke:#333,stroke-width:1px
       style F fill:#ffd,stroke:#333,stroke-width:1px
       style G fill:#dfd,stroke:#333,stroke-width:1px


Benefits
--------

- Performance overlap
    - **I/O–Compute Overlap**: Decoupling lookup/prefetch from loading enables fetching KV chunks while vLLM continues scheduling/computation.
- Robustness and error handling
    - **Event-driven Synchronization**: ``EventManager`` ensures safe hand-off of futures and avoids race conditions between threads and the async loop.
    - **Backpressure & Deadlock Avoidance**: ``AsyncSerializer`` with a weighted semaphore caps concurrent chunk retrievals based on allocator budget, preventing starvation or allocator lockups.
    - **Graceful Miss Path**: Immediate response with ``None`` hit tokens when nothing is retrievable; worker returns quickly without stalling the scheduler.

Comparison with vLLM Load Failure Recovery feature
---------------------------------------------------

The `VLLM_PR_19330 <https://github.com/vllm-project/vllm/pull/19330>`_ introduces a fault recovery mechanism for vLLM's KV connector infrastructure that enables graceful handling of KV cache load failures by automatically detecting failed block loads and rescheduling only affected requests for recomputation from a valid prefix.
By contrast, LMCache’s ``async_loading`` is an externalized caching layer with its own client/server, storage backends, and concurrency control.

Limitations
-----------

- Only works with vllm merged `VLLM_PR_23620 <https://github.com/vllm-project/vllm/pull/23620>`_
- Backend support constraint: This feature currently requires backends that implement ``batched_async_contains``; limited to a few backends, e.g.:
    - ``LocalCpuBackend``
    - ``LocalDiskBackend``
    - ``S3Connector``
    - ``FSConnector``
    - ``RedisConnector/RedisClusterConnector``

Future Work
-----------

- Introduce a default ``batched_async_contains`` implementation, so all backends can support ``async_loading``.
- Add metrics and observability to track the number of asynchronous lookup requests and the number of occupied ``MemoryObj`` instances.
- Improve the lookup framework by passing vLLM prefix cache hit tokens so that async lookup can skip loading parts already hit in vLLM.
