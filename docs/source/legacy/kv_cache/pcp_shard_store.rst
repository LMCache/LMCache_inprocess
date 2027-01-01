PCP Shard Store
===============

.. warning::

   This page documents the behavior of LMCache's in-process mode (deprecated). Please consider using :doc:`LMCache MP mode </mp/index>` for better feature support and performance.


.. contents:: Table of Contents
   :local:
   :depth: 2

Overview
--------

An MLA model served by vLLM with tensor parallel size 1 and prefill context
parallel (PCP) size N keeps the same KV cache on each of its N ranks. By
default LMCache then stores and loads on rank 0 only
(``save_only_first_rank``): rank 0 copies every chunk from its GPU, holds the
whole CPU cache, and on a hit loads every chunk and broadcasts it to the other
ranks one after another.

With ``pcp_shard_store`` the ranks share that work. Chunk ``i`` of a prompt
(counted from token 0) belongs to rank ``i % N``:

- **Store**: each rank stores only the chunks it owns.
- **Lookup**: each rank checks only the chunks it owns. The scheduler takes
  the smallest answer, which is the longest prefix in which every chunk is
  present on its owner.
- **Retrieve**: each rank fetches the chunks it owns, the ranks agree on the
  prefix all of them can serve, and every chunk of that prefix is broadcast
  from its owner.

The local CPU cache and the copies between GPU and CPU are spread over N
ranks instead of sitting on rank 0.

Configuration
-------------

.. code-block:: yaml

    chunk_size: 256
    local_cpu: true
    max_local_cpu_size: 400
    extra_config:
      pcp_shard_store: true

``pcp_shard_store`` accepts a boolean or one of the strings ``1``, ``true``,
``yes``, ``on``. The mode is active only when all of these hold; otherwise
LMCache behaves as without the key:

- the model uses MLA and ``save_only_first_rank`` is not turned off;
- the engine has more than one rank.

What changes when the mode is active:

- ``max_local_cpu_size`` is the total for one node. Each rank gets
  ``max_local_cpu_size`` divided by the number of ranks on its node.
  ``first_rank_max_local_cpu_size`` is not used.
- Every rank runs a lookup server. ``lookup_server_worker_ids`` is ignored,
  with a warning if it is set to anything but every rank.
- Unless ``lmcache_worker_ids`` is set, every rank runs an LMCache worker, so
  each rank reports its own chunks to the controller.
- With a remote backend, every rank writes the chunks it owns. With
  ``remote_enable_mla_worker_id_as0`` they are written under the worker-0 key,
  as rank 0 writes them in the default mode.

Async loading
-------------

The mode works with ``enable_async_loading``. Each rank then prefetches the
chunks it owns while the request waits in the scheduler, and the load uses the
prefetched chunks.

Requirements and limits
-----------------------

- vLLM must run tensor parallel size 1 with prefill context parallel size N,
  with all N ranks on one node. LMCache checks at startup that the broadcast
  group spans every rank and raises ``ValueError`` if it does not.
- These features are not supported together with the mode, and LMCache raises
  ``ValueError`` at startup when one of them is enabled:
  ``use_layerwise``, ``enable_blending``,
  ``enable_kv_events``, ``enable_scheduler_bypass_lookup``, ``enable_pd``,
  ``enable_p2p``, ``external_lookup_client`` and the Maru backend
  (``maru_path``).
- The controller's pin, move, compress and decompress operations act on the
  prefix one rank holds by itself, which in this mode is at most the first
  chunk of a prompt. Do not rely on them with this mode.
- A chunk is held by one rank. If that rank cannot serve it (evicted, storage
  error, unhealthy LMCache), the load stops at that chunk on every rank and
  vLLM computes the rest of the prompt.
