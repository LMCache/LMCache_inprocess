# LMCache InProcess

`lmcache_inprocess` packages LMCache's legacy in-process engine separately from
the main [LMCache](https://github.com/LMCache/LMCache) distribution. It keeps the
existing Python import path, `lmcache.inprocess`, so current vLLM, TensorRT-LLM,
configuration, and plugin integrations do not need an API rename.

The wheel also supplies
`lmcache.integration.vllm.vllm_v1_adapter` as a compatibility re-export because
vLLM's connector imports that canonical path. The implementation remains under
`lmcache.inprocess.integration.vllm`.

The source snapshot is synchronized through LMCache `dev` commit
[`05fdc2013b41484f0d834ec2d30b019fd426a56c`](https://github.com/LMCache/LMCache/commit/05fdc2013b41484f0d834ec2d30b019fd426a56c).
[`UPSTREAM_REVISION`](UPSTREAM_REVISION) records the LMCache revision that CI and
the accelerator pipelines install and test against.

## Install

Install a compatible LMCache build first, then this package:

```bash
python -m pip install 'lmcache>=0.5.9.dev0'
python -m pip install lmcache_inprocess
```

To run on the rolling LMCache nightly CUDA 13.0 wheels instead of a release:

```bash
uv pip install lmcache --pre \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --find-links https://github.com/LMCache/LMCache/releases/expanded_assets/nightly \
  --index-strategy unsafe-best-match
uv pip install lmcache_inprocess
```

For development against LMCache `dev`:

```bash
NO_GPU_EXT=1 python -m pip install \
  'lmcache @ git+https://github.com/LMCache/LMCache.git@dev'
python -m pip install -e . --no-deps
```

The distribution is pure Python. Native extensions remain owned and shipped by
the `lmcache` dependency. A CLI-only `NO_NATIVE_EXT=1` LMCache installation is
not sufficient because the in-process engine requires LMCache's common native
operations; CPU validation uses `NO_GPU_EXT=1`.

## Compatibility contract

- Distribution name: `lmcache_inprocess`
- Import namespace: `lmcache.inprocess`
- Compatibility imports: `lmcache.integration.vllm.vllm_v1_adapter` and
  `lmcache.integration.tensorrt_llm.tensorrt_adapter`
- Base dependency: `lmcache>=0.5.9.dev0` (LMCache v0.5.9rc1 or later, or a
  nightly `0.5.9.devN` wheel; v0.5.8 and earlier use the old shared-module
  layout and are not supported)
- Python: 3.10 through 3.14
- Supported source of shared native extensions: the installed `lmcache` package

Because both distributions contribute files below the top-level `lmcache`
directory, install and uninstall them with the same environment manager. A
compatible LMCache release must stop shipping each extracted path, including
the compatibility imports above, to avoid overlapping wheel ownership.

TensorRT-LLM's `lmcache` connector preset imports the compatibility path above,
which forwards to `lmcache.inprocess.integration.tensorrt_llm.tensorrt_adapter`.
Install this distribution for that preset. The `lmcache-mp` adapter remains
owned by LMCache. When upgrading across the extraction, upgrade LMCache first
and then install or reinstall this distribution so the shim remains installed.

## Experimental parallel disk prefetch failure handling

Parallel reads wait for all submitted tasks before reclaiming buffers after an
exception. Successful buffers beyond a failed chunk are released, and a
non-standard worker exception is reported to the caller with its cause.
If task submission fails partway through, already-submitted reads are awaited
and undelivered buffers are reclaimed. A local test also covers cancellation
of a queued read while another read is active. Ambiguous partial side effects
in reference operations, production shutdown and GPU behavior remain unverified.

## Experimental legacy lookup cleanup

Completed locally: late legacy lookup responses trigger cleanup through the
same worker socket dispatcher used by queries; request IDs remain reserved
while cleanup sends are pending or retrying. Worker PUSH sends have a finite
timeout (default 1000 ms), configurable with the positive integer extra config
`lookup_zmq_send_timeout_ms`; split lookup send timeouts fall back to a cache
miss for that request. Legacy lookup also returns a miss and retains the ID
until the workers that received the partial lookup have replied and their
cleanup messages have been queued. Lost or duplicate legacy replies can
prevent or compromise safe ID reuse. CPU tests include a real client
and a separate local ZeroMQ worker process with a stub storage engine.

Not yet validated: actual vLLM and GPU execution, delivery after disconnect,
sustained network failure and concurrent shutdown, mixed protocol versions and
filesystem or multi-host behavior. Enqueueing a cleanup does not prove the
worker executed it. This remains an experimental local candidate.

The local review checklist is in the [PR #35 review audit](docs/pr35-review-audit.md).

## Development and validation

```bash
python -m pip install -r requirements/test.txt
python -m build
python -m twine check dist/*
python -m pytest -q tests/smoke
python -m pytest -q tests/inprocess/v1/test_mock_gpu_connector.py
```

CI builds and installs the wheel in a clean environment, runs CPU smoke tests,
and tests compatibility against a pinned LMCache revision and current LMCache
`dev`. GPU end-to-end validation is available through the manual workflow in
`.github/workflows/gpu-e2e.yml` on a repository runner labeled
`self-hosted`, `linux`, `x64`, `gpu`, and `h200`.

## Local integration candidate

Completed locally: split lookup, prefetch ownership, disk write and prefetch
changes have been combined and tested with CPU objects and local files.
Repeated retrieval is enabled by default for asynchronous local CPU storage
with optional local disk, P2P, a standard `redis://` or `s3://` remote. Set
`extra_config.experimental_repeat_retrieval` to Boolean `false` to retain
single-use behavior. Layerwise async repeated retrieval is supported for local
CPU, disk, P2P and standard Redis or S3. Blending with layerwise retrieval
also enables repeat retrieval; segmented local CPU prefetch and the blending
generator have been tested on CPU and local disk with device and model
substitutes, including a missing layer. The adapter reports missing segment
blocks from the final retrieval mask, excluding separators and already-cached
tokens. Other backends and real GPU/vLLM remain unverified. PD, other remote protocols,
GDS, Maru, NIXL, plugin storage and non-layerwise blending do not auto-enable
repeated retrieval; explicitly enabling it in those configurations is rejected. Controlled P2P get tests
cover engine/storage-manager handoff, sender request handling, data bytes,
repeat reads and cleanup, including layerwise keys, using a controlled in-process transfer; real network
and DMA remain unverified. Local Redis end-to-end tests cover repeated reads
and missing data, including layerwise reads;  cross-host Redis and TLS are unverified. S3 repeated reads
are tested with the real CRT client over loopback HTTP, including layerwise
reads and missing layers; cloud S3 and TLS remain unverified.

The scheduler integration uses connector hooks instead of a class-level scheduler
patch. Host-memory return now uses a public storage-manager notification. CPU
and disk async lease lookups do not accumulate synchronous lookup keys. Default
async lookups retain cleanup requests that arrive before event registration.
Controlled adapter tests cover admission fallback for PD and CPU configurations.
Split lookup supports chunk-statistics and hit-limiting wrappers, including
both together. Scheduler bypass and external lookup clients remain unsupported
with split lookup.
Unmatched cancelled split-lookup epochs are retained for at most 300 seconds
and 8192 entries by default. Positive integer `extra_config` values
`tier_cancelled_epoch_ttl_seconds` and `tier_cancelled_epoch_limit` adjust the
bounds. A cancelled lookup arriving after eviction may run; in-flight
cancellations are retained until completion. Prometheus exposes tier cancellation,
open, in-flight and abort counts.

P2P deferred lookups carry attempt-specific peer information for cleanup;
cancelled GETs retain buffers until the controlled transfer completes, and
pre-send allocation and index failures release acquired buffers. See the
[review audit](docs/pr35-review-audit.md) for the test scope and remaining work.

## Repository layout

- `lmcache/inprocess/`: package source
- `lmcache/integration/`: compatibility shims for inference-engine import paths
- `tests/inprocess/`: copied unit and integration tests
- `examples/inprocess/`: in-process examples
- `benchmarks/inprocess/`: in-process benchmarks
- `docs/source/legacy/`: in-process documentation migrated from LMCache
- `scripts/sync_from_lmcache.sh`: reproducible upstream refresh helper

## Release

Create a GitHub release with a `vX.Y.Z` tag. The release workflow builds the
source distribution and universal wheel, validates both, uploads them as GitHub
release artifacts, and publishes to PyPI through Trusted Publishing when the
`pypi` environment is configured for this repository.

## PR 35 implementation status

- Completed: split lookup and prefetch ownership handling, bounded cancellation
  tracking, cleanup acknowledgements and retry of failed resource releases.
  A batch skipped for missing attention metadata releases all its prefetches. A
  concurrent cancellation at DONE publication releases each owned result once.
  Split lookup responses are counted once per configured worker; the scheduler
  and workers must use compatible versions that include worker identity. Legacy
  responses with worker identity are also deduplicated.
  Legacy aborts with no registered lookup expire after 300 seconds when
  polled and are capped at 8192 entries; active lookups remain tracked until
  cleanup.
  CPU-backed regression tests and local ZeroMQ IPC tests cover these paths;
  the latest release-retry regression passed 341 tests. Full pre-commit,
  compilation and package checks passed locally. The installed wheel passed
  the CI-pinned Python 3.12 smoke and focused CPU tests locally. Cancellation
  reads its current epoch only when needed and documents its return value. CPU pre-eviction tests
  follow the corresponding source directory. Controlled P2P tests now cover
  the engine-to-storage-manager repeat-read path. Failed CPU lookup pin rollbacks
  are retained for retry without affecting independently held pins; disk lookup
  pin rollbacks and failed disk prefetch buffer releases use the same retry
  mechanism, including preparation failures and cancelled reads. Disk-tail
  cleanup tests verify failed pin releases are retried without affecting others. Failed disk
  write reference releases are retried after capacity and task rollback.
  Missing disk metadata and write tensors use explicit runtime validation,
  including when Python optimization disables assertions.
  When a later tier fails to start, failed CPU result reference releases are
  retained for retry without releasing another request's pin; the
  shared CPU allocator closes after dependent backends. Empty layerwise
  lookups return an empty mask without starting a device transfer. Layerwise
  reads retain references through device synchronization and preserve pins
  owned by other requests; abandoned reads hand their results to cleanup.
  Consecutive direct and async-prefetched layerwise reads are tested with local
  CPU and disk, including cancellation and device synchronization failures. The vLLM
  layerwise adapter forwards request identity and lookup epoch to the lease. It
  reports blocks missing from the final layerwise retrieval mask.
  Zero-epoch cleanup selects the current request generation across events and
  repeat-read leases and does not take a newer stamped event arriving during
  cleanup; worker cancellation uses that same selected generation. Lookup phase
  APIs document all six states and their return semantics. The
  tier pipeline groups its public classes before module functions. Admission
  keeps only request state used for scheduling.
  Finished requests clear their preemption state directly and idempotently;
  the focused regression passed 68 tests and installed-wheel smoke passed 6.
  S3 batch cancellation waits for started downloads before releasing buffers;
  failed releases remain queued for retry, including size mismatches and
  failed or cancelled downloads. Remote prefetch
  cleanup preserves pins owned by other holders. Redis prefetch returns a
  contiguous prefix and retries release of discarded buffers. A backend
  that fails to close remains registered for retry instead of being replaced.
- Tier scheduler capacity and drain tests restore patched methods after each test.
  Related scheduling, concurrency and storage regressions passed 179 tests.
- The allocatable-capacity API documents its allocator type and unknown-capacity
  behavior; 76 CPU allocator and tier scheduler regression tests passed.
- Blending forwards request identity, configuration and epoch; local CPU
  segmented CPU and disk prefetch can be read repeatedly through the blending
  generator, including a missing-layer case. Missing segment blocks are reported
  to vLLM; 357 related tests passed and 4 skipped with model/device substitutes.
  Real GPU/vLLM behavior remains unverified.
- Async segmented lookups preserve separator positions and send actual segment
  lengths separately for P2P buffer allocation. Old requests lacking lengths
  cannot use P2P blending; mixed-version workers need separate verification.
  Controlled P2P tests cover engine-to-backend segment prefetch, repeated reads,
  partial hits and cleanup; real network and GPU remain unverified. Related
  regressions passed 428 tests with 2 skipped.
- Legacy lookup retains the failing worker after an ambiguous send error, so
  its response can be cleaned up; an unanswered send remains tracked. The
  existing worker-failure regressions are retained. Cleanup retries skip workers
  whose sends already succeeded; ambiguous failures can still be delivered twice.
  Client close retains connections while registered legacy cleanup is pending,
  and can be retried once responses and local sends complete.
- Split-prefetch capacity counts layer objects and rounds long segments up,
  while excluding CPU objects already resident. Fragmented free slots do not
  guarantee a contiguous allocation; ordinary failure handling still applies.
- Remaining: the wheel includes the existing TensorRT compatibility shim, which
  smoke tests require but the repository guidance does not currently list;
  resolve that packaging-guidance mismatch. Real GPU/vLLM, S3, RDMA and multi-host validation; repeat
  retrieval for unsupported configurations listed above; and further verification of
  shutdown races, process failures and ambiguous release side effects. Legacy
  lookup has no generation protection for late replies after ID reuse. An
  earlier local IPC worker exited abnormally once and its cause is unknown.
  PR #35 remains open and is being reviewed as one change.

The [review audit](docs/pr35-review-audit.md) tracks individual review points.
