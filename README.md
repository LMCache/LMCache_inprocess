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
miss for that request. Legacy lookup returns a stable miss on timeout until the
scheduler advances the request, and retains the ID until workers that received
the lookup have replied and their cleanup messages have been queued. Lost or duplicate legacy replies can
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

Completed locally: split lookup, scheduler admission, prefetch ownership and
retryable cleanup, repeated retrieval, cache-policy-aware eviction, and disk
failure handling. Mail-identified allocator, scheduler, and lookup-wrapper helpers
have type annotations;
worker memory-release notifications use the lock initialized at startup;
the repeat-retrieval test fixture initializes that lock as well. Targeted race
and shutdown tests restore patched methods when each test ends.
LFU batch eviction keeps unselected or ineligible layer groups
in the policy index. Layerwise and blending prefetch account for per-layer buffer
sizes; controlled tests cover local CPU and disk, Redis, loopback S3, P2P,
and local ZeroMQ communication. The [review audit](docs/pr35-review-audit.md)
records individual findings, validation and configuration limits.

Remaining: real GPU/vLLM, RDMA, cloud S3, cross-host P2P and mixed-version
validation; upstream's public allocator API does not expose free spans; legacy
lookup lacks generation protection and remote cleanup acknowledgements.
Legacy cleanup is forwarded through statistics and hit-limit wrappers;
async cached hits initiated through the hit-limit wrapper retain the configured
limit. If a query was initiated outside that wrapper, its original length is
unavailable and the cached result is passed through. Request completion clears
its timeout result marker. Continuous release
failures and unanswered legacy requests can retain state.
The wheel also includes an existing TensorRT compatibility shim not currently
listed in the repository packaging guidance. PR #35 remains one large change
and awaits maintainer review.
