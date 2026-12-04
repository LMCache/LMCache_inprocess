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

## Local PR #35 integration status

This separate candidate adds an experimental request-generation retrieval
lease, tested with CPU objects. It is disabled by default. To enable it, set
`extra_config.experimental_repeat_retrieval` to the Boolean `true` with
asynchronous loading and local CPU storage enabled. This experimental option
allows local disk, but rejects layerwise, blending, PD, P2P, remote, NIXL and
plugin storage.
The engine creates the lease at initialization and retires it at request cleanup
or close; the vLLM integration passes the lookup epoch at cleanup. Actual vLLM
and GPU operation have not been validated, so this is not ready for production.
Backend creation and recreation validate this mode before changing backends;
the option cannot be switched after engine initialization. Direct backend
closure during active reads and concurrent external configuration mutation
remain unverified.
Event claims and cleanup use one lock. A local test runs legacy CPU lookup
and prefetch on a separate event-loop thread before two reads and cleanup. A
split-lookup test also exercises automatic queue draining and epoch-tagged
responses. The storage manager is partially constructed, and capacity, GPU and
response delivery are mocked. Additional legacy and split tests construct a
real storage manager and disk backend from configuration, verify two reads
and short-read cleanup, and close the manager. Their CPU allocator is a
test allocator; GPU copies and response delivery are mocked.
The lease-enabled path accounts for duplicate keys and repeated token positions;
its exception handling assumes failed reference operations have no side effect.
A controlled two-tier test also covers one key backed by two CPU objects,
including repeated retrieval and retirement; real tier I/O was not exercised.
It conservatively synchronizes relevant devices before releasing successful
transfer borrows; real GPU behavior and the performance cost are unverified.
The test lease path blocks new retrievals during close and waits for active
ones before retiring leases; other operations during shutdown remain untested.
For the lease-enabled legacy path, a pending lookup token covers cancellation
before event registration; close waits for its coroutine and prefetch callback.
Completed unclaimed events are also retired at close. Untracked in-flight
events and other shutdown paths remain open.
The experimental close path rejects calls from the storage event-loop thread
to avoid waiting on work that only that thread can complete.
Waiting for tracked work uses `blocking_timeout_secs`; a timeout keeps storage
open and allows close to be retried after the work finishes.
In the lease-enabled path, CPU-tier removal waits for independent pins; direct object
unpins outside the engine/backend may delay removal until the next recheck.
Claimed CPU prefetch pins are tracked by object identity so a force removal
can invalidate the old pin without consuming a later holder's pin.
Close refuses to destroy storage while a registered CPU removal remains pinned;
other untracked pins and concurrent operations are not covered by this guard.
Controlled tests of the actual PD remove methods show different sync/async
reference ownership and a possible stale async dictionary entry after the
last external reference is released; transport was not exercised.
Experimental PD identity-based removal is connected to test-path lease
retirement; the experimental option rejects PD backends.
Failed retirement can be retried if a failed release did not change its count.
Stale publication
prevention, GPU synchronization and bounded cleanup remain open; see
`docs/pr35-repeat-retrieve-plan.md`.

Completed in the local integration branch: compatibility with the upstream
module layout; opt-in preload pool configuration; store admission fallback and
cache-policy fixes; prefetch ownership, cancellation and error-path changes;
and documentation and review-driven API cleanup. Disk-write, disk-prefetch,
and release-once work also have separate local candidate checkouts.

Still open: a complete reviewable split of the original PR, replacement of the
class-level vLLM scheduler patch, allocator private free-list dependence,
repeated retrieval beyond the experimental CPU configuration, and validation
with real vLLM, multiple processes and GPU devices. The candidates and integration branch have not been pushed.
Response epoch registration, aggregation and cancellation are synchronized.
Partial lookup-send failures retire the matching local generation and attempt
nonblocking worker cleanup; cleanup delivery is not guaranteed on failure.
Disk put preparation failures roll back their reservations; failures sending
an ADMIT notification after local publication are logged and are not retried.
Reference acquisition failure also rolls back admission when the failed
acquisition has not changed the reference count.
Chunk alignment uses the address manager's public sizing method when needed;
free-slot accounting still depends on its private free list and lock, and
returns unknown if either is unavailable.
The disk test fixture waits for its event-loop workers to exit. Backend close
waits for disk workers before closing the notification sender; concurrent new
submissions and real notification delivery during shutdown remain unverified.
The individual changes, test scope, known limitations and earlier run records
are retained in the [integration plan](docs/pr35-original-integration-plan.md)
and [integration history](docs/pr35-integration-history.md).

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

## PR 35 candidate status

The CPU backend provides an opt-in handoff that keeps a lookup pin lease
registered after prefetch obtains references. In the lease-enabled legacy
lookup and split lookup paths, each CPU prefetch result carries its own lease
through retrieval, cancellation and close, including repeated keys; forced
removal invalidates the original leases. A controlled duplicate-key cancellation
test also verifies that a failed pin release can be retried independently. Unclaimed-event cancellation preserves failed releases for retry. A close attempt
refuses to close storage when a registered prefetch event is still ongoing;
it also waits for a split metadata lookup that has not yet queued its GET.
Queued tier jobs with verifiable pin leases are released before close, with
failed pin releases retained for retry. Started split GETs in the lease-enabled path
keep storage open through their completion callback; startup and error-response
failure also clear the background tracker. A controlled two-tier test covers
cancellation when the second GET fails before the first task executes.
Synchronous aggregate creation failure also cancels unstarted GETs and releases
their pins, and a task-creation exception closes the unscheduled aggregate
coroutine. A completed CPU GET is reclaimed if a later tier cannot start. Cancelled disk
GETs wait for their shielded reads and reclaim staging buffers before returning;
a temporary-file test checks the bytes actually read from disk.
Tier event registration failures retain a completion callback to
reclaim the prefetched objects.
**Not yet completed:** duplicate-key failure recovery across all backends, split
lookup in-flight shutdown,
cleanup failure retry in every path, production enablement, real GPU and PD
network verification. The wheel also
contains a previously tracked TensorRT shim outside the package boundary stated
in AGENTS.md; its packaging status needs review.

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
