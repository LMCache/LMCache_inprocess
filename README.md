# LMCache InProcess

## Local disk write candidate

This local candidate isolates the disk-write thread pool from PR #35. Disk
writes use a pool sized by `disk_io_threads`; failed submission or writes
roll back their reservation, in-flight marker, reference and cache-policy
entry. The plan and validation scope are in
[`docs/pr35-disk-put-plan.md`](docs/pr35-disk-put-plan.md). It has not been
pushed or submitted as a PR; current upstream compatibility and real disk
performance need separate verification. Concurrent success/failure accounting
is protected by the disk lock and covered by a controlled worker test.
Preparation failures roll back reservations and references. If metadata
publication fails before a key becomes visible, the candidate removes the
written file and rolls back accounting; a visible key and its file are kept.
Writes use a unique temporary file and a non-overwriting hard link to publish
the final path. Existing destinations are preserved, and failed staging or
metadata insertion is cleaned up when possible. Filesystems without hard-link
support reject the put; cleanup failure may leave debris. Crash recovery,
external concurrent replacement remain unverified. A page-aligned O_DIRECT
write through staging and publication was verified on the WSL temporary
filesystem with both mmap and a real CPU allocator object; short writes fail
and descriptors close on error. Worker shutdown checks that the storage event loop is running and rejects
shutdown from that loop thread; the loop stopping after the check is unverified.
If acquiring the put reference fails before changing its count, the admission
reservation is rolled back and a later put can retry.
An ADMIT notification failure is logged after the local entry is published;
the notification is not retried by this candidate.
Four writes through the actual pool were also checked against files in a WSL
temporary directory using buffered I/O and stand-in memory objects.
Backend close blocks new puts, waits for put submissions and disk workers, then
closes the notification sender. Controlled concurrency tests cover simultaneous
close, submission, and callback reentry. Once shutdown starts, failed close
attempts remain closed to new puts and can be retried. Worker shutdown tracks
completed stages when the asynchronous executor fails before shutdown; read
shutdown races remain unverified. A write callback attempting to close its own
backend or worker receives an error instead of waiting for its own thread; the
same guard applies to an active put submission.
The latest WSL disk and storage-manager regression passed 81 tests with RuntimeWarning treated as
an error; Python compilation and source/wheel package checks passed.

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
