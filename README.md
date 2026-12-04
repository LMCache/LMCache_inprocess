# LMCache InProcess

## Local PR #35 integration status

### Disk prefetch prefix split candidate

A second standalone local candidate at `.git/pr35-disk-prefix-candidate`
uses upstream `15b228d` and is now at `ff2fac1`. It handles preparation-stage
misses as well as missing files, short reads and metadata replacement during
reading, caller cancellation, failures before reading starts and legacy
asynchronous disk lookup pin ownership, and later-tier lookup/startup failure.
Its 114
isolated WSL storage tests passed with 23 disk-worker teardown warnings; Ruff,
Python compilation, source/wheel builds and package checks passed. Whole-loop
shutdown, aggregate cancellation, GET runtime failure, non-CPU pin ownership,
synchronous lookup pins and split scheduling remain outside the candidate,
which has not been pushed.

### Failed transfer device identity

Failed retrievals now record explicit device identities on the transfer
thread and synchronize those devices before reclamation, even if a later
cleanup runs with a different current device. Unknown identities and failed
synchronization keep buffers quarantined. Three controlled multi-device cases
and 412 combined WSL tests passed; 23 disk-worker teardown warnings remain.
Ruff, Python compilation, source/wheel builds and package checks passed.
CUDA, XPU, MUSA and HPU behavior on real hardware remains unverified.

### Failed retrieve transfer ownership

When broadcast or GPU-copy setup raises after claiming prefetch buffers, the
engine synchronizes the captured devices before releasing its references and
owned pins. If synchronization fails, it retains the buffers for a later
retry and refuses to close the allocator while they remain unsafe to release.
Seven controlled cases and 409 combined WSL tests passed; the disk suite
emitted 23 asyncio worker teardown warnings. Ruff, Python compilation,
source/wheel builds and package checks passed. Synchronization was stubbed in
the fault tests: actual GPU errors, device-context selection and multi-device
behavior still need validation.

### Upstream PR #26 comparison

The upstream one-release PR remains open and overlaps this branch. Its five
own tests passed in an isolated local checkout, but additional controlled
tests reproduced an ownership leak on GPU-copy exceptions and removal of a
separate request's pin. The integration copy tracks CPU pin ownership and now
has controlled tests for transfer-exception recovery. Details and limitations
are in [the comparison](docs/pr26-prefetch-comparison.md); actual GPU error
synchronization remains unverified.

### Concurrent disk usage accounting

Disk writes now update usage and its monitor under the same lock used by
removal; failed writes roll back usage, capacity and policy in one critical
section. A controlled four-writer mixed success/failure test passed in both
copies. The integration WSL regression passed 402 tests and the isolated disk
candidate passed 90; each run reported 23 disk-worker teardown warnings.
Ruff, Python compilation, source/wheel builds and package checks passed. Real
disk performance and crash recovery remain unverified.

### Disk write split candidate

A separate local clone at `.git/pr35-disk-put-candidate`, based on `15b228d`,
isolates the disk-write thread pool and its tests, currently at `67c747b`. Its
isolated WSL storage regression passed 90 tests. In both copies, failed disk
write submission or execution now removes the failed key from the cache policy
along with its reservation and in-flight marker; the integration regression
passed 402 tests. Both runs had 23 disk-worker teardown warnings. Ruff, Python
compilation, source/wheel builds and package checks passed. The candidate has
not been pushed; the other PR changes remain in the integration copy. Current
upstream compatibility and disk performance still
need verification.

### Lookup epoch through retrieval

Split lookup records its generation in the load specification and passes it
to worker retrieval and cleanup. An older generation cannot consume or clean a
newer stamped prefetch; unversioned paths keep their existing behavior. Worker
dispatch, matching and mismatching retrieval, and both unused-cleanup paths
were tested; 393 combined WSL regressions passed with 23 disk-worker teardown
warnings. Ruff, Python compilation, source/wheel builds and package checks
passed. Actual cross-process metadata transport and real vLLM/GPU remain
unverified; an unversioned cleanup cannot distinguish generations.

### Duplicate prefetch event registration

For a request with an existing event, a different future with the same epoch
or no epoch is rejected; its eventual result is released by its own callback.
Registering the same future is idempotent. Six controlled cases and 384
combined WSL regressions passed, with 23 disk-worker teardown warnings. Ruff,
Python compilation, source/wheel builds and package checks passed. Callers
must clean up an old unversioned event before reusing its request ID; actual
multi-process and vLLM/GPU behavior remains unverified.

### Prefetch event replacement across epochs

Registering a newer prefetch now transfers any displaced completed result for
cleanup; an older positive epoch cannot replace a newer event. A superseded
in-flight result is reclaimed by its own completion callback without ending
the new read or sending its response. Three controlled cases and 378 combined
WSL regressions passed; 23 disk-worker teardown warnings remain. Ruff, Python
compilation, source/wheel builds and package checks passed. Duplicate event
handling is described above; actual multi-process behavior,
and real vLLM/GPU execution remain unverified.

### Failed async retrieve preparation

If token processing fails after an async prefetch future is claimed but before
GPU copying begins, its returned references and owned pins are released and
the preload drain is notified. Four real CPU-object cases and 375 combined WSL
regressions passed; the disk suite emitted 23 asyncio worker teardown warnings.
Ruff, Python compilation, source/wheel builds and package checks passed.
Failures after device copying begins are addressed above for controlled tests;
real vLLM/GPU execution remains unverified.

### Preload capacity accounting

The preload capacity helper now names its result as allocatable bytes, and
pool accounting computes only the aligned slot count used by admission.
Unknown free-list handling and locking are unchanged. The related 125 WSL
regressions passed with device/vLLM substitutes; Ruff, Python compilation and
source/wheel package checks also passed. Allocator private free-list access and
the class-level vLLM scheduler patch remain unresolved.

Store and preload budgets now share alignment calculation while selecting their
own allocators, including nested allocator alignment fallbacks. When full
preload chunk size is unknown, the budget remains unknown. Related regression:
132 WSL tests passed with substitutes; real devices remain unverified.

Unexpected failures in capacity, scheduling and abort fallbacks now emit warning
logs while preserving the existing fallback behavior. The normal absence of
chunk metadata is treated as unknown capacity without an exception warning.
Related regression: 134 tests passed; repeated-error log volume is unverified.

The new store admission path no longer calculates or passes an unused byte
budget, and two unused prefix helpers were removed. The upstream disk
`write_back` parameter remains for compatibility. Related regression: 134
tests passed; allocator private free-list access remains unresolved.

Split lookup now skips backend contains when an earlier GET for the same ID is
already reading. A second check still releases pins if reading starts during
contains. The related ownership and tier regression passed 127 tests with
controlled backends; real multi-process and device behavior is unverified.

Deferred tier entries now use named, typed fields instead of positional tuples.
The expanded 150-test regression also covers a lookup starting before an old
GET enters reading and being cancelled or failing afterwards. The previous
127-test selection had omitted these two existing race-test modules.

The allocation-purpose interface now documents and types `store` and `preload`;
the manager and CPU pool selector reject other values before allocating. The
related WSL regression passed 192 tests. Direct calls to other backend
implementations remain outside this allocation change.

Async lookup responses now accept the four documented kinds and reject unknown
values on send and decode. Legacy messages without kind or epoch keep their
defaults; a future protocol kind requires a receiver upgrade. Message and tier
regressions passed 164 tests, including real msgpack encoding and decoding;
actual multi-process communication remains unverified.

### HBM availability during scheduling

Split lookup admission now checks the scheduler's current free HBM blocks for
each request instead of reusing a value from the beginning of the pass. A
missing scheduler or failed check is treated as unavailable. Three controlled
scheduler cases and 371 combined WSL regressions passed; the disk suite emitted
23 asyncio worker teardown warnings. Ruff, Python compilation, source/wheel
builds and package checks passed. This does not make checking and allocation an
atomic operation; real vLLM/GPU behavior remains unverified.

### vLLM scheduling module boundary

The vLLM scheduler bridge, HBM block check and waiting-request submission now
live under the vLLM integration package; the shared tier module keeps protocol
and queue state. Existing scheduling tests and 368 combined WSL regressions
passed, with 23 disk-worker teardown warnings. Ruff, Python compilation and
source/wheel package checks passed. The class-level scheduler patch remains;
real vLLM/GPU integration and a public scheduling-hook replacement are open.

### Repeated lookup and retrieve verification

Repeated split-protocol lookup was tested in pending, queued, timed-out, ready
and miss states: both calls return the same result and cleanup is sent at most
once. A separate test confirms that async retrieve currently consumes the
prefetch once: a second call returns an empty mask and does not copy or release
again. That differs from the review's suggested repeated-result behavior and
remains open for a safe retry design. Six cases and 368 combined WSL tests
passed; 23 disk-worker teardown warnings remain. Ruff, Python compilation,
source/wheel builds and package checks passed. The GPU interface was stubbed.

### Store allocation rollback

Normal and layerwise store defer publishing KV events until allocation is
finished, so a drop-on-allocation-miss rollback does not announce discarded
chunks. Layerwise rollback also reports zero stored tokens. Four cases with a
real CPU allocator cover partial-allocation rollback and normal/partial store;
362 combined WSL regression tests passed with 23 disk-worker teardown warnings.
Ruff, Python compilation, source/wheel builds and package checks passed. Real
GPU execution and successful layerwise copying remain unverified here.

### Disk prefetch cancellation and submission failure

Disk prefetch retains its lookup lease, I/O pins, buffers and concurrency
slot when its caller is cancelled; returned buffers are reclaimed once the
background read completes. A submission failure before the read starts rolls
back prepared resources. Four controlled-worker cases and 358 combined WSL
regressions passed; the disk backend suite still emitted 23 asyncio worker
teardown warnings. Ruff, Python compilation, source/wheel builds and package
checks passed. Unexpected exceptions after the disk read function has begun,
whole-event-loop shutdown, synchronous lookup pins and real vLLM/GPU execution
still need investigation or verification.

### Asynchronous disk lookup pin ownership

Disk lookup pins now use leases bound to the metadata object pinned by that
lookup. Both async protocols release their own leases after GET, cancellation,
or failed startup, and a replaced entry is not read under the old lease.
Eight targeted cases and 354 combined WSL regression tests passed; the disk
suite still emitted 23 asyncio worker teardown warnings. Ruff, Python
compilation, source/wheel builds and package checks passed. Synchronous lookup
pin ownership, remaining disk task failure paths, stale metadata cleanup and
real vLLM/GPU behavior remain to be investigated or verified.

### Missing and truncated disk files

Disk reads now reject a missing file or a short read instead of returning an
incomplete cache object. Single-chunk synchronous reads release their staging
reference on failure; batched synchronous reads and asynchronous prefetch
likewise report a miss. Nine cases using real temporary files passed. The
combined WSL regression passed 346 tests with 23 asyncio worker teardown
warnings in the disk backend test suite. Ruff, Python compilation, source and
wheel builds, and package checks passed. Stale metadata cleanup, O_DIRECT
short reads, remaining disk task failure paths, synchronous disk lookup pins and real
vLLM/GPU execution remain to be investigated or verified.

### Disk prefetch buffer ownership

Failed disk reads and successful reads after a prefix gap now release both
the staging buffer pin and its reference. Disk I/O pins are bound to the
metadata object used to start the read, so replacement does not unpin a new
entry. Three targeted cases and 302 combined regressions passed in local WSL;
Ruff, Python compilation, source/wheel builds and package checks passed.
Remaining disk task failures and synchronous lookup pin ownership
still need investigation; real vLLM/GPU execution remains unverified.

### In-flight GET failures and aggregation cancellation

Both asynchronous lookup protocols now retain the usable prefix when a tier
GET fails and release successful results beyond the gap. Cancelling the
aggregation leaves started GETs running and reclaims their returned objects
after completion. An unexpected aggregate failure returns a zero-token
response instead of leaving the scheduler waiting. Eight targeted cases and
299 combined regression tests passed in local WSL using real CPU memory
objects and stubbed vLLM/device interfaces. Ruff, Python compilation, source
and wheel builds, and package checks passed. Backend-internal resources that
are never returned and real vLLM/GPU execution still require verification.
These changes are local and have not been pushed.

### Legacy multi-tier prefetch failures

When a later lookup fails, the legacy asynchronous path now delivers any
already-started contiguous prefix. If lookup is cancelled or a later GET
cannot be started, it releases previously started results after their reads
finish, preserving CPU pin ownership. Five targeted cases and 291 combined
regression tests passed in local WSL with vLLM/device stubs; Ruff, Python
compilation, source and wheel builds, and package checks passed. Aggregation
cancellation and GET execution failures are addressed above. Resources retained
inside a backend and real vLLM/GPU behavior still need investigation or testing.
The changes are local and have not been pushed.

The original PR head `3239d2c` has been merged locally with upstream main
`15b228d`. Four import conflicts were resolved while retaining the tiered
lookup imports, and the two new tests were updated for the current shared
module layout. The tier, pre-eviction, local disk and storage regression
suite passed 102 tests with vLLM and device interfaces stubbed. Ruff,
Python compilation, source/wheel builds and package checks passed.

This merge does not resolve the remaining review findings: prefetch ownership,
configuration, scheduling, and backend-specific store behavior still require
fixes and verification. Real vLLM/GPU integration and performance are
unverified. The merge is local and has not been pushed.

### Store admission fallback

Normal and layerwise saves now fall back to normal allocation and eviction
when store admission is disabled or capacity is unavailable. A measured zero
capacity still prevents admission. CPU allocator, storage, tier and adapter
regressions passed 115 tests with vLLM/device stubs; Ruff, Python compilation,
source/wheel builds and package checks passed. Real PD, Maru, vLLM and GPU
paths are not verified. The 20 GiB pool split is addressed below; other
review findings remain open. This change is local and has not been pushed.

### Explicit preload pool

The CPU allocator now uses a single pool by default, including at 20 GiB.
Set `preload_pool_size` in GiB to reserve part of the effective CPU capacity
for preload when local CPU caching, async loading and split metadata lookup
are enabled. Unsupported allocator modes reject a nonzero value. Config,
allocator, store and tier regressions passed 129 tests with vLLM/device
stubs; Ruff, Python compilation, source/wheel builds and package checks passed.
Real-device behavior and other review findings remain open.
This change is local and has not been pushed.

### Store batch budget

The store admission budget now counts all full chunks in the save batch rather
than capping the batch at 32. A 65-chunk adapter test and a real CPU allocator
test covering multiple eviction batches passed; the combined suite passed 131
tests using vLLM/device stubs. Ruff, Python compilation, source/wheel builds
and package checks passed. Partial-tail accounting is addressed below; actual
GPU execution and remaining review findings are not yet verified or resolved.
Not pushed.

### Partial chunk store budget

When `save_unfull_chunk` permits a partial tail, store admission now reserves
one full slot for it per request; non-final ordinary prefill retains its
existing truncation rule. Blending uses normal allocation because its segment
boundaries are not fixed chunks. Chunk database and adapter tests cover partial
tails, and related regressions passed 180 tests with vLLM/device stubs. Ruff,
Python compilation, source/wheel builds and package checks passed. Segment
admission optimization and real GPU behavior remain unverified. Not pushed.

### Completed prefetch cleanup with epoch 0

Cleanup with epoch 0 now claims the current completed event even when it has
a nonzero epoch; a specific nonzero epoch still must match. Real CPU objects
and the event manager verified a single release on repeated cleanup. Related
regressions passed 134 tests with vLLM/device stubs; Ruff, Python compilation,
source/wheel builds and package checks passed. In-progress cleanup, concurrent
completion, cross-generation ownership and unused-prefetch triggers remain
open. This change is local and has not been pushed.

### Prefetch completion and cleanup handoff

The event manager now hands a running prefetch to its completion callback for
cleanup, or lets cleanup claim a published result. The callback trims and
releases noncontiguous tails before publication. Tests with real CPU objects
cover cleanup before completion, during trimming and after publication, plus
a stale epoch; related regressions passed 138 tests. Ruff, Python compilation,
source/wheel builds and package checks passed. Cleanup before event registration,
tier-state races, overlapping generations, backend failures and real devices
remain open. This change is local and has not been pushed.

### Tier state and cancellation

A reentrant lock now protects tier-state transitions, queue publication,
the transition from waiting to a registered read, and completion ownership.
Controlled thread tests cover cancellation during queue publication and read
event registration; the combined suite passed 154 tests with vLLM/device
stubs. Ruff, Python compilation, source/wheel builds and package checks
passed. Overlapping generations, backend stalls, message loss and actual
vLLM/GPU behavior remain unverified. This change is local and not pushed.

### Split lookup client compatibility

When split lookup and async loading are both enabled, scheduler bypass,
chunk statistics, hit/miss limiting and external lookup clients are rejected
because they do not implement the split protocol. Scheduler initialization also
checks actual client and admission capabilities before starting services and
closes the manager on failure. Legacy modes remain available when split lookup
is off. Configuration, startup and related regressions passed 164 tests with
vLLM/device stubs; Ruff, Python compilation, source/wheel builds and package
checks passed. Support for these client combinations and real vLLM/multiprocess
validation remain open. This change is local and not pushed.

### Disk prefetch concurrency

Set `extra_config.disk_prefetch_concurrency` to a positive integer to limit
simultaneous local-disk prefetch batches; the default is 128. Disk reads within
each batch remain limited by `disk_io_threads`. Real backend tests with
controlled I/O covered limits 1 and 2, default and invalid settings; related
regressions passed 172 tests. Ruff, Python compilation, source/wheel builds and
package checks passed. Cancellation while waiting, real disk throughput and
device faults remain unverified. This change is local and not pushed.

### Partial disk prefetch

A disk key disappearing before GET now ends the hit prefix instead of raising
after earlier buffers have been allocated. Preparation failures roll back the
confirmed I/O pins and buffer references acquired by that attempt. Tests use
real CPU objects and disk metadata, including independent pins; related
regressions passed 190 tests. Ruff, Python compilation, source/wheel builds and
package checks passed. Cancellation after submission, metadata replacement,
cleanup failures and actual devices remain unverified. Local only; not pushed.

### Split-pool eviction policy

Eviction now applies the configured LRU, MRU, FIFO or LFU policy within the
target pool, without evicting or altering policy state for the other pool.
Pre-eviction requests only the remaining slot shortfall. Real CPU allocator
tests cover both allocation eviction and pre-eviction; related regressions
passed 199 tests. Ruff, Python compilation, source/wheel builds and package
checks passed. Custom policies, cleanup failures and real GPU behavior remain
unverified. This change is local and not pushed.

### Scheduler bridge isolation

The existing scheduler bridge now dispatches only to implementations whose
parent connector belongs to that scheduler, including nested MultiConnectors.
Tests cover two schedulers, nested and cyclic connector lists, and detach;
related regressions passed 180 tests with vLLM/device stubs. Ruff, Python
compilation, source/wheel builds and package checks passed. The class-level
`Scheduler.schedule` patch remains in place and still requires replacement
with a supported integration; actual vLLM, multiprocess and performance
behavior are unverified. This change is local and not pushed.

### Finished request scheduler state

Request completion now removes that request's pending load specification and
priority, including abort before metadata construction, without removing other
requests or the tracker used for response details. Normal, abort and repeated
completion tests and related regressions passed 187 tests with vLLM/device
stubs; Ruff, Python compilation, source/wheel builds and package checks passed.
Requests without a completion callback and generation/cancellation records
still require lifecycle work. This change is local and not pushed.

### Split lookup generation lifetime

Generation identifiers now increase across the client lifetime while the
per-request mapping is removed on clear or retire. Tests cover 1,000 finished
IDs, concurrent offers and a reused ID receiving an old response through the
async client; related regressions passed 203 tests with vLLM/device stubs.
Ruff, Python compilation, source/wheel builds and package checks passed. Old
messages across process restarts, worker cancellation records and requests
without finish callbacks remain unresolved. Local only; not pushed.

### Worker lookup epoch lifetime

On metadata lookup completion the worker now removes the in-flight epoch only
if it still belongs to that attempt. Tests cover 1,000 hit and miss IDs and
an older same-ID lookup finishing while a newer lookup remains active; related
regressions passed 206 tests with vLLM/device stubs. Ruff, Python compilation,
source/wheel builds and package checks passed. The overlapping lookup result
case is addressed below; early cancellation records, process faults and real
devices remain open. Local only; not pushed.

### Overlapping metadata lookups

The worker retains the newest epoch while older same-ID metadata lookups are
still running. A stale result cannot replace a newer queued result, and releases
only pins acquired by that stale lookup. Controlled tests cover two completion
orders, hits and misses, pin on/off, and distinct IDs; related regressions
passed 215 tests with vLLM/device stubs. Ruff, Python compilation, source/wheel
builds and package checks passed. Object replacement between lookup and unpin,
duplicate same-epoch requests, restart and real-device behavior remain open.
Local only; not pushed.

### Cancellation during overlapping generations

Cancellation of an active metadata lookup is now recorded even if an older
generation of the same ID is waiting or reading. The new lookup consumes its
own cancellation after metadata lookup, without overwriting the older read's
abort state or unpinning when it did not request a pin. Controlled overlap and
pin tests and related regressions passed 221 tests with vLLM/device stubs;
Ruff, Python compilation, source/wheel builds and package checks passed.
Object replacement, repeated messages, restarts and real-device paths remain
open. This change is local and not pushed.

### Deferred lookup failure cleanup

If a later tier lookup fails or is cancelled before queue ownership is
transferred, earlier acquired pins are released and the matching cancellation
record is removed. Once queued, pins remain with the queue even if scheduling
fails. Tests also cover independent pins and one failed unpin; related
regressions passed 228 tests with vLLM/device stubs. Ruff, Python compilation,
source/wheel builds and package checks passed. Resources acquired internally by
a failing backend, object replacement and recovery from a failed unpin remain
open. Local only; not pushed.

### Waiting lookup pin ownership

Queued tier lookups record whether they acquired lookup pins. Cancelling or
replacing a `pin=False` lookup no longer unpins another holder's CPU object.
Real LocalCPUBackend tests cover both pin settings and replacement order;
related regressions passed 232 tests. Ruff, Python compilation, source/wheel
builds and package checks passed. CPU pin ownership after GET is addressed
below; replacement under the same key, backend failures and real devices
remain open. Local only; not pushed.

### CPU prefetch pin ownership

CPU prefetch results now carry whether their lookup acquired a pin. Cleanup,
retrieve, unused results and noncontiguous tails release only the CPU pins
owned by that lookup; other backend behavior is unchanged. Real CPU cache
tests cover both lookup protocols, pin on/off, full and partial retrieval,
abandonment and gaps. Related regressions passed 268 tests; Ruff, Python
compilation, source/wheel builds and package checks passed. Key replacement,
forced deletion and unstarted CPU GET cleanup are addressed below; other
backend failures and real GPU execution remain unverified. Local only; not
pushed.

### CPU lookup pin leases

CPU lookup pins are now tied to the actual cached object until GET takes
ownership or the queued lookup is discarded. GET checks object identity under
the CPU lock and returns a miss after rolling back if an entry changed; forced
removal invalidates outstanding leases. Tests cover three replacement
positions, both lookup modes, queue cleanup, unstarted GET cancellation and
serializer startup failure with real CPU objects. Related regressions passed
286 tests. Ruff, Python compilation, source/wheel builds and package checks
passed. Other backends, later-tier failure after earlier GETs have started,
cross-process faults and real GPU behavior remain unverified. Local only; not
pushed.

### Unused asynchronous prefetch

At `wait_for_save`, async requests without a usable load specification, or
using layerwise retrieval or blending, now clean up prefetch results that the
normal retrieve does not claim. Real CPU objects and event-manager tests cover
completed and in-progress events, repeated cleanup, normal retrieval and sync
mode. The combined suite passed 148 tests with vLLM/device stubs; Ruff, Python
compilation, source/wheel builds and package checks passed. A normal-load path
that exits before retrieve due to absent attention metadata is handled below;
other early exits, event registration, tier-state races, cross-generation and
real-device behavior remain open. Not pushed.

### Missing attention metadata

When attention metadata is absent, async requests that would otherwise load
now release or abandon their unconsumed prefetch before returning. Real CPU
objects covered completed and in-progress events, repeated calls, and an
unrelated event; sync and absent-engine paths remain unchanged. Related
regressions passed 152 tests with vLLM/device stubs; Ruff, Python compilation,
source/wheel builds and package checks passed. Other early exits and real vLLM
or GPU behavior remain unverified. Not pushed.

## 2026-11-21 LMCache dev 烟雾测试

上游 `main` 已把 `kv_format` 迁到 `lmcache.v1.common`。`Smoke (3.12, dev)` 在收集 `tests/smoke` 时因旧路径导入失败。`gpu_connectors.py` 与 `musa_connectors.py` 按上游写法在 `ModuleNotFoundError` 时改从 `common.kv_format` / `common.utils` 导入。提交 `b42a998`，已推到 PR #35 分支。

### 已完成
- dev 矩阵的导入兼容，与上游 `LMCache_inprocess` `main` 一致。

## 2026-11-13 一次释放 prefetch 缓冲

`20261113-134055` 的 800×3 在第一条 Turn3 的 H2D 上退出。调度器已经按 2048 token 命中排进这一步，`retrieve` 读到的 preload `MemoryObj.valid` 是 `False`，`_broadcast_or_receive_memory_objs` 里 `raw_tensor` 为 `None` 后断言。同一条 `LOADING` future 被释放了两次：`retrieve` 拷完之后减引用，`wait_for_save` 的 `lookup_unpin` 再走 `cleanup_memory_objs`。GET 已经结束时，过期 epoch 的 `LookupCleanupMsg` 也会把当前 future 弹出来释放。日志里有 4332 次引用被减到 -1，561 次完整的 `Retrieved 2048`。磁盘读失败是 0。

`retrieve` 一开始就弹出 `DONE` 的 future，缺事件就当没有命中。`lookup_unpin` 不再释放这条 future。`cleanup_memory_objs` 只在 future 没有 epoch，或 epoch 与这次 cleanup 相同的时候弹出并释放。两处 gather 的 future 写上这次 lookup 的 epoch。读盘线程池和准入不改。没有新配置项。

### 已完成
- 一条 prefetch 只被弹出一次。成功的 H2D 由 `retrieve` 释放。
- 过期 epoch 的 cleanup 留下已经收下的缓冲。
- 测试覆盖 epoch 不同不释放、epoch 相同只释放一次，以及 retrieve 之后 `lookup_unpin` 不再把引用减成负数。

### 已复测
- 3090，AWQ，镜像 `vllm-openai:v0.33.0-lmcache0.5.7-pr9-a934ac8`（`sha256:f1c929922d5510df57d6e14e404771c637a6623236e05d27daf2b86590bc1d81`）。同一份 inprocess，两个开关开对关。`Double free`、引用为负、`AssertionError` 都是 0。800×3 戳 `20261113-155004`，综合 435.458 tok/s = (51112+34486+33654)/273.854。Turn1 176.603s，4.53 req/s，289.42 tok/s，51112 token，TTFT 均/中/P99 83803.76/84342.48/165150.74 ms。Turn2 53.864s，14.85 req/s，640.24 tok/s，34486 token，TTFT 80796.04/78487.49/139082.01 ms。Turn3 43.387s，18.44 req/s，775.67 tok/s，33654 token，TTFT 45380.16/46207.45/51073.26 ms。`wall_s=273.854`，重叠 204.368s / 106.745s。三轮 800/0。同协议原生开关关 `20261113-155725` 综合 427.905 tok/s = (51107+35852+35009)/285.035，`wall_s=285.035`。800×2 戳 `20261113-114125` 综合 395.024 tok/s = (51110+36186)/220.989，对原生 `20261112-115332` 的 393.420。这两档差在测量起伏里。800×4 本分支综合 442.524 tok/s = (51107+34980+32907+35058)/348.121。同次原生 `20261113-161309` 综合 340.471，盘读中位 12.7 ms，其余三场约 2.5 ms，不拿来当加速比。这台 3090 没有同协议的不存。
- 物理机 RTX PRO 6000，FP16 `DeepSeek-V2-Lite-Chat`，vLLM 0.33.0，LMCache 0.5.7.post1。镜像 `vllm-openai:v0.33.0-lmcache0.5.7.post1-pr9-a934ac8`（`sha256:e8ad91be7d42e5d1ca35d79da300e5e57ae6d4b85a3e87274282c450a23ee05b`）。800 用户、rate 800、在线重叠、`max_model_len` 8192、`max_num_seqs` 128、`max_num_batched_tokens` 8192、KV HBM 12GiB、L1 20GiB（store `8589934592`、preload `12884901888`）。盘是 `/dev/sdb2` XFS `/mnt/xfs`，`max_local_disk_size` 100GiB。两个开关都开。原生是同一 post1、不覆盖 inprocess、`enable_async_loading` 默认关闭，镜像 `vllm-openai:v0.33.0-lmcache0.5.7.post1-src`（`sha256:8904a0363adcc214e59bbb6557bd644fdf08db84407d6ab4ce88fef473d21745`）。六场都是 800/0，`Double free` 为 0。吞吐差是整条加载路径对 stock 默认，不是这一次释放单独的乘数。
- 800×2 本分支 `20261113-172403` 综合 967.2 tok/s = (50801+38471)/92.296。Turn1 57.349s，13.95 req/s，885.82 tok/s，50801 token，TTFT 均/中/P99 30130.35/30709.61/51130.22 ms。Turn2 34.947s，22.89 req/s，1100.83 tok/s，38471 token，TTFT 32538.73/32127.15/36302.62 ms。`wall_s=92.296`，重叠 76.898s。原生 `20261113-173613` 综合 388.7 tok/s = (50817+38740)/230.430。Turn1 105.082s，7.61 req/s，483.59 tok/s，50817 token，TTFT 31264.97/31724.76/55846.75 ms。Turn2 125.348s，6.38 req/s，309.06 tok/s，38740 token，TTFT 112230.12/121003.29/151511.49 ms。`wall_s=230.430`，重叠 216.266s。
- 800×3 本分支 `20261113-174227` 综合 827.3 tok/s = (50910+38349+34199)/149.234。Turn1 62.164s，12.87 req/s，818.96 tok/s，50910 token，TTFT 31631.91/32486.43/55291.27 ms。Turn2 48.073s，16.64 req/s，797.73 tok/s，38349 token，TTFT 36533.63/35842.42/40619.89 ms。Turn3 38.997s，20.51 req/s，876.97 tok/s，34199 token，TTFT 38453.52/38162.48/40656.92 ms。`wall_s=149.234`，重叠 94.521s / 92.510s。原生 `20261113-174720` 综合 321.2 tok/s = (50813+38440+36915)/392.788。Turn1 110.856s，7.22 req/s，458.37 tok/s，50813 token，TTFT 34654.20/35114.27/58919.77 ms。Turn2 172.083s，4.65 req/s，223.38 tok/s，38440 token，TTFT 114573.07/123140.89/154082.78 ms。Turn3 109.850s，7.28 req/s，336.05 tok/s，36915 token，TTFT 127042.37/126365.92/150631.93 ms。`wall_s=392.788`，重叠 265.413s / 331.169s。
- 800×4 本分支 `20261113-175615` 综合 867.1 tok/s = (50910+38894+36087+34400)/184.854。Turn1 59.091s，13.54 req/s，861.55 tok/s，50910 token，TTFT 31619.08/32083.64/53055.81 ms。Turn2 42.507s，18.82 req/s，915.01 tok/s，38894 token，TTFT 33223.98/32776.50/36854.76 ms。Turn3 48.278s，16.57 req/s，747.48 tok/s，36087 token，TTFT 35639.91/35464.73/39187.24 ms。Turn4 34.978s，22.87 req/s，983.46 tok/s，34400 token，TTFT 37866.49/37726.17/39243.58 ms。`wall_s=184.854`，重叠 84.442s / 95.536s / 98.268s。原生 `20261113-180149` 综合 285.2 tok/s = (50801+38906+36527+35442)/566.811。Turn1 111.456s，7.18 req/s，455.79 tok/s，50801 token，TTFT 33370.29/32342.85/59755.99 ms。Turn2 173.432s，4.61 req/s，224.33 tok/s，38906 token，TTFT 117228.87/126338.73/155924.74 ms。Turn3 173.643s，4.61 req/s，210.36 tok/s，36527 token，TTFT 131224.70/130457.55/152812.66 ms。Turn4 108.279s，7.39 req/s，327.32 tok/s，35442 token，TTFT 136155.19/137149.08/141619.58 ms。`wall_s=566.811`，重叠 269.466s / 396.177s / 345.859s。
- 同一次 7962624 字节的 O_DIRECT，原生中位 62–74 ms，本分支 100–103 ms。原生读得更多：800×2 是 45.1GB 对 4.2GB，800×3 是 95.8GB 对 29.8GB，800×4 是 154.5GB 对 38.2GB。原生 CPU 分配失败分别是 9514、16688、24813；本分支是 0。文档里的物理机不存是另一口径（vLLM 0.15、rate 32、`max_model_len` 4096）：`20261002-120539` 综合 971.2，`20261002-161229` 综合 973.2。这张卡上没有同协议的历史 SurData 跑次。

## 2026-11-12 读盘按 preload 空槽放行

`20261112-151524` 第二轮 800 条索引都是 2048，调度器拿到 2048 的只有 342 条，457 条是 0。GET 的预算读的是 `memory_allocator`。20GiB 拆开之后这个对象是 store 池。申请发生在 preload 池。store 池腾出来之后，每一拍仍按那边的空闲字节再放行一批读，preload 里没有下一块就失败。

`_host_free_bytes` 改为可分配块的字节。池拆开时读 preload 分配器：不小于一块的洞按块相加，小于一块的碎片算 0。`fits` 的比较式不变。store 池空着、preload 没有下一块时，这一拍不再放行。

`batched_async_load_bytes_from_disk` 用已有的 `_read_thread_pool`（`disk_io_threads`，默认 4）同时读。读的时候不占 `disk_lock`。返回的是连续前缀：失败的那块释放，它后面已经读完的块也释放。8GiB / 12GiB、128 的信号量、store 池水位都不改。没有新配置项。

### 已完成
- 读盘预算按 preload 可分配块数。
- 异步读盘同时最多 `disk_io_threads` 个。
- 测试覆盖 store 被占满时预算仍看 preload，以及多块同时读、中间失败只保留前缀。

### 已复测
- 这段代码在 `a934ac8` 的镜像里。3090 和物理机的数字见 2026-11-13 那一节。没有另打一版只含这次提交的镜像。

## 2026-11-12 按可分配块数回收 store 池

`store()` 逐块申请。一块是对齐后的 chunk。几段各自装得下一块的洞，块数相加。小于一块的碎片算 0。`ensure_free_chunks` 在可分配块数少于这一拍的预算时继续驱逐 store 池里 `can_evict` 的对象，不再因为「原始空闲字节已经够、最长空段至少一块」就停。返回的是可分配块数。`wait_for_save` 用这个数扣每一条请求。在飞写和 pin 住的对象仍然不回收。32 块的步上限、8GiB / 12GiB 两池不变。

`20261112-134737` 里有 50 步一进来最长空段是 7，2048 token 要 8 块，后面的请求被整条跳过，能驱逐的 KV 还留在池里。前 50 秒 `Stored` 约 230–330MiB/s，和每步 32 块的上限一致，不是盘写不及 3090。

### 已完成
- 水位按可分配块数继续驱逐，返回这个块数。
- 入场按可分配块数扣减。一段 7 块不够 8 时会再腾。
- 隔块的洞可以相加后做 8 次逐块申请。引用大于 1 和 preload 池的对象仍不回收。

### 已复测
- 镜像 `vllm-openai:v0.33.0-lmcache0.5.7-pr9-68fc63b`（`sha256:1933fe256a005c1ee23087e75c9e8f572088fffc5f97b8c1dbdeb7a849ac3339`）。三个文件的 md5 与本机 `68fc63b` 一致：`local_cpu_backend.py` `1f9d0ff2116c013fb2cabbe86051571b`，`cache_engine.py` `355ec1986d6c30c1ee6476bfea5ad0aa`，`vllm_v1_adapter.py` `3bfd4602b244a6844f21e14099306c48`。
- 2026-11-12 15:15 在新 RTX 3090 上复测，戳 `20261112-151524`。盘是 `/dev/vdc` 上的 XFS，`file:///mnt/xfs/surdata-xfs/native/kvcache`。协议与 `20261112-134737` 相同：800×2、rate 800、`max_model_len` 8192、两个开关都开。综合 297.532 tok/s = (51076+34470)/287.519。Turn1 178.426s，4.48 req/s，286.26 tok/s，51076 token，TTFT 均/中/P99 84693.74/85068.14/167265.14 ms。Turn2 109.093s，7.33 req/s，315.97 tok/s，34470 token，TTFT 114661.94/111166.77/141156.55 ms。`wall_s=287.519`，重叠 261.217s。两轮 800/0。`EXIT_RC=0`。GPU 已放开。
- 同机原生 LMCache+XFS `20261112-115332` 综合 393.420 tok/s。同协议历史最好仍是 `20261112-134737` 的 302.180 tok/s。这台 3090 没有「不存」跑次。
- 这次 `Dropping KV` 是 0。Turn2 入场 2048×342、0×457、512×1。preload 池分不出连续块 458 次。

## 2026-11-12 store 池和 preload 池

`max_local_cpu_size` 正好是 20 时，默认的非分页 `MixedMemoryAllocator` 拆成两块。store 池 `8589934592`（8GiB），preload 池 `12884901888`（12GiB）。这两个数和 SurData 直连的 `STORE_POOL_DEFAULT` / `PRELOAD_POOL_DEFAULT` 相同，不从 `MemTotal`、`max_local_cpu_size` 或 OOM 日志推。没有新配置项。P2P、NIXL、io_uring，以及单测注入的小分配器，仍是一个分配器。只有一个分配器时 `purpose` 不起作用。

D2H 的 `store` / `store_layer` 用 `purpose="store"`。回收只拿 store 池里 `can_evict` 的热缓存对象：没被 pin，且引用等于 1。正在写盘的对象引用大于 1，留在 store 池里。入场看的是能逐块申请的块数，见上一节。装不下的整条请求跳过，不调用 `batched_from_gpu`。`drop_on_alloc_miss` 时分配仍然 `eviction=False`。

读盘三处用 `purpose="preload"`：`batched_get_non_blocking`、`batched_get_blocking`、`load_bytes_from_disk`。`busy_loop` 保持原来的值。preload 池分不出连续的一块时停在当前 key，不进 store 池去抢。

### 已完成
- 20GiB 默认分配器拆成 8GiB store 和 12GiB preload。
- 当时水位在字节够且最长空段至少一块时停，入场看最长空段。停止条件已改成可分配块数，见上一节。
- 读盘只从 preload 池申请。
- `tests/inprocess/v1/test_local_cpu_pre_evict.py` 覆盖两池隔离、在飞写不回收、隔块洞相加、七块时继续驱逐。

### 已复测
- 两池拆分已打进镜像 `vllm-openai:v0.33.0-lmcache0.5.7-pr9-767b77b`，并跑过 `20261112-134737`。按块数回收的复测见上一节 `20261112-151524`。含这次提交的后续镜像见 2026-11-13。

## 2026-11-12 写盘直接进线程池

`submit_put_task` 不再把落盘协程交给 `storage-manager-event-loop`。`LocalDiskWorker.submit_put` 把 `async_save_bytes_to_disk` 直接提交给名为 `disk-put` 的 `ThreadPoolExecutor`，大小仍是已有的 `disk_io_threads`（默认 4）。预取还走原来的优先级队列。没有新配置项。

`put_tasks` 从列表改成集合。登记、查找、删除都是 O(1)，不再在 `disk_lock` 里线性扫描在飞 key。`write_file` 抛错时减引用、从在飞集合去掉 key、退回这次加上的用量和 `current_cache_size`，不 `insert_key`。提交进线程池失败时同样减引用、去掉 key，并退回已经计入的 `current_cache_size`。

### 已完成
- 写盘直接进线程池。在飞 key 用集合。写失败释放引用和配额。
- `tests/inprocess/v1/storage_backend/test_local_disk_put_admission.py` 覆盖 4 路同时停在 `write_file`，以及写失败后引用下降、key 不进 `dict`。

### 已复测
- 这段代码在 `a934ac8` 的镜像里。3090 和物理机的数字见 2026-11-13 那一节。没有另打一版只含这次提交的镜像。

## 2026-11-11 对齐预算，腾不够就丢掉 KV

预算和空闲槽都按对齐后的整块算。`aligned_savable_tokens` 与 `wait_for_save` 的实际写入对齐：`slot_mapping` 和 token 长度不一致算 0；`skip_leading_tokens` 向下对齐到 `chunk_size`；不是最后一段 prefill 且没开 blending 时，结尾也向下对齐。块数是 `savable // chunk_size`，尾巴不再 `ceil`。layerwise 一条 chunk 要 `num_layers` 个对象，槽位按这个倍数算，token 块数仍钳到 32。

空闲槽用 `get_full_chunk_size_bytes()`（没有 metadata 时用已在池里的对象物理大小）再按 allocator 的 `align_bytes` 向上对齐。地址空闲链表里每个连续块贡献 `size // aligned`，小于一块的碎片算 0。`ensure_free_chunks` 只驱逐差额，一次 `batched_remove(force=False)`，pin 住的和在飞落盘不动，也不 sleep。返回值是驱逐之后的对齐空闲槽数。看不到空闲链表时返回 0。

`wait_for_save` 先对整批 `lookup_unpin`，再预驱逐，再按请求扣槽。一条请求的块数大于剩余槽就打日志并跳过 `store`，不做 D2H。`save_kv_layer` 在第一次建 storer 之前同样先 unpin 再算槽，不够就不建 `store_layer`。`kv_consumer` 只 unpin、不存。这条路径的 `store` / `store_layer` 带 `drop_on_alloc_miss`：分配失败时把已经拿到的对象 `ref_count_down`，在 `batched_from_gpu` 之前返回，不再「失败一次、驱逐一个、再分配」。没有新配置项，`reserve_local_cpu_size` 和 SurData 直连池没有改。

### 已完成
- 预算按 chunk 对齐整除。空闲槽按对齐后的连续空闲块计数。腾不够就丢这条请求的 KV，不做 D2H。
- 本机用 venv 的 torch 跑了 `tests/inprocess/v1/test_local_cpu_pre_evict.py`：7 项通过。覆盖对齐块数、碎片算 0、腾不出预算时返回的空闲槽小于预算、看不到空闲链表时返回 0。没有跑 800×2。

### 已复测
- 这段代码在 `a934ac8` 的镜像里。3090 和物理机的数字见 2026-11-13 那一节。没有另打一版只含这次提交的镜像。

## 2026-11-11 batch 组建后预驱逐 20GiB local CPU 池

`store` 逐 chunk 调用 `allocate`。20GiB pinned 池写满后，每次分配先失败再从 hot cache 驱逐 1 个，这段耗时记在 `offload_time` 里。`20261110-222612` 的后半段 offload 中位从 9.7 ms 升到 52.6 ms。落盘的 `put_time` 中位仍是 0.56 ms。

上一节把「不够就退回逐 chunk 驱逐」改成了「腾不够就丢掉这条 KV」。这里留下当时的做法，方便对照。

### 已完成
- `chunks_for_save_batch`、`ensure_free_chunks`、`LMCacheEngine.pre_evict_for_save`。
- `wait_for_save` 在非 layerwise 的 store 循环前调用一次。`save_kv_layer` 只在还没建过 layerwise storer 时调用一次。`kv_consumer` 和 engine 未初始化的分支不调用。
- `get_size_bytes` 改到 `_chunk_size_bytes` 里再导入，store 预驱逐这条导入链不再去拉 vLLM KV format 注册表。

### 已复测
- 这段代码在 `a934ac8` 的镜像里。3090 和物理机的数字见 2026-11-13 那一节。没有另打一版只含这次提交的镜像。

## 2026-11-10 没有 preloaded 且 HBM 有空就报 miss

调度器侧 `TierAdmission` 相位是 `ready` 时，`get_num_new_matched_tokens` 仍返回 host 里已经有的 token 数，vLLM 按原路径把这段 KV 拷进 HBM。这一轮没有任何 `ready`，并且 vLLM 0.33 的 `scheduler.kv_cache_manager.block_pool.get_num_free_blocks()` 大于 0 时，`absent`、`pending`、`queued` 返回 `0`，GPU 重算。已经有别的 `ready`，或者读不到空闲块、空闲块是 0，这三种相位仍返回 `None`。`pending` 和 `queued` 被报成 miss 时调用已有的 `cancel_lookup`，迟到的 ACK 不能把相位改回去。

### 已完成
- `admission_tokens` 增加 `any_ready` 和 `hbm_free`。`TierAdmission.has_ready` 只在锁里看相位。`scheduler_hbm_has_free_block` 只认上面这个 v0.33.0 的取数函数，属性缺失或调用失败当成没有空块。
- `on_vllm_schedule` 每轮读一次空闲块，记在 `_tier_hbm_free`。第一轮调度之前这个值是假。
- 本机没有 `pytest` 和 `lmcache_native`。用导入替身跑了 `tests/inprocess/v1/test_tier_pipeline.py`：34 项里 17 项因缺少 `lmcache.lmcache_native` 跳过，其余 17 项通过，其中包括新的空 HBM 报 miss 和空闲块读取。没有跑 800×2。host 池大小没有改。

### 已复测
- 2026-11-10 22:26 复测，戳 `20261110-222612`。镜像 `vllm-openai:v0.33.0-lmcache0.5.7-pr9-3c3398a`，两个开关都开，盘是 `/mnt/xfs` 上的 XFS（`/mnt/xfs/surdata-xfs/native/kvcache`）。综合 408.5 tok/s = (51170+35114)/211.217。Turn1 163.82s，4.88 req/s，312.36 tok/s，51170 token，TTFT 均/中/P99 60744.88/53040.20/140117.97 ms。Turn2 47.40s，16.88 req/s，740.85 tok/s，35114 token，TTFT 96373.70/93858.72/129239.64 ms。`wall_s=211.217`，重叠 196.501s。两轮都是 800 成功、0 失败。`EXIT_RC=0`。比 `64a2a5d` 的 566.5 和原生 XFS 的 656.1 都低。含这次提交的后续镜像见 2026-11-13。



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
