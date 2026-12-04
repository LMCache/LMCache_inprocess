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
with optional local disk. Set `extra_config.experimental_repeat_retrieval` to
Boolean `false` to retain single-use behavior. Layerwise, blending, PD, P2P,
remote, NIXL and plugin storage do not auto-enable repeated retrieval; explicitly
enabling it in those configurations is rejected. Those configurations still
need repeated-retrieval support and verification. Controlled P2P get tests
cover engine/storage-manager handoff, repeat reads and cleanup during a
controlled transfer, without real network or DMA.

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
pre-send allocation and index failures release acquired buffers. Not yet verified: real vLLM/GPU and multi-process operation, all backend
and shutdown races, and crash recovery. One IPC test worker exited abnormally
once; the cause remains unknown despite a subsequent passing run. The original
PR has not yet been split into reviewable PRs. This candidate is not ready for
production or submitted as a PR. See the [combination plan](docs/pr35-repeat-disk-integration-plan.md),
[repeat retrieval plan](docs/pr35-repeat-retrieve-plan.md) and
[disk plan](docs/pr35-disk-combination-plan.md) for validation and limitations.

## Repository layout

- `lmcache/inprocess/`: package source
- `lmcache/integration/`: compatibility shims for inference-engine import paths
- `tests/inprocess/`: copied unit and integration tests
- `examples/inprocess/`: in-process examples
- `benchmarks/inprocess/`: in-process benchmarks
- `docs/source/legacy/`: in-process documentation migrated from LMCache
- `scripts/sync_from_lmcache.sh`: reproducible upstream refresh helper

## Release

### PR 35 disk-prefix candidate status

The local candidate handles disk-prefix preparation and read failures, lookup
pin leases, and aggregation of failed or cancelled prefetches. Its focused
storage regression passes on CPU-backed test objects. Real GPU/device and
multi-process validation, other backends' internal ownership, event-loop
shutdown, and the separate retrieval ownership changes remain incomplete.
See `docs/pr35-disk-prefix-plan.md` for the test scope and known warnings.
An additional controlled CPU-backend test verifies that cleanup after an
earlier tier fails preserves an independently held pin when lookup uses
`pin=False`; the related storage suite passes 113 tests with 23 warnings.

Create a GitHub release with a `vX.Y.Z` tag. The release workflow builds the
source distribution and universal wheel, validates both, uploads them as GitHub
release artifacts, and publishes to PyPI through Trusted Publishing when the
`pypi` environment is configured for this repository.


### PR 35：分层状态监控进展

- 已完成：工作端分层状态 Gauge 在状态变化时写入数值，支持 Prometheus 多进程采集；本地使用实际 `MultiProcessCollector` 验证取消记录由 1 降为 0。相关分层、配置、发送失败及监控回归 108 项通过。
- 未完成：调度端代次、部分响应与阶段状态的指标接入；真实多进程生产部署、GPU/vLLM 和 RDMA 场景尚未验证。取消记录的 TTL 是惰性清理，空闲期间计数可能保留至下一次状态操作。PR 拆分及上游提交仍未完成。

- 补充完成：增加工作端指标跨进程自动回归，子进程写入、父进程采集并检查清零；该测试仅在支持 `fork` 的系统运行，Python 3.12 在多线程测试进程中提示 fork 可能死锁，仍需改进测试启动方式。调度端指标仍未接入。

- 补充完成：跨进程测试改为全新 Python 子进程，不再使用多线程进程内 `fork`；86 项相关测试通过。调度端指标及实机验证仍未完成。

- 本次大 PR 整合：根据作者选择暂不拆分；已合入上游 main 的 `5ce4eeb`，本机 WSL CPU 和替身环境相关回归 251 项通过，Python 编译及 wheel/sdist 检查通过。真实 GPU/vLLM、RDMA 和调度端状态监控仍未验证或完成；非本地后端重复读取尚未完整支持，评审项目仍需逐项核对。

- 本次完成：调度端分层查询增加代次条目数和未收齐响应桶数两个 Prometheus Gauge，覆盖取消、退役、清理与发送异常；独立子进程和实际多进程采集器验证增加与归零。相关受控回归 256 项通过。仍需在真实 vLLM/GPU、RDMA 中验证，其他后端重复读取和其余评审项仍需核对。

- 本次完成：更新逐层保存上游测试夹具，使其符合当前连接器配置和保存前解 pin 时序；未读取预取、逐层保存、资源所有权及准入相关回归 259 项通过。未在真实 GPU/vLLM 或 RDMA 验证。

- 本次完成：预取对象释放异常改为带键和异常栈的警告，且继续处理其余对象；相关清理回归 72 项通过。异常对象的释放重试仍未新增，真实 GPU/vLLM 与 RDMA 未验证。

- 本次完成：旧协议在发送前登记查询，忽略未知或已完成请求的迟到响应，并在清理时移除部分响应；62 项查询和调度回归与 3 项真实 IPC 测试通过。旧协议不携带代次，同一 ID 重用后的极迟响应仍无法区分；真实 GPU/vLLM、RDMA 未验证。

- 本次完成：旧协议部分发送发生非超时异常时保留已成功发送工作端的清理流程，并向调用者保留原始异常；66 项调度回归及 2 项真实 IPC 测试通过。旧协议不确认失败发送的最终送达状态，同 ID 重用也无代次保护；真实 GPU/vLLM、RDMA 尚未验证。

- 本次完成：分层查询预登记后如协程创建或调度失败，回滚本次代次并保留同请求的其他活动代次；相关状态、清理和调度回归 260 项通过。未匹配取消记录的 TTL/容量边界、真实 GPU/vLLM 和 RDMA 仍需进一步验证或处理。

- 本次修正：较新代次调度失败后保留隔离标记，防止仍运行的旧代次重新发布过时结果；真实异步交错测试验证旧 pin 归还，相关回归 261 项通过。真实 GPU/vLLM、RDMA 和取消记录容量边界仍未完成验证。

- 本次完成：补全上游存储回调测试对象的未 pin 状态接口；磁盘读写、预取、取消、关闭和 StorageManager 回归 177 项通过。预取 pin 释放异常后的引用清理与重试仍需核查；真实 GPU/vLLM、RDMA 未验证。

- 本次完成：普通预取结果释放失败时保留 pin 和引用的未完成步骤，并在后续释放或关闭前重试；持续失败时拒绝关闭存储后端。资源回归 225 项、读取所有权回归 200 项通过，最终接口调整后相关回归 41 项通过。重试依赖后续释放或关闭触发，持续故障可能积压；关闭期间并发回调及失败操作已生效后抛错的情况仍需验证。真实 GPU/vLLM 和 RDMA 未验证。

- 本次完成：预取释放重试队列新增 `lmcache:prefetch_release_pending_count`，可观察持续故障积压；故障注入及 Prometheus 跨进程采集测试通过。相关回归 61 项、编译与打包检查通过。仍需处理关闭期间并发回调及真实设备验证。

- 本次完成：引擎关闭存储管理器失败时保留并抛出原始异常，不再报告关闭成功；关闭及读取所有权回归 208 项通过。关闭与异步回调的完整同步、后端内部关闭错误传播和真实 GPU/vLLM、RDMA 验证仍未完成。

- 本次完成：存储后端关闭失败时向调用方报告，保留事件循环并支持重试，已成功关闭的后端不会重复关闭；循环停止失败与线程超时不再报告成功。相关回归 397 项通过。关闭与仍在途异步回调的完整协调、后端执行后抛异常的幂等性和真实 GPU/vLLM、RDMA 仍未验证。

- 本次完成：预取查询在提交前及执行期间登记，关闭开始后拒绝新查询；存在在途查询时拒绝关闭后端，可待查询结束后重试。相关回归 433 项通过。后台读取及结果回调仍未纳入该计数，关闭竞态尚未完全解决；真实 GPU/vLLM、RDMA 未验证。

- 本次完成：普通预取后台读取及完成回调纳入关闭计数，查询协程返回后读取仍在进行时不会关闭后端；相关回归 403 项通过。取消后子任务回收、分层读取及关闭回调交错仍未完整协调，真实 GPU/vLLM、RDMA 尚未验证。

- 本次完成：普通预取聚合取消后，子读取及结果回收纳入关闭计数；提前失败的未领取结果通过可重试队列释放。相关回归 404 项通过。分层读取关闭协调和真实 GPU/vLLM、RDMA 验证仍未完成。

- 本次完成：分层排队调度、读取和完成回调纳入关闭计数；关闭时释放可核实所有权的排队 pin，无法核实则拒绝关闭。相关回归 407 项通过。关闭与取消/后台子任务的所有交错仍需进一步验证；真实 GPU/vLLM、RDMA 未验证。

- 本次验证：分层聚合取消时，关闭等待子读取回收；部分读取启动失败后关闭计数归零。相关回归 409 项通过；真实 GPU/vLLM、RDMA 和其他关闭交错仍未完整验证。

- 本次完成：普通模式引擎关闭时先阻止新预取并将已完成未读取的结果转交释放重试队列，释放失败不关闭后端；兼容重复读取关闭等待。相关回归 249 项通过。真实 GPU/vLLM、RDMA、极端并发和旧协议迟到消息边界仍待验证或处理。

- 本次完成：整理一处上游测试格式；全 PR 79 个变更 Python 文件的 Ruff 规则和格式检查通过，相关保存准入回归 72 项及编译打包通过。真实 GPU/vLLM、RDMA 和剩余评审项仍待验证。

- 本次完成：按项目 CI 固定版本整理 7 个源文件的 import；Ruff、isort、codespell、Buildkite 静态检查、wheel 内容检查及 306 项相关回归通过。真实 GPU/vLLM、RDMA、外部服务及剩余评审项仍需验证。

- 本次完成：S3 异步批量读取遇到缺失块时只返回连续前缀，释放缺口之后的成功对象，避免块与键错配；前缀及聚合回归 57 项通过。未连接真实 S3；后缀对象释放抛异常时会告警并继续，尚无重试队列。

- 本次完成：S3 缺口后对象的失败释放转交 CPU 与 StorageManager 共享的预取重试队列；CPU 后端关闭前会检查未释放对象。相关回归 454 项和读取所有权 200 项通过。S3 connector 的现有异步关闭路径仍需修复和验证；真实 S3、GPU/vLLM、RDMA 未验证。

- 本次完成：修复优先队列等待关闭时取消工作协程导致队列无法清空的问题；异步连接器改为等待异步关闭，远程后端传播关闭错误。覆盖排队任务、请求取消、并发关闭、非等待关闭及 S3 关闭；相关存储回归 140 项通过。非等待关闭无法强制中止已进入线程池的同步函数；真实 S3、GPU/vLLM 和 RDMA 仍未验证，极端并发与旧协议迟到消息边界仍需进一步验证。

- 验证限制：本次变更文件通过全部适用 pre-commit 检查；全仓 `pre-commit run --all-files` 因既有 legacy 文档末尾/行尾空白及多份既有测试的导入排序未通过，尚需整理。当前上游还包含 TensorRT-LLM 兼容 shim，与仓库 AGENTS.md 所述包边界不一致，需维护者确认并同步指导文件。

- 本次完成：整理既有 legacy 文档空白及测试文件导入顺序，完整 `pre-commit run --all-files` 已通过。真实 S3、GPU/vLLM、RDMA 及极端并发场景仍待验证；AGENTS.md 的包边界描述与已合入上游的 TensorRT-LLM shim 仍需同步。

- 本次完成：邮件评审点名的分层调度、磁盘写入和缓冲释放测试改用 `patch.object`，由测试结束回调恢复；相关 92 项测试通过。其他测试文件仍有方法直接赋值，尚未逐项清理。`get_event_future` 为上游已有公开接口且被测试用于检查事件，暂保留以避免兼容性变化。真实设备与外部服务验证仍未完成。

- 本次完成：区分优先队列中单个任务主动取消与工作协程自身取消，避免取消一个任务后后续任务卡住及关闭无法完成；异步、线程池及相关存储回归 52 项通过。真实 S3、GPU/vLLM、RDMA 与极端并发环境仍待验证。

- 本次完成：修正分层查询配置拒绝提示，不再把已支持的 chunk statistics 和命中率限制包装器错误列为不支持；scheduler bypass 与外部查询客户端仍明确拒绝。真实 vLLM/GPU、P2P/RDMA 和外部服务验证尚未完成。

- 本次完成：P2P 对端连接缺失或重试次数无效时避免分配暂存缓冲；验证对端响应类型及命中数量，异常响应不再返回错配对象，并回收暂存引用。使用真实 CPU 对象和受控对端测试；真实 P2P/RDMA、GPU 传输和异常时远端写入是否终止仍未验证，P2P 重复读取配置限制仍在。

- 本次完成：P2P 暂存对象清理、部分未命中及已完成读取被取消后的释放接入 CPU 后端共享重试队列；注入 unpin 和引用释放故障，验证失败步骤保留并可重试。持续释放失败可能积压；真实 P2P/RDMA/GPU 传输以及通信错误后远端写入是否已经停止仍未验证。

- 本次完成：P2P 服务端校验远端索引、本地读取数量和实际传输数量，短写或计数不一致时返回错误，不报告未经完整写入的命中；受控传输故障注入覆盖完整、短写及非法数量。真实 P2P/RDMA/GPU、通信异常后远端写入结束时序以及服务端读取失败时 pin 清理仍待进一步验证或处理。

- 本次完成：P2P 服务端查询使用 CPU pin 租约；读取失败、部分结果和释放异常时按本次所有权回收并支持重试，传输期间取消会等待传输任务结束。故障注入使用真实 CPU 对象和 CPU 后端方法，验证独立持有的 pin 与引用不受影响。CPU 后端内部引用回滚本身失败及通信错误后远端写入时序仍需处理或验证；真实 P2P/RDMA/GPU 未验证。

- 本次完成：CPU 批量读取中途失败时，引用回滚或 pin 释放失败的对象转入共享重试队列；入队发生在 CPU 锁释放之后，关闭会拒绝仍在交接的回滚，同一对象先释放 pin 再释放引用。注入故障验证独立所有权、重试与关闭拒绝持续故障。真实 P2P/RDMA/GPU 和通信异常后远端写入结束时序仍未验证。

- 本次完成：分层查询的键数或层数校验在协程早期失败时，按登记所有权回滚本次代次，保留其他代次及防旧结果栅栏；覆盖实际引擎异步入口和重复登记情形。真实 vLLM/GPU、多机消息延迟与其他异常交错仍待验证。

- 本次完成：引擎提交的后台查询发生异常时记录请求 ID、代次及异常栈；正常完成和取消不记失败，已覆盖实际事件循环及完成状态。多工作端异常如何归并为调度器可用的失败响应仍未解决；真实 vLLM/GPU 和多机网络未验证。

- 本次完成：分层协议新增工作端失败响应；同一代次任一工作端失败时，调度端不等待其他工作端同类响应，在调度线程清理全部工作端并回退为零命中。覆盖混合阶段、旧代次、重复响应和两个独立工作端的本机 ZeroMQ IPC；此新增响应需要调度端与工作端使用兼容版本。工作端故障或清理消息无法送达时仍需进一步处理，真实多机及 GPU 未验证。

- 本次完成：异步查询服务端以有限接收等待退出线程；线程未退出时拒绝关闭 socket 和上下文，可稍后重试，避免跨线程关闭导致 ZeroMQ 异常。真实多机和 GPU 环境仍未验证。

- 本次完成：分层取消、退休和部分提交失败的清理按代次及工作端保留未发送项，后台和关闭时重试，成功项不重复发送；交接与关闭受锁保护。新增 `lmcache:tier_scheduler_pending_cleanups_count` 指标，跨进程采集测试验证积压和归零。持续发送失败可能积压并阻止关闭；socket 接受消息不证明对端收到，真实多机网络及远端确认仍未验证。

- 本次完成：分层清理增加带请求 ID、代次和真实工作端编号的确认，未确认项持续重试；仅对应确认清除该工作端的待处理状态。工作端响应由单线程分发，旧零代次清理不要求确认。本机 ZeroMQ IPC 覆盖两工作端及首次确认丢失。确认表示工作端清理入口已返回，不保证后台传输和资源释放已结束；调度端与工作端需部署兼容版本，真实多机网络及进程重启交错仍待验证。

- 本次完成：清理入口明确报告是否接受，失败时工作端不确认，调度端保留重试；排队 CPU、磁盘和 P2P pin 租约释放失败转交共享队列，验证重试及独立 pin 保留。本机 IPC 覆盖首次清理未接受后重发。确认仍只表示清理已接受或交接，后台 I/O 与释放可能继续；真实多机、GPU/RDMA 和无队列回退异常仍待验证。

- 本次完成：存储管理器没有释放接口时，引擎使用回退重试队列处理清理和关闭时未消费的预取结果；失败步骤保留，关闭遇到持续故障会报错。测试覆盖 pin/引用失败、重复清理、关闭重试和独立 pin。异步设备传输失败后的独立释放路径、关闭并发及真实设备仍需进一步核查。

- 本次完成：设备读取成功或失败后的引用及 pin 释放接入引擎重试队列，保留具体 CPU pin 租约；设备未同步时继续隔离，不提前释放。故障注入覆盖同步延迟、释放失败及独立 pin。真实 GPU/RDMA 和释放操作已生效后再抛异常的歧义仍需验证。

- 本次完成：预取 token 处理失败、未命中及同键结果替代时，按每条结果的 pin 所有权和引用归属交给重试队列；重复借用引用也保留失败步骤。测试覆盖 pin/引用故障、独立 pin、同键替代及恢复。真实 GPU/RDMA 和释放操作已生效后抛错的情况仍待验证。

- 本次完成：预取 pin 或引用释放失败时，后台定期重试，系统空闲时无需等待新请求；队列清空后重试线程退出，持续失败仍保留积压并阻止关闭。线程启动失败会向调用方报告。相关资源回归 341 项通过；全仓 pre-commit、编译和打包检查通过。真实 GPU、S3、RDMA 和多机环境尚未验证；释放操作生效后抛错的歧义仍待验证。
