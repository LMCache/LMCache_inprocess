# PR #35 邮件评审逐项核对表

来源：用户提供的 2026-12-01 邮件，针对 PR 原始提交 `3239d2c5f9`。编号按邮件出现顺序，并非 GitHub 讨论编号。邮件中的 AI 评审可能有误，逐条需核实。

本表用于定位证据，不代表对应问题已全部解决。用户决定暂不拆分大 PR；GitHub 状态可能随新的推送和审查变化。早期测试主要在本机 WSL CPU、替身后端或受控 IPC 上运行；截至代码提交 `021a855`，已补充有限的真实 vLLM/GPU 测试，具体范围和限制见文末。RDMA 和完整部署尚未验证。GitHub 原 AI 评审后来显示已撤回；本表仍依据用户提供的邮件核对问题。

“候选记录”指 [整合计划](https://github.com/SurData-io/LMCache_inprocess/blob/977706d87ff62da15fc855ffd18c55d4e4af794a/docs/pr35-original-integration-plan.md) 的对应章节，含历史阶段性结果及限制；调度候选另见 [vLLM hook 计划](https://github.com/SurData-io/LMCache_inprocess/blob/977706d87ff62da15fc855ffd18c55d4e4af794a/docs/pr35-vllm-hook-plan.md)。编号 17 的异步 CPU/磁盘、P2P、标准 Redis 和 S3 重复读取及逐层预取在下表所列受控环境中已测试；真实 GPU、云服务、跨机网络和其他场景仍待验证。编号 6 的 chunk statistics 与命中率限制包装已本地支持；bypass 和外部客户端组合仍被拒绝。所有条目都需要按当前最终 diff 和适用场景重新核验。

| 序号 | 邮件级别 | 原评审主题 | 线索与下一步 |
| --- | --- | --- | --- |
| 1 | blocker | Unconditional pre-evict/drop drops every store when pre_evict_for_save returns 0 (PD, Maru, local_cpu off, hidden free list) | 容量不可测返回未知，适配器回退普通保存；PD 类型、CPU 热缓存关闭、单池和分层关闭均覆盖普通/逐层保存，已知零容量仍按准入跳过。相关回归 101 项通过、2 项跳过；PD 网络、GPU 与 vLLM 为替身，见 [验证计划](https://github.com/SurData-io/LMCache_inprocess/blob/977706d87ff62da15fc855ffd18c55d4e4af794a/docs/pr35-save-fallback-integration-plan.md) |
| 2 | blocker | Prefetched buffers are never released when retrieve() is not called (can_load=False, layerwise, blending) | `test_pr35_unused_prefetch.py` 覆盖无法读取、逐层、blending、正在进行及缺失注意力元数据；普通引擎关闭的未消费结果和失败重试见 [计划](https://github.com/SurData-io/LMCache_inprocess/blob/977706d87ff62da15fc855ffd18c55d4e4af794a/docs/pr35-close-unconsumed-prefetch-plan.md)。远程预取独立 pin 保护已通过受控测试；S3 批量获取取消或启动失败时等待已启动下载再回收；大小不符、下载失败或取消的释放均可重试。真实 GPU/vLLM、S3 服务与全部并发交错尚未验证 |
| 3 | blocker | Branch is not rebased onto main (#54 module-layout move); new test imports break on lmcache>=0.5.9 | PR 当前基线 `5ce4eeb` 已合入；最新代码在固定 LMCache `d1823b1` 的 Python 3.10/3.12/3.13 安装后 smoke 各 6 项通过，3.12 指定 CPU 回归 137 项通过。最新 dev `9a0f077` 的 CPU 构建叠加 wheel 后 smoke 6 项通过。真实 GPU 和 GitHub CI 未验证 |
| 4 | major | Unsynchronised abort state between lookup-server thread and storage loop allows a double release | 工作端取消与完成交接共用状态锁；新增 DONE 发布时并发取消测试，核对引用和 pin 各释放一次并保留另一持有者的 pin |
| 5 | major | Benchmark-specific magic values change behaviour for everyone: 20GiB pool split and 32-chunk eviction cap | 预取池默认 0 并显式配置，磁盘并发可配置且有用户文档；逐层预取预算计入每层、长分段向上取整并排除已驻留 CPU 对象；真实 CPU 分配器满池测试可回收并分配 65 块。配置与保存相关回归 91 项通过，真实 GPU 未验证 |
| 6 | major | Worker enables the split protocol from config while the scheduler also requires lookup_phase on the client; wrapped clients hang | 统计与命中率限制包装器转发分层协议及旧协议未消费查询清理，旧协议异步缓存结果按已记录请求长度限制命中率，关闭失败时保留包装器状态；绕过包装器发起的查询缺少长度时仍透传原值，bypass 与外部客户端按邮件建议在配置时明确拒绝。配置、包装器及本机跨进程 ZeroMQ 组合回归 59 项通过；工作端引擎和统计记录器为替身，真实 vLLM/GPU 尚未验证 |
| 7 | major | Cleanup with epoch 0 never releases an epoch-stamped prefetch, contradicting the documented '0 = current' semantics | 零代次同时解析当前事件、在途请求及重复读取租约；测试覆盖新旧代次交错、选择后新事件和工作端任务到达、释放重试与旧协议。真实多机时序尚未验证 |
| 8 | major | Per-request tier dictionaries grow without bound | scheduler 代次清理及 worker 命中/未命中各 1,000 个请求的在途代次清理有回归；未匹配取消有 TTL、容量限制及指标，超限后迟到消息不再保证拦截。失败释放队列在持续故障时仍可能增长 |
| 9 | major | Class-level monkey-patch of vllm Scheduler.schedule | 已移除类级补丁，查询从公开请求 hook 发起；`mock_req` 跳过规则来自上游基线并保留。公开 hook、vLLM 0.33 源码契约及调度回归 71 项通过，完整 vLLM/GPU 未验证 |
| 10 | major | Missing-key assertion in batched_get_non_blocking leaks earlier staging buffers and disk pins | 缺键返回连续前缀；准备失败和取消回收暂存及磁盘 pin。真实临时文件、并发取消及失败释放重试相关 64 项回归通过；真实 GPU 尚未验证 |
| 11 | major | Split-pool eviction ignores the configured cache policy | 分池淘汰遵循缓存策略；逐层批量分配先无副作用查看 LFU 候选，仅在整组实际淘汰时更新策略，pin、缺层、跨池和未选中对象保留频率 |
| 12 | major | PR mixes six independent changes; split it | 用户明确决定暂不拆分，当前 PR 保持完整改动；维护者是否接受尚未知 |
| 13 | major | Tier abort state is changed from two threads without a lock | 工作端 tier 状态交接使用 RLock；客户端响应、取消及 retire 使用客户端锁。竞态回归涵盖结果发布、读取注册和代次响应；真实多机运行尚未验证 |
| 14 | major | New per-lookup maps can grow for the life of the process | 分层请求清理、代次和状态指标已实现；worker/scheduler 生命周期、取消上限及响应竞态测试共 57 项通过。并发异常和长期运行边界仍需核查，见 [计划](https://github.com/SurData-io/LMCache_inprocess/blob/977706d87ff62da15fc855ffd18c55d4e4af794a/docs/pr35-scheduler-metrics-plan.md) |
| 15 | major | vLLM-specific scheduler code sits in the shared tier_pipeline.py module | vLLM block pool 和请求处理位于 integration/vllm；共享模块保留队列及准入逻辑。相关 hook 和状态回归 71 项通过 |
| 16 | major | The new setting and pool split have no user docs | 配置参考已列出配置并修正包装器支持范围；异步加载使用页加入示例、限制及默认值，新增分层查询、准入和池划分设计文档。真实 GPU/vLLM 尚未验证 |
| 17 | major | No test calls get_num_new_matched_tokens or retrieve twice for the same request | 重复查询覆盖 pending/queued/timeout/ready/miss；旧协议响应或发送超时后也保持未命中直到调度推进，请求结束清除标记且保留在途清理，迟到回复仍清理；核对结果相同及清理消息不重复；异步 CPU/磁盘、本机 Redis、受控 P2P 和回环 HTTP 上真实 S3 客户端的重复读取已测试。GPU 复制为替身；vLLM 逐层适配器传递请求 ID、配置与代次，并按最终掩码上报缺失块，本地 CPU/磁盘、Redis、S3 和受控 P2P 逐层异步预取重复读取已支持；blending 请求 ID、配置和代次已传递给逐层读取，异步分段查询分别传递命中位置和实际段长，P2P 按每段及每层分配，受控传输下端到端覆盖普通/分层协议、完整/部分命中、两次读取与释放，缺少段长时拒绝分配；混用旧工作端尚未验证；本机 CPU/磁盘分段预取与 blending 生成器重复读取通过，含缺层前缀；生成器向适配器返回命中掩码，按分段位置排除分隔符和已缓存前缀后上报缺失块；CPU 替身回归覆盖缺层、无效掩码和多请求，真实 GPU 和其他 blending 后端未验证，其他远程后端、云 S3 和真实 P2P 网络未完成，显式关闭重复读取时仍为单次消费 |
| 18 | major | No test covers the drop-on-allocation-miss rollback in store | `test_pr35_store_rollback.py` 对普通与逐层保存注入部分分配后失败，核对所有对象引用归零、真实 CPU 分配器空闲槽恢复、未执行 GPU 复制或提交、原有事件保留；含保存准入回退的相关回归 72 项通过。GPU 复制采用替身，真实设备未验证 |
| 19 | minor | Other in-flight containers need the same safeguard | `LocalDiskWorker.prefetch_tasks` 是基线已有字段，项目内仅初始化、没有读写调用；旧协议未知/完成后的迟到响应已过滤并跟踪部分发送；非超时发送错误将出错工作端视为可能收到请求并保留清理责任；清理分工作端记录本地发送进度，失败重试跳过已成功的工作端；异常发送结果不明仍可能重复；客户端关闭会先尝试完成已就绪的旧协议清理，未完成时保留连接并报错供重试。同 ID 重用缺少代次保护，失败释放队列在持续故障下可能积压，外部使用该字段不能排除 |
| 20 | minor | Exceptions are swallowed without a warning log | 邮件明确列出的 chunk/对齐、HBM 空闲数、drain 调度、store slot 和 abort 回退均有 warning；`test_pr35_fallback_logging.py` 注入异常核对日志。部分启动失败时 CPU 预取引用释放失败也进入重试队列；不能据此声称全部代码中的异常都已逐处核查 |
| 21 | minor | Unused parameters, methods and fields are kept | 无用预算、前缀助手及 TierAdmission 只写入的 `_order` 已移除；磁盘 `write_back` 属上游已有公开签名而保留，取消跟踪仍有实际调用；内存释放通知改用构造时初始化的锁，已移除重复的惰性创建。其他项继续核对 |
| 22 | minor | _pool_free_stats returns components no caller uses | 旧的多值统计接口已移除；`_pool_allocatable_slots` 仅返回整块可分配数量，不可测时返回 None。空闲区间与碎片回归已覆盖 |
| 23 | minor | StorageManager re-derives the aligned chunk size | StorageManager 委托 CPU 后端的 `aligned_preload_slot_bytes`；保存和预取按各自分配池对齐方式计算，对齐回归已覆盖 |
| 24 | minor | _evict_keys ignores the cache policy; the unpin helpers are duplicates | `_evict_keys` 先筛选目标池再调用配置的缓存策略；逐层批量分配对 LFU 先查看候选，再提交实际淘汰；`_unpin_tier_load` 将释放委托给 `_unpin_deferred`，不再复制释放实现。保留包装以承接 `TierLoad` 的所有权字段；CPU 预驱逐和缓存策略测试 42 项通过 |
| 25 | minor | _tier_hbm_free goes stale within a schedule pass | 已移除缓存的 `_tier_hbm_free`，每次准入查询从绑定的 block pool 获取空闲状态；[vLLM 0.33 调度器](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/scheduler.py)调用 `bind_kv_cache_manager`，[连接器基类](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py)再调用重写的 `bind_gpu_block_pool`。公开 hook 回归覆盖状态变化；真实 vLLM/GPU 尚未验证 |
| 26 | minor | The submit_put failure branch has no test | 已覆盖提交失败、引用释放失败重试、容量与在途登记回滚；磁盘关闭在写线程结束后再次检查释放队列 |
| 27 | minor | Tests replace methods by attribute assignment | 邮件点名的分层调度（含更名后的空闲容量方法）、磁盘写入及释放测试改用受测试生命周期管理的 `patch.object`；相关调度、并发和存储回归 179 项通过。新增竞态和关闭测试中同类方法也已使用受测试生命周期管理的替换；其他测试仍有直接赋值，需要继续逐处检查 |
| 28 | minor | get_event_future may have no remaining callers | 项目内生产代码已无调用，但上游已有公开接口且测试用于检查事件；保留以免破坏外部使用者，不能证明仓库外无调用 |
| 29 | minor | Contains pins keys that are then unpinned when a GET is already reading | 检查到同 ID 正在读取时在 contains 前返回；若读取在检查后启动，则释放本次新取得的 pin。对应状态、竞态和 CPU/磁盘/P2P 所有权回归 140 项通过；真实多机未验证 |
| 30 | minor | TierLoad.tiers uses positional tuples | `TierLoad.tiers` 改为 `list[TierRead]`，条目用具名字段描述后端、键、分块数量和长度 |
| 31 | minor | Public APIs lack precise types and docstrings | `TierRead` 使用后端和缓存键类型；lookup phase、令牌数及 offer 时间接口已补充类型与文档。`allocatable_bytes` 的分配器参数使用共同的 `MemoryAllocatorInterface` 并说明参数、返回值和异常；统计和命中率限制包装器的同名接口亦补充类型与说明；其他接口仍需逐项检查 |
| 32 | minor | Violates team rule v0016c1-002 | 当前代次仅读取分支需要时获取；排队任务和无活动请求不再提前计算 |
| 33 | minor | Violates team rule v0019c1-010 | 已以公开的 `notify_host_memory_returned` 接口替代引擎对该私有方法的访问；分层结果入队和 pin 所有权转移、旧路径完成回调及部分启动失败清理已提取为独立阶段，取消与异常时仍由对应持有者清理，分层和旧路径的分块推进已合并；但 `async_lookup_and_prefetch` 主循环仍较长，邮件关于复杂度的意见尚未完全解决；其他跨类私有接口仍需核对 |
| 34 | minor | Violates team rule v0027c1-002 | README 已改为当前状态摘要，逐次历史可在 Git 记录中查看；`abort_tier_load` 文档已精简；其他接口仍需核对 |
| 35 | nit | Comments justify code by outside modules and benchmarks | 邮件点名的三个外部配置/基准注释已移除，保存 token 说明改为本地语义；其他新增注释仍需检查 |
| 36 | nit | test_local_cpu_pre_evict.py is not under the mirrored source path | 已移动至 `tests/inprocess/v1/storage_backend/` 并更新测试辅助函数的导入 |
| 37 | nit | String parameters with fixed values do not list them | 查询阶段使用包含六种值的 `LookupPhase` 并补充准入与取消说明；分配用途与响应 kind 已有类型和校验，其他接口仍需逐项检查 |
| 38 | nit | tier_pipeline.py does not follow the module layout | 常量和类型之后先定义公开类，再定义公开模块函数 |
| 39 | nit | _host_free_bytes does not return host free bytes | 原 `_host_free_bytes` 已移除，当前 `_preload_allocatable_bytes` 名称与分配池可用容量的用途一致 |
| 40 | nit | Trivial single-use helpers | 已移除邮件点名的调度桥接助手与单次调用的 `forget_preempt`；请求结束测试覆盖幂等清理与保留其他请求 |
| 41 | minor | Reaches into private members of other classes and packages | 引擎已改用 `notify_host_memory_returned`；CPU 后端仍读取上游地址管理器的私有 `_explicit_list` 和 `_lock`。固定版 `d1823b1` 与 dev `9a0f077` 的公开 `get_free_size` 只给总字节数，不能区分碎片，不能准确替代可分配块数。缺少私有字段时回退普通分配；碎片、配置和回退回归 83 项通过。仍需上游公开空闲区间接口或其他可靠方案，其他私有访问也需核实 |
| 42 | minor | Duplicated alignment helpers and imports inside functions | 邮件点名的对齐计算由 CPU 后端统一提供，`_chunk_size_bytes` 使用模块级导入；其他导入仍需逐项核实 |
| 43 | minor | Stringly-typed protocol and weak typing on new APIs | 用途、响应 kind 和查询阶段已有明确类型；邮件点名的 serializer 和缺失磁盘 key 使用显式处理，磁盘预取缺失 shape/dtype 与写入缺失 tensor 也改为运行时校验，优化模式回归通过。其他接口仍需逐项核实 |
| 44 | nit | Benchmark changelog prepended to package README | 已移除基准日志及后续重复的开发过程记录；README 保留简短完成与未完成状态，用户配置移至异步加载使用页，历史可在 Git 记录中查看 |

## 当前交付缺口（核对时点：2026-12-05）

- 相对已合入的上游 `5ce4eeb`，当前变更涉及 232 个文件（截至代码提交 `543addb`）；用户决定暂不拆分，维护者尚未批准。
- CI 固定版本的 Ruff、isort、codespell、Buildkite 静态检查和 wheel 内容检查在本地通过；安装后冒烟测试 6 项、指定 CPU 测试 137 项通过，但 GitHub 当前未报告检查结果，不能称为远端 CI 通过。
- 旧协议同 ID 重用时无法辨别极迟响应；取消记录超过 TTL/容量后无法保证拦截；持续释放失败可能积压。后台关闭的极端交错仍需检查。
- P2P 的真实传输尚未验证；其他远程后端及真实 GPU/其他 blending 后端的重复读取未完整支持或验证；有限的 GPU/vLLM 测试见文末，RDMA、EC 和外部服务尚未验证。
- 编号 1–44 均需在最终差异上逐条核实，现有测试和链接不代表全部问题已经解决。没有代用户发送新的维护者回复。


## 依赖兼容补充验证（2026-12-05）

- Python 3.12、CPU 环境从已安装的 in-process wheel 运行 smoke：LMCache 0.5.9 wheel 6 项通过。
- 上游 LMCache dev `b9e597f82779e147747735bd420951d601e51036` 使用 `NO_GPU_EXT=1` 编译安装后，smoke 6 项通过，controller 与 standalone 的 `--help` 通过。测试复用了本地依赖并使用 vLLM 替身，不能证明真实 GPU 推理或其他 Python 版本兼容。

- 已在独立 Python 3.10.22 和 3.13.18 环境安装 CPU 版 PyTorch、LMCache 0.5.9 和 in-process wheel，仓库外 smoke 各 6 项通过，controller / standalone 帮助命令均通过；每个版本有 170 条 OpenTelemetry 弃用警告。此次使用 0.5.9 发行包，并非 CI 指定的 LMCache 源码提交，真实 GPU/vLLM 仍未验证。

- 进一步按 CI 的上游固定提交 `d1823b1e575b35f379c0faa3ea1cfc2cd690578f` 分别构建并安装 CPU 扩展：Python 3.10.22 与 3.13.18 的安装后 smoke 各 6 项通过，两个命令入口帮助均通过；各有 170 条 OpenTelemetry 弃用警告。构建复用先前安装的依赖且禁用 GPU 扩展，不等同于 GitHub CI 全矩阵或 GPU 运行验证。

- Python 3.12.3 使用上游固定源码 `d1823b1` 编译的 CPU 扩展及安装后的 in-process wheel，在独立环境且未注入 vLLM 替身的条件下，smoke 6 项、CI 指定 CPU 测试 137 项通过（4 项按标记排除）；controller / standalone 帮助命令通过。测试有 OpenTelemetry 弃用和 Prometheus 多进程标签警告；依赖由本地安装复用，未运行 GitHub CI 或 GPU 测试。

- 2026-12-05 针对提交 `770aa7e` 重新构建并安装 wheel，在 `.git` 下的隔离运行目录按 CI Python 3.12 固定 LMCache 源码 `d1823b1` 执行：smoke 6 项通过，指定 CPU 测试 137 项通过、4 项按标记排除；两个命令入口的 `--help` 通过。依赖来自本地已准备环境，运行有 OpenTelemetry 弃用及 Prometheus 多进程标签警告，不代表 GitHub CI、GPU 或真实多机通过。

- 2026-12-05 针对代码提交 `3b52491` 重新构建并安装 wheel，在独立 Python 3.12 环境以 CI 固定的 LMCache 源码 `d1823b1` CPU 构建运行：smoke 6 项、指定 CPU 测试 137 项通过，4 项按标记排除；两个命令入口帮助均通过。确认导入的是安装后的 in-process 包。存在 OpenTelemetry 弃用及 Prometheus 多进程标签警告；GitHub CI、真实 GPU 和多机尚未验证。

- 2026-12-05 针对代码提交 `2536409`：固定源码 `d1823b1` 在 Python 3.10、3.12、3.13 的安装后 smoke 各 6 项及两个命令入口帮助均通过；3.12 另有 CI 指定 CPU 测试 137 项通过、4 项排除。上游 dev 最新提交 `9a0f077` 以 CPU 扩展构建，wheel 内容解压合并到隔离目录后 smoke 6 项及两个入口帮助通过。依赖由现有环境提供，不能等同于 GitHub CI 全新安装；真实 GPU 未验证。

- 2026-12-05 对代码提交 `f486c69` 的已安装 wheel，使用 Python 3.12 和固定上游 CPU 环境重跑 CI 指定测试：首次 136 项通过、1 项失败、4 项排除；失败为遥测后台测试在 10 秒内未收到记录。该项单独重跑通过，整组再次运行 137 项通过、4 项排除。首次失败原因未查明，不能据此断定是偶发还是代码问题；本机无可用 NVIDIA 工具，未进行 GPU 测试。


## 邮件点名的类型标注补充（2026-12-05）

- 为空闲区间计数、分配器查询和 vLLM 查询准备中仍存在且未标注的辅助接口补充类型；其他点名接口已标注或已删除。未改变运行行为。
- 本地 CPU 与 vLLM 替身回归 120 项通过；对应测试夹具同步了客户端工作端数量和按工作端发送清理的接口。真实 GPU/vLLM 验证仍未完成。

## 真实 GPU 与历史性能基线补充（2026-12-05）

- 对代码提交 `021a855`，在 RTX PRO 6000、vLLM 0.33.0 和 LMCache 0.5.9 上，真实模型请求及从 CPU 缓存读取已运行。验证范围不包含真实多机、所有后端或所有模型布局；Qwen 融合 K/V 布局的直接 GPU—CPU—GPU 往返在本 PR 和上游测试包上均有数据不一致，不能据此声称该布局正确。
- 复用历史原生 LMCache 结果，仅重新测试 PR：GLM 4.7 Flash、MPS 29%、相同请求轨迹的三次小规模续聊，PR 综合输出为 114.52、127.13、129.33 tok/s，历史上游为 119.59、128.18、128.27 tok/s，中位数分别为 127.13 和 128.18 tok/s。每次两侧均为 8/8 请求成功、输入指纹一致，服务端日志均有 4 次实际读取。部分输出 token 序列不同；历史上游使用 LMCache 0.5.7.post1，PR 使用 0.5.9，因此不能将差距单独归因于 PR，也不能以此声称性能超过上游。
- 历史 GLM 720×3 大工作集轨迹存在，但原基线使用 47 GiB 磁盘缓存，测试时没有单一文件系统具备足够可用空间；当前未完成相同容量的 PR 对比。测试结束后已释放 GPU，并移除本次临时缓存，保留测试结果与日志。
