# PR #35 邮件评审逐项核对表

来源：用户提供的 2026-12-01 邮件，针对 PR 原始提交 `3239d2c5f9`。编号按邮件出现顺序，并非 GitHub 讨论编号。邮件中的 AI 评审可能有误，逐条需核实。

本表用于定位证据，不代表对应问题已解决。候选测试主要在本机 WSL CPU、替身后端或受控 IPC 上运行；真实 vLLM/GPU、完整部署和远端 PR 状态需另行核验。候选尚未完整拆分；调度 hook、重复读取与磁盘候选已在本地组合并经受控测试，真实 vLLM/GPU 和完整运行时尚未验证。

“候选记录”指 [整合计划](pr35-original-integration-plan.md) 的对应章节，含历史阶段性结果及限制；调度候选另见 [vLLM hook 计划](pr35-vllm-hook-plan.md)。编号 17 的本地异步 CPU/磁盘重复读取已在本地默认启用；其他后端和逐层模式尚未实现或验证。编号 6 的 chunk statistics 与命中率限制包装已本地支持；bypass 和外部客户端组合仍被拒绝。所有条目都需要按当前最终 diff 和适用场景重新核验。

| 序号 | 邮件级别 | 原评审主题 | 线索与下一步 |
| --- | --- | --- | --- |
| 1 | blocker | Unconditional pre-evict/drop drops every store when pre_evict_for_save returns 0 (PD, Maru, local_cpu off, hidden free list) | 保存准入不可用时的回退计划；适配器与实际引擎准入方法的受控组合测试见 [验证计划](pr35-save-fallback-integration-plan.md)，真实 PD/GPU 未验证 |
| 2 | blocker | Prefetched buffers are never released when retrieve() is not called (can_load=False, layerwise, blending) | 未消费预取的结束清理计划；注意力元数据缺失时的预取清理计划 |
| 3 | blocker | Branch is not rebased onto main (#54 module-layout move); new test imports break on lmcache>=0.5.9 | PR #35 与上游 main 整合计划 |
| 4 | major | Unsynchronised abort state between lookup-server thread and storage loop allows a double release | tier 查询和读取交接的线程同步计划 |
| 5 | major | Benchmark-specific magic values change behaviour for everyone: 20GiB pool split and 32-chunk eviction cap | 显式预取池配置计划；移除 32 块预驱逐预算上限计划；磁盘预取并发显式配置计划 |
| 6 | major | Worker enables the split protocol from config while the scheduler also requires lookup_phase on the client; wrapped clients hang | 分层协议与查询客户端能力一致性计划；统计及命中率限制包装见 [统计计划](pr35-split-statistics-plan.md) 和 [限额计划](pr35-split-hit-limit-plan.md)，bypass 与外部客户端仍待处理 |
| 7 | major | Cleanup with epoch 0 never releases an epoch-stamped prefetch, contradicting the documented '0 = current' semantics | epoch 0 清理已完成预取计划 |
| 8 | major | Per-request tier dictionaries grow without bound | 分层代次回收计划；未匹配取消的保留上限及指标见 [计划](pr35-cancelled-epochs-plan.md)，超时/超限后迟到消息不再保证拦截 |
| 9 | major | Class-level monkey-patch of vllm Scheduler.schedule | 独立候选：移除 vLLM 类级调度补丁计划；另见 vllm-hook 计划 |
| 10 | major | Missing-key assertion in batched_get_non_blocking leaks earlier staging buffers and disk pins | 磁盘部分读取前缀与准备失败回滚计划 |
| 11 | major | Split-pool eviction ignores the configured cache policy | 分池淘汰遵循缓存策略计划 |
| 12 | major | PR mixes six independent changes; split it | 拆分候选：独立磁盘写线程池计划；尚未形成完整拆分 |
| 13 | major | Tier abort state is changed from two threads without a lock | tier 查询和读取交接的线程同步计划 |
| 14 | major | New per-lookup maps can grow for the life of the process | 分层请求代次记录回收计划；请求结束后的调度状态清理计划 |
| 15 | major | vLLM-specific scheduler code sits in the shared tier_pipeline.py module | vLLM 调度代码模块边界计划 |
| 16 | major | The new setting and pool split have no user docs | 显式预取池配置计划；磁盘预取并发显式配置计划 |
| 17 | major | No test calls get_num_new_matched_tokens or retrieve twice for the same request | 重复查询及重复读取验证计划；本地异步默认启用见 [计划](pr35-default-repeat-plan.md)，其他后端仍未完成 |
| 18 | major | No test covers the drop-on-allocation-miss rollback in store | 保存中途分配失败回滚与事件计划 |
| 19 | minor | Other in-flight containers need the same safeguard | 请求结束后的调度状态清理计划；仍需逐容器核对 |
| 20 | minor | Exceptions are swallowed without a warning log | 审查中的异常回退日志计划；仍需逐处核对 |
| 21 | minor | Unused parameters, methods and fields are kept | 删除审查指出的无用预算与前缀助手计划；仍需逐项核对 |
| 22 | minor | _pool_free_stats returns components no caller uses | 审查命名与无用池统计计划 |
| 23 | minor | StorageManager re-derives the aligned chunk size | 统一保存与预取 chunk 对齐计划 |
| 24 | minor | _evict_keys ignores the cache policy; the unpin helpers are duplicates | 分池淘汰遵循缓存策略计划；仍需检查 unpin 去重 |
| 25 | minor | _tier_hbm_free goes stale within a schedule pass | 调度期间 HBM 空闲状态刷新计划；另见 vllm-hook 计划 |
| 26 | minor | The submit_put failure branch has no test | 拆分候选：独立磁盘写线程池计划；另见 disk-put 候选 |
| 27 | minor | Tests replace methods by attribute assignment | 未核实所有测试，需逐处检查 |
| 28 | minor | get_event_future may have no remaining callers | 需核实当前调用及接口兼容性 |
| 29 | minor | Contains pins keys that are then unpinned when a GET is already reading | 读取进行中避免重复查询 pin 计划 |
| 30 | minor | TierLoad.tiers uses positional tuples | 分层加载条目命名和类型计划 |
| 31 | minor | Public APIs lack precise types and docstrings | 分配用途类型与运行时校验计划；异步响应 kind 类型与消息兼容计划，仍需逐项检查 |
| 32 | minor | Violates team rule v0016c1-002 | 当前非零 epoch 提前返回后仍在队列分支前计算 current；需判断是否继续收窄 |
| 33 | minor | Violates team rule v0019c1-010 | 已以公开的 `notify_host_memory_returned` 接口替代引擎对该私有方法的访问；其他跨类私有接口仍需核对 |
| 34 | minor | Violates team rule v0027c1-002 | README 审查整理计划；`abort_tier_load` 等说明仍需精简核对 |
| 35 | nit | Comments justify code by outside modules and benchmarks | 需逐处核实 |
| 36 | nit | test_local_cpu_pre_evict.py is not under the mirrored source path | 需核实当前路径 |
| 37 | nit | String parameters with fixed values do not list them | 分配用途类型与运行时校验计划；异步响应 kind 类型与消息兼容计划，仍需逐项检查 |
| 38 | nit | tier_pipeline.py does not follow the module layout | 需核实当前文件布局 |
| 39 | nit | _host_free_bytes does not return host free bytes | 审查命名与无用池统计计划 |
| 40 | nit | Trivial single-use helpers | 删除审查指出的无用预算与前缀助手计划；仍需逐处核实 |
| 41 | minor | Reaches into private members of other classes and packages | 空闲列表无锁时回退计划；其他私有接口仍需逐项核实 |
| 42 | minor | Duplicated alignment helpers and imports inside functions | 统一保存与预取 chunk 对齐计划；其他导入仍需逐项核实 |
| 43 | minor | Stringly-typed protocol and weak typing on new APIs | 异步响应 kind 类型与消息兼容计划；其他接口仍需逐项核实 |
| 44 | nit | Benchmark changelog prepended to package README | README 审查整理计划 |

## 当前交付缺口

- 完整功能候选相对于 `15b228d` 当前涉及 82 个文件；不能把它当作已完成拆分的小 PR。
- 磁盘、重复读取和 vLLM hook 已本地组合并通过受控回归；这些测试尚不能证明组合满足所有生产场景。
- 每个评审项需要在拟提交的最终差异上对应代码和测试，再核实兼容性、资源所有权、故障恢复与实际设备。
- 远端 PR 尚需根据最新 GitHub 状态重新核对；本表不代表已经更新远端或回复维护者。
