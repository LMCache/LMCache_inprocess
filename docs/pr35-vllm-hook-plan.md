# vLLM 调度 hook 本地候选

以整合分支 `5a3a27d` 为基线，使用 vLLM 0.33 的 `bind_gpu_block_pool` 和逐请求 `get_num_new_matched_tokens`，避免修改 `Scheduler.schedule` 或遍历其私有队列。逐请求提交受窗口、代次和抢占约束，绑定块池用于判断空闲 HBM；旧版未提供绑定时安全等待结果或超时。保留原分层结果、取消和非分层行为，并测试多个连接器隔离、重复调用和调度器类不变。

这是独立实验候选，不修改整合分支；逐请求提交时机不同于原调度前扫描，真实 vLLM/GPU、多进程、工作负载性能与公平性尚未验证，不推送。

结果：候选不再修改 Scheduler 类或访问其等待队列，通过连接器绑定 block pool 并在逐请求 hook 发起查询。使用真实 TierAdmission、受控 vLLM 和设备替身验证重复查询、窗口、抢占、两个连接器隔离、绑定/未绑定及本地 miss 的重复稳定性；相关回归 176 项通过，Ruff、Python 编译、源码包/wheel 构建及包检查通过。

限制：逐请求提交不同于原先调度前批量预取，尚未以真实 vLLM、MultiConnector、GPU 或多进程验证绑定与调度；没有空闲信息时采用保守等待，窗口被占满且工作端无法释放时仍可能等待。请求延迟、吞吐和公平性未经实际负载比较，不应视为已证明功能或性能等价。

## 分进程查询与响应验证计划

在本地测试中启动独立 Python worker 进程，使用真实 LMCacheAsyncLookupServer、真实 ZMQ IPC 和 msgspec 消息；调度侧使用真实 LMCacheAsyncLookupClient 的提交、响应聚合和取消方法，以及候选逐请求 hook。worker 内仅以受控引擎替身返回 lookup/preloaded ACK，并记录 cleanup；验证 pending→ready、epoch、重复 hook 不重复发消息及跨进程取消清理，进程和 socket 必须退出。运行专项和关联回归、Ruff、编译构建，本地提交。此测试不代表真实 vLLM 调度器、真实存储后端、多 GPU 或性能验证。

结果：独立 worker 使用实际 server 接收查询与 cleanup，调度侧实际 client 方法和真实 ZMQ/msgpack 验证 pending→ready、相同 epoch、重复 hook 只发一次及按代取消；进程正常退出。worker 引擎和 token database 使用替身，客户端通过 `__new__` 配置测试资源并手动驱动响应聚合，不等同于完整服务启动。关联回归 177 项通过，Ruff、Python 编译、源码包/wheel 和包检查通过。真实 vLLM、真实存储、设备、负载性能和公平性仍未验证。

## 首次查询避免立即取消计划

逐请求 hook 内首次提交 lookup 后，如果 HBM 空闲且 ACK 尚未返回，现实现立即将 pending 判为 miss 并取消，导致新查询几乎没有机会命中。让提交函数返回是否真的发送；本次发送后若仍 pending/queued，首次调用返回 None，交由下一调度次序重新判断；若发送期间 ACK 已完成则正常消费结果。后续未命中且 HBM 有空仍按原策略取消并返回 miss，窗口满时未提交查询的行为保持不变。测试真实 TierAdmission 和受控连接器覆盖快速 ready、首次仍 pending、下一次慢查询回退、重复查询、抢占及无块池；运行跨进程与关联回归、编译构建并本地提交。一次调度间隔不保证任意延迟下都能命中，真实 vLLM 性能和公平性仍需验证。

结果：三项新增专项覆盖 HBM 空闲下的快速就绪、下一次调用仍未就绪而回退、发送期间立即完成；真实 ZMQ 跨进程测试也覆盖 HBM 有空时的命中。关联回归 181 项通过，Ruff、Python 编译、源码包/wheel 构建及包检查通过。vLLM、worker 存储和设备仍为替身；一次调度间隔的实际时间、性能与公平性尚未验证。

## vLLM 0.33 真实源码接口验证计划

固定 vLLM v0.33.0 tag 对应提交 `4ba787ec9959e566d3b587a796dff07673324da5`，将官方 base 与 MultiConnector 源码下载到候选的 `.git` 临时目录。以 AST 提取实际 `bind_kv_cache_manager`、`get_num_new_matched_tokens` 方法，在受控替身上执行原始方法体，验证 manager→block pool 绑定、多连接器逐个调用与 None/命中处理及候选连接器的交接。记录文件哈希和来源；网络下载或测试失败应如实记录。此验证运行真实方法体但不是安装或运行完整 vLLM，不证明 GPU、完整调度循环、负载性能或公平性。仅新增可复现的验证脚本/测试和记录，运行相关回归、Ruff、编译构建并本地提交，不推送。

结果：校验官方源码 SHA-256 后提取方法体，验证绑定、pending→ready 和 MultiConnector 请求归属；相关测试 19 项通过。发现前置连接器返回 pending 时 LMCache 不会被调用，其 lookup 会延后；相比原提前扫描存在时机差异，性能影响和完整 vLLM/GPU 行为仍待验证。测试源码位于候选 `.git/vllm-033-audit`，缺少文件时专项测试跳过。

## 响应分片与代次清理原子交接计划

将 epoch 登记、响应验证及分片聚合、状态发布和 clear/retire/cancel 的对应清理由客户端锁保护，顺序固定客户端锁先于 TierAdmission 锁；网络 cleanup 不在锁内发送。拒绝无登记响应，旧响应不得污染新代分片。用受控线程、两个 worker 的部分 ACK、请求重用及真实 IPC 验证，运行关联回归、Ruff、编译构建并本地提交。消息部分发送失败及真实多 GPU 调度另行处理。

结果：四项专项覆盖三种清理与响应交错、旧代分片和无登记零代消息；候选关联回归 133 项通过，包括实际 ZMQ 跨进程测试。Ruff、Python 编译、源码包/wheel 构建及包检查通过。并行构建时一次 IPC worker 启动超过原 15 秒限时，延长到 30 秒并单独重跑通过；实际消息部分发送失败、真实多 GPU 和生产调度仍待处理或验证。

## 分层查询部分发送失败计划

查询登记后 hash、编码或多 worker 发送失败时，只撤销仍匹配的本地代次并清除分片，保留原异常；若已尝试网络发送，以非阻塞方式逐个尽力发送旧代 cleanup，即使一个 worker 失败也继续其他 worker。验证发送各阶段、cleanup 失败、新代隔离和真实 IPC，运行回归与构建、本地提交。无法送达 cleanup 的 worker 是否已释放仍未知；真实多 GPU 和生产调度另行验证。

结果：五项专项覆盖准备、首/后续发送及 cleanup 失败和新代隔离；候选关联回归 138 项通过，含实际 IPC 正常路径。Ruff、Python 编译、源码包/wheel 与包检查通过。发送故障由 socket 替身注入，cleanup 无法送达时远端释放未保证；真实多 GPU 和生产调度未验证。
