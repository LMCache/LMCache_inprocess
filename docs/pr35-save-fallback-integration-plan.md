# 保存准入回退的跨组件验证计划

邮件 blocker 1 指出 PD、local_cpu=False、单池及默认关闭分层配置不能测量准入时会丢掉所有 store。现有测试分别对引擎和适配器使用替身；新增实际 LMCacheEngine.pre_evict_for_save 与实际 vLLM 适配器保存入口的组合测试，分别覆盖 PDBackend 类型、关闭 CPU 热缓存、单池和分层关闭，并同时覆盖普通与逐层保存；存储动作与 GPU 仍用替身，检查调用和 drop_on_alloc_miss=False。保留现有已知零容量时跳过测试；运行保存及相关回归、Ruff、Python 编译和包构建，README 记录边界并本地 main 提交。这不代表真实 PD 网络、GPU 或全服务验证。

## 结果及核对

实际适配器调用实际引擎准入方法，在 PDBackend 类型、CPU 热缓存关闭、单池及分层关闭条件下，普通和逐层保存均调用存储且 drop_on_alloc_miss=False；可测容量零时跳过，有容量时按准入执行。保存、CPU 准入和预取清理相关回归 94 项通过，运行时警告按错误处理。PD 对象通过 `__new__` 构造，存储、设备和 vLLM 使用替身；真实 PD 网络、GPU 和完整服务未验证。
