# 分层查询与 chunk statistics 包装器计划

当前分层配置一律拒绝 chunk statistics：包装器只实现旧 lookup，未转发分层协议也不会统计 submit_lookup。为统计包装器明确转发分层查询状态、准入、取消和退休接口；对 submit_lookup 使用与原 lookup 相同的一次性请求统计及耗时逻辑，重复提交同 ID 不重复记录。去掉该配置组合的静态拒绝，保留对 hit/miss 限制、scheduler bypass 和外部客户端的拒绝；真实客户端能力仍需启动时检查。测试包装器实际统计、重复提交、失败传播、取消与退休、与实际调度 hook 的连续调用以及配置/工厂兼容，执行关联回归、Ruff、Python 编译与包构建，README 记录并本地 main 提交。真实 vLLM、多进程及其他包装组合仍未验证或实现。

## 结果与核对

统计包装器显式转发分层协议和准入对象，在 submit_lookup 后按 ID 一次性记录；分层配置允许 chunk statistics，启动校验同时核对包装器和内层客户端能力。实际工厂与统计记录器测试、调度 hook 和查询客户端关联回归 86 项通过。实际本地 ZeroMQ 跨进程测试中，统计包装器覆盖正常、pending 取消和 ready 取消 3 项；该组使用统计记录器及 worker 引擎替身。

命中率限制、scheduler bypass 和外部客户端与分层协议的兼容仍未实现；真实 vLLM/GPU、多进程生产服务与整个 PR 拆分未验证。
