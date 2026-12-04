# P2P 查询与重复读取整合验证计划

前一阶段仅把实际 P2P GET 的结果直接注入事件；本阶段通过实际 LMCacheEngine.async_lookup_and_prefetch、StorageManager 及 P2P 的 contains/GET/聚合完成数据交接，再连续两次 retrieve 和请求结束清理。使用真实 CPU 对象和独立事件循环；controller、对端 socket、传输及 GPU 接口采用受控替身，检查对端填入的字节、响应、每次复制和对象的 pin/引用。实验租约仅在测试中注入，覆盖完整与部分命中；不将其视为真实 P2P/RDMA 端到端或直接放开 P2P 配置。运行相关回归、Ruff、Python 编译及包构建，README 记录并本地 main 提交。

## 结果及核对

实际引擎、StorageManager 和 P2P contains/GET 在独立事件循环中完成受控 controller/socket 的查询、数据写入与聚合；完整和部分命中两次读取相同字节，请求结束后对象 pin/引用归零。相关读取和资源回归 234 项通过；测试手动注入租约，P2P controller、传输、对端 socket 和 GPU 均为替身。真实 P2P/RDMA、并发清理、分层协议和配置默认启用尚未验证或实现。
