# PR 35 项目 CI 质量检查修复计划

1. 按项目固定的 isort 6.0.1 整理 CI 报告的源文件 import，不改变逻辑；再用 CI 固定版本 Ruff 验证规则和格式。
2. 运行 CI 的 isort、codespell、Buildkite 静态检查及 wheel 内容检查；明确实际不能运行的 GPU 和外部依赖测试。
3. 对受影响模块运行相关回归，编译和打包，更新 README、提交本地 main 并更新 PR。

结果：7 个源文件 import 已按 isort 6.0.1 整理；CI 固定版本 Ruff、isort、codespell、Buildkite 静态检查和 wheel 内容检查通过。306 项相关回归、编译及打包通过；真实 GPU/vLLM、RDMA 与外部服务测试仍未验证。
