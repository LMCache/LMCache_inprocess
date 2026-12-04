# vLLM 逐层读取身份交接计划

1. 逐层非 blending 调用传递请求 ID、配置和非零查询代次，使其与预取租约一致；保持零代次兼容。
2. 通过真实适配器 start_load_kv 调用真实引擎，使用预置的带代次逐层预取结果，验证逐层数据复制、查询代次隔离和完成清理；覆盖零/非零代次。
3. 更新 README 和审查表，运行适配器、逐层及资源回归、pre-commit、编译、构建、包校验和 smoke；核对计划后提交推送。真实 vLLM/GPU 未验证。

## 核对结果

- 非 blending 逐层适配器现传递 req_id、request_configs 和非零 lookup_epoch；使用真实适配器入口和引擎的零/非零代次测试验证数据与引用清理。
- 适配器、逐层和 P2P 资源回归 381 项通过、4 项跳过；pre-commit、compileall、构建、twine 和安装后 smoke 6 项通过。真实 vLLM/GPU 尚未验证。
