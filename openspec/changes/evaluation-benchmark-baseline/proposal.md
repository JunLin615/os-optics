# Engine 评估 benchmark 对照、停止延迟与定时基线

## Why

Engine 已能拆出评估各阶段的耗时，但性能 PR 还需要手工对齐两份报告，取消测试也只校验行为。#64 要把版本对照、停止延迟和可追溯的 main 测速报告纳入同一个 benchmark。

## What Changes

- `--compare BASE_PYTHON` 让两个已安装的 Engine 版本在同机新进程中交错执行相同工作负载。表格和 JSON 报告给出各对的当前版／基线耗时比、受检标记和阶段差异。每个样例的 `complete` 和 `readings` 分别判定，任一项在三对中至少两对超过 +10% 即返回非零。
- `--exercise-stops` 在完整的本地 JSON API 评估中逐阶段请求停止，报告从请求到 API 返回 `RUN_STOPPED` 的延迟，以及请求阶段、实际接收停止的阶段和触发位置。
- 所有 PR 的 CI 在合并前运行轻量对照，在现有必过的 candidate job 中展示耗时变化和阶段差异。对照超线或无效时该 job 失败。
- GitHub Actions 定时运行完整测速并按实际 checkout 的 main 提交 SHA 保存 JSON。合并后的首个成功定时运行交付首份基线。后续报告可按 SHA 下载。

## Capabilities

### New Capabilities

- `engine-evaluation-benchmark` 覆盖可复现的版本对照、完整评估停止延迟和 main 的定时报告。

### Modified Capabilities

无。

## Impact

- 预计涉及 `benchmarks/bench_evaluation.py`、benchmarks 样例、`tests/test_bench_evaluation.py`、现有 CI 的 candidate job、一个独立的定时 workflow 和开发文档。停止测速复用现有监控和 JSON API。
- 候选循环继续测 Engine 单进程吞吐。候选批次并行调度归 os-optics-kit。#62 可复用对照数据，按该 issue 的 +2% 门槛独立验收。#61、#62、#93 的实现留给各自的变更。
- 以 GitHub `main` 的 `0e00a687db23ede56b8b0310630dad7a1bd3880a` 为现状依据。设计记录现有能力与缺口，规格给出验收场景。

[GitHub #64](https://github.com/JunLin615/os-optics/issues/64) · [GitHub #62](https://github.com/JunLin615/os-optics/issues/62)
