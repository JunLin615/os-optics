## Why

在 `70217e0`，`Tracer` 的 186 个方法和多种数据类型集中在 7,414 行的文件里。修改一个光栅级次的功率报告或一个 GRIN 传播步骤，都要在同一文件里追查计算、分支和记录顺序。

## What Changes

按传播、足迹、观测和光学交互的物理职责拆分实现。保留负责推进光包、调度和功率流的追迹入口，以及探针、采样、鬼像和成像追迹使用的扩展点。开发指南将每个入口连接到对应的物理模型和回归测试。

## Capabilities

本次采用内部重构的 `skip_specs: true`。公开 Python API、输出契约、数值规则与事件顺序沿用当前定义。

## Impact

与引擎开发导航和增量 Ruff 一起交付到 [PR #156](https://github.com/JunLin615/os-optics/pull/156)。本次延续 [#93](https://github.com/JunLin615/os-optics/issues/93) 已落地的共享区间与光栅响应规则。验收基线已包含 [#157](https://github.com/JunLin615/os-optics/pull/157)。
