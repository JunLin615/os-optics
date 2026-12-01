# Proposal

## Why

追迹器在推进、采样和路径收尾时分别计算直线段传播。折射追迹与名义偏振路由也各自组装 Snell、Fresnel、镀膜和 Jones 运算。#62 将这两套物理各收敛到一个有类型、无副作用、可单测的实现，让逐位一致性与性能都可验证。

## What Changes

- 统一直线段的位置、光程、几何长度、Gaussian 状态、Jones 衰减和主光线损失计算。由调用者决定何时临时采用并恢复结果、何时真正推进、何时记账。
- 统一各向同性折射面的 Snell/TIR、裸 Fresnel、镀膜幅相、Jones 与候选反射。材料和镀膜适用范围检查、事件、分支预算及调度仍由现有调用者负责。
- 在同一段直线上复用透明观察步骤之间的原始候选距离。每轮仍按当前状态筛选候选并记录读数，到实体面时结束这段缓存。
- 固定已有浮点表达式和调用行为，以现有科学结果、完整运行产物、契约冻结和 CPython/Pyodide parity 回归，并用 #64 的成对 benchmark 对每个 fixture 的 `complete` 与 `readings` 应用 #62 的 +2% 上限。

## Capabilities

### New Capabilities

无。

### Modified Capabilities

无。采用内部重构的 `skip_specs: true`，验收契约见 [设计](design.md) 和 [任务](tasks.md)。

## Impact

涉及 `optics/rays/tracer.py`、名义偏振路由 `optics/polarization/routing.py`、两处私有计算边界及针对性测试。晶体本征波/走离、GRIN 介质内部积分与 #93 的追迹器文件拆分各自保留独立边界。公开 API、引擎输出契约和数值模型沿用现行定义。

代码基线为 `origin/main` 的 `0e00a687db23ede56b8b0310630dad7a1bd3880a`。性能验收使用已提交的 #64 harness `6cbfd380ce2e81d3cfec19edc27eca90d55c6566`，该实现位于待合并的 PR #138。

来源 [Issue #62](https://github.com/JunLin615/os-optics/issues/62) · [Issue #64](https://github.com/JunLin615/os-optics/issues/64) · [PR #138](https://github.com/JunLin615/os-optics/pull/138) · [Issue #93](https://github.com/JunLin615/os-optics/issues/93)
