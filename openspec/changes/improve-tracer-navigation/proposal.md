# Proposal

## Why

在 `os-optics/main` 的 `0dd897b` 上，解释一个衍射级次为什么只有功率上界，需要在 `tracer.py` 的份额定义、效率表解释和结果记录三处跳转。另一个常见入口 `lower_share._meeting_share` 要在运行时从调用它的 `tracer` 反向导入数值计算。两处都增加了从真实测试找到规则的成本。[Issue #93](https://github.com/JunLin615/os-optics/issues/93)

## What Changes

- 在一个 PR 中交付两项可分别评审的改动。先让 `tracer` 和 `lower_share` 直接使用同一份区间计算，再把光栅级次功率的判定和结果组装放到同一个模块。
- 用两个已有用例验收阅读与编辑路径。一个解释非偏振效率表给出的功率上界，另一个定位渐变折射率（GRIN）介质中光线与曲面出口的交互。记录各自的测试入口、实现位置和两者共享的追迹状态。
- 在同一 PR 中更新引擎开发指南，并对照基线核验子类分派、事件顺序、功率账本、科学结果及 `trace_hash`。

## Capabilities

本次调整属于引擎内部重构。OpenSpec 元数据使用 `skip_specs: true`，以既有科学行为和对外接口作为验收基线。

## Impact

改动集中在 `src/os_optics/optics/rays/`、覆盖这些调用路径的测试和引擎开发指南。光栅方程已有独立实现，GRIN 提供对照任务。#156 跟踪仓库级开发导览，#157 正在修改追迹循环和 GRIN 端面交互附近的代码。实施时按当时的 `main` 核对重叠位置。[开发指南](../../../docs/engine/DEVELOPMENT.md) · [PR #156](https://github.com/JunLin615/os-optics/pull/156) · [PR #157](https://github.com/JunLin615/os-optics/pull/157)
