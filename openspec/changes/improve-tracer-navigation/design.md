# Design

## Context

基线取上游 `main` 的 `0dd897b`。在这个版本，`tracer.py` 有 7,558 行，`Tracer` 定义了 187 个方法。下表里的符号和场景是后续比较的起点。[提案](proposal.md) · [基线源码](https://github.com/JunLin615/os-optics/blob/0dd897b/src/os_optics/optics/rays/tracer.py)

| 给新会话的问题 | 当前从测试走到实现的路径 | 改造后希望看到的路径 |
| --- | --- | --- |
| 入射功率 2 mW，效率表只给出非偏振平均效率 20%，为什么零级衍射只报告 0.8 mW 的上界？ | `test_an_unpolarized_table_bounds_a_polarized_beam_without_giving_its_power` → `Tracer._grating_shares` 计算 `min(1, 2 × 0.2)` → `_GratingShares.of` 取该级份额 → `_record_orders` 写出功率状态和上界。[光栅测试](../../../tests/test_diffraction_grating.py) | 同一测试 → 拟新增的 `rays/grating_orders.py`。在这里能看到效率表解释、份额和输出字段。追查分支何时入队时再进入 `Tracer`。 |
| GRIN 光线走到弯曲的出口后，谁决定到达位置，谁调用端面交互？ | `test_a_beam_through_an_axial_rod_with_curved_faces_follows_the_ray_equation` → `Tracer._gradient_leg` → `gradient.to_face` 求端点 → `_gradient_leg` 记录到达事件并调用 `self._interact`。[出口测试](../../../tests/test_gradient_index_axial_faces.py) · [端面交互](https://github.com/JunLin615/os-optics/blob/0dd897b/src/os_optics/optics/rays/tracer.py#L5303-L5326) | 这个任务沿用 GRIN 专题测试和入口。评审者列出两项任务各自要编辑的文件，以及何种改动才需要协调共享状态。 |

## Goals / Non-Goals

光栅功率规则应有可从测试找到的单一实现，给新会话一个测试、一个入口和对所读写状态的说明即可接手。`Tracer` 负责光包、事件、队列和功率账本，`surfaces/grating.py` 负责衍射几何，`rays/gradient.py` 负责 GRIN 传播数学。对这些边界的调整以两个实际问题的阅读路径和修改范围验收。[光栅几何](../../../src/os_optics/optics/surfaces/grating.py) · [GRIN 数学](../../../src/os_optics/optics/rays/gradient.py)

## Decisions

1. **把共享区间计算放到两方都能导入的底层模块。** 拟使用 `rays/share_bounds.py`，由 `tracer.py` 和 `lower_share.py` 直接导入。一起移动 `_box_terms`、`_linear_ranges_of`、`_radius_ranges`、`_sag_ranges_between` 和后者在自由曲面路径调用的标量版本 `_sag_range_between`。保留现有数值表达式、数组形状和标量调用点。只把函数内的导入提到文件顶部会让两个模块在加载期间相互依赖。[现有反向导入](../../../src/os_optics/optics/rays/lower_share.py) · [标量与批量计算](https://github.com/JunLin615/os-optics/blob/0dd897b/src/os_optics/optics/rays/tracer.py#L654-L752)
2. **按光栅的功率决策划分接口。** `rays/grating_orders.py` 接收已有的响应、功率与偏振信息，拥有 `_OrderShare`、`_GratingShares`、效率表到份额的规则，以及各级次结果中功率值、上界和状态的组装。创建子光包和报告结果共用同一份额。`Tracer._do_diffraction_grating` 调用规则，并在原有时点发出诊断、创建和排队子光包、更新功率账、按现有顺序记录结果。把整个 `Tracer` 传入一个新模块会让两边都能修改相同的队列和账本，评审时仍需同时阅读两边。[既有光栅交互](https://github.com/JunLin615/os-optics/blob/0dd897b/src/os_optics/optics/rays/tracer.py#L6804-L6905)
3. **保留实例分派作为共享入口。** 主路径 `run → _drain → _trace → _interact` 继续使用实例方法。`SampleTracer._geometry_orders()` 决定采样追迹是否报告级次，`GhostTracer._do_refract()` 处理鬼像折射。实施时同时核对 `trace_probes` 的调用方。GRIN 作为阅读与并行编辑的对照，端面处理或传播算法的改动需由具体的验收缺口支持。[采样追迹](../../../src/os_optics/optics/rays/sampled.py) · [鬼像追迹](../../../src/os_optics/results/ghost_trace.py) · [探测调用方](../../../src/os_optics/validation/untraced.py)

## Risks / Trade-offs

- **结果相同但重复记账。** 对照缺少效率的现有用例，验证每级功率为未知且带上界，父光束只记一次 `UNMODELLED_RESPONSE`。用冻结快照和受影响的 CPython/Pyodide 用例核对路径及事件顺序、功率账本、科学输出和 `trace_hash`。`engine_build_id` 源自打包源码，跨提交对照沿用仓库已有的身份字段处理。[快照比较](../../../tests/test_fixtures_cli_freeze.py) · [跨运行时用例](../../../tests/test_packaging_and_pyodide.py)
- **移动实现后，检查仍指向旧文件。** 将新数值模块纳入现有确定性算术检查。检查 `power_scope` 赋值审计的扫描范围和 `test_tracer_batch_shares.py` 实际拦截的两个函数，若调用点迁移，一起更新审计或插桩位置。通过真实追迹和固定数值断言验证覆盖。[算术检查](../../../tests/test_runtime_identical_arithmetic.py) · [范围审计](../../../tests/test_containment_register.py) · [调用插桩](../../../tests/test_tracer_batch_shares.py)
- **与 #157 重叠。** 该 PR 在基线上改到了 `_trace` 和 `_gradient_leg`。实现按最新 `main` 核对这两处及子类分派，若 #157 先合并，在同一分支重新对照新基线并复跑。光栅功率规则与区间函数可分别评审。[PR #157](https://github.com/JunLin615/os-optics/pull/157)

## Migration Plan

在同一 PR 中先评审本规划，再按“共享区间计算”“光栅级次功率”组织实现提交，各自带相关测试。同步更新 `docs/engine/DEVELOPMENT.md` 里的两个入口。若 #156 已合入，直接维护已有导航。实现 PR 记录前后阅读路径、可独立编辑的文件和验证结果。若某次移动导致数值或分派差异，可按提交回退该部分并重复对应检查。[开发指南](../../../docs/engine/DEVELOPMENT.md) · [PR #156](https://github.com/JunLin615/os-optics/pull/156)
