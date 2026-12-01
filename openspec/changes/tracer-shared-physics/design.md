# Design

## Context

本表基于 `origin/main` 的 `0e00a687db23ede56b8b0310630dad7a1bd3880a`，行号均指该版本。下文的 `t` 是从当前直线段起点到事件的距离，`leg_t` 记录上一次事件的位置。透明观察面可更新 `leg_t`，而 packet 的位置和传播状态仍在直线段起点。碰到实体时，传播从段起点计算，记录线段时才用 `t - leg_t`。

## Goals / Non-Goals

- 让直线段和各向同性折射界面各有一个纯计算实现，以现有精度、形状和计算时机支持全部适用调用点。
- 交点求解、孔径和部分光束判定、群延迟与记账策略、排程、晶体本征波和 GRIN 内部积分维持现有职责。追迹器文件拆分由 #93 处理。

## Decisions

### 调用点清单

| 调用点 | 当前计算 | 共用的计算 | 调用者保留的状态和决策 |
| --- | --- | --- | --- |
| [`_trace` 到物理面](../../../src/os_optics/optics/rays/tracer.py#L3006) | 以最终实体面为准，活行取各自行进距离和已求得的交点，其余行的距离置零。计算 Jones 衰减、主光线损失、位置、逐行 OPL/长度及主光线 Gaussian。 | 完整批量传播，接受既有交点。 | 决定活行，先读取 `_cursor` 和入射功率，推进群程/GDD，记一次体损、记录 segment/arrival、重置游标、处理交互预算和记录器。 |
| [`_trace` 的同位观测面](../../../src/os_optics/optics/rays/tracer.py#L3042) | 此时已经传播到物理面。仅在有效行计算有符号的 `hit.t - crossing_times`，临时换成观测面交点并修正 OPL、长度和群程。Jones 和 Gaussian 取已推进到物理面的值。 | 仅用共用的位置/OPL/长度算术。保留带 `where` 的减法以避开 `inf - inf`。 | 同位面顺序、临时活行和快照。继续追迹时恢复快照，终止时保留采样结果。已有体损事件仍归原先的推进路径。 |
| [`_obstruct`](../../../src/os_optics/optics/rays/tracer.py#L3760) | 中央遮挡时，存活的环带光线推进到穿过 chief 交点的横截面，chief 仍用实体交点的 `t0`。用 `o + t*d` 求目标位置，推进 OPL/长度、Jones 和 Gaussian。到面后再处理挡住的光。 | 完整批量传播，接受沿射线计算的终点及既有 chief 距离。 | 选择环带和退休行，记一次体损再处理遮挡转移，保留入射功率读取次序、投影阴影、Gaussian 有效性、segment、预算和账本。 |
| [`_sample` / `_restore`](../../../src/os_optics/optics/rays/tracer.py#L2422) ← [`_pending_crossings`](../../../src/os_optics/optics/rays/tracer.py#L2445)、[`_stops_beam`](../../../src/os_optics/optics/rays/tracer.py#L2492)、[`_observation_event`](../../../src/os_optics/optics/rays/tracer.py#L2505) | 各面从同一段起点临时采样，使用各行交点、OPL/长度、Jones、主光线 Gaussian 和群程。分别用于返回面、吸收面判定和独立观测。 | 现有批量传播的采样部分。对于 `_observation_event` 确认终止的分支，复用单独的主光线损失计算，输入仍是采样前的功率与原始 `hit.t[0]`。 | 管理活行、scope、taken shares 的快照，已有终止/恢复行为及记录器顺序。判定和透明采样本身不记体损。独立吸收面确实终止时按原位置记一次，返回面终止走其现有路径。 |
| [`_cursor`](../../../src/os_optics/optics/rays/tracer.py#L2389) ← `_trace`、`_obstruct`、`_pending_crossings`、`_observation_event` | 段起点到前一事件的 chief 位置、直接由入射功率算出的衰减功率、Gaussian 半径。 | 共用 chief 点、直接功率衰减、`propagate`。功率继续用 `power * exp_float(-a * t)`。 | 读起点快照，按现有遮挡/有效性规则选半径。 |
| [`_to_cursor`](../../../src/os_optics/optics/rays/tracer.py#L2401) ← `_trace` 预算用尽、离场、全部样本偏离，另有 [`_annulus_diverges`](../../../src/os_optics/optics/rays/tracer.py#L3214) | 在段间终止处，仅推进 chief 行。用标量衰减和损失计算，按原样使用 `pk.n`。 | chief 单行传播，复用 Jones 衰减、损失、位置/OPL/长度和 Gaussian。 | 保留 `t == 0.0` 的早退、其它行的原值、数组复制/赋值、群程、清零游标、体损账本及终止。 |
| [`_beside`](../../../src/os_optics/optics/rays/tracer.py#L3134)、[`_leg` / `_open_leg`](../../../src/os_optics/optics/rays/tracer.py#L2275)、[`_obstructs` / `_on_support`](../../../src/os_optics/optics/rays/tracer.py#L3670)、[`_support_share_beside`](../../../src/os_optics/optics/rays/tracer.py#L4385) | 旁掠 hit 只投影点、OPL、群程和 Gaussian，报告功率仍读 packet。其它位置计算相交边界、反推段起点或只传播 Gaussian 来积分 footprint。 | 旁掠 OPL 用同一加法；这些位置可直接使用已独立的 `gaussian.ops.propagate`。 | 交点与几何窗口、反推时的减法、面积积分和功率界留在原模型。无需构造整段传播结果。 |
| [`_relaunch_differential`](../../../src/os_optics/optics/rays/tracer.py#L4182) | 晋升参考线后重新构造 differential 行。以 chief 的 OPL/长度为基准，用 `hd.t - RELAUNCH_BACKOFF_MM` 修正，新行 Jones 继承 chief。 | 仅复用 OPL 和几何长度加法。 | 新光线/交点、基、Jacobian、`Hits` 原地更新与活行均属于重新发射。 |
| [`_gradient_leg`](../../../src/os_optics/optics/rays/tracer.py#L5186) | 由径向/轴向 profile 算出弯曲轨迹、长度积分、OPL、群延迟、偏振输运和 Gaussian；最后以积分长度算体损。 | 仅把已算出的弧长交给同一 Jones 衰减/损失算术。 | 曲线物理、逐行退出位置、端面求交、账本和 recorder。首尾端面的局部各向同性折射见下一行。 |
| [`_interact` → `_do_refract`](../../../src/os_optics/optics/rays/tracer.py#L3377) 及 [GRIN 端面 → `_interact`](../../../src/os_optics/optics/rays/tracer.py#L5306) | 介质查询、Snell/TIR、精确 AOI、裸 Fresnel、可用镀膜、Jones、透射/TIR 主路和三处反射候选（全包、chief 单行、延后为 probe 算全包）。GRIN 端面的折射率由 `_gradient_rays` 逐行求值。 | 根据已解析的标量/逐行折射率计算共同的界面响应；所有候选反射用同一方向与 Jones 变换。 | 侧别、材料/AOI 检查及顺序、chief TIR 与其它行一致性、镀膜保持/退休策略、twins 状态、群时延、Gaussian 曲率更新、child spawn/拒绝、probe 惰性、账本、末端条件和谱系。 |
| [`GhostTracer._do_refract`](../../../src/os_optics/results/ghost_trace.py#L334) | 在反射候选前算独立的 ghost 上界、按阶数可能打开 `trace_reflection`，再调用 `super()`，之后记 face 和传输补偿。 | 通过 `super()` 使用同一个实际界面响应。 | 证据界与 ghost 分支、floor/阶数。角区间的 `_rp_min/_over` 与无有效 Gaussian 时的 `_sampled` 用实数极值或样本统计估计整束光的系数，保留各自的折射角表达式和舍入顺序。 |
| [`PolarizationRouter._interact` 的 `refract`](../../../src/os_optics/optics/polarization/routing.py#L437) | 两行名义 Jones 基准也独立串联 Snell、Fresnel 下限、镀膜幅相、s/p 轴和出射 Jones；TIR 与指定反射路由使用 `reflect_dir`。 | 同一个界面响应，在路由选定的输出方向上应用到它的两行。 | 名义法线/标量折射率、晶体拒绝、原有 `acos_deg(cos_i)` 和系数取样策略、相位数据拒绝、只选定一路、peak 聚合与 `walk` 更新。 |
| [`_do_crystal_face`](../../../src/os_optics/optics/rays/tracer.py#L5679) 及晶体内直线段 | 晶体面先追波法线和切向波矢，分普通/非常波、处理倏逝波、走离、功率和重组偏振。晶体内段已按波型求好 `_ray_index`、Gaussian 及群参数，几何/衰减仍按现有直线段行进。 | 晶体面继续复用已有底层 `fresnel` 和 `coated_interface`。直线段计算可接收晶体给定的逐行相位指数，沿用 `_to_cursor` 的既有标量取值。 | 保留晶体面单独派发、模式与材料、偏振重组、各向异性 Gaussian 和群程策略。SHG 的两波/倍频传播及重叠积分维持在其非线性模型。 |

正常入口从 `validation/pipeline.py` 到 `Tracer.run → _trace`。未追光 probe、imaging/field 复追复用 `Tracer`，ghost 经上述 override，emitter/采样、scatter 及 field 采样复用 `SampleTracer` 的 `super()._interact`。这些入口都继承同一段传播和折射算术。镜、分束器、光栅、薄元件和场相位构造仍调用各自的既有物理。

### 同一段直线复用原始候选距离

一束光穿过三张透明观察面时，三次读数和一次离场检查原先各生成同一张 `3 × 105` 的距离表。`_trace` 在该段内保留平面、球面和普通曲面的原始距离。后续轮次用这些距离填充当轮工作表，继续按当前存活光线、已读面、器件归属和遮挡筛选，再用原有流程处理选中的事件。

透明观察步骤结束后，光线恢复段起点，方向保持原值，缓存继续有效。到实体面时清空缓存，下一段从新起点求交。自由曲面求解会更新收敛统计，仍逐轮求解。GRIN 内部的弯曲段沿用自身的求交。测试用三张透明观察面确认四个追迹步骤只批量求交一次，并覆盖斜面读数、预算耗尽、球面镜反射后重新求交和自由曲面统计。数值和 +2% 性能验收使用包含缓存和两套共用计算的同一候选版本。

### 直线段计算以数值量为输入

把只供追迹及其继承者使用的组合放在 `optics/rays/computation.py`。入口接收已求得的距离和目标点/起点方向、当前 OPL、几何长度、Jones 和 Gaussian，以及调用者解析的相位折射率和消光系数。返回计算后的量，按现有调用需要给出 chief 的损失。输入数组视为只读。调用者可用逐行入口、chief 标量入口或只读某个计算分量。分解为同一实现内的少量纯计算，让同位采样、只读查询和已算出 GRIN 弧长的路径用到必要的分量即可。

- 保留 `opl + index * dt`、`length + dt`、现成交点与 `o + t*d` 的来源、`propagate` 及各处 mask/Broadcast 的次序。保留 chief-only 的赋值和零长早退。零长批量行仍按原表达式计算，尤其是有符号零和命中点直接取值。
- Jones 走当前的 `exact_exp(-0.5 * a * t)` / `exp_float(-0.5 * a * t)` 路径。无损介质保留 `_trace` 的乘 1 行为以及采样和遮挡处跳过乘法的行为。账本使用 `power_in * -float(expm1(-a * t0))`。它是总消光损失，`_flow/_bulk_split` 再拆成吸收和散射。只读游标的功率从入射功率直接算，避免绕经 Jones 再平方这一会改变舍入的路径。
- `_extinction` 可能发出未知损失告警、先行入账并打开功率上界。保留现有调用位置和次数，特别是采样、游标和确定终止观察面之间的顺序。`_advance_group` 已有共用入口，仍由 caller 处理材料查询、群程/GDD、`segment_mm` 及采样恢复。计算模块无需认识 `_Packet`、`Hits`、材料库或 recorder。
- 批量输入为 `(N,3)` 位置/方向，`(N,2)` complex128 Jones，`(N,)` 距离/OPL/长度与 bool mask，折射率允许标量或 `(N,)`。主光线入口维持现有标量和 `(3,)`、`(2,)` 行切片。避免为标量及只读调用创建额外的包级数组，保持现有数组所有权和未选中行的行为。

### 各向同性界面由两处调用者共享

界面组合建议放在 `optics/polarization/interface.py`，因为全追迹和不依赖 packet 的名义路由都是消费者。用同一个有类型的纯实现分段供两者调用。先在共同的 Snell 几何阶段得到现有 `RefractionResult`，调用者进行自身的 AOI/范围检查。通过 AOI 检查后由共享代码求裸 Fresnel（含 `maximum(cos_i, tiny)`），再由调用者查询适用的镀膜及相位。共享响应取裸 Fresnel 与可选的已解析镀膜系数及 `PhaseValues`，计算实际幅相和 s/p 基，并用原有 `apply_interface` 输出所请求的出射状态。由接口响应保留裸功率系数和实际幅相供调用者取用。把 Snell、Fresnel、镀膜幅相和 Jones 的组合各放一处。通过纯阶段衔接，使 AOI 拒绝依然早于 Fresnel、镀膜不适用仍在原处返回，且无需回调有副作用的 policy。扩展相关类型标注以反映 `fresnel` 已支持的标量/逐行折射率。

反射计算保留一个可用于任意行切片的纯入口。追迹中的 chief 量维持原来的单行 `reflect_dir → apply_interface → power0_W * power2(j_ref0[0])`。预定追踪反射时仍取全包候选，未跟随时只有原 `_branch` 需要 pupil 行才展开全包。候选计算接收旧方向/Jones/基的值或引用，延后展开按原调用时点读取这份入射状态。TIR 主路继续取 Snell 的 `d_out`，名义路由的反射继续显式求 `reflect_dir`，保留各自方向路径和实际系数选择。Gaussian 曲面更新已经由 `apply_curved_or_flat_interface` 提供单一计算，其参数选择和提交留给追迹调用者。

### 验收与证据

#### 调用覆盖和单位测试

- 对照上表逐行核销。先记录 base 上的公式位置，head 用下列搜索再加 reviewer 的调用图/集成测试确认。预期剩余候选是纯实现、现有底层 primitive，以及表中已列的晶体、SHG、独立元件/上界和几何采样用途。主路、采样、收尾和阻挡推进全部进入共用算术。追迹与名义路由都通过共享界面，`_do_refract` 内三处反射共用候选计算。
- 纯函数测试以精确 bits、形状、dtype 和输入未改动为判据。段传播覆盖 chief-only、`N=1` 和多行、非连续切片、掩掉的无限距离、标量及逐行索引、正/负零和零长、有效/失效 Gaussian。含吸收的案例比较弱吸收（保留 `expm1` 的精度）、强吸收、无吸收，以及从不同距离采样仍只在有效位置消光。输入读保护或调用前后比较应能检出原地写入。
- 界面覆盖 `(N,3)/(N,2)/(N,)`、标量/逐行 `n1/n2`、法向入射的 s 轴退化、裸/镀膜复幅相、主路及候选。用可表示的 `critical_margin == 0` 和两侧最近的可判定样本（例如 `n1=1.25, n2=1, cos_i=0.6` 及 `cos_i` 的两个 `nextafter` 邻点）覆盖 `k < 0` 的严格判定，断言临界点仍取传输分支，TIR 的复 Fresnel 相位和 T=0，chief/边缘行混合 TIR 依然由追迹 caller 筛选。加一个既有 TIR warning margin 的端到端断言。
- 用已有案例或填补其确切缺口，覆盖穿过多个透明面再到实体面、吸收观察面终止只记一次、同位面及反向返回、预算和离场游标、中心遮挡、GRIN 端面/体内、双折射、镀膜保持/拒绝、追踪和未追踪反射。集成级别可用 spy 确认共享计算确实被正常入口调用，并断言 `_branch` 没有预求未使用的 pupil 行。

```sh
git grep -n -E 'exact_exp\(-0\.5|exp_float\(-0\.5|expm1\(-|pk\.(opl|length).*\+|(^|[^[:alnum:]_])(propagate|refract|fresnel|coated_interface|apply_interface|reflect_dir)\(' -- \
  src/os_optics/optics/rays src/os_optics/optics/polarization src/os_optics/results/ghost_trace.py
git grep -n -E '(^|[^[:alnum:]_])(_trace|_sample|_restore|_to_cursor|_do_refract|_gradient_leg|_do_crystal_face)\(' -- src
```

#### 数值、契约与完整运行

1. 在 base/head 各用同一 CPython 3.14、同一锁定依赖和仓库固定 catalog 运行下列检查。先运行 base 以辨认已有误差或原有失败。保留 `tests/fixtures/requests`、`tests/fixtures/snapshots`、`tests/fixtures/contract_freeze.json` 的提交内容。沿用 `test_fixtures_cli_freeze.py` 的精确 snapshot 和 schema 检查，以及已有 Python 3.11/BLAS 容差路径的原有边界。跨提交对本次两套物理的全精度输出用 exact bytes/bits 检查。保持表达式结合顺序、乘除类型与 dtype、mask/broadcast、切片范围、临界比较、现有精确数学及事件/字典/分支顺序。禁止以公式化简、提前求候选或刷新 fixtures 消掉差异。
2. 在每个提交上以现有 `test_local_evaluation_session.py`、`test_local_run_artifacts.py`、`test_evaluation_scope.py`、`test_evaluation_outcome_agreement.py` 和 `test_review_regressions.py` 检查完整运行、readings 保留量和单一提交内逐文件字节一致性。跨提交另外用相同输入和配置保存 `run_optical_project` 或 `outputs=("complete",)` 的 `run_artifact_files`，覆盖回归 fixtures 以及上表中的物理路径。对比文件清单、科学 payload 的规范化 JSON 字节以及原样可比较的二进制/文件字节，包含 OPL、长度、Jones、Gaussian、功率分类、到达/路径顺序、issues 与终止原因。分别用各自引擎验证原始 run manifest 的文件摘要。跨提交的比较投影只去掉明确的生产者/环境字段，以及由这些字段变化可重算证明的文件清单摘要和长度。保留并对比其它字段、科学哈希及 trace 文件摘要。
3. `trace_hash` 是 `validation/pipeline.py` 对已量化 trace events 的内容哈希（无记录时为 `None`），`result_hash` 绑定量化的科学结果。要求存在的哈希逐值相同，同时检验全精度产物，避免量化掩盖末位差异。`engine_build_id` 是包内 `.py` 的路径和源字节计算出的身份。base/head 应各自报告真实且不同的 ID，跨提交比较仅在已知身份字段及其传递摘要上放行。例如 `simulation_result.json` 的 `manifest.engine_build_id`、`local_validation.json` 的 `runtime.engine_build_id`、运行目录 `manifest.json` 的 `engine_run.engine_build_id`。现有 fixture 投影用 `tests/identity_mask.py`。
4. `pytest -m pyodide` 在 base 与 head 分别用同源 wheel 和锁定 Node/Pyodide 跑真实 parity。每个提交内 CPython 与 Pyodide 的 build ID 必须相同。现有通用 fixtures 有声明的容差，JSON API parity 有针对全精度正文/科学哈希的精确路径。以此精确路径对本次改动涉及的代表性场景（吸收、临界/TIR、采样、反射）保存 CPython 和 Pyodide 的逐位记录，验证同提交跨 runtime、同 runtime 跨提交。若现有用例缺一个组合，将该输入接进现有 parity harness，独立比较其实际测到的原始量。沿用既有的 runtime_kind、manifest.runtime 等限定例外，不为本重构增加容差。

在 base/head 的独立 checkout 各运行一遍：

```sh
uv sync --locked --python 3.14 --extra test
uv pip install --require-hashes -r scripts/build-requirements.txt
uv run --no-sync python tests/catalog_store_helpers.py
uv run --no-sync pytest -m 'not pyodide and not install'
uv run --no-sync pytest -m install
(cd tests/pyodide && npm ci)
uv run --no-sync pytest -m pyodide
```

#### 性能验收

#64 的 [实现 PR](https://github.com/JunLin615/os-optics/pull/138) 在审阅基线时尚未并入 main。使用该 PR 的固定 harness commit `6cbfd380ce2e81d3cfec19edc27eca90d55c6566` 与相同 fixture bytes，对两端独立安装的 wheel 测量。脚本 3 个 fresh-process 对交替按 base/head、head/base、base/head 执行，比较每对的重复样本中位数。使用同一台空闲机器、同一 CPython 可执行文件和同一份依赖锁。harness 固定数值库线程为 1，并检查环境、输入 SHA、配置、实际预算、终止/结果状态、安装标识。若状态为 `PARTIAL`，只有 base/head 的完整执行签名一致时才可比较。

报告同时有 Markdown 与 JSON。`pairs` 记录执行顺序、两端环境和安装标识、每个 fixture/scope 的原始秒数、phase 与执行签名。`rows[]` 记录 `fixture`、`scope`、`gated` 和 `pairs[].{number,base_s,head_s,ratio,phases}`，顶层还有 `fixture_sha256`、`errors`、`status` 和 `threshold_ratio`。#64 的内置退出码 0/1/2 分别表示通过、触发 +10% gate、比较无效。定时 main JSON 的 `commit_sha`、`input_sha256` 等可用于追溯历史，`--exercise-stops` 在单版本报告输出 `stops.phases[].latency_ms` 等信息，均独立于 #62 成对判定。`run_optical_project` 行和 phase delta 用于定位。

#62 使用相同的三对测量判定方式，阈值改为每个 fixture、每个 scope 单独比较。四个 fixture 共八道 gate。每一行三对中若至少两对满足 `head_s / base_s > 1.02` 即失败。等于 1.02 通过。用 JSON 未舍入的 `ratio`，两个 scope 不互相抵消。任一比较错误或缺行缺对时，本轮数据无效。PR #138 的示例 A/A 在短 fixture 上已经有较大摆动，建议正式对照前用相同设置做一次 base/base 噪声检查。如果 A/A 也频繁触发 +2% gate，先换稳定的运行条件或在看 head 前固定更高的 repeats，保留所有报告。

实现提交后在干净的 #62 checkout 运行。默认取与最新 `origin/main` 的共同祖先，复跑既定证据时用记录的 `base_sha`、`head_sha`。命令本身只需要 #64 的 harness 和 fixture，base/head wheel 分别从各自的 Git 树构建。

```sh
set -eu
git fetch origin main
head_sha=$(git rev-parse HEAD)
base_sha=$(git merge-base "$head_sha" origin/main)
harness_sha=6cbfd380ce2e81d3cfec19edc27eca90d55c6566
if ! git cat-file -e "$harness_sha^{commit}"; then
    git fetch origin refs/pull/138/head
fi
bench_dir=$(mktemp -d)
bench_python=$(command -v python3.14)
mkdir "$bench_dir/harness"
git archive "$harness_sha" benchmarks | tar -xf - -C "$bench_dir/harness"
printf 'base=%s\nhead=%s\nharness=%s\n' "$base_sha" "$head_sha" "$harness_sha" > "$bench_dir/revisions.txt"

for side in base head; do
    sha=$base_sha
    if [ "$side" = head ]; then sha=$head_sha; fi
    mkdir "$bench_dir/$side-src"
    git archive "$sha" | tar -xf - -C "$bench_dir/$side-src"
    uv build --wheel "$bench_dir/$side-src" --out-dir "$bench_dir/$side-wheel"
    UV_PROJECT_ENVIRONMENT="$bench_dir/$side" uv sync --locked --no-install-project --python "$bench_python"
    uv pip install --python "$bench_dir/$side/bin/python" --no-deps "$bench_dir/$side-wheel/"*.whl
    uv pip check --python "$bench_dir/$side/bin/python"
done

printf 'Reports in %s\n' "$bench_dir"
comparison_status=0
"$bench_dir/head/bin/python" "$bench_dir/harness/benchmarks/bench_evaluation.py" \
    --compare "$bench_dir/base/bin/python" --repeats 5 \
    --fixtures double_gauss,double_gauss_field,branching,emitter \
    --json "$bench_dir/comparison.json" --markdown "$bench_dir/comparison.md" || comparison_status=$?
case "$comparison_status" in 0|1) ;; *) exit "$comparison_status" ;; esac

"$bench_python" - "$bench_dir/comparison.json" <<'PY'
import json
import math
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
fixtures = {"double_gauss", "double_gauss_field", "branching", "emitter"}
expected = {(fixture, scope) for fixture in fixtures for scope in ("complete", "readings")}
rows = [row for row in report["rows"] if row["scope"] in ("complete", "readings")]
if (report["mode"] != "compare" or report["status"] not in {"pass", "regression"}
        or report["errors"] or set(report["fixture_sha256"]) != fixtures
        or len(rows) != len(expected) or {(r["fixture"], r["scope"]) for r in rows} != expected):
    sys.exit("Invalid #62 comparison report")

failed = []
for row in rows:
    pairs = row["pairs"]
    ratios = [pair["ratio"] for pair in pairs]
    if (not row["gated"] or [pair["number"] for pair in pairs] != [1, 2, 3]
            or any(not math.isfinite(ratio) or ratio <= 0 for ratio in ratios)):
        sys.exit(f"Incomplete #62 comparison row: {row['fixture']}/{row['scope']}")
    label = f"{row['fixture']}/{row['scope']}"
    over = sum(ratio > 1.02 for ratio in ratios)
    print(f"{label}: {', '.join(f'{ratio:.6f}' for ratio in ratios)} ({over}/3 over +2%)")
    if over >= 2:
        failed.append(label)
if failed:
    sys.exit("Issue #62 regression: " + ", ".join(failed))
PY
```

## Risks / Trade-offs

- **采样跨面被算两次损失** → 以单条直线段的起点和原有提交/恢复时点为准，检查功率流条目、事件和观测面后的值。
- **精度变化被量化摘要吞掉** → 核对完整科学文件和位级单测，再核对内容哈希。恢复原算术次序即可定位第一处差异。
- **热循环多算、多分配** → 保留标量、无吸收和惰性反射路径，用报告的 raw samples、beam trace/secondary rays phase delta 定位 +2% 超标。
- **版本身份变化造成整目录 diff** → 两边分别验证原始产物的完整性，并在跨提交比较中限定允许变动的元数据及可追溯的派生字段。

## Migration Plan

同一提交迁移全部适用调用点并加精确回归。无数据迁移，回滚以整笔重构 revert 为单位。
