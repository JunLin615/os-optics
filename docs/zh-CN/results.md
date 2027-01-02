# 结果、可视化与导出

[用户指南](README.md) · [English](../en/results.md) · 简体中文

每次运行都会生成完整的设计与仿真记录。结果 API 直接读取该记录，查看或导出数据时无需重新仿真。

有关红外通光预算的依据、变化范围和目标判定，见[红外材料通光预算](catalog.md#红外材料通光预算)。

## 阅读运行目录

`project run --out-dir RUN` 完成后会替换该目录中的上一次运行。若要保留两次运行，请指定新目录。
若另一次运行正在写入该目录，命令会以退出码 64 结束。请等写入完成后再试。
旧运行的文件可以通过一致性校验（`CONSISTENT`），同时在当前引擎下标为历史结果（`HISTORICAL`）。
运行中断后，可用 `project verify RUN` 检查保存的文件，用 `results freshness RUN --project P` 与项目比对。
详见[运行目录参考](../engine/RESULTS_AND_EXPORT.md#run-directory-replacement-and-recovery)。

| 文件 | 内容 |
| --- | --- |
| `manifest.json` | 整体状态、目标结果、标识和文件哈希 |
| `project.json` | 本次运行的光学项目 |
| `engine_request.json` | 传入物理引擎的输入 |
| `simulation_result.json` | 目标数值、光束、观测结果、路径、功率收支和问题记录 |
| `ray_data.json` | 主光线与瞳面采样光线的追迹数据，包括表面交点和光程 |
| `local_validation.json` | 本地验证记录，关联项目、目录、引擎和结果标识 |
| `optical_scene.json` | 结构化光学场景 |
| `optical_scene.glb` | glTF 二进制格式的三维场景 |

对项目声明的 `COMPOUND`，两个场景文件都保留每个阵列单元的独立位姿和成员编号。
每个组合件最多声明 64 项成员，单个阵列最多 256 格，全部展开后每个组合件最多 512 个实体。
若某个组合件展开后超过 64 个实体，请使用支持展开阵列场景的引擎和配套查看器。旧版读取器可能拒绝该场景。

```bash
os-optics results describe run
os-optics results monitor run output
os-optics project verify run
```

`output` 是扩束示例中的观测平面标识。自己的项目可以通过 `results describe` 查看可用观测平面。

运行摘要和 `manifest.json` 的 `element_models` 列出各元件的光学模型。无论空间光调制器（`MODULATOR`）采用目录模型还是
项目中声明的模型，其 `fidelity` 均为 `IDEAL_THIN_ELEMENT`（理想薄元件）。

分析微镜阵列时，可查看 `results modulator` 输出的 `arrays.summary.validity.micromirror_interception`。
它列出同时照亮开、关两种状态的光束。模型按器件平面上的照明分配入射功率。
在 [24° 入射的条纹示例](../engine/PHYSICS_SCOPE.md#p10n-modulator-field-focal-pattern-directions-and-orders-of-a-pixelated-modulator) 中，
改按倾斜镜面的投影面积分配后，两个强衍射级次的功率分别增加和减少约 9.5%。即使级次功率标为 `KNOWN`，也依赖这项模型假设。

每个像素在其有效孔径上对入射光束积分，因此在较窄或带曲率的光束下，像素包络零点附近的弱衍射级次更接近精确值。
曲率很强的光束（相位在一个像素上的变化超过约 0.7 rad）达不到所述容差。此时
`arrays.summary.validity.aperture_moments_unresolved` 列出该光束及其被略去的功率份额，检查项
`aperture_moment_omitted_share` 不通过，`aperture_moment_error` 给出略去这些矩所致的绝对误差上限，
以入射功率的份额表示（`aperture_moment_error_basis` = `ABSOLUTE_INCIDENT_POWER_SHARE`）。即使上限低于 0.01，
弱衍射级次的误差仍可能超过该级次的全部功率，即使其状态为 `KNOWN`。上限超过 0.01 时，
除入射功率外的所有数值均为 `OUT_OF_MODEL_SCOPE` 估计值（`MODULATOR_APERTURE_MOMENTS_UNRESOLVED`）。

对于 LCOS，`arrays.summary.reflection_matrix` 表示各驱动级使用完整的偏振响应矩阵，
`arrays.summary.subpixel_field` 记录像素内的场采样。使用任何调制器的功率结果前，请检查
`arrays.summary.validity.normalization_unresolved`。若出现 `QUADRATURE_NOT_CONVERGED`，
说明该光场能够传播的光太少，其功率标度无法确定到 1% 以内。若出现 `OUTPUT_POWER_OUTSIDE_BUDGET`，
说明积分功率为负，或比器件送出的功率高出 0.2% 以上。受影响的结果只能作为估算值。
详见[调制器输出参考](../engine/RESULTS_AND_EXPORT.md#modulator-field)。

## 理解结果

当某个科学量超出元件模型声明的波长、角度或光束范围时，依赖它的目标判定为 `INDETERMINATE`，
并在 `applicability_issue_codes` 中给出适用范围问题代码。该科学量仍保留数值、单位和上下界：
数值可读，但判定明确表示它不能说明声明范围外的结果有效。需要 `MET` 或 `UNMET` 判定时，
请将计算保持在适用范围内；os-optics-kit 中的
[超表面案例](https://github.com/JunLin615/os-optics-kit/tree/main/cases/interop-metasurface)演示了这一适用范围。

只给出单一设计角度或设计波长的膜层，在光线超出容差使用时仍沿用其公布数值。依赖它的数值会在
`value_basis.assumed` 中另外列出 `HELD_AT_NEAREST_STATED_POINT`，并给出读取数值时所用的公布角度或波长。
落在同一膜层两个单一波长之间的光采用插值，而非保持值，只带有范围检查；多个波长的光束照到同一膜层时，
每个数值只为其所读取、且采用保持值的那部分光列出保持值。干涉膜（二向色、带通、边通或陷波）超出角度容差时，
以及滤光片，都不列出保持值，因为其公布数值不能描述偏离该设计点的光；依赖它们的数值只带有范围检查。

```bash
os-optics results targets run
os-optics results freshness run --project project.json
```

对于 Project 警告，可从 `details` 读取输入值和模型限制。`results targets` 按来源、代码和位置归并超出模型范围的问题。
运行 `os-optics results describe run` 可逐条查看引擎问题的 `numerical_context` 和 `affected_targets`。
焦场分析被拒绝时，`error.context` 可列出受影响的光束路径和可用的替代叠加方式。

分别读取以下信息：

| 维度 | 查看内容 | 含义 |
| --- | --- | --- |
| 计算执行 | `outcome.execution` 中的完成情况、终止原因和预算 | 请求的计算是否完成，哪些限额已用尽 |
| 科学量 | 指标的数值、单位、有效性、上下界及适用性问题 | 可用点值、区间、不可用的量或超出模型范围的量 |
| 客户要求 | 各目标的 `assessment` 与 `outcome.requirements` | `MET`、`UNMET`、`INDETERMINATE` 或 `NOT_APPLICABLE`；未配置目标表示未评估要求 |
| 结果时效 | `CURRENT`、`HISTORICAL` 或 `UNDETERMINED` 及原因代码 | 保存的运行是否对应给定 Project |
| 商业结果 | 配置或订单命令的响应 | 在该操作条件下哪些内容可以采购或下单 |

运行摘要和 `manifest.json` 中的 `status_note` 说明了整体诊断的严重程度。例如，一个目标未通过、另一个目标通过时，
运行的 `status` 可以是 `FAIL`，同时有目标显示 `PASS`。要判断各项目标是否达标，请查看运行摘要中的
`targets[].assessment`。在已保存的运行中，可查看 `local_validation.json` 中的 `simulation.target_outcomes[].assessment`。

一个汇总 `PASS` 不能同时回答这五个问题。计算完成时，可选目标可能未满足，但仍有可用的科学量。
应读取所用科学量或目标的适用性：无关的模型范围问题不会使所有结果失效。
有界量应保留为区间；如果区间无法确定比较结果，目标应保留为无法判定。

物理参数或计算预算修改会报告 `PHYSICS_CHANGED`，仅修改目标会报告 `TARGETS_CHANGED`。
保留原始运行及其哈希。修改目标不会把旧判定变成新判定。较早引擎版本生成且输入不同的运行报告为
`HISTORICAL`，原因为 `ENGINE_CHANGED`。只要 Project 与转换后的引擎输入一致，
其他引擎构建生成的运行仍可能为 `CURRENT`；复现时还应查看 `engine_build_matches`。
详见 os-optics-kit 中的[比较工作流程](https://github.com/JunLin615/os-optics-kit/blob/main/docs/workflow-recipes.md#compare-and-freshness)。

`project verify` 检查记录中的文件哈希及一致性，不会与独立光学解或实验进行比较。
完整案例中的解析参考提供单独的校验，并注明适用假设。

## 小探测器上或光阑后的功率

在焦点附近，先看探测器或光阑能接收光斑的多大一部分。光线展宽低于阈值时，接收功率、
功率区间和 `power_W` 目标判定都采用近轴高斯模型。即使运行状态是 `PASS`，区间也可能未涵盖
像差的影响。在一个 1 mW 的单透镜算例中，引擎给出半径 12 µm 的探测器接收 0.9070 mW，
把最低 0.88 mW 的目标判为 `MET`。衍射计算给出 0.8494 mW，本例中引擎高估了 6.8%。

将 `pupil_rms_radius_mm` 与有效半径比较。光斑大小与开口相近且结果接近判定限值时，
请用独立的光场计算复核。出现 `GAUSSIAN_ABERRATION_DOMINATED` 或多个大小相近的开口
依次截光时，也请复核。后一种情况要从第一次截光之前开始传播，以免重复扣除同一部分光束尾部。
详见[高斯模型的局限](../engine/KNOWN_LIMITATIONS.md)。

## 如何读未追迹功率

在 `os-optics results monitor run output` 中，`untraced_power_W` 是观测面 `output`
的诊断值。`os-optics results monitors run` 也会列出各面的分项。`untraced_power_parts`
中的功率单位为 W。

- `unknown_fate_W` 表示去向尚未确定的光功率，包括追迹预算耗尽时未能继续跟随的探测分支。
  被单路径相互作用上限或追迹预算截停的光束，只计入其光仍可能到达的观测面；它无法到达的观测面保持原有数值。
- `followed_crossings_W` 汇总各次交会的功率上界。`followed_by_reach_W` 将同一组记录按到达、
  落在有效区域内的光束尾部、部分穿越分列。单面查询的 `followed_light` 可用于逐项核对光源和路径。
  其中 `kind` 为 `TURNED_LIGHT` 的条目，表示光束旁边的元件（见 `surface_id`）把一部分光转向了该观测面，
  所列功率是上界。若要让该面读为暗面，请移开该元件或光束，使光束完全避开它。
  `kind` 为 `PAST_ACTIVE_AREA` 的条目，表示光束终止于 `surface_id` 所示的吸收观测面时，从其有效区域旁边漏过并继续传播的光。
  若要让该面读为暗面，请增大那个有效区域，或使其对准光束中心。

光束大于透镜时，从透镜旁边通过的光会继续追迹，不计入此诊断值：它作为单独的光束到达观测面，`lineage` 中有一步以
`:beside` 结尾，给出功率和光线，但不给出高斯光束参数。透镜边缘的衍射不在模型内。
针对单束光或一对光束的目标读取穿过透镜的光；若要读取透镜旁边的光，请指定其 `path_id`（光束对用 `path_id_a` 或 `path_id_b`）。
`power_W` 和 `coherent_power_W` 目标则计入两束光。

在 `ray_data.json` 中查找 `branch_kind` 为 `BESIDE` 的路径。`branch_surface_id` 标出它绕过的面。
在完整记录中，可用该路径的 `parent_path_id` 和每条瞳面采样光线的 `ray_index` 匹配父路径中
标记为 `NOT_FOLLOWED` 的光线。该标记仅表示父路径停止追迹，子路径继续追迹同一条采样光线。
子路径的轴线仅作参考，因此每一步的 `chief.physical` 均为 `false`。统计表面入射光时请跳过这些点。
旧版记录可能缺少分支信息和主光线标记。

同一束光可能在多段光路上分别贡献上界。即使观测面吸收光，这些上界的合计也可能超过输入功率。
请勿将诊断值与 `total_power_W` 相加或当作损耗。核对能量守恒请看 `results power-budget`。
判断观测面功率时请看 `quantity_state` 和给出的上下界。功率超出模型范围，或
`power_upper_bound_W` 缺失或为 null 时，不能据此推算透过率。即使几何目标全部满足，
有界区间也只能说明功率范围。

未计算观测面功率界限时，`untraced_power_W` 为 null，分项省略。旧记录缺少拆分所需证据时也会省略分项。

声明功率额定值后，若某个表面的曝光没有上界，运行会给出 `EXPOSURE_BOUND_WITHHELD` 提示，`cause` 说明原因，
对应的额定值目标保持 `INDETERMINATE`。`LIGHT_HELD_IN_LENS` 表示追迹未跟随的光以超过临界角的角度射到透镜表面，
或在下一次反射前两次穿过同一表面；提示会列出透镜的各个表面和角度。减小该透镜处的光束尺寸或入射角即可得到上界。
`CLOSED_RETURN_NOT_BOUNDED` 会列出光可能循环经过的表面。
引擎无法为其内部折返给出上界的实心元件也会在此列出，原因见 `solid_fold_reasons`：例如 `SEVERAL_BODY_MEDIA`
（胶合复合棱镜或格兰棱镜）、`CRYSTAL_BODY` 或 `NOT_ONE_CONVEX_BODY`（L 形、U 形或 V 形实心元件，或同一元件中的两块平板）。
各表面依次排成一列的实心元件（胶合平板叠层、沃拉斯顿或罗雄棱镜）保留其上界；若该列中的平面彼此倾斜，
引擎尚未证明这些上界涵盖全部内部折返（issue #420）。

光束旁边的元件可能把一部分光转到有功率额定值的表面上。该表面的曝光结果会在 `turned_light` 中列出这部分光，
包括使其转向的表面（`turned_at`）以及它在该处可能产生的最大辐照度。这个上界较宽，因此即使到达的光很少，
额定值也可能无法判定。将 `turned_at` 中的元件移出光束即可消除这部分光。

表面额定值比较中的 `utilization_lower_bound` 和 `utilization_upper_bound` 分别为曝光量下界和上界除以标称额定值。
请结合比较状态判断是否符合额定值。只有额定值明确覆盖所有光束直径和偏振态时，才能填写
`"unrestricted_conditions": ["beam_diameter", "polarization"]`，并在 `basis` 中说明依据。
此时，若仅有追迹中忽略的微弱光可能到达表面，且其他条件适用、曝光量上界不超过阈值，仍可判定符合额定值。
未知条件请留空。若查表透镜后的曝光量缺少验证，`unvalidated_surfaces` 会列出相应表面。

## 退出码

`project run`、`workspace run` 和 `validate` 通过 `--status-contract` 选择退出码规则；运行的
JSON 摘要在 `exit_contract` 中注明所用规则。无法修改命令行的脚本可通过环境变量
`OS_OPTICS_STATUS_CONTRACT` 设置。

| 规则 | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| `requirements`（默认） | 计算完成，所有已声明目标均为 `MET`（或未声明目标） | 有目标为 `UNMET` | 有目标为 `INDETERMINATE` 或 `NOT_APPLICABLE` | 计算未完成（`PARTIAL` 或 `FAILED`） |
| `aggregate` | `PASS`、`WARNING` 或 `NOT_APPLICABLE` | `FAIL` | `UNKNOWN` | `OUT_OF_MODEL_SCOPE` |
| `execution` | 计算完成 | 部分完成或失败 | | |

如果一条光束谱线出现算术错误，引擎可保留其他谱线的结果，并报告 `PARTIAL` 和 `NUMERICAL_FAILURE`。
被舍弃谱线的全部功率计入 `SOURCE_NOT_TRACED`，仍可能到达探测器。

回返光分析达到 Project `compute_budget` 中的 `max_return_analysis_work` 时，运行报告
`RETURN_ANALYSIS_BUDGET`，相关上界保持未确定。仅这项辅助分析停止时，运行仍为
`COMPLETED`。调高该限额可检查更多回返光路。

追迹未跟随光（未镀膜表面的鬼像反射、膜层透射、被裁切的光）的探测追迹，在 Project 声明了功率额定值，
或声明了读取该光上界的目标（`power_W`、`coherent_power_W`、探测器指标、双光束辐照度或条纹可见度指标、
`power_rating_utilization`）时，使用 Project 的 `max_paths` 和 `max_trace_steps`。否则还受
`compute_budget.max_probe_paths`（默认 512 条路径）和 `max_probe_steps`（默认 2048 步）限制。探测追迹停止时，运行仍为 `COMPLETED`，
`MAX_PATHS` 提示会说明探测预算，每个观测面的 `value_basis` 带有 `BUDGET` 部分。
`outcome.execution.budgets.exhausted_by_phase.untraced_light` 会写出探测预算所来自的 Project 限额，即
`max_paths` 或 `max_trace_steps`。要进一步跟随鬼像光，可调高探测限额及同时达到的运行限额，或使用
`os-optics results ghosts`。

Project 的 `compute_budget` 还控制光源采样。超出采样限额的输入会被拒绝。
使用 `os-optics capabilities` 可查看每个设置的含义和预估计算开销。可调高 `max_lower_boxes`、
`max_region_boxes` 或 `max_path_boxes`，以收紧光束到达观测面前被截获的功率界限。
若微弱光导致功率额定值无法判定，可调高 `max_deeper_passes` 以允许更多轮探测追迹。
每次散射事件的采样光线数上限为 `max_scatter_samples`。若回返光筛查无法给出上界，可查看工作量记录、
单个实体的 `max_fold_*` 设置或 `max_lens_live_rays`。调高限额允许进行更多计算，仍可能无法得到有限上界。
相位斜坡、光谱相干性、二次谐波和梯度折射率光路也有各自的采样或积分预算。

有效请求若声明了追迹模型之外的内容，会以状态 `OUT_OF_MODEL_SCOPE` 被拒绝：在 `requirements` 和
`aggregate` 下退出码为 3，在 `execution` 下为 1。对于不是有效请求的输入，`validate` 在任何规则下都以 1 退出。

所有命令中，64 表示用法错误，65 表示 Project 或目录无法按给定内容仿真，66 表示 `project verify`
发现运行目录不一致。按 Ctrl+C 停止运行时退出码为 130，`run_stopped.json` 取代该次运行结果；
你的其他文件以及运行旁的 `project.json` 都会保留。运行不会覆盖不是由它写入的文件：`--out-dir` 中
与运行文件同名的用户文件会使运行以退出码 64 停止，该文件保持不变。这也包括你放在那里的调制器图案文件
（`.npy`），即使之前的运行读取并列出了它：同名图案内容不同的运行会以退出码 64 停止。

退出码 70 表示 os-optics 内部错误：打印的 JSON 中代码为 `INTERNAL_ERROR`，并给出异常类型，回溯信息写到标准错误。
通过 JSON API（`json_api.call_method`）调用 os-optics 的程序会在回复中得到同样的代码和类型，而不是 Python 异常。
请用 `os-optics feedback submit --category PROBLEM` 报告此类错误。

`results targets` 成功返回时退出码为 0，即使目标未满足；`results freshness` 的退出码
0、1、2 分别表示 `CURRENT`、`HISTORICAL`、`UNDETERMINED`。科学任务是否完成应依据结构化
判定，不能仅根据命令退出成功。

## 精简摘要与完整案例

[os-optics-kit](https://github.com/JunLin615/os-optics-kit) 提供已保存运行的精简 JSON 摘要，以及附带已验证目标判定的完整案例：

```bash
python -m pip install os-optics-kit
os-optics-kit summary run
os-optics-kit cases list
```

摘要直接读取已保存的运行记录，无需重新仿真。[扩束系统](https://github.com/JunLin615/os-optics-kit/tree/main/cases/beam-expander)和
[理想透镜聚焦](https://github.com/JunLin615/os-optics-kit/tree/main/cases/ideal-lens-focus)案例分别展示使用目录的设计和无需目录的设计及其目标判定。

## 查看与分享

```bash
os-optics view run
os-optics view run --write-html view.html
os-optics view run --snapshot shots
```

运行 `os-optics project evaluate --describe` 可比较各项输出的计算开销，运行
`os-optics project evaluate --describe untraced_light` 可查询单项说明。
`description` 提供英文和简体中文说明，`cost` 列出实测耗时区间、参考毫秒数、监测阶段和基准测试命令。
所选计算的参考耗时包含其依赖项，实际耗时会随设计和机器而变化。

若只需显示光束路径及其在观测面上的光斑，可运行
`os-optics project evaluate project.json --outputs primary_view --scene-out preview.json`。
场景标有 `beam_scope: PRIMARY_ONLY`，不追迹扩展光源或散射光。若设计中只有扩展光源，预览中就没有光束。
选择 `view` 可包含采样光线。两种模式下，`--glb-out` 均使用常规导出网格。
如需较小的屏幕显示文件，可向 `json_api.optical_scene_glb(scene)` 传入 `display=True`。

浏览器查看器提供预设视角、元件选择、光束显隐和中英文标签。它跟随系统的浅色或深色外观，3D 场景也一起切换；在页面地址后加 `?theme=light` 或 `?theme=dark` 可指定其一。浅色场景中每条光束保留其波长的颜色，只在需要保持清晰可读时加深。**保存 PNG** 和 `--snapshot` 始终按运行本身的图像配色绘制，与页面当前的主题无关。截图输出包含正交视图 PNG、`scene_summary.json` 和图例。

### 检查机械遮挡

使用 [OS Optics Kit 的机械检查](https://github.com/JunLin615/os-optics-kit/blob/main/docs/zh-CN/mechanical.md)，
配合 OS Mech 和明确指定的装配体。只有在有权导出几何和证据时才加上 `--view --allow-export`。
常规光学运行和查看器无需安装这两个工具。

打开生成的 `view.html`，在**机械检查**中选择部件或遮挡区间，再点击**聚焦部件**。
选择遮挡区间后，可查看挡光实例、采样光路、线段编号、设计坐标系中的进入点和离开点，以及光线在材料内的长度。
距离单位均为 mm。**采样光路**和**穿过实体的区间**可以分别显示或隐藏，遮挡区间的高亮可透过不透明部件看到。
直接点击网格三角形内部且拾取结果唯一时，**显示网格拾取**给出三角形编号和重心坐标。
如需 CAD 测量，请使用原始 OS Mech 观测数据和相同位姿复核。

网格仅供显示。通过结果只适用于所测位姿下的有限采样光路和指定障碍物，未知结果仍需查明。
叠加显示不会改变光学结果或装配结论。

### 保存和恢复相机视角

页面加载完成后，在查看器中运行以下 JavaScript，即可保存当前视角，切换至俯视图，再恢复原来的视角。

```js
const viewer = window.__opensciViewer
const saved = JSON.stringify(viewer.getCameraPose())
viewer.setView("top")
viewer.setCameraPose(JSON.parse(saved))
```

另一个查看器加载完成后，也可以用保存的姿态恢复视角。姿态包括投影方式 `projection`、相机位置 `position`、
目标点 `target`、向上方向 `up`、近远裁剪距离 `near` 和 `far`、缩放倍数 `zoom`、选中的预设 `view`，以及正交投影的边界。
窗口大小改变或恢复到宽高比不同的视口时，查看器按 `auto_frame` 中保存的区域重新取景。
值为 `null` 时保留手动调整的视角。查看器会将相机的朝上方向归一化，供鼠标旋转视角使用。
如果新的窗口尺寸导致取景计算无效，查看器会保留上一次有效的视角。
`setCameraPose` 会立即绘制恢复的视图并返回 `true`。若姿态无效，则返回 `false`，当前视图保持不变。

## 导出表格

```bash
os-optics export arrivals run --format csv --out arrivals.csv
os-optics export rays run --format jsonl --out rays.jsonl
os-optics results columns arrivals
os-optics results metrics --name waist_distance_x_mm
```

可导出的内容包括观测面、到达光束、光线、路径、路径分段、功率收支、叠加结果、波前、辐照度和指标定义。使用 `export --help` 查看格式与筛选参数。波前导出采用追迹光程差，辐照度图采用近轴高斯光束叠加模型。

## 跟踪扩展源的采样光线

`SampleHistory` 在生成读数的同一次追迹中保存路径证据。下面的示例适用于带扩展源且有 `image` 观测面的工程。
示例单独保存一个 JSON 文件，无需请求完整运行。

```python
import json
from pathlib import Path
from os_optics.local import EvaluationSession, SampleHistory

policy = SampleHistory(observation_ids=["image"], detail="crossings", representatives=4)
ev = EvaluationSession(sample_history=policy).evaluate(Path("project.json"), outputs="readings")
data = ev.sample_history
if data is not None:
    Path("samples.json").write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
```

默认关闭记录。记录策略不向评估计划添加计算项。未开启记录或评估中没有完成的扩展源追迹时，
`sample_history` 返回 `None`。同一评估扩算时可复用这些行，请将返回值视为只读数据。显示预览无法还原未记录的历史。

- `detail="summary"` 按观测面、光源、谱线及物理交互次数汇总。传入 `surface_groups={"fold": ["M1/S1", "M2/S1"]}`
  还可按场景面完整 ID 统计组内交互。分组可以重叠。解释零命中前先查看 `unmatched_surface_ids` 和
  `unmatched_observation_ids`。
- `detail="crossings"` 另存设计坐标系中的发射位置、初始方向、交点和方向，以及有序物理事件、分支和终止原因。
  长度单位为 mm，功率单位为 W。`counted` 表示交点落在有效区且满足接纳角条件。`accepted=null` 表示未设置接纳角。
- `detail="events"` 同时保留中间状态和未到达所选观测面的路径。`max_crossings` 与 `max_paths` 分别限制两项明细，
  `truncated` 标记明细截断。`representatives` 独立限制从不同分组中保留的已接纳样例数。
  `summaries` 仍按所选面的全部原生交点统计次数和功率，不受显示预览影响。

对同一光源、谱线和观测面，`row_index` 对应原生交点行号。`crossing_index` 从零起，包含分支产生前的同面穿越。
`previous_row_index` 指向上一次同面穿越。`is_last` 表示本路径及其后继分支均无更晚的同面穿越记录。
这些标记也考虑有效区外的交点。

实际选中两个及以上的观测面时，`crossings` 和 `events` 明细还会指向沿途上一次穿越任一所选面的交点。
在同一 `source_id` 和 `spectral_index` 下，按 `preceding_observation_id` 和 `preceding_row_index` 回查。
首次穿越的这两个字段均为 null。分支只继承分光前的历史，不受各分支结束顺序影响。未选择的观测面会跳过。
若要查找接纳了光线的入口，还需检查前驱交点的 `counted`。

多条谱线共用发射样本时，按 `(source_id, sample_index)` 去重。
往返光线多次穿越同一面或通过多个透明面时，交点功率之和可以超过发射功率。采样光的功率收支见 `sinks`。
判断未跟踪光路的影响前请核对 `trace_budget_reached`、`lines`、`coverage` 和评估结果的模型适用范围。

## 其他光学分析

```bash
os-optics project example --kind focus > focus.json
os-optics project run focus.json --out-dir run-focus
os-optics results imaging run-focus --monitor focal_plane
os-optics results imaging run-focus --monitor focal_plane --format text
os-optics results ghosts run-focus --monitor focal_plane
```

`results imaging` 给出像面上每个视场的点扩散函数、MTF 和环围能量。`results ghosts` 列出透镜和窗口
表面反射形成的鬼像，并给出未列出鬼像光功率的上界。该上界按最坏情况估计：若系统含有许多大孔径面，它可能远高于实际光功率；
`completeness.proven` 说明该上界是否已得到证明。两者都只追迹运行中的光束光源（在 `fields` 中以其 `source.source_id` 指定）：在 `fields` 中指定样品发射或其他扩展发光体时，
得到一个原因为 `FIELD_NOT_A_BEAM_SOURCE` 的 `NOT_APPLICABLE` 物理量。两条命令默认都输出 `opensci.analysis_result`
JSON 文档，包含各物理量的状态、区间和收敛依据、模型有效性检查及完整性说明。

鬼像功率上界仅涵盖所选光束光源的谱线，不包括样品发射等扩展发光体的光。若运行中没有光束光源，
默认请求返回 `GHOSTS_INVALID`（退出码 1）。若显式指定的视场或波长没有匹配任何光束谱线，
文档会保留相应的视场诊断，并将 `completeness.proven` 设为 `false`，将 `unenumerated_power_upper_W` 设为 `null`。

每条成像曲线的 JSON `scope` 都给出视场。声明系统孔径时，`field_reference` 为 `DESIGN_Z`。
无限远物体的 `field_angle_deg` 为光束与 +Z 的夹角，有限距离物体的 `object_height_mm` 为物点到 Z 轴的径向距离。
未声明系统孔径时，`SOURCE_AXIS` 表示相对于本次运行第一束光（`field_reference_source_id`）的夹角，
该光束本身也可能离轴。夹角均无正负号。

**可选的 MTF 验收条件。** 对于字典形式的项目，从下列三组目标中选择一组。
请按实际需求填写光源、观测面、波长、方向（子午 `tangential` 或弧矢 `sagittal`）
和各频率（线对/毫米）对应的 MTF 下限。省略全部三组时不计算 MTF 目标。

```python
from os_optics.local.mtf import mtf_targets

field = dict(source_id="SRC", observation_id="image", wavelength_nm=587.5618,
             direction="tangential")
points = [(10, 0.80), (30, 0.50), (50, 0.20)]
single = mtf_targets("one", **field, points=[(30, 0.40)])
independent = mtf_targets("points", **field, points=points)
sampled = mtf_targets("curve", **field, points=points, curve=True)
project.setdefault("targets", []).extend(sampled)
```

`project run` 在最后一次穿过观测面时，取垂直于光束的像面计算衍射 MTF。
独立点只考核指定频率。曲线模式将分段线性下限展开为节点和每段中点的目标，
例如此处 40 线对/毫米的下限为 0.35。光学计算直接采样，不外推，也不保证采样点之间的结果。
`results targets` 的 `mtf` 列出每个样本的条件，`mtf_summary` 给出最小带符号余量及缺失点。
只要存在已知不合格点就返回 `UNMET`，否则缺失样本返回 `INDETERMINATE`，全部通过才返回 `MET`。
运行清单的 `mtf_targets` 保存各采样结果。
中点通过 `left_knot_id` 和 `right_knot_id` 关联两端节点。修改节点后请重新生成曲线。
中点与端点不一致时无法判定。`mtf_summary.uncovered_intervals` 列出样本缺失或无法判定的区间。

要查看 50 或 100 线对/毫米处的 MTF，可在 `results imaging` 后加 `--format text`。
每个通过 `values_ref` 引用数组的物理量占一行，显示状态和采样点数。MTF 和 OTF 曲线还显示频率范围，
以及可读取的 `@50` 和 `@100` 数值。多色 OTF 在每个频率处算一个点，按 `(实部,虚部)` 显示。
命令优先使用对应的采样值，必要时对各分量分别在相邻采样点之间线性插值。
超出频率范围或缺少所需采样值时会跳过该频率。若几何 MTF 标有 `OUT_OF_MODEL_SCOPE` 和 `ESTIMATE`，
同一行会保留原因和阅读建议。使用 `--format json` 可查看全部采样值和标量。

成像、鬼像和场传播分析会自行追迹光线，例如镜头的边缘光线。若这些光线超出元件数据覆盖的波长或角度范围，
相关数值会标为 `OUT_OF_MODEL_SCOPE`，并在该物理量的 `value_basis` 中给出适用范围和实际值。
即使运行结果没有 `model_scope_issues`，也可能出现这种标记。若文档的 `own_ray_scope` 为 `NOT_CHECKED`，
说明未能完成这项检查。可用 `--catalog` 指定运行时使用的目录文件，再重新分析。

成像分析显示 `COMPLETED` 但缺少谱线时，用 `--format json` 查看 `arrays` 中的两个可选列表。旧版文档可能没有这两项。

- 省略 `fields` 或设为 null 时，若主光线落在像面有效区外，`omitted_fields` 会为因此漏掉的每条
  请求谱线记录 `OUTSIDE_ACTIVE_AREA`。可根据 `source_id`、`wavelength_nm`、`uv_mm` 和
  `miss_distance_mm` 核对视场，再扩大像面口径或在 `fields` 中指定光源，显式重新追迹。
- 对于 `wavelengths_nm` 中在 1e-6 nm 容差内找不到谱线的每个请求值，`unmatched_wavelengths`
  都会记录 `WAVELENGTH_NOT_MATCHED`。例如，输入 587 nm 无法选中 587.5618 nm。
  可核对 `nearest_line_id` 和 `nearest_wavelength_nm` 后重新提交。没有候选谱线时，两者均为 null。
  引擎不会自动替换为最近的谱线。

多色成像要求每个选中光源的每个请求波长都能唯一匹配谱线。若缺少所需谱线，请求会返回
`IMAGING_INVALID`，无法生成成像文档。

自动搜索光瞳时，如果部分光线被挡，发射盘外缘仍有光线到达像面，分析会增大发射半径。
若网格仍无法包住光瞳，该视场会返回 `PUPIL_UNDERSAMPLED`。可增大
`max_launch_radius_beam_radii` 或 `launch_grid` 再检查。
`rays.launch_rim_arrivals` 逐档记录最终网格中距发射盘外缘一个网格步长以内、到达像面的光线数。
指定 `launch_radius_beam_radii` 时，发射半径保持不变。可用外缘计数判断所选边界是否参与成像。

对包含多条谱线的光源，可在 `results imaging` 的 `--request` JSON 文件中设置
`"polychromatic": true`。例如，光源含有 587.5618 和 600 nm 两条谱线时，可使用以下请求。

```json
{"polychromatic": true, "wavelengths_nm": [587.5618, 600], "spectral_weights": [2, 1], "frequencies_cyc_per_mm": [0, 25, 50, 100]}
```

省略 `spectral_weights` 时采用光源各谱线的相对功率。以光源 `SRC` 为例，
`SRC#poly.mtf_tangential` 和 `SRC#poly.mtf_sagittal` 分别给出子午和弧矢方向的多色 MTF。
各谱线在光源中首条入选谱线的像面上计算复光学传递函数，逐色按零频归一后加权，再取模。
结果保留横向色差，不含像素响应。读取数组前先检查物理量的状态和收敛性。
`SRC#poly.sampling` 保存各档网格和曲线，两档均有效时可在 `SRC#poly.absolute_difference`
查看逐频绝对差。超出共同奈奎斯特频率的样本为 `null`。单色曲线仍沿用各自的像面和归一方式。

若要得到各谱线合成的点扩散函数，可加入 `"polychromatic_psf": true`。`SRC#poly.psf` 给出分布图 `map_per_um2` 和坐标 `axis_um`，
坐标原点与多色曲线的参考点相同，因此图中可以看到横向色差。`SRC#poly.encircled_radius_50` 和
`SRC#poly.encircled_radius_80` 给出合成像的环围能量半径。

默认情况下，MTF 和点扩散函数位于与光线平均方向垂直的平面上。若光线斜射到探测器，可加入 `"image_plane": "OBSERVATION"`，
直接在探测器平面上计算。此时单色和多色结果的频率与长度都在探测器平面上度量，`rays.plane` 给出入射角，以及两个方向在探测器自身坐标轴中的分量。
该选项也适用于含反射镜的系统和运行中的各光束，这些情形不在[传感器成像分析](sensor-imaging.md)的范围内。

若扫描视场时只需要少数几个频率的 MTF，可加入 `"mtf_only": true`，例如
`{"mtf_only": true, "frequencies_cyc_per_mm": [10, 30, 50]}`。该选项要求 `"diffraction": true`，并且拒绝将 `include_psf_map` 或 `polychromatic_psf` 设为 true。
它适用于单色分析，也可与 `"polychromatic": true` 同用。斯特列尔比和环围能量半径为 `NOT_COMPUTED`。

对于各视场的每条谱线，若所有采样网格上都有平滑的光瞳映射，分析便直接由光瞳点对计算 MTF，
跳过点扩散函数分布图，因此频率不受分布图的奈奎斯特频率和窗口大小限制。
若任一网格上没有平滑的光瞳映射，分析仍会在内部生成仅用于计算 MTF 的分布图。
此时高于奈奎斯特频率的样本仍为 `null`，该视场也仍可能返回 `PUPIL_UNDERSAMPLED`。

若要按实际透过系统的光量为各谱线加权，可加入 `"spectral_normalization": "TRANSMITTED_FLUX"`。
此时权重表示单位面积上的入射功率，再乘以该谱线的透射直流量，其中计入每条光线经过的镀膜、界面和材料体吸收。
`SRC#poly.sampling` 逐条列出 `transmitted_dc_mm2` 和 `effective_weight`。被完全阻挡的谱线按零计，不影响其余谱线。
光路上的每种玻璃都要给出体损耗，否则合成曲线不出数，原因为 `BULK_LOSS_NOT_ESTABLISHED`。
默认的 `PER_LINE_DC` 只使用光谱权重。

单色和多色成像都沿用光源设定的波前。几何孔径分析中的有限物距不会自动设置本分析的点物波前。
若最终网格上有光瞳样本所需的镀膜响应越域（`COATING_OUT_OF_RANGE`）或光路无法确定
（`PUPIL_UNRESOLVED`），受影响谱线的几何 MTF 和衍射结果（含 PSF 与 MTF）均不出数，
包含该谱线的多色曲线也不可用。以第 0 条谱线为例，可在 `SRC#0.rays.transfer_issues`
查看涉及的网格和镀膜表面，在 `SRC#poly.sampling` 查看合成时的采样情况。
若运行记录中有相关模型适用性检查，可在 `SRC#0.rays.transfer_validity` 中查到未出数的量及该谱线的检查结果。
若仅粗网格出现问题，细网格结果仍可用，收敛标记为 `converged: false`。

若要对照不同膜系和传感器反射条件下的最亮像元与全片积分，可使用[鬼像采样测量](ghost-radiometry.md)。

若倾斜或偏心触发 `GAUSSIAN_TWISTED_ASTIGMATISM`，高斯模型已无法沿两个轴独立传播光束。
诊断中会列出所在表面、路径（`numerical_context.path_id`）以及未满足的对齐条件
（`numerical_context.failed_alignment`）。如果下游光阑截断全部光瞳采样光线，也可能报告同一错误码。
此时 `location` 指出无法计算透射功率的位置，`numerical_context.failed_alignment_surface_id`
标识最初失配的表面，即使中途发生分束也会保留。`power_upper_bound_W` 给出透射功率上限。
可按 `suggested_action` 的提示查看几何数据。
对用 `--out-dir` 保存了完整光线数据的运行，将 `results rays` 的 `--path` 设为诊断中的
`path_id`，查看这条路径穿过观测面时的光线。要分析视场光斑，可在像面上使用 `results imaging`，
检查几何光斑均方根半径 `geometric_spot_rms_radius` 的状态。若光路分支，`arrays` 中该视场的
`rays` 条目可能指向另一条路径。几何光斑无法恢复高斯光束宽度，也无法据此判定光强平衡是否达标。

对光栅，`results grating-orders` 给出追迹得到的各衍射级次方向。对晶体、空间光调制器或透射图，
可用 `results rays` 查看投影后的光线。梯度折射率棒内的两轴发生耦合时，
高斯模型没有可替代的算法。仍可查看已记录的观测面交点处的主光线和光瞳采样光线。

对于有限距离的点物，在 `GAUSSIAN_BEAM` 光源模型中加入 `"point_pupil_sine": 0.4`。
该值为物方 NA 除以物方介质折射率，须大于零且小于一。光线从光源原点沿局部 +Z 轴周围的锥内发出，
包括边缘光线。Project 保留高斯束腰参数，但它们不决定光锥，高斯状态也不再有效。
用 `results rays` 查看到达的光线。`launch_offset_x` 和 `launch_offset_y` 分别为横向方向余弦除以所声明的正弦值。
光线在此坐标系下按等面积环带采样，每环取外缘。增加环数和方位采样数可检查截光结果。
成像分析默认重新追迹整个光锥。要缩小光锥，可用 `launch_radius_beam_radii` 指定正弦半径的比例，上限为一。

```bash
os-optics results geometric-psf run-focus --monitor focal_plane --source-id SRC \
  --wavelength-nm 780 --shape 400 600 --pixel-pitch-mm 0.015 --launch-grid 128 \
  --weighting uniform --out point.npz
```

`results geometric-psf` 对无穷远点源重新追迹直透光路。视场角以光源局部坐标系为基准，波长
须选自光源已配置的谱线。默认由首个光学面的通光口径确定入射光瞳的取样范围，也可以用
`--launch-radius-beam-radii` 显式指定。`--weighting transmitted` 使用逐光线的透射权重，
要求透射率数据完整。`--weighting uniform` 给所有按几何路径到达像面的光瞳样本相同权重。

NPZ 内的 `uv_mm`、`weights` 和 `pixels` 均为 float64 数组。`metadata_json` 记录运行标识、
未裁切的覆盖范围、主光线落点，以及发射、损失、窗内和窗外的权重。像素值是线性积分权重。
更改输出窗口时，原始光线样本和权重保持不变。整图成像和采样方式见
[全瞳几何成像](../engine/GEOMETRIC_IMAGE.md)。

测量整图对比度时，请核对[亚像素采样误差](../engine/GEOMETRIC_IMAGE.md#contrast-at-subpixel-offsets)。
在明暗列交替的合成图样中，主光线偏移 9/16 像素时，密集渲染的权重仍然守恒，但调制度从 1 降至 0.875。
换用棋盘格图样，两个轴都偏移 9/16 像素时，调制度降至 0.765625。
基准说明给出了在相同像元间距下与逐光线直接累积结果对比的方法。

在均匀物方照明下，[直接照度积分](radiometry.md)可以从固定像高反追整个通光瞳，
也可以从物方独立发射光线，复核有限宽圆环的平均值。
若镜片带有倾斜或偏心，可用[传感器成像分析](sensor-imaging.md)计算 MTF、相对照度和畸变。
若要在多个像面位置重复 `results imaging` 的分析，可使用[离焦成像分析](through-focus.md)。
红外镜头与制冷探测器的匹配见[冷光阑分析](cold-stop.md)。

| 命令 | 分析内容 |
| --- | --- |
| `results focal-field --request FILE [RUN --monitor ID]` | 任意数值孔径下理想齐明物镜的矢量焦场；给出运行时，以该平面上的光束照明 |
| `results modulator RUN --device ID [--request FILE]` | 运行中空间光调制器经其像素返回的光：理想透镜的焦平面、方向分布、衍射级次、通过观测平面有效区域的功率，或器件面上的反射场（[参考](../engine/RESULTS_AND_EXPORT.md#modulator-field)） |
| `results field RUN --monitor ID` | 采样场或散斑光源的相干场：辐照度、功率和散斑对比度 |
| `project cavity PROJECT --components M1 M2 --wavelength-nm NM` | Project 中线性谐振腔的稳定性、本征模和谐振，以及经腔镜注入光的共振增强（光源光束在腔镜前被一个光阑或吸收面部分遮挡时也可计算；光阑位于透镜之后或倾斜时，注入功率给出界限） |
| `project thermal PROJECT --request FILE` | 指定温度下的焦距、离焦量和设计要求，计入元件与支撑结构的热膨胀（[说明](thermal.md)） |
| `results configurations RUN` | 含 `configurations` 的 Project 各配置并列比较；每个配置运行到 `RUN/configurations/ID` |
| `results readings RUN --readings FILE` | 不设要求地读取运行中指定的量（一个指标加目标的选择器，不做比较）：每个量的值、单位、状态和值依据；`project evaluate --readings FILE` 在一次评估中读取 |

`os-optics schema focal-field-request` 输出请求文件的结构定义。分析完成时退出码为 0；有物理量超出其模型
有效范围时为 2（原因记录在 JSON 中）；请求被拒绝时为 1。

Python 调用方式：

```python
from pathlib import Path
from os_optics.results import load_run

results = load_run("run")
print(results.describe())
print(results.power_budget())
Path("arrivals.csv").write_bytes(results.export("arrivals", "csv"))
```

## 分析计算量上限

成像、离焦扫描、传感器成像、鬼像、光瞳场、焦场和采样光源场分析均接受可选的 `work_limits` 对象。各项填写正整数，只影响本次请求。
例如，在成像请求中用 `{"launch_grid":300,"convergence":false,"work_limits":{"launch_grid":300}}` 计算一次每边 300 点的网格。
单独提高上限不会要求发射更多光线。每个发射圆盘有 90,000 个候选点，启用收敛性检查后，加密网格另有 360,000 个候选点。
离焦扫描须将这些选项置于 `imaging` 中，在顶层用 `work_limits.focus_offsets_mm` 指定位置数量上限。

用 `os-optics schema imaging-request` 或相应请求的结构定义查看默认值与 `preflight_cost`。
JSON API 的 `capabilities()["analysis_work_limits"]` 按请求列出这些信息。估算只针对单项操作，未计入其他缓冲区、重复计算和解释器开销。
提高上限前请检查内存和采样要求。

- 光瞳场的 `fft_size` 按轴检查，自动补零时也生效。仅一个 4098 × 16 的 complex128 平面就占 1,049,088 字节。
  `output_points` 限制返回矩形的总点数。采样光源场分别用 `padding`、`map_points`、`field_points` 控制各项上限。
- 焦场检查输出图的边长 `samples` 和请求的采样数 `grid_cells`、`quadrature_nodes`，自动增大采样数和加密可能使用更多点。
  成像分析的点扩散函数加密到 `work_limits.psf_samples` 为止，该上限须为偶数。
- 调制器场请求可用 `work_limits` 限制输出网格、衍射级次表、归一化和偏振界限的计算量。要生成 2050 × 3 的方向图，
  将 `output.samples` 设为 `[2050, 3]`，并将 `work_limits.samples` 设为 `2050`。`work_limits.roi_beam_radii` 接受不小于 1.5 的实数。
- 谐振腔请求可在顶层用 `work_limits` 限制模式阶数、失谐扫描和加密计算。例如，将 `work_limits.scan_points`
  与 `injection.scan.points` 均设为 4003。默认值及开销见 `capabilities()["analysis_work_limits"]["cavity-work-limits"]`。降低加密预算可能使区间变宽。
- 提高 `work_limits.max_bounce_order` 后可请求更多次反射。分支数可能随反射阶数呈指数增长。路径和步数预算及物理适用性检查仍生效。

对 `results irradiance`，用 `--max-samples` 设置每轴点数上限（默认 1001），适用于指定网格和自动网格。
导出辐照度、用探测器读取运行结果时也可使用该选项。例如，`--samples 257 --max-samples 300` 选取 257 × 257 网格。
在 Python 和 JSON 查询中用 `"work_limits":{"samples":300}` 设置上限。
对 `results geometric-psf`，使用 `--max-launch-grid`（默认 512），在 Python 中可传入 `work_limits={"launch_grid": 600}`。
辐射度分析请求使用 `work_limits` 对象，各积分方法可用的字段分别见
`os-optics schema reverse-radiometry-work-limits` 和 `os-optics schema forward-radiometry-work-limits`。

[冷光阑分析](cold-stop.md)也支持请求级上限。在探测器模型中（包括嵌套模型），
`"work_limits": {"pixel_count": 8192}` 允许显式指定或按图幅计算的像素数每轴最多为 8192。
如需更长的量子效率表，请在同一对象中设置 `qe_rows`。两项上限默认为 4096。

## 单位与约定

API 使用毫米表示长度、纳米表示真空波长、角度制表示角度、瓦特表示功率。高斯光束尺寸 `w` 表示**光强降至 1/e² 处的半径**。坐标系为右手系，透射元件的局部 `+z` 为光轴，反射元件的局部 `+z` 为镀膜表面向外的法线。导出列名和指标说明会标明相应单位。

下一步：[从设计到硬件](hardware.md)。
