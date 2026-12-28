# 用 Project 编辑表示光学公差

[用户指南](README.md) · [English](../en/tolerances.md) · 简体中文

每次试验都从**同一个名义 Project** 出发。选取带符号的偏差 Δ，一次提交所有相关操作，
再计算相同的物理量。`transform` 在当前姿态上追加平移或旋转。
`set_value` 写入**新的绝对值**，通常等于名义值加 Δ。

## 移动元件

要让[扩束器](getting-started.md)的两片透镜间距增加 0.02 mm，把以下列表保存为 `ops.json`。
L2 反向安装，它的局部 −Z 指向设计坐标系的 +X，所以局部偏移量取 **−0.02 mm**。
只有 L2 移动，输出面保持原位。

```json
[{"op":"transform","selector":{"ids":["L2"]},"frame":{"component":"L2"},"translation_mm":[0,0,-0.02]}]
```

```bash
os-optics project example --kind beam_expander > nominal.json
os-optics project update nominal.json --ops ops.json -o trial.json --require-check
os-optics project run trial.json --out-dir run-trial
os-optics results targets run-trial
```

在 `selector.ids` 和 `frame.component` 中填入同一元件的 ID。`frame` 决定偏差所用的坐标轴。
要按设计坐标系移动，使用 `"frame":"design"`。

| 扰动 | `transform` 的字段 | 单位和方向 |
| --- | --- | --- |
| 偏心 | `translation_mm: [Δ,0,0]` 或 `[0,Δ,0]` | 沿局部 X 或 Y 平移 Δ mm，垂直于局部 Z |
| 轴向间距 | `translation_mm: [0,0,Δ]` | 沿局部 Z 平移 Δ mm。要保持后续元件之间的间距，选中它们一起平移。 |
| 倾斜 | `rotation: {"axis":[0,1,0],"angle_deg":Δ}` 和 `pivot: {"component":"L2"}` | 以 L2 原点为支点，绕局部 Y 按右手定则旋转 Δ 度。绕局部 X 时用 `[1,0,0]`。将 mrad 乘以 `180/(1000π)` 换算成度。 |

设置绝对姿态时，给 `set_component_pose` 提供 `instance_id`，并在设计坐标系中指定位置 `position_mm`、朝向或两者。
朝向只能选一种写法，可用 `quaternion_wxyz`（Hamilton 主动旋转），也可用
`"rotation":{"axis":[0,1,0],"angle_deg":0.02}`。绝对角度为零时，朝向设为单位旋转。
追加相对倾角时，从名义姿态应用一次 `transform`。相对倾角为零时保留名义姿态。
连续绕局部坐标轴旋转时，每一步都使用上一步旋转后的坐标轴。表面的 `aperture_center_mm` 只平移通光孔径。

要让观察面相对所附着的元件移动，在 `selector.ids` 中只选观察面，并将 `frame.component`
设为该面的 `device_instance_id`。平移和倾角均为零时，观察面的局部姿态原样保留。
如果同时选中元件，观察面会随元件一起移动，局部姿态保持不变。

## 修改光学处方

[测试用物镜](../../tests/test_tolerance_perturbations.py)声明了一个有五个面的 `SURFACE_SEQUENCE`。
用 `os-optics project get PROJECT ADDRESS` 或 `json_api.read_project_value` 读取现值
（用 `from os_optics.local import json_api` 导入）。
将返回的 `write_address` 用于 `set_value`。目录模型需要先用 `project model-from-catalog`、
`add_optical_model` 和 `set_component_model` 在 Project 内建立并引用副本。
修改共享模型或材料会影响所有引用该 ID 的元件。只改变其中一个元件时，给它单独的定义。

| 扰动 | 示例中的地址 | 偏差和基准 |
| --- | --- | --- |
| 元件厚度 | `optical_models/objective/model/surfaces/S3/vertex_z_mm` 和 S4、S5 的同名字段 | 沿局部 +Z 将这三个顶点各平移 Δ mm。S2 不动。Δ = 0.02 时，只有 S2–S3 的玻璃厚度从 2.50 增至 2.52 mm。 |
| 内部空气间隔 | `optical_models/objective/model/surfaces/S4/vertex_z_mm` 和 S5 的 `vertex_z_mm` | 沿局部 +Z 将两顶点各平移 Δ mm。S3–S4 的空气间隔从 12 增至 12.02 mm，S4–S5 厚度保持 4.5 mm。 |
| 带符号的曲率半径 | `optical_models/objective/model/surfaces/S2/radius_mm` | 给带符号的半径加 Δ mm。正半径表示曲率中心在顶点的局部 +Z 方向。此处 −44.64 + 0.02 = −44.62 mm。 |
| 材料折射率 | `model_materials/FLINT/dispersion/refractive_index` | `CONSTANT_INDEX` 的无量纲标量，与姿态无关。此处 1.7174 + 0.0002 = 1.7176。 |
| 表列折射率 | `model_materials/FLINT/dispersion/refractive_index/1` | 在 `TABULATED` 示例中，给第二个节点（632.8 nm）的折射率加无量纲偏差 Δ，波长不变。节点间的插值曲线也会变化。 |
| 已声明的面形 | `optical_models/objective/model/surfaces/S5/sag/terms/0/value_mm` | 在 Zernike 或 XY 多项式示例中，给第一项沿局部 Z 的矢高系数加 Δ mm。保持局部 X、Y 轴、归一化半径和多项式基底不变。 |

修改空气间隔时，把两个操作放在**同一个**列表里。原来的顶点坐标为 20.5 和 25 mm。

```json
[
  {"op":"set_value","address":"optical_models/objective/model/surfaces/S4/vertex_z_mm","value":"20.52"},
  {"op":"set_value","address":"optical_models/objective/model/surfaces/S5/vertex_z_mm","value":"25.02"}
]
```

## 验证映射并确认适用范围

表中每一项在**偏差为零时都应复现名义 `project_hash` 和计算结果**。相对操作使用零平移或零度旋转，
绝对操作写回字段原值。保持引擎、目录、配置和请求的输出相同。
检查 `json_api.update_project` 返回的 `changed: false`，再比较 `json_api.evaluate_project` 的
`identity.result_hash` 和读数。非零试验应改变指定的参数。解读结果变化前，先确认物理量是否有效。

Sellmeier 公式没有通用的 Δn 字段，需要提供有依据的色散模型。仅凭均方根或峰谷值无法确定面形。
目前没有直接加载任意实测面形误差图或自动生成随机面形误差的公差映射。
[支持的矢高模型](../engine/PHYSICS_SCOPE.md)需要明确的系数，例如按均方根归一化的 Noll Z4 或 XY 二次项。
每一种新增的物理误差模型都需要独立验证。

采样和补偿方法见 [Kit 研究指南](https://github.com/JunLin615/os-optics-kit/blob/main/docs/zh-CN/studies.md)。
[重新调焦案例](https://github.com/JunLin615/os-optics-kit/blob/main/cases/expansion-focus/studies/tolerance_expander_refocus.json)
沿局部 Z 移动 L2，再沿设计坐标系的 X 移动焦面进行补偿。
[反射镜对准案例](https://github.com/JunLin615/os-optics-kit/blob/main/cases/mirror-alignment/studies/tolerance_alignment_compensated.json)
以 M1 原点为支点，绕其局部 Y 和 X 轴旋转。

## 对标称透镜抽取面形误差

每次试验同时选择误差形状和大小。上例物镜的 S4 是半径 52 mm 的标称球面，
在半径 9 mm 的完整同心圆孔径上叠加峰谷值（PV）为 200 nm 的离焦项时，
将以下操作放入更新列表。

    {"op":"set_value","address":"optical_models/objective/model/surfaces/S4/sag",
     "value":{"kind":"ZERNIKE","indexing":"FRINGE","normalization":"PEAK_UNIT",
              "normalization_radius_mm":"9","terms":[{"index":4,"value_mm":"0.0001"}]}}

Fringe Z4 沿局部 +Z 叠加 `c (2ρ² − 1)`，ρ 为径向距离除以 9 mm。
有符号抽样值为 p nm 时，取 `c = p / 2000000` mm。中心和边缘的偏差分别是 −c 和 +c。
该圆盘上的面形 PV 为 2|c|，RMS 为 |c|/√3。这是矢高误差，尚未换算成波前误差。
抽样值为零时回到球面。[测试](../../tests/test_tolerance_perturbations.py)核对两处偏差以及追迹光束半径的变化。

操作会替换整个 `sag` 字段。若已有标称 Zernike 面形，先用同一基底和归一化半径将系数相加。
追迹时在基底半径、圆锥和非球面项上叠加结果。柱面、锥面、双锥面或环曲面不能直接叠加此项。
换用其他形状、孔径或有遮拦时，须在实际通光区重新计算 PV 和 RMS。

## 读取表面规格

声明或目录中的表面可以带有 `surface_quality` 对象，例如
`{"scratch_dig":"40-20","roughness_ra_nm":"1","roughness_rq_nm":"1.3","basis":"Drawing A, polished surface limits"}`。
用 `iso_10110_5` 保留图纸上的 5/ 标注原文。Ra、Rq 分别为算术平均粗糙度和均方根粗糙度，单位为 nm。
已知时请注明适用标准、带宽以及测量或限值依据。可从完整零件文档或通过
`os-optics project get PROJECT components/OBJ/model/surfaces/S4/surface_quality` 读取。
引擎保留声明，不推断面形、散射或合格性。
