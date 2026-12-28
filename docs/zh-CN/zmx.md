# 读写顺序 ZMX 处方

[用户指南](README.md) · [English](../en/zmx.md) · 简体中文

选用与原处方对应的材料库，并把导入报告和 Project 一起保存。对照机械尺寸时，可要求保留原始外缘，同时拒绝替换缺失的玻璃。

```python
from os_optics.prescription import read_prescription_project, export_prescription

report = {}
project = read_prescription_project(
    "objective.zmx", report=report, unknown_glass="refuse", require_full_rims=True
)
result = export_prescription(project, format="zmx")
print(result.report["status"], result.report["read_back"])
```

## 核对三个半径

`DIAM` 给出清孔半径，圆形孔径 `CLAP` 或 `FLAP` 可以进一步限制通光范围。`OEMA` 表示清孔外的面形径向延伸量。
曲面延伸到 `DIAM + OEMA`，随后保持该处矢高，直到机械半径 `MEMA`。例如清孔半径为 1 mm、延伸量为 0.2 mm、
机械半径为 2 mm 时，通光范围到 1 mm，最外侧 0.8 mm 的平环保持半径 1.2 mm 处的矢高。
已给出机械半径时，省略 `OEMA` 表示延伸量为零。

旧版 OS Optics 导出的处方可能用 `MEMA` 表示面形终止半径。折射面满足 `MEMA > DIAM`，且未写
`OEMA`、`CLAP` 或 `FLAP` 时，读取器会在 `MEMA` 行报告 `PROFILE_EXTENT_AMBIGUOUS`。即使镜片外径一致，
上例的严格模式也会停止导入。请核对原 Project 或图纸，再修改文件副本。以 `DIAM 1`、`MEMA 2` 为例，
若曲面延伸到外缘，补写 `OEMA 1`，即按文件长度单位计算 `MEMA - DIAM`。若从半径 1 开始是平环，
补写 `OEMA 0`。修改后用严格模式重新导入。新导出文件会在这种情况下明确写出延伸量。

Project 取镜片两面中较大的面形终止半径作为玻璃外缘。两面都未延伸到机械外缘时，上例将拒绝导入。
若只作光学研究，可以省略 `require_full_rims=True`，保留面形并逐面报告 `MECHANICAL_RIM_NOT_MODELLED`。
检查间隙或装夹前，请核对导入报告中各镜片的 `profiled_edges`。导出和回读比对的是 Project 中的几何，
无法恢复导入时未建模的外侧平环。

实体表面若指定面形延伸量或机械半径，文件内必须保存正的清孔半径。圆形孔径比所存清孔大、面形延伸超出
机械半径时，读取器会拒绝导入。已建模外缘内的玻璃厚度必须始终为正，包括外侧平环。
若仅曲面延长线相交，导入报告会列出 `PROFILE_EXTRAPOLATION`。默认运行仍会拒绝此类模型，选用外缘模型前请核实平环。
老式环形反射镜若未注明机械外缘和曲面延伸量，则按显式环孔的两个半径读取，并报告超出 `DIAM` 的部分。

## 核对光阑与侧壁

空气中的曲面光阑保留原面形，光线在与光阑边缘相交处被挡住。
空气中的平面或曲面若有可解析的镀膜，导入时保留镀膜，不添加基底，只追迹透射支路。
若该面是光阑，开口也用于确定入瞳。文件未给出更大的外缘时，请核对 `STOP_PLATE_SIZED` 提示的尺寸。

一份处方只能标记一个 `STOP`。同一胶合界面若拆成两行且间距为零，可在任一行标记光阑。
导入时保留标记所在行的面号，取两行中较小的清孔半径。

当玻璃两面的面形终止半径相同时，原生 Project 可以不设侧壁。这时面表会在该段玻璃的前表面标记
`open_side_wall`。回读导出的 ZMX 文件时会加上不透明侧壁，可能挡住原先通过的光线。
请查看 `EDGE_AS_OPAQUE_RIM` 和回读比对结果。

## 核对折转或倾斜的设计

`COORDBRK` 行决定其后各元件的位置：先沿 X、Y 偏心，再依次绕 X、Y、Z 轴按右手方向倾斜；`PARM 6` 不为 0 时顺序相反。
Project 把每个元件放成带倾斜或偏心的组件。若坐标断点位于同一元件的两个面之间（例如用倾斜面表示的楔形镜），读取器会拒绝导入。

Project 中的光线会与路径上的任何实体相交，因此导入时会追迹每个视场的主光线，并与处方各行的顺序比较。使用设计前请查看报告中的以下条目：

- `SEQUENCE_NOT_FOLLOWED` 指出主光线未按处方顺序经过各面的视场。先核对反射镜尺寸：处方只用到镜面的一部分时，完整的圆形镜体可能挡住从旁经过的光束。请在文件中写明所用部分：`SQAP` 给出反射镜通光孔的半宽，`OBDC` 给出其中心，这样旁边的光线就能通过。在透镜面上，这两条记录给出该面通光的部分，透镜仍保留圆形镜体。
- `ENTRANCE_PUPIL_NOT_LOCATED` 表示光阑之前有倾斜的透镜或曲面反射镜，此时 Project 不含系统孔径。各视场的探测光束仍会通过光阑中心。
- `FIELD_NOT_AIMED` 指出找不到穿过光阑中心的光线的视场。它的探测光束可能射不到光学元件。
- `END_MEDIUM_NOT_MODELLED` 指出按空气处理的介质：找不到对应材料且文件未给出折射率的物方介质，或像面之后的玻璃。
  其他[物方和像方介质](../engine/PRESCRIPTION_IMPORT.md#object-and-image-spaces-that-are-not-air)（水、浸油、紧贴盖玻片的探测器）会照常导入。
- `IMAGE_APERTURE_BOUNDED` 给出像面观察面的半径。另一段光路从像面旁经过时，观察面会限制在该半径内。

## 核对偶次非球面

`EVENASPH` 用 `PARM 1..8` 表示 A2 至 A16。含 A18 或 A20 时，导出采用 `XASPHERE`。
`XDAT 1` 从 A2 开始统计偶次项数，`XDAT 2` 是按文件长度单位表示的归一化半径，
`XDAT 3..12` 存放对应系数。导出采用 1 mm 归一化半径。原文件使用其他半径时，请对照面表中已换算的物理系数。

`ODDASPHE` 用 `PARM 1..8` 表示 A1 至 A8。`XOSPHERE` 的 `XDAT 1` 从 A1 起逐次计数，
`XDAT 2` 是归一化半径，`XDAT 3` 起依次给出各项系数，包括零值，最高至 A20。
CSV 可以使用 `type=ODD` 和按幂次命名的列，如 `a3,a4,a5`。原生字段
`odd_aspheric_coefficients` 从 A3 开始。同一面上的 A1 和 A2 不能同时非零。

按图纸上的幂次对应系数。如果厂家的 a1、a2、a3 分别乘以 r²、r⁴、r⁶，请用 `PARM 1, 2, 3`
或 CSV 列 `a2,a4,a6`。CSV 的 `a1` 表示锥面斜率，填入非零值时会收到提示。原生偶次系数从 A4 开始。
两个导入器都将 A2 写为系数相同的 X² 和 Y² 两项，归一化半径为 1 mm。

把[图纸示例](../engine/PRESCRIPTION_IMPORT.md)中的透镜放入项目后，可以逐点核对矢高。

```console
os-optics surface sag project.json --surface S1 --at 0,3,6,9,12,13.8,14.2
```

`sag_mm` 按输入顺序列出矢高，单位为毫米。默认沿局部 Y 轴读取，使用 `--axis X` 可改读 X 截面。
面名重复时可用 `--component LENS --surface L1-S1` 指定实例和成员面。所有点都须落在通光孔径内或边界上。

## 核对衍射面

`BINARY_2` 会导入为带衍射相位的偶次非球面。`PARM 0` 是衍射级次，`XDAT 1` 是项数，`XDAT 2` 是归一化半径，
从 `XDAT 3` 起依次是 (r/R)²、(r/R)⁴ 等各项的弧度系数。各波长的焦距、光线和波前都按这一级次计算。

文件不含浮雕深度，因此导入时会报告 `DIFFRACTIVE_RELIEF_NOT_STATED`，运行只给出透射功率的上限。
要得到各波长的衍射效率，请在保存的 Project 中为该面写明浮雕：

```json
"diffractive": {
  "normalization_radius_mm": "10", "coefficients_rad": ["-300", "5.2"], "order": 1,
  "relief": {"design_wavelength_nm": "4000", "levels": 16}
}
```

连续浮雕不写 `levels`。也可以用 `depth_um` 代替 `design_wavelength_nm`。若用 `"ideal_efficiency": true` 代替 `relief`，
则认为透射光全部进入该级次。其他级次的光不做追迹，在功率预算中列为 `UNTRACED_DIFFRACTION_ORDERS`。
像质结果不包含这部分光形成的杂光背景。

导出 `.zmx` 时，相位仍写为 `BINARY_2`；文件无法保存浮雕参数，导出报告会用 `DIFFRACTIVE_RELIEF_NOT_EXPORTED` 指明。
需要保留浮雕时，请用 `--format csv` 导出。

有效项缺失、求解方式不受支持或阶次超出表达范围时，错误信息会给出原始位置。
详见[读取规则](../engine/PRESCRIPTION_IMPORT.md#reading-zmx)与[导出报告](../engine/PRESCRIPTION_EXPORT.md)。

交付编辑后的 `.zmx` 时请检查导出报告。回读的面表数据一致时，`read_back.element_correspondence`
列出原元件与回读元件的 ID 对应关系。`DESCRIPTION_CHANGED` 指明被替换的模型名称或零件说明。请另行检查光学信息的损失。

运行 `os-optics project export-prescription` 时加上 `--require-optical-match`，若引擎用同一目录回读后
无法确认所选状态的光学数据一致，就不写入 `.zmx` 或 `.seq` 文件。该检查必须回读，其他配置保留在原项目中。
编辑各探测光源 `selected_parameters` 中无单位的非负 `DECIMAL` 参数 `field_merit_weight` 可调整导出文件的
`FWGN` 或 `WTF` 视场权重，不改变探测光源功率。未明确记录权重的旧项目仍可在普通模式下导出并收到警告。

变焦系统可运行 `os-optics project export-prescription zoom.json --all-configurations --out zoom.zmx`。
至少有一个配置须采用项目的标称光学参数。引擎在同一文件中写入各配置的间距、视场坐标和孔径，然后回读整个文件。
任一配置不匹配时都不写出文件。`read_back.configurations` 列出配置对应关系，`read_back.active_configuration` 标明标称配置。

空气中由单面二次曲面反射镜组成的共轴系统可运行
`os-optics project export-prescription mirrors.json --require-optical-match --out mirrors.zmx`。
支持 Keck 示例的中心孔和折返光路。请一并交付报告。`source_losses` 列出导入时已知的变化，包括丢弃的注释、
省略的虚拟面、固定的求解值和替换的玻璃。回读时以编辑后的项目为准。旧项目可能没有导入记录。

## 导出含位姿的面表或玻璃目录

运行 `os-optics project export-prescription design.json --format surface-table-json --out table.json`
可保留偏心元件和单面反射镜的位姿。折叠系统需要各视场探测光线以相同顺序经过所有表面。
用 `--format agf --out glasses.agf` 导出面表使用的玻璃，支持以 20 °C、101325 Pa
空气为基准的 AGF 公式 1 至 3。详见[导出限制](../engine/PRESCRIPTION_EXPORT.md#what-is-exported)。

## 读取楔形平板

在两个圆形平面之间用坐标变换设置楔形平板的后表面。对于背镀反射镜，将后表面写为反射面，
并在回程中重复入口面，保持几何与镀膜一致。详见[位置与方向](../engine/PRESCRIPTION_IMPORT.md#reading-zmx)。
