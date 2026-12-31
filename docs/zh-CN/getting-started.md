# 第一个光学设计

[用户指南](README.md) · [English](../en/getting-started.md) · 简体中文

本教程创建一个双透镜扩束系统，在本地运行仿真并打开三维光路。开始前请完成[安装](installation.md)。

## 1. 获取目录

```bash
os-optics catalog sync
os-optics catalog list --category LENS --wavelength-nm 780 --limit 20
```

目录提供 OpenSci 光学元件的设计参数与仿真模型。将返回的 `optical_sku` 填入 `os-optics catalog show OPTICAL_SKU`，即可查看元件详情。

## 2. 创建项目

```bash
os-optics project example --kind beam_expander > project.json
```

Windows PowerShell 5.1 使用：

```powershell
os-optics project example --kind beam_expander | Out-File -Encoding utf8 project.json
```

生成的 JSON 包含光学元件、位姿、光源、观测平面和设计目标。目录元件同时记录该设计采用的目录版本。

其他可用起点：

| 示例名称 | 光学系统 |
| --- | --- |
| `focus` | 单透镜聚焦 |
| `folded` | 折转反射镜与透镜 |
| `beam_expander` | 双透镜扩束系统 |
| `relay_4f` | 4f 中继系统 |
| `folded_expander` | 折叠扩束系统 |
| `dichroic_routing` | 二向色镜双波长分路 |
| `polarization` | 波片与偏振片 |
| `two_beam_interference` | 同一激光器分出的两臂在观测平面交汇 |
| `two_color_dichroic` | 双谱线光源经二向色镜分到两个探测面 |
| `dichroic_combiner` | 两束激光通过二向色镜合束 |

目录版本给出各镀膜的群延迟上限时（目录 schema 3.2，例如 `2026-10-28.1`），
`two_beam_interference` 会给出条纹可见度和相干性，并同时注明该延迟上限。镀膜未给出相位时，
`phase_difference_rad` 按裸界面的相位计算，其 `value_basis` 为注明该镀膜的 `ESTIMATE`
（`UNSTATED_PHASE_AS_INTERFACE`）。经过理想薄透镜、法拉第旋光器或光栅时，它是按薄元件光程得到的
`ESTIMATE`（`THIN_ELEMENT_PATH`）。只有在相位未定的调制器光束之后，它才没有数值，结果中列出 `PHASE_UNDEFINED`。

在到达光束表中，`value_basis` 标出薄元件后主光线光程和相位的估计值。这些估计值不能用来生成波前或交接光束的绝对相位。
当相对延迟没有上界时，即使两束光均已指定相干长度，相干因子也只能限定在 0 到 1 之间。
光谱已知时，光束对的结果还列出每毫米的延迟灵敏度及相关的元件通行记录。

## 3. 运行仿真

```bash
os-optics project run project.json --out-dir run
os-optics project verify run
```

运行结果和相关文件保存在 `run` 目录，运行进度显示在终端中，按 Ctrl+C 可停止运行。计算完成且所有目标均满足时退出码为 0（见[退出码](results.md#退出码)）。先阅读 `manifest.json` 中的整体状态和目标结果，再通过[结果指南](results.md)了解各文件与状态含义。

## 4. 查看三维光路

```bash
os-optics view run
```

可以切换预设视角，选中光学元件查看属性，显示或隐藏光束路径。查看器支持中英文切换。在终端按 Ctrl+C 可停止本地查看器。

生成独立 HTML 视图或截图：

```bash
os-optics view run --write-html view.html
os-optics view run --snapshot shots
```

## 5. 分析、修改、再次运行

```bash
os-optics results describe run
os-optics export arrivals run --format csv --out arrivals.csv
os-optics schema project
```

要让第一片透镜的局部 +Z 轴指向设计坐标系 +X 方向下方 0.02°，将下面的操作保存为 `ops.json`。

```json
[{"op":"set_component_pose","instance_id":"L1","rotation":{"axis":[0,1,0],"angle_deg":90.02}}]
```

`set_component_pose` 和使用 `observation_id` 的 `set_observation_pose` 都设置**绝对朝向**。
可用 `rotation` 指定非零旋转轴和角度（单位为度），也可用 `quaternion_wxyz`，两者只选其一。
元件和独立观察面使用设计坐标系，附着在器件上的观察面使用该器件的局部坐标系。
如需同时移动原点，加入 `position_mm`。要在当前姿态上追加旋转，使用 `transform`。
要让沿 +Z 轴的共轴设计沿 Z 平移，请选择全部部件和所有未附着的观察面。
当所有标称视场光源都朝 +Z 传播时，各配置中的部件位姿以及 Project 和各配置的入瞳也随之移动。
只选一部分、横移或倾斜时，这些坐标保持不变。

`mirror.flat` 和 `mirror.curved` 的顶点正面法线沿局部 +Z。光沿 +X 正入射时，用
`"quaternion_wxyz":[0.7071067811865476,0,-0.7071067811865476,0]` 把 +Z 转向 −X。
入射方向 **d** 与交点处的正面法线 **n** 须满足 `d · n < 0`。从背面入射可能得到
`BLOCKED_BY_BACK_SIDE`。构建反射镜时，给出 `reflectance`，或同时给出 `reflectance_s` 和 `reflectance_p`。
`mirror.hollow_roof` 和 `retroreflector.hollow_corner` 的轴向入射方向为局部 −Z。
共轴主光线会穿过默认的 0.01 mm 缝隙，可横向平移光束以避开各条接缝。

位于元件内部的光源或观察面（例如盖玻片中的发光体、浸油中的探测器）用 `"medium": "N-BK7"` 写明该元件的材料。
不写时，光在空气中发出和接收。液体按元件建模，材料填该液体。

保留原始 Project，运行修改后的设计。`os-optics project update --help` 列出全部操作。

```bash
os-optics project update project.json --ops ops.json -o revised.json
os-optics project check revised.json
os-optics project run revised.json --out-dir run-revised
os-optics results targets run-revised
os-optics results freshness run --project revised.json
```

原地保存时，`project update`、`project import-prescription` 和 `project update-catalog`
会先在 Project 所在目录写入临时文件，成功关闭后才替换原文件。若输出路径为符号链接，命令会保留链接并更新其目标文件。

`project update` 会报告 `project check` 的检查结果。任一操作被拒绝时都不会写入文件。
加上 `--require-check` 可要求检查通过后才写入 Project。
最后一条命令说明旧运行与修改后 Project 的关系。分别读取执行情况、科学量有效性和可选目标判定。
未配置目标的运行仍可计算有用的科学量。保留每次运行以便比较；os-optics-kit 的
[预算示例](https://github.com/JunLin615/os-optics-kit/blob/main/docs/workflow-recipes.md#computation-budgets)说明限额如何影响完成情况与可用结果，
[编辑步骤](https://github.com/JunLin615/os-optics-kit/blob/main/docs/workflow-recipes.md#edit-a-project-by-id)按对象标识修改项目并保存重试记录。

## 与自己的 Agent 协作

可以将具体任务交给编程 Agent：

> 使用 OS Optics 创建扩束系统示例，在本地运行，查看目标结果与功率收支，将光束到达数据导出为 CSV。展示三维光路，并解释光束尺寸和元件间距。

命令行提供结构化输出，Python API 可以读取相同的项目和科学结果。os-optics-kit 中的[扩束系统案例](https://github.com/JunLin615/os-optics-kit/tree/main/cases/beam-expander)展示了完整的本地工作流；`os-optics-kit skills install --dest DIR` 可为 Agent 安装工具包的 `optical-design` 技能（`DIR/optical-design/`）。

下一步：[读取与导出结果](results.md)，或[继续完成硬件实现](hardware.md)。
