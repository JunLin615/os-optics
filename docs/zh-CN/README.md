# 用户指南

[首页](../../README.zh-CN.md) · [English](../en/README.md) · 简体中文

从一个可运行的光学设计开始，逐步了解结果，并将它调整为自己的实验方案。

1. [安装 OS Optics](installation.md)：Python、虚拟环境、uv 和版本升级。
2. [运行第一个设计](getting-started.md)：生成项目、运行仿真、打开三维视图。
3. [使用光学目录](catalog.md)：查找元件、管理版本、复现项目。
4. [读取与导出结果](results.md)：验证状态、退出码、光束数据、成像质量与鬼像分析、可视化和 CSV 导出。
5. [规划装配](assembly-plan.md)：在本机推导、编辑、检查、绘制装配方案并采购所需零件。
6. [继续完成硬件实现](hardware.md)：本地装配方案、采购清单、报价和下单。
7. [机械目录](mechanical-catalog.md)：本地装配方案使用的镜架、立杆、杆座和面包板。
8. [用 Project 编辑表示光学公差](tolerances.md)，再用 os-optics-kit [开展设计研究](https://github.com/JunLin615/os-optics-kit/blob/main/docs/zh-CN/workflows.md)，包括按标识修改项目、参数扫描、运行比较、绘图、报告、灵敏度与公差分析，以及三个参数化光学工作流程。
9. [分析测量数据](https://github.com/JunLin615/os-optics-kit/blob/main/docs/zh-CN/measurements.md)（os-optics-kit）：背景扣除、参考归一化、线性拟合及残差图。
10. [联用外部科学工具](https://github.com/JunLin615/os-optics-kit/blob/main/docs/zh-CN/interop.md)（os-optics-kit）：用 SciPy、Optuna、SALib、LightPipes、prysm、POPPY、Perceval、Piquasso 和 grcwa 完成优化、衍射、量子光子学和超表面元件计算。

如果要给平板或反射镜开孔，可[在有限表面上定义通孔](through-holes.md)。

## 相机镜头的计算与复查

[读入顺序处方](zmx.md)后，先[核对有限轮廓与平台](finite-rims.md)，再追迹光线。
用[传感器成像分析](sensor-imaging.md)查看传感器各处的像质，镜片可以带有倾斜或偏心。
用[离焦成像分析](through-focus.md)比较不同像面位置的像质。
用[温度扫描](thermal.md)查看焦点随温度的移动。
使用制冷红外探测器时，[核对出瞳与冷光阑的匹配](cold-stop.md)。
核查照度时可对照[反向通光瞳积分与正向环带平均](radiometry.md)。
核查反射时分别查看[鬼像最亮像元与传感器面积分](ghost-radiometry.md)。
使用镜条、贯通孔或镀膜实体时，可[逐面指定反射侧](mirror-sides.md)。

## 案例、工具与技能

[os-optics-kit](https://github.com/JunLin615/os-optics-kit) 收录基于引擎的完整案例、可复用工具和一个 Agent 技能 `optical-design`。使用 `python -m pip install os-optics-kit` 安装；`os-optics-kit cases list` 列出全部案例，`os-optics-kit skills install --dest SKILLS_DIR` 安装技能。其 `modulator` 工具生成 LCOS 与 DMD 模板、驱动图样与摆放，并读取运行结果中的焦面光环或衍射级。

若要从现有镜头而不是空白 Project 起步，可检索原生 Project 处方库 [os-optics-lens](https://github.com/JunLin615/os-optics-lens)：`python -m pip install os-optics-lens`、`os-optics-lens help quickstart`，再用 `os-optics-lens project ID --out start.project.json` 和 `os-optics project check start.project.json`。[os-optics-lc](https://github.com/JunLin615/os-optics-lc) 是可选库，仅用于需要由液晶盒计算相位响应的 LCOS；DMD 或响应已知的 LCOS 只需引擎与工具包。

| 案例 | 指南 |
| --- | --- |
| [扩束系统](https://github.com/JunLin615/os-optics-kit/tree/main/cases/beam-expander) | [第一个设计](getting-started.md) |
| [理想透镜聚焦](https://github.com/JunLin615/os-optics-kit/tree/main/cases/ideal-lens-focus) | [结果](results.md) |
| [扩束与聚焦](https://github.com/JunLin615/os-optics-kit/tree/main/cases/expansion-focus)、[偏振控制](https://github.com/JunLin615/os-optics-kit/tree/main/cases/polarization-control)、[反射镜对准](https://github.com/JunLin615/os-optics-kit/tree/main/cases/mirror-alignment) | [设计研究与工作流程](https://github.com/JunLin615/os-optics-kit/blob/main/docs/zh-CN/workflows.md) |
| [探测器测量数据](https://github.com/JunLin615/os-optics-kit/tree/main/cases/detector-measurements) | [测量数据分析](https://github.com/JunLin615/os-optics-kit/blob/main/docs/zh-CN/measurements.md) |
| [优化](https://github.com/JunLin615/os-optics-kit/tree/main/cases/interop-optimization)、[衍射](https://github.com/JunLin615/os-optics-kit/tree/main/cases/interop-diffraction)、[量子光子学](https://github.com/JunLin615/os-optics-kit/tree/main/cases/interop-quantum)、[超表面](https://github.com/JunLin615/os-optics-kit/tree/main/cases/interop-metasurface) | [外部工具联用](https://github.com/JunLin615/os-optics-kit/blob/main/docs/zh-CN/interop.md) |

每个案例注明是否使用光学目录，以及验证时使用的引擎和目录版本。os-optics-kit 需安装在 os-optics 所在的同一 Python 环境中：`python -m pip install os-optics-kit`。

这些指南描述 `main` 上的源代码；各发布版本自带的指南位置及从源代码安装的方式见[版本匹配说明](installation.md#让文档与安装版本一致)。命令参数可通过 `--help` 查看；Python API 说明可查阅已安装的软件包和 [PyPI 参考文档](https://pypi.org/project/os-optics/)。

[OpenSci 官网](https://opensci-optics.com/) · [软件包版本](https://pypi.org/project/os-optics/#history) · [交流与反馈](https://github.com/JunLin615/os-optics/issues/new/choose)
