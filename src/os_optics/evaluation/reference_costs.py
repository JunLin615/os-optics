"""Reference costs and localized descriptions for the Project evaluation index.

Reference costs are medians from the benchmark command below, rounded to three significant figures.
They describe one example workload on Linux and do not estimate runtime for an arbitrary Project.
"""

from __future__ import annotations

from .capabilities import ANALYSIS, EXPORT, capability

_COST_BANDS_MS = ((1, "under_1_ms"), (10, "1_to_10_ms"), (100, "10_to_100_ms"), (1000, "100_to_1000_ms"))

BENCHMARK = "uv run --no-sync python benchmarks/bench_evaluation.py --costs --repeats 3"

REFERENCE_MS = {
    "beam_pairs": 64.3,
    "beam_trace": 71.9,
    "cavity": 7.45,
    "cold_stop": 60.1,
    "complete": 392,
    "detector_response": 0.732,
    "field": 337,
    "focal_field": 433,
    "ghosts": 827,
    "imaging": 529,
    "irradiance_map": 0.463,
    "model_scope": 73.7,
    "modulator_field": 922,
    "paraxial": 7.01,
    "plane_bounds": 68.5,
    "plane_readings": 64.7,
    "power_ledger": 63.9,
    "primary_view": 172,
    "pupil_field": 2.03,
    "ray_paths": 65.2,
    "readings": 64.6,
    "record": 276,
    "requirements": 63.8,
    "run_files": 121,
    "scene": 31.8,
    "secondary_rays": 556,
    "sensor_imaging": 1.48e+03,
    "solid_check": 245,
    "surface_exposures": 64.4,
    "thermal": 23.1,
    "through_focus_imaging": 888,
    "untraced_light": 62.3,
    "view": 187,
}

ZH_CN = {
    "solid_check": "检查光学实体的轮廓定义域、厚度、重叠和组件包络，报告各区域的检查结果和间隙厚度。错误会阻止生成验证记录。",
    "scene": "将项目中的元件、光源和介质转换为设计坐标系中的光线追迹场景。",
    "beam_trace": "追迹每条光谱线的光束路径，记录主光线、瞳面光线和高斯光束状态。",
    "secondary_rays": "采样并追迹扩展光源和表面散射的光线，补充光束追迹的路径与事件。",
    "plane_readings": "计算各观测面上每束光的位置、方向、尺寸、相位、偏振和功率，按面和波长汇总功率与相干叠加结果。",
    "power_ledger": "按光谱线、功率去向和元件核算功率，并记录部分偏振光源各条路径在观测面上的贡献。",
    "untraced_light": "用探测光线追踪未计入主追迹的反射、透射和截光，在计算功率上界或表面曝光量时分析微弱光的返回路径。",
    "plane_bounds": "判断观测面功率是否完整，给出可能到达的未追迹光、功率上界以及探测器读数。",
    "surface_exposures": "汇总光束在每个表面的峰值辐照度和能量密度。有额定值时还计入未追迹光，给出上界并与额定值比较。",
    "beam_pairs": "计算观测面上各光束对的重叠和干涉量。",
    "requirements": "读取各项目目标所需的量并评估目标是否满足。",
    "ray_paths": "逐点记录主光线和瞳面光线的路径。",
    "model_scope": "检查元件模型是否适用于到达该元件的光，并指出受影响的目标和观测面。",
    "record": "为完成全部启用计算并通过光学实体检查的运行生成本地验证记录。",
    "primary_view": "显示主光束追迹及其在观测面上的光斑，省略扩展光源采样和散射光。",
    "view": "根据追迹记录、观测面读数和元件几何形状生成三维光学仿真场景。",
    "imaging": "计算像面的点扩散函数、调制传递函数和包围能量。",
    "through_focus_imaging": "沿像面法线移动像面，在多个离焦位置计算成像性能。",
    "sensor_imaging": "在指定传感器位置计算多色传递函数、相对照度和畸变，支持倾斜与偏心镜头。",
    "cold_stop": "按配置计算红外镜头出瞳与制冷探测器冷光阑的匹配程度、暖背景占比和截光比例。",
    "ghosts": "计算界面反射在像面产生的鬼像，并给出未列出鬼像的功率上界。",
    "field": "将采样光场或散斑光源的相干场传播到指定平面。",
    "focal_field": "计算理想消球差物镜的矢量焦场，可使用观测面交接的光束作为照明。",
    "modulator_field": "计算空间光调制器的像素场、傅里叶透镜焦面分布、传播方向、衍射级次或观测面收集的功率。",
    "pupil_field": "在低数值孔径下计算瞳面场的标量焦面辐照度，可使用观测面交接的光束作为照明。",
    "irradiance_map": "计算单个波长或所有波长的观测面辐照度分布。相干分布和未追迹光占比还需要观测面功率上界。",
    "detector_response": "根据观测面或输入文档的辐照度分布以及探测器参数计算像素计数。",
    "cavity": "计算线性谐振腔的模式、稳定性和注入耦合。",
    "paraxial": "计算系统光轴上的一阶光学特性，求解无焦或准直条件。",
    "thermal": "计算各指定温度下的项目热膨胀、一阶参数和离焦量，并评估目标。",
    "run_files": "将完整运行的文件及哈希清单写入运行目录。单独评估项目时不会写入文件。",
    "complete": "完成运行启用的所有计算和目标评估，包括实体检查、光线路径、模型适用范围、本地验证记录和三维视图。",
    "readings": "计算各观测面的光束读数和已追迹功率，并说明模型适用范围。此预设不评估目标或计算未追迹光的功率上界。",
}


def cost_class(ms: float) -> str:
    for cutoff, name in _COST_BANDS_MS:
        if ms < cutoff:
            return name
    return "at_least_1_s"


def describe(name: str, summary: str, members: tuple[str, ...] = ()) -> dict:
    rows = [capability(i) for i in members or (name,)]
    phases = list(dict.fromkeys(phase for row in rows for phase in row.phases))
    scope = {ANALYSIS: "analysis", EXPORT: "write"}.get(rows[0].kind, "selection_with_dependencies")
    ms = REFERENCE_MS[name]
    return {"summary": summary, "description": {"en": summary, "zh-CN": ZH_CN[name]},
            "cost": {"class": cost_class(ms), "reference_ms": ms, "scope": scope,
                     "phases": phases, "benchmark": BENCHMARK}}
