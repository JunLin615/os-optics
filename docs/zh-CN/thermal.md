# 焦点随温度的移动

`project thermal` 在多个温度下评估同一个设计。玻璃、反射镜和支撑结构随温度膨胀，玻璃和空气的折射率随之变化，每个温度分别给出焦距、离焦量和设计要求的结果。

## 对示例透镜做温度扫描

```bash
os-optics project example > project.json
```

示例用一片 N-BK7 透镜 `L1` 把光束聚焦到平面 `focal_plane`。将下面的请求保存为 `thermal.json`，它把透镜和平面固定在铝制导轨上。

```json
{
  "temperatures_c": [-20, 20, 60],
  "expansion": {
    "material_cte_per_K": {"N-BK7": 7.1e-6},
    "mount_cte_per_K": 23.6e-6
  },
  "first_order": {"components": ["L1"], "wavelength_nm": 780, "detector_id": "focal_plane"},
  "evaluate": {}
}
```

```bash
os-optics project thermal project.json --request thermal.json --projects-dir at-temperature > sweep.json
```

`first_order` 计算所列元件的焦距，`evaluate` 在每个温度下评估 Project 的设计要求。不需要的一项可以省略。

| 温度 | 有效焦距 | 离焦量 | 焦点移动 |
| ---: | ---: | ---: | ---: |
| -20 °C | 100.737 mm | 0.024 mm | +0.086 mm |
| 20 °C | 100.746 mm | -0.062 mm | 0 |
| 60 °C | 100.754 mm | -0.149 mm | -0.087 mm |

离焦量是探测器到像的距离，像位于探测器后方时为正。焦点移动以 Project 自身的温度为基准，此处为 20 °C。铝导轨使平面后移的速度快于像的后移。三个温度下两项设计要求均满足，光斑半径为 25.0 µm，变化小于 0.1%。

## 给出膨胀系数

所有系数由你提供，单位为 1/K。OS Optics 不内置系数表，请查阅玻璃、反射镜基底和支撑材料的数据手册。

| 字段 | 膨胀的对象 |
| --- | --- |
| `material_cte_per_K` | 用该光学材料制成的所有元件 |
| `component_cte_per_K` | 整个元件，用于反射镜的基底或光阑的薄板 |
| `mount_cte_per_K` | 元件之间以及元件到观测平面的距离 |
| `spans` | 由另一种材料的隔圈决定的距离，例如 `{"from_id": "M1", "to_id": "M2", "cte_per_K": 1.3e-6}` |

支撑结构在元件位姿所指的点固定元件，透镜为第一面顶点，反射镜为反射面顶点。玻璃从该点向后方的空气间隔膨胀。

## 查看保持不变的部分

结果中的 `held_constant` 列出每个缺少数据的材料和元件，并说明原因。例如 `material_cte_per_K` 为空时仍会给出结果，同时注明玻璃尺寸未变。没有热光数据的玻璃保持原折射率，也会列出。

扫描假定整个系统温度均匀，不计算应力、胶合面弯曲和温度梯度。

## 读取结果

`temperatures` 的每一项给出各自的 `temperature_c`、`first_order`、`evaluation` 和 `problems`，不对所有温度给出总结论。退出码 0 表示每个温度都已算完。设计要求未满足不会改变退出码，请逐个温度查看。退出码 2 表示某个温度无法计算，原因见该温度的 `problems`。退出码 65 表示请求被拒绝，64 表示文件或用法错误。

`--projects-dir` 保存每个温度下膨胀后的 Project，可以像其他 Project 一样运行或打开。发生膨胀的目录透镜已不再是目录中的产品，会列在 `declared_copies` 中。

若光可能从两侧进入镜头，请查看 `light_direction.rule`。`ASSUMED` 表示没有光源能确定方向，后焦距和离焦量按元件列表的顺序计算。可在 `first_order` 中加入 `source_id` 指定光源。

Python 调用方式：

```python
import json
from pathlib import Path
from os_optics.local import project_at_temperature, thermal_sweep

project, request = (json.loads(Path(name).read_text(encoding="utf-8")) for name in ("project.json", "thermal.json"))
for state in thermal_sweep(project, request).states:
    print(state.temperature_c, state.first_order["efl_mm"], state.first_order["defocus_mm"])
hot = project_at_temperature(project, 60, request["expansion"]).project   # 普通的 Project
```

详见[膨胀模型与验证](../engine/THERMAL.md)及[其他分析](results.md)。
