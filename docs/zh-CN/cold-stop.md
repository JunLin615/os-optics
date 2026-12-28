# 镜头与制冷探测器的冷光阑匹配

制冷红外探测器通过冷屏的开口（即冷光阑）观察外界。`cold-stop` 给出镜头出瞳的位置、探测器在出瞳周围看到多少暖区，以及冷光阑切掉多少光束。

## 描述探测器

Project 中需要把冷光阑建成光阑面，把探测器建成观察面。杜瓦窗口和冷滤光片会移动出瞳，请作为平板一并建入。将探测器图纸上的数据保存为 `request.json`。

```json
{
  "interface": {
    "observation_id": "fpa",
    "cold_stop": {
      "surface_id": "COLDSTOP/stop",
      "opening_diameter_mm": 3.6,
      "opening_tolerance_mm": [0.05, 0.10],
      "axial_tolerance_mm": 0.05
    },
    "cold_shield_height": {"value_mm": 10.8, "datum": "COLD_STOP", "tolerance_mm": 0.2},
    "layers": [{"role": "WINDOW", "surface_ids": ["WINDOW/S1", "WINDOW/S2"]}],
    "detector": {"pixel_pitch_mm": [0.015, 0.015], "pixel_count": [320, 256]}
  },
  "wavelength_nm": 4000,
  "stop_surface_id": "STOP/stop",
  "convergence_absolute": 0.002
}
```

`stop_surface_id` 指定镜头自身的孔径光阑。省略时，引擎取除冷光阑外唯一的光阑面；若没有，则取对轴上光束限制最严的面。两个面限制程度相同时，需要由你指定。

不同图纸的冷屏高度起点不同，因此 `datum` 没有默认值。以冷滤光片、最后一片镜面或法兰为起点时，请在 `datum_surface_id` 中写明对应的面，否则该高度只记录、不核对。

```bash
os-optics project cold-stop project.json --request request.json > report.json
```

退出码 0 表示所有数值均已给出。退出码 2 仍输出报告，并标明未知或未达到收敛容差的数值。退出码 65 表示请求被拒绝，64 表示文件或用法错误。

如需扩大分析规模，请在请求中设置 `work_limits`。例如，设置
`"work_limits": {"detector_points": 400}` 后即可使用 `"point_grid": [20, 20]`。
其他上限包括 `direction_samples`、`refinements`、`layers` 和 `faces_per_layer`。
每次加密都会使网格面积增至四倍。详见[采样开销](../engine/COLD_STOP.md#sampling-cost)。

## 查看匹配结果

| 量 | 含义 |
| --- | --- |
| `exit_pupil_distance`、`exit_pupil_diameter` | 出瞳到探测器的距离（朝镜头为正）和出瞳直径 |
| `exit_pupil_beyond_cold_stop` | 出瞳比冷光阑远多少，负值表示出瞳更靠近探测器 |
| `cold_stop_efficiency` | 透过冷光阑看到的方向中，来自景物的份额。小于 1 说明探测器看到了暖区 |
| `cold_stop_fill_ratio` | 光束通过冷光阑的份额。小于 1 说明冷光阑切光 |
| `beam_over_opening_area` | 轴上光束与开口的面积比。焦比乘开口直径等于冷光阑距离时为 1 |

两个份额对应相反的问题：开口过大时效率下降，开口过小时通过份额下降。若镜头本来就以冷光阑作为孔径光阑，通过份额小于 1 是设计意图。

这两个量取探测器上九个像元（含四角）中的最差值，各点结果列在 `arrays.configurations[].points`。可用 `point_grid` 或 `points_uv_mm` 另选位置。给出开口或位置公差后，以 `_within_tolerance` 结尾的量为各极限情况中的最差值。

## 检查变焦镜头

含多个构型的 Project 会逐一检查。`exit_pupil_drift` 是出瞳移动的范围，`arrays.across_configurations` 按各项指标列出最差构型。只检查一个构型时加上 `--configuration ID`。

```python
from os_optics.local import cold_stop

analysis = cold_stop(project, request)
print(analysis.quantity("exit_pupil_drift").value)
print(analysis.arrays["across_configurations"]["worst_configuration"])
```

[完整示例](../../examples/cold_stop/evaluate.py)构建了一个中波二次成像镜头，中继镜有两个位置。

## 未包含的内容

分析只追迹单一波长下穿过折射面的直接光，不计镜片和窗口的自身辐射、探测器的反射像（冷反射）和散射光，也不计算噪声。含反射镜的光路会被拒绝。详见[模型与限制](../engine/COLD_STOP.md)。
