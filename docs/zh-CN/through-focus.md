# 离焦成像质量

`through-focus-imaging` 计算像面前后移动时弥散斑、波前、点扩散函数和 MTF 的变化。
通常只需对镜头追迹一次，各个位置共用这批光线。

## 比较三个位置

先准备好运行目录和像面的 id，再将以下内容保存为 `request.json`：

```json
{
  "focus_offsets_mm": [-0.04, 0, 0.04],
  "imaging": {
    "polychromatic": true,
    "frequencies_cyc_per_mm": [0, 25, 50]
  }
}
```

```bash
os-optics project run project.json --out-dir run
os-optics results through-focus-imaging run --monitor sensor --request request.json > report.json
```

`focus_offsets_mm` 使像面沿自身法线移动。法线与光的传播方向一致时，正值表示远离镜头；法线朝向镜头时，正值表示靠近镜头。
法线方向见报告中的 `plane.normal`。

`imaging` 接受 [`results imaging`](results.md#其他光学分析) 的各项设置，并用于每个位置。省略时采用默认设置。

如果运行 Project 时使用了 `--catalog FILE`，这里也要加上同一选项。

退出码 0 表示所有位置都已完成分析。退出码 2 表示至少有一个位置被拒绝，其余位置的结果仍在报告中。

在 Python 中可直接计算，无需运行目录：

```python
import json
from pathlib import Path
from os_optics.local import EvaluationSession

project, request = (json.loads(Path(name).read_text(encoding="utf-8")) for name in ("project.json", "request.json"))
results = EvaluationSession().evaluate(project, outputs=("readings",)).results()
report = results.through_focus_imaging("sensor", request)
for position in report["positions"]:
    print(position["focus_offset_mm"], position["status"], position["execution"]["path"])
```

[完整示例](../../examples/through_focus/evaluate.py)比较一个小镜头在三个像面位置的成像，其中一片镜片带有倾斜和偏心。
同一目录下有对应的 Project、请求和[结果摘要](../../examples/through_focus/summary.json)。

## 读取结果

`positions` 的每一项都在 `analysis` 中给出完整的成像分析。与使用 `results imaging` 时一样，取用数值前先查看 `state` 和
`convergence`。

`execution.path` 说明光线的来源：

| `path` | 含义 |
| --- | --- |
| `NOMINAL` | 运行中原有的像面位置，偏移为 0 |
| `SHARED` | 沿用同一批光线，延伸到新位置 |
| `RETRACED` | 对镜头重新追迹，原因见 `execution.reasons` |

新位置与原像面之间若有保护玻璃、滤光片或挡板等物体，就会重新追迹。结果同样有效，只是耗时更长。
若要让每个位置都重新追迹，在请求中加入 `"reuse_rays": false`。

偏移量的间距可以不等，顺序不限。若只需固定采样下的一次测量，在 `imaging` 中设置 `launch_grid` 和 `"convergence": false`。

## 多视场与密集光瞳

默认一次请求最多可在 `fields` 中指定 32 个视场（`imaging.work_limits.fields`）。视场更多时，可以省略 `fields`，分析运行中到达该面的所有光束光源；也可以分成几次请求，
各次只改变 `fields`。分批时应在每次请求中写明波长、权重和空间频率，最后在所有批次中找出最差视场。

`launch_grid` 默认最大为 256。用 `imaging.work_limits.launch_grid` 可提高上限。若要计算数百个视场方向，可以使用
[传感器成像分析](sensor-imaging.md)的 `sensor_shifts_mm`，其位移沿镜头光轴方向。在示例镜头上，两种方法的 MTF 相差约 0.001。
若关注 MTF 的绝对值，优先使用传感器成像分析：它直接在传感器面上计算。

详见[模型、光线共用条件与限制](../engine/THROUGH_FOCUS.md)。
