# 共轴相机的相对照度

`results radiometry` 计算均匀、非偏振的物方光源在像面形成的直接照度。它根据运行记录里的光学面重新追迹，
不沿用原光束的照明分布，也不按探测器有效区裁切。可以在芯片边缘外继续取样。

## 计算像面点值

把以下设置保存为 `profile.json`。每对光谱参数的第一列为真空波长，单位为 nm，第二列为辐亮度权重。
圆形前罩在首面顶点朝物方 1 mm 处。省略 `hood` 即可计算无前罩工况。

```json
{
  "radii_mm": [0, 1, 2],
  "spectrum": [[550, 1]],
  "half_angle_deg": 60,
  "hood": {"radius_mm": 3, "setback_mm": 1}
}
```

对观测面名为 `image` 的运行记录，可用以下命令将报告存到运行目录之外。

```bash
os-optics results radiometry run --monitor image --request profile.json --out acceptance.json
```

省略 `--out` 时，命令把完整报告写入标准输出。退出码 0 表示每个相对照度值均可用。
退出码 2 表示存在不可用的比值，报告仍会保留。退出码 1 表示分析请求被拒绝，64 表示文件或用法错误。

Python 查询可以读取同一份设置。

```python
import json
from pathlib import Path
from os_optics.results import load_run

profile = json.loads(Path("profile.json").read_text(encoding="utf-8"))
report = load_run("run").radiometry("image", profile)
for point in report["samples"]:
    ratio = point["relative_illumination"]
    print(point["radius_mm"], ratio.get("value"), ratio.get("reason"))
```

## 用有限宽圆环复核

若想用独立正向采样复核 2 mm 附近的点值，将 `radii_mm` 一项替换为
`"annuli_mm": [[0, 0.1], [1.95, 2.05]]`，保持光谱、前罩与照明半角不变。第一个圆盘提供轴区平均值，
第二项测量宽度为 0.1 mm 的环带。照度变化陡峭时，有限面积均值会与点值有差异。
命中数较少时，可按 2 的幂次增加 `samples_per_stratum`。

## 读取结果

- `acceptance` 为单位辐亮度对应的辐照度，单位为 sr。乘以单位为 W/(mm²·sr) 的辐亮度可得
  W/mm²。圆环均值乘以 `area_mm2` 得到积分接收量，单位为 mm²·sr。
- `geometric_acceptance`、`bulk_acceptance` 和 `interface_acceptance` 分开反映孔径遮挡、
  介质消光和表面透射的影响。`relative_illumination` 用光谱加权后的接收量除以轴上基准，
  单位为 `1`。将可用的比值乘以 100 即得百分数。
- `spectrum` 中的每个波长都要落在光路上各折射模型的有效波段 `valid_band_nm` 内。
  例如镜片标注的范围为 530–570 nm，即使原光源为 600 nm，也可以查询 550 nm。
  查询 600 nm 时，报告给出 `MODEL_WAVELENGTH_OUTSIDE_BAND`。两者混合时，`lines` 保留
  550 nm 的结果，加权值标为 `UNAVAILABLE`。若旧运行报告 `MODEL_BAND_NOT_RECORDED`，
  请使用原版光学元件目录重新运行项目，记录模型波段。
- 若求积点落入遮挡缝，程序会在局部重扫。`refined_nodes` 记录触发重扫的节点数。
  若仍有未解节点（`missed_nodes`），可增加 `chord_segments` 和 `boundary_iterations`。
- `DARK_AT_RESOLUTION` 表示两级采样都没有分辨出通光区。轴上基准缺失或为零时不报告比值。
  使用数据前请检查逐波长的 `lines` 和 `diagnostics`。两级分辨率的差不能保证捕获所有狭窄通光区。

模型限于共轴折射面和圆孔光阑，要求物方与像方环境介质相同。直接光线按顺序穿过各面一次。
若光线在到达像面前再次碰到已穿过的曲面，或被不透明平台、侧壁挡住，正向和逆向采样都会排除这条光线。
计算不含反射路径、散射光贡献、衍射和传感器响应。照明半角与镜头的设计半视场应分别指定。详见
[积分方法和限制](../engine/RADIOMETRY.md)及[其他运行查询](results.md)。
