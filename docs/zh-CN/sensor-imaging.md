# 传感器各处的成像质量

`sensor-imaging` 计算相机镜头在指定视场角下的 MTF、相对照度和畸变。镜片可以带有倾斜或偏心，
因此传感器左右两侧的结果可以不同。

## 计算几个视场

把以下请求保存为 `request.json`。权重表示各颜色在单位面积上的入射功率，空间频率取传感器上的 cycles/mm。

```json
{
  "observation_id": "sensor",
  "spectrum": [
    {"wavelength_nm": 486.13, "weight": 0.25},
    {"wavelength_nm": 587.56, "weight": 0.5},
    {"wavelength_nm": 656.27, "weight": 0.25}
  ],
  "reference_wavelength_nm": 587.56,
  "fields": [
    {"field_id": "axis", "angle_deg": 0},
    {"field_id": "right", "angle_deg": 5, "azimuth_deg": 0},
    {"field_id": "left", "angle_deg": 5, "azimuth_deg": 180}
  ],
  "frequencies_cyc_per_mm": [50],
  "pupil_samples": [65, 129, 257],
  "convergence": {"mtf_absolute": 0.005, "relative_illumination_absolute": 0.01}
}
```

`observation_id` 是代表传感器的观测面。项目里应有且只有一个孔径光阑，否则用 `stop_surface_id` 指定。
传感器倾斜时，用 `optical_axis` 给出镜头光轴。

```bash
os-optics project sensor-imaging project.json --request request.json > report.json
```

退出码 0 表示请求的 MTF、相对照度和畸变均已给出。退出码 2 会保留报告，并标出其中不可用的数值。焦距、F 数和几何结果各自带有状态，
不影响退出码。退出码 65 表示请求被拒绝，
64 表示文件或用法错误。对已保存的运行记录，使用
`os-optics results sensor-imaging run --request request.json`，此时请求被拒绝的退出码为 1。

Python 可以读取同一份文件完成相同计算。

```python
import json
from pathlib import Path
from os_optics.local import sensor_imaging

project, request = (json.loads(Path(name).read_text(encoding="utf-8")) for name in ("project.json", "request.json"))
report = sensor_imaging(project, request)
for row in report["positions"][0]["fields"]:
    mtf = row["mtf"][0]
    print(row["field_id"], mtf["meridional"].get("value"), mtf["sagittal"].get("value"), row["relative_illumination"].get("value"))
```

[完整示例](../../examples/sensor_imaging/evaluate.py)使用一支小镜头，其中一片带有倾斜和偏心。

## 选择采样

默认情况下，`pupil_samples` 可以填一档，也可以填最多六档，每档从 16 到 1025。用 `work_limits.levels` 和 `work_limits.pupil_samples` 调整这两项上限。在 `convergence` 中给出容差后，程序会逐档加密，数值稳定后才给出 `value`。

若只想在固定的采样密度下测量，省略 `convergence` 即可：

```json
"pupil_samples": [128]
```

此时读数在 `numerical.values` 中，原因标为 `CONVERGENCE_NOT_CHECKED`。它是该采样密度下的有效读数，但不能说明继续加密后会变化多少。
若多档密度中有一档得不到读数，该档的值为 `null`，`numerical.missing` 给出原因，命令的退出码为 2。
也可以只给出 `mtf_absolute` 或只给出 `relative_illumination_absolute`。

视场方向可以任意选取，默认每次请求最多 512 个（`work_limits.fields`）。不需要的计算可将 `mtf` 或 `relative_illumination` 设为 `false`。
`interface_loss` 和 `bulk_loss` 决定计入哪些损耗。

## 读取结果

- `meridional` 是沿视场方位的 MTF，`sagittal` 是与其垂直方向的 MTF。
- `relative_illumination` 以同一支镜头的轴上像点为基准。乘以 100 即得百分数。
- `distortion` 将主光线位置与 `f tan(angle)` 比较，焦距取镜头的实测值。设置
  `prescribed_focal_length_mm` 可另外给出与标称焦距的比较。
- `f_number` 是实测焦距与入瞳直径之比。两者都针对实际装配状态，包含倾斜和偏心。
  若需要居中镜头的数值，请计算不含这些误差的 Project。
- `extremes` 指出各项指标最差的视场。
- `geometry` 给出每片镜片和每个间隔的最薄与最厚处，并报告重叠。比较对象是镜面和光阑板，不包括镜片侧壁。

## 计入像素

MTF 只描述镜头。若要与相机的斜边测量结果比较，请加入传感器的像素参数：

```json
"detector": {"pixel_pitch_mm": [0.004, 0.004], "fill_factor": 0.8}
```

每个视场会增加 `sfr`，即两个方向上 MTF 与单个像素模糊的乘积。`sfr_at_nyquist` 是像素所能采样的最高频率处的响应，
`sfr50_frequency` 是响应降到一半时的频率。在该频率附近多取几个频率，可以更准确地定位它。
响应始终为正，图像对比度反转时也是如此。结果不含真实相机中的去马赛克、锐化等处理。

## 数值缺失时

每个缺失的数值都带有 `cause` 和 `reason`。

| `cause` | 含义 | 处理办法 |
| --- | --- | --- |
| `PHYSICAL` | 孔径或吸收体挡住了该视场的全部光线 | 修改镜头或视场 |
| `MODEL` | 缺少数据，例如玻璃的体损耗 | 补充数据，或将 `bulk_loss` 设为 `false`，按无损耗估算 |
| `NUMERICAL` | 各档光瞳采样尚未一致，或未作比较 | 在 `pupil_samples` 里加入更大的值，或参阅[选择采样](#选择采样) |

`MODEL` 和 `NUMERICAL` 都应视为未知，不能说明镜头不合格。原因 `PUPIL_SEARCH_OPEN` 表示镜头其他部位的光可能到达该点，
而搜索无法排除这种情况。提高光瞳采样密度不能解决。

## 比较不同的传感器位置

加入 `"sensor_shifts_mm": [-0.02, 0, 0.02]`。正值表示传感器远离镜头。报告的 `positions` 为每个位置保留一项，间距可以不等。
光线通常只追迹一次，增加位置对 MTF 的计算量影响很小。相对照度需要追迹到达每个位置的光线，但各位置共用搜索的起点。
两个位置之间有物体时，各位置会分别追迹。
将 `reuse_rays` 设为 `false`，可让所有位置都单独追迹。
若要查看弥散斑、波前或点扩散函数随离焦的变化，可使用[离焦成像分析](through-focus.md)。

## 普通评估中的视场角

`sensor-imaging` 和 `results geometric-psf --field-deg` 可以直接给出视场角。普通的
`project evaluate` 没有视场输入，此时视场角就是光源本身：将光源绕垂直于光束的轴转过视场角。
四元数 `[cos(t/2), 0, sin(t/2), 0]` 使光源向 `+x` 方向转过 `t`。同时横向移动光源，使其光轴经过入瞳中心。
这样光束的中心光线就是主光线，像面上的 `position_u_mm` 目标读出的就是视场点。

只横向移动光源而不转动，并不改变视场角。除镜头像差外，横移的平行光束仍会聚焦在轴上像点。
请把像面的孔径放大到能容纳离轴光束。光束未到达像面时没有读数，像面会报告 `OBSERVATION_NOT_REACHED`。
`readings` 预设不计算像面边界，因此即使已有读数，像面的 `quantity_state` 仍为 `NOT_COMPUTED`。

[视场角示例](../../examples/field_angle/evaluate.py)将本页镜头的光源转到 5° 和 10°，并把每个像高与 `f·tan(t)` 并列打印。
在 5° 时，它给出的像高与 `sensor-imaging` 相同。

## 供其他程序使用

加入 `"colour_evidence": true`，报告会在 `levels` 下列出每档光瞳采样中各颜色的透过光量、复数传递函数和投影照度。
这些是未经收敛判断的原始项，使用它们的程序需要自行检查收敛。示例会用这些项重新合成 MTF。
各字段和约定见[数据说明](../engine/SENSOR_IMAGING.md#data-for-another-program)。

本计算针对远处物体经折射面直接成像的光线，不含鬼像和散射光。
详见[模型与限制](../engine/SENSOR_IMAGING.md)及[其他分析](results.md)。
