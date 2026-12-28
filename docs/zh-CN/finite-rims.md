# 检查带平面平台的镜片

[用户指南](README.md) · [English](../en/finite-rims.md) · 简体中文

圆形镜片的一面可能在另一面的清孔边界之前就结束了。未声明平台时，外推轮廓后发现交叉，项目仍会拒算。
实体报告能显示同一点改按平面平台计算后，还剩多少玻璃。

## 在项目中声明平面平台

若图纸在半径 1.4599 mm 处标明平台，请在 `SURFACE_SEQUENCE` 模型的该面填写
`"edge_radius_mm": "1.4599"` 和 `"rim_finish": "FLAT"`。边缘必须包住清孔。
旋转对称轮廓到此结束，此后保持边缘处的高度，直到该段玻璃的外缘（两端较大的半径）。
胶合界面和组合元件中的成员也可以这样声明。

`project solids` 和 `project run` 都按此有限截面检查实体。光线打在轮廓边缘之外的平台上会被挡住。
报告保留外推比较值，`checked_clear_min_thickness_mm` 是按已声明平台计算的清孔内最小厚度。
每个面单独声明。未声明的面仍按保守方式比较，实体真正相交时仍会拒算。

## 读懂两个厚度值

运行 `os-optics project solids project.json`。对于两面轮廓终点不同的圆形单片，请查看
`elements[].gaps[].profile_comparison`。长度和坐标均使用元件局部坐标系，单位为毫米。

* `common_radius_mm` 给出两面都保留原始轮廓的最大半径。
* `at_untrimmed_minimum` 给出两面都外推时，在任一清孔内的最小厚度。请在**同一** `xy_mm` 位置比较
  `untrimmed_thickness_mm` 和 `platform_thickness_mm`。`beyond_edge` 列出越过边缘的轮廓。
* 间隔记录里的 `min_thickness_mm` 是整个有限截面的最薄值，可能出现在别处。

若 `SURFACES_INTERSECT` 原因为 `FINITE_BODY_INTERSECTION`，实体上存在负厚度。
若原因为 `PROFILE_EXTRAPOLATION`，默认检查发现轮廓在边缘之外发生交叉。两种错误都会让原项目拒算。

## 复核镜片边厚

取两个面的较小通光直径，计算镜片外缘的玻璃厚度占这个直径的比例。
装架镜片常见的参考范围为 4% 到 12%，验收时以图纸标注的限值为准。
带宽平台的非球面镜片边厚可能超过通光直径，几何形状仍然有效。

自建镜片的比例超过 35% 且不超过 150% 时，`EDGE_THICKNESS_IMPLAUSIBLE` 是 `INFO` 提示。
在 `project solids` 后加 `--edge-review-ratio 0.6` 可将提示起点调整到 60% 以上。
比例超过 150% 时，所有模型都会收到 `WARNING`，应复核单位、厚度和边缘尺寸。
通光孔径内的两面相交仍会触发 `SURFACES_INTERSECT` 错误。

## 检查明确指定的加工截面

假设组件 `E` 中有一片名为 `LENS` 的圆形单片，前面 `S1` 的轮廓到半径 1 mm 为止，后面延伸至 2 mm，
玻璃外半径也是 2 mm。可运行下列命令，将前面做成平面平台的结果与原判定比较。

```sh
os-optics project solids project.json --rim E/LENS S1 2 0 0
```

依次填入组件（独立元件省去 `/LENS`）、面、外**半径**、切向圆肩半径和 45° 倒角的径向宽度。
后两项为零时省去对应加工。命令保留原始 `status`，另给出 `rim_inspection`。
任一检查无效时退出码为 1。原项目保持不变。

若外半径扩大到 2.2 mm、前面加 0.02 mm 切向圆肩、两面都加 0.01 mm 倒角，可运行下列命令。

```sh
os-optics project solids project.json --rim E/LENS S1 2.2 0.02 0.01 --rim E/LENS S2 2.2 0 0.01
```

增大外半径时必须同时指定两面。圆肩须落在清孔之外、倒角之前。报告列出解出的切点与各段半径范围。
这些数值极值用于比较截面，无法单独证明加工公差合格或光线能通过。

## 对显式选择的平面平台追迹

对于两面均为居中圆形清孔的回转对称单片，若外半径不变且平台不倒圆，可生成独立引擎请求。
只选择单独声明了较小轮廓半径的那一面。

```python
from os_optics import ValidationRequest, validate
from os_optics.optical_solids import RimSpec, flat_rim_request

choices = {("E", "LENS"): {"S1": RimSpec(outer_radius_mm=2.0)}}
request = flat_rim_request("project.json", choices)
saved = request.model_dump_json()
result = validate(ValidationRequest.model_validate_json(saved))
```

独立元件使用 `("E", None)`。引擎生成请求前会重新检查全系统实体。清孔保持原状，平台挡光。
选中的面由 `profile_edge.explicit_flat` 标明，`request.project.revision_id` 记录所选配置的项目哈希。
请将请求与结果一起保存。结果只适用于本次明确选择，原项目仍按默认规则检查。
圆肩、倒角和扩大后的外径仅支持实体检查。支持范围与限制见[几何参考](../engine/FINITE_RIMS.md)。
