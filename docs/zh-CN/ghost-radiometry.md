# 测量传感器上的鬼像功率

在 [results ghosts](results.md) 请求里提供 `radiometry`，可以同时查看最亮像元和矩形传感器上的鬼像总功率。省略该项时，原有光束分析仍会给出相对主像功率、焦点、辐照度和未列出鬼像的功率上界。

## 设置照明和探测器

下面的例子假定第一道折射面是 `W/S1`，观测面是 `sensor`。请使用运行结果中光路记录的完整面 ID。将请求保存为 `ghosts.json`。示例只取 16 个位置，便于用小型平板检查计算。分析细像元图像时需要增加采样数和追迹预算。

```json
{
  "max_bounce_order": 2,
  "radiometry": {
    "first_surface_id": "W/S1",
    "sample_count": 16,
    "polarization": "UNPOLARIZED_JONES",
    "sensor_reflectance": 0.05,
    "detector": {"pixel_count": [32, 32], "pixel_pitch_mm": [1, 1]}
  }
}
```

```bash
os-optics results ghosts run --monitor sensor --request ghosts.json
```

分析沿用各光源的方向、功率和光谱，用垂直于光轴的均匀准直圆束替代高斯分布。默认半径覆盖首面清孔的投影。手动指定 `launch_radius_mm` 时，圆束可能只照亮部分清孔。报告中的投影面积只统计实际照到清孔的部分，首面前的遮挡仍然有效。不同视场分别计算。若指定 `wavelengths_nm`，每个波长都须在各选定光源中唯一匹配一条不同的谱线，允许偏差为 0.000001 nm。可在 `selected_wavelengths_nm` 查看实际谱线。各谱线保留原始功率。

传感器取观测面有效口径和像元阵列的交集，其余区域吸光。按观测面的 `[u, v]` 顺序给出像元数和间距。`center_uv_mm` 默认为观测面原点。像元编号从 0 开始，每个像元包含坐标较小的一侧边界，排除较大的一侧。统计量是反射与光电转换前落入整个像元的功率，填充率、量子效率和电子响应不参与计算。观测面的接收角限制计入的入射功率，接收角外落在传感器上的光仍可反射。

## 读取两种归一化结果

- `first_surface` 按到达指定清孔、尚未在该面反射或透射的功率归一。
- 在 `radiometry` 内加入 `"stop_surface_id": "A/stop"` 可查看 `direct_stop`。指定下游的实体光阑或带清孔的折射面。只保留无反射支路能到达该开口的初始位置。分子和分母使用相同位置，光阑前产生的鬼像也按此筛选。分母仍取这些位置的首面入射功率。

在 `arrays["SRC#0.radiometry"]` 查看光源 `SRC` 的第一条谱线，在 `arrays["SRC.radiometry"]` 查看选定谱线的合成结果。每种口径下，`window_ppm` 统计传感器上的鬼像积分，`peak_pixel_ppm` 统计最亮像元。两者都除以 `incident_W`，再乘一百万。主像功率单列在 `primary_window_W`。求峰值时先在每个像元内累加所有光路、谱线和偏振分量的功率。用 `by_order` 查看纯二反，用 `paths` 区分各反射面组合。传感器反射和全内反射各计一次。`max_listed` 只限制光路表的行数。选定光谱合成后若存在峰值，`at_source_peak_W` 给出每条谱线、每阶或每条光路在同一个 `source_peak_pixel_uv` 上贡献的功率。可用逐谱线之和复核该峰值，也可将所列光路的贡献与 `unlisted_at_source_peak_W` 相加。各条光路的 `peak_pixel_W` 可能位于不同像元。

## 对照膜系

明确给出 `sensor_reflectance`，可用恒定功率反射率（0 表示无回返），也可用 S/P 膜表。对照不同膜系时，`radiometry.coatings` 的每一项都要指定 `surface_id`，并分别给出 `from_positive`、`from_negative` 的常数或表格响应。入射侧由面法线定义。各表按真空波长（nm）和实际入射介质中的角度（度）查值。

每个膜厚工况都要提供该厚度下的双向响应。`thickness_scale` 可记录相对名义厚度的比例，计算时不会据此缩放 R 或 T。在各谱线的 `components[].coating_ranges` 中查看实际入射角与 S/P 系数范围。余量 A 为 1 − R − T。传感器只给出常数反射率时，适用波段为 100–20000 nm，未反射的光全部视为损失。若使用膜表，透射出传感器的功率不再追踪。在 `components[].power_by_sink_W` 查看传感器余量、透射、膜层和介质体吸收，以及未继续追迹的反射功率。`SOURCE_JONES` 沿用光源偏振。`UNPOLARIZED_JONES` 在每个位置以相等功率发射两个正交偏振态。替换膜表后采用裸界面的相位，传感器按 s、p 物理相位相同处理。膜表若另有空气等效适用角域，模型会用斯涅尔不变量检查该范围。膜表系数本身仍按实际入射介质中的角度给出。

## 检查适用范围

本分析支持各向同性介质的镜面反射与折射、光阑、吸收面和观测面。缺少体吸收数据、响应越域、镀膜面的全内反射未经表征或追迹预算耗尽时，受影响的结果及其光谱合计均不出数。查看 `failures` 和 `execution` 了解原因。没有入射样本可供归一化时会报告 `NO_INCIDENT_SAMPLES`。反射支路的相对功率下限按该样本单一偏振分量的初始功率计算。`max_paths` 限制折射面产生的反射分支数，`max_trace_steps` 覆盖本次查询全部视场、波长、偏振分量与采样位置。

有限采样的计算值带有 `value_basis.kind = ESTIMATE` 和 `state = UNKNOWN`，不能据此断言满足连续域阈值。启用 `convergence` 可比较 Sobol 序列前半段和全部样本的结果。应增加采样数、更换种子并检查相邻视场角。点采样直方图可能漏掉窄峰，无法保证连续域上界或量产表现。本模型不计衍射、漫散射、像元微透镜和不同路径间的干涉。
