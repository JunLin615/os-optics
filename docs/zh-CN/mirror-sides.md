# 选择有限镜面的反射侧

[用户指南](README.md) · [English](../en/mirror-sides.md) · 简体中文

光线穿过贯通孔时，从**空气侧**照到孔壁。光线在实体材料中传播时，从**材料侧**照到同一孔壁。
两种情况都可以直接指定反射侧，无需反转三角形顶点顺序或移动孔壁。

## 选择反射侧

在表面或面片组上设置 `traced` 为 `REFLECTED`，在同一条记录中选择以下字段。

| 工程模型和记录 | `reflective_side` 默认值 | 另一侧 | 选 `BOTH` 后两侧分别指定镀膜 |
| --- | --- | --- | --- |
| `SURFACE_SET.surfaces[]` | `FRONT`，法线指向的正面 | `BACK`，背面 | 正面用 `coating_id`，背面用 `back_coating_id` |
| `FACET_SOLID.facet_groups[]` | `INSIDE`，材料侧 | `OUTSIDE`，空气侧 | 材料侧用 `coating_id`，空气侧用 `outside_coating_id` |

如果三角形 8、9 构成孔壁，想反射孔内空气中的光线，可这样填写面片组。

```json
{"triangles":[8,9],"traced":"REFLECTED","reflective_side":"OUTSIDE","coating_id":"WALL"}
```

如果镜条两侧镀膜不同，可在独立定位的表面上填写以下字段。

```json
{"traced":"REFLECTED","reflective_side":"BOTH","coating_id":"BRIGHT","back_coating_id":"DARK"}
```

引用的镀膜在 `model_coatings` 中声明。所有启用且未单独指定镀膜的反射侧共用 `coating_id`，
省略该字段时按理想镜面计算。只有 `BOTH` 允许第二种镀膜。各镀膜分别提供功率系数、相位、波长范围和入射角范围。
几何位置、两侧介质和有限口径保持原值。

## 核对光路和功率

* 光线从未启用的一侧入射时，在该处终止并标记为 `BLOCKED_BY_BACK_SIDE`。若需模拟全吸收膜，
  将其反射率和透射率都设为零。将面片组设为 `ABSORBED` 可让两侧都吸收。
* 镜面仅追迹反射分支。功率账本中的 `UNTRACED_TRANSMISSION` 表示膜层透射但未追迹的功率，
  `COATING_ABSORPTION` 记录其余损耗。折射面可用 `TRANSMITTED`。若要同时追迹反射和透射，
  可在独立定位的界面上设置 `TRANSMITTED_AND_REFLECTED`。
* 运行摘要的 `element_models[].mirror_sides` 记录显式指定的反射侧。两侧镀膜独立时，
  入射线段的 `mirror_incidence_side` 标出使用的响应，正侧表示正面或空气侧，负侧表示背面或材料侧。
  也可在查看器的表面详情或反射面片组中核对显式设置。
* 检查通道时，可让两组光线依次以相反的顺序击中两面孔壁，比较出射方向和功率。
  两个相互垂直的理想平面各反射一次后，两个横向方向分量都应反号。
  如果每面反射率为 90%，且没有其他损耗，则出射功率应为入射功率的 81%。

探测面和功率账本的读法见[结果说明](results.md)。
