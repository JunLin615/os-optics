# Choose the reflecting side of a finite mirror

[User guide](README.md) · English · [简体中文](../zh-CN/mirror-sides.md)

A ray in a through-hole in a solid reaches the wall **from air**. A ray in the solid reaches that same wall
**from the material**. Choose the side that carries the mirror without reversing the triangles or moving the wall.

## Select the side

Set `traced` to `REFLECTED` on the surface or facet group. The following optional fields belong to that same record.

| Project model and record | Default `reflective_side` | Opposite side | Different coatings with `BOTH` |
| --- | --- | --- | --- |
| `SURFACE_SET.surfaces[]` | `FRONT`, towards the surface normal | `BACK` | `coating_id` on the front and `back_coating_id` on the back |
| `FACET_SOLID.facet_groups[]` | `INSIDE`, in the material | `OUTSIDE`, in air | `coating_id` inside and `outside_coating_id` outside |

For an air-facing wall, a facet group containing triangles 8 and 9 can read

```json
{"triangles":[8,9],"traced":"REFLECTED","reflective_side":"OUTSIDE","coating_id":"WALL"}
```

For a strip with different films on its two sides, use these fields on a posed surface

```json
{"traced":"REFLECTED","reflective_side":"BOTH","coating_id":"BRIGHT","back_coating_id":"DARK"}
```

Declare the referenced coatings in `model_coatings`. The base `coating_id` applies to every active side without
an override. Omitting it gives ideal reflection there. A second coating requires `BOTH`. Each coating supplies
its own powers, phases and ranges of wavelength and incidence angle. The geometry, media and finite aperture stay fixed.

## Check the light path and power

* A hit on the inactive side stops at `BLOCKED_BY_BACK_SIDE`. For a coating that actually absorbs light, set
  its reflected and transmitted powers to zero. An `ABSORBED` facet group blackens both sides.
* A mirror follows only the reflected light. Inspect `UNTRACED_TRANSMISSION` for power transmitted by the coating
  and `COATING_ABSORPTION` for the remainder. For a refracting face use `TRANSMITTED`. To trace both branches
  at an interface, use a posed `TRANSMITTED_AND_REFLECTED` surface.
* Check `element_models[].mirror_sides` in the run summary for explicitly selected sides. With separate coatings,
  `mirror_incidence_side` on the incident ray segment identifies the response. Positive means front or outside,
  negative means back or inside. The viewer lists explicit choices under surface details or mirror facet groups.
* To check a channel, launch rays that meet the two walls in opposite orders and compare their returning directions
  and powers. Two ideal flat reflections from perpendicular walls reverse both transverse direction components.
  If each coating reflects 90% and no other losses occur, the surviving power is 81% of the incident power.

See [Reading results](results.md) for interpreting the detector and power budget.
