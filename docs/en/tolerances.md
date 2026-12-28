# Map optical tolerances to Project edits

[User guide](README.md) · English · [简体中文](../zh-CN/tolerances.md)

Start each trial from the **same nominal Project**. Choose a signed offset Δ, apply the operations
together and evaluate the same quantities. A `transform` adds a displacement or turn. A `set_value`
operation writes the **new absolute value**, usually the nominal value plus Δ.

## Move a component

To increase the separation of the two lenses in the [beam expander](getting-started.md) by
0.02 mm, put this list in `ops.json`. L2 faces backwards. Its local −Z points along design +X,
so the local offset is **−0.02 mm**. Only L2 moves. The output plane stays in place.

```json
[{"op":"transform","selector":{"ids":["L2"]},"frame":{"component":"L2"},"translation_mm":[0,0,-0.02]}]
```

```bash
os-optics project example --kind beam_expander > nominal.json
os-optics project update nominal.json --ops ops.json -o trial.json --require-check
os-optics project run trial.json --out-dir run-trial
os-optics results targets run-trial
```

Use the component ID in both `selector.ids` and `frame.component`. The frame determines the
axes of the offset. For a displacement in design coordinates, use `"frame":"design"`.

| Perturbation | Fields of `transform` | Units and convention |
| --- | --- | --- |
| Decenter | `translation_mm: [Δ,0,0]` or `[0,Δ,0]` | mm along local X or Y, transverse to local Z |
| Axial spacing | `translation_mm: [0,0,Δ]` | mm along local Z. Select the downstream group together to preserve its internal gaps. |
| Tilt | `rotation: {"axis":[0,1,0],"angle_deg":Δ}` and `pivot: {"component":"L2"}` | Right-hand degrees about local Y through L2's origin. Use `[1,0,0]` for local X. Convert mrad by multiplying by `180/(1000π)`. |

For an absolute pose, give `set_component_pose` the `instance_id` and specify `position_mm`,
an orientation, or both in the design frame. Use one orientation form, either `quaternion_wxyz`
(active Hamilton rotation) or `"rotation":{"axis":[0,1,0],"angle_deg":0.02}`. An absolute angle
of zero sets the identity orientation. For a relative tilt, apply `transform` once to the
nominal pose. A zero tilt preserves that pose. Successive local turns use the axes left by
the previous turn. A surface's `aperture_center_mm` shifts only its clear aperture.

To move an attached observation plane relative to its component, select only the plane in
`selector.ids` and set `frame.component` to its `device_instance_id`. Zero displacement and
zero tilt preserve its exact local pose. If you also select the component, the plane follows
it and keeps the same local pose.

## Change a prescription

The [tested objective](../../tests/test_tolerance_perturbations.py) has a declared `SURFACE_SEQUENCE`
with five surfaces. Read the current value with `os-optics project get PROJECT ADDRESS` or
`json_api.read_project_value` (`from os_optics.local import json_api`).
Use the returned `write_address` in `set_value`. For a catalog
model, first make a declared copy with `project model-from-catalog`, `add_optical_model` and
`set_component_model`. A shared model or material edit affects every component that uses that ID.
Give a single perturbed part its own definition when needed.

| Perturbation | Address in the example | Offset and reference |
| --- | --- | --- |
| Element thickness | `optical_models/objective/model/surfaces/S3/vertex_z_mm` and the same field on S4 and S5 | Add Δ mm along local +Z to all three vertices. S2 stays fixed. Only the S2–S3 glass interval grows, from 2.50 to 2.52 mm for Δ = 0.02. |
| Internal air gap | `optical_models/objective/model/surfaces/S4/vertex_z_mm` and S5's `vertex_z_mm` | Add Δ mm along local +Z to both. The S3–S4 air gap grows from 12 to 12.02 mm while the S4–S5 thickness stays 4.5 mm. |
| Signed surface radius | `optical_models/objective/model/surfaces/S2/radius_mm` | Add Δ mm to the signed radius. Positive puts the centre toward local +Z. Here −44.64 + 0.02 = −44.62 mm. |
| Material index | `model_materials/FLINT/dispersion/refractive_index` | Dimensionless scalar for `CONSTANT_INDEX`, independent of pose. Here 1.7174 + 0.0002 = 1.7176. |
| Tabulated index | `model_materials/FLINT/dispersion/refractive_index/1` | In the `TABULATED` variant, add dimensionless Δ to the second node (632.8 nm). Keep wavelengths fixed. The interpolated curve also changes between nodes. |
| Declared surface figure | `optical_models/objective/model/surfaces/S5/sag/terms/0/value_mm` | In the Zernike or XY variant, add Δ mm of local Z sag coefficient to the first term. Keep the local X/Y axes, normalization radius and polynomial basis fixed. |

For the air gap, send both edits in **one** list. The original vertices are 20.5 and 25 mm.

```json
[
  {"op":"set_value","address":"optical_models/objective/model/surfaces/S4/vertex_z_mm","value":"20.52"},
  {"op":"set_value","address":"optical_models/objective/model/surfaces/S5/vertex_z_mm","value":"25.02"}
]
```

## Check the mapping and its limits

For every row, **zero offset reproduces the nominal `project_hash` and result**. Use zero translation
or zero degrees for relative edits, and the original field values for absolute edits. Keep the engine,
catalog, configuration and requested outputs fixed. Check `changed: false` in `json_api.update_project`
and compare `identity.result_hash` and the readings from `json_api.evaluate_project`. A nonzero trial
should change the intended parameter. Check the quantity's validity before interpreting a change in it.

There is no generic Δn field for a Sellmeier law. Supply a justified dispersion model.
An RMS or peak-to-valley specification alone cannot define a surface. There is no direct mapping for
an arbitrary measured error map or an automatic random figure error. The [supported sag models](../engine/PHYSICS_SCOPE.md)
need explicit coefficients, such as Noll Z4 with RMS normalization or an XY quadratic term.
Each additional physical error model needs independent validation.

For sampling and compensation see the [Kit study guide](https://github.com/JunLin615/os-optics-kit/blob/main/docs/en/studies.md).
Its [refocus case](https://github.com/JunLin615/os-optics-kit/blob/main/cases/expansion-focus/studies/tolerance_expander_refocus.json)
varies L2 along local Z and compensates with the focus plane along design X.
The [mirror case](https://github.com/JunLin615/os-optics-kit/blob/main/cases/mirror-alignment/studies/tolerance_alignment_compensated.json)
tilts M1 about its local Y and X axes through its origin.

## Draw a surface figure on a nominal lens

For each trial, choose the shape of the error as well as its size. On S4 of
the objective above, start with the nominal sphere of radius 52 mm. To add
200 nm peak-to-valley (PV) defocus on its full centered 9 mm radius disk,
use this operation in the update list.

    {"op":"set_value","address":"optical_models/objective/model/surfaces/S4/sag",
     "value":{"kind":"ZERNIKE","indexing":"FRINGE","normalization":"PEAK_UNIT",
              "normalization_radius_mm":"9","terms":[{"index":4,"value_mm":"0.0001"}]}}

Fringe Z4 adds `c (2ρ² − 1)` along local +Z, with ρ the radius divided by 9 mm.
For a signed draw of p nm, set `c = p / 2000000` mm. Center and edge
departures are −c and +c. The surface PV is 2|c| and RMS is |c|/√3 over that
disk. These are sag errors, before any conversion to wavefront error.
A zero draw restores the sphere. The [test](../../tests/test_tolerance_perturbations.py)
checks both departures and the changed traced beam radius.

The operation replaces the entire `sag` field. Preserve a pre-existing nominal
Zernike figure by summing coefficients in the same basis and radius first.
The tracer adds the result to the base radius, conic and asphere. A cylinder,
axicon, biconic or toroid cannot take this addition directly. Recompute PV and
RMS over the actual clear area for other shapes, apertures or obscurations.

## Read a surface specification

A declared or catalog surface can carry a `surface_quality` object such as
`{"scratch_dig":"40-20","roughness_ra_nm":"1","roughness_rq_nm":"1.3","basis":"Drawing A, polished surface limits"}`.
Use `iso_10110_5` for a drawing's literal 5/ callout. Ra and Rq are arithmetic
mean and RMS roughness in nm. Record the applicable standard, bandwidth and
measurement or limit basis when known. Read the declaration in the full part
document or with `os-optics project get PROJECT components/OBJ/model/surfaces/S4/surface_quality`.
The Engine preserves these declarations without inferring figure, scatter or compliance.
