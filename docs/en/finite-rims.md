# Check a lens with a flat rim

[User guide](README.md) · English · [简体中文](../zh-CN/finite-rims.md)

A round lens can have a polished face that ends before the opposite clear aperture.
Without an explicit finish, the Project check refuses a crossing there.
The report shows whether a flat rim would leave glass at the same point.

## Declare a sharp platform in the Project

On the selected surface of a `SURFACE_SEQUENCE` model, set `"edge_radius_mm": "1.4599"`
and `"rim_finish": "FLAT"` when the drawing specifies a platform starting at 1.4599 mm.
The edge must contain the clear aperture. The rotational profile ends there and its height
stays constant to the glass outline, given by the larger edge across each glass interval.
This works on a cemented interface and on a member of a compound component.

Both `project solids` and `project run` check that finite section. Rays hitting the platform
outside the profile edge are blocked. The report retains the untrimmed comparison and gives
`checked_clear_min_thickness_mm` for the declared finish. Check each face separately. An
undeclared face keeps the conservative comparison and a real crossing still refuses the run.

## Read the two thicknesses

Run `os-optics project solids project.json`. For a round singlet with different profile ends, look in
`elements[].gaps[].profile_comparison`. Distances and coordinates use millimetres in the element frame.

* `common_radius_mm` is the last radius at which both profiles are present.
* `at_untrimmed_minimum` gives the minimum over either clear aperture when both profiles are extended.
  Compare `untrimmed_thickness_mm` with `platform_thickness_mm` **at the same** `xy_mm`.
  `beyond_edge` lists the profiles extended past their edges.
* `min_thickness_mm` on the gap is the minimum over the whole finite section. It can occur elsewhere.

A `SURFACES_INTERSECT` finding with reason `FINITE_BODY_INTERSECTION` identifies negative thickness on the
body. With `PROFILE_EXTRAPOLATION`, the default check found a crossing beyond a profile edge.
Either error refuses the original Project.

## Review the edge thickness

Compare the glass thickness at the outline with the smaller clear diameter of the two faces.
For a mounted lens, 4% to 12% is a typical range. Use the limits on the drawing for acceptance.
A wide flange can make a sound asphere thicker at the edge than its clear diameter.

For your own lens, `EDGE_THICKNESS_IMPLAUSIBLE` is an `INFO` finding above 35% through 150%.
Use `--edge-review-ratio 0.6` with `project solids` to start review above 60% instead.
Above 150% any model gets a `WARNING`. Check the units, thicknesses and edge dimensions.
A crossing inside the clear aperture still gives a `SURFACES_INTERSECT` error.

## Check a specified finish

Suppose component `E` contains a round singlet named `LENS`. Its front profile `S1` ends at 1 mm,
its rear face reaches 2 mm and the glass radius is 2 mm. To compare a flat front rim with the original check, run

```sh
os-optics project solids project.json --rim E/LENS S1 2 0 0
```

Give the component (omit `/LENS` for a single component), surface, outer **radius**, tangent shoulder radius
and radial width of a 45° bevel. A zero omits that finish. The command reports the original `status`
and a separate `rim_inspection`. It exits 1 if either check is invalid. The Project stays unchanged.

For a new radius of 2.2 mm, a 0.02 mm tangent shoulder on the front and a 0.01 mm bevel on both sides, run

```sh
os-optics project solids project.json --rim E/LENS S1 2.2 0.02 0.01 --rim E/LENS S2 2.2 0 0.01
```

Enlarging the outline needs both faces. A shoulder must fit outside the clear aperture and before the bevel.
The comparison lists the resolved tangencies and each radial interval. These searches provide numerical extrema.
They do not certify a process tolerance or prove that a ray clears the lens.

## Trace an explicitly selected flat rim

For a round, two-surface singlet with centred circular apertures, a sharp flat platform at the existing
outer radius can be evaluated in a separate Engine request. Select only the face with the smaller stated edge.

```python
from os_optics import ValidationRequest, validate
from os_optics.optical_solids import RimSpec, flat_rim_request

choices = {("E", "LENS"): {"S1": RimSpec(outer_radius_mm=2.0)}}
request = flat_rim_request("project.json", choices)
saved = request.model_dump_json()
result = validate(ValidationRequest.model_validate_json(saved))
```

Use `("E", None)` for a single component. The Engine rechecks the whole system before creating the request.
It keeps the clear apertures and blocks light on the platform. The selected surfaces carry
`profile_edge.explicit_flat` and `request.project.revision_id` records the configured Project hash.
Keep the request with the result. It represents this choice only. The ordinary Project still uses its default check.
Rounded shoulders, bevels and larger outlines are available for inspection only.
See the [geometry reference](../engine/FINITE_RIMS.md) for supported inputs and limitations.
