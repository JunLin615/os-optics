# Finite circular lens rims

[User guide](../en/finite-rims.md) · [中文指南](../zh-CN/finite-rims.md) ·
[Regression tests](../../tests/test_finite_rims.py)

## Three different questions

The ordinary [solid check](../../src/os_optics/optical_solids/checks.py) records the untrimmed
profiles over the clear aperture of **either** surface. The body itself holds each profile at its own
edge height out to the glass outline. For a round glass gap with different face extents,
`profile_comparison` preserves the shared profile domain and the finite radial intervals.
`clear_aperture_min_thickness_mm` always retains the untrimmed measurement.
The physical thickness at its location is distinct from the minimum over the whole glass.

1. `PROFILE_EXTRAPOLATION` explains a refusal beyond a face edge. An unselected face still undergoes
   this test even when the other face has an explicit finish.
2. `FINITE_BODY_INTERSECTION` identifies an actual negative section. The same thickness tolerance
   applies to each interval. A knife edge keeps its warning.
3. A positive section says nothing about a particular ray. Only a trace establishes the ray's fate.
   An independent request can trace a selected flat platform at the existing glass radius.
   A Project can also declare `rim_finish: "FLAT"` on a rotational surface with its own
   `edge_radius_mm`. The default check then applies the finite section on this face alone.
   The same declaration compiles to `profile_edge.explicit_flat`. The Project hash covers
   the declaration. Other faces retain their own settings.

The native declaration uses the existing glass outline of the face. Each adjacent glass
interval reaches the larger of its two edges, including at a cemented interface. The opaque
platform extends to the widest of those intervals. There must be glass beyond the stated
edge. A shoulder, bevel or change in outline is a separate inspection choice. A sequential
file cannot state the Project's explicit finish and the exporter refuses the unsupported field.

## Construction and units

[`RimSpec`, `with_rims` and `rim_section`](../../src/os_optics/optical_solids/rim.py) accept round
two-face singlets. Explicit finishing requires centred circular clear apertures without holes.
The radial profile is the [same analytical profile](../../src/os_optics/optical_solids/bodies.py) the
body already uses. No display mesh enters the section. All lengths use mm.
A normalized XY polynomial with exactly two equal weights A on x² and y² contributes
`A / normalization_radius_mm²` to the physical quadratic coefficient. This [radial term](../../src/os_optics/optics/radial.py)
uses the same meridian checks as the equivalent parabola. Unequal weights and additional
XY terms keep the general two-dimensional checks.

* In element coordinates, let p be a face's original edge, z(r) its height including the vertex,
  and R the requested shoulder radius. The sharp platform level is z(p).
  At the conic domain edge the [profile](../../src/os_optics/optical_view/surface_mesh.py)
  treats a dimensionless radicand within `8 * ulp(1.0)` of zero as zero for both height and normal.
  A more negative radicand makes the endpoint undefined and the solid invalid. The contact
  tolerance in millimetres applies only after the faces exist.
* Let s be the sign of the terminal slope and n the +Z-side unit normal at radius r.
  The tangent point a solves `z(a) + s R (1 - n_z(a)) = z(p)`. It must lie at or beyond the clear
  radius. The horizontal tangency is at `b = a + R |n_x(a)|`, with `a < p < b`.
  The arc centre in the meridian is `(b, z(p) - s R)`.
  Its height is `center_z_mm + sign * sqrt(R² - (r - b)²)`. A missing bracket, undefined normal,
  zero terminal slope or insufficient land is refused. A flat finish requires no tangency solve.
* An optional bevel begins at the outer radius minus its radial width. The positive
  `RimSpec.bevel_slope` is the removal per radial mm. The resolved slope is positive on the
  front and negative on the back. A zero width leaves the platform intact.
* The [section search](../../src/os_optics/optical_solids/checks.py) checks both ends of each interval,
  with golden-section refinement at sampled extrema and in both end cells. Equal profiles have
  constant separation, so only their endpoints matter. A cell can contain multiple turns near a
  conic domain limit. On a profile, platform or bevel it also checks
  [stationary points](../../src/os_optics/optical_solids/radial.py) of the signed height difference.
  In squared radius u, the derivative consists of a polynomial in radius plus inverse square roots of affine
  functions of u. Multiplying by a positive power of one radicand and differentiating eliminates
  that term. With odd powers, each elimination lowers the exponent of the half-integer part
  by one. After eliminating the radicals, multiplying through by a power of radius clears any
  negative exponents for polynomial root isolation in radius. Bisection then locates the turns, and the
  original face heights give the reported thickness. A shoulder uses the sampled arc search.
  These numerical candidates give no certified lower bound.
* Coaxial bodies split at native edges, finish joins, slab outlines and the rims of stop openings and
  obstructions. The check finds turns for each pair of material spans and tests where the limiting
  faces switch. A nearly constant gap at another slab can hide a local overlap if the spans are
  combined before finding those candidates. Between switches the check also finds turns of the
  sum of the positive shared lengths. Disjoint spans use the closest signed gap. Coincident
  cylindrical walls alone count as contact. The sampled boundary used for early
  rejection also includes radial face extrema. The oblique check remains a sampled search with
  local refinement. The [regressions](../../tests/test_finite_rims.py) include a buried conic minimum,
  two adjacent native platforms and a second slab that conceals a narrow overlap.

## Ray contact at a circular join

The [intersection solver](../../src/os_optics/optics/surfaces/geometry.py) compares the nearest
forward root on the finite graph with contacts on the [flange and walls](../../src/os_optics/optics/surfaces/rim.py).
The planar annulus starts at the profile radius p. Growing p by the aperture tolerance would leave
a gap at a vertical tangent. Extending the graph beyond p would let an unphysical root hide a
flange hit. The tolerance still applies at the outer support and clear aperture.

The annulus includes its inner circle as an independent way to locate the join. A hit on that
circle uses the face normal and the clear aperture test. It blocks light when p exceeds the clear
radius. A hit farther out on the flange always blocks light. The scalar solver and the batched
nearest-surface search use the same inner radius.

At the conic equator the branch test and the sampled endpoint residual can round to either side
of zero. The solver uses the [conic roundoff convention](../../src/os_optics/optics/surfaces/conic.py)
for reconstructed coordinates. A sampled endpoint must match both the edge radius and its axial
height. Earlier roots still compete. The [seam tests](../../tests/test_profile_seams.py) trace both
directions and check rays one representable step above the graph or outside the circle.

## Assembly facts

`rim_section(placed, radius_mm=r, axial_band_mm=(lo, hi))` returns the two design-frame circle centres,
the lens axis, and each circle's exact design-Z range. The default section radius is the outer radius.
Front and back are local face names even when the lens points down. The optional band is in design Z.
`radial_upper_mm` bounds the **whole** lens's radial distance from the design Z axis within that band.
For a tilted lens, the circumscribed cylinder cuts each Z plane in an ellipse of semi-major axis
`outer_radius_mm / abs(axis_z)`. The axis offset reaches its maximum at a band endpoint.
A horizontal lens axis cannot supply this bound. `radial_exact` is true only for a parallel axis
when the outer wall reaches the band. A loose bound alone establishes neither occupancy nor
interference. These facts apply to the supplied pose only. Query again at each other pose.

## Identity and replay

[`inspect_lowered`](../../src/os_optics/optical_solids/__init__.py) accepts
`rims={(instance_id, member_id): {surface_id: RimSpec(...)}}`. Use `None` for a standalone component's
member. A selected inspection rebuilds the slab and its bounds and bypasses the nominal body memo.
It still checks all bodies, pairs and unit envelopes.

[`lower_project`](../../src/os_optics/local/lowering.py) with `flat_rims=...` uses that same solid check
before constructing the request. It requires a source, enabled checks and a self-contained request.
File-backed modulator patterns, an enlarged outline, shoulders, bevels and a selected face without
a matching compiled platform are refused. A specified flat annulus is opaque. Each chosen surface
records `profile_edge.explicit_flat`, while the stored profile edge, mount support and wall links
retain their compiled values. `request.project.revision_id` is the configured Project's content hash.
The selection enters `engine_input_hash` with the rest of the request. Save and replay the complete
`ValidationRequest`. When any pose changes, lower and check again.

The [solids command](../../src/os_optics/cli_solids.py) keeps its original status and adds a separate
`rim_inspection` when asked. It does not trace the lens. The
[conservative edge regression](../../tests/test_edge_review.py) continues to require refusal without an explicit selection.
