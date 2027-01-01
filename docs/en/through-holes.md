# Specify through holes in a finite surface

[User guide](README.md) · English · [简体中文](../zh-CN/through-holes.md)

Use `holes` on a plane or sag face of a declared `SURFACE_SET` or `SURFACE_SEQUENCE`
model. Light passing through an opening stays in its incident medium. Light on the
surrounding face meets the declared reflector, absorber or transmitting surface.
To model a thick channel, also describe the exit opening and any physical walls
that can intercept light. An opening alone creates no reflecting walls.

## Define the shape in the face frame

The following fragment of a Project surface describes two parallel slots. The
outer rectangle is 4 mm wide and 3 mm high. Each slot is 1.5 mm wide and
2.6 mm high. A 0.5 mm strip remains between them.

```json
{
  "clear_half_widths_mm": ["2", "1.5"],
  "holes": [
    {"center_mm": ["-1", "0"], "half_widths_mm": ["0.75", "1.3"]},
    {"center_mm": ["1", "0"], "half_widths_mm": ["0.75", "1.3"]}
  ]
}
```

Give each `center_mm` in the surface's local X and Y, even if you decentre the
clear aperture with `aperture_center_mm`. Give half widths for a rectangle or
`radius_mm` for a circle. To refine a hole's shape, use `shape.kind` with
`ELLIPSE` inside its rectangle, `D_SHAPE` within its circle or `POLYGON`
with counter-clockwise `vertices_mm` relative to the hole centre.
The corresponding field on the face is `clear_shape`.

## Check the clearances

`os-optics project check project.json` and tracing both check the declared
contours. The two slots above fit even though their enclosing circles intersect.
A hole extending beyond the clear aperture or two holes overlapping in area
produces an error with the zero-based hole indices. An edge may touch another
edge. If the design needs a minimum wall thickness, check that dimension separately.

The Project uses a 1e−9 mm edge tolerance. Near this limit, the check covers
both the decimal inputs and the coordinates as represented in the trace.
If rounding changes the fit, the error identifies the affected surface.
The rim belongs to the surface,
including this edge band. A ray exactly on a shared edge interacts with the
surface. The Engine keeps the stated hole dimensions. Assembly, profile-domain
and outer-body constraints still apply to the specified mechanical envelope.
