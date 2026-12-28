# Reading and exporting sequential ZMX files

[User guide](README.md) · English · [简体中文](../zh-CN/zmx.md)

Use the source material catalog and keep the import report with the Project. For a mechanical comparison,
require the original outer radii and refuse glass substitutions.

```python
from os_optics.prescription import read_prescription_project, export_prescription

report = {}
project = read_prescription_project(
    "objective.zmx", report=report, unknown_glass="refuse", require_full_rims=True
)
result = export_prescription(project, format="zmx")
print(result.report["status"], result.report["read_back"])
```

## Check three radii

`DIAM` gives the clear semi-diameter. A circular `CLAP` or `FLAP` can restrict it further.
`OEMA` gives the radial chip zone. The curve reaches `DIAM + OEMA`, then continues at constant sag
to the mechanical radius `MEMA`. A 1 mm clear radius with a 0.2 mm chip zone and 2 mm mechanical
radius passes light to 1 mm and holds the sag at 1.2 mm across the outer 0.8 mm. With a stated
mechanical radius, omitting the chip zone means zero extension.

Older OS Optics exports could use `MEMA` as the profile end. If a refracting surface has `MEMA > DIAM`
and no `OEMA`, `CLAP` or `FLAP`, the reader reports `PROFILE_EXTENT_AMBIGUOUS` at `MEMA`. The strict
example above stops even when the outer radius matches. Check the original Project or drawing before
editing a copy of the file. With `DIAM 1` and `MEMA 2`, add `OEMA 1` to restore the curve to the rim
(the difference `MEMA - DIAM` in file units), or `OEMA 0` to confirm a flat land starting at 1.
Reopen the corrected file in strict mode. New exports state the extension explicitly in this case.

The Project models each glass to the larger of its two profile radii. When both end short of the outer
radius, the example above rejects the change. For an optical study, omitting `require_full_rims=True`
keeps the profiles and reports `MECHANICAL_RIM_NOT_MODELLED` for each affected surface. Compare
`profiled_edges` under each report member before using the design for clearance or mounting. Export
and read-back compare the Project's geometry. They cannot restore a land excluded at import.

Give a physical surface a positive saved semi-diameter when specifying its chip zone or mechanical radius.
The reader rejects a circular aperture larger than the saved semi-diameter and a chip zone that extends beyond
the mechanical radius. The glass must stay thicker than zero across the modeled outline, including the land.
If only the extrapolated curves cross, `PROFILE_EXTRAPOLATION` warns that the default run will still refuse
the design. Check the real flat land before selecting a rim model. A legacy annular mirror without a
mechanical outline or chip zone uses the two stated annular radii and reports any extension past `DIAM`.

## Check the stop and side walls

A curved stop in air keeps its sag. The rim clips rays where they meet that surface. A resolved
coating on a plane or curved face in air adds no substrate. Only the transmitted
branch is traced. If it is the stop, the opening also sets the pupil. Check the reported outline
for `STOP_PLATE_SIZED` when the file gives no wider plate.

Mark only one surface with `STOP`. If two rows describe the same cemented interface at zero spacing,
mark either row. The reader retains its label and uses the smaller clear radius of the pair.

A native Project can leave the side of a glass interval open when its two profile radii match. The
surface table marks the first face of that interval with `open_side_wall`. Reading the exported ZMX
adds an opaque side wall that may block rays. Check `EDGE_AS_OPAQUE_RIM` and the read-back comparison.

## Check a folded or tilted design

`COORDBRK` rows place the elements after them: decentre X and Y, then right-handed tilts about X, Y and Z, or the
reverse order when `PARM 6` is not 0. The Project gets each element as a tilted or decentred component. A break
inside one element, such as a wedge written as a tilted face, is refused.

Light in the Project meets whatever stands in its way, so the import follows each field's chief ray and compares
it with the rows. Read these entries of the report before using the design:

- `SEQUENCE_NOT_FOLLOWED` names a field whose light meets other surfaces. Check the mirror sizes first: a full
  round mirror can block a beam that the file sends past its used section. State the section in the file: `SQAP`
  gives half widths and `OBDC` the centre of a mirror's clear aperture, and light beside it then passes. On a lens
  face the same records give the part of the face that passes light; the lens keeps its round body.
- `ENTRANCE_PUPIL_NOT_LOCATED` means that a tilted lens or curved mirror stands before the stop. The Project
  then has no system aperture. The field probes still go through the centre of the stop.
- `FIELD_NOT_AIMED` names a field with no ray through the stop's centre. Its probe may miss the optics.
- `END_MEDIUM_NOT_MODELLED` names a medium read as air: an object medium that no material answers to and whose index the file does
  not state, or a glass behind the image. Other [object and image media](../engine/PRESCRIPTION_IMPORT.md#object-and-image-spaces-that-are-not-air)
  (water, immersion oil, a sensor on its cover glass) are imported.
- `IMAGE_APERTURE_BOUNDED` gives the radius of the image observation where another leg passes beside it.

## Check even aspheres

`EVENASPH` uses `PARM 1..8` for A2 through A16. An A18 or A20 term selects `XASPHERE` on export.
`XDAT 1` counts even powers starting at A2, `XDAT 2` is the normalization radius in lens units, and
`XDAT 3..12` hold the corresponding coefficients. Export uses a 1 mm normalization radius. Check the
physical coefficients in the surface table when the original file used another radius.

`ODDASPHE` reads `PARM 1..8` as A1 through A8. For mixed powers, `XOSPHERE` counts
**every** power from A1 in `XDAT 1`, uses the normalization radius in `XDAT 2` and stores the terms
from `XDAT 3`. State all terms including zeros through the highest power, up to A20. CSV accepts
`type=ODD` and columns named by power such as `a3,a4,a5`. The native `odd_aspheric_coefficients`
list starts at A3. The same surface cannot combine nonzero A1 and A2.

Match the drawing by power. When the vendor's a1, a2, a3 multiply r², r⁴, r⁶, use `PARM 1, 2, 3`
or the CSV columns `a2,a4,a6`. CSV `a1` describes a cone and warns on a nonzero value. The native even
coefficients start at A4. Both readers preserve A2 as equal X² and Y² terms with a 1 mm normalization radius.

Check a [sample drawing](../engine/PRESCRIPTION_IMPORT.md) in a saved Project with

```console
os-optics surface sag project.json --surface S1 --at 0,3,6,9,12,13.8,14.2
```

Read `sag_mm` in input order. Use `--axis X` for local X instead of Y, and `--component LENS --surface L1-S1`
to distinguish repeated surfaces. All points must lie inside the clear aperture or on its boundary.

## Check a diffractive surface

`BINARY_2` opens as an even asphere with a diffractive phase. `PARM 0` is the order, `XDAT 1` the number of terms,
`XDAT 2` the normalization radius, and `XDAT 3` onwards the radians on (r/R)², (r/R)⁴ and so on. Focal lengths, rays and wavefronts
follow that order at every wavelength.

The file does not say how deep the relief is, so the import reports `DIFFRACTIVE_RELIEF_NOT_STATED` and a run only bounds the
transmitted power. State the relief on the surface in the saved Project to get the efficiency at each wavelength:

```json
"diffractive": {
  "normalization_radius_mm": "10", "coefficients_rad": ["-300", "5.2"], "order": 1,
  "relief": {"design_wavelength_nm": "4000", "levels": 16}
}
```

Leave out `levels` for a continuous relief, or give `depth_um` instead of `design_wavelength_nm`. `"ideal_efficiency": true` in place of `relief` puts
all transmitted light in the order. The light in other orders is not traced. The power budget lists it as `UNTRACED_DIFFRACTION_ORDERS`,
and image quality results leave out the veil it adds.

An export to `.zmx` writes the phase as `BINARY_2` again and reports a relief it leaves out as `DIFFRACTIVE_RELIEF_NOT_EXPORTED`.
Export with `--format csv` to keep the relief.

Missing active terms, unsupported solves and non-representable orders produce located errors.
See [reading](../engine/PRESCRIPTION_IMPORT.md#reading-zmx) and [export reports](../engine/PRESCRIPTION_EXPORT.md).

When handing off an edited `.zmx`, check the export report. If the stated surface data match on read-back,
`read_back.element_correspondence` pairs the original and reopened element IDs. A `DESCRIPTION_CHANGED`
entry identifies a replaced model name or part description. Review optical losses separately.

Add `--require-optical-match` to `os-optics project export-prescription` to withhold a `.zmx` or `.seq`
file when the engine cannot confirm matching optics for the selected state using the same catalog.
The check requires read-back and leaves other configurations in the original Project.
To edit merit weights, set the nonnegative, unitless `DECIMAL` parameter `field_merit_weight` in each probe's
`selected_parameters`. This affects `FWGN` or `WTF` in the exported file. It leaves probe power unchanged.
Older Projects without explicit weights can still export with a warning in ordinary mode.

For a zoom, use `os-optics project export-prescription zoom.json --all-configurations --out zoom.zmx`.
One state must use the nominal optics. The engine writes the spacings, field coordinates and aperture for
every state, then reopens the combined file. A failed match in any state withholds the file. Check
`read_back.configurations` for the correspondence and `read_back.active_configuration` for the nominal state.

For a centred train of single-face conic mirrors in air, use
`os-optics project export-prescription mirrors.json --require-optical-match --out mirrors.zmx`.
This supports the Keck example's central hole and return leg. Give the recipient the report as well.
`source_losses` lists known changes during import, including discarded comments, omitted dummy surfaces,
fixed solves and substituted glasses. The match starts from the edited Project. Older Projects may have no import history.

## Export a placed table or glass catalogue

Use `os-optics project export-prescription design.json --format surface-table-json --out table.json`
to keep the poses of displaced elements and single-face mirrors. Folded systems need field probes
that traverse all faces in the same order. Use `--format agf --out glasses.agf` for the table's glasses
in AGF formulas 1 to 3, relative to air at 20 °C and 101325 Pa. See the
[export limits](../engine/PRESCRIPTION_EXPORT.md#what-is-exported).

## Read a wedged plate

A coordinate break between circular plane faces sets the rear face of a round wedge.
For a silvered plate, write the rear face as a mirror and repeat the entrance window
on the return leg with matching geometry and coating. See [placement](../engine/PRESCRIPTION_IMPORT.md#reading-zmx).
