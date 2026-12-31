# Importing a lens prescription

Open a sequential optical design as an editable Project, or import a CSV surface table as a compound unit for an existing Project.
To write a Project back out as a sequential file, see [exporting a lens prescription](PRESCRIPTION_EXPORT.md).

## Open a prescription file

```sh
os-optics-kit import-prescription telescope.zmx --out telescope.project.json
os-optics project check telescope.project.json
os-optics project run telescope.project.json --out-dir telescope-run
os-optics view telescope-run
```

The Engine API returns a validated native Project. All resolved material data, optical elements, sources, and observation planes travel with the saved JSON. Supply a matching public catalog with `--catalog` or the Python `catalog` argument when a design names historical glasses.

```python
import json
from pathlib import Path
from os_optics.prescription import read_prescription_project

project = read_prescription_project("telescope.zmx")
Path("telescope.project.json").write_text(json.dumps(project.payload(), indent=2), encoding="utf-8")
```

### Reading `.zmx`

The reader accepts sequential text in UTF-8 or byte-order-marked UTF-16. It supports standard, odd, even and extended aspheric surfaces through A20, conic mirrors in air, circular clear apertures, rectangular and decentred clear apertures of mirrors and planes in air, annular mirror openings, catalog glass, and real finite or infinite object conjugates. It converts design wavelengths in air to vacuum at the prescription's reference temperature and pressure. The image observation uses a clipping radius only when the file specifies a physical image aperture.

The [ZMX guide](../en/zmx.md) covers the aperture, profile and rim settings. The [reader](../../src/os_optics/prescription/zmx.py)
collects independent record and surface errors with source rows.
[ODDASPHE](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v26103/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Odd_Asphere.html)
uses PARM 1 through 8 for A1 through A8.
[XOSPHERE](https://ansyshelp.ansys.com/public/views/secured/zemax/v26103/en/opticstudio_user_guide/OpticStudio_Help/topics/Extended_Odd_Asphere.html)
counts consecutive powers from A1 through at most A20. XDAT 1 gives the count, XDAT 2 the normalization
radius R, XDAT m+2 the coefficient multiplying (r/R)^m in lens units. Give active zeros explicitly.
A1 and A2 cannot both be nonzero because the quadratic shape excludes a cone.
 `EVENASPH` uses `PARM 1..8` for A2 through A16.
`PARM 1` adds A2 times r². The reader represents it as an `XY_POLYNOMIAL` with equal (2, 0) and (0, 2)
terms at a normalization radius of 1 mm, preserving both principal curvatures.
For [extended aspheres](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Extended_Asphere.html),
`XDAT 1` gives the term count and `XDAT 2` the positive normalization radius. Term i in `XDAT i+2` contributes
αᵢ (r/R)²ⁱ. Convert both αᵢ and R from lens units to mm before forming A₂ᵢ = αᵢ / R²ⁱ. A2 uses the additive
XY quadratic, A4 through A20 the native even polynomial. State active zero terms explicitly. `BINARY_2` is an even asphere (`PARM 1..8`) with a
[diffractive phase](PHYSICS_SCOPE.md#p10o-diffractive-phases-on-refracting-faces-refractinteractiondiffractive-project-diffractive):
`PARM 0` is the diffraction order, `XDAT 1` the number of terms, `XDAT 2` the normalization radius R in lens units, and `XDAT 3, 4, ...` the radians
that multiply (r/R)², (r/R)⁴ ... A file without `PARM 0` is read in order 1 (`DIFFRACTION_ORDER_ASSUMED`). The format states no
relief, so the import adds none and reports `DIFFRACTIVE_RELIEF_NOT_STATED`. An A2 term together with a phase, and a phase on a mirror or with
air on both sides, are refused. Missing terms, mixed
encodings, unrecognized solve data and orders above the native limit are refused. Conversion rounding is reported.
The IR retains the original air wavelengths alongside the converted vacuum wavelengths.

Older OS Optics exports carried a refractive profile to `MEMA` without a chip-zone record. For `MEMA > DIAM`
with no `OEMA`, `CLAP` or `FLAP`, the reader keeps the zero-extension default and reports
`PROFILE_EXTENT_AMBIGUOUS` on the `MEMA` row. The component description retains the warning. The file's `NAME` cannot
establish its convention. `require_full_rims=True` refuses the ambiguity even when the other face already
reaches the declared rim. Verify the intended profile and set `OEMA` to the difference `MEMA - DIAM` in
file units for the older full profile, or specify `OEMA 0` for a land starting at `DIAM`.

On a physical surface with a stated mechanical radius, the profile ends at `DIAM + OEMA`. An absent `OEMA` adds zero.
`CLAP` or `FLAP` may limit the light further. A fixed circular aperture is preserved even when its radius is a
rounding step inside the entrance pupil. The [mechanical semi-diameter](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v25101/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Mechanical_Semi_Diameter.html)
`MEMA` includes the outer constant-sag land. Legacy files without a mechanical radius or chip zone keep their existing
edge inference. The [native conversion](../../src/os_optics/prescription/lowering.py) uses the larger bounding
profile edge as the glass outline. When the declared outline differs, `MECHANICAL_RIM_NOT_MODELLED` locates each
affected surface. `members[].profiled_edges` records source clear, profile, mechanical and modeled outline radii in
mm. Pass `require_full_rims=True` to reject this difference. The [regression tests](../../tests/test_zmx_profiles.py)
cover a flange that changes the sign of glass thickness, a positive control, round trips and real pupil rays.
Mechanical-to-clear limits use the declared mechanical radius, even when a curved profile ends earlier. A chip zone
or mechanical outline requires a positive saved semi-diameter on a physical surface. A circular aperture larger than
the saved semi-diameter is refused. The importer checks the solid for interior thickness minima between radial samples.
When the solid check reports a possible knife edge, the importer re-evaluates the candidate with decimal sags on
either side of each profile end. A zero or negative gap is refused. A rounded report value alone cannot decide
whether a thin positive gap remains. When only extrapolated profiles cross inside a clear aperture, the
importer records `PROFILE_EXTRAPOLATION`. The default run still rejects that case. For a legacy annular
mirror without a stated outer radius or chip zone, both edges of the explicit annulus are used. A larger
outer edge than `DIAM` produces `MIRROR_APERTURE_OVERRIDES_DIAM`.

The interior thickness check also covers surfaces without `MEMA` or `OEMA`, after any inferred edge changes.
A second `STOP` raises `SURFACE_ORDER_INVALID` at that record. A split cemented interface can carry the stop
on either row. At zero spacing the two matching profiles share the smaller clear aperture. The merged
interface retains the marked row's label for the native stop assignment.

A format adapter with a fully parsed, single-state `ir.Prescription` can use
`os_optics.prescription.project.project_from_prescription(rx, report=report)` to run the same
[Project construction](../../src/os_optics/prescription/project.py). Supply millimetres, vacuum wavelengths in nm,
source locations and the source digest. The adapter supplies inline materials or an explicit `catalog`. Missing
glasses are refused by default. The entry point accepts the same `require_full_rims` option.

Vertex spacing is signed in the file's fixed Z frame. The first surface after the object sets the origin, including when that surface is an unpowered reference plane. A negative spacing near a stop can place a curved vertex through its opening. The importer tests clearance at the opaque rim. A mirror reverses the travel direction, so a negative spacing on the return leg moves the ray toward smaller Z. The next encounter must be reachable along that leg. An unsupported layout raises an error with its source location.

#### Coordinate breaks

A `COORDBRK` row moves the frame of every row after it ([placement](../../src/os_optics/prescription/placement.py)). `PARM 1` and `2` decentre X and Y in lens units, `PARM 3` to `5` tilt about X, Y and Z in degrees, and `DISZ` then moves along the new Z axis. Tilts are right-handed. With `PARM 6` equal to 0 a point `q` of the new frame lies at `d + Rx Ry Rz q` in the old one (decentre first, then the tilts about X, the new Y and the newest Z). Any other value reverses the order, `Rz Ry Rx (d + q)`, so a break with opposite signs undoes one of order 0. A break that only moves along Z is a spacing.

The importer places each element as a component in its entrance frame. A break row cannot carry a stop, mirror or aperture. `members[].frame` names the break that set an element's frame and gives its vertex and axis in the unit frame; `z_mm` is then measured in that frame. The image's pose is `image_plane_pose`, and `image_plane_z_mm` is null.

The native trace is not sequential: light meets whatever stands in its way, including a full round mirror body where the file relies on a section of it but states no such aperture. The import therefore traces every field's chief ray and compares the surfaces it meets with the rows. A field that does not follow them is reported as `SEQUENCE_NOT_FOLLOWED`. When no field follows them the import is refused with the first surface missed. The check on one common axis that limits a coaxial file to two mirrors does not apply. When an earlier leg cuts the image plane, the image observation is bounded to the room beside that leg (`IMAGE_APERTURE_BOUNDED`), unless the file states an image aperture.

[Wedges and silvered plates](../../src/os_optics/prescription/wedge.py) use a round native `SURFACE_SET` body.
A coordinate break between two circular plane faces sets the second face's vertex and normal. Both
clear apertures must fit a common cylindrical edge and the faces must stay apart across that edge.
For a back-silvered rear plane use a mirror row, then return to the entrance plane with the same
opening, edge and coating. A negative spacing moves along the return leg. The two passes use the
same physical surface, listed as S1 with its second row in `return_surface`. The
[trace tests](../../tests/test_zmx_coordinate_breaks.py) check Snell deviation, reflected directions,
image coordinates and optical path against a separately declared native plate.

An [immersed plane mirror](../../tests/test_immersed_prescription.py) may instead end the rows
with an axial image inside the incident medium. The image absorbs the returning light. The source
must launch between the image and the mirror. For a finite source an intervening image would
absorb the incident beam and the importer refuses it. A collimated probe can start past the image.

The entrance pupil is the unfolded one when only plane mirrors are tilted before the stop. With a tilted or decentred lens or curved mirror before the stop there is no paraxial pupil on the object's axis: the Project then states no system aperture and the import reports `ENTRANCE_PUPIL_NOT_LOCATED`. Where the light leaves the axis, each field's probe is aimed by [real rays](../../src/os_optics/prescription/chief.py): the launch position (object at infinity) or direction (finite object) is solved so that the ray, followed through the rows without clear apertures, meets the marked stop's centre. A field without such a ray keeps its paraxial launch and is reported (`FIELD_NOT_AIMED`). This covers conics with even terms, cones and cylinders before the stop. Behind a freeform the paraxial launch remains. Distances between neighbouring elements and stop plates are checked at import only within one frame. The run's optical-solid check covers the placed bodies.

#### Off-axis sections

A mirror can use a rectangle of its surface, or a part beside its vertex: `SQAP` and `OBDC` in `.zmx`, `REX`, `REY`, `ADX` and `ADY` in `.seq`, a special aperture in `.len`. Such a mirror becomes one reflecting face (`SURFACE_SET`) with that clear aperture, placed at the parent's vertex. Light beside the section passes, as it does beside a cut segment, where the round body of a centred mirror would block it. The face carries no substrate. Its design body is the box around the section, and the assembly check uses that box. The report's `clear_aperture` gives the centre and half widths.

The same apertures are read on a plane in air, the stop included. The plate is then drawn about the opening's own centre with a 2% rim (`STOP_PLATE_SIZED`), and light beyond the plate passes. A round stop without a stated rim gets the same small plate when the design contains sections, because a wide plate would stand in another leg. With a sectioned stop the declared pupil is not checked against the stop (`APERTURE_NOT_SAMPLED`), and without a stated pupil size the Project has no system aperture. A hole in a section and rectangular obscurations are refused.

On a lens face the same records state the part of the face that passes light (`SQAP`, `OBDC` with `CLAP`; `REX`, `REY`, `ADX`, `ADY`; a special aperture; the CSV columns below). The element keeps its round body about the axis, and only the clear aperture changes: the native face carries the rectangle or the circle beside its vertex, and light that meets the face outside it is stopped there. The body reaches at least the farthest point of every face's clear aperture, rounded up to 10⁻⁶ mm. A mechanical semi-diameter, `CIR EDG` or, in `.len`, the face's `AP` radius that ends the face inside that point is refused (`EDGE_INVALID`). The two halves of a cemented interface must state the same aperture. A decentred aperture leads the light off the axis, so the import then follows each field's chief ray as for a section of a mirror, while a rectangle about the vertex keeps the light on the axis. When such a face clips the declared pupil, which is a circle on the axis, the import states it (`APERTURE_NOT_SAMPLED`) and does not refuse the file. The [tests](../../tests/test_prescription_lens_face_apertures.py) read one singlet in all four formats and compare the native trace of a grid of rays across the pupil with a separate Snell trace: every ray stops at the face whose aperture it misses, and the others land on the image plane within 10⁻⁹ mm of the reference. An export of such a face is refused by name (`SURFACE_TYPE_UNREPRESENTABLE`).

The [tests](../../tests/test_prescription_off_axis_apertures.py) import an off-axis three-mirror telescope and the four-mirror telescope of US patent 8,011,793 and compare every field's image point with a separate sequential trace to 10⁻⁷ mm. In first-order analysis a section counts as its parent mirror.

The [tests](../../tests/test_zmx_coordinate_breaks.py) compare a published four-mirror telescope and folded lenses with a separate sequential ray trace and with the unfolded files. The sign of the tilts is fixed by a published tilted-component design whose file states where its image must be decentred to catch the beam.

For a named catalog glass (ZMX `GLAS` kind 0), the pair 1.5 and 40 can be default model fields.
The reader ignores this pair when checking saved indices. It requires a resolved designation or an
explicit AGF substitution and reports `GLASS_UNKNOWN` if neither is available. A kind 1 model
glass or an unnamed `___BLANK` retains the same pair as its own model data.

Files written by Zemax 6 (`VERS 6133`) and the 2003 release (`VERS 7203`) state the same records under earlier names, and the reader accepts them. `MODE` may be absent, since sequential is the only mode such a file states. `PUPD` carries the entrance pupil position and diameter, and `ENPD` repeats the diameter. `XFLD`, `YFLD` and `FWGT` are the field records `XFLN`, `YFLN` and `FWGN`. `FTYP` may state its type alone, `POLS` may state five of its seven settings, and an empty `COAT` row states no coating. A model glass (`GLAS MOD` or `XXX`, kind flag `1`) states an index and an Abbe number instead of a catalog name: when no catalog record answers to that name, the index becomes a constant-index material and the import reports `MATERIAL_DISPERSION_NOT_MODELLED`, because a constant index loses the dispersion. A clear semi-diameter a rounding step inside the entrance pupil radius is fitted to that radius (`APERTURE_FITTED`), so a file that saved the marginal-ray height as its aperture still traces. `ZVDX`, `ZVDY`, `ZVCX` and `ZVCY` are the earlier vignetting factors: they sample the pupil and do not set the prescription, so the import reports `VIGNETTING_NOT_MODELLED` and traces the full pupil. A central obscuration (`OBSC`) remains unsupported: no sequential surface blocks the centre of the pupil.

Project 2.0 readers predating import notes may reject a new Project containing this optional field.
Use a reader supporting the field. Reimporting the same prescription can change the Project hash and
derived plan ID because the notes participate in identity. Reuse the saved native Project to reproduce
an earlier plan (see the Kingslake baseline in `tests/test_plan_configurations.py`).

The optional Project field `prescription_import_losses` keeps located records of known losses during conversion.
These include the source-to-native surface ID mapping (`LABEL_RENUMBERED`), surface comments and ZMX
`NOTE` and `COMM` records (`COMMENT_LOST`, without their text), dummy surfaces, frozen solves,
substituted glasses and unmodelled settings. The locations address the input file. They remain historical
after edits. A warning unique to a subset of configurations records those state numbers. Projects saved
without this field retain their original payload and hash. The export report carries these records in
`source_losses`, separately from any losses between the edited Project and its export.

A multi-configuration file becomes one Project whose base geometry is the active state recorded by `MNUM`. Fixed spacings between elements, image-plane spacings, field coordinates and system apertures become native configuration overrides. Element identities and optical models are shared. Choose a state with `os-optics project run zoom.project.json --configuration config-2 --out-dir zoom-2`. An assembly plan of the imported zoom mounts its base geometry (`CONFIGURATION_NOT_SELECTED`). To plan one configuration, run `os-optics project run` once and derive from `RUN_DIR/configurations/ID/project.json` with `--run RUN_DIR/configurations/ID` (the derive prints the commands). Linked configuration solves, unresolved automatic clear radii, and changes to the shape or aperture of a shared element require an export with explicit supported values or a separate file per state. In a single-state file, surface solves `PZUP`, `MAZH` and `VDSZ` use their saved numeric geometry. Subsequent edits use those fixed values. A physical stop with an automatically calculated rim uses the available surrounding body extent and clearance to its neighboring lens.

Each field gets an editable Gaussian alignment probe aimed at the paraxial entrance pupil for the primary wavelength. For a central obscuration the probe samples the clear annulus. Probe power is 1 mW per field, distributed by the input spectral weights. An explicit `FWGN` or `WTF` is stored in each probe's `selected_parameters` as a unitless `DECIMAL` named `field_merit_weight`. It describes design intent and has no effect on emitted power. The simulation may therefore report it as `INPUT_NOT_SIMULATED`. Each state also stores its system aperture and signed entrance pupil position. `trace_system_pupil` takes normalized pupil coordinates and traces geometric rays from each field through the physical surfaces to the prescribed image plane. `ENPD` sets the entrance pupil diameter directly. `FNUM` sets the diameter to the absolute primary-wavelength paraxial effective focal length divided by the declared image f-number. For a finite object, `OBNA` sets the axial cone by `NA = n sin(u)` at the primary wavelength. With `FLOA`, the paraxial image of the marked stop supplies the pupil. The native trace resolves central obscuration and field- or wavelength-dependent clipping at individual surfaces. For a numerical aperture declaration the importer checks axial marginal rays at the primary wavelength and identifies the first conflicting surface at the declaration's source location.

RayOptics 0.9.10 opened a separate 16-interface zoom at its saved spacings of 17.79 and 27.89 mm and reported all 15 configuration operands as unhandled. On the 29-surface reference zoom its material lookup stopped at a missing catalog key. Inspection of Optiland 0.6.3 found no handler for the 40 configuration records in that file. Its 21 `THIC` entries change seven spacings across three states. Reading only its saved surface table loses the other two focal lengths. The Engine reader resolves those records before constructing native components. [RayOptics release](https://pypi.org/project/rayoptics/0.9.10/) · [Optiland release](https://pypi.org/project/optiland/0.6.3/)

See the [microscope and two-mirror reference traces](../ZMX_IMPORT.md) and the [three-position zoom comparison](../ZOOM_IMPORT.md) for measured intercepts, pupil checks and focal lengths.

### Radial phase in text prescriptions

CODE V `.seq` and OSLO text `.len` can give a signed optical path W = Σ cᵢ r²ⁱ on a refracting face
in millimetres. At the construction wavelength λ₀ (`HWL` in nm or `DWV` in µm, converted to mm),
the [phase conversion](../../src/os_optics/prescription/radial_phase.py) gives 2πW/λ₀ radians. With a 1 mm normalization radius, coefficient i is 2π cᵢ / λ₀
in these units. The engine applies the integer order once. A negative quadratic coefficient at
order +1 increases focusing power. The construction wavelength supplies no relief or efficiency,
so the Project reports `DIFFRACTIVE_RELIEF_NOT_STATED`. Other lens units and phases on mirrors
or between two air spaces are refused. The `.seq` writer still refuses a phase.

The [checks](../../tests/test_radial_phase_import.py) restore the
[65-988 phase](https://github.com/mjhoptics/ray-optics/blob/a3da58d6cd6312cca209e1840a91da09517fe60a/src/rayoptics/codev/tests/CODV_65988.seq#L21-L36)
on the control asphere and exercise [four numbered terms](https://github.com/princeton-computational-imaging/generalized-aberrations/blob/3f1fc08191c91feb5d37420401fcd3e03bf0d868/designs/smartphone_telephoto_lenses/6p1_tr85_e2e.seq#L96-L103)
on a test substrate. For OSLO, the [lens demos](https://lambdares.com/support-posts/lens-demos)
supply the `germdiff.len` and `magfrenl.len` phase records. The germanium check uses the printed
index at 10 µm to calculate equivalent power independently. These examples isolate the phase
from unrelated solves and optimization commands. The complete source files still raise located
errors for unsupported records, including `HCC` in the hybrid asphere, `DDM` in the four-term
example, `PY` in the germanium design and `FRN` in the magnifier.

### Reading `.len`

The same command accepts sequential `.len` files, with mirrors, decentres and tilts. The [`.len` reader guide](../LEN_IMPORT.md) lists supported records, glass lookup, and the three-wavelength comparison for a double Gauss design.

### Reading `.seq`

The same command accepts sequential `.seq` files, with mirrors, decentres and tilts. The [`.seq` reader guide](../SEQ_IMPORT.md) covers the supported command subset, private glass tables, and the catalog asphere's measured focal length and ray intercepts.

### Archive and session inputs

A `.zda` stores analysis-window and display settings. Open the adjacent `.zmx` with the same stem. All 460 session files in the inspected sample directory had a matching prescription and the same eight-byte binary prefix.

A `.zar` bundles a design with supporting files. Restore the archive locally, then open the extracted text `.zmx` with its matching materials. Nine public archives failed ZIP detection. They used two binary header versions and stored a compressed `.zmx.LZW` member with an ASCII or UTF-16LE name. Some packages include opaque component data that needs a separate surface export. The evaluated reader requires Python 3.13 and carries an AGPL-3.0-only license. A native archive reader would need member selection, dependency handling and verification against a paired text prescription. Mechanical CAD interchange is tracked separately in [Engine #92](https://github.com/JunLin615/os-optics/issues/92). [Archive reader and examples](https://github.com/tttom/zmxtools/tree/c14179f476af4dcac54a94e78b41135b3973360e)

## Import a CSV surface table

`csv-surface-table/1` produces one `COMPOUND` model whose members are the physical elements and aperture stops. Place the compound in a Project to trace and inspect it alongside the rest of the design.

**Command line**

```
os-optics project import-prescription lens.csv --model-id objective
os-optics project import-prescription lens.csv --model-id objective --into project.json --instance-id OBJ --pose 0,0,120 --out project.json
```

The first form prints the imported models, materials, coatings, a suggested component and an import report as JSON.
The second form also adds them to `project.json`: the component `OBJ` uses the imported unit and is placed at the pose
(`x,y,z` in mm, or `x,y,z,w,qx,qy,qz` with a unit quaternion). Other options: `--units` (the length unit to read the
file in, see [Units](#units)), `--wavelength-min-nm` / `--wavelength-max-nm`, `--glass-source catalog|inline`,
`--catalog FILE`, `--ignore-column NAME` (repeatable).

For an in-place import the [Project writer](../../src/os_optics/cli_project.py) closes a temporary sibling
before replacing the destination. The same rule applies to `project update` and `project update-catalog`.
A [partial write](../../tests/test_prescription_import.py) or a [failed rename](../../tests/test_catalog_resolution.py)
leaves the original intact. The writer follows a symbolic link to the destination and copies its POSIX permission bits.

Exit codes are 0 for a successful import, 65 for a refusal (JSON problems) and 64 for a file error or wrong arguments.

**Local JSON API**

```python
from os_optics.local import json_api
answer = json_api.import_prescription(csv_text, {"model_id": "objective"})
answer = json_api.import_prescription(csv_text, {"model_id": "objective", "into": project, "instance_id": "OBJ",
                                                 "pose": {"position_mm": [0, 0, 120], "quaternion_wxyz": [1, 0, 0, 0]}})
```

Options: `format`, `model_id`, `wavelength_band_nm` (`{"min_nm", "max_nm"}`), `units` (see [Units](#units)),
`glass_source`, `into`, `instance_id`, `pose`, `ignore_columns` (a list of column names). A successful import returns `{"ok": true, "format", "model_id", "optical_models",
"model_materials", "model_coatings", "component", "report"}`; with `into` it also returns the updated `project` and its
`project_hash`. `capabilities()["prescription_formats"]` lists the formats this engine reads.

## The CSV surface table

A UTF-8 text file with comma-separated cells. Cells may be quoted (`"..."`, with `""` for a quote inside a cell).
Spreadsheet exports work as they are: a byte-order mark at the start of the file, Windows line ends and trailing empty
cells are accepted. Numbers are plain decimals (`52`, `-0.5`, `1.2e-5`) of magnitude 0 or 1e-300 to 1e300.

- Lines starting with `#` are comments.
- Lines starting with `#!` are directives, written `#! key = value`.
- `[surfaces]`, `[materials]` and `[coatings]` start a table. The surface table is the default, so a file with only
  surfaces needs no section line. The first row of each table is its header.

### Directives

| Directive | Meaning |
|---|---|
| `format` | `csv-surface-table/1`; optional, recommended as the first line |
| `units` | length unit of the file: `mm`, `cm`, `m` or `in` (see [Units](#units)) |
| `name` | a name for the imported lens, shown in the model names (printable ASCII) |
| `wavelength_min_nm`, `wavelength_max_nm` | the wavelength band the lens is used in (give both or neither) |
| `wavelengths_in` | `VACUUM` (default) or `AIR` for the [design band](#wavelength-band) and coating wavelengths |
| `temperature_c`, `pressure_pa` or `pressure_atm` | reference conditions for the system, by default 20 °C and 101325 Pa. Give pressure in only one unit. |
| `edge_thickness_min_mm`, `edge_thickness_max_mm` | the range you expect for the glass thickness at an element's edge, in mm whatever the file's `units` (any one of them); an element outside it is refused |
| `mech_to_clear_ratio_min`, `mech_to_clear_ratio_max` | the range you expect for a surface's mechanical over clear semi-diameter (any one of them); a surface outside it is refused |
| `ignore_columns` | extra columns (of any table) the import does not read, comma-separated: `#! ignore_columns = vendor_pn, price` |

A column no table has is refused (`COLUMN_UNKNOWN`) unless it is named in `ignore_columns` (the directive, the
`ignore_columns` option or `--ignore-column NAME`) or blank in every row. A skipped column is listed in
`report.ignored_columns` as `{section, column, reason}` with reason `DECLARED` or `BLANK`. A column the import reads
cannot be ignored.

### Units

The file's `units` directive decides its length unit. A `units` option (`--units` on the command line) is used when the
file states none, and must name the same unit when it does: a file that says `units = in` imported with `units: "mm"`
is refused with `UNITS_CONFLICT` at the directive row, never read in either unit silently. Without both, the unit is mm.

### Surface table

One row per surface, in the order light meets them. Header names are not case-sensitive.

| Column | Required | Meaning |
|---|---|---|
| `surface` | yes | the surface label: `OBJ` (object), `IMA` (image), `STO` (aperture stop) or any other label, e.g. `1`, `2a`: up to 200 printable ASCII characters (a label that is not, such as `Fläche1` or a stray byte-order mark, is refused naming the character) |
| `radius` | yes, or `curvature` | signed radius of curvature at the vertex; blank or `inf` for a plane |
| `curvature` | instead of `radius` | 1 / radius; blank or `0` for a plane |
| `thickness` | yes | distance along the axis from this surface's vertex to the next one's, positive in a table without mirrors and coordinate breaks and signed otherwise; for the last surface only the distance to the image: any number (0, or negative for an image before the last surface), `inf` (an image at infinity, an afocal lens) or blank |
| `material` | yes (the column) | the medium after this surface; blank or `AIR` for air, `MIRROR` for a mirror in air |
| `semi_diameter` | yes | radius of the surface's clear aperture. Blank with a rectangular one. |
| `mech_semi_diameter` | no | the radius this surface is edged to (its mechanical semi-diameter); also accepted as `edge_semi_diameter` |
| `conic` | no | conic constant k |
| `a2` | no | coefficient of r², in inverse lens units. Use a blank type, `ODD` or `EVENASPH`. See the drawing example below. |
| `a3`, `a5`, ..., `a19` | no | odd radial coefficients, in lens units raised to 1 minus the power |
| `a4`, `a6`, ..., `a20` | no | even-asphere coefficients (a4 multiplies r^4, ...) |
| `linear_sag` | no | the axicon term a (multiplies r: a cone of slope dz/dr = a, dimensionless); also accepted as `a1` or `axicon` |
| `cylinder_axis` | no | `X` or `Y`: the axis a cylindrical surface is straight along |
| `stop` | no | `yes` marks the aperture stop (same as the label `STO`) |
| `coating` | no | a coating defined in the file's `[coatings]` table, or a coating id published in the OpenSci catalog; blank for an uncoated surface |
| `type` | no | `STANDARD`, `PLANE`, `CONIC`, `EVENASPH`, `ODD`, `EXTENDED`, `AXICON` or `CYLINDER` (also `SPHERE`, `CONE`), or a two-variable sag shape: `ZERNIKE`, `FZERNSAG`, `XY_POLY`, `BICONIC`, `TOROIDAL`, or a diffractive phase `DIFFRACTIVE`, or `COORDBRK` for a row that moves the frame (see below); other types are refused. The values decide the profile; a stated type is checked against them (see below) |
| `norm_radius` | with `ZERNIKE`, `FZERNSAG`, `XY_POLY`, `DIFFRACTIVE` | the normalization radius |
| `sag_terms` | with `ZERNIKE`, `FZERNSAG`, `XY_POLY`; optional with `TOROIDAL` | the shape's terms, `name=value` separated by `;` (see below) |
| `radius_x`, `conic_x` | with `BICONIC` | the radius and conic constant of the section along X |
| `radius_of_rotation` | with `TOROIDAL` | the distance from the vertex to the axis the curve turns about; blank or `inf`: no rotation |
| `phase_terms` | with `DIFFRACTIVE` | the phase in radians, `A1=-300; A2=5.2` (see below) |
| `diffraction_order` | no | the traced order of a `DIFFRACTIVE` surface; blank: 1 |
| `relief_design_nm`, `relief_depth_um`, `relief_levels` | no | the relief of a `DIFFRACTIVE` surface: the vacuum wavelength it is blazed for or its depth, and its number of steps |
| `comment` | no | free text, not imported |
| `elliptical` | no | `yes` selects an elliptical lens-face opening with the two half widths as semi-axes |
| `half_width_x`, `half_width_y` | no | half widths of a rectangular clear aperture, on a mirror, a lens face or an aperture stop in air |
| `aperture_decenter_x`, `aperture_decenter_y` | no | the centre of that surface's clear aperture (round or rectangular) from its vertex: an [off-axis section](#off-axis-sections) |
| `hole_semi_diameter` | no | radius of a mirror's central hole |
| `decenter_x`, `decenter_y`, `tilt_x`, `tilt_y`, `tilt_z`, `tilts_first` | no | the move of a `COORDBRK` row (see below), refused on other rows unless blank or zero |

Accepted alternative header names: `glass` or `medium` for `material`; `sd` or `clear_semi_diameter` for
`semi_diameter` (also `sdia`); `r` for `radius`; `t` for `thickness`; `k` for `conic`; `mech_sd`, `mech` or `edge_sd` for
`mech_semi_diameter`.

**Mirrors and tilts.** After an odd number of mirrors light travels towards −Z, so the spacings there are negative. A row of
type `COORDBRK` is no surface. It moves the frame of every row after it: by `decenter_x` and `decenter_y` in the file's unit,
then by the right-handed `tilt_x`, `tilt_y` (about the new Y) and `tilt_z` (about the newest Z) in degrees, then by its
`thickness` along the new Z. `tilts_first` = `yes` reverses the order, so opposite values undo an earlier row
([details](#coordinate-breaks)). A 45° fold mirror stands between two equal rows:

```csv
surface,type,radius,thickness,material,semi_diameter,tilt_x
1,,100,4,N-BK7,10,
2,,-100,60,,10,
B1,COORDBRK,,0,,,45
3,,inf,0,MIRROR,20,
B2,COORDBRK,,-37,,,45
IMA,,,,,,
```

`read_prescription_project("lens.csv")` opens such a table as a standalone Project, traces the axial ray and compares the
surfaces it meets with the rows. `import_prescription` makes one unit to place in your own Project. It has no light to follow,
so a unit whose light leaves the axis carries the warning `SEQUENCE_NOT_TRACED`. A table with mirrors and no glass needs the
wavelength band directives.

The surface profile is `z(r) = c r^2 / (1 + sqrt(1 - (1 + k) c^2 r^2)) + a2 r^2 + a3 r^3 + a4 r^4 + a5 r^5 + a6 r^6 + ... + a r` with
`c = 1 / radius` and `a` = `linear_sag`. A cone alone (an axicon face) has `linear_sag` and no radius: a face of base
angle alpha (between the cone and a plane normal to the axis) rising toward +Z has `linear_sag = tan(alpha)`, falling
toward +Z `-tan(alpha)`. An odd-asphere prescription whose only term is r^1 (`.zmx` `ODDASPHE` with only its first
coefficient) is this axicon term. On a cylinder (`cylinder_axis`) r is the distance across the straight axis: a conic
and aspheric terms give an acylinder, `linear_sag` a roof.

**Match the powers printed on the drawing.** If a drawing uses a1, a2 and a3 for r², r⁴ and r⁶,
use the CSV columns `a2,a4,a6`. A nonzero `a1` column still gives a cone slope and now produces
`A1_IS_LINEAR_SAG`. The native `aspheric_coefficients` tuple starts at A4. The quadratic term changes
the vertex curvature from c to c + 2 A2. It uses the same additive XY pair as `EVENASPH` in ZMX.
The optional `odd_aspheric_coefficients` tuple holds A3, A5, ..., A19. Include any intermediate zeros.
At the vertex the odd terms contribute zero to both slope and curvature. In the ray solver the A3 term
has a singular second derivative in squared radius, but its product with squared radius tends to zero.
A nonzero `a2` requires a blank type or a radial asphere without `linear_sag` or `cylinder_axis`.
When specifying `XY_POLY` explicitly, include the quadratic pair in `sag_terms` and leave `a2` blank.
Zero and blank values leave the existing profile unchanged.

A front surface with a 15 mm clear radius and a plane back, in mm, can be written as

```csv
surface,type,radius,thickness,material,semi_diameter,conic,a2,a4,a6
S1,EVENASPH,48.81649,5,N-BK7,15,-0.3901432,-3.4000e-4,5.160633e-6,-3.3022e-11
S2,,inf,,,15,,,,
```

After placing the imported lens in a Project, check the [drawing values](../../tests/test_asphere_vendor_power_convention.py)
without tracing rays.

```console
os-optics surface sag project.json --surface S1 --at 0,3,6,9,12,13.8,14.2
```

The JSON arrays `at_mm` and `sag_mm` stay in input order. The last sag here is 2.233636 mm to six decimals.
Coordinates run from the vertex along local Y by default. Use `--axis X` for the other section, or
`--at=-3,0,3` to sample both sides. A point outside the clear aperture rejects the whole list.
Use `--component LENS` to select the instance and the full `--surface L1-S1` to select a compound member.
The command reads surface sequences and surface sets, including members. It accepts the same `--catalog`
and `--configuration` options as `project solids`.

The `type` column is a cross-check, refused (`VALUE_INVALID`) when the row contradicts it: `PLANE` with a radius, a conic
or a `cylinder_axis` or `linear_sag`; `SPHERE` or `CONIC` without a radius; `CYLINDER` without a radius or `linear_sag`;
`AXICON` without `linear_sag`; `SPHERE` with a conic; `STANDARD`, `SPHERE`, `CONIC`, `PLANE` or `CYLINDER` with aspheric
terms (they belong to `EVENASPH`); `STANDARD`, `SPHERE`, `CONIC` or `EVENASPH` with `linear_sag` (it belongs to
`AXICON`); a `cylinder_axis` on any type but `CYLINDER`. A blank type is not checked.

Two-variable sag shapes are chosen by `type` (values in the file's unit; `sag_terms` is one cell, quote it if it holds a
comma):

| `type` | Also | Profile | Columns |
|---|---|---|---|
| `ZERNIKE` | `SZERNSAG`, `ZERNIKE_STANDARD` | adds `sum value Z_i(rho, theta)`: Noll indices, each term of unit RMS over the unit disc | `radius`, `conic`, `a4` .. plus `norm_radius`, `sag_terms = Z4=0.01; Z6=-0.002` |
| `FZERNSAG` | `ZERNIKE_FRINGE` | adds `sum value Z_i(rho, theta)`: Fringe indices, each term of unit peak | as `ZERNIKE` |
| `XY_POLY` | `XY_POLYNOMIAL` | adds `sum value (x / R)^i (y / R)^j` | `radius`, `conic`, `a4` .. plus `norm_radius`, `sag_terms = X2Y0=0.01; X0Y2=0.01` |
| `BICONIC` | | replaces the profile | `radius`, `conic` for the section along Y; `radius_x`, `conic_x` for the one along X |
| `TOROIDAL` | `TOROID` | replaces the profile | `radius`, `conic`, `sag_terms = Y2=1e-4; Y4=-2e-7` (`alpha_i` of `y^(2i)`, in unit^(1 - 2i)) for the curve in the YZ plane; `radius_of_rotation` |

These columns belong to their types: on any other row they are refused (`VALUE_INVALID`). A shape does not combine with
`cylinder_axis` or `linear_sag`, and a biconic or a toroid does not take `a4` .. (`UNSUPPORTED_FEATURE`,
`SAG_SHAPE_COMBINATION_NOT_SUPPORTED`). Piston and tilt terms give constant and linear sag in the surface frame.
A profile undefined in the clear aperture is refused (`SAG_OUTSIDE_DOMAIN`). A Zernike surface whose clear aperture reaches
beyond its normalization radius is imported: the stated terms are evaluated there (`ρ > 1`), and a run states the reach
on the surface (`surface_profiles[].aperture_reach_mm`). The `.zmx` `TOROIDAL` and `BICONIC` conventions apply. The
`radius` is the Y section.

`DIFFRACTIVE` (also `DIFFRACT`, `BINARY`, `BINARY_2`, `DOE`, `KINOFORM`) adds a diffractive phase to a glass surface. Its profile is
the row's `radius`, `conic` and `a4` .. as usual. `phase_terms` `Ai` multiplies `(r / R)^(2 i)`, `R` is `norm_radius` in the file's unit:

```text
surface,type,radius,thickness,material,semi_diameter,norm_radius,phase_terms,diffraction_order,relief_design_nm,relief_levels
OBJ,,inf,inf,,,,,,,
STO,,52.6,4,N-BK7,9,,,,,
2,DIFFRACTIVE,inf,95,,9,10,A1=-300; A2=5.2,1,587.6,16
IMA,,,,,9,,,,,
```

Give `relief_design_nm` or `relief_depth_um` when the relief is known: the run then computes the share of the light in the order. Without one it
bounds the power (`DIFFRACTIVE_RELIEF_NOT_STATED`).

### Materials table

Glasses that the OpenSci catalog does not publish are defined in a `[materials]` table:

| Column | Required | Meaning |
|---|---|---|
| `name` | yes | the name used in the surface table (letters, digits, `.`, `_`, `-`) |
| `kind` | yes (or implied) | `SELLMEIER`, `CONSTANT_INDEX`, `TABULATED` or `CAUCHY_ND_VD`. State the last two explicitly |
| `wavelengths_nm`, `indices` | for `TABULATED` | two semicolon-separated lists of equal length. Give at least two wavelengths in increasing order covering the valid band. The engine interpolates with PCHIP |
| `nd`, `vd` | for `CAUCHY_ND_VD` | index at the d line (>1) and Abbe number (>0), with `index_reference` set to `AIR` |
| `source`, `data_version`, `attribution`, `license` | no | original reference, edition, credit and usage terms |
| `wavelength_unit` | no | `nm` for the band and table. Convert other units before import |
| `measurement_temperature_c`, `measurement_pressure_pa`, `conditions` | no | measurement conditions in °C and Pa and other source notes |
| `b1`, `b2`, `b3`, `c1`, `c2`, `c3` | for `SELLMEIER` | n^2 = 1 + sum b_i L^2 / (L^2 - c_i), with L the wavelength in micrometres under `index_reference` and c_i in um^2 |
| `index` | for `CONSTANT_INDEX` | the refractive index |
| `index_reference` | no | `VACUUM` (default) for vacuum wavelengths and absolute index, or `AIR` for air wavelengths and index relative to air at 20 °C and 101325 Pa |
| `min_nm`, `max_nm` | yes | limits of the material data in the wavelength convention of `index_reference` |
| `absorption_per_mm` | no | bulk absorption coefficient alpha (power falls as exp(-alpha x), x in mm) |
| `display_name`, `basis` | no | a readable name, and where the data comes from (printable ASCII) |

Example with synthetic data

```csv
[materials]
name,kind,wavelengths_nm,indices,min_nm,max_nm,source,data_version,measurement_temperature_c,attribution,license
LAB,TABULATED,400;550;700,1.6;1.55;1.5,410,690,lab study,2,23,Example Lab,local only
```

The [reader](../../src/os_optics/prescription/csv_table.py) preserves these optional details in
`model_materials[].material_source`. Measurement conditions describe the record. They do not change
the reference air, imply a temperature interval or supply a thermal correction. Check the terms before
redistributing the Project. [Offline tests](../../tests/test_portable_materials.py) exercise CSV export,
reload, paraxial calculations and refusals.

A pair of glass constants does not specify a unique dispersion curve. Selecting `CAUCHY_ND_VD`
assumes n = A + B/L² in standard air with L in µm. For d, F and C at 0.5875618, 0.4861327 and
0.6562725 µm, B = (nd − 1) / (vd (1/F² − 1/C²)) and A = nd − B/d².
The [Project](../../src/os_optics/_vendor/shared_contracts/optical_design/optical_model.py) saves the
model and inputs in `model_glass` and verifies the equivalent n² power series when reading it.
This choice applies only to an explicit CSV model glass. The ZMX fallback remains a constant index.

A defined material is held to the same rule as every material of a Project: its refractive index must be real and at
least 1 throughout `min_nm` .. `max_nm`. A Sellmeier term with a pole inside the band (`c_i` between (min_nm/1000)^2 and
(max_nm/1000)^2 um^2, `b_i` not 0), `n^2 < 1` anywhere in the band (checked at 65 evenly spaced wavelengths) or a
constant index below 1 is refused (`MATERIAL_INVALID`, at the material's row).

### Coatings table

Coatings of your own (a measured AR curve, a polarization-resolved spectrum, an angle-resolved table, stated phases) are
defined in a `[coatings]` table, one row per tabulated point; the rows of one coating share its `name`:

| Column | Required | Meaning |
|---|---|---|
| `name` | yes | the coating id used in the surface table (letters, digits, `.`, `_`, `-`; not case-sensitive) |
| `wavelength_nm` | yes | the wavelength of the point under `wavelengths_in` |
| `aoi_deg` | for an angle-resolved table | the angle of incidence in the medium the light arrives from: on every row of the coating (a full wavelength x angle grid, each point once) or on none (a spectrum) |
| `reflectance`, `transmittance` | for an unpolarized spectrum | power fractions (for s / p data: their means, derived when left blank) |
| `reflectance_s`, `reflectance_p`, `transmittance_s`, `transmittance_p` | for s / p data (always for an angle-resolved table) | power fractions per polarization (s: field perpendicular to the plane of incidence) |
| `reflection_phase_s`, `reflection_phase_p`, `transmission_phase_s`, `transmission_phase_p` | no | phases in radians, s and p together, on every row: the same value on every row is a constant phase, otherwise one value per wavelength (the same at every angle of that wavelength), linear between wavelengths |
| `kind` | yes, on the first row | the coating kind, e.g. `ANTI_REFLECTION`, `BEAMSPLITTER`, `DIELECTRIC_HIGH_REFLECTOR` |
| `min_aoi_deg`, `max_aoi_deg` | for a spectrum, on the first row | the angles of incidence the coating holds for (an angle-resolved table: its own angles by default) |
| `aoi_reference` | no, first row | `AIR_EQUIVALENT` (default for a spectrum) or `INCIDENT_MEDIUM` (always for an angle-resolved table) |
| `status`, `display_name`, `basis` | no, first row | the status of the data (default `DECLARED`), a readable name, where the data comes from |

Values between points are interpolated linearly in wavelength (bilinearly in wavelength and angle); beyond the points'
wavelengths or angles the outermost values hold, for traced and left-out light alike, and a traced beam there is
reported out of the model's scope (`OUT_OF_MODEL_SCOPE`). Phases follow the convention
`r = sqrt(R) exp(i phi_r)`, `t = sqrt(T) exp(i phi_t)` in the s / p triad of the Engine with the time dependence
`exp(-i omega t)`: a coated refracting surface uses its transmission phases instead of the bare Fresnel phases. A
definition the coating rules refuse (a missing grid point, R + T above 1, phases that differ between angles) is
`COATING_INVALID` at its row; a defined coating no surface uses is reported (`COATING_UNUSED`) and not imported. A
coating defined in the file takes precedence over a published coating of the same id.

```
[coatings]
name,kind,wavelength_nm,aoi_deg,reflectance_s,reflectance_p,transmittance_s,transmittance_p,transmission_phase_s,transmission_phase_p
MY_AR,ANTI_REFLECTION,450,0,0.01,0.01,0.99,0.99,0.1,0.3
MY_AR,,450,30,0.02,0.005,0.97,0.994,0.1,0.3
MY_AR,,900,0,0.012,0.012,0.988,0.988,0.2,0.5
MY_AR,,900,30,0.022,0.006,0.968,0.993,0.2,0.5
```

## Conventions

- **Sequential.** Surfaces stand in row order on one optical axis, unless coordinate break rows move it. Light starts along +Z
  and turns back at each mirror.
- **Assembly plans.** An assembly plan puts design +Z along lab height, so an imported lens stack stands upright above
  the board, and a long one is reported by the placement findings. Every plan of such a stack also states it with the
  INFO `OPTICAL_AXIS_VERTICAL`, whose details give the turn and the move for the Project. Turn the Project first
  (`os-optics project update`, op `transform` with a rotation about a horizontal axis) to lay its optical axis along the
  board. The imported system aperture cannot turn with it (its entrance pupil stays perpendicular to design Z): remove
  it from the turned copy (`set_value` `system_aperture` `null`; `project check` warns `SYSTEM_APERTURE_AXIS_MISMATCH`
  while it is there) and keep the upright Project for the pupil analyses and prescription export. In a plan the
  imported elements are your own components placed at their design positions: `assembly plan draw` refuses such a
  plan with `DRAWING_NOTHING_TO_DIMENSION`, and `preview`, `view` and `bom --design` show it.
- **Radius sign.** A positive radius has its centre of curvature after the surface (on its +Z side); a negative radius
  has it before the surface. This is the usual convention of lens design programs and of OpenSci's own models, so
  radii are copied unchanged.
- **Units.** Lengths are converted to millimetres exactly (1 in = 25.4 mm, 1 cm = 10 mm, 1 m = 1000 mm). Aspheric
  coefficients scale with the length unit (a2 by unit^-1, a4 by unit^-3, ...). A converted value that has no finite decimal form (a
  curvature or an inch-based aspheric coefficient) is rounded to 28 significant digits, and the report says so.
  Wavelengths are always in nm; `absorption_per_mm` is always per mm.
- **Object and image.** The object row is not geometry: its distance (`inf`, a number, or blank) is recorded in the
  report. The image row is not an element: the last surface's thickness tells where the image plane is, and the report
  gives its position (`image_plane_z_mm`), for example to place an observation plane there. That thickness is never
  geometry: `0` puts the image on the last vertex, a negative value before it (a virtual image; warning
  `IMAGE_BEFORE_LAST_SURFACE`), and `inf` at infinity (an afocal lens: no image plane is reported).
- **Media.** The medium before the first surface is the one the object row names (`material`; `GLAS` in `.zmx`, `GLA` in `.len`, the third
  value of `SO` in `.seq`), the medium after the last surface the one that surface names. Blank is air. For a liquid or a glass there, see
  [object and image spaces](#object-and-image-spaces-that-are-not-air).
- **Values are kept exactly as written**: no number passes through a binary floating-point value, except the member
  positions in the unit, which are the nearest double of the exact sum of the thicknesses.

### Object and image spaces that are not air

An object under water or oil, or a sensor on its cover glass, is imported as part of the design (`prescription/spaces.py`). The native model
has elements in one environment, so the first or last element goes on in that medium past the object or image plane and ends in a plane face
there. Its row in `members` lists that face as `(object space)` or `(image space)`, and the report names the media as `object_space_medium` and
`image_space_medium`.

- The field sources start in the object medium and the image observation lies in the image medium (`medium`). Field angles, object heights
  and an object-space NA are those in the medium, so the NA can exceed 1.
- The image plane absorbs, so the closing face behind it returns no light. In a unit (`import_prescription`) you place the planes: give them the
  medium and `absorbing: true`.
- A floating stop is written as the entrance pupil it has in the object medium. An image-space f-number with an object in a medium leaves
  the Project without a system aperture (`ENTRANCE_PUPIL_NOT_LOCATED`).
- Refused: glass after the last surface without an image row or without a finite distance to the image, an image decentred or tilted in the medium,
  an evacuated space on one side of a design in air.
- `.zmx`: an object medium that no material answers to and whose index the file does not state is read as air (`END_MEDIUM_NOT_MODELLED`).
  A glass on the image row lies behind the image and is not modelled (same code).

`tests/test_immersed_prescription.py` compares pupil rays with a separate Snell trace (1e-11 mm).

## What the import produces

- **Elements.** A run of surfaces from one with air before it to the next one with air after it is one element: a
  singlet, a cemented doublet, a cemented triplet. Each element is a `SURFACE_SEQUENCE` model with surfaces `S1`, `S2`,
  ... and the glasses between them, its first surface at its own origin.
- **Aperture stop.** An uncoated plane stop with air on both sides becomes an `APERTURE_STOP` model: an opaque plate in that plane
  with a circular opening of the stop's semi-diameter. A stop on a refracting surface is that surface's clear aperture.
- **Curved stops and freestanding coatings.** A curved stop, curved explicit aperture or coated surface
  with air on both sides becomes a one-face `SURFACE_SEQUENCE` with `substrate_free: true`. The clear
  opening and opaque rim follow the stated sag. A ray in the opening sees air on both sides, so it
  continues straight. If present, a coating acts on the transmitted branch, including any
  specified transmission phase. Reflection is not followed. A marked stop uses this same face for
  the pupil and the coating. A stated mechanical radius sets its opaque outline. For a stop or an
  explicit aperture without a wider outline, the importer adds a 2% rim and reports `STOP_PLATE_SIZED`.
- **Other air surfaces.** An uncoated surface with air on both sides and no explicit aperture or stop (a dummy or reference surface) has no
  effect; it is not imported and the spacing continues to the next surface. The report lists it.
- **Outline.** Each surface with a `mech_semi_diameter` is edged there: its profile reaches that radius, and beyond
  it the surface continues as a flat face at its rim height (the ground flange) out to the outline of its glass. The
  element's outer radius is the largest `mech_semi_diameter` of its surfaces; a surface without one counts with its
  `semi_diameter` and reaches the outer radius. So a meniscus whose steep surface is edged at 10.2 mm inside a 12 mm
  element keeps its prescribed thickness: only the glass between the surfaces, each held at its own edge, must have a
  positive thickness. The model states the edge on the surface (`edge_radius_mm`) when it is smaller than the outer
  radius, and the report lists every surface's edge (`surface_edge_radii_mm`). Light between a clear aperture and the
  outline of its glass is blocked.
- **Edge of a surface without `mech_semi_diameter`.** A surface that states no `mech_semi_diameter` and whose profile
  ends before the element's outer radius (a steep face beside a wider one), or leaves no glass there, is edged at its
  own `semi_diameter` and held flat beyond it, when that makes the element a valid solid. The report lists each such
  surface in the member's `derived_edges` (`surface`, `edge_radius_mm`, `basis` `CLEAR_SEMI_DIAMETER`); the model is the
  one the same table gives with that value written in `mech_semi_diameter`. A `mech_semi_diameter` you state is never
  replaced: a profile that does not reach it is `EDGE_INVALID`.
- **Edge check.** The report gives each element's `edge_thickness` (per glass: the thickness at that glass's outline, the
  clear diameter it serves and their ratio) and `mechanical_to_clear` (per surface: its edge over its clear semi-diameter).
  The import and the optical-solid check (`project check`, `project solids`) warn with the same limits
  (`EDGE_THICKNESS_IMPLAUSIBLE`, `EDGE_FAR_BEYOND_CLEAR_APERTURE`) when an element's edge is more than 1.5 clear
  diameters thick (beyond every published product: its molded aspheres with wide flanges reach 1.30) or its glass reaches
  beyond 3 clear radii. Each warning identifies the element and the ratio. For a declared lens above the review
  ratio (0.35 by default) and up to and including 1.5, the import marks the `edge_thickness` row
  `above_review_ratio: true` and the optical-solid check reports INFO. Catalog models skip this review tier.
  A typical mounted lens has an edge thickness of 4% to 12% of the smaller clear diameter. In optical catalog
  `2026-12-03.1`, 945 of 1,872 glass gaps fell in this range. Seven exceeded one clear diameter, including
  wide-flange aspheres. A ratio over 1 alone therefore does not establish an invalid solid.
  The two review thresholds include equality. For these comparisons only, both import and solid checks allow
  four units in the last place of the threshold for binary rounding. This keeps a 2.1 mm edge on a 6 mm clear
  diameter at 35%. Solid checks also allow for rounding each vertex position when subtracting the two
  coordinates. Explicit manufacturing limits and surface-crossing checks are unaffected. The
  review ratio is `edge_review_ratio` of the import (`import_prescription`, JSON option), of `inspect_optical_solids` /
  `check_project`, and `os-optics project solids --edge-review-ratio R`; declare a range with the directives above to
  have anything outside it refused.
- **Crossing profiles.** The optical-solid check also compares the two surfaces of every glass by their own profiles over
  the clear aperture of either, none held flat at its edge. Where they cross there (a surface edged smaller than the
  other's clear aperture, whose flat hold keeps the drawn glass positive), the Project is refused with
  `SURFACES_INTERSECT`, the thickness between the profiles and where it is; each gap's
  `clear_aperture_min_thickness_mm` reports the smallest one.
- **Stop plate.** The stop plate's outer radius is the stop row's `mech_semi_diameter`. Without one, the plate extends to
  the largest element outline, cut back where a neighbouring element would reach the plate, and never smaller than the
  opening. The report gives the radius used.
- **The unit.** One `COMPOUND` model holds every element and stop at its position along +Z; the unit's origin is the
  first surface's vertex. Its envelope is a cylinder around all members, and its ports are `IN` (front) and `OUT`
  (rear), both along +Z. The model ids are `<model_id>` for the unit and `<model_id>-L1`, `<model_id>-L2`, ...,
  `<model_id>-STOP` for the members. For radial and cylindrical profiles, the axial extent includes
  interior extrema and each surface's own edge before any flat continuation. The importer bounds
  the slope on successive radial intervals, keeps outer bounds at its subdivision limit and rounds
  the envelope outward to 0.000001 mm. Two-variable freeforms still use directional sampling.
- **Materials and coatings.** Every material and coating used is stored in the Project (`model_materials`,
  `model_coatings`), so the Project holds the complete lens and does not change when the catalog is updated. A glass
  copied from the catalog keeps the published basis with `; copied from public optical catalog <version>` appended:
  the same copy the native component library and `catalog_model` make. A coating the Project already declares with
  identical content is shared; the same id with different data is refused (`PROJECT_INVALID`).
- **Importing into a Project that already has the glass.** A material with the same id is shared when its physics is
  the same (dispersion, valid band and bulk absorption; its name and basis are only provenance), so a native N-BK7 lens,
  a declared copy of a catalog N-BK7 lens and an imported N-BK7 prescription use one N-BK7, even when copied from
  different catalog releases. The Project keeps its own entry. Copies whose physics differs are refused
  (`PROJECT_INVALID`, naming what differs); give one of them another material name.
- **Provenance in the Project.** The unit's `display_name` ends with the format and the SHA-256 of the imported text,
  `(csv-surface-table/1, source SHA-256 <64 hex digits>)`; each member's `display_name` names its source rows and the
  format. The same SHA-256 is the report's `source_sha256`.
- **Component.** A suggested component (`custom_part` with `optical_model_id`) places the unit; `--into` / `into` adds it
  to your Project.
- **Report.** Counts, the wavelength band and where it comes from, the object and image, every member with its source
  rows, the assumptions made, and warnings.

## Glass names

A material name in the surface table is found:

1. in the file's `[materials]` table (exact name, not case-sensitive);
2. in the OpenSci catalog's published materials: by exact name, or with spaces, `-`, `_` and `.` ignored (`NBK7` finds
   `N-BK7`; the report notes it). If such a loose name matches more than one published material, the import is refused
   and the candidates are listed.

The published dispersion of a catalog glass is copied into the Project as it is. With the glass source `inline`, only
the file's own materials are used. If a glass cannot be found, the error names it, lists the closest published names
and explains how to define it.

A maker the file names (`CDGM:FPL53`, or `FPL53` with `glass_manufacturer` `CDGM`) is kept through every fallback, and
a stable id takes no maker (`CDGM:ID:F2` is refused; write `ID:F2` alone). A
designation that maker reissued under a version prefix is read as its current record (`GLASS_RENAMED`). Another maker's
glass of a similar name is not: with the `unknown_glass` option `refuse`, and with the default `substitute` when the
named maker publishes nothing close, the import stops with `GLASS_UNKNOWN`. The default `substitute` opens an unpublished
name with the closest published glass and reports `GLASS_SUBSTITUTED`; for a named maker only that maker's glass stands
in. `substitute_any_maker` also lets the closest glass of another maker stand in, and only when the named maker has none.
The report's `glasses` entry then states `requested_manufacturer`, `cross_maker`, the substitute's `manufacturer` and
its `source_edition`.

### Pinned AGF materials

The [local AGF reader](../../src/os_optics/prescription/agf.py) accepts an explicit selection of local records through
the Python `catalog` argument. It does no discovery and changes no public store. See the
[example](../en/catalog.md#open-a-prescription-with-a-local-agf-file) and [regression cases](../../tests/test_prescription_agf.py).
An `AgfSource` takes the original bytes, a separately trusted SHA-256 digest, optional manufacturer and optional
encoding. By default it recognizes UTF-8 and byte-order-marked UTF-16. Give an explicit codec for legacy files.
The reader verifies each file before decoding. Keep the digest independent of a newly received file.

`read_agf_catalog(sources, catalog_version=..., materials=..., substitutions=...)` uses catalogue tags as source
keys. The release label has the catalog contract's `YYYY-MM-DD.N` format. Each stable material id maps to one
`TAG:DESIGNATION`. A repeated designation within one tag is ambiguous. Use distinct tags and ids to compare
the same name across makers or editions. The [shared resolver](../../src/os_optics/prescription/glass.py)
honors a stated manufacturer, exact id or catalogue order. A pinned selection refuses missing or out-of-order
grades without a loose spelling match, guessed replacement or constant-index fallback. An explicit substitution
maps a name as written to a selected id. It remains effective under `unknown_glass="refuse"`. Check
`GLASS_SUBSTITUTED` and `report.glasses[].substituted_for`. Explicit `ID:` references cannot be remapped.

For selected records, NM and CD formulas 1, 2 and 3 become the existing power series, Sellmeier and Herzberger
laws. LD limits are in air micrometres. The [reader](../../src/os_optics/prescription/agf.py) uses air at 101325 Pa
and the record’s TD reference temperature for both wavelengths and relative indices.
[Without TD](../../tests/test_prescription_agf.py), the reference temperature defaults to 20 °C. When the respective
lines lie in the LD interval, the calculated d-line index and Abbe number must agree with NM within 0.00005
and 0.01. The d, F and C air lines are 587.5618, 486.1327 and 656.2725 nm. A saved surface index, when present,
is checked against the selected d-line index to the same tolerance unless the user requested a substitution.
TD supplies the Schott thermal coefficients and reference temperature. Its seven fields give no valid temperature
interval. IT transmittance and thickness are copied as measured rows in wavelength order. A unit transmittance
row alone cannot establish losslessness across a band. Prices, expansion data and ordering status are outside
this optical import.

`report.glasses` lists the source tag and row, file and record digests, formula and limits. The record digest covers
the decoded NM block, including auxiliary lines, joined with LF and encoded as UTF-8. The Project copy records
the file digest in `copied_from.source_edition`. A merge refuses a conflicting existing copy. The
[material comparison](../../src/os_optics/catalog_copy.py) checks declarations of scalar absorption,
scattering and anisotropy for pinned AGF copies. Missing absorption data leaves transmitted power bounded
above, while explicit zero states a lossless absorption model. For two selections
with common stable ids, `compare_agf_materials(before, after, wavelengths_air_nm=[450, 550, 650])` reports both
curves, record equality and the maximum absolute index difference. The indices are relative to reference air,
each at its own stated reference temperature. Missing records yield a null comparison. Out-of-band sampling fails.

Private air tables and AGF intervals round inward at the probe grid of 0.000001 nm in vacuum.
The [boundary check](../../src/os_optics/prescription/air_band.py) retains the original air lines so that a
supported endpoint can round inward with `CONVERSION_ROUNDED`. A line outside the physical interval is refused
even when rounding would make it indistinguishable from an endpoint.

## Wavelength band

With `#! wavelengths_in = AIR`, the [CSV reader](../../src/os_optics/prescription/csv_table.py) converts the two
design limits and coating wavelengths to vacuum at the file's temperature and pressure. It rounds each to the
nearest 0.000001 nm with ties to even, independent of the caller's decimal context. This keeps a spectral
line at either endpoint inside the band. At 20 °C and 101325 Pa,
the F and C lines at 486.1327 and 656.2725 nm in air give the inclusive vacuum band 486.266176–656.450687 nm.
Zero pressure leaves the wavelengths unchanged. A band supplied as an import option is already in vacuum.

Each material law has its own `index_reference`. For a law on air wavelengths the material's vacuum limits
are rounded inward to 0.001 nm to keep evaluations inside the measured range. The
[endpoint tests](../../tests/test_prescription_environment.py) cover both conventions and their intersection.

The imported models are valid over one wavelength band: the one you give (option or directives), or, if you give none,
the band that every material and coating used shares. A band you give that reaches beyond the valid band of a material
or coating is narrowed to the part all of them cover; the report's `wavelength_band_nm` holds the narrowed band and a
`BAND_NARROWED` warning names what limits it. A band none of which they all cover is refused (`MATERIAL_OUTSIDE_BAND`).

## Elliptical apertures and joined prisms

The [CSV and LEN readers](../../tests/test_prescription_lens_face_apertures.py) support an elliptical
clear aperture on a lens face. In CSV give `elliptical=yes` with both half widths. In LEN give
`ATP A 1` with `AAC A 4` and the two coordinate intervals. The round glass must contain the bounding
rectangle. The optical opening uses the inscribed ellipse.

To import a catalog product formed of joined bodies, use
`os-optics project model-from-catalog SKU` and insert the full `optical_models` list and the
returned materials and coatings. The first model is the unit. See
[catalog polarizing prisms](PHYSICS_SCOPE.md#catalog-polarizing-prisms-joined_bodies-catalog-schema-35).

## Not imported

These are refused with an `UNSUPPORTED_FEATURE` error naming the row:

- a break inside glass other than the two-plane bodies above;
- an elliptical clear aperture outside a lens face, and a rectangular or decentred one on a plane in air that is no aperture stop;
- curved mirrors in glass and folds with additional internal faces;
- non-sequential surfaces, gradient-index media, gratings, holograms, ideal paraxial surfaces, and a diffractive phase on a
  mirror or with air on both sides;
- profiles other than plane, sphere, conic, radial asphere, axicon, cylinder, Zernike, XY polynomial, biconic and toroid
  (extended polynomial, Chebyshev, Q-type, ...).
- a tilted image inside a medium other than air, and an evacuated object or image space;
- a freestanding coating inside a vacuum gap;
- more than 16 surfaces in one element or more than 64 elements and stops in one lens.

## Errors

An import is complete or refused; part of a lens is never imported. The file is checked in three steps -- the table
itself (layout, values, units), then its glasses and coatings, then the lens geometry -- and a refusal lists every
problem of the first step that has any, each with a code, a message saying what to change, and a location (`row`: the line of the file, counting from 1; `column`;
`surface`: the label; `section`).

| Code | Meaning |
|---|---|
| `OPTIONS_INVALID` | an unknown option or a bad option value |
| `FORMAT_UNSUPPORTED` | a format the import does not read |
| `TEXT_INVALID` | empty, not UTF-8, or a quoted cell that is not closed |
| `DIRECTIVE_INVALID` | an unknown directive or a bad directive value |
| `UNITS_INVALID` | a unit other than mm, cm, m, in |
| `UNITS_CONFLICT` | the `units` option names another unit than the file's `units` directive |
| `SECTION_INVALID` | an unknown or repeated `[section]` |
| `COLUMN_UNKNOWN` | a column the table does not have, holding values and not named in `ignore_columns` |
| `COLUMN_DUPLICATE` | a column given twice, or both `radius` and `curvature` |
| `COLUMN_MISSING` | a required column is absent |
| `FIELD_MISSING` | a required value is empty |
| `VALUE_INVALID` | not a number, a number beyond 1e-300 .. 1e300 in magnitude, a surface label that is not printable ASCII, a `type` the row contradicts, or not one of the accepted words |
| `ROW_INVALID` | a value in a cell that has no column header |
| `SURFACE_ORDER_INVALID` | the object row is not first, the image row not last, a label is repeated, or there is no element or stop |
| `THICKNESS_INVALID` | a zero, negative or infinite spacing between two surfaces (the last surface's thickness is only the image distance) |
| `GLASS_UNKNOWN` | a material neither defined in the file nor published |
| `GLASS_AMBIGUOUS` | a loose name that matches several published materials |
| `MATERIAL_INVALID` | an incomplete or inconsistent material definition, or one whose index is not real and at least 1 throughout its band |
| `MATERIAL_OUTSIDE_BAND` | no part of the band is inside the valid band of every material and coating used, or they share none |
| `COATING_UNKNOWN` | a coating neither defined in `[coatings]` nor published |
| `COATING_INVALID` | an incomplete coating definition (a missing grid point or value) or one the coating rules refuse (R + T above 1, phases that differ between angles, a spectrum without its angle range) |
| `SURFACE_INVALID` | a surface the model refuses, e.g. a radius smaller than its semi-diameter |
| `SURFACES_INTERSECT` | two consecutive surfaces meet inside their clear aperture |
| `EDGE_INVALID` | a `mech_semi_diameter` smaller than the `semi_diameter`, a surface whose profile does not reach its edge, glass with no thickness out to the outline, or an element outside a range the file declares |
| `BODIES_INTERSECT` | two elements, or an element and the stop plate, overlap |
| `UNSUPPORTED_FEATURE` | see "Not imported" |
| `MODEL_INVALID` | the imported model is refused by the Project contract (the message says why), e.g. cylinders along different axes in one element |
| `PROJECT_INVALID` | the Project to import into is not valid, or an id in it conflicts with the import (a material: different physics) |

## Examples

A Cooke triplet with a glass defined in the file and a stop in the air space:

```
#! format = csv-surface-table/1
#! name = Cooke triplet
#! units = mm
[surfaces]
surface,radius,thickness,material,semi_diameter,mech_semi_diameter,stop
OBJ,inf,inf,,,,
1,22.01359,3.25896,XSK16,9,10,
2,-435.7604,6.00756,,9,10,
3,-22.21328,0.99997,F2,6.5,7.5,
4,20.29192,2,,6.5,7.5,
STO,inf,2.75,,5,,yes
6,79.6836,2.95208,XSK16,7.5,8.2,
7,-18.39533,42.20778,,7.5,8.2,
IMA,,,,,,

[materials]
name,kind,b1,b2,b3,c1,c2,c3,min_nm,max_nm
XSK16,SELLMEIER,1.34317774,0.241144399,0.994317969,0.00704687339,0.0229005,92.7508526,310,2500
```

A front stop, a cemented doublet and a coated singlet, in inches:

```
#! units = in
#! wavelength_min_nm = 450
#! wavelength_max_nm = 850
surface,radius,thickness,material,semi_diameter,mech_semi_diameter,stop,coating
OBJ,inf,inf,,,,,
STO,,0.2,,0.25,0.5,yes,
1,2.4,0.25,N-BK7,0.4,0.5,,
2,-1.7,0.1,N-SF5,0.4,0.5,,
3,-5,0.5,,0.4,0.5,,
4,3,0.15,N-BK7,0.4,0.5,,AR_400-1100R0.01T0.99_AOI0-10
5,inf,2,,0.4,0.5,,AR_400-1100R0.01T0.99_AOI0-10
IMA,,,,,,,
```

These two files are part of the engine's tests (`tests/fixtures/prescriptions/`).
