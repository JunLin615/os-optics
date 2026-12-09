# Exporting a lens prescription

Write a coaxial Project's optics as a sequential prescription file for another optical design program, with a report
that says, feature by feature, what the file holds. This is the reverse of
[opening a prescription file](PRESCRIPTION_IMPORT.md#open-a-prescription-file).

## Export a Project

```sh
os-optics project export-prescription telescope.project.json --out telescope.zmx --report telescope.export.json
os-optics project export-prescription zoom.project.json --configuration config-2 --out zoom-2.zmx
os-optics project export-prescription telescope.project.json --format surface-table-json --out telescope.table.json
```

The command prints a short result and writes the report with `--report`. Exit code 0 means the file was written; the
report's `status` is `EXACT` or `DEGRADED`. Exit code 65 means the export was refused: the report is printed and no
file is written. Exit code 64 is a usage error, a file that cannot be read or written, or a `--catalog` file that is not a usable
catalog. It is also returned, before anything is read or written, when `--out` and `--report` name one file, or when
an output names the Project or the catalog. A different spelling of the same path, a symlink or a hard link counts as
the same file. The `.zmx` file is written before the report, so a report on disk never states a write that failed. A refused
export leaves an existing `--out` file as it was. `--glass model` writes every
glass as a model glass; `--catalog FILE` uses that public optical catalog; `--no-read-back` skips the
[read-back](#verification).

```python
from os_optics.prescription import export_prescription, extract_surface_table

result = export_prescription(project, format="zemax-zmx/1", configuration_id=None, glass="name")
if result.ok:
    Path("telescope.zmx").write_text(result.text, encoding="utf-8", newline="")
print(result.report["status"], result.report["refused"])

table, entries = extract_surface_table(project)  # the ordered surface table alone
```

The JSON API has the same call: `export_prescription(document, options)` returns `{"ok", "format", "text", "report"}`
(`options`: `format`, `configuration_id`, `glass`, `read_back`). `capabilities()["prescription_write_formats"]` lists
the formats.

| Format | Writes |
| --- | --- |
| `zemax-zmx/1` (`zmx`) | A sequential `.zmx` text prescription: the subset of the text format below, written from its publicly documented structure. It is ASCII with CRLF line ends. |
| `surface-table-json/1` (`surface-table-json`) | The ordered surface table itself (`opensci.surface_table`, version 1), as deterministic JSON. |

The export states no compatibility with any vendor program. It writes the records the engine's own
[`.zmx` reader](PRESCRIPTION_IMPORT.md#reading-zmx) reads, and the read-back proves that reader opens them.

## What is exported

The export unit is a whole Project in one configuration. A Project that declares configurations needs
`--configuration`; the file holds that state only.

**Supported subset.** Every optic must be a component with a declared optical model on the Project's Z axis:
position `x = y = 0` and the identity rotation (the quaternion `[1, 0, 0, 0]` or its equal, `[-1, 0, 0, 0]`).

- A `SURFACE_SEQUENCE` model may have transmitting surfaces, glass media, and Project air between elements.
  Spherical, conic and even aspheric profiles are supported. EVENASPH holds A4 to A16. An `r^2` term counts when it is
  written as the rotationally symmetric XY polynomial that an import makes of it.
- An `APERTURE_STOP` model may have a circular opening in a round plate.
- Field sources must be Gaussian beams pointing toward +Z. A source that points backward or across the axis is
  refused (`FIELDS_UNDETERMINED`), for a finite object as for one at infinity, whether or not the read-back runs.
- There may be one observation plane on the axis facing +Z: the image. A plane attached to a component
  (`device_instance_id`) is placed through that component's pose.
- The Project must declare a system aperture with one of the four [kinds](SYSTEM_APERTURE.md).

**Surface order.** The export proves the sequential order instead of sorting vertices by z.

- Elements are ordered by their first vertex. Each element must end on the axis no later than the next one begins.
- An aperture plate is placed where its plate meets the light, at its opening radius. It comes after every element
  whose rear surface (held flat beyond its edge) it follows, and before every element whose front surface it precedes.
- A stop that a file placed inside the sag of the next element therefore keeps its place and its negative spacing.
  For example, `US04384765-1.zmx` has its stop 0.024 mm past the vertex of the following lens.
- A plate that crosses an element at its opening radius has no sequential place: `ORDER_UNPROVEN`.
- Every field source must start before the first element, and the image plane must lie after the last one. Each end
  element is bounded by its face's sag, sampled from the axis to its mechanical edge. A source or image plane inside
  the train would let light skip optics it meets natively: `ORDER_UNPROVEN`.
- The engine projects a `FLOAT_BY_STOP` stop through the components in their listed order. That order must be the
  axial order up to the stop, or the file would state a different entrance pupil: `STOP_UNDETERMINED`.

**Mapping to `.zmx`.**

| Project | `.zmx` |
| --- | --- |
| Surface radius | `CURV`. This is 1 / radius with the fewest digits (at least 28) whose reciprocal is the radius again; every digit is written. |
| Conic, A4 .. A16 (`r^2`) | `CONI`; `TYPE EVENASPH` with `PARM 1..8` |
| Vertex positions (component pose + `vertex_z_mm`) | `DISZ`: the exact signed difference between consecutive vertices. A pose is read as the shortest decimal of its binary64 value. |
| Medium after a surface | `GLAS`; see [glass](#glass) |
| `clear_radius_mm`, the surface's edge | `DIAM` (clear semi-diameter), `MEMA` (mechanical semi-diameter) |
| Aperture plate | A plane surface: `DIAM` opening, `MEMA` plate radius, and `CLAP` when it is not the stop |
| Stop | `STOP` on the surface the system aperture names (`FLOAT_BY_STOP`). For the other kinds, it goes on the one surface whose paraxial image through the surfaces before it is the Project's entrance pupil (within 1e-9 mm), using the trace's own indices at the primary wavelength (`STOP_LOCATED`). |
| System aperture | `ENPD`, `FNUM`, `OBNA` or `FLOA` |
| Field sources, finite object | `FTYP 1`: object heights from the source positions; the object distance from the shared source plane. The direction of each source is not written: the reader aims the chief ray at the entrance pupil centre. |
| Field sources, object at infinity | `FTYP 0`: angles from each source's rotation, with tan θx and tan θy per axis. The angle is written as the shortest decimal whose import rebuilds that rotation exactly. |
| Spectrum (vacuum wavelengths, powers) | `WAVM` air wavelengths in µm with weights relative to the strongest line, `PWAV` the system aperture's primary wavelength. A primary line of zero weight is kept with weight 0. |
| Environment | `ENVD` temperature in C, pressure in atm |
| Image plane | The last `DISZ` and the image `DIAM` (a centred circular aperture) |
| Component and surface ids | `COMM component/surface` |

### Wavelengths

The Project holds vacuum wavelengths; a `.zmx` file states wavelengths in air at its system temperature and pressure.
Each line is written as `l_air = l_vac / n_air(l_vac)`, using the Project's air model (`EDLEN_1953_OPTICSTUDIO`) at the
Project's environment. The value has the fewest digits for which the reader's conversion (`air_to_vacuum_nm`, quantized
to 1e-6 nm) gives the Project's vacuum wavelength back (`WAVELENGTH_AIR_CONVERTED`, which lists each line).
`WAVELENGTH_AIR_ROUNDED` appears if no value up to 40 digits converts back, or the wavelength is too large to quantize. The d line, 587.721865 nm in vacuum, is
written as `0.5875618`.

### Glass

- **`--glass name`, the default.** A material that is the public catalog's copy of a glass is written by its
  designation, with its catalogue in `GCAT`: `GLAS LAC7 0 0 1.6515987832 58.40390691 ...` (`GLASS_CATALOG_NAME`).
  - This applies only when the catalog in use publishes that glass with the same physics as the Project's copy.
  - The designation must single the glass out. A record answers to a name through its designation, its aliases or its
    stable material id, as the reader resolves names. If another record of a catalogue that `GCAT` lists answers to the
    same name (`F5` in both CDGM and SCHOTT), the glass is written as a model glass and the entry says why. Catalogue
    tags and manufacturers are compared without case, and `GCAT` states them in capitals.
  - The designation and its catalogue tag must each be one token of the record. The designation must not be a word the
    reader takes as something other than a catalogue name: `AIR`, `MIRROR`, `VACUUM`, a name beginning `___` (a model
    glass) or `ID:` (a material id). Such a glass is written as a model glass, and the entry says why.
  - n_d and V_d are relative to air at 20 C and 101325 Pa, on the d, F and C air lines. They are stated for reference;
    the target supplies the dispersion from its own catalogue.
- **A material without catalog provenance**, and every material under `--glass model`, is written as a model glass
  `GLAS ___BLANK 1 0 nd vd ...` (`MODEL_GLASS`, DEGRADED).
  - The target approximates the dispersion from n_d and V_d.
  - This engine's `.zmx` reader reads a model glass as a constant index, so the read-back reports the index difference.
    It also reads that n_d as an absolute index, although the format states it relative to air. Even at the d line,
    the reported difference is therefore about n (n_air - 1), 4e-4 for a typical glass.
- **A constant (dispersionless) index**, or any index that is the same at the F and C lines (V_d undefined), has no
  model-glass form: `MODEL_GLASS_CONSTANT`, REFUSED. A material whose band does not reach the F or C line has no V_d
  either, but for a different reason, and is refused as `MATERIAL_UNREPRESENTABLE`.

A glass is never renamed to a near match, and an unknown material is never given a catalogue name. A material's
bulk absorption, spectral loss and thermo-optic data reach the target only with a catalogue name, which carries the
glass's own data. Scattering never does. Data the file loses is listed as `MATERIAL_DETAIL_NOT_EXPORTED` (DEGRADED).
The surface table JSON states each material in full (`definition`).

## The report

```json
{"format": "zemax-zmx/1", "status": "DEGRADED", "written": true, "configuration_id": null,
 "entries": [{"code": "STOP_LOCATED", "status": "EXACT", "where": "L3/S2", "field": "entrance_pupil_z_mm", "detail": "..."}],
 "refused": [], "counts": {"surfaces": 8, "elements": 4, "apertures": 0, "materials": 2, "fields": 2, "wavelengths": 3},
 "surface_table": {"schema": "opensci.surface_table", "version": 1, "...": "..."},
 "read_back": {"reader": "...", "independent": false, "opened": true, "surface_table_equal": true,
               "max_index_difference": 0.0, "source_pose_max_difference": 0.0}}
```

Each entry is `{code, status, where, field, detail}`. `where` names the component, the surface
(`component/surface`), the material, the source or the observation. `status` is one of:

- `EXACT`: the file states the feature as the Project does.
- `DEGRADED`: the file states a valid approximation; `detail` names the consequence.
- `REFUSED`: the file would change the optics, so it is not written.

The report's `status` is its worst entry. The surface table is the input the [kit's](https://github.com/JunLin615/os-optics-kit)
manufacturing outputs read.

### Not exported

These are refused with the code shown, and no file is written:

| Code | Feature |
| --- | --- |
| `CONFIGURATION_REQUIRED`, `CONFIGURATION_UNKNOWN` | A Project with configurations and no valid selection. A multi-configuration file is not written. |
| `NON_COAXIAL_POSE` | A decentred or tilted optic or image plane, and a reversed element on a reflected leg |
| `REFLECTION_UNSUPPORTED` | A mirror or any surface traced `REFLECTED`. Folded paths are not unrolled. |
| `COMPOUND_UNSUPPORTED` | A `COMPOUND` unit. Place its members as components, as opening a prescription file does. |
| `MODEL_KIND_UNSUPPORTED`, `PRODUCT_UNSUPPORTED` | Any other model kind, a catalog product without a declared model, a modulator pattern |
| `SURFACE_TYPE_UNREPRESENTABLE` | Zernike, XY-polynomial, biconic and toroidal sag; cylinders; axicons; non-circular or decentred apertures; holes; scatter; more than A16 |
| `APERTURE_UNREPRESENTABLE` | A non-circular, decentred or obstructed aperture, or a sample in an opening |
| `VACUUM_GAP_UNSUPPORTED`, `GRIN_UNSUPPORTED`, `MATERIAL_UNREPRESENTABLE`, `MODEL_GLASS_CONSTANT` | An evacuated gap inside an element; a gradient index; birefringence; a material without n_d / V_d or with a constant index (as a `.zmx` glass) |
| `ORDER_UNPROVEN` | Elements that overlap on the axis; a plate that crosses an element; a field source after the front of the first element; an image plane before the back of the last element |
| `STOP_UNDETERMINED`, `APERTURE_UNDEFINED`, `FIELDS_UNDETERMINED`, `WAVELENGTHS_UNDETERMINED` | No surface images to the Project's entrance pupil, a floating stop projected through components listed out of axial order, or no system aperture, fields or wavelengths, all of which a `.zmx` file states. With no field source, the system aperture's primary wavelength is written alone (`WAVELENGTHS_UNDETERMINED`, DEGRADED). |
| `SOURCE_UNSUPPORTED`, `OBSERVATION_AMBIGUOUS` | A source that is not a Gaussian beam; more than one observation plane |
| `READBACK_FAILED` | The engine's reader refuses the written text |

Input that cannot be exported at all is refused the same way: `OPTIONS_INVALID` (an unknown option or value),
`FORMAT_UNSUPPORTED`, `PROJECT_INVALID` (not a valid Project document) and `NO_OPTICS` (no `SURFACE_SEQUENCE` element on
the axis). `CONFIGURATION_SELECTED` (EXACT) records the configuration a Project with several was exported in.

These are written with a `DEGRADED` entry:

| Code | What happens |
| --- | --- |
| `EDGE_AS_OPAQUE_RIM` | Native elements block light between the clear aperture and the glass outline. The file states `DIAM` and `MEMA`, which a sequential program need not apply as apertures. |
| `FIELD_WEIGHTS_UNKNOWN` | The Project carries no field weights, so the target applies its default. |
| `FIELD_AIM_NOT_EXPORTED` | A field probe is not aimed along the field's chief ray through the stop's paraxial entrance pupil centre, within 1e-9. For a finite object this is its direction; for an object at infinity, its launch point. The file states only the field point, and the target aims the chief ray at the pupil centre, so natively the probe samples another ray of that field. An import aims each probe this way. |
| `COATING_NOT_EXPORTED` | A coated surface is bare (Fresnel) in the file. |
| `PUPIL_CLIPPED` | Natively the optics clip the declared entrance pupil: a stop or clear aperture is narrower than the beam. The export traces the pupil rim at the primary wavelength from an on-axis field (`trace_system_pupil`), names the surface where the rays end and states from what share of the pupil radius they are clipped. The file's target fills the declared pupil, because its semi-diameters do not clip. `US04384765-1.zmx` has fixed semi-diameters, and its last lens clips its F/0.6 beam from 96% of the pupil radius. A paraxial image of the stop is not used for this check: behind strongly aberrated optics it misjudges the stop. |
| `MATERIAL_DETAIL_NOT_EXPORTED` | Absorption, spectral loss or thermo-optic data under a model glass, or scattering under any glass, which the glass record does not hold |
| `MODEL_GLASS` | See [glass](#glass). |
| `FIELD_ANGLE_ROUNDED`, `WAVELENGTH_AIR_ROUNDED`, `ENVIRONMENT_ROUNDED` | The value is written at binary64 or 28-digit precision. |
| `IMAGE_NOT_STATED`, `IMAGE_DETAIL_NOT_EXPORTED` | There is no image plane, and the image is written at infinity as for an afocal system. Or the observation's detector, acceptance or non-circular aperture is not written. |
| `FRAME_ORIGIN` | The first surface is not at the Project origin. A Project reopened from the file has its origin at the first surface: every position shifts, and the optics are unchanged. |
| `COMPONENT_NOT_OPTICAL`, `TARGETS_NOT_EXPORTED` | A component without optics, or evaluation targets. Neither is prescription data. |
| `READBACK_DIFFERS` | The reopened Project differs; the entry lists each difference. |

`FIELD_WEIGHTS_UNKNOWN` applies because an import keeps field weights only in descriptions. Simulation settings
(compute budget, numerical settings) are not prescription data and are not reported.

## Verification

**Read-back, on by default.** The written `.zmx` text is opened again with the engine's own reader and import, using the
same catalog. The reopened Project is then compared with the exported one:

- its surface table, with decimal strings compared exactly;
- every material's index at every table wavelength;
- every field source's pose, which must agree within 1e-12, and the source model;
- the system aperture, with the entrance pupil within 1e-9;
- the environment.

Each difference is a `READBACK_DIFFERS` entry. This checks the file against the engine's reading of the format; it is
not an independent program (`read_back.independent` is `false`).

**Round trip on the fixtures.** [`tests/test_prescription_export.py`](../../tests/test_prescription_export.py) imports
`5000548a.zmx`, `US04384765-1.zmx` and the three states of `zoom/US20130335830_Example01P.zmx` as P0, exports them as Z,
and imports Z as P1. The test requires the following:

- the surface tables are equal;
- the optical models (without display names), the model materials, the environment and the image pose are identical;
- the system aperture is identical, except that its entrance pupil may differ by 1e-12 relative (a float summed over a
  different surface list);
- the source poses agree to 1e-12;
- the paraxial EFL, BFL and FFD agree to 1e-10 relative;
- traced image intercepts agree to 1e-9 mm;
- export(P1) is Z byte for byte.

`Keck_f13.zmx` (two mirrors) is refused (`REFLECTION_UNSUPPORTED`, `NON_COAXIAL_POSE`). The same file has a negative
case, each checking the code and where it points, for these codes: the configuration codes, `NON_COAXIAL_POSE`,
`ORDER_UNPROVEN`, `COMPOUND_UNSUPPORTED`, `SURFACE_TYPE_UNREPRESENTABLE`, `APERTURE_UNREPRESENTABLE`,
`VACUUM_GAP_UNSUPPORTED`, `GRIN_UNSUPPORTED`, `MODEL_GLASS_CONSTANT`, `STOP_UNDETERMINED`, `APERTURE_UNDEFINED`,
`FIELDS_UNDETERMINED`, `OBSERVATION_AMBIGUOUS` and `MATERIAL_UNREPRESENTABLE`. These codes have no test Project yet:
`MODEL_KIND_UNSUPPORTED`, `PRODUCT_UNSUPPORTED`, `WAVELENGTHS_UNDETERMINED`, `SOURCE_UNSUPPORTED` and
`READBACK_FAILED`.

**Independent readers (manual).** Optiland 0.6.3 (`load_zemax_file`) opened the three exported fixtures with the export's stop surface. Its entrance pupil agrees within 1e-8 mm on `5000548a` and the zoom state `config-2`, and within 4.5e-4 mm on `US04384765-1`; its EFL agrees within 5e-5 relative. That reader takes its indices from its own glass data, so the first-order values are not expected to agree exactly. RayOptics 0.9.10 opened the exported `5000548a` with EFL 16.320880, BFL 6.822254 and entrance pupil 17.714149 mm, which equal the engine's. It stops at the same glass lookup error on `US04384765-1` as on the original file. These readers are not test dependencies. To
repeat the check, install a reader of your choice in a separate environment and open the written file. To check in a
vendor program, open the file under your own license; the repository holds no vendor files or catalogues.
