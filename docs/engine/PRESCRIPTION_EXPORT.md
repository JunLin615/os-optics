# Exporting a lens prescription

Write a Project's optics as a sequential prescription file for another optical design program, with a report
that says, feature by feature, what the file holds. This is the reverse of
[opening a prescription file](PRESCRIPTION_IMPORT.md#open-a-prescription-file).

## Export a Project

```sh
os-optics project export-prescription telescope.project.json --out telescope.zmx --report telescope.export.json
os-optics project export-prescription zoom.project.json --configuration config-2 --out zoom-2.zmx
os-optics project export-prescription telescope.project.json --format seq --out telescope.seq
os-optics project export-prescription telescope.project.json --format csv --out telescope.csv
os-optics project export-prescription telescope.project.json --format surface-table-json --out telescope.table.json
```

The command prints a short result and writes the report with `--report`. Exit code 0 means the file was written; the
report's `status` is `EXACT` or `DEGRADED`. Exit code 65 means the export was refused: the report is printed and no
file is written. Exit code 64 is a usage error, a file that cannot be read or written, or a `--catalog` file that is not a usable
catalog. It is also returned, before anything is read or written, when `--out` and `--report` name one file, or when
an output names the Project or the catalog. A different spelling of the same path, a symlink or a hard link counts as
the same file. The prescription file is written before the report, so a report on disk never states a write that failed. A refused
export leaves an existing `--out` file as it was. `--glass model` writes every glass in the format's own glass form
(a [`.zmx` model glass](#glass), a [`.seq` private glass](#seq-glass), a [CSV `[materials]` law](#csv-materials));
`--catalog FILE` uses that public optical catalog; `--no-read-back` skips the [read-back](#verification).

```python
from os_optics.prescription import export_prescription, extract_surface_table

result = export_prescription(project, format="zemax-zmx/1", configuration_id=None, glass="name")
if result.ok:
    Path("telescope.zmx").write_text(result.text, encoding="utf-8", newline="")
print(result.report["status"], result.report["refused"])

table, entries = extract_surface_table(project)  # the ordered surface table alone
```

The JSON API has the same call: `export_prescription(document, options)` returns `{"ok", "format", "text", "report"}`
(`options` include `format`, `configuration_id`, `glass`, `read_back`, `require_optical_match` and `all_configurations`). `capabilities()["prescription_write_formats"]` lists
the formats.

| Format | Writes |
| --- | --- |
| `zemax-zmx/1` (`zmx`) | A sequential `.zmx` text prescription: the subset of the text format below, written from its publicly documented structure. It is ASCII with CRLF line ends. |
| `codev-seq/1` (`seq`, `codev-seq`) | A sequential CODE V-style `.seq` text: the [subset below](#writing-seq), the commands the engine's own [`.seq` reader](../SEQ_IMPORT.md) reads. It is ASCII with LF line ends. |
| `csv-surface-table/1` (`csv`, `csv-surface-table`) | The engine's own [CSV surface table](PRESCRIPTION_IMPORT.md): the optics without fields, spectrum or system aperture ([below](#writing-a-csv-surface-table)). It is ASCII with LF line ends. |
| `zemax-agf/1` (`agf`) | A glass catalogue containing the material laws used by the selected table. |
| `surface-table-json/1` (`surface-table-json`) | The ordered surface table itself (`opensci.surface_table`, version 1), as deterministic JSON. |

The export states no compatibility with any vendor program. Each text format holds only what the engine's own reader of
that format reads ([`.zmx`](PRESCRIPTION_IMPORT.md#reading-zmx), [`.seq`](../SEQ_IMPORT.md),
[CSV](PRESCRIPTION_IMPORT.md)), and the read-back proves that reader opens it. The rules below (what is exported, the
surface order, the stop and the fields) hold for every format; the mapping, glass and refusals differ by format.

## What is exported

Use `--configuration ID` to export one state. For a zoom with at least two configurations, use
`--all-configurations` (`all_configurations=True`) to write one ZMX with mandatory optical read-back.
The first state without optical overrides supplies the nominal prescription and the active `MNUM` index.
Each changed air gap, image distance, field coordinate and aperture has a fixed value for each state
(`THIC`, `XFIE`, `YFIE`, `APER`). The engine reopens the combined text through the same configuration
reader as an input file. It withholds the entire file for a mismatch, unrepresentable configuration
or per-state numerical or budget override. The report has no single surface table.
`read_back.configurations` pairs each original ID with its reopened ID and gives its optical checks.
`read_back.active_configuration` names the active original ID. The reader generates labels from state numbers
and apertures. The report identifies any renaming.

When present, `source_losses` records import limitations from `prescription_import_losses` with source
locations and status `DEGRADED`. Those historical entries are separate from the export status. A match means
that the recipient can reopen the **edited Project's** prescription. It does not certify the original vendor
file, recover omitted comments, rerun frozen solves, or restore glasses substituted before editing.

**Placed surfaces.** [Surface table JSON](../../src/os_optics/prescription/placed.py) and
`extract_surface_table` can also represent decentred or folded trains. Each placed row gives its vertex
`pose` in design coordinates, including `quaternion_wxyz`. Radius and sag are local. `thickness_mm` remains
the signed difference of design Z coordinates, so use successive poses to measure a tilted gap. Single-face
mirrors use `REFLECTIVE` and keep any `holes`. Probe and image poses are included. For parallel displaced
elements the axial ordering rules below apply. For tilted elements or mirrors the primary geometric probes
must encounter every face once in a common order and reach the image last if one is stated. The engine
checks the first spectral line of each probe. This establishes encounter order for these rays only. A
missing or inconsistent path gives `ORDER_UNPROVEN`. The folded stop may be an explicitly named floating
stop, a single aperture plate without system data or a first axial surface at the entrance pupil.
The [Keck test](../../tests/test_prescription_export.py) exercises the annular primary and return leg.

With `--require-optical-match`, single-state ZMX additionally supports an axial train of single-face
conic mirrors in air with an object at infinity. The writer converts the local radii to signed design-axis
curvatures, uses `GLAS MIRROR`, keeps a centred circular hole with `CLAP` and inserts an unpowered datum
surface if needed for the incoming probes. Coordinate breaks and mixed refractive and reflecting trains
remain outside this text subset.

**AGF.** [The writer](../../src/os_optics/prescription/agf_writer.py) uses Project material IDs as unique
case-insensitive designations. It writes formulas 1 (Schott), 2 (three-term Sellmeier) and 3 (Herzberger)
for indices relative to air and wavelengths in air at 20 °C and 101325 Pa. The band must include the d, F
and C lines. It retains internal transmission samples and Schott TD at 20 °C without a temperature interval.
Other laws, reference conditions and unsupported loss data give `MATERIAL_UNREPRESENTABLE`. Only glass
records go into the file. The default [read-back](../../tests/test_prescription_agf.py) reopens them with
`read_agf_catalog` and withholds output if an index differs by more than 1e-9 at the d line or any table wavelength.

**Coaxial text subset.** Every optic must be a component with a declared optical model on the Project's Z axis:
position `x = y = 0` and the identity rotation (the quaternion `[1, 0, 0, 0]` or its equal, `[-1, 0, 0, 0]`).

- A `SURFACE_SEQUENCE` model may have transmitting surfaces, glass media, and Project air between elements.
  Spherical, conic and radial aspheric profiles are supported. The surface table adds `odd_aspheric_mm`
  for A3, A5, ..., A19 only when present. CSV names each column by power. ZMX writes mixed terms as
  XOSPHERE with a 1 mm normalization radius. SEQ and ZMX BINARY_2 refuse odd powers.
  EVENASPH holds A4 to A16. XASPHERE also carries A18 and A20.
  An `r^2` term counts when it is
  written as the rotationally symmetric XY polynomial that an import makes of it.
- A surface may carry a
  [diffractive phase](PHYSICS_SCOPE.md#p10o-diffractive-phases-on-refracting-faces-refractinteractiondiffractive-project-diffractive).
  `.zmx` holds the phase and its order as `BINARY_2`, whose profile ends at A16. The CSV table also holds the relief. `.seq` refuses
  the surface, and so does either other format when the profile has an `r^2` term (`SURFACE_TYPE_UNREPRESENTABLE`).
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

**Mapping to `.zmx`.** The [`.seq`](#writing-seq) and [CSV](#writing-a-csv-surface-table) mappings are below.

| Project | `.zmx` |
| --- | --- |
| Surface radius | `CURV`. This is 1 / radius with the fewest digits (at least 28) whose reciprocal is the radius again; every digit is written. |
| Conic, A4 .. A16 (optional A2) | `CONI` and `TYPE EVENASPH` with `PARM 1..8` |
| Even profile through A20 | `TYPE XASPHERE` with `XDAT 1` = up to 10 terms, `XDAT 2` = 1 mm normalization, `XDAT 3..12` = A2 through A20 |
| Diffractive phase | `TYPE BINARY_2` with `PARM 0` = the order, `PARM 1..8` the profile through A16, `XDAT 1` the number of terms, `XDAT 2` the normalization radius (mm) and `XDAT 3..` the radians |
| Vertex positions (component pose + `vertex_z_mm`) | `DISZ`: the exact signed difference between consecutive vertices. A pose is read as the shortest decimal of its binary64 value. |
| Medium after a surface | `GLAS`; see [glass](#glass) |
| Clear radius, profile and glass outline | `DIAM` and `CLAP` for the clear radius, `OEMA` for any extension of the profile beyond it, `MEMA` for the glass outline |
| Aperture plate | A plane surface with `DIAM` and `CLAP` for the opening and `MEMA` for the plate radius |
| Stop | `STOP` on the surface the system aperture names (`FLOAT_BY_STOP`). For the other kinds, it goes on the one surface whose paraxial image through the surfaces before it is the Project's entrance pupil (within 1e-9 mm), using the trace's own indices at the primary wavelength (`STOP_LOCATED`). |
| System aperture | `ENPD`, `FNUM`, `OBNA` or `FLOA` |
| Field sources, finite object | `FTYP 1`: object heights from the source positions; the object distance from the shared source plane. The direction of each source is not written: the reader aims the chief ray at the entrance pupil centre. |
| Field sources, object at infinity | `FTYP 0`: angles from each source's rotation, with tan θx and tan θy per axis. The angle is written as the shortest decimal whose import rebuilds that rotation exactly. |
| Field merit weights | `FWGN` in source order, from the dimensionless `DECIMAL` selected parameter `field_merit_weight` of each field probe. |
| Spectrum (vacuum wavelengths, powers) | `WAVM` air wavelengths in µm with weights relative to the strongest line, `PWAV` the system aperture's primary wavelength. A primary line of zero weight is kept with weight 0. |
| Environment | `ENVD` temperature in C, pressure in atm |
| Image plane | The last `DISZ` and the image `DIAM` (a centred circular aperture) |
| Component and surface ids | `COMM component/surface` |

The [surface table](../../src/os_optics/prescription/surface_table.py) reports `profile_semi_diameter_mm` alongside
`clear_semi_diameter_mm` and `mechanical_semi_diameter_mm`. The [ZMX writer](../../src/os_optics/prescription/zmx_writer.py)
writes the outline present in the Project. When the refractive outline exceeds the clear radius, it writes
`OEMA` even for a zero-width chip zone. A rim excluded on import cannot be reconstructed from the Project. For a
full mechanical check, require full rims on import and retain that report. See the [round-trip and ray tests](../../tests/test_zmx_profiles.py).
CSV and SEQ keep their per-surface edge convention, from which the glass outline is derived.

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

## Writing `.seq`

`codev-seq/1` writes the commands the engine's [`.seq` reader](../SEQ_IMPORT.md) reads, in this order: `RDM`, `LEN`,
`TITLE`, `DIM M`, the pupil command, `WL`, `WTW`, `REF`, `TEM 20`, the fields, a `PRV` block when a private glass is
needed, `SO`, one `S` row per surface with its modifiers, `SI 0 0` and `GO`.

| Project | `.seq` |
| --- | --- |
| Surface radius | The `S` row's first value in radius mode (`RDM`): the table's radius with every digit; `0` for a plane |
| Vertex positions | The `S` row's thickness: the exact signed difference to the next vertex, as for `DISZ`. The last thickness places the image. |
| Medium after a surface | The `S` row's glass; see [`.seq` glass](#seq-glass) |
| Conic, A4 .. A18 | `CON` (a conic alone) or `ASP`, with `K` and `A` .. `H`; every stated term is written, zeros included |
| `clear_radius_mm`, the surface's edge | `CIR` (clear semi-diameter), `CIR EDG` (mechanical semi-diameter) on every surface |
| Stop | `STO`, on the surface found as for `.zmx` (`STOP_LOCATED`) |
| System aperture | `EPD`, `NAO` or `FNO`. `FLOAT_BY_STOP` writes no pupil command: the reader floats the aperture with the `STO` surface. |
| Field sources | `XOB` / `YOB` object heights for a finite object, `XAN` / `YAN` angles for an object at infinity, found as for `.zmx`. The merit weights of the field probes are written as `WTF` when present. |
| Spectrum | `WL` air wavelengths in nm at 20 C and 101325 Pa, with the fewest digits that convert back exactly ([wavelengths](#wavelengths)); `WTW` weights; `REF` the primary line |
| Environment | `TEM 20`. The format has no other temperature or pressure. |
| Object | `SO 0 distance`; `SO 0 1e13` for an object at infinity (the reader reads 1e10 or more as infinite) |
| Image plane | The last `S` thickness, then `SI 0 0` |
| Component and surface ids | `SLB "component/surface"` |

### `.seq` glass

- **`--glass name`, the default.** A public catalog copy is written as `DESIGNATION_MAKER`, for example `LAC7_HOYA`,
  which the reader splits at its last `_` (`GLASS_CATALOG_NAME`). The maker is the glass's manufacturer, or its first
  catalogue tag when the manufacturer does not single it out. The rules of [`.zmx` glass](#glass) apply, and that maker
  or catalogue must hold no other record under the designation. The designation is the catalogue's own spelling
  (`S-NPH53_OHARA`); a program whose catalogue spells it otherwise must map it.
- **Every other material, and every material under `--glass model`,** is a private glass named by its material id, in
  one `PRV` block with one `PWL` grid (`PRIVATE_GLASS`). The reader rebuilds each row as a table of indices relative to
  standard air at air wavelengths, interpolated with PCHIP.
  - A material that already is such a table on the shared grid, like the `E48` glass of `asphere.seq`, is written node
    for node: `PRIVATE_GLASS`, EXACT. When the reader would rebuild it with another band, it is still written node for
    node, as DEGRADED, and the entry states both bands and the observed difference.
  - Any other law is sampled: `PRIVATE_GLASS`, DEGRADED. The grid holds the design wavelengths, the ends of the band the
    private glasses share, and nodes evenly spaced in wavenumber between, 41 in all. A tabulated law (a measured or
    source table that is not on the shared grid already) also puts every node of its own table inside that band on the
    grid, at the vacuum wavelength the node stands for. A narrow measured feature, such as a peak between two nodes
    0.001 nm away, is then a feature of the file too. The other nodes keep at least 0.001 nm from these. Two
    wavelengths the reader cannot tell apart are one node: the engine holds a table's wavelengths as binary floats, so
    nodes with the same float, such as a design wavelength and a table node 1e-25 nm from it, are merged. The node kept
    is a band end, else a design wavelength, else the first, and the comparison below still covers both wavelengths.
    The reader keeps 28 significant digits, so at a design wavelength and at a node of the material's own table the index
    agrees to about 1e-28. The read-back lists the design-wavelength difference. A difference above 1e-20 at either is
    refused (`MATERIAL_UNREPRESENTABLE`), naming the nodes with the largest differences first. The exceptions are the
    band's two end nodes, which the file places 1e-9 nm outside the band: there the difference is stated, not refused.
  - Between the nodes the reader interpolates its own table, which is not the law. The entry states the largest index
    difference it *observed* between the law and the table the reader rebuilds, rounded up to two digits, and where. It
    also states the comparison wavelengths, for example 319 for each glass of `5000548a` under `--glass model`: the 41
    nodes, the 40 midpoints between neighbouring nodes and 240 wavelengths evenly spaced in wavenumber over the band.
    That number is an observation at those wavelengths, not a bound over the band. Between them the difference can be
    larger and is not seen: a feature of the law narrower than their spacing, or the interpolation's error peaking
    between two of them. The band is rounded to the reader's 0.001 nm steps; when a
    design wavelength sits at its end, it is widened by at most 0.001 nm. Outside it the file states nothing.
  - A material id the reader takes as a word or a number (`AIR`, `REFL`, `MIRROR`, `PWL`, `END`) cannot name a private
    glass, and a band that does not hold the design wavelengths cannot be tabulated: `MATERIAL_UNREPRESENTABLE`.
- A private glass carries no absorption, spectral loss, thermo-optic data or scattering, and a catalogue name carries
  no scattering: `MATERIAL_DETAIL_NOT_EXPORTED`. Coatings are not written (`COATING_NOT_EXPORTED`).

### `.seq` refusals and degradations

Beside the [general refusals](#not-exported), these are refused and no file is written:

| Code | Feature |
| --- | --- |
| `SPACING_UNREPRESENTABLE` | A spacing between surfaces, or an object distance, that is not positive. `US04384765-1.zmx`, whose stop lies 0.024 mm past the next vertex, is refused. |
| `ENVIRONMENT_UNREPRESENTABLE` | A Project environment other than 20 C and 101325 Pa |
| `WAVELENGTH_UNREPRESENTABLE` | A wavelength whose air value lies outside the reader's 180-100000 nm |
| `IMAGE_NOT_STATED` | No image plane: the last thickness must place one, so an afocal system has no form |
| `SURFACE_TYPE_UNREPRESENTABLE` | An odd power, an `r^2` term, more than eight aspheric terms (beyond `H`), a conic or polynomial on a plane, a surface with air on both sides that is not the stop |
| `APERTURE_UNREPRESENTABLE` | An aperture plate that is not the stop |
| `MATERIAL_UNREPRESENTABLE` | Glass in image space; a private glass the format cannot name or tabulate |

These are written with a `DEGRADED` entry: `PRIVATE_GLASS` (a sampled law), `IMAGE_DETAIL_NOT_EXPORTED` (`SI` takes no
aperture, so the image plane's aperture is not written and not compared), `EDGE_AS_OPAQUE_RIM` (`CIR` and `CIR EDG`),
`FIELD_WEIGHTS_UNKNOWN`, `COATING_NOT_EXPORTED`, `MATERIAL_DETAIL_NOT_EXPORTED`, `WAVELENGTH_AIR_ROUNDED` and the
general ones.

## Writing a CSV surface table

`csv-surface-table/1` writes the engine's own [CSV surface table](PRESCRIPTION_IMPORT.md), so a Project round-trips
through it exactly. The format states the optics only.

| Project | CSV |
| --- | --- |
| Units, wavelength convention, environment | `#! units = mm`, `#! wavelengths_in = VACUUM`, `#! temperature_c`, `#! pressure_pa` |
| The elements' valid band | `#! wavelength_min_nm` / `#! wavelength_max_nm`, when every element states the same band (`VALID_BAND_NOT_EXPORTED` otherwise: the reopened models take the band their materials share) |
| Object | The `OBJ` row's thickness: the object distance, or `inf` |
| Surfaces | One row per surface in encounter order: `radius` (blank for a plane), the signed `thickness` to the next vertex, `material`, `semi_diameter` (clear), `mech_semi_diameter` (the surface's edge), `conic`, `a4` .. `a20`, `stop` |
| An `r^2` term | `type` `XY_POLY` with `norm_radius` 1 and `sag_terms` `X2Y0=c; X0Y2=c`, the form an import makes of it |
| A diffractive phase | `type` `DIFFRACTIVE` with `norm_radius`, `phase_terms`, `diffraction_order` and the relief: `relief_design_nm` or `relief_depth_um`, and `relief_levels` |
| Image plane | The last thickness (`inf` with no image plane, `IMAGE_NOT_STATED`), then the `IMA` row |
| Coatings | The `coating` column; see [CSV materials](#csv-materials) |
| Component and surface ids | `comment` `component/surface` |
| Fields, spectrum, system aperture | Not written: `FIELDS_NOT_EXPORTED`, `WAVELENGTHS_NOT_EXPORTED`, `SYSTEM_APERTURE_NOT_EXPORTED` (DEGRADED). A Project opened from the file has one on-axis probe at 550 nm (or the nearest wavelength of its band) and an aperture that floats with the stop. |

The format's `semi_diameter` and `mech_semi_diameter` mean the native rule (light outside the clear aperture is blocked
by the element's rim), so no `EDGE_AS_OPAQUE_RIM` entry is needed.

### CSV materials

- **`--glass name`, the default.** A public catalog copy is written as `ID:<stable id>` (`GLASS_CATALOG_NAME`), which
  the reader copies again from the catalog by that id alone. The catalog in use must publish it with the Project's
  physics.
- **Every other material, and every material under `--glass model`,** is a `[materials]` row
  (`MATERIAL_DEFINED_IN_FILE`, EXACT): a three-term Sellmeier law, a constant index, a source table
  or an explicit [Cauchy model glass](PRESCRIPTION_IMPORT.md#materials-table), with `index_reference` `VACUUM`
  or `AIR` (the glass catalogues' standard air), its band and bulk absorption. The writer reads its own row back with
  the format's reader and requires the same law, band, absorption, index convention, source terms and model assumptions. A catalog copy defined this way
  loses its provenance (`copied_from`), which the read-back lists.
- Any other law (general power series, tables with separate error or measurement metadata, Herzberger, temperature-dependent, a Sellmeier law of another number of
  terms), another index convention, or a material id the reader takes as a mirror or a vacuum gap is refused:
  `MATERIAL_UNREPRESENTABLE`. Spectral loss, thermo-optic data and scattering have no column:
  `MATERIAL_DETAIL_NOT_EXPORTED`.
- A coating is written by its id when the catalog publishes it unchanged (`COATING_CATALOG_NAME`), or as `[coatings]`
  rows when the reader rebuilds the same coating from them (`COATING_DEFINED_IN_FILE`: a tabulated spectrum or
  angle-resolved table with its phases). Under `--glass model` the definition is tried first. Otherwise the surface is
  bare in the file (`COATING_NOT_EXPORTED`).

### CSV refusals and degradations

Beside the [general refusals](#not-exported), `SPACING_UNREPRESENTABLE` (a spacing or object distance that is not
positive), `SURFACE_TYPE_UNREPRESENTABLE` (more than A20; a surface with air on both sides that is not the stop),
`APERTURE_UNREPRESENTABLE` (an aperture plate that is not the stop) and `MATERIAL_UNREPRESENTABLE` are refused. These
are written with a `DEGRADED` entry: `FIELDS_NOT_EXPORTED`, `WAVELENGTHS_NOT_EXPORTED`, `SYSTEM_APERTURE_NOT_EXPORTED`,
`IMAGE_DETAIL_NOT_EXPORTED` (the `IMA` row has no aperture), `IMAGE_NOT_STATED`, `VALID_BAND_NOT_EXPORTED`,
`COATING_NOT_EXPORTED`, `DIFFRACTIVE_RELIEF_NOT_EXPORTED` and `MATERIAL_DETAIL_NOT_EXPORTED`.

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

### Prescription identity

[`prescription_identity(project, configuration_id=...)`](../../src/os_optics/prescription/identity.py) returns
`project_hash`, `configuration_id` and `prescription_hash`. The Project hash identifies the whole document, including
all configurations. The prescription hash uses the existing OSC1 digest on the selected state's
`SurfaceTable.optics()` with the used material definitions restored and used coating definitions included.
Display names and basis text are excluded. Ordered spacings, surface profiles, aperture, object conjugate, field
and wavelength data, environment, material ids and copy provenance remain. A translation of the whole setup
along the axis or a change to evaluation targets leaves this projection unchanged. A missing configuration or
a Project that cannot be expressed as a sequential table raises `PrescriptionImportError`.

[Export](../../src/os_optics/prescription/export.py) reports this result under `identity` when a table is available.
A successful table read-back gives the reopened prescription hash and `read_back.prescription_hash_equal`.
The hashes compare the complete projections exactly. To recover a field angle from a probe, the
[surface table](../../src/os_optics/prescription/surface_table.py) also tests up to four neighboring binary64
values on either side of the inverse rotation. It accepts an angle only if the forward calculation reconstructs
the source quaternion exactly. If no trial succeeds, `FIELD_ANGLE_ROUNDED` remains visible. A format that omits fields can agree on its supported subset
and differ in full identity. Check the export status, omissions and geometric probes separately. The original
input text has its own `source_sha256`. None of these hashes establishes independent optical validation.

To write a named [AGF selection](PRESCRIPTION_IMPORT.md#pinned-agf-materials), pass the same catalog to the writer.
An absent selection, missing id, changed file digest, release or material physics causes `MATERIAL_UNREPRESENTABLE` even when read-back
is disabled. This includes changes to scalar absorption, scattering or anisotropy declarations. Before naming a glass,
the writer checks the [import resolver](../../src/os_optics/prescription/glass.py) with the ZMX designation and
final `GCAT` order or the SEQ `MAKER:DESIGNATION` lookup key. The writer refuses a name that resolves to a
different material id. CSV's explicit `ID:` reference bypasses substitutions. The [round-trip tests](../../tests/test_prescription_agf.py)
check a powered element and fixed window at five conjugates, comparing spacings, profiles, the aperture and
geometric ray intercepts and directions.

For a named AGF glass, the ZMX writer evaluates the d, F and C lines at the law's TD reference
temperature. The saved `GLAS` index and Abbe number therefore agree with the selected glass even when
that reference differs from 20 °C. The surface table and model-glass constants still use 20 °C.

A glass interval with equal profile radii has a blocking side wall only when the native model declares
`EDGE_AS_OPAQUE_RIM`. The table records `open_side_wall: true` on the first face of each open interval.
Closed intervals retain their previous representation, including those with unequal profile radii.
Reopening sequential text closes an open wall. The export reports that change and both the surface
table and prescription hashes distinguish the two geometries.

### Not exported

These are refused with the code shown, and no file is written. Each text format adds its own: see
[`.seq`](#seq-refusals-and-degradations) and [CSV](#csv-refusals-and-degradations).

| Code | Feature |
| --- | --- |
| `CONFIGURATION_REQUIRED`, `CONFIGURATION_UNKNOWN` | Missing or unknown selection, or a request for a zoom table without multiple states and a nominal state. |
| `NON_COAXIAL_POSE` | A decentred or tilted optic or image plane, and a reversed element on a reflected leg |
| `REFLECTION_UNSUPPORTED` | A reflected surface outside the checked axial mirror subset, or reflection within a multi-face sequence. |
| `COMPOUND_UNSUPPORTED` | A `COMPOUND` unit. Place its members as components, as opening a prescription file does. |
| `MODEL_KIND_UNSUPPORTED`, `PRODUCT_UNSUPPORTED` | Any other model kind, a catalog product without a declared model, a modulator pattern |
| `SURFACE_TYPE_UNREPRESENTABLE` | Zernike, XY-polynomial, biconic and toroidal sag; cylinders; axicons; non-circular or decentred apertures; holes, scatter, powers beyond the selected format's limit |
| `APERTURE_UNREPRESENTABLE` | A non-circular, decentred or obstructed aperture, or a sample in an opening |
| `VACUUM_GAP_UNSUPPORTED`, `GRIN_UNSUPPORTED`, `MATERIAL_UNREPRESENTABLE`, `MODEL_GLASS_CONSTANT` | An evacuated gap inside an element; a gradient index; birefringence; a material without n_d / V_d or with a constant index (as a `.zmx` glass) |
| `ORDER_UNPROVEN` | Elements that overlap on the axis; a plate that crosses an element; a field source after the front of the first element; an image plane before the back of the last element |
| `STOP_UNDETERMINED`, `APERTURE_UNDEFINED`, `FIELDS_UNDETERMINED`, `WAVELENGTHS_UNDETERMINED` | No surface images to the Project's entrance pupil, a floating stop projected through components listed out of axial order, or no system aperture, fields or wavelengths, all of which a `.zmx` file states. With no field source, the system aperture's primary wavelength is written alone (`WAVELENGTHS_UNDETERMINED`, DEGRADED). |
| `SOURCE_UNSUPPORTED`, `OBSERVATION_AMBIGUOUS` | A source that is not a Gaussian beam, or that starts inside an element (`medium`); more than one observation plane |
| `FIELD_WEIGHTS_INVALID` | A field lacks a weight while another states one, or a weight is negative, carries a unit or has the wrong type. |
| `READBACK_FAILED` | The engine's reader refuses the written text |

Input that cannot be exported at all is refused the same way: `OPTIONS_INVALID` (an unknown option or value),
`FORMAT_UNSUPPORTED`, `PROJECT_INVALID` (not a valid Project document) and `NO_OPTICS` (no `SURFACE_SEQUENCE` element on
the axis). `CONFIGURATION_SELECTED` (EXACT) records the configuration a Project with several was exported in.

These are written with a `DEGRADED` entry:

| Code | What happens |
| --- | --- |
| `EDGE_AS_OPAQUE_RIM` | Native elements block light between the clear aperture and the glass outline. The file specifies the circular aperture, chip zone and mechanical outline. A sequential reader can apply the aperture but cannot restore lands omitted on import or reproduce every rim interaction. |
| `FIELD_WEIGHTS_UNKNOWN` | The Project carries no field weights, so the target applies its default. |
| `FIELD_AIM_NOT_EXPORTED` | A field probe is not aimed along the field's chief ray through the stop's paraxial entrance pupil centre, within 1e-9. For a finite object this is its direction; for an object at infinity, its launch point. The file states only the field point, and the target aims the chief ray at the pupil centre, so natively the probe samples another ray of that field. An import aims each probe this way. |
| `COATING_NOT_EXPORTED` | A coated surface is bare (Fresnel) in the file. |
| `DIFFRACTIVE_RELIEF_NOT_EXPORTED` | The file holds a diffractive phase and not what the Project says of the light in its order: any relief or `ideal_efficiency` in a `.zmx` file, and in a CSV table `ideal_efficiency` or a relief blazed for another order than the traced one. Rays, focal lengths and wavefronts are the same. A Project opened from the file only bounds the transmitted power. |
| `PUPIL_CLIPPED` | The native trace clips sampled rays that a sequential file can pass. The export checks the pupil centre and four cardinal rim points at the primary wavelength. If the rim clips or bypasses faces met by the centre, the export samples one such radius at 1% intervals and reports each run of samples blocked by the same surface. A miss between samples or in another direction can go undetected. The finite last face in `US04384765-1.zmx` passes the F/0.6 pupil. At F/0.3 the outer ray misses the entire first lens while several inner bands are clipped. |
| `MATERIAL_DETAIL_NOT_EXPORTED` | Absorption, spectral loss or thermo-optic data under a model glass, or scattering under any glass, which the glass record does not hold |
| `MODEL_GLASS` | See [glass](#glass). |
| `FIELD_ANGLE_ROUNDED`, `WAVELENGTH_AIR_ROUNDED`, `ENVIRONMENT_ROUNDED` | The value is written at binary64 or 28-digit precision. |
| `IMAGE_NOT_STATED`, `IMAGE_DETAIL_NOT_EXPORTED` | There is no image plane, and the image is written at infinity as for an afocal system. Or the observation's detector, acceptance, non-air medium or non-circular aperture is not written. |
| `FRAME_ORIGIN` | The first surface is not at the Project origin. A Project reopened from the file has its origin at the first surface: every position shifts, and the optics are unchanged. |
| `COMPONENT_NOT_OPTICAL`, `TARGETS_NOT_EXPORTED` | A component without optics, or evaluation targets. Neither is prescription data. |
| `DESCRIPTION_CHANGED` | After the stated surface data agree, read-back reports replaced model display names and custom part descriptions per element as degraded. `read_back.element_correspondence` maps Project IDs to reopened IDs by surface order. This excludes source-file comments discarded before the Project was built. |
| `READBACK_DIFFERS` | The reopened Project differs; the entry lists each difference. |

`FIELD_WEIGHTS_UNKNOWN` applies to Projects without explicit field parameters, including older imports. Descriptions do not supply missing weights. Simulation settings
(compute budget, numerical settings) are outside single-state prescription data. The combined zoom
writer refuses configuration-specific overrides that cannot travel with the states.

## Verification

Use `--require-optical-match` (`require_optical_match=True`) to withhold a `.zmx` or `.seq` file unless
the selected prescription can be read back with matching optical data. A mismatch of the prescription
hash, including material and coating laws, or any optical degradation causes refusal. Descriptive changes,
evaluation targets, nonoptical components and the rim warning for other readers can remain degraded.
The engine reconstructs its own rims from the matching surface data. A missing field weight is grounds for
refusal in this mode. Formats without a system read-back and `--no-read-back` give `OPTIONS_INVALID`.
This check covers the selected state in the same engine with the same catalog. It does not trace all rays,
guarantee another program's interpretation, transfer other configurations or compare simulation settings.

**Read-back, on by default.** The written text is opened again with the engine's own reader of its format and import,
using the same catalog (`read_back.reader` names it). A text the reader refuses is withheld (`READBACK_FAILED`). The
reopened Project is then compared with the exported one, as far as the format states it (`read_back.not_compared` lists
the rest: for a CSV surface table the spectrum, fields, system aperture and image aperture; for `.seq` the image
aperture):

- its surface table, with decimal strings compared exactly;
- every material's index at every table wavelength;
- every field source's pose, which must agree within 1e-12, and the source model;
- the system aperture, with the entrance pupil within 1e-9 in ordinary mode or 1e-10 relative in matching mode;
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

The [edited hand-off tests](../../tests/test_prescription_handoff.py) include the Keck mirrors and all three zoom
states in one ZMX. After a 0.25 mm image shift they compare the centre, half-radius and rim rays in both
meridians for every field and emitted wavelength. Image intercepts and equal-sample centroid RMS spot
radii must agree within 1e-9 mm. Misses and blocked paths are compared separately, including the Keck centre.

Ordinary ZMX export without the matching check refuses `Keck_f13.zmx` (`REFLECTION_UNSUPPORTED`, `NON_COAXIAL_POSE`).
The single-state export test file has a negative
case, each checking the code and where it points, for these codes: the configuration codes, `NON_COAXIAL_POSE`,
`ORDER_UNPROVEN`, `COMPOUND_UNSUPPORTED`, `SURFACE_TYPE_UNREPRESENTABLE`, `APERTURE_UNREPRESENTABLE`,
`VACUUM_GAP_UNSUPPORTED`, `GRIN_UNSUPPORTED`, `MODEL_GLASS_CONSTANT`, `STOP_UNDETERMINED`, `APERTURE_UNDEFINED`,
`FIELDS_UNDETERMINED`, `OBSERVATION_AMBIGUOUS` and `MATERIAL_UNREPRESENTABLE`. These codes have no test Project yet:
`MODEL_KIND_UNSUPPORTED`, `PRODUCT_UNSUPPORTED`, `WAVELENGTHS_UNDETERMINED`, `SOURCE_UNSUPPORTED` and
`READBACK_FAILED`.

**Round trip of `.seq` and CSV.** [`tests/test_prescription_export_formats.py`](../../tests/test_prescription_export_formats.py)
exports `5000548a.zmx`, the three zoom states, `seq/asphere.seq`, `len/kingslake.len` and every CSV fixture that imports
alone (`lens_cylindrical` is refused, as not coaxial) in both formats, imports each text with the format's reader, and
requires the following:

- the surface tables are equal for what the format states (for `.seq` with sampled private glasses, apart from the
  materials' dispersion kind and n_d / V_d, which agree within 1e-6);
- every material's index at every design wavelength is equal; for a sampled private glass, within 1e-20;
- a glass tabulated with a narrow +0.05 peak between nodes 0.001 nm apart (`HOYA_LAC7` of `5000548a` as a vacuum table,
  or as an air table in standard air or in air at 25 C, under `--glass model`) keeps the peak: an independent import of
  the text gives the index at each of its nodes within 1e-20. For these node sets a dense sample around the peak and
  over the band differs by no more than the entry states; with other node sets it can differ by more, which the entry
  allows, since it states an observation and not a bound. With the glass's own nodes forced off the grid, the export is
  refused, and the entry names 575.123 nm and states a difference of at least 0.05;
- a table node that stands for a vacuum wavelength within 1e-20 nm of a design wavelength, so that their air nodes are
  the same binary float, becomes one node of the file with it, and the text reads back with the index at every design wavelength within 1e-20;
- for `5000548a` under `--glass model`, each stated observation is at least the largest difference of an independent
  read-back over 2001 wavelengths. This holds for this design; the entry claims no bound between its comparison
  wavelengths;
- the stop, the system aperture and its entrance pupil (`.seq`) are the same;
- the paraxial EFL, BFL and FFD at the primary wavelength agree to 1e-10 relative;
- traced image intercepts agree to 1e-9 mm (`5000548a`, `asphere.seq`, `double_gauss_6` and `lens_even_asphere`);
- export(P1) is Z byte for byte.

`.seq` is exact for `5000548a`, the zoom states and `asphere.seq`; `kingslake.len` and the CSV fixtures are written with
sampled private glasses. The CSV round trip is exact for every case it writes, including the private table
in `asphere.seq`. `US04384765-1.zmx` is refused by both (`SPACING_UNREPRESENTABLE`) and
`Keck_f13.zmx` by both (`REFLECTION_UNSUPPORTED`). Each new code has a negative case: `SPACING_UNREPRESENTABLE`,
`ENVIRONMENT_UNREPRESENTABLE`, `WAVELENGTH_UNREPRESENTABLE`, `IMAGE_NOT_STATED` (refused by `.seq`),
`MATERIAL_UNREPRESENTABLE` (a reserved private glass name; a power series in a CSV), `PRIVATE_GLASS` (EXACT and
DEGRADED), `MATERIAL_DEFINED_IN_FILE`, `COATING_CATALOG_NAME`, `COATING_DEFINED_IN_FILE`, `FIELDS_NOT_EXPORTED`,
`WAVELENGTHS_NOT_EXPORTED`, `SYSTEM_APERTURE_NOT_EXPORTED` and `VALID_BAND_NOT_EXPORTED`.

**Independent readers of `.seq` (manual).** The exported `5000548a.seq` opened in RayOptics 0.9.10 with EFL
16.32088006, BFL 6.82225415, front focal distance 11.26468955 and entrance pupil 17.71414914 mm, within 1.1e-10 mm of
the engine's; its radii and thicknesses are the file's. Optiland 0.6.3 (`load_codev_file`) gave EFL 16.32088007, front
focal distance 11.26468956 and entrance pupil 17.71414914 mm (within 1e-8), with indices from its own glass data. On the
zoom state `config-2`, Optiland read the same radii and entrance pupil (33.08110918 mm, within 4e-10) and an EFL of
27.82235 mm against the engine's 27.82101 (5e-5 relative: its OHARA, HOYA and ZEON data are not the fixture
catalog's). RayOptics stops at a glass it does not find in that file, in its glass-substitution code. Optiland does
not read `PRV` blocks. RayOptics reads them but splits a glass name at `_` (as `NAME_CATALOG`) before it looks for a private
glass, so `HOYA_LAC7` is not found; with the names rewritten without `_` for this check only, it read the sampled
private glasses of `5000548a` (`--glass model`) with the same EFL, BFL and pupil within 1.1e-10 mm. `US04384765-1` has
no `.seq` file to open.

**Independent readers of `.zmx` (manual).** Optiland 0.6.3 (`load_zemax_file`) opened the three exported fixtures with the export's stop surface. Its entrance pupil agrees within 1e-8 mm on `5000548a` and the zoom state `config-2`, and within 4.5e-4 mm on `US04384765-1`; its EFL agrees within 5e-5 relative. That reader takes its indices from its own glass data, so the first-order values are not expected to agree exactly. RayOptics 0.9.10 opened the exported `5000548a` with EFL 16.320880, BFL 6.822254 and entrance pupil 17.714149 mm, which equal the engine's. It stops at the same glass lookup error on `US04384765-1` as on the original file. These readers are not test dependencies. To
repeat the check, install a reader of your choice in a separate environment and open the written file. To check in a
vendor program, open the file under your own license; the repository holds no vendor files or catalogues.
