# Catalog and reproducible projects

[User guide](README.md) · English · [简体中文](../zh-CN/catalog.md)

The optical catalog connects a design to OpenSci components. Each product includes an optical SKU, specifications, a simulation model, and design geometry, with English and Chinese display names.

## Find components

```bash
os-optics catalog list --category LENS --wavelength-nm 780 --limit 20
os-optics catalog show OPTICAL_SKU
```

Replace `OPTICAL_SKU` with an identifier returned by the first command. `os-optics catalog list --help` shows the available filters.

From Python:

```python
from os_optics.local import load_public_catalog

catalog = load_public_catalog()
lenses = catalog.select(category="LENS", form="PLANO_CONVEX_LENS", wavelength_nm="780")
for lens in lenses[:5]:
    print(lens.optical_sku, lens.display_name, lens.display_name_zh_cn)
```

## Manage releases

| Command | Purpose |
| --- | --- |
| `os-optics catalog status` | Read the local store's active and saved releases |
| `os-optics catalog check` | Check the service for the current release |
| `os-optics catalog sync` | Download and activate the current release |
| `os-optics catalog sync --mechanical-release VERSION` | Fetch the [mechanical release](mechanical-catalog.md) bound to a plan and keep the active release |
| `os-optics catalog verify` | Verify the locally stored files |
| `os-optics catalog use VERSION` | Activate an already stored release |
| `os-optics catalog import catalog.json` | Import a catalog release file for offline use |

Releases are stored in `~/.opensci/catalog/`. Set `OPENSCI_CATALOG_DIR` to select a different location. The first design command downloads the catalog if needed; later commands reuse local data and periodically check for updates. Stored releases remain usable offline.

When the store is read-only, lookups use stored releases and skip automatic updates. `catalog check` still asks the service and reports the result in memory. Its `notes` explain why the check was not saved. A write such as `catalog sync` returns `CATALOG_STORE_READ_ONLY`. Use the program that owns the store to update it.

## Open a prescription with a local AGF file

A named ZMX catalog glass with default fields `1.5 40` needs a resolved designation or an explicit AGF substitution. Supply the corresponding glass record if import reports `GLASS_UNKNOWN`. Explicit model glasses retain their stated index.

Pass the original bytes and a SHA-256 digest from your approved release record. Replace `LAB-A` with the
catalogue tag in the prescription and `TEST-A` with the exact grade. The release label identifies your local
selection. The public store stays unchanged.

```python
from pathlib import Path
from os_optics.prescription import (
    AgfSource, prescription_identity, read_agf_catalog, read_prescription_project,
)

def open_design(design_path, agf_path, trusted_sha256):
    source = AgfSource(Path(agf_path).read_bytes(), trusted_sha256, manufacturer="LAB")
    catalog = read_agf_catalog(
        {"LAB-A": source},
        catalog_version="2025-01-02.1",
        materials={"TEST-A": "LAB-A:TEST-A"},
    )
    report = {}
    project = read_prescription_project(design_path, catalog=catalog, report=report)
    return project, catalog, report["glasses"], prescription_identity(project)
```

For an older code page, give `AgfSource` the file's `encoding`. A missing or ambiguous grade stops the
import. To deliberately replace an old grade, pass `substitutions={"OLD": "TEST-A"}` to `read_agf_catalog`.
Check the substitution, source fingerprint and reference temperature in the returned glass records. A missing
temperature range means the source states no range. The saved Project includes the selected material data.
Check redistribution rights before sharing it.

Use `catalog.indices("TEST-A", [450, 550, 650])` for relative indices at air wavelengths in nm at the material's
reference temperature. Pass the same catalog to `export_prescription` for a named export. The ZMX glass
constants use the material's reference temperature. The surface table gives values at 20 °C.
If a substitution would redirect the exported name to another record, export stops with `MATERIAL_UNREPRESENTABLE` even
with `read_back=False`. Check the mapping for the name being written. Keep the pinned record's loss data
unchanged on export and merge. Without `IT` data, stating zero absorption adds a lossless assumption.
Review the export status together with the prescription and Project hashes. See the [AGF reader](../engine/PRESCRIPTION_IMPORT.md#pinned-agf-materials)
and [identity reference](../engine/PRESCRIPTION_EXPORT.md#prescription-identity).

## Display geometry index

On first use and when due, a lookup of the current catalog checks optical releases, the mechanical manifest (including optional assembly choices) and the bound V2 display index independently. The default interval is 3600 seconds. An unchanged optical manifest does not delay a mechanical update. Use `OPENSCI_CATALOG_CHECK_INTERVAL=0` to disable automatic requests. The local `status` and `verify` commands stay offline.

Use `catalog sync` to refresh immediately. Check `mechanical.outcome` and `display_geometry` separately. Catalog checks fetch the optional index only. For a verified plan, composition or part, the Viewer downloads missing authorized GLBs when needed and reuses verified files. If a matching model is unavailable, it uses simplified geometry. Use `--fetch-display` to revalidate immediately.

Stopping authorization affects future downloads and orders. You can still use verified customer data already saved on this device, including models for older plans. An automatic check or manual sync can report that a model is no longer offered. When `display_geometry.local_only` is true, sync found a local index and the Viewer can use matching files already stored. A saved index alone cannot authorize another download after a refusal.

Sync requests the customer index by default and selects the internal trial index when `OPENSCI_DISPLAY_TRIAL_TOKEN` is set. That validation is restricted to a configured loopback service and keeps the trial index in memory. Ordinary optical and mechanical release storage follows the usual sync rules. Published customer-cache indexes require `DOWNLOADABLE` rights or higher. Export indexes require `EXPORTABLE` rights. Cache permission alone does not authorize HTML export.

## Update a saved project

Projects pin the catalog versions used by their components. Synchronizing a new catalog does not rewrite an existing project.

```bash
os-optics catalog sync
os-optics project update-catalog project.json --out project-updated.json
os-optics project run project-updated.json --out-dir run-updated
```

The update report lists changed, withdrawn, and unverified products. `--include-changed` also moves changed and unverified components to the current release. Review their data and the new simulation results when making that update.

## Keep a reproducible record

Save the project and the complete run directory. Its manifest records the engine identity, catalog identity, numerical configuration, and artifact digests. Use `os-optics project verify RUN_DIRECTORY` to verify that the saved artifacts belong together.

For a [CSV prescription](../engine/PRESCRIPTION_IMPORT.md#wavelength-band) with `wavelengths_in = AIR`, check `wavelength_band_nm` in the import report. The reader converts both design limits to vacuum at the stated temperature and pressure, keeping endpoint lines to 0.000001 nm. A `BAND_NARROWED` warning identifies any material or coating that restricts the band.

For a glass defined in the [CSV materials table](../engine/PRESCRIPTION_IMPORT.md#materials-table), use `TABULATED` for index samples or `CAUCHY_ND_VD` for an assumed two-term Cauchy curve. Save the measurement conditions, source, edition, credit and license with the Project for offline use. Check the data terms before sharing it.

Catalog releases and engine releases are separate: updating product data does not require reinstalling the engine. If a catalog format requires a newer engine, upgrade the package using the [installation guide](installation.md).

## Infrared material budgets

For a Project containing a silicon window named `W`, list the source-qualified choices, select one, run the design and compare it with the original material budget. `catalog material ID:SILICON --band-nm 3000 5000` also shows these options. The evidence is included in the engine package for offline use.

```bash
os-optics catalog budget-options Si --band-nm 3000 5000
os-optics project budget-option project.json --component W --material SILICON --band-nm 3000 5000 --select si-kaji-attenuation -o selected.json
os-optics project run selected.json --out-dir selected-run --status-contract execution
os-optics results power-budget selected-run
os-optics results targets selected-run
os-optics project budget-option selected.json --component W --material SILICON --band-nm 3000 5000 --skip -o skipped.json
```

The Project records the component, material, band, option ID and evidence digest. Omitting a selection uses the material's existing loss data. An explicit skip records that decision. With a native single-material component, `native build … --into project.json --budget-option OPTION_ID --budget-band-nm LO HI` selects the evidence while creating the component.

Read `material_budgets` in the power budget and targets. Each component is compared independently with the same traced design. A specimen attenuation limit gives a conditional throughput bound. A design allowance gives an estimate. The difference in guaranteed throughput and the possible change in actual power can be different when the original trace had unknown loss. Physical absorption and heat retain their original ledger entries.

Finished-window evidence includes both faces. Check the stated grade, part, thickness, coatings and incidence against the hardware. A manufacturer's average applies only to its original full band and weighting. Select that metric with `project budget-option … --manufacturer-average`. An individual measured line applies at its stated wavelength. The report gives the reason when a scenario cannot determine a monitor result.

Inspect an existing component with the same `project budget-option` command without `--select` and `-o`. The `requires_change` rows show which dimensions or temperatures conflict with the modeled component.

### Choosing a record for 3–5 µm

For a temperature sweep, select the material ID explicitly. The
[Frey records](../../tests/fixtures/materials/redistributable_materials.json)
use a temperature-dependent Sellmeier law for absolute refractive index in vacuum
([NASA CHARMS](https://ntrs.nasa.gov/citations/20070021411), tables 5 and 10).
The Project temperature enters the dispersion itself. No separate `thermo_optic`
correction is necessary. Both wavelength and temperature must be in range.

| Record | Wavelength | Temperature | Absolute index at 4 µm, 20 K → 300 K |
| --- | --- | --- | --- |
| `SI_FREY2006` | 1100–5600 nm | 20–300 K | 3.398391 → 3.426720 |
| `GE_FREY2006` | 1900–5500 nm | 20–300 K | 3.948004 → 4.027821 |

Check the [endpoint examples](../../tests/test_thermo_validity.py) with
`os-optics catalog material SI_FREY2006 --at-nm 4000 --temperature-c=26.85`.
The records specify a 295 K reference. The CLI defaults to 20 °C, so set
`--temperature-c=21.85` for 295 K. Above 300 K (26.85 °C)
or in the 8–12 µm band, obtain another validated law. Even within range, a
moving pole invalidates some Si points near 21.38386 K at 4 µm.
Neither fit provides loss or thermal expansion.

For the Fairfield PVD single crystal, [Howe et al., Table 3](https://doi.org/10.1364/OE.589723)
gives an absolute index of about 2.43384 at 4 µm and 295 K. Use
`ZNSE_HOWE2026_FAIRFIELD` in the [local catalog example](../engine/THERMAL.md#checking-the-fairfield-znse-sample)
only within 1000–4500 nm and 30–325 K. This sample has no stated bulk loss.
Catalog `2026-12-03.1` has `ZNSE` and lacks this separate sample ID.

Inspect `thermo_optic`, `bulk_loss` and `bulk_loss_note` for the installed ID.
In the [reported records](https://github.com/JunLin615/os-optics/issues/91),
`SILICON` and `CRYSTRAN_GE` lack the Frey temperature dependence, and
`CRYSTRAN_GE` loss starts at 6650 nm. Neither `SILICON` nor `ZNSE` gives bulk loss.
For ZnSe, [Li's reference fit](https://doi.org/10.1063/1.555705) spans
0.55–18 µm and 93–618 K. [CHARMS measurements](https://stecf-poa.stsci.edu/poa/pdf/WIRE-2005-003.pdf)
cover 0.54–5.6 µm and 15–310 K (figure 9). The reported `ZNSE` has no such
thermal model. Check growth process, grade, sample and temperature before
adopting either source. A single 10.6 µm coefficient cannot establish 3–5 µm behavior.

### Interpreting internal transmission

The [Project options](../../src/os_optics/material_budget_options.v1.json)
leave catalog defaults unchanged. [Kaji et al.](https://doi.org/10.1117/12.2055644)
report room-temperature internal attenuation below 0.01 cm⁻¹ for single-crystal
Si (1.3–5.4 µm), single-crystal Ge (2–10.5 µm) and CVD ZnSe (1.7–13.2 µm).
This is a specimen limit at about 0.01 cm⁻¹ measurement accuracy. Absorption
and scattering are unresolved. Exact temperature, lot and other grades need
independent evidence. The Si allowance of 0.02 cm⁻¹ is a screening assumption.
Umicore's standard optical Ge maxima at 25 °C apply to listed points
(3, 4 and 5 µm in this band). Coherent's 10.6 µm ZnSe absorption and
coated-window transmission cannot supply a 3–5 µm bulk-loss spectrum.

For one pass through uniform material, exclude surface losses and use actual
path length `d` in mm (equal to thickness at normal incidence).
With `T = exp(−αd)`, the reported budgets imply the following effective
`α = −ln(T)/d`. The final column uses 0.01 cm⁻¹ = 0.001 mm⁻¹ as a comparison limit.

| Assumed budget | d | T | Implied α (mm⁻¹) | Kaji specimen T |
| --- | --- | --- | --- | --- |
| Si, constant over 3–5 µm | 22.45 mm | 97.8% | 0.000991 | >97.780% |
| Ge, 3 µm | 6.29 mm | 96.5% | 0.005664 | >99.372% |
| Ge, 4.8 µm | 6.29 mm | 94.6% | 0.008826 | >99.372% |

The Si estimate agrees at the reported precision. The Ge budgets require much
higher attenuation than the reference specimen. Their grade, temperature and
measurement basis remain unspecified. These comparisons cannot validate a
catalog record or establish zero loss.

## Place a declared model

The component pose places the local coordinate origin. To keep an offset first vertex, coated face or thin
plane, omit the optional frame or set `frame.origin` to `MODEL_ORIGIN` where a frame is accepted. For example,
`plane_z_mm: 2` places a thin lens 2 mm along local +Z. The project check reports `DESIGN_GEOMETRY_EXTENDED`
when it enlarges the declared body to contain the optic. Compare `details.stated` with `details.used`.

## Copy joined prisms

For a catalog prism with joined bodies, `os-optics project model-from-catalog SKU` returns
`optical_models`. Insert the entire list, the returned materials and any coatings into your
Project. Place its first model on the component. The remaining models describe the individual
bodies with their optic axes. The Python equivalent is `os_optics.local.declared_models`.

### Comparing absorption at a supplier wavelength

With catalog `2026-12-03.1`, try `os-optics catalog material GE_FREY2006 --at-nm 3000 --thickness-mm 6.29`.
The separate `other_grade_absorption_references` list compares supplier data at their published conditions.
These points never fill gaps in the selected material, change dispersion or set a Project budget.
The [source list](../../src/os_optics/absorption_references.py) gives each supplier URL.
An unspecified temperature remains unknown. Only the requested point is matched, with no interpolation or band estimate.

* For Umicore Standard Optical Grade Ge at 25 °C, typical absorption yields 99.705% at 3 µm,
  3.205 percentage points above the historical 96.5%. Maximum absorption gives a lower bound of 99.373%.
* For `SI_FREY2006` at 22.45 mm, the separate Crystran 3000 nm and CRYSTAL GmbH 5000 nm examples
  each give 97.780%, close to the historical 97.8%. Neither describes the Frey sample.
* For `ZNSE` at 3800 nm the comparison is MolTech CVD ZnSe only.

Each internal fraction uses `exp(-alpha_cm_inverse * thickness_mm / 10)` for absorption alone. Surface,
coating and scattering losses are separate.
