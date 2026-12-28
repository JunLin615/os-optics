# A design at stated temperatures

[`os_optics.local.thermal`](../../src/os_optics/local/thermal.py) brings a Project to another temperature and sweeps a list of
them. It expands the elements and what holds them apart, evaluates the glasses and the air at the temperature, and leaves the rest
to the ordinary analyses. See the [user guide](../en/thermal.md) for a first request.

## Entry points

| Caller | Call |
| --- | --- |
| One temperature | `os_optics.local.project_at_temperature(project, temperature_c, expansion, *, catalog)` returns a `ThermalProject`; its `project` is an ordinary Project to save, inspect or run |
| A sweep | `os_optics.local.thermal_sweep(project, request, *, catalog, pattern_files, pattern_dir)` returns a `ThermalSweep` with one `ThermalState` per temperature |
| JSON API | `json_api.thermal_sweep(document, request, pattern_files=None)`: `pattern_files` holds the `FILE` modulator patterns (`{file name: bytes}`) that an evaluation at each temperature reads |
| Command line | `os-optics project thermal PROJECT --request FILE [--projects-dir DIR]` |

The request is [`ThermalSweepRequestV1`](../../src/os_optics/contracts/thermal.py) (`os-optics schema thermal-sweep-request`).

## Checking the Fairfield ZnSe sample

The [reference records](../../tests/fixtures/materials/redistributable_materials.json) include
`ZNSE_HOWE2026_FAIRFIELD`, an absolute index fit for one PVD single crystal. The Fairfield table in
[Supplement 1 v2](https://doi.org/10.6084/m9.figshare.31975719.v2) omits 12 exponent minus signs.
[Howe et al., Table 3](https://doi.org/10.1364/OE.589723) gives negative exponents for the linear and
cubic terms of S₃ and all five terms of each of λ₁ and λ₂. The record keeps the corrected columns
in ascending powers of kelvin. Evaluate the pole polynomials in µm before squaring them.

From the source root, run this Python example to make a local copy of the synthetic test catalog.
The example preserves its test version and adds the three CHARMS records. It leaves the installed catalog unchanged.

```python
import json
from pathlib import Path

fixtures = Path("tests/fixtures")
catalog = json.loads((fixtures / "catalog/test_optical_catalog.v2.json").read_bytes())
library = json.loads((fixtures / "materials/redistributable_materials.json").read_bytes())
ids = {"SI_FREY2006", "GE_FREY2006", "ZNSE_HOWE2026_FAIRFIELD"}
catalog["schema_version"] = "3.6"
catalog["materials"].extend(r["public"] for r in library["records"] if r["material_id"] in ids)
with open("charms-catalog.json", "x", encoding="utf-8") as output:
    json.dump(catalog, output)
```

```sh
os-optics catalog --catalog charms-catalog.json material ZNSE_HOWE2026_FAIRFIELD --at-nm 4000 --temperature-c=21.85 --thickness-mm 10
```

At 295 K the fit gives `ir.at.n` ≈ 2.43384 and `ir.at.transmission.internal_transmittance` is null.
The [CLI tests](../../tests/test_thermo_validity.py) check 1000–4500 nm and 30–325 K, including
the boundaries. The MolTech CVD absorption point at 3800 nm belongs to a different sample.

## Expansion model

The reference is the Project's own temperature `T0`, `environment.temperature_c`, 20 °C unless stated. A body with the linear
coefficient `a` has every length multiplied by `s = 1 + a (T - T0)`. `a` is the mean coefficient between the two temperatures. The
caller states every coefficient; the Engine has no table of them.

| Part | At temperature `T` |
| --- | --- |
| Index | The Project's environment takes `T` at its own pressure. Materials with Schott dn/dT data or a temperature law, and the air, are evaluated there |
| Element of one material | A similar body about its frame origin: thicknesses, radii, clear apertures, edges, solids, grating period, the depth and normalization radius of a diffractive face. Conic constants and angles stay. The coefficient of `r^p` scales by `s^(1 - p)`; Zernike, XY, biconic and toroidal terms scale so that `z'(s x, s y) = s z(x, y)`. A gradient-index profile stretches with its rod |
| Cemented element | Each glass keeps its own thickness coefficient. It grows from the frame origin, also where that lies inside a glass. The shared surface takes the mean of the two coefficients, listed in `cemented_surfaces`. Mechanical edges take the largest factor of the element. Bending and stress are not modelled |
| Mount points | The mount holds each component at its frame origin, the point its pose places: the first vertex of a lens, the reflecting vertex of a mirror. Vectors between these points and to the observation planes scale with `mount_cte_per_K`. Positions scale about the design origin; orientations stay |
| Air gap | The mount's growth less the glass's, because glass grows from its own mount point. The same rule holds for each glass group of an element with air gaps and for the members of a `COMPOUND` unit, whose cell belongs to the mount |
| Span | `spans` gives the vector from one component or plane to another its own coefficient. Spans can follow one another; each point is the end of one span at most |
| Mirror, stop or other element without a stated body material | Scales with `component_cte_per_K`, which also replaces the materials' coefficients for any other element |
| Configurations | Every configuration's poses and entrance pupil move by the same rules. A sweep takes one configuration |

A body of several materials whose plane faces must stay in contact, such as a cube of two glasses with different coefficients, has
no such expansion. It gives `THERMAL_MIXED_BODY` until the request states one coefficient for the element.

A catalog product whose body expands is no longer the catalog's part. Its component then uses a declared copy of the product's
model, listed in `declared_copies`. A published first-order summary of an expanded model is left out, since it describes the
reference temperature. At `T0` the Project is returned unchanged, with its hash.

## What stays constant

`held_constant` names each item with its kind, its components and the reason:

| Kind | Meaning |
| --- | --- |
| `MATERIAL_EXPANSION` | The request states no coefficient for this material: its elements keep their size |
| `MATERIAL_INDEX` | The material has no thermo-optic data: its absolute index stays |
| `MOUNT` | No `mount_cte_per_K`: distances that no span covers stay |
| `COMPONENT_DIMENSIONS` | No body material is stated, or the model keeps its stated dimensions (modulators, nonlinear crystals, products of joined bodies) |
| `DIFFRACTIVE_RELIEF` | The relief is stated by its design wavelength and stays blazed for it. State `depth_um` to let the depth expand |
| `DECLARED_FOCAL_LENGTH` | A thin lens states its focal length as data |
| `SYSTEM_APERTURE` | The stated aperture value is kept; its pupil plane moves with the mount |

Coatings, stated retardances, rotations and transmittances, sources and their beams, detector pixels, bulk absorption and the air
pressure also stay, without a row of their own. Temperature gradients, stress, stress birefringence and mount distortion are not
modelled.

## First-order numbers

With `first_order`, [`paraxial_analysis`](README.md#spacing-lenses-and-mirrors-paraxial-analysis) analyses the listed components of
each temperature's Project.

| Key | Meaning |
| --- | --- |
| `efl_mm`, `bfl_mm`, `ffd_mm` | As `paraxial_analysis` states them, in the air of that temperature |
| `image_distance_mm` | From the last exit vertex along the light to the paraxial image of `object_id`, or to the rear focal point without one |
| `detector_distance_mm` | From the last exit vertex along the axis to the plane of `detector_id`, which moves with its mount point |
| `defocus_mm` | `image_distance_mm - detector_distance_mm`: positive when the image lies beyond the detector |
| `efl_shift_mm`, `bfl_shift_mm`, `focus_shift_mm` | EFL, BFL and defocus less their values at `T0` |
| `refractive_indices` | Absolute indices of the air and of the listed components' materials |

The reply's `reference` holds the values at `T0`. A `null` image distance is an image at infinity. The reply's
`light_direction` is `paraxial_analysis`' record of the light these numbers follow, at `T0`. Its `rule` is `ASSUMED` where no source of the
Project decides the direction (`notes` name the sources that disagree). `bfl_mm`, `ffd_mm` and `defocus_mm` then belong to light that runs
through the components in the order listed, and `source_id` in `first_order` fixes the direction. A temperature whose light differs from it
states its own `light_direction` in its `first_order`.

## Results of a sweep

With `evaluate`, each temperature carries its own ordinary [evaluation](README.md): status, requirements and issues of that
temperature's Project. No status, verdict or count joins the temperatures.

A temperature that cannot be computed states `problems` with a `stage` (`EXPANSION`, `FIRST_ORDER` or `EVALUATION`) and leaves the
others standing. `THERMAL_GEOMETRY_INVALID` is a design that no longer fits together, for example an air gap that closes. A request
that does not fit the Project is refused as a whole with `THERMAL_SWEEP_INVALID`: an unknown id, a repeated temperature, or a
coefficient whose length change reaches a tenth, which is a coefficient in other units.

The command exits 0 when every temperature was computed, 2 when some was not, 65 for a refused request and 64 for a file or usage
error. An unmet requirement does not change the exit code.

## How it is checked

[`tests/test_thermal_sweep.py`](../../tests/test_thermal_sweep.py) compares with references that share no code with the Engine:

- A singlet's EFL, BFL and defocus between -40 and 60 °C agree with the lensmaker's equation and the glass's published index law
  to 1e-7 mm.
- A thin lens follows `df/dT = f (a - (dn/dT) / (n - 1))`, with `n` relative to air.
- A cemented doublet and a singlet in a barrel agree with a surface-by-surface matrix to 1e-7 mm, whether written as one element,
  as two components or as a `COMPOUND` unit.
- A two-mirror telescope whose mirrors and structure share one coefficient keeps its image on the detector to 1e-9 mm. With glass
  mirrors on a metal structure it follows the two-mirror formula.
- Each sag shape, read by separately written formulas, satisfies `z'(s x, s y) = s z(x, y)`.
- At `T0` the Project hash, the first-order numbers and the readings equal the nominal ones.
