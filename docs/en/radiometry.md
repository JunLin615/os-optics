# Relative illumination in a centred camera

Use `results radiometry` to ask how much light from a uniform, unpolarized object cone reaches
the image plane. The calculation traces the run's optical surfaces again. It ignores the launch
beams and the detector's active area, so samples can extend beyond the chip edge.

## Measure image points

Save these settings as `profile.json`. The first column of each spectral pair is the vacuum
wavelength in nm and the second is its radiance weight. The circular hood is 1 mm in front of
the first vertex, toward the object. Omit `hood` for an open entrance.

```json
{
  "radii_mm": [0, 1, 2],
  "spectrum": [[550, 1]],
  "half_angle_deg": 60,
  "hood": {"radius_mm": 3, "setback_mm": 1}
}
```

For a saved run with a monitor named `image`, write the report outside the run directory.

```bash
os-optics results radiometry run --monitor image --request profile.json --out acceptance.json
```

Without `--out` the full report goes to standard output. Exit 0 means every requested ratio is
available. Exit 2 preserves the report and flags unavailable ratios. Exit 1 indicates a refused
analysis and exit 64 a file or usage error.

The equivalent Python query reads the same settings.

```python
import json
from pathlib import Path
from os_optics.results import load_run

profile = json.loads(Path("profile.json").read_text(encoding="utf-8"))
report = load_run("run").radiometry("image", profile)
for point in report["samples"]:
    ratio = point["relative_illumination"]
    print(point["radius_mm"], ratio.get("value"), ratio.get("reason"))
```

## Check a finite ring

To check a point near 2 mm with independent forward sampling, replace `radii_mm` with
`"annuli_mm": [[0, 0.1], [1.95, 2.05]]` and keep the spectrum, hood and illumination cone fixed.
The first disc supplies the axial mean. The second bin measures a ring 0.1 mm wide. Finite-area
averages can differ from point measurements, especially at a steep falloff. Increase
`samples_per_stratum` in powers of two when few proposals land in a bin.

## Read the result

- `acceptance` in sr is irradiance per unit radiance. Multiply by radiance in W/(mm²·sr) for
  irradiance in W/mm². Multiplying an annular mean by `area_mm2` gives integrated acceptance in mm²·sr.
- `geometric_acceptance`, `bulk_acceptance` and `interface_acceptance` isolate the effects of clipping,
  bulk extinction, and surface transmission. `relative_illumination` in unit `1` divides the spectrally
  weighted acceptance by its axial reference. Multiply a modeled ratio by 100 to obtain percent.
- Each wavelength in `spectrum` must be inside every refracting model's `valid_band_nm` on the route.
  A lens characterized for 530–570 nm accepts a 550 nm query even if the original source was at 600 nm.
  At 600 nm the report gives `MODEL_WAVELENGTH_OUTSIDE_BAND`. A mix of both keeps the 550 nm
  result in `lines` and marks the weighted values `UNAVAILABLE`. If an older run reports
  `MODEL_BAND_NOT_RECORDED`, run the Project again with its catalog to record the model band.
- A blocked integration node triggers a local rescan. `refined_nodes` counts those probes.
  When any remain unresolved (`missed_nodes`), increase `chord_segments` and `boundary_iterations`.
- `DARK_AT_RESOLUTION` means neither grid resolved a transmission region. A missing or zero
  reference suppresses every ratio. Check the per-wavelength `lines` and `diagnostics` before using
  the values. The difference between two resolutions does not bound missed narrow openings.

This model requires coaxial refracting surfaces and stops with circular clear apertures in
matching ambient media. A direct ray crosses each face once in order. A return to a curved face
or a hit on an opaque flange or side wall before the image excludes the ray in both sampling methods.
The model excludes reflections, scatter contributions, diffraction and sensor response.
Keep the illumination half-angle distinct from a camera's design field angle. See the
[integration method and limits](../engine/RADIOMETRY.md) and [other run queries](results.md).
