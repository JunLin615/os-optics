# Image quality across a sensor

Use `sensor-imaging` to find the MTF, relative illumination and distortion of a camera lens at chosen
field angles. Elements may be tilted or decentred, so the left and right sides of the sensor can differ.

## Ask for a few fields

Save this request as `request.json`. The weights are incident power per unit area for each colour, and
frequencies are in cycles/mm on the sensor.

```json
{
  "observation_id": "sensor",
  "spectrum": [
    {"wavelength_nm": 486.13, "weight": 0.25},
    {"wavelength_nm": 587.56, "weight": 0.5},
    {"wavelength_nm": 656.27, "weight": 0.25}
  ],
  "reference_wavelength_nm": 587.56,
  "fields": [
    {"field_id": "axis", "angle_deg": 0},
    {"field_id": "right", "angle_deg": 5, "azimuth_deg": 0},
    {"field_id": "left", "angle_deg": 5, "azimuth_deg": 180}
  ],
  "frequencies_cyc_per_mm": [50],
  "pupil_samples": [65, 129, 257],
  "convergence": {"mtf_absolute": 0.005, "relative_illumination_absolute": 0.01}
}
```

`observation_id` names the plane that stands for the sensor. The Project needs one aperture stop, or name
the stop in `stop_surface_id`. If the sensor is tilted, give the lens axis as `optical_axis`.

```bash
os-optics project sensor-imaging project.json --request request.json > report.json
```

Exit 0 means every MTF, illumination and distortion you asked for is there. Exit 2 keeps the report and marks the ones that are not. The focal
length, F-number and geometry carry their own status and do not change the exit code. Exit 65 indicates a refused request and exit 64 a file or usage error. For a saved run, use
`os-optics results sensor-imaging run --request request.json`. There a refused request exits with 1.

The same calculation from Python reads the same file.

```python
import json
from pathlib import Path
from os_optics.local import sensor_imaging

project, request = (json.loads(Path(name).read_text(encoding="utf-8")) for name in ("project.json", "request.json"))
report = sensor_imaging(project, request)
for row in report["positions"][0]["fields"]:
    mtf = row["mtf"][0]
    print(row["field_id"], mtf["meridional"].get("value"), mtf["sagittal"].get("value"), row["relative_illumination"].get("value"))
```

The [complete example](../../examples/sensor_imaging/evaluate.py) has a small lens with a tilted, decentred element.

## Choose the sampling

By default `pupil_samples` takes one density or up to six, from 16 to 1025. Adjust `work_limits.levels` and `work_limits.pupil_samples` to change these limits. With tolerances in `convergence`, the lens is sampled more densely until a
number settles, and only then does it get a `value`.

For a measurement at a fixed density, leave out `convergence`:

```json
"pupil_samples": [128]
```

Each reading is then in `numerical.values`, next to the reason `CONVERGENCE_NOT_CHECKED`. It is a valid reading at that density. It does not
show how much a denser pupil would change it. If one of several densities gives no reading, its value is `null`, `numerical.missing` says why, and the
command exits with 2. You can also state only `mtf_absolute` or only `relative_illumination_absolute`.

Any set of directions works, up to 512 per request by default (`work_limits.fields`). Set `mtf` or `relative_illumination` to `false` to skip what you do not need. `interface_loss` and
`bulk_loss` choose which losses count.

## Read the result

- `meridional` is the MTF along the field's azimuth and `sagittal` the one across it.
- `relative_illumination` compares each point with the axial image point of the same lens. Multiply by 100 for percent.
- `distortion` compares the chief ray with `f tan(angle)`. The focal length is measured on the lens. Set
  `prescribed_focal_length_mm` to add a comparison with a nominal value.
- `f_number` is the measured focal length over the entrance pupil diameter. Both describe the lens as built, with its tilts and decentres.
  For the values of the centred lens, evaluate the Project without those errors.
- `extremes` names the weakest field for each quantity.
- `geometry` gives the thinnest and thickest points of each element and gap, and any overlap.
  It compares faces and stop plates, not the sides of elements.

## Include the pixels

The MTF describes the lens alone. To compare it with a slanted-edge measurement of a camera, add the sensor's pixels:

```json
"detector": {"pixel_pitch_mm": [0.004, 0.004], "fill_factor": 0.8}
```

Each field then has `sfr`, the MTF times the blur of one pixel, for both directions. `sfr_at_nyquist` is the response at the highest frequency the
pixels can sample and `sfr50_frequency` is where it falls to one half. Ask for frequencies close to that point to locate it more precisely.
The response is always positive, also where the image contrast is reversed. Demosaicing, sharpening and other processing in a real camera are not included.

## When a number is missing

Each missing number has a `cause` and a `reason`.

| `cause` | What it means | What to do |
| --- | --- | --- |
| `PHYSICAL` | an aperture or absorber stops all light of this field | change the lens or the field |
| `MODEL` | data are missing, such as the bulk loss of a glass | supply the data, or set `bulk_loss` to `false` for a lossless estimate |
| `NUMERICAL` | the pupil densities do not agree yet, or were not compared | add a higher value to `pupil_samples`, or see [the sampling](#choose-the-sampling) |

Treat `MODEL` and `NUMERICAL` as unknown. They do not show that the lens fails. The reason `PUPIL_SEARCH_OPEN` means that light from other
parts of the lens may reach the point and could not be excluded. A denser pupil does not change that.

## Try other sensor positions

Add `"sensor_shifts_mm": [-0.02, 0, 0.02]`. Positive values move the sensor away from the lens. The report has
one entry in `positions` for each. The steps can be uneven. The light is normally traced once, so more positions cost little for MTF.
Relative illumination traces each position's own light, but the search for it starts from what the positions share.
Where something lies between two positions, each is traced on its own. Set `reuse_rays` to `false` to trace them all separately.
For the spot, wavefront or point spread function through focus, use [through-focus imaging](through-focus.md).

## A field angle in an ordinary evaluation

`sensor-imaging` and `results geometric-psf --field-deg` take a field angle directly. An ordinary
`project evaluate` has no field input. There a field angle is the source itself, turned about the axis across the beam:
a quaternion `[cos(t/2), 0, sin(t/2), 0]` turns it by `t` towards `+x`. Move the source across as well, so that its
axis passes the centre of the entrance pupil. Its central ray is then the chief ray, and a `position_u_mm` target on the
image plane reads the field point.

Moving a source across without turning it is not a field angle. A parallel beam moved sideways still focuses at the axial
image point, apart from the lens's aberrations. Widen the image plane's aperture to hold the off-axis beam. A beam that misses the plane gives no reading, and
the plane reports `OBSERVATION_NOT_REACHED`. The `readings` preset leaves out the plane bounds, so the plane's
`quantity_state` stays `NOT_COMPUTED` even when the reading is there.

The [field-angle example](../../examples/field_angle/evaluate.py) turns the source of this page's lens to 5° and 10°
and prints each image height beside `f·tan(t)`. At 5° it gives the same image height as `sensor-imaging`.

## Use the numbers in another program

Add `"colour_evidence": true` to list each colour's transmitted light, complex transfer and projected irradiance at every pupil
density under `levels`. These terms are raw: a program that uses them must check convergence itself. The example rebuilds the MTF
from them. See [the keys and conventions](../engine/SENSOR_IMAGING.md#data-for-another-program).

The calculation covers direct light from a distant object through refracting surfaces. It leaves out ghosts and scattered
light. See [the model and its limits](../engine/SENSOR_IMAGING.md) and [other analyses](results.md).
