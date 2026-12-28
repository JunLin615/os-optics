# Match a lens to a cooled detector

A cooled infrared detector looks out through the cold stop, the opening of its cold shield. Use `cold-stop` to find
where the lens puts its exit pupil, how much warm housing the detector sees around it, and how much of the beam the
cold stop cuts.

## Describe the detector

The Project needs the cold stop as an aperture surface and the detector as an observation plane. Include the dewar
window and the cold filter as plates, because they move the exit pupil. Save the facts of the detector's drawing as
`request.json`.

```json
{
  "interface": {
    "observation_id": "fpa",
    "cold_stop": {
      "surface_id": "COLDSTOP/stop",
      "opening_diameter_mm": 3.6,
      "opening_tolerance_mm": [0.05, 0.10],
      "axial_tolerance_mm": 0.05
    },
    "cold_shield_height": {"value_mm": 10.8, "datum": "COLD_STOP", "tolerance_mm": 0.2},
    "layers": [{"role": "WINDOW", "surface_ids": ["WINDOW/S1", "WINDOW/S2"]}],
    "detector": {"pixel_pitch_mm": [0.015, 0.015], "pixel_count": [320, 256]}
  },
  "wavelength_nm": 4000,
  "stop_surface_id": "STOP/stop",
  "convergence_absolute": 0.002
}
```

`stop_surface_id` names the lens's own aperture stop. Without it, the Engine takes the only other aperture stop, or the
face that limits the axial beam. It asks you to choose when two faces limit the beam equally.

Drawings measure the cold-shield height from different places, so `datum` has no default. For a height from the cold filter,
the last lens surface or the flange, name the surface in `datum_surface_id`. Otherwise the height is recorded but not checked.

```bash
os-optics project cold-stop project.json --request request.json > report.json
```

Exit 0 means every value is given. Exit 2 keeps the report and marks values that are unknown or not resolved to your
tolerance. Exit 65 is a refused request and exit 64 a file or usage error.

To allow a larger study, set `work_limits` on the request. For example,
`"work_limits": {"detector_points": 400}` permits a `"point_grid": [20, 20]`.
The other limits are `direction_samples`, `refinements`, `layers` and `faces_per_layer`.
Each refinement quadruples the grid area. See [sampling cost](../engine/COLD_STOP.md#sampling-cost).

## Read the match

| Quantity | What it tells you |
| --- | --- |
| `exit_pupil_distance`, `exit_pupil_diameter` | Where the exit pupil is, from the detector towards the lens, and its size |
| `exit_pupil_beyond_cold_stop` | How far the pupil lies beyond the cold stop. Negative means it is closer to the detector |
| `cold_stop_efficiency` | Scene directions as a share of everything seen through the cold stop. Below 1 the detector sees warm parts |
| `cold_stop_fill_ratio` | Share of the beam that passes the cold stop. Below 1 the cold stop cuts light |
| `beam_over_opening_area` | Size of the axial beam against the opening, by area. It is 1 when the focal ratio times the opening diameter equals the distance |

The two shares fail in opposite ways. An opening that is too large lowers the efficiency, and one that is too small lowers
the fill ratio. A lens designed with the cold stop as its aperture stop has a fill ratio below 1 on purpose.

Both quantities give the worst of nine pixels spread over the detector, corners included. Every point is listed in
`arrays.configurations[].points`. Use `point_grid` or `points_uv_mm` to choose others. With a tolerance on the opening or the
position, the quantities ending in `_within_tolerance` give the worst extreme.

## Check a zoom lens

A Project with configurations is checked in all of them. `exit_pupil_drift` is the range the pupil moves through, and
`arrays.across_configurations` names the worst configuration by each measure. Add `--configuration ID` to check only one.

```python
from os_optics.local import cold_stop

analysis = cold_stop(project, request)
print(analysis.quantity("exit_pupil_drift").value)
print(analysis.arrays["across_configurations"]["worst_configuration"])
```

The [complete example](../../examples/cold_stop/evaluate.py) builds a relayed mid-wave lens with two relay positions.

## What is not included

The analysis follows direct light through refracting surfaces at one wavelength. It does not count the emission of the lenses and
windows, the detector's own reflection (narcissus) or scattered light, and it does not compute noise. Folded lenses are refused.
See [the model and its limits](../engine/COLD_STOP.md).
