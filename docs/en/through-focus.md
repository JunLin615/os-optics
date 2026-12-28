# Image quality through focus

Use `through-focus-imaging` to see how the spot, wavefront, point spread function and MTF change as the image plane moves.
The lens is normally traced once for all positions.

## Compare three positions

You need a run directory and the id of its image plane. Save this as `request.json`:

```json
{
  "focus_offsets_mm": [-0.04, 0, 0.04],
  "imaging": {
    "polychromatic": true,
    "frequencies_cyc_per_mm": [0, 25, 50]
  }
}
```

```bash
os-optics project run project.json --out-dir run
os-optics results through-focus-imaging run --monitor sensor --request request.json > report.json
```

`focus_offsets_mm` moves the plane along its own normal. If the normal points along the light, a positive offset is farther
from the lens. If it points towards the lens, a positive offset is closer. Check `plane.normal` in the report.

`imaging` takes the settings of [`results imaging`](results.md#further-optical-analyses) and applies them at every position.
Omit it to use the defaults.

If you ran the Project with `--catalog FILE`, add the same option here.

Exit 0 means every position was analysed. Exit 2 means at least one was refused, and the others are still in the report.

From Python, no run directory is needed:

```python
import json
from pathlib import Path
from os_optics.local import EvaluationSession

project, request = (json.loads(Path(name).read_text(encoding="utf-8")) for name in ("project.json", "request.json"))
results = EvaluationSession().evaluate(project, outputs=("readings",)).results()
report = results.through_focus_imaging("sensor", request)
for position in report["positions"]:
    print(position["focus_offset_mm"], position["status"], position["execution"]["path"])
```

The [complete example](../../examples/through_focus/evaluate.py) compares three positions of a small lens with a tilted, decentred
element. It keeps its Project, request and a [summary of the result](../../examples/through_focus/summary.json) beside it.

## Read the result

Each entry of `positions` has the full imaging analysis under `analysis`. Before using a number, check its `state` and
`convergence` as you would for `results imaging`.

`execution.path` tells you where the rays came from:

| `path` | Meaning |
| --- | --- |
| `NOMINAL` | the plane as the run has it, offset 0 |
| `SHARED` | the same rays, continued to the new position |
| `RETRACED` | the lens was traced again, for the reason in `execution.reasons` |

A position is traced again when something stands between it and the original plane, such as a cover glass, a filter or a
baffle. Its result is just as valid and takes longer. To trace every position again regardless, add `"reuse_rays": false` to the request.

Offsets can be uneven and in any order. For one measurement at a fixed sampling, set `launch_grid` and `"convergence": false` in `imaging`.

## Many fields or a dense pupil

By default one request names up to 32 `fields` (`imaging.work_limits.fields`). For more, omit `fields` to analyse every beam source of the run that reaches the plane, or send several requests that
differ only in `fields`. State the wavelengths, weights and frequencies in each, then take the worst field over all of them.

`launch_grid` goes up to 256 by default. Raise `imaging.work_limits.launch_grid` for a denser pupil. For hundreds of field directions, consider
[sensor imaging](sensor-imaging.md) with `sensor_shifts_mm`. Its shifts follow the lens axis. The two MTFs agree to about 0.001 on the example lens.
Where the absolute value matters, prefer sensor imaging: it measures on the sensor itself.

See [the model, the sharing rules and the limits](../engine/THROUGH_FOCUS.md).
