# How focus moves with temperature

Use `project thermal` to evaluate one design at several temperatures. The glasses, mirrors and mount expand, the glass and air
indices follow, and each temperature reports its own focal distances, defocus and requirements.

## Sweep the example lens

```bash
os-optics project example > project.json
```

The example focuses a beam on the plane `focal_plane` with an N-BK7 lens, `L1`. Save this request as `thermal.json`. It puts the lens
and the plane on an aluminium rail.

```json
{
  "temperatures_c": [-20, 20, 60],
  "expansion": {
    "material_cte_per_K": {"N-BK7": 7.1e-6},
    "mount_cte_per_K": 23.6e-6
  },
  "first_order": {"components": ["L1"], "wavelength_nm": 780, "detector_id": "focal_plane"},
  "evaluate": {}
}
```

```bash
os-optics project thermal project.json --request thermal.json --projects-dir at-temperature > sweep.json
```

`first_order` asks for the focal distances of the listed components. `evaluate` assesses the Project's targets at each temperature.
Leave out the one you do not need.

| Temperature | EFL | Defocus | Focus shift |
| ---: | ---: | ---: | ---: |
| -20 °C | 100.737 mm | 0.024 mm | +0.086 mm |
| 20 °C | 100.746 mm | -0.062 mm | 0 |
| 60 °C | 100.754 mm | -0.149 mm | -0.087 mm |

Defocus is the distance from the detector to the image, positive when the image lies beyond the detector. The shift is measured from
the Project's own temperature, 20 °C here.
The aluminium rail moves the plane away faster than the image follows. Both targets still hold at all three temperatures: the spot
radius changes by less than 0.1 % from 25.0 µm.

## State the expansion coefficients

You supply every coefficient, in 1/K. OS Optics has no table of them, so take them from the data sheet of the glass, the mirror
substrate and the mount.

| Field | What expands |
| --- | --- |
| `material_cte_per_K` | Every element made of that optical material |
| `component_cte_per_K` | One component as a whole. Use it for a mirror's substrate or a stop's plate |
| `mount_cte_per_K` | The distances between components and to the observation planes |
| `spans` | A distance held by a spacer of another material, such as `{"from_id": "M1", "to_id": "M2", "cte_per_K": 1.3e-6}` |

The mount holds each part at the point its pose places: the first vertex of a lens, the reflecting vertex of a mirror. Glass grows
from that point into the air gap behind it.

## Check what stayed constant

`held_constant` in the reply lists every material and part without the data to change, with the reason. An empty
`material_cte_per_K` therefore still answers, but says that the glasses kept their size. A glass without thermo-optic data keeps
its index and is listed too.

The sweep assumes one uniform temperature. Stress, bending of cemented surfaces and temperature gradients are not modelled.

## Read the result

Each entry of `temperatures` states its own `temperature_c`, `first_order`, `evaluation` and `problems`. There is no verdict over
the temperatures. Exit 0 means every temperature was computed. Check the requirements of each one yourself, because an unmet
requirement does not change the exit code. Exit 2 means some temperature could not be computed, and its `problems` say why.
Exit 65 indicates a refused request and exit 64 a file or usage error.

`--projects-dir` saves the expanded Project of each temperature. Run or open one like any other Project. A catalog lens that
expanded is listed in `declared_copies`, because it is no longer the catalog's part.

Check `light_direction.rule` when light can enter the lenses from either side. `ASSUMED` means no source settled the direction,
so the back focal distance and defocus follow the order of your component list. Add `source_id` to `first_order` to choose the light.

From Python:

```python
import json
from pathlib import Path
from os_optics.local import project_at_temperature, thermal_sweep

project, request = (json.loads(Path(name).read_text(encoding="utf-8")) for name in ("project.json", "thermal.json"))
for state in thermal_sweep(project, request).states:
    print(state.temperature_c, state.first_order["efl_mm"], state.first_order["defocus_mm"])
hot = project_at_temperature(project, 60, request["expansion"]).project   # an ordinary Project
```

See [the expansion model and its checks](../engine/THERMAL.md) and [other analyses](results.md).
