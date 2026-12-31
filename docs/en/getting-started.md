# Your first optical design

[User guide](README.md) · English · [简体中文](../zh-CN/getting-started.md)

This walkthrough builds a two-lens beam expander, runs it locally, and opens its optical scene. Complete the [installation](installation.md) first.

## 1. Load the catalog

```bash
os-optics catalog sync
os-optics catalog list --category LENS --wavelength-nm 780 --limit 20
```

The catalog lists OpenSci optical components with their design specifications and simulation models. Copy a returned `optical_sku` into `os-optics catalog show OPTICAL_SKU` to inspect a component.

## 2. Create a project

```bash
os-optics project example --kind beam_expander > project.json
```

In Windows PowerShell 5.1, use:

```powershell
os-optics project example --kind beam_expander | Out-File -Encoding utf8 project.json
```

The generated JSON includes optical components, poses, sources, observation planes, and targets. Each catalog component carries the catalog version used by the design.

Other starting points:

| Example kind | Optical system |
| --- | --- |
| `focus` | A single focusing lens |
| `folded` | A fold mirror and a lens |
| `beam_expander` | A two-lens telescope |
| `relay_4f` | A 4f relay |
| `folded_expander` | A folded beam expander |
| `dichroic_routing` | Two wavelengths routed by a dichroic mirror |
| `polarization` | A waveplate and polarizer |
| `two_beam_interference` | Two arms from one laser crossing at an observation plane |
| `two_color_dichroic` | A two-line source routed to two detectors |
| `dichroic_combiner` | Two lasers combined onto one beam |

With a catalog release that states each coating's group-delay bound (catalog schema 3.2,
such as release `2026-10-28.1`), `two_beam_interference` reports fringe visibility and
coherence together with that delay bound. Where a coating does not state its phase,
`phase_difference_rad` is computed with the bare interface's phases and its `value_basis` is an
`ESTIMATE` that names the coating (`UNSTATED_PHASE_AS_INTERFACE`). Behind an ideal thin lens, a
Faraday rotator or a grating it is an `ESTIMATE` on the thin-element path (`THIN_ELEMENT_PATH`). It
has no value, and the result lists `PHASE_UNDEFINED`, only behind a modulator beam of open phase.

In the arrivals table, `value_basis` identifies estimated chief paths and phases behind thin elements.
These estimates do not supply a wavefront or an absolute handoff phase. An unbounded delay difference
leaves the coherence factor between 0 and 1, even when both beams have a stated coherence length.
The pair reports the delay sensitivity per millimetre and the affected passes when the spectrum is known.

## 3. Simulate

```bash
os-optics project run project.json --out-dir run
os-optics project verify run
```

The run command writes the result and its supporting artifacts into `run`, reporting its progress in the terminal; Ctrl+C stops it. It exits 0 when the calculation completes and every target is met (see [exit codes](results.md#exit-codes)). Start with `manifest.json` for the overall status and target outcomes. See the [results guide](results.md) for individual files and status meanings.

## 4. Explore the scene

```bash
os-optics view run
```

Use the camera presets, select an optical element to see its properties, and toggle beam paths. The viewer supports English and Chinese. Stop the local viewer with Ctrl+C in the terminal.

For a standalone HTML view or image snapshots:

```bash
os-optics view run --write-html view.html
os-optics view run --snapshot shots
```

## 5. Inspect, change, repeat

```bash
os-optics results describe run
os-optics export arrivals run --format csv --out arrivals.csv
os-optics schema project
```

To point the first lens's local +Z axis 0.02° below design +X, save this operation as `ops.json`.

```json
[{"op":"set_component_pose","instance_id":"L1","rotation":{"axis":[0,1,0],"angle_deg":90.02}}]
```

`set_component_pose` and `set_observation_pose` (with `observation_id`) set an **absolute orientation**.
Give either `rotation` with a nonzero axis and an angle in degrees, or `quaternion_wxyz`.
Use the design frame for components and free planes, and the device's local frame for attached planes.
Add `position_mm` to move the origin as well. To turn an object relative to its current pose, use `transform`.
To move a centered +Z design along Z, select every component and every unattached observation plane.
With all nominal field sources pointing towards +Z, this also moves configured component poses and the Project
and configuration entrance pupils. A partial selection, lateral shift or tilt leaves those coordinates unchanged.

For `mirror.flat` and `mirror.curved`, local +Z is the front normal at the vertex. For light travelling along +X at
normal incidence, turn +Z towards −X with `"quaternion_wxyz":[0.7071067811865476,0,-0.7071067811865476,0]`.
The incident direction **d** and front normal **n** at the hit must satisfy `d · n < 0`. A back hit can give
`BLOCKED_BY_BACK_SIDE`. Supply `reflectance` or both `reflectance_s` and `reflectance_p` when building a mirror.
For `mirror.hollow_roof` and `retroreflector.hollow_corner`, light enters along local −Z. Shift the beam away
from the seams. A centred axial ray passes through the default 0.01 mm gap.

A source or an observation plane inside an element, such as an emitter in a cover glass or a detector in immersion oil,
states that element's material as `"medium": "N-BK7"`. Without it, the light starts and ends in air. Model a liquid as an
element with the liquid's material.

Run the revised design while keeping the original Project. `os-optics project update --help` lists all operations.

```bash
os-optics project update project.json --ops ops.json -o revised.json
os-optics project check revised.json
os-optics project run revised.json --out-dir run-revised
os-optics results targets run-revised
os-optics results freshness run --project revised.json
```

When saving in place, `project update`, `project import-prescription` and `project update-catalog`
write a temporary file beside the Project and replace the original only after the file closes successfully.
If the output is a symbolic link, the commands update its target and keep the link.

`project update` reports the result of `project check`. A refused operation writes nothing.
Add `--require-check` to write the Project only when the check passes. The final command identifies how the old run differs
from the revised Project. Inspect execution, quantity validity and optional target
assessments separately. A target-free run can still calculate useful quantities. Keep each
run for comparison; the [budget recipe](https://github.com/JunLin615/os-optics-kit/blob/main/docs/workflow-recipes.md#computation-budgets)
in os-optics-kit explores how limits affect completion and available results, and its
[editing recipe](https://github.com/JunLin615/os-optics-kit/blob/main/docs/workflow-recipes.md#edit-a-project-by-id) edits by object ID with a
saved retry record.

## Working with your agent

Give your coding agent a concrete task:

> Use OS Optics to create a beam-expander example. Run it locally, inspect the target outcomes and power budget, and export the beam-arrival table as CSV. Show me the 3D view and explain the beam sizes and component spacing.

The CLI returns structured output, and the Python API lets an agent read the same project and scientific results. The [beam-expander case](https://github.com/JunLin615/os-optics-kit/tree/main/cases/beam-expander) in os-optics-kit shows the complete local workflow, and `os-optics-kit skills install --dest DIR` installs the kit's agent skill, `optical-design` (`DIR/optical-design/`).

Next: [Read and export results](results.md) or [continue to hardware](hardware.md).
