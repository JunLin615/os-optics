# Results, visualization, and export

[User guide](README.md) · English · [简体中文](../zh-CN/results.md)

One run produces a complete record of the design and its simulation. The results API reads that record directly, so inspecting or exporting data does not rerun the simulation.

For source-qualified infrared throughput scenarios, see [infrared material budgets](catalog.md#infrared-material-budgets).

## Read the run directory

A completed `project run --out-dir RUN` replaces the previous run at that location. Choose a new directory
to keep both. If another run is writing there, the command exits with 64. Retry when the writer finishes.
An earlier run can verify as `CONSISTENT` and still be `HISTORICAL` with the current engine.
After an interruption, use `project verify RUN` to check the saved files and
`results freshness RUN --project P` to compare them with the Project. See the
[run directory reference](../engine/RESULTS_AND_EXPORT.md#run-directory-replacement-and-recovery).

| File | Contents |
| --- | --- |
| `manifest.json` | Overall status, target outcomes, identities, and file hashes |
| `project.json` | The optical project that was run |
| `engine_request.json` | The input passed to the physics engine |
| `simulation_result.json` | Target values, beams, observations, paths, power budget, and issues |
| `ray_data.json` | Traced chief and pupil rays, including surface crossings and optical path lengths |
| `local_validation.json` | Local Validation record with project, catalog, engine, and result identities |
| `optical_scene.json` | Structured optical scene |
| `optical_scene.glb` | 3D scene in glTF binary format |

For a declared `COMPOUND`, each array cell has its own pose and member ID in both scene files.
A Project allows up to 64 member declarations per unit, up to 256 cells per array, and up to 512
bodies per unit after expansion. To open a scene with more than 64 bodies in one unit, use a viewer
with an Engine that supports expanded array scenes. Older readers can reject such scenes.

```bash
os-optics results describe run
os-optics results monitor run output
os-optics project verify run
```

`output` is the observation-plane identifier in the beam-expander example. Use `results describe` to discover the planes available in your own run.

The run summary and `manifest.json` list each optical model under `element_models`. For a spatial light modulator
(`MODULATOR`), `fidelity` is `IDEAL_THIN_ELEMENT` whether the model comes from the catalog or the Project.

For a micromirror array, check `arrays.summary.validity.micromirror_interception` in `results modulator`.
It lists beams that illuminate both mirror states. The model allocates power on the device plane.
Using the projected area of each tilted mirror instead changes two strong orders by about 9.5% in the
[24-degree stripe example](../engine/PHYSICS_SCOPE.md#p10n-modulator-field-focal-pattern-directions-and-orders-of-a-pixelated-modulator).
Even a `KNOWN` order power depends on that assumption.

Each pixel integrates the incident beam over its active aperture, so the weak diffraction orders near a zero of the pixel's
envelope under a narrow or curved beam come much closer to their exact values. A strongly curved beam, whose phase changes by
more than about 0.7 rad across a pixel, is not resolved to the stated tolerance. Then
`arrays.summary.validity.aperture_moments_unresolved` names the beam and the share of its power left out, the check
`aperture_moment_omitted_share` fails, and `aperture_moment_error` bounds the absolute error from those omitted moments
as a share of incident power (`aperture_moment_error_basis` = `ABSOLUTE_INCIDENT_POWER_SHARE`). Even below 0.01, the
error can exceed the entire power of a weak `KNOWN` order. Above 0.01 every value except incident power becomes an
`OUT_OF_MODEL_SCOPE` estimate (`MODULATOR_APERTURE_MOMENTS_UNRESOLVED`).

For LCOS, `arrays.summary.reflection_matrix` indicates a full per-level polarization response.
`arrays.summary.subpixel_field` describes the field sampled within each pixel. Check
`arrays.summary.validity.normalization_unresolved` before using the power of any modulator. If it
reports `QUADRATURE_NOT_CONVERGED`, too little of the field's light propagates for its power scale to be
known within 1%. If it reports `OUTPUT_POWER_OUTSIDE_BUDGET`, the integrated power is negative or exceeds
the delivered power by more than 0.2%. Treat the affected result as an estimate. See the
[modulator output reference](../engine/RESULTS_AND_EXPORT.md#modulator-field).

## Interpret the result

When a quantity lies outside a component model's declared wavelength, angle or beam
domain, the targets that depend on it are assessed `INDETERMINATE` and carry the
model-scope issue code in `applicability_issue_codes`. The quantity keeps its value,
unit and bounds, so you can read the number while the assessment states that it does
not establish validity outside the declared domain. Keep the calculation inside the
domain when you need a `MET` or `UNMET` assessment; the
[metasurface case](https://github.com/JunLin615/os-optics-kit/tree/main/cases/interop-metasurface) in os-optics-kit works through such a domain.

A coating stated for a single design angle or wavelength keeps its published values when the light meets it beyond the
tolerance. The numbers that depend on it then also list `HELD_AT_NEAREST_STATED_POINT` under `value_basis.assumed`, with
the published angle or wavelength the values were read at. Light between two single wavelengths of one coating is
interpolated, not held, and carries only the range check; when beams of several wavelengths meet the coating, each number
lists the held value only for the light it reads that was held. An interference coating (dichroic, bandpass, edge-pass
or notch) beyond its angle tolerance and a filter list no held value, because their published values do not describe
light away from that point; their numbers carry only the range check.

```bash
os-optics results targets run
os-optics results freshness run --project project.json
```

For a Project warning, read `details` for the input values and model limits. For a run, `results targets` groups
out-of-model findings by source, code and location. Use `os-optics results describe run` to read every Engine
issue with its `numerical_context` and `affected_targets`. A focal-field refusal can also give `error.context`
with affected beam paths and the alternative composition when available.

Read these dimensions separately:

| Dimension | What to inspect | Meaning |
| --- | --- | --- |
| Computation | `outcome.execution`: completion, termination and budgets | Whether the requested computation completed, and which limits were exhausted |
| Quantity | The metric's value, unit, validity, bounds and applicability issues | A usable point value, an interval, an unavailable quantity or a quantity outside its model |
| Customer requirement | Each target's `assessment` and `outcome.requirements` | `MET`, `UNMET`, `INDETERMINATE` or `NOT_APPLICABLE`; no targets means no requirement was assessed |
| Freshness | `CURRENT`, `HISTORICAL` or `UNDETERMINED`, with reason codes | Whether the saved run corresponds to the supplied Project |
| Commercial result | The response to configuration or order commands | What can be purchased or ordered under that operation's conditions |

The run summary and `manifest.json` include a `status_note` explaining the overall diagnostic severity.
For example, if one target fails and another passes, the run can show `FAIL` beside the passing target.
Read `targets[].assessment` in the run summary to see which requirements were met.
In a saved run, look for `simulation.target_outcomes[].assessment` in `local_validation.json`.

An aggregate `PASS` does not answer all five questions. A completed run can have an
unmet optional target and still contain useful quantities. Read applicability on the
quantity or target you use: an unrelated scope issue does not invalidate every
quantity. Keep a bounded value as an interval, and preserve an indeterminate target
when its interval cannot determine the requested comparison.

A physical or computation-budget edit is reported as `PHYSICS_CHANGED`; a target-only
edit as `TARGETS_CHANGED`. Preserve the original run and its hashes. Changing targets
does not turn an old target assessment into a new one. A run made by an earlier engine
release whose input differs reads `HISTORICAL` with `ENGINE_CHANGED`. Another engine build can leave a
run `CURRENT` when both Project and lowered input match; inspect `engine_build_matches`
when reproducing the calculation. See the [comparison recipes](https://github.com/JunLin615/os-optics-kit/blob/main/docs/workflow-recipes.md#compare-and-freshness) in os-optics-kit.

`project verify` checks recorded artifact hashes and consistency. It does not compare
the calculation with an independent optical solution or an experiment. The analytical
references in the worked cases provide separate checks with stated assumptions.

## Power on a small detector or behind a stop

Near a focus, check how much of the spot the detector or stop admits. Below the ray spread
limit, the captured power, its interval and the `power_W` target decision all use the
paraxial Gaussian. The interval can miss the effect of aberration even in a `PASS` run.
In a 1 mW singlet example, the Engine reports 0.9070 mW on a detector of radius 12 µm
and marks a 0.88 mW minimum `MET`. A diffraction calculation gives 0.8494 mW,
so the Engine overestimates the power by 6.8% in this example.

Compare `pupil_rms_radius_mm` with the active radius. If the spot is comparable to the
opening, check a close decision with an independent field calculation. Do the same when
`GAUSSIAN_ABERRATION_DOMINATED` appears or several similar openings clip the beam.
In the latter case, start propagation before the first cut to avoid removing the same
tail twice. See [Gaussian model limits](../engine/KNOWN_LIMITATIONS.md).

## Reading untraced power

In `os-optics results monitor run output`, `untraced_power_W` is a diagnostic for the
`output` plane. The same breakdown appears in `os-optics results monitors run`.
Read `untraced_power_parts` in watts.

- `unknown_fate_W` covers light whose destination remains unresolved, including probe
  branches left when a trace budget ran out.
  A beam that the interaction limit or the trace budget stopped is counted only on the planes
  its light can still reach. A plane that this light cannot reach keeps its value.
- `followed_crossings_W` sums the recorded crossing bounds. Its `followed_by_reach_W`
  breakdown separates arrivals, tails on the active area and partial crossings.
  The single-plane query lists their sources and paths in `followed_light` where available.
  An entry of kind `TURNED_LIGHT` is light that the element in `surface_id`, beside the beam, turns
  toward the plane. Its power is an upper bound. To read the plane as dark, move that element or the
  beam until the beam clears it.
  An entry of kind `PAST_ACTIVE_AREA` is light that misses the active area of the absorbing plane in
  `surface_id`, where the beam ends, and goes on. To read the plane as dark, enlarge that active area
  or center it on the beam.

The light that passes beside a lens smaller than the beam is traced, not counted here: it arrives
as a beam of its own whose `lineage` has a step ending in `:beside`, with its power and rays but no
Gaussian beam values. Diffraction at the edge of the lens is not modelled. A target on one beam or on
a pair of beams reads the light through the lens. To read the light beside it, name its `path_id`
(`path_id_a` or `path_id_b` for a pair). A `power_W` or `coherent_power_W` target takes both beams.

In `ray_data.json`, find the path with `branch_kind` equal to `BESIDE`. Its `branch_surface_id`
identifies the face it passed beside. In a full recording, match its `parent_path_id` and each pupil
sample's `ray_index` to the parent ray marked `NOT_FOLLOWED`. That end applies to the parent path.
The child continues the sample. The child's `chief.physical` is false at each step because its
axis is only a reference. Skip these points when counting light incident on a surface.
Older recordings can lack the branch and physical flags.

The same beam can contribute bounds on several legs of its path. Their sum can exceed
the launched power even at an absorbing detector. Never add this diagnostic to
`total_power_W` or treat it as a loss. Check conservation in `results power-budget`.
Use `quantity_state` and the reported bounds for the plane. When power is outside model
scope or `power_upper_bound_W` is missing or null, do not infer transmittance. A finite
interval still leaves a range, even when all geometric targets are met.

A run that skipped plane bounds has `untraced_power_W` set to null. The breakdown is
omitted in that case and for older records without enough evidence to separate the parts.

With power ratings, a surface whose exposure has no upper bound carries an
`EXPOSURE_BOUND_WITHHELD` notice whose `cause` names the reason, and its rating target
stays `INDETERMINATE`. `LIGHT_HELD_IN_LENS` means that light left out of the trace meets a
lens face beyond the critical angle or passes a face twice before its next reflection; the
notice gives the lens faces and the angles. Reduce the beam or its angle at that lens to
obtain a bound. `CLOSED_RETURN_NOT_BOUNDED` names the surfaces the light can circulate through.
A solid whose internal folds the engine cannot bound is named there too, with the reason in
`solid_fold_reasons`: for example `SEVERAL_BODY_MEDIA` (a cemented compound prism or a Glan prism),
`CRYSTAL_BODY` or `NOT_ONE_CONVEX_BODY` (an L, U or chevron-shaped body, or two plates in one element).
Solids whose faces stand in a row (a cemented stack, a Wollaston or Rochon prism) keep their bounds; for
tilted planes in such a row, the engine has not yet shown that those bounds hold every internal fold (issue #420).

An element beside a beam can turn part of it onto a rated surface. That surface's exposure lists the light
in `turned_light`, with the surfaces that turn it (`turned_at`) and the most irradiance it can bring there. The
bound is wide, so the rating can stay undecided even where little light arrives. Move the element in
`turned_at` clear of the beam to remove it.

A surface's rating comparison reports each available exposure bound divided by the stated rating as
`utilization_lower_bound` or `utilization_upper_bound`. Check the comparison's status before treating the
ratio as a verdict. If the rating explicitly covers every beam diameter and polarization, record
`"unrestricted_conditions": ["beam_diameter", "polarization"]` with that evidence in `basis`.
Then a surface reached only by light left out of the trace can still be within the rating when the other
conditions apply and its upper exposure bound stays at or below the threshold. Leave unknown conditions
unspecified. Behind a tabulated lens, `unvalidated_surfaces` identifies any missing exposure validation.

## Exit codes

`project run`, `workspace run` and `validate` choose their exit code with
`--status-contract`; the JSON summary of a run names the contract it used as `exit_contract`.
The environment variable `OS_OPTICS_STATUS_CONTRACT` sets the contract for scripts whose
command line you cannot change.

| Contract | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| `requirements` (default) | Calculation completed, every declared target `MET` (or no targets) | A target `UNMET` | A target `INDETERMINATE` or `NOT_APPLICABLE` | Calculation did not complete (`PARTIAL` or `FAILED`) |
| `aggregate` | `PASS`, `WARNING` or `NOT_APPLICABLE` | `FAIL` | `UNKNOWN` | `OUT_OF_MODEL_SCOPE` |
| `execution` | Calculation completed | Partial or failed | | |

If arithmetic fails on one beam line, the Engine can keep the remaining lines and report
`PARTIAL` with `NUMERICAL_FAILURE`. The discarded line’s entire power is `SOURCE_NOT_TRACED`
and may still reach a detector.

A run whose return-light analysis reaches `max_return_analysis_work` in the Project's
`compute_budget` reports `RETURN_ANALYSIS_BUDGET`. The affected bounds stay open. This auxiliary
stop alone leaves execution `COMPLETED`. Raising the limit lets the screen examine more returns.

The probe traces that follow untraced light (ghost reflections of uncoated faces, coating
transmissions, clipped light) use the Project's `max_paths` and `max_trace_steps` when the
Project declares a power rating or a target that reads that light's bound: `power_W`,
`coherent_power_W`, a detector metric, a two-beam irradiance or visibility metric, or
`power_rating_utilization`. Otherwise `compute_budget.max_probe_paths` (default 512) and
`max_probe_steps` (default 2048) cap those limits. When they stop, the run stays `COMPLETED`, a
`MAX_PATHS` notice states the probe budget, and each plane's `value_basis` carries a `BUDGET`
part. `outcome.execution.budgets.exhausted_by_phase.untraced_light` names the Project limit that
the probe budget comes from, `max_paths` or `max_trace_steps`. To follow ghost light further,
raise the probe allowance and any matching run limit, or use `os-optics results ghosts`.

The Project's `compute_budget` also controls source sampling. An input that exceeds a sampling limit is refused.
Use `os-optics capabilities` to see the meaning and preflight cost of each setting. Increase `max_lower_boxes`,
`max_region_boxes` or `max_path_boxes` for tighter bounds on light intercepted before a plane. Increase
`max_deeper_passes` to allow more probe traces when faint light leaves a power rating undecided.
Use `max_scatter_samples` for the rays from each scatter event. If a return screen leaves a bound open,
inspect the work record and the per-solid `max_fold_*` settings or `max_lens_live_rays`. Raising a limit
allows more work without guaranteeing a finite bound. The settings also include sample and integration
budgets for phase ramps, spectral coherence, second harmonics and gradient-index paths.

A valid request that states something outside the traced model is refused with status
`OUT_OF_MODEL_SCOPE`: exit 3 under `requirements` and `aggregate`, 1 under `execution`.
`validate` exits 1 for input that is not a valid request, under every contract.

Every command uses 64 for a usage error, 65 for a Project or catalog that cannot be simulated
as given and 66 when `project verify` finds an inconsistent run directory. Ctrl+C stops a run
with exit 130 and leaves `run_stopped.json` in place of the run; your other files, and a
`project.json` beside the run, are kept. A run never replaces a file it did not write: a file
of yours under a run-file name in `--out-dir` stops it with exit 64 and stays unchanged. This
includes a modulator pattern file (`.npy`) of yours there, also one an earlier run read and
listed: a run whose pattern of that name has other content stops with exit 64.

Exit 70 is an internal error of os-optics: the printed JSON has the code `INTERNAL_ERROR` and
the exception's type, and the traceback goes to standard error. A program that calls os-optics
through the JSON API (`json_api.call_method`) gets the same code and type in the reply instead
of a Python exception. Report it with `os-optics feedback submit --category PROBLEM`.

The read command `results targets` exits 0 when it answers, including an unmet target.
`results freshness` uses 0 for `CURRENT`, 1 for `HISTORICAL` and 2 for `UNDETERMINED`.
Read structured assessments to decide a scientific task's result; command completion
alone is insufficient.

## Compact summaries and worked cases

[os-optics-kit](https://github.com/JunLin615/os-optics-kit) adds compact JSON summaries of saved runs and worked cases with
verified target outcomes:

```bash
python -m pip install os-optics-kit
os-optics-kit summary run
os-optics-kit cases list
```

The summary reads the saved run without repeating the simulation. The
[beam-expander](https://github.com/JunLin615/os-optics-kit/tree/main/cases/beam-expander) and [ideal-lens focus](https://github.com/JunLin615/os-optics-kit/tree/main/cases/ideal-lens-focus) cases
show a catalog design and a catalog-free design with their target outcomes.

## View and share

```bash
os-optics view run
os-optics view run --write-html view.html
os-optics view run --snapshot shots
```

Use `os-optics project evaluate --describe` to compare output costs, or
`os-optics project evaluate --describe untraced_light` for one descriptor.
`description` contains English and Simplified Chinese text. `cost` gives a measured time class,
reference milliseconds, monitored phases and a benchmark command. The reference selection includes
its prerequisites. Your design and machine may take a different amount of time.

To draw the beam trace and its footprints without tracing extended emitters or scattered light, run
`os-optics project evaluate project.json --outputs primary_view --scene-out preview.json`.
The scene reports `beam_scope: PRIMARY_ONLY`. A design lit only by an extended emitter has no beams in
this preview. Select `view` to include sampled rays. Both modes keep the usual export mesh for `--glb-out`.
For a lighter on-screen copy, pass `display=True` to `json_api.optical_scene_glb(scene)`.

The browser viewer includes camera presets, selectable components, beam visibility controls, and English/Chinese labels. It follows the system's light or dark appearance, 3D scene included; add `?theme=light` or `?theme=dark` to the page address to choose one. On the light scene each beam keeps its wavelength's colour, darkened only as far as it needs to stay readable. **Save PNG** and `--snapshot` always draw the run's own figure colours, whichever theme the page shows. Snapshots include orthographic PNG views, `scene_summary.json`, and a legend.

### Inspect a mechanical obstruction

Use [OS Optics Kit's mechanical check](https://github.com/JunLin615/os-optics-kit/blob/main/docs/en/mechanical.md)
with OS Mech and an explicit assembly. Add `--view --allow-export` only when you have permission to export
the geometry and evidence. The ordinary optical run and viewer work independently of both tools.

Open the generated `view.html`. Under **Mechanical check**, select a part or material crossing and choose
**Frame part**. A crossing identifies the obstructing instance and sampled path. Inspect the segment, entry and
exit points in design coordinates and the length inside material, all distances in mm. Toggle **Sampled paths**
and **Material crossings** separately. The crossing highlight stays visible through opaque parts. For a direct,
unambiguous click inside a mesh triangle, **Display mesh pick** provides its index and barycentric weights.
Recheck against the original OS Mech observation and pose for CAD measurements.

The mesh serves only for display. A clear sample applies to the finite paths and designated obstacles at the
tested pose. Unknown results remain unresolved. The overlay leaves optical results and assembly decisions unchanged.

### Save and restore a camera view

Once the page has loaded, run this JavaScript in the viewer to save the current view, switch to the top view and
restore the original one.

```js
const viewer = window.__opensciViewer
const saved = JSON.stringify(viewer.getCameraPose())
viewer.setView("top")
viewer.setCameraPose(JSON.parse(saved))
```

You can pass the saved pose to another viewer when it is ready. The pose includes `projection`, eye `position`,
`target`, `up`, `near`, `far`, `zoom`, the selected `view` and orthographic bounds where applicable.
The viewer refits the `auto_frame` region on resize and when restoring to a different viewport aspect ratio.
A value of `null` keeps the manual camera. The viewer normalizes the camera's up direction for orbit controls.
If the new window dimensions prevent a valid fit, the viewer keeps the last valid camera.
`setCameraPose` draws the restored view immediately and returns `true`. Invalid poses return `false` without changing the view.

## Export tables

```bash
os-optics export arrivals run --format csv --out arrivals.csv
os-optics export rays run --format jsonl --out rays.jsonl
os-optics results columns arrivals
os-optics results metrics --name waist_distance_x_mm
```

Exports include monitors, arrivals, rays, paths, segments, power budgets, superpositions, wavefronts, irradiance, and metric definitions. Use `export --help` for formats and selectors. Wavefront exports use traced optical-path differences; irradiance maps use the paraxial Gaussian superposition model.

## Follow samples from an extended emitter

Use `SampleHistory` to keep evidence from the same trace that produces the readings. This example selects
a monitor named `image` in a Project with an extended emitter. It saves a separate JSON file without asking
for a complete run.

```python
import json
from pathlib import Path
from os_optics.local import EvaluationSession, SampleHistory

policy = SampleHistory(observation_ids=["image"], detail="crossings", representatives=4)
ev = EvaluationSession(sample_history=policy).evaluate(Path("project.json"), outputs="readings")
data = ev.sample_history
if data is not None:
    Path("samples.json").write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
```

Recording is off by default. The policy adds no capabilities to the plan. `sample_history` returns
`None` when disabled or when the evaluation has no completed extended-emitter trace. Keep this data
read-only. Extensions can share the rows. A display preview cannot recover unrecorded histories.

- `detail="summary"` groups crossings by plane, source, spectral line and interaction counts.
  `surface_groups={"fold": ["M1/S1", "M2/S1"]}` also counts interactions with those exact scene surfaces.
  Groups can overlap. Check `unmatched_surface_ids` and `unmatched_observation_ids` before interpreting zero hits.
- `detail="crossings"` adds the origin, launch direction, crossing point and direction in design coordinates,
  ordered physical events, branch and termination. Lengths use mm and powers use W. A counted crossing lies on
  the active area and passes any acceptance cone. `accepted=null` means no cone was specified.
- `detail="events"` also keeps intermediate states and paths that missed the selected monitors.
  `max_crossings` and `max_paths` cap their respective detailed lists. `truncated` flags omitted detail.
  `representatives` separately keeps up to that many counted examples from distinct groups. The counts and
  powers in `summaries` still use every native crossing of the selected planes, independent of the display preview.

Within a source and spectral line, `row_index` locates the monitor's original crossing row.
`crossing_index` starts at zero and includes earlier crossings before a branch split. `previous_row_index`
links to the preceding crossing of this plane. `is_last` means the trace recorded no later crossing of this
plane along the packet or its descendants. These labels include crossings outside the active area.

When at least two selected monitors exist, `crossings` and `events` also link each row to the immediately
preceding crossing on any selected monitor. Look up `preceding_observation_id` and `preceding_row_index`
within the same `source_id` and `spectral_index`. Both values are null on the first crossing. A split
inherits the prefix up to the split point, independently of which branch finishes first. Unselected
monitors are skipped. Check `counted` separately when searching for an accepted entrance crossing.

Count `(source_id, sample_index)` pairs when several wavelengths share launches. Adding all crossings of
a returning ray or summing multiple transparent monitors can exceed the emitted power. Read `sinks` for the sampled
power account. Check `trace_budget_reached`, `lines`, `coverage` and the evaluation's model scope before
drawing conclusions about paths the trace did not follow.

## Further optical analyses

```bash
os-optics project example --kind focus > focus.json
os-optics project run focus.json --out-dir run-focus
os-optics results imaging run-focus --monitor focal_plane
os-optics results imaging run-focus --monitor focal_plane --format text
os-optics results ghosts run-focus --monitor focal_plane
```

`results imaging` gives the point spread function, MTF and encircled energy of every field
at an image plane. `results ghosts` lists the ghost images formed by reflections at lens and
window faces, with a bound on the light of the ghosts not listed. That bound is a worst case: in
a system of many fast faces it can lie far above the light really there. `completeness.proven`
says whether it is proven. Both trace the run's beam sources only, named in `fields` by their `source.source_id`: a sample's emission or another extended
emitter named in `fields` gets a `NOT_APPLICABLE` quantity with reason `FIELD_NOT_A_BEAM_SOURCE`. Both commands default to an
`opensci.analysis_result` JSON document with each quantity's state, interval and convergence
evidence, model validity checks and a completeness statement.

The ghost power bound covers only the selected beam source lines. It excludes extended emitters,
including sample emission. With no beam source, the default request returns `GHOSTS_INVALID` (exit 1).
If explicit field or wavelength selections match no beam line, the document keeps any field diagnostics
and reports `completeness.proven` as `false` and `unenumerated_power_upper_W` as `null`.

Each imaging curve’s JSON `scope` identifies the field. With a system aperture, `field_reference` is
`DESIGN_Z`. Read `field_angle_deg` from +Z for an infinite object or radial `object_height_mm` from Z for a
finite object. Without a system aperture, `SOURCE_AXIS` gives the angle relative to the first beam in the run
(`field_reference_source_id`), which may itself be off axis. Angles are unsigned.

**Optional MTF requirements.** For a Project dictionary, choose one of the three lists below.
Use your own field source, observation plane, wavelength, direction (`tangential` or `sagittal`)
and pairs of frequency in lp/mm and minimum MTF. Omit all three to skip MTF assessment.

```python
from os_optics.local.mtf import mtf_targets

field = dict(source_id="SRC", observation_id="image", wavelength_nm=587.5618,
             direction="tangential")
points = [(10, 0.80), (30, 0.50), (50, 0.20)]
single = mtf_targets("one", **field, points=[(30, 0.40)])
independent = mtf_targets("points", **field, points=points)
sampled = mtf_targets("curve", **field, points=points, curve=True)
project.setdefault("targets", []).extend(sampled)
```

`project run` measures diffraction MTF on the beam-normal plane at the last crossing.
Independent points say nothing between frequencies. Curve mode expands a piecewise linear
minimum into targets at the knots and each segment midpoint, including 0.35 at 40 lp/mm here.
It samples the optics directly, without extrapolation or any claim between samples.
Read `results targets` for each row's `mtf` facts and `mtf_summary` for the smallest signed margin
and missing samples. Any known failure gives `UNMET`. Otherwise a gap gives `INDETERMINATE`.
All samples must pass for `MET`. The run manifest records the samples under `mtf_targets`.
A midpoint links to its two knots via `left_knot_id` and `right_knot_id`.
After changing a knot, regenerate the curve. Inconsistent midpoints remain indeterminate.
Check `mtf_summary.uncovered_intervals` for segments with a missing or undecided sample.

To read the MTF at 50 or 100 cycles/mm, use `results imaging` with `--format text`.
Each quantity with a `values_ref` gets one line with its state and point count. MTF and OTF
lines show the frequency range and `@50` and `@100` values where available. Each polychromatic
OTF sample counts once and appears as `(real,imaginary)`. The command uses exact samples or
linearly interpolates each component between adjacent samples. It skips frequencies outside the
range and gaps with missing values. A geometric MTF marked `OUT_OF_MODEL_SCOPE` and `ESTIMATE`
keeps its reason and guidance on the same line. Use `--format json` for all samples and scalar quantities.

Imaging, ghost and field analyses trace rays of their own, such as the marginal rays of a lens. Where those rays
leave the wavelengths or angles an element's data cover, the numbers they produce are marked
`OUT_OF_MODEL_SCOPE`, with the range and the value met in the quantity's `value_basis`. This can happen even
when the run itself reports no `model_scope_issues`. If the document has `own_ray_scope` with `NOT_CHECKED`,
the check could not be made. Pass the catalog the run used with `--catalog` and repeat the analysis.

If an imaging run is `COMPLETED` but a line is missing, use `--format json` to check two
optional lists in `arrays`. Older documents may lack both lists.

- With `fields` omitted or null, `omitted_fields` gives one `OUTSIDE_ACTIVE_AREA` record
  per requested spectral line left out because the chief ray missed the active area. Use
  `source_id`, `wavelength_nm`, `uv_mm` and `miss_distance_mm` to check the field. Widen
  the plane aperture or name the source in `fields` to retrace it explicitly.
- `unmatched_wavelengths` reports each `wavelengths_nm` entry with no matching line within
  1e-6 nm as `WAVELENGTH_NOT_MATCHED`. For example, 587 nm does not select 587.5618 nm.
  Check `nearest_line_id` and `nearest_wavelength_nm` before resubmitting. Both are null
  if there is no candidate. The analysis never substitutes the nearest line.

A polychromatic request needs an unambiguous match for each requested wavelength on each
selected beam source. If a wavelength is missing, the request fails with `IMAGING_INVALID`
before the engine writes an imaging document.

During an automatic pupil search, if some rays are blocked but others at the launch disc's rim still
reach the image plane, the analysis expands the disc. If the grid still cannot enclose the pupil,
the field reports `PUPIL_UNDERSAMPLED`. Increase `max_launch_radius_beam_radii` or `launch_grid`.
The `rays.launch_rim_arrivals` counts show how many rays within one grid step of the rim arrived
on each final grid. A stated `launch_radius_beam_radii` fixes the disc size. Its rim counts help
identify an image that depends on the chosen boundary.

For a source with several spectral lines, set `"polychromatic": true` in the JSON file passed to
`results imaging` with `--request`. For example, a source with lines at 587.5618 and 600 nm can use

```json
{"polychromatic": true, "wavelengths_nm": [587.5618, 600], "spectral_weights": [2, 1], "frequencies_cyc_per_mm": [0, 25, 50, 100]}
```

Omit `spectral_weights` to use the source's relative powers. The `SRC#poly.mtf_tangential` and
`SRC#poly.mtf_sagittal` curves for source `SRC` combine complex optical transfer functions on the
first selected source line's image plane. Each line is normalized at zero frequency. This retains
lateral colour and excludes pixel response. Inspect the quantity's state and convergence before
using its array. The `SRC#poly.sampling` entries retain the launch grids and their curves, with
per-frequency differences in `SRC#poly.absolute_difference` when both grids are valid. A null
sample lies above the shared Nyquist frequency. The individual lines keep their own image planes
and their original normalization.

To get the point spread function of the lines together, add `"polychromatic_psf": true`. `SRC#poly.psf` holds the map
(`map_per_um2`) and its axis (`axis_um`), measured from the same reference point as the curves, so lateral colour is visible in it.
`SRC#poly.encircled_radius_50` and `SRC#poly.encircled_radius_80` give its encircled energy.

By default the MTF and the point spread function lie on a plane across the light. For the image on a detector that the light meets
at an angle, add `"image_plane": "OBSERVATION"`. Frequencies and lengths are then those on the detector, for single lines and for
the combination. `rays.plane` gives the angle of incidence and the image's axes in the detector's own axes.
This also works behind mirrors and for the beams of a run, which [sensor imaging](sensor-imaging.md) does not cover.

For a field scan that needs only the MTF at a few frequencies, add `"mtf_only": true`, for example
`{"mtf_only": true, "frequencies_cyc_per_mm": [10, 30, 50]}`. The option requires `"diffraction": true` and refuses `include_psf_map` or `polychromatic_psf` set to true.
It works with single lines and with `"polychromatic": true`. The Strehl ratio and encircled-energy radii
are `NOT_COMPUTED`.

For each field and spectral line with a smooth pupil on every sampling grid, the analysis computes the MTF
directly from pairs of pupil points. It skips the point spread function map, so the map's Nyquist limit
and window size do not restrict these frequencies. If any grid lacks a smooth pupil, the analysis builds
an internal map for the MTF alone. In that case samples above Nyquist remain `null`, and the field can
still report `PUPIL_UNDERSAMPLED`.

To weigh each line by the light that also passes the system, add `"spectral_normalization": "TRANSMITTED_FLUX"`.
The weights are then incident power per unit area. Each is multiplied by the line's transmitted DC, which includes the
coatings, interfaces and bulk absorption along every ray. `SRC#poly.sampling` lists `transmitted_dc_mm2` and
`effective_weight` for each line. A blocked line counts as zero and leaves the others. Every glass on the
way needs a stated bulk loss. Otherwise the combined curves are withheld with `BULK_LOSS_NOT_ESTABLISHED`.
The default `PER_LINE_DC` uses the spectral weights alone.

Both polychromatic and single-line analyses use the wavefront of the configured source. A finite object distance in a geometric
aperture calculation does not establish a point-source wavefront for this analysis.
A coating response outside its range (`COATING_OUT_OF_RANGE`) or an unresolved pupil route
(`PUPIL_UNRESOLVED`) on the final grid withholds the affected line's geometric MTF and diffraction
results, including its PSF and MTF. Any polychromatic curve using that line is also unavailable.
Check `SRC#0.rays.transfer_issues` for the affected grids and coating surfaces on line 0, and
`SRC#poly.sampling` for the combined calculation. If a run has model checks for a withheld
transfer quantity, `SRC#0.rays.transfer_validity` records its ID and the checks on that line.
A failure confined to the coarse grid leaves
the fine result available with `converged: false`.

To compare the brightest pixel and integrated sensor power under different coating and
sensor responses, use the [sampled ghost measurement](ghost-radiometry.md).

If tilt or decenter produces `GAUSSIAN_TWISTED_ASTIGMATISM`, the Gaussian model cannot propagate the
two axes independently. The issue names the surface, the path (`numerical_context.path_id`) and the
failed alignment (`numerical_context.failed_alignment`). A later aperture can report the same code
when every pupil sample is lost. Its `location` identifies the power measurement that failed,
`numerical_context.failed_alignment_surface_id` identifies the original surface even after a split,
and `power_upper_bound_W` bounds the transmitted power. Follow `suggested_action` for geometric data.
On a run saved with `--out-dir` and full ray data, use `results rays` with `--path` set to the issue's
`path_id` to inspect that path at monitor crossings. For a field spot, use `results imaging` at the
image plane and check the state of `geometric_spot_rms_radius`. The field's `rays` entry in `arrays`
can name a different path after a split. A ray spot cannot recover the Gaussian beam width or settle an
intensity-balance requirement.

For a grating, `results grating-orders` gives the traced order directions. For a crystal, spatial light
modulator or transmission map, inspect the projected rays with `results rays`. In a gradient-index rod
with coupled axes there is no alternative Gaussian calculation. The chief and pupil rays remain
available at recorded monitor crossings.

For rays from a finite point object, add `"point_pupil_sine": 0.4` to a `GAUSSIAN_BEAM` source model.
Use the object NA divided by the object medium index, strictly between zero and one. This samples a cone
from the source origin around its local +Z, including the rim. The Gaussian waist settings stay in the Project
but do not set the cone or give a valid Gaussian state. Read `results rays` for the arriving rays. Their
`launch_offset_x` and `launch_offset_y` are transverse direction cosines divided by the declared sine.
The rings sample equal areas in those coordinates at each ring’s outer edge. Increase the ring and azimuth
counts to check clipping. Imaging retraces the full cone by default. For a smaller cone,
`launch_radius_beam_radii` gives the fraction of its sine radius, capped at one.

```bash
os-optics results geometric-psf run-focus --monitor focal_plane --source-id SRC \
  --wavelength-nm 780 --shape 400 600 --pixel-pitch-mm 0.015 --launch-grid 128 \
  --weighting uniform --out point.npz
```

`results geometric-psf` retraces an infinity-object point through the direct transmissive route.
The source's local axes define the field angles, and the selected wavelength must be one of its
configured lines. The clear entrance bounds the pupil by default. Use
`--launch-radius-beam-radii` to declare a different incident pupil. `--weighting transmitted`
uses the modeled per-ray optical throughput and requires that throughput to be defined.
`--weighting uniform` weights the geometrically arriving samples equally.

The archive contains `uv_mm`, `weights` and `pixels` as float64 arrays. `metadata_json` records
the run identity, the uncropped support, chief position and the launched, lost, inside and outside
weights. Pixels are integrated linear weights. Changing the output window preserves the ray
samples and their weights. For extended scenes and sampling details, see
[Full-pupil geometric image formation](../engine/GEOMETRIC_IMAGE.md).

For contrast measurements on extended scenes, check [subpixel sampling error](../engine/GEOMETRIC_IMAGE.md#contrast-at-subpixel-offsets).
In a synthetic alternating-column target, dense rendering at a 9/16-pixel chief offset reduced
modulation from 1 to 0.875 while conserving weight. A checkerboard with that offset on both
axes gave 0.765625. The benchmark shows how to obtain a direct-deposition reference at the
same detector pitch.

For a uniform object cone, [direct radiometry](radiometry.md) traces the full transmitted pupil
at fixed image radii and independently checks finite annuli from the object side.
For the MTF, relative illumination and distortion of a lens with tilted or decentred elements, use
[sensor imaging](sensor-imaging.md). To repeat `results imaging` at several focus positions, use
[through-focus imaging](through-focus.md). To match an infrared lens to a cooled detector, use [cold stop](cold-stop.md).

| Command | Analysis |
| --- | --- |
| `results focal-field --request FILE [RUN --monitor ID]` | Vector focal field of an ideal aplanatic objective at any numerical aperture; with a run, lit by the beams at that plane |
| `results modulator RUN --device ID [--request FILE]` | Light a spatial light modulator of the run returns from its pixels: the focal plane of an ideal lens, directions, diffraction orders, the power through an observation plane's active area, or the reflected field on the device ([reference](../engine/RESULTS_AND_EXPORT.md#modulator-field)) |
| `results field RUN --monitor ID` | Coherent field of a sampled-field or speckle source: irradiance, power and speckle contrast |
| `project cavity PROJECT --components M1 M2 --wavelength-nm NM` | Stability, eigenmode and resonances of a linear cavity in a Project, and the build-up of light injected through a mirror, also where one stop or absorbing plane cuts the source's beam before it (behind a lens, or tilted, the injected power is a bound) |
| `project thermal PROJECT --request FILE` | Focal distances, defocus and requirements at stated temperatures, with expansion of the elements and the mount ([guide](thermal.md)) |
| `results configurations RUN` | The configurations of a Project with `configurations`, side by side; each runs into `RUN/configurations/ID` |
| `results readings RUN --readings FILE` | Named quantities of a run read without a requirement (a metric and a target's selectors, no comparison): value, unit, state and value basis of each; `project evaluate --readings FILE` reads them in an evaluation |

`os-optics schema focal-field-request` prints the request schema. An analysis exits 0 when it
completes, 2 when a quantity lies outside its model's validity (the reason is in the JSON)
and 1 when the request is refused.

From Python:

```python
from pathlib import Path
from os_optics.results import load_run

results = load_run("run")
print(results.describe())
print(results.power_budget())
Path("arrivals.csv").write_bytes(results.export("arrivals", "csv"))
```

## Analysis work limits

Imaging, through-focus imaging, sensor imaging, ghost paths, pupil field, focal field and sampled source field accept an optional
`work_limits` object. Supply positive integers to change individual limits for that request. For example, to trace one 300-wide launch
grid in an imaging request, use `{"launch_grid":300,"convergence":false,"work_limits":{"launch_grid":300}}`. A higher limit alone
does not request more rays. Each disc has 90,000 candidate sites, plus 360,000 on a doubled grid if convergence is enabled.
Through-focus requests put these options inside `imaging` and set `work_limits.focus_offsets_mm` at the top level for the number of positions.

Use `os-optics schema imaging-request` or the corresponding request schema to see the default counts and `preflight_cost`.
The JSON API lists these by request in `capabilities()["analysis_work_limits"]`. Costs describe individual operations.
They exclude other buffers, repeated passes and interpreter overhead. Check memory and sampling before increasing limits.

- Pupil field checks `fft_size` per axis including automatic padding. A 4098 × 16 complex128 plane alone takes 1,049,088 bytes.
  `output_points` bounds the returned rectangle. Source field has separate `padding`, `map_points` and `field_points` limits.
- Focal field checks the requested map width (`samples`) and input sampling (`grid_cells`, `quadrature_nodes`). Automatic increases
  and refinement may use more sites. Imaging PSF refinement stops at `work_limits.psf_samples`, which must be even.
- Modulator field requests accept `work_limits` for output grids, diffraction tables, normalization and polarization bounds.
  For a 2050 × 3 direction map, specify `output.samples` as `[2050, 3]` and `work_limits.samples` as `2050`.
  `work_limits.roi_beam_radii` accepts a real number of at least 1.5.
- Cavity requests accept top-level `work_limits` for mode order, detuning scans and refinement. For example, set
  `work_limits.scan_points` and `injection.scan.points` to 4003. See `capabilities()["analysis_work_limits"]["cavity-work-limits"]`
  for defaults and costs. Lower refinement budgets can widen bounds.
- Raising `work_limits.max_bounce_order` permits a larger ghost order. Branch counts can grow exponentially with order.
  The path and step budgets still apply, as do all physical validity checks.

For `results irradiance` use `--max-samples` to set the per-axis ceiling for stated and automatic grids (default 1001).
The same option applies to irradiance exports and detector reads of a run. For example, `--samples 257 --max-samples 300`
selects a 257 × 257 grid. In Python and JSON queries use `"work_limits":{"samples":300}`.
For `results geometric-psf` use `--max-launch-grid` (default 512), or supply `work_limits={"launch_grid": 600}`
in Python. Radiometry requests accept a `work_limits` object whose keys depend on the integration method.
See `os-optics schema reverse-radiometry-work-limits` or `os-optics schema forward-radiometry-work-limits`.

[Cold-stop analysis](cold-stop.md) also supports request limits. Inside a detector model, including a nested one,
`"work_limits": {"pixel_count": 8192}` permits up to 8192 pixels per axis for explicit or fitted arrays.
Set `qe_rows` in the same object for a longer quantum efficiency table. Both default to 4096.

## Units and conventions

The API uses millimetres for length, nanometres for vacuum wavelength, degrees for angles, and watts for power. Gaussian beam size `w` is the **1/e² intensity radius**. Coordinates are right-handed; a transmissive element's local `+z` is its optical axis, while a reflector's local `+z` is the coated-face outward normal. Export column names and metric descriptors identify the relevant units.

Next: [Continue from design to hardware](hardware.md).
