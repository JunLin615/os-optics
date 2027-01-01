# os-optics — development notes

Repository-only notes for working on the package source. The package's reference documentation is
`docs/engine/README.md` (also the PyPI long description) and the package's own docstrings / `--help`; the sdist ships
`src/os_optics`, `docs/engine/README.md`, `LICENSE` and `pyproject.toml`.

## Engineering documents (repository only)

* [Engine architecture](ENGINE_ARCHITECTURE.md) covers the layers, public contracts and dependency decisions.
  Its [evaluation state section](ENGINE_ARCHITECTURE.md#7-statefulness) describes reuse across calls.
  The [plan tests](../../tests/test_evaluation_plan.py) check which computations run and the
  [session tests](../../tests/test_local_evaluation_session.py) check what carries over between Projects.
* [Physics scope](PHYSICS_SCOPE.md) covers equations, assumptions, failure modes and independent references.
  Section P9 lists the metrics a run does not evaluate, generated from the scope registry.
  See [known limitations](KNOWN_LIMITATIONS.md) for model validity ranges and
  [numerical conventions](NUMERICAL_CONVENTIONS.md) for units, frames, tolerances and their rationale, determinism and hashing.
* [Project composition](COMPOSITION.md), [native components](NATIVE_COMPONENTS.md) and
  [prescription import](PRESCRIPTION_IMPORT.md) describe how designs enter the engine;
  [prescription export](PRESCRIPTION_EXPORT.md) describes how a coaxial Project leaves it as a sequential file.
* [Results and export](RESULTS_AND_EXPORT.md) defines observable quantities. [Geometric imaging](GEOMETRIC_IMAGE.md),
  [linear optical networks](LINEAR_OPTICAL_NETWORK.md) and [interoperability](INTEROP.md) cover specialized outputs.
* [Finite lens rims](FINITE_RIMS.md) defines the boundary between a surface and its surrounding glass.
  [Direct radiometry](RADIOMETRY.md) describes the accepted pupil, angular domain and two directions of integration.
  [Sensor imaging](SENSOR_IMAGING.md) covers transfer, illumination and distortion of a lens with tilted or decentred elements.
  [A design at stated temperatures](THERMAL.md) covers thermal expansion, focus shift and requirements over temperature.
  [Exit pupil and cold stop](COLD_STOP.md) defines the match with a cooled infrared detector.
  [Through-focus imaging](THROUGH_FOCUS.md) repeats the imaging analysis at several positions of the image plane.

Every low-level example request is an [executable fixture](../../tests/fixtures/requests), built by
[the fixture scenes](../../tests/fixture_scenes.py).

## Tracing decisions and their tests

Start from the observable result. The examples below use the environment in [Contributing](../../CONTRIBUTING.md#run-the-checks-locally).

| Question | Follow in the implementation | Focused pytest target |
| --- | --- | --- |
| Why does a grating order have only an upper bound on its power? | Follow `response_shares → GratingShares.of → GratingInteractions.record_orders` in the [grating interaction](../../src/os_optics/optics/rays/interactions/grating.py). | [test_diffraction_grating.py](../../tests/test_diffraction_grating.py) · `test_missing_efficiency_books_the_parent_once_and_never_reads_zero_or_an_equal_split` |
| Why does a refracting surface produce an extra path in a ghost trace? | [GhostTracer._do_refract](../../src/os_optics/results/ghost_trace.py) selects the ghost faces. Its call to the base tracer reaches [Interfaces.refract](../../src/os_optics/optics/rays/interactions/interfaces.py). | [test_ghosts.py](../../tests/test_ghosts.py) · `test_an_uncoated_plate_gives_the_fresnel_double_reflection` |
| What fixes the order of observations at a crossing? | [observation_crossing](../../src/os_optics/optics/rays/decisions.py) orders the planes by kind and ID. [Observations.observation_event](../../src/os_optics/optics/rays/observations.py) samples the beam at those planes. | [test_tracer_decisions.py](../../tests/test_tracer_decisions.py) · `test_planes_of_one_crossing_are_ordered_by_kind_and_id_not_by_declaration` |

For example, run `uv run --no-sync pytest tests/test_ghosts.py::test_an_uncoated_plate_gives_the_fresnel_double_reflection`.
Changes to shared segment handling also reach [`SampleTracer`](../../src/os_optics/optics/rays/sampled.py) through
overrides such as `_segment`. For broader verification, the [trace fixture checks](../../tests/test_trace_regression_fixtures.py)
identify the decisions the stored scenes cover. The [snapshot tests](../../tests/test_fixtures_cli_freeze.py) compare a fresh
run with the stored result. For numerical regressions, run `tests/test_runtime_identical_arithmetic.py` and
`tests/test_json_api_scenarios.py` on the supported Python versions.

## Working on the source

```bash
uv sync --locked --extra test            # native CPython 3.11+
uv pip install --require-hashes -r scripts/build-requirements.txt   # the install tests build the wheel
uv run --no-sync pytest                  # native tests (golden physics, robustness, layout, control, determinism, hygiene)
python tests/generate_fixtures.py        # regenerate fixtures / snapshots
python benchmarks/bench_validation.py    # standard local-validation benchmark
python benchmarks/bench_scale.py core-625 --ray-data summary --out-dir run   # large-run time, memory and file sizes
uv run --no-sync pytest tests/test_json_api_contracts.py tests/test_json_api_scenarios.py
pytest -m install                        # build the wheel, install into a clean venv, run the local design workflow
```

The pytest commands above run whole suites. [Choose the checks](../../CONTRIBUTING.md#choose-the-checks) a change
needs from what it touches; the whole native suite is for an input most of the suite shares.

The editable install of `uv sync` (or `pip install -e .`) runs the checkout itself; ordinary work never edits the version
in `src/os_optics/_version.py`. When another environment or package needs this source as a wheel, build one from a commit
or from the checkout:

```bash
python scripts/dev_wheel.py --out DIR --revision origin/main   # any commit this clone has
python scripts/dev_wheel.py --out DIR --working-tree           # the checkout with its local edits
```

The version is generated (`X.Y.Z+git.1a2b3c4`, with `.d<tree>` for local edits) or given whole with `--version`, in a
staged copy of the sources. `DIR/os-optics.build.json` records the commit, the edited files, the wheel's SHA-256 and its
Engine build id. That id covers the version, so it differs between a development wheel and an editable install of the
same commit. The schema, model and numerical-config versions and the Project, input and result hashes stay the commit's.
The command needs pip or uv and no pinned build tool.

LAPACK can change the last bits of the control optimizer's result across hosts. The
[fixture generator](../../tests/generate_fixtures.py) keeps the stored snapshot byte for byte when only
`control` varies within the [cross-runtime tolerance](../../src/os_optics/compare.py). Its quantized
`manifest.result_hash` may move at a rounding boundary. A difference elsewhere or a control change beyond
tolerance records the complete fresh result. The [regression tests](../../tests/test_fixtures_cli_freeze.py)
exercise both paths with one-bit changes.

## Evaluation benchmark comparisons

When a PR changes something evaluation time can depend on, such as a module `benchmarks/bench_evaluation.py` imports,
the benchmarks, the dependencies or an input most results pass through, a comparison can show whether it did. On request
(`gh workflow run ci.yml --ref my-branch -f suite=evaluation`) CI compares the head of that branch with its first parent.
On a branch of several commits that covers the last commit only; use the local comparison below for the whole branch.
Open the run's **Summary** and find **Engine evaluation comparison**.
The table shows the two commit SHAs, each pair's base and candidate elapsed times, percentage change and phase deltas.
A regression or an invalid comparison fails that job and with it `CI result`. The result is advisory.

CI checks that each wheel installs under its own lock. For timings it tries the selected commit's lock for both wheels,
then the base lock if needed. This also supports a PR that drops a package still required by the base wheel. The
summary identifies the shared lock and distinguishes a wheel installation failure, incomparable dependency
environments when neither lock works for both wheels, and a measured performance regression.
Use the shared lock named in the CI summary to reproduce a comparison for a PR with changed dependencies.

To reproduce a comparison locally, run the harness from the PR checkout. Build the Engine at the PR commit and at its merge base with
`main`. Install both wheels into separate virtual environments using the same interpreter and the PR's locked
dependencies. For example, with a CPython 3.14 executable on PATH:

```bash
git fetch origin main
head_sha=$(git rev-parse HEAD)
base_sha=$(git merge-base "$head_sha" origin/main)
bench_work=$(mktemp -d)
bench_python=$(command -v python3.14)
for side in base head; do
    sha=$base_sha
    if [ "$side" = head ]; then sha=$head_sha; fi
    mkdir "$bench_work/$side-src"
    git archive "$sha" | tar -xf - -C "$bench_work/$side-src"
    uv build --wheel "$bench_work/$side-src" --out-dir "$bench_work/$side-wheel"
    UV_PROJECT_ENVIRONMENT="$bench_work/$side" uv sync --locked --no-install-project --python "$bench_python"
    uv pip install --python "$bench_work/$side/bin/python" --no-deps "$bench_work/$side-wheel/"*.whl
    uv pip check --python "$bench_work/$side/bin/python"
done
"$bench_work/head/bin/python" benchmarks/bench_evaluation.py \
    --compare "$bench_work/base/bin/python" --json "$bench_work/comparison.json"
```

Use `--fixtures branching --repeats 3` for a smaller check. Each of the three pairs starts two fresh processes, one at
a time, in base/head, head/base, then base/head order. The workers time the same scripts and fixtures with fixed
numerical-library thread settings. The command exits 1 when a fixture's `complete`, `readings` or `write_run_files` median ratio is
strictly above 1.10 in at least two pairs. Exit 2 means the comparison is invalid, for example because an environment
or an effective evaluation budget differs or a worker failed. `run_optical_project` and per-phase timings are
diagnostic. Phase times include nested phases and the report identifies which phases were entered by each build.

The `write_run_files` row times the same operation as “write run files” in the ordinary report. It prepares one
run outside the clock, writes to a fresh directory for each sample and excludes directory cleanup.
On Linux with CPython 3.14 at `2538b17`, five writes per fixture gave the following medians in milliseconds.
Each column was timed separately. The last three columns are included in commit.

| Fixture | Total | Open and protect destination | Stage and hash | Commit | Keep previous manifest | Move files | Find stale temporary files |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| branching | 26.642 | 0.453 | 25.513 | 0.310 | 0.061 | 0.071 | 0.047 |
| emitter | 32.022 | 0.461 | 31.063 | 0.317 | 0.060 | 0.073 | 0.048 |

Opening checks links and protects existing user files. Staging serializes each artifact and records its digest.
The manifest checks preserve recovery evidence if an earlier commit was interrupted. Moves put the new manifest
last. Cleanup only removes temporary files at recognized run names. These measurements describe the current
cost on empty destinations. Compare matched builds to measure a change.

In comparison JSON, `pairs` contains the worker metadata, raw samples, phase samples and execution records.
`rows` carries the gate status, per-pair medians, ratios and phase deltas. `fixture_sha256` identifies the common input
and `errors` explains incomplete or incomparable runs.

### Stop latency

`--exercise-stops` adds a `stops` section to the report. The benchmark uses complete local JSON API calls and
serializes run files in memory. The stop probes use branching, emitter and the off-axis double Gauss fixture to cover
all registered phases, including `return_analysis`, `write` and `reply`.

- `phase_started` means the cancel request was issued after phase entry and waits for a real checkpoint or the next
  phase entry. `phase_entry` means it was issued before the normal entry check of a phase with no work checkpoint.
- `request` gives the requested phase, occurrence and nesting. `stop` identifies where the Engine received the request,
  and `received_at` gives the kind of check. `latency_ms` measures through the API return of caller `RUN_STOPPED`.
- Missing coverage or an unsuccessful stop is reported as an error and the benchmark exits 1. Latency is descriptive.

### Full reports

No workflow measures `main` on a schedule; a PR gets the paired comparison described above. To record a full report
of a checkout, run the whole suite with the stop exercises; the file name records the measured commit:

```bash
uv run --no-sync python benchmarks/bench_evaluation.py --analyses --exercise-stops \
    --json "evaluation-benchmark-$(git rev-parse HEAD).json"
```

### Batch readings and scaling

The [batch benchmark](../../benchmarks/bench_evaluation_batch.py) compares one
[`ParametricSession.evaluate_batch`](../../src/os_optics/local/parametric.py) call with a loop of
`ParametricSession.evaluate` calls on the same inputs. Both evaluate `readings` sequentially in one process.
The batch can group equal prescriptions and return results in input order. To repeat the measurement in the
checkout's environment, run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python benchmarks/bench_evaluation_batch.py --sizes 6 24 96 192 384 --repeats 5 \
    --json evaluation-batches.json --markdown evaluation-batches.md
```

One untimed evaluation warms up the process. Each timed method gets a fresh session. Wall time includes
the first lowering and retaining the whole result list, plus grouping for the batch. Session construction,
input generation and result checks are outside the timer. Alternate passes reverse both the order of methods
and the order of cases. Every pair must agree exactly on each Engine input hash and serialized result. The
[tests](../../tests/test_bench_evaluation.py) cover the reported distributions and rejection of missing,
reordered, changed or incomplete results. The JSON also records process CPU seconds and candidate counts
by path (`lowered`, `reposed`, `identical`).

The [original sets](../../benchmarks/evaluation/candidates.json) move the lens, change one radius or repeat a
single design. The mixed sweep interleaves three first-surface radii (26.58, 27.08 and 27.58 mm) at each of
2, 8, 32, 64 or 128 lens positions spaced evenly from −0.5 to +0.5 mm around nominal. The
[double Gauss](../../benchmarks/evaluation/double_gauss/project.json) has six glass elements in one lens
component, an on-axis source and one image plane. The [larger design](../../benchmarks/evaluation/double_gauss_field/project.json)
adds a second source at 5°. This changes the component count from two to three.

#### Measured range

The [raw samples](../../benchmarks/evaluation/batch-samples.json) use Engine sources at
[9181791](https://github.com/JunLin615/os-optics/commit/9181791265a484fb2d1750298a0a4a0c1796a764)
on Windows 11, CPython 3.14.8 and a Core i9-13900HX. The six thread settings above were set to one.
Other jobs shared the host. The table gives medians over five pairs, with the minimum and maximum in
brackets. Throughput uses elapsed time. Each ratio divides batch wall time by serial wall time in the
same pass. Its median can differ from the ratio of the two medians.

| Set | Sources | Candidates | Batch ms/candidate | Batch candidates/s | Serial ms/candidate | CPU ms/candidate, batch / serial | Batch/serial |
|---|---:|---:|---:|---:|---:|---:|---:|
| pose | 1 | 11 | 36.49 [30.93–41.06] | 27.40 | 36.67 | 35.51 / 36.93 | 0.917 [0.841–1.168] |
| prescription | 1 | 11 | 44.39 [41.28–48.90] | 22.53 | 44.97 | 44.03 / 44.03 | 1.013 [0.887–1.168] |
| identical | 1 | 11 | 7.10 [6.43–8.50] | 140.86 | 7.87 | 7.10 / 7.10 | 0.982 [0.732–1.106] |
| mixed | 1 | 6 | 39.09 [32.97–46.24] | 25.58 | 37.82 | 39.06 / 39.06 | 0.935 [0.849–1.136] |
| mixed | 2 | 6 | 62.45 [53.73–73.63] | 16.01 | 59.09 | 62.50 / 57.29 | 1.008 [0.884–1.095] |
| mixed | 1 | 24 | 33.35 [27.48–39.51] | 29.99 | 36.22 | 33.20 / 36.46 | 0.890 [0.730–1.095] |
| mixed | 2 | 24 | 54.93 [50.54–68.89] | 18.21 | 61.76 | 54.69 / 61.85 | 0.898 [0.829–1.061] |
| mixed | 1 | 96 | 31.94 [28.66–36.41] | 31.31 | 35.79 | 31.90 / 35.48 | 0.955 [0.801–1.002] |
| mixed | 2 | 96 | 55.86 [51.45–64.59] | 17.90 | 59.20 | 55.50 / 58.76 | 0.951 [0.844–1.063] |
| mixed | 1 | 192 | 30.88 [30.10–34.87] | 32.39 | 33.58 | 30.76 / 33.28 | 0.898 [0.868–0.976] |
| mixed | 2 | 192 | 57.00 [55.71–63.35] | 17.54 | 56.37 | 56.64 / 56.07 | 1.008 [0.947–1.037] |
| mixed | 1 | 384 | 30.50 [29.71–34.26] | 32.79 | 34.39 | 30.35 / 34.10 | 0.893 [0.843–0.955] |
| mixed | 2 | 384 | 54.93 [52.14–56.93] | 18.21 | 57.81 | 54.69 / 57.29 | 0.945 [0.903–0.985] |

**Design size.** Adding the second source multiplied the median batch wall time per candidate by
1.60–1.85 and median process CPU time by 1.60–1.84 across the five mixed sizes. The cost for one source
already underestimates the work at six candidates. The lens and the number of image planes stayed fixed.

**Candidate count.** With one source, the median batch cost fell from 39.09 ms per candidate at six
candidates to 30.50 ms at 384. With two sources, it fell from 62.45 ms to 54.93 ms at 24, then stayed
between 54.92 and 57.01 ms. At 384 candidates, the batch used three full lowerings and 381 pose updates.
The serial loop used 384 full lowerings. The batch still evaluated every candidate and kept every result
in memory. These measurements cover sequential readings up to 384 candidates. They leave larger batches,
other prescriptions, complete evaluations and parallel workers unmeasured.

**Timing uncertainty.** The 14,370 timed evaluations took 647.1 elapsed seconds and 642.0 process CPU
seconds. At 192 candidates the two-source paired ratios ranged from 0.947 to 1.037. At 384 all five
pairs favoured the batch for each source count. Five pairs on a shared host do not establish a general
break-even size.

## Working on the ray tracer

A request enters `Tracer.run → _drain → _trace → _interact`. The kernel decides when to advance a packet, call an
observer, reserve a child path or close its power account. Each physical component receives the inputs and operations
it uses. A sampled trace can replace its active recorder or scheduler while using the same components.

| Change | Implementation | Regression tests |
| --- | --- | --- |
| Packet state, branch copies and reported fields | [packet.py](../../src/os_optics/optics/rays/packet.py), [records.py](../../src/os_optics/optics/rays/records.py) | [Ray paths](../../tests/test_ray_paths.py) |
| Queue order, budgets and power flows | [tracer.py](../../src/os_optics/optics/rays/tracer.py), [scheduler.py](../../src/os_optics/optics/rays/scheduler.py), [public power budget](../../src/os_optics/validation/power.py) | [Trace regression fixtures](../../tests/test_trace_regression_fixtures.py) |
| Choosing each step's next surface: batched plane and sphere tables, sag surfaces left out when a lower bound puts them beyond every ray's nearest surface (`Tracer._cull_far_surfaces`) | [tracer.py](../../src/os_optics/optics/rays/tracer.py) (`_trace`, `_other_times`), [geometry.py](../../src/os_optics/optics/surfaces/geometry.py) (`sag_entry_times`) | [Sag culling](../../tests/test_tracer_sag_culling.py), [leg-end pre-filter](../../tests/test_leg_end_prefilter.py) |
| Plane candidates use the same point construction, origin subtraction and ordered projections as a single intersection. Distributing a dot product over these terms can change aperture membership by a rounding step. Plane supports with a polygonal boundary share an even–odd and edge-distance test by vertex count. Rectangles and polygons with one rectangular opening retain strict open intervals for the latest edge tolerance. Other perforated supports keep the per-plane test. | [PlaneBatch](../../src/os_optics/optics/surfaces/geometry.py), [rectangular hole intervals](../../src/os_optics/optics/apertures.py) | [Per-plane and batched times](../../tests/test_plane_batch_holes.py), [polygon stacks](../../tests/test_plane_batch_polygons.py), [hole rims](../../tests/test_aperture_contours.py) |
| Straight legs and GRIN transport | [straight.py](../../src/os_optics/optics/rays/propagation/straight.py), [grin.py](../../src/os_optics/optics/rays/propagation/grin.py) | [Straight intersections](../../tests/test_straight_leg_intersections.py), [GRIN end faces](../../tests/test_gradient_index_axial_faces.py) |
| Footprint bounds, clear apertures and central obstructions | [bounds.py](../../src/os_optics/optics/rays/footprint/bounds.py), [clipping.py](../../src/os_optics/optics/rays/footprint/clipping.py), [obstruction.py](../../src/os_optics/optics/rays/footprint/obstruction.py), [pupil_cells.py](../../src/os_optics/optics/rays/footprint/pupil_cells.py) | [Batch share bounds](../../tests/test_tracer_batch_shares.py), [central obstruction](../../tests/test_central_obstruction.py), [geometric power](../../tests/test_geometric_power_basis.py) |
| Light beside a lens inside the beam | [beside.py](../../src/os_optics/optics/rays/footprint/beside.py) | [Light beside a lens](../../tests/test_light_beside_lens.py) |
| Virtual observations and partial crossings | [observations.py](../../src/os_optics/optics/rays/observations.py) | [Colocated observations](../../tests/test_colocated_observations.py), [partial crossings](../../tests/test_partial_plane_crossings.py) |
| Light a surface beside the chief ray turns out of a beam: its record (`FootprintBounds.turn_aside`) and the planes it may reach | [bounds.py](../../src/os_optics/optics/rays/footprint/bounds.py), [turned_light.py](../../src/os_optics/validation/turned_light.py) | [Turned light](../../tests/test_turned_light.py) |
| Light that passes beside the active area of the absorbing plane a beam ends on: its record (`FootprintBounds.passed_beside`) and the planes it may reach | [bounds.py](../../src/os_optics/optics/rays/footprint/bounds.py), [turned_light.py](../../src/os_optics/validation/turned_light.py) | [Past an active area](../../tests/test_past_active_area.py) |
| Light a budget stopped (the interaction limit, the trace budget): its record (`Tracer._stopped`) and the planes it may reach | [tracer.py](../../src/os_optics/optics/rays/tracer.py), [stopped_light.py](../../src/os_optics/validation/stopped_light.py) | [Stopped light](../../tests/test_stopped_light_reach.py) |
| Refraction, mirrors, splitters and thin optics | [interfaces.py](../../src/os_optics/optics/rays/interactions/interfaces.py), [thin_elements.py](../../src/os_optics/optics/rays/interactions/thin_elements.py) | [Coatings](../../tests/test_coating_use.py), [tabulated thin lenses](../../tests/test_tabulated_thin_lens.py) |
| Attenuation, complex transmission and diffraction | [transmission.py](../../src/os_optics/optics/rays/interactions/transmission.py), [grating.py](../../src/os_optics/optics/rays/interactions/grating.py) | [Transmission maps](../../tests/test_complex_transmission_sample.py), [gratings](../../tests/test_diffraction_grating.py) |
| LCOS and DMD beams, branching and power bounds | [modulator interaction](../../src/os_optics/optics/rays/interactions/modulator.py), [pixel and pattern arithmetic](../../src/os_optics/optics/modulator.py) | [Modulator ray traces](../../tests/test_modulator_trace.py) |
| Crystal faces and nonlinear conversion | [crystal.py](../../src/os_optics/optics/rays/interactions/crystal.py), [face solution](../../src/os_optics/optics/polarization/crystal_interface.py), [second_harmonic.py](../../src/os_optics/optics/rays/interactions/second_harmonic.py) | [Birefringent crystals](../../tests/test_birefringent_crystals.py), [crystal faces and polarizing prisms](../../tests/test_crystal_interface.py), [second harmonics](../../tests/test_second_harmonic.py) |


* **How much power can a diffraction order receive?** Start with
  `test_an_unpolarized_table_bounds_a_polarized_beam_without_giving_its_power` in the
  [grating tests](../../tests/test_diffraction_grating.py). In
  [grating.py](../../src/os_optics/optics/rays/interactions/grating.py), `response_shares` interprets the efficiency
  table for a single pass. An unpolarized mean of 20% lets either polarization receive up to 40% of the incident
  power. With 2 mW incident, the order therefore has unknown power and a 0.8 mW upper bound. A 70% mean reaches
  the 2 mW incident-power cap. `GratingShares.of` supplies the order's share and `OrderShare.upper_bound_W` gives
  the same bound to the outgoing packet and to the table row built with `GratingShares.result_fields`. Edit this
  module and its grating test when changing the power rule.
* **Where does a GRIN ray meet a curved exit, and who handles the surface?** Start with
  `test_a_beam_through_an_axial_rod_with_curved_faces_follows_the_ray_equation` in the
  [GRIN end-face tests](../../tests/test_gradient_index_axial_faces.py).
  [gradient.py](../../src/os_optics/optics/rays/gradient.py) computes the trajectory with `legs` and its intersection
  with the end face with `to_face`. Edit this module and its end-face tests for a change to the endpoint calculation.
  [GradientPropagation.advance](../../src/os_optics/optics/rays/propagation/grin.py) advances the packet, records
  its arrival, checks the interaction budget and dispatches the face through the same kernel as a straight leg.

For a new grating branch, `GratingInteractions.diffract` reserves a child path, computes its order state and enqueues it.
`record_orders` writes the pass to the result after the order loop. Shared arithmetic for bounds on geometric
intersections lives in [share_bounds.py](../../src/os_optics/optics/rays/share_bounds.py).

## Value basis

The contract is `src/os_optics/contracts/basis.py` (types, carrier rules, `merge_bases`, the target rule `grade_point`),
the enums `ValueKind`, `OmittedPart` (with `ACCOUNTING_PARTS`) and `AssumedInput` in `src/os_optics/errors/status.py`,
the reader `src/os_optics/results/basis.py` (`basis_of`, the derivation table `DERIVATIONS`, the carriage registry
`CARRIAGE`) and the tests `tests/test_value_basis.py`. The reader-facing statement is in `RESULTS_AND_EXPORT.md`.

* **Attaching an entry.** A producer that reports a number that is not simply the model's value builds a `ValueBasis` and
  sets it on the record: `value_basis={"<field>": entry}` (`"*"` for every number of the record, a dotted name such as
  `beam.power_W` for a nested number); an analysis `Quantity` and a `results/quantity.py` dict take one entry
  (`value_basis=entry`). The carrier refuses a key that names no field or a null field, any entry on a `KNOWN_ZERO` /
  `NOT_APPLICABLE` quantity and a non-`MODEL` entry on a `KNOWN` one. An entry is written only when the kind is not
  `MODEL` or a caller setting other than the Engine default produced the number; a fact a flat field already holds is not
  stored again (`basis_of` derives it).
* **A target.** The metric's measurement (`MetricValue.basis`) carries the entry of the quantity it read; `_evaluate`
  copies it to `TargetResult.value_basis["value"]` and grades with `grade_point` (rule T1). No other code grades on a basis.
* **Derived quantities.** `merge_bases(*entries, monotone=...)` of exactly the inputs the producer reads: the union of the
  lists, the inputs' bound kind where the derived value is monotone in each and their kinds agree, `ESTIMATE` otherwise.
  Nothing propagates by itself.
* **Notices.** A finding whose whole content an entry or a flat field carries is issued with
  `os_optics.errors.notice(code, message, location=...)`: status `NOT_APPLICABLE`, located at the quantity, so it reaches
  no aggregate status or exit code; the entry names the same `code`.
* **Carriage.** Every projection that copies a quantity into a row (results queries, tables, run summary, JSON API) copies
  its entry with `row_bases` / `dump_with_bases` under `value_basis`, keyed by the row's own name of the number, or carries
  null for the number. A new projection is registered in `CARRIAGE` and gets its check in the carriage test.
* **A new enum member** is one physically different fact: add it with a one-sentence `#:` comment above it in
  `errors/status.py`, a row in the tables of `RESULTS_AND_EXPORT.md`, and, for an `OmittedPart`, decide whether it belongs
  in `ACCOUNTING_PARTS`. The contract digests move; re-record the contract freeze in the same change: while `SCHEMA_VERSION` (`_version.py`) is
  past the last published release, `python tests/generate_fixtures.py --freeze --unreleased`; otherwise bump
  `SCHEMA_VERSION` and run `python tests/generate_fixtures.py --freeze`.

## Findings and tests

How a finding of a wrong value is resolved, and what a review checks, in the Engine:

* **A finding that a reported value is wrong** is resolved in this order: (1) compute the value correctly; (2) report it
  qualified, with a `value_basis` entry that states its kind and what makes it a bound or an estimate (section "Value
  basis"); (3) only where no value can stand, withhold it with the stated physical reason, and enter the case in the
  [containment register](audit/CONTAINMENT_REGISTER.md) as an open row with the work that would close it.
* **The containment register** has one row for every tracer method that marks a beam's power as not the light's
  (`_Packet.power_scope`) and for every test of the three containment modules: the finding, the wrong value, what is
  reported today, the independent reference, the open work and the state. The change that fixes a row edits the row and
  rewrites its test in the same commit; a test whose row stays withheld carries `Register row T-xx, withheld: <reason>`
  in its docstring. `tests/test_containment_register.py` keeps the register, the tracer and the tests in step.
* **A test of a computed quantity** pins the number against an independent reference (a closed form, a second method,
  energy conservation) within a stated error, and pins its `value_basis` entry: the kind and the facts it lists.
* **A test of a refusal that stays** states the physical or integrity reason in its docstring and asserts the code, the
  location and the structured context, not the sentence.
* **Diagnostic facts.** Each `ErrorCode` has an entry in `os_optics.errors.issue_facts.ISSUE_FACTS`.
  For a `ValidationIssue`, list the `numerical_context` keys that all producers of the code supply.
  Name measurements with their units and compare them with independently computed values in the relevant
  physics or contract tests. Document an empty tuple for a reason code with no shared facts.
  For layout findings, read the registered keys directly on `LayoutIssue`, using `kind` as the code.
  For optical solids, read them on `SolidIssue` or in `LocalRunProblem.details` when lowering fails.
  Local run listings group facts by model and path
  as described in `MODEL_SCOPE_FACTS`.
  Keep the finding to one sentence of at most 220 characters. Put any in-tool step in `suggested_action`.
  Tests read the fields for measurements, locations and causes. The fixture tests check the shared keys,
  sentence length and separation of actions. The generated result schema has a budget of 13,800 description words.
* **A rewritten pin.** When a change of specification replaces a refusal, a withheld value or a status by a computed or
  qualified value, the tests that pinned the old behaviour are rewritten in the same commit as the behaviour: the scene
  and the independent reference stay, the new assertion pins the value and its entry, and the PR lists each one (test,
  old assertion, new assertion, the physical reason). That is a change of specification, not a weakened check; a changed
  numeric tolerance still needs its own stated reason.
* **What a test reads.** A new or re-recorded assertion reads the field that answers its question: `outcome.execution`
  (did the calculation complete), `assessment` (is the target met), `quantity_state` and the `value_basis` entry (is the
  number usable). The aggregate `ValidationResult.status` is a diagnostic summary: an existing assertion on it is
  re-recorded only where a change of specification moves it, and no new test decides anything from it.
* **A review** lists, beside every value or `PASS` that should not stand, the reference designs and examples that lost
  a value.

## Refusals

A refusal is one of three kinds, and `os_optics/errors/registry.py` records which each one is:

| Kind | When | What the caller gets |
|---|---|---|
| Whole operation | malformed input or input that violates a contract; an integrity or security check; an edit operation (atomic by design); catalog access and import parsing | a structured error with a code and a location, and no result |
| Per item | a valid request that contains a construct, a source, an element or an analysis quantity outside the model | the result, with an issue at that item, a state on the quantities that depend on it, and every other quantity computed |
| Resource limit | a budget or the run monitor ended part of the work | the result so far, `outcome.execution` `PARTIAL` or `STOPPED`, and the budget record |

The registry names every code vocabulary (`VOCABULARIES`) and every exception class (`EXCEPTIONS`) with its family and
kind, the code strings two vocabularies share on purpose (`ALIASES`), and the per-item refusals that still end their whole
operation (`PENDING`, with the per-item form each is to take). `tests/test_refusal_registry.py` fails when a vocabulary,
an exception class, a shared code string or an `EngineInputError` raise is not classified. A new refusal of a valid
request is written in its per-item form; when that is not yet possible it is added to `PENDING`.

## Supported Python

`requires-python` is `>=3.11` and `MIN_PYTHON` in `src/os_optics/_version.py` states the same minimum (a test keeps
them in step, `tests/test_python_support.py`). The floor is empirical: the native suite passes on 3.11, 3.12,
3.13 and 3.14, and every CLI output (catalog, all reference designs run with `--out-dir`, every low-level request,
assembly validation and drawing of every fixture, schemas) is byte-identical across them apart from the descriptive
`runtime` record. numpy 2.5 / scipy 1.18 need Python 3.12+, so `uv.lock` forks: 3.11 resolves numpy 2.4 / scipy 1.17.
The dependency floors (`numpy 2.3`, `scipy 1.16`, `pydantic 2.11.5`, `shapely 2.1`) pass the suite on 3.11
(`pydantic < 2.11.5` changes the generated JSON Schemas, which the contract-freeze test detects). CI tests 3.11 with
exactly those floors and 3.14 with the lock when a `native` or `full` run is
[requested](../../CONTRIBUTING.md#choose-the-checks). When raising the minimum, change `requires-python`,
`MIN_PYTHON`, the classifiers and the CI legs (`LEGS` in `.github/scripts/ci_plan.py`, and the floor install in
`ci.yml`) together; before lowering it, repeat the comparison above.

`os-optics doctor` (`src/os_optics/cli_doctor.py`) is the customer-side check of an installation.

## Release check

`scripts/public_install_smoke.py` exercises an installed `os-optics` without the repository: run it with the
interpreter of a fresh virtual environment into which the built wheel / sdist, or later the public PyPI release, was
installed, from a directory outside the checkout (`python -I scripts/public_install_smoke.py --catalog <release file>`
to import a catalog release offline, or without `--catalog` to synchronize it from the catalog service; pass
`--protected` when the `[protected]` extra is installed). It prints one JSON evidence summary and exits non-zero on any
failure.

`scripts/build_dist.py` builds the wheel and the sdist of a commit reproducibly (pinned build tools,
`SOURCE_DATE_EPOCH` from the commit: the same bytes on the same operating system and interpreter build) and writes their
identity (`dist/identity.json`: commit, tree, version, Engine build id, build platform, interpreter and zlib, SHA-256 and
size of each file); CI and the release workflow use it.

`scripts/release_parity.py` checks three recorded scenarios (retained-DOF travel, limits, drift and their targets;
the 0.852612768013 mW plate and a thin complex-transmission sample; the 32-line source, a continuous
spectrum and the static approximation) on an installed `os-optics`, against closed-form references, and
that Projects using none of the newer fields keep the hashes the published 0.12.0 gives them. Run it the same way
(`python -I scripts/release_parity.py --expect-version <V> --out parity.json`) against an installed wheel, sdist or
PyPI release; `tests/test_release_parity_script.py` runs it on the sources.

## Catalog and versions

The wheel contains no public optical catalog: catalog releases are data the engine synchronizes into a local store
(`os_optics.catalog`). A new catalog release, a supplier change or a price change is never an engine release. A
changed engine artifact (code, contracts, CLI, packaged assets) is published under a new version, which its release sets
in `src/os_optics/_version.py`; a published version is never reused. The test suite seeds a temporary catalog store
from explicit files (`tests/conftest.py`, `tests/catalog_store_helpers.py`): the small synthetic fixture catalog by
default, and one pinned release of the public optical catalog only where a test needs the real catalog
(`real_catalog_store` or `REAL_CATALOG`). That release is not part of the repository: the suite downloads it once from the
public catalog service into `.cache/public-catalog/` and checks its SHA-256 (`python tests/catalog_store_helpers.py`
fetches it ahead; `OS_OPTICS_TEST_PUBLIC_CATALOG` names a copy you already have). In CI only the `public-catalog` job
fetches it (from the actions cache, else downloaded with `--attempts`, each attempt time-limited); the test jobs take it
from that run's artifact.
