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
* [Pyodide compatibility](PYODIDE_COMPATIBILITY.md) covers the browser runtime and its parity tests.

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
run with the stored result. Use the [Pyodide parity checks](PYODIDE_COMPATIBILITY.md) for cross-runtime arithmetic.

## Working on the source

```bash
uv sync --locked --extra test            # any supported Python (3.11+); 3.14 is the Pyodide line
uv pip install --require-hashes -r scripts/build-requirements.txt   # the install tests build the wheel
uv run --no-sync pytest                  # native tests (golden physics, robustness, layout, control, determinism, hygiene)
python tests/generate_fixtures.py        # regenerate fixtures / snapshots
python benchmarks/bench_validation.py    # standard local-validation benchmark
python benchmarks/bench_scale.py core-625 --ray-data summary --out-dir run   # large-run time, memory and file sizes
cd tests/pyodide && npm ci && cd ../..
pytest -m pyodide                        # real Pyodide install + native/Pyodide parity (needs node + network on a cold cache)
pytest -m install                        # build the wheel, install into a clean venv, run the local design workflow
```

The pytest commands above run whole suites. [Choose the checks](../../CONTRIBUTING.md#choose-the-checks) a change
needs from what it touches; the whole native suite is for an input most of the suite shares.

LAPACK can change the last bits of the control optimizer's result across hosts. The
[fixture generator](../../tests/generate_fixtures.py) keeps the stored snapshot byte for byte when only
`control` varies within the [cross-runtime tolerance](../../src/os_optics/compare.py). Its quantized
`manifest.result_hash` may move at a rounding boundary. A difference elsewhere or a control change beyond
tolerance records the complete fresh result. The [regression tests](../../tests/test_fixtures_cli_freeze.py)
exercise both paths with one-bit changes.

## Evaluation benchmark comparisons

When a PR changes something evaluation time can depend on, such as a module `benchmarks/bench_evaluation.py` imports,
the benchmarks, the dependencies or an input most results pass through, CI compares GitHub's trial merge with its first
parent. Open **Checks → engine evaluation comparison → Details → Summary** and find **Engine evaluation comparison**.
The table shows the two commit SHAs, each pair's base and candidate elapsed times, percentage change and phase deltas.
A regression or an invalid comparison fails that job and with it `CI result`, which blocks merging.

CI checks that each wheel installs under its own lock. For timings it tries the trial merge's lock for both wheels,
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
numerical-library thread settings. The command exits 1 when a fixture's `complete` or `readings` median ratio is
strictly above 1.10 in at least two pairs. Exit 2 means the comparison is invalid, for example because an environment
or an effective evaluation budget differs or a worker failed. `run_optical_project` and per-phase timings are
diagnostic. Phase times include nested phases and the report identifies which phases were entered by each build.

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
python benchmarks/bench_evaluation_batch.py --sizes 6 24 96 --repeats 5 \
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
2, 8 or 32 lens positions spaced evenly from −0.5 to +0.5 mm around nominal. The
[double Gauss](../../benchmarks/evaluation/double_gauss/project.json) has six glass elements in one lens
component, an on-axis source and one image plane. The [larger design](../../benchmarks/evaluation/double_gauss_field/project.json)
adds a second source at 5°. This changes the component count from two to three.

#### Measured range

The [raw samples](../../benchmarks/evaluation/batch-samples.json) use Engine sources at
[b1999f2](https://github.com/JunLin615/os-optics/commit/b1999f20b1acc68d9843ddcd7ca6a90ec39b92f7)
on Windows 11, CPython 3.14.8 and a Core i9-13900HX. The process was pinned to logical CPU 12 with one
thread per numerical library. Other jobs shared the host. The table gives medians over five pairs, with
the minimum and maximum in brackets. Throughput uses elapsed time. Each ratio divides batch wall time
by serial wall time in the same pass.

| Set | Sources | Candidates | Batch ms/candidate | Batch candidates/s | Serial ms/candidate | CPU ms/candidate, batch / serial | Batch/serial |
|---|---:|---:|---:|---:|---:|---:|---:|
| pose | 1 | 11 | 162.0 [121.8–185.8] | 6.17 | 155.3 | 102.3 / 108.0 | 0.88 [0.69–1.30] |
| prescription | 1 | 11 | 143.1 [135.5–153.9] | 6.99 | 170.2 | 129.3 / 137.8 | 0.84 [0.75–0.93] |
| identical | 1 | 11 | 26.1 [13.4–38.0] | 38.31 | 22.2 | 18.5 / 21.3 | 1.17 [0.77–1.25] |
| mixed | 1 | 6 | 136.6 [126.7–205.5] | 7.32 | 149.8 | 119.8 / 106.8 | 1.05 [0.87–1.79] |
| mixed | 2 | 6 | 267.1 [197.5–391.9] | 3.74 | 230.2 | 182.3 / 179.7 | 1.03 [0.96–1.70] |
| mixed | 1 | 24 | 134.8 [119.4–181.8] | 7.42 | 134.5 | 113.3 / 104.8 | 1.00 [0.82–1.16] |
| mixed | 2 | 24 | 243.9 [116.6–279.9] | 4.10 | 295.6 | 203.8 / 197.9 | 0.86 [0.77–1.05] |
| mixed | 1 | 96 | 111.6 [90.9–147.2] | 8.96 | 133.5 | 96.8 / 114.1 | 0.90 [0.84–0.94] |
| mixed | 2 | 96 | 224.3 [108.2–273.3] | 4.46 | 194.1 | 159.7 / 185.5 | 1.06 [0.84–1.20] |

**Design size.** The single-source cost already understates the two-source workload at six candidates.
Across the three mixed sizes, adding the second source multiplied median batch wall time per candidate
by 1.81–2.01 and median CPU time by 1.52–1.80. Lens size and the number of image planes stayed fixed.

**Candidate count.** At each source count, median batch wall time per candidate fell from 6 to 24 to 96
candidates. The measurements establish no count at which that cost turns upward. They stop at 96 and cover
only in-memory readings. Larger batches, other lens sizes, complete evaluations and parallel workers remain
unmeasured here.

**Timing uncertainty.** Across 2,850 timed evaluations the process used 384.8 CPU seconds over 472.7 elapsed
seconds. At 96 mixed candidates the batch performed three full lowerings and 93 pose updates while the serial
loop performed 96 full lowerings. With two sources the batch used less median CPU time, yet its paired wall
time ratio ranged from 0.84 to 1.20. These measurements establish no reliable break-even batch size.

## Working on the ray tracer

A request enters `Tracer.run → _drain → _trace → _interact`. The kernel decides when to advance a packet, call an
observer, reserve a child path or close its power account. Each physical component receives the inputs and operations
it uses. A sampled trace can replace its active recorder or scheduler while using the same components.

| Change | Implementation | Regression tests |
| --- | --- | --- |
| Packet state, branch copies and reported fields | [packet.py](../../src/os_optics/optics/rays/packet.py), [records.py](../../src/os_optics/optics/rays/records.py) | [Ray paths](../../tests/test_ray_paths.py) |
| Queue order, budgets and power flows | [tracer.py](../../src/os_optics/optics/rays/tracer.py), [scheduler.py](../../src/os_optics/optics/rays/scheduler.py), [public power budget](../../src/os_optics/validation/power.py) | [Trace regression fixtures](../../tests/test_trace_regression_fixtures.py) |
| Choosing each step's next surface: batched plane and sphere tables, sag surfaces left out when a lower bound puts them beyond every ray's nearest surface (`Tracer._cull_far_surfaces`) | [tracer.py](../../src/os_optics/optics/rays/tracer.py) (`_trace`, `_other_times`), [geometry.py](../../src/os_optics/optics/surfaces/geometry.py) (`sag_entry_times`) | [Sag culling](../../tests/test_tracer_sag_culling.py), [leg-end pre-filter](../../tests/test_leg_end_prefilter.py) |
| Straight legs and GRIN transport | [straight.py](../../src/os_optics/optics/rays/propagation/straight.py), [grin.py](../../src/os_optics/optics/rays/propagation/grin.py) | [Straight intersections](../../tests/test_straight_leg_intersections.py), [GRIN end faces](../../tests/test_gradient_index_axial_faces.py) |
| Footprint bounds, clear apertures and central obstructions | [bounds.py](../../src/os_optics/optics/rays/footprint/bounds.py), [clipping.py](../../src/os_optics/optics/rays/footprint/clipping.py), [obstruction.py](../../src/os_optics/optics/rays/footprint/obstruction.py), [pupil_cells.py](../../src/os_optics/optics/rays/footprint/pupil_cells.py) | [Batch share bounds](../../tests/test_tracer_batch_shares.py), [central obstruction](../../tests/test_central_obstruction.py), [geometric power](../../tests/test_geometric_power_basis.py) |
| Virtual observations and partial crossings | [observations.py](../../src/os_optics/optics/rays/observations.py) | [Colocated observations](../../tests/test_colocated_observations.py), [partial crossings](../../tests/test_partial_plane_crossings.py) |
| Refraction, mirrors, splitters and thin optics | [interfaces.py](../../src/os_optics/optics/rays/interactions/interfaces.py), [thin_elements.py](../../src/os_optics/optics/rays/interactions/thin_elements.py) | [Coatings](../../tests/test_coating_use.py), [tabulated thin lenses](../../tests/test_tabulated_thin_lens.py) |
| Attenuation, complex transmission and diffraction | [transmission.py](../../src/os_optics/optics/rays/interactions/transmission.py), [grating.py](../../src/os_optics/optics/rays/interactions/grating.py) | [Transmission maps](../../tests/test_complex_transmission_sample.py), [gratings](../../tests/test_diffraction_grating.py) |
| LCOS and DMD beams, branching and power bounds | [modulator interaction](../../src/os_optics/optics/rays/interactions/modulator.py), [pixel and pattern arithmetic](../../src/os_optics/optics/modulator.py) | [Modulator ray traces](../../tests/test_modulator_trace.py) |
| Crystal faces and nonlinear conversion | [crystal.py](../../src/os_optics/optics/rays/interactions/crystal.py), [second_harmonic.py](../../src/os_optics/optics/rays/interactions/second_harmonic.py) | [Birefringent crystals](../../tests/test_birefringent_crystals.py), [second harmonics](../../tests/test_second_harmonic.py) |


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
* **Facts are fields, not sentences.** Every fact a client needs from an issue is a `numerical_context` key named with
  its unit; `os_optics.errors.issue_facts.ISSUE_FACTS` lists, per code, the keys every issue of it carries, and
  `tests/test_issue_facts.py` compares each with an independently computed value. A code a client words or routes on is
  listed there in the change that makes its producers carry the keys. A test asserts the code, the location and those
  keys; it asserts a message only to pin the one sentence template of a code. Existing substring assertions are
  converted when their test file is next changed, not in bulk.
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
them in step, `tests/test_python_support.py`). The floor is empirical: the whole non-Pyodide suite passes on 3.11, 3.12,
3.13 and 3.14, and every CLI output (catalog, all reference designs run with `--out-dir`, every low-level request,
assembly validation and drawing of every fixture, schemas) is byte-identical across them apart from the descriptive
`runtime` record. numpy 2.5 / scipy 1.18 need Python 3.12+, so `uv.lock` forks: 3.11 resolves numpy 2.4 / scipy 1.17.
The dependency floors (`numpy 2.3`, `scipy 1.16`, `pydantic 2.11.5`, `shapely 2.1`) pass the suite on 3.11
(`pydantic < 2.11.5` changes the generated JSON Schemas, which the contract-freeze test detects). CI runs the suite on
3.11 with exactly those floors and on 3.14 with the lock. When raising the minimum, change `requires-python`,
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
change of the distributed engine artifact (code, contracts, CLI, packaged assets) always gets a new version in
`src/os_optics/_version.py`; a published version is never reused. The test suite seeds a temporary catalog store
from explicit files (`tests/conftest.py`, `tests/catalog_store_helpers.py`): the small synthetic fixture catalog by
default, and one pinned release of the public optical catalog only where a test needs the real catalog
(`real_catalog_store` or `REAL_CATALOG`). That release is not part of the repository: the suite downloads it once from the
public catalog service into `.cache/public-catalog/` and checks its SHA-256 (`python tests/catalog_store_helpers.py`
fetches it ahead; `OS_OPTICS_TEST_PUBLIC_CATALOG` names a copy you already have). In CI only the `public-catalog` job
fetches it (from the actions cache, else downloaded with `--attempts`, each attempt time-limited); the test jobs take it
from that run's artifact.
