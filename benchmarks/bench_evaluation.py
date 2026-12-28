"""Engine evaluation benchmark.

    uv run --no-sync python benchmarks/bench_evaluation.py [--repeats N] [--fixtures a,b] [--candidates FILE]
        [--cold-runs N] [--analyses | --analyses-only] [--analyses-fixtures a,b] [--exercise-stops]
        [--json FILE] [--markdown FILE]
    python benchmarks/bench_evaluation.py --compare BASE_PYTHON [--fixtures a,b] [--repeats N] [--json FILE]

Comparison runs three interleaved pairs of fresh processes. Each fixture's complete, readings and write_run_files
latencies are gated. The write uses one prepared run and a fresh destination per sample, as in the ordinary report.
A median strictly above 1.10 times the base in at least two of the three pairs flags that row.
Stop exercises use complete local JSON API runs and time caller cancellation from the request to RUN_STOPPED.

Fixtures (``benchmarks/evaluation/``, catalog-free Project documents):

* ``double_gauss``: the six-element double Gauss objective of ``tests/fixtures/prescriptions/double_gauss_6.csv``, imported
  as one declared compound lens (inline glasses), lit on axis by a Gaussian beam (waist 3 mm, 587.5618 nm, 1 mW), with one
  image plane -- the lens project of ``tests/test_imaging.py`` / ``tests/test_ghosts.py``. It is a rebuilt double Gauss
  with the shape of the profiled evaluation (most of a complete run is the untraced-light probe traces), not the project
  file recorded there (SHA-256 ``b06dc253...9df8c2``), which is not in the repository; compare phase shares and ratios with
  the issue, not absolute times. It declares no compute budget, and with the default one its complete evaluation is
  ``COMPLETED`` with ``max_trace_steps`` (2048) listed in ``outcome.execution.budgets.exhausted_by_phase`` under
  ``untraced_light`` (an auxiliary budget leaves the calculation complete): the probe traces stop there, so its complete
  time, and every ratio against it, still follows that budget.
* ``double_gauss_field``: the same with a second source tilted 5 degrees (an off-axis field); its complete evaluation is
  ``COMPLETED`` with the same budget listed.
* ``branching``: the two-beam interferometer example (a plate beamsplitter and two mirrors, four targets) with declared
  copies of its catalog parts: branch paths and ghost probes.
* ``emitter``: an extended Lambertian emitter (an LED die) imaged by a declared biconvex N-BK7 lens onto an absorbing
  plane: secondary rays and a sampled reading.
* ``aspheric_lens`` (on request only: ``--fixtures aspheric_lens``; not in the default set or the CI comparison): the
  five-element f/3.5 lens with four even-asphere faces of os-optics-kit ``cases/aspheric-lens/project.json`` at kit commit
  f96b500 (same owner, MIT licence; copied byte for byte, SHA-256 ``3a21f175...97c22c8``), nine field x wavelength
  Gaussian sources and one image plane, with the case's raised compute budget (8192 paths, 200000 steps). It is the
  profile of issue #202: ten uncoated faces make a ghost cascade far beyond any budget, so its untraced-light probes run
  to their budget. It declares spot sizes and no power rating, so that is their allowance, at most the Engine default
  (``validation.untraced.probe_budget``: 2048 steps, whatever the run's budget); before it they followed 8192 probe paths
  (51895 steps, minutes), as they still do with a power target on its image plane. Its complete evaluation is
  ``COMPLETED`` with ``max_trace_steps`` listed under ``untraced_light``; the phase list reports ``untraced_light``
  against ``readings``. Three of its nine targets are UNMET, so ``os-optics project run`` exits 1 on it: name it after a
  default fixture, or with ``--cold-runs 0`` (the fresh processes run on the first fixture).
* ``candidates.json``: three candidate loops of 11 designs on ``double_gauss``: ``pose``, the lens moved along the axis in
  0.1 mm steps (each candidate reuses the compiled elements), ``prescription``, the first radius of the first element
  varied in 0.1 mm steps (each candidate compiles that element's member and assembles the lens unit again), and
  ``identical``, the design itself 11 times (after the first, each candidate reads the Engine products, the ray paths and
  the model-scope findings again).

Per fixture it reports: the single-evaluation latency of ``complete`` (``EvaluationSession.evaluate``, and
``run_optical_project``) with its execution outcome (``COMPLETED``, or ``PARTIAL`` with the budget it reached) and of
``readings`` -- median, min and max over ``--repeats`` evaluations, each in a fresh session --, the phases each enters
and their seconds, the Engine executions per capability, the Python allocation peak (tracemalloc; Python allocations,
not the process's memory) of one evaluation in a session whose Engine build id is already identified -- the
identification (a hash of the package sources, once per session) is reported on its own --, the
sizes of the complete run's files and the time to write them (``LocalOpticalRun.write_artifacts`` into a new directory,
timed apart from the evaluation), and a follow-up analysis: ``readings`` then ``extend`` to ``plane_bounds`` against a
fresh complete evaluation. For each candidate set: the loop in one session (evaluations per second, executions,
invalidations and the compiled elements the session holds after each candidate; the first candidate's seconds and the
later candidates' each) against the same loop through ``run_optical_project``, with the execution outcome of those runs,
and the same loop through a ``ParametricSession`` whose one variable is the moved position or the varied radius
(its later candidates' seconds and the paths they took: lowered, reposed, identical; each candidate's result equals the
session loop's). Fresh processes, timed by this process
(``--cold-runs`` times): ``python -m os_optics --version``, ``os-optics project run`` (``--out-dir``, ``--pupil-rays NONE``, ``--ray-data summary``: the issue's
command) and ``os-optics project evaluate`` (``--outputs readings``) on the first fixture (``double_gauss``).
Configurations: a Project with three configurations run in one session (``run_configured_project``) against the same
configurations lowered and run one by one (section at the end).

Section ``analyses`` (``--analyses``; ``--analyses-only`` runs it alone; ``--analyses-fixtures`` names a part of it): the
on-demand analyses of an evaluation held in memory -- ``imaging`` and ``ghosts`` on ``double_gauss`` and
``double_gauss_field``, ``field`` on a sampled Gaussian field written here (``coherent_field``) -- each on the results
of a complete evaluation with the default request and with the selections that leave work out (imaging
``convergence`` / ``diffraction`` false, ghosts ``convergence`` false, field ``refinement`` false), and the default
imaging on the results of a ``readings`` evaluation in one session: the follow-up analysis without a complete
evaluation, whose document must equal the complete one's (``run_result_hash`` aside); the outcome of the complete
evaluation held is reported with it.
``--before FILE`` puts earlier timings of the default requests beside them (``{fixture: {analysis: [seconds, ...]}}``).

It asserts inside itself, and exits 1 on a mismatch: that what a ``readings`` evaluation retains equals the complete
run's -- per plane, ``RunResults.monitor(id)``'s plane frame, every arrival in full, the sampled light, the light outside
the active area, the coherent sums, the power basis and the traced power --, on every fixture and on each candidate of
each loop against its own ``run_optical_project`` run; that ``readings`` extended to ``plane_bounds`` equals a fresh
evaluation of that scope (``result_hash``); that the extension's complete run writes the bytes ``run_optical_project``
writes (every run file); that the imaging of a ``readings`` evaluation equals the complete evaluation's; and that each
configuration run in one session writes the run files of its own run. A fresh-process command that exits with a code
other than those it is expected to (``COMMANDS``) stops the benchmark. ``tests/test_bench_evaluation.py`` runs the whole
benchmark on small fixtures (``main`` with one fixture, two-design candidate sets, the configurations and the
``coherent_field`` analyses, with one repeat) and one fresh process; the imaging comparison and the ``project run`` /
``project evaluate`` processes run only in a measurement. Timings on a shared machine spread: read min and max
beside the median.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import TYPE_CHECKING

from os_optics import __version__
from os_optics.local import EvaluationSession, run_optical_project
from os_optics.local.artifacts import run_artifact_files
from os_optics.manifest import engine_build_id
from os_optics.results import load_run
from os_optics.run_control import RUN_PHASES, STOP_CALLER, monitored
from os_optics.run_monitor import RunMonitor

if TYPE_CHECKING:  # the comparison's workers import this script into the base Engine, which may predate it
    from os_optics.local import ParametricSession

HERE = Path(__file__).resolve().parent / "evaluation"
FIXTURES = ("double_gauss", "double_gauss_field", "branching", "emitter")
#: Fixtures measured when named (``--fixtures``), not by default: an evaluation of seconds per sample.
ON_REQUEST_FIXTURES = ("aspheric_lens",)
STOP_FIXTURES = ("branching", "emitter", "double_gauss_field")
SCOPES = ("complete", "readings", "run_optical_project", "write_run_files")
PAIR_ORDERS = (("base", "head"), ("head", "base"), ("base", "head"))
REGRESSION_RATIO = 1.10
WORKER_TIMEOUT_S = 600
THREAD_ENV = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"), "1")
#: What ``check_retained`` compares per plane: the parts of ``RunResults.monitor(id)`` a ``readings`` evaluation computes.
#: The rest (quantity state and issues, untraced power, power upper bound, polarization mixtures, interference, detection,
#: targets) belongs to capabilities ``readings`` leaves out.
RETAINED_MONITOR_KEYS = ("plane", "arrivals", "sampled_light", "outside_active_area", "superpositions", "power_basis",
                         "total_power_W")


class MismatchError(AssertionError):
    """A retained quantity or an extension differs from the complete or fresh evaluation."""


def document(name: str) -> dict:
    return json.loads((HERE / name / "project.json").read_text(encoding="utf-8"))


def spread(values: list[float]) -> dict:
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "n": len(values)}


def timed(call) -> tuple[float, object, dict]:
    """Wall seconds, value and the monitor's unrounded, inclusive phase seconds."""

    monitor = RunMonitor(preflight=False)
    t0 = time.perf_counter()
    with monitored(monitor):
        value = call()
    seconds = time.perf_counter() - t0
    return seconds, value, monitor.phase_seconds


def allocation_peak(call) -> int:
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def check_retained(readings, complete, name: str) -> None:
    """``readings`` / ``complete``: the ``RunResults`` of a ``readings`` evaluation and of the complete run of the same
    design. Raises ``MismatchError`` unless every plane's retained parts (``RETAINED_MONITOR_KEYS``) are equal and every
    plane of ``readings`` states its power as not computed (or out of model scope)."""

    mine, theirs = readings.monitors(), complete.monitors()
    if [m["observation_id"] for m in mine] != [m["observation_id"] for m in theirs]:
        raise MismatchError(f"{name}: the planes of the readings differ from the complete run's")
    for row in mine:
        plane = row["observation_id"]
        a, b = readings.monitor(plane), complete.monitor(plane)
        for key in RETAINED_MONITOR_KEYS:
            if a.get(key) != b.get(key):
                raise MismatchError(f"{name}: {key} at {plane} differs from the complete run's")
        if a["quantity_state"] not in ("NOT_COMPUTED", "OUT_OF_MODEL_SCOPE"):
            raise MismatchError(f"{name}: a plane whose bounds were not computed reads {a['quantity_state']}")


def identified_session() -> EvaluationSession:
    """A new session whose Engine build id is already identified (``build_id`` is read once per session)."""

    session = EvaluationSession()
    _ = session.build_id
    return session


def write_seconds(run, repeats: int) -> list[float]:
    """Seconds of ``run.write_artifacts`` into a new directory, ``repeats`` times."""

    seconds = []
    for _ in range(repeats):
        with tempfile.TemporaryDirectory(prefix="bench_evaluation_") as directory:
            t0 = time.perf_counter()
            run.write_artifacts(Path(directory) / "run")
            seconds.append(time.perf_counter() - t0)
    return seconds


def execution(evaluation) -> dict:
    """The execution outcome of an evaluation: outcome, termination and the budgets it exhausted."""

    ex = evaluation.result.outcome.execution
    exhausted = [getattr(b, "value", b) for b in ex.budgets.exhausted] if ex.budgets is not None else []
    return {"outcome": ex.outcome.value, "termination": ex.termination.value, "exhausted": exhausted}


def execution_text(state: dict) -> str:
    """``COMPLETED``, or ``PARTIAL (max_trace_steps)``: the outcome with the budgets it exhausted."""

    return state["outcome"] + (f" ({', '.join(state['exhausted'])})" if state["exhausted"] else "")


def fixture_samples(project: dict, scope: str, repeats: int):
    if scope == "write_run_files":
        run = run_optical_project(project)
        for seconds in write_seconds(run, repeats):
            yield seconds, run, {}, {}
        return
    for _ in range(repeats):
        if scope == "run_optical_project":
            yield (*timed(lambda: run_optical_project(project)), {})
        else:
            session = EvaluationSession()
            yield (*timed(lambda: session.evaluate(project, outputs=(scope,))), session.statistics()["executions"])


def bench_fixture(name: str, repeats: int) -> dict:
    project = document(name)
    out: dict = {"fixture": name}
    for outputs in ("complete", "readings"):
        seconds, phases, executions, last = [], {}, {}, None
        for s, last, phase_seconds, executions in fixture_samples(project, outputs, repeats):
            seconds.append(s)
            for phase, value in phase_seconds.items():
                phases.setdefault(phase, []).append(round(value, 3))
        assert last is not None
        session = identified_session()
        out[outputs] = {"seconds": spread(seconds), "phases": {p: spread(v) for p, v in phases.items()},
                        "phases_entered": sorted(phases), "executions": executions, "execution": execution(last),
                        "allocation_peak_bytes": allocation_peak(lambda: session.evaluate(project, outputs=(outputs,)))}
    run_seconds = []
    run = None
    for s, run, _phases, _executions in fixture_samples(project, "run_optical_project", repeats):
        run_seconds.append(s)
    assert run is not None
    files = run_artifact_files(run)
    out["run_optical_project"] = {"seconds": spread(run_seconds)}
    out["run_files_bytes"] = {name_: len(data) for name_, data in sorted(files.items())}
    out["write_s"] = spread(write_seconds(run, repeats))
    # retained quantities and follow-up analysis
    session = EvaluationSession()
    t0 = time.perf_counter()
    readings = session.evaluate(project, outputs=("readings",))
    t1 = time.perf_counter()
    extended = readings.extend(outputs=("plane_bounds",))
    t2 = time.perf_counter()
    complete = EvaluationSession().evaluate(project, outputs=("complete",))
    t3 = time.perf_counter()
    check_retained(readings.results(), complete.results(), name)
    fresh = EvaluationSession().evaluate(project, outputs=("readings", "plane_bounds"))
    if extended.result.manifest.result_hash != fresh.result.manifest.result_hash:
        raise MismatchError(f"{name}: readings extended to plane_bounds differs from a fresh evaluation of that scope")
    whole = extended.run()
    if whole.result.manifest.result_hash != run.result.manifest.result_hash:
        raise MismatchError(f"{name}: an extension to the complete run differs from run_optical_project")
    written = run_artifact_files(whole)
    differing = sorted(n for n in files.keys() | written.keys() if files.get(n) != written.get(n))
    if differing:
        raise MismatchError(f"{name}: the run files of the extension's complete run differ from run_optical_project's: "
                            f"{', '.join(differing)}")
    out["follow_up"] = {"readings_s": t1 - t0, "extend_to_plane_bounds_s": t2 - t1, "fresh_complete_s": t3 - t2,
                        "extension_executed": list(extended.executed), "extension_reused": list(extended.reused),
                        "extension_equals_fresh": True, "run_files_equal": True,
                        "executions": session.statistics()["executions"]}
    return out


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def runtime_metadata() -> dict:
    return {"engine_version": __version__, "engine_build_id": engine_build_id(), "python": platform.python_version(),
            "implementation": platform.python_implementation(), "architecture": platform.machine(),
            "platform": platform.platform(), "processor": platform.processor(),
            "dependencies": {dist.metadata["Name"].lower().replace("_", "-"): dist.version
                             for dist in importlib.metadata.distributions()
                             if dist.metadata["Name"].lower().replace("_", "-") != "os-optics"}}


def comparison_worker(workload: dict) -> dict:
    import os_optics

    # Resolving the executable itself can follow a venv symlink back to the system Python.
    prefix = Path(sys.prefix).resolve()
    package = Path(os_optics.__file__).resolve()
    if sys.prefix == sys.base_prefix or not package.is_relative_to(prefix):
        raise ValueError("install the Engine wheel into a dedicated venv (non-editable install)")
    environment = runtime_metadata()  # prime the per-process Engine build hash before timing
    report = {"environment": environment, "python_executable": sys.executable, "prefix": str(prefix),
              "engine_package": str(package), "pid": os.getpid(),
              "threads": {name: os.environ.get(name) for name in THREAD_ENV},
              "fixture_sha256": {}, "fixtures": {}}
    for name, source in workload["projects"].items():
        report["fixture_sha256"][name] = digest(source.encode("utf-8"))
        project = json.loads(source)
        rows = report["fixtures"][name] = {}
        for scope in workload["scopes"]:
            samples = rows[scope] = {"seconds": [], "phase_seconds": {}, "execution": []}
            for seconds, value, phases, _executions in fixture_samples(project, scope, workload["repeats"]):
                samples["seconds"].append(seconds)
                if scope != "run_optical_project":
                    for phase, elapsed in phases.items():
                        samples["phase_seconds"].setdefault(phase, []).append(elapsed)
                    ex = value.result.outcome.execution
                    budgets = ex.budgets
                    samples["execution"].append({
                        "outcome": ex.outcome.value, "termination": ex.termination.value,
                        "limits": budgets.limits if budgets is not None else {},
                        "exhausted_by_phase": {p: list(names) for p, names in budgets.exhausted_by_phase.items()}
                        if budgets is not None else {},
                        "configuration": value.request.configuration.model_dump(mode="json"),
                    })
    return report


def worker_json(python: str, *args: str, directory: Path, env: dict | None = None) -> dict:
    command = [python, "-I", str(Path(__file__).resolve()), *args]
    try:
        response = subprocess.run(command, cwd=directory, env=env, capture_output=True, encoding="utf-8",
                                  timeout=WORKER_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"worker timed out after {WORKER_TIMEOUT_S}s") from exc
    if response.returncode:
        raise RuntimeError(f"worker exited {response.returncode}: {response.stderr.strip()[-2000:]}")
    try:
        return json.loads(response.stdout)
    except ValueError as exc:
        raise RuntimeError("worker did not return a JSON report") from exc


def comparison_rows(report: dict) -> list[dict]:
    rows = []
    for name in report["fixture_sha256"]:
        for scope in SCOPES:
            gated = scope != "run_optical_project"
            row = {"fixture": name, "scope": scope, "gated": gated, "pairs": []}
            rows.append(row)
            signature = None
            for pair in report["pairs"]:
                try:
                    base, head = (pair[side]["fixtures"][name][scope] for side in ("base", "head"))
                    for side in (base, head):
                        values = side["seconds"]
                        if len(values) != report["repeats"] or any(not math.isfinite(s) or s <= 0 for s in values):
                            raise ValueError("invalid timing samples")
                        if gated:
                            executions = side["execution"]
                            if len(executions) != len(values) or any(e["outcome"] not in ("COMPLETED", "PARTIAL")
                                                                    for e in executions):
                                raise ValueError("incomplete execution samples")
                            if signature is None:
                                signature = executions[0]
                            if any(e != signature for e in executions):
                                raise ValueError("execution outcome, termination, effective budgets or settings differ")
                    base_s, head_s = (statistics.median(side["seconds"]) for side in (base, head))
                    ratio = head_s / base_s
                    if not math.isfinite(ratio):
                        raise ValueError("invalid timing ratio")
                except (KeyError, TypeError, ValueError) as exc:
                    report["errors"].append(f"{name}/{scope}, pair {pair['number']}: {exc}")
                    continue
                deltas = {}
                base_phases, head_phases = (side["phase_seconds"] for side in (base, head))
                for phase in sorted(base_phases.keys() | head_phases.keys()):
                    base_phase, head_phase = (spread(side[phase]) if phase in side else None
                                              for side in (base_phases, head_phases))
                    delta, phase_ratio = None, None
                    if base_phase is not None and head_phase is not None:
                        delta = head_phase["median"] - base_phase["median"]
                        if base_phase["median"] > 0:
                            phase_ratio = head_phase["median"] / base_phase["median"]
                    deltas[phase] = {"base": base_phase, "head": head_phase, "delta_s": delta, "ratio": phase_ratio}
                row["pairs"].append({"number": pair["number"], "base_s": base_s, "head_s": head_s, "ratio": ratio,
                                     "phases": deltas})
            row["over_threshold"] = sum(pair["ratio"] > REGRESSION_RATIO for pair in row["pairs"])
            row["regression"] = gated and len(row["pairs"]) == len(PAIR_ORDERS) and row["over_threshold"] >= 2
    return rows


def compare(base_python: str, fixtures: list[str], repeats: int) -> dict:
    sources = {name: (HERE / name / "project.json").read_bytes().decode("utf-8") for name in fixtures}
    report = {"mode": "compare", "repeats": repeats, "threshold_ratio": REGRESSION_RATIO, "threads": THREAD_ENV,
              "fixture_sha256": {name: digest(doc.encode("utf-8")) for name, doc in sources.items()},
              "pairs": [], "errors": []}
    interpreters = {"head": sys.executable, "base": str(Path(base_python).expanduser().absolute())}
    with tempfile.TemporaryDirectory(prefix="bench_compare_") as temp:
        directory = Path(temp)
        env = {name: value for name, value in os.environ.items() if not name.startswith(("OPENSCI_", "OS_OPTICS_"))}
        env.update(THREAD_ENV, OPENSCI_CATALOG_DIR=str(directory / "catalog"), OPENSCI_CATALOG_CHECK_INTERVAL="0")
        workload = directory / "workload.json"
        workload.write_text(json.dumps({"projects": sources, "scopes": SCOPES, "repeats": repeats}), encoding="utf-8")
        baselines = {}
        common_environment = None
        for number, order in enumerate(PAIR_ORDERS, 1):
            pair = {"number": number, "order": list(order)}
            report["pairs"].append(pair)
            for side in order:
                try:
                    reply = worker_json(interpreters[side], "--_compare-worker", str(workload), directory=directory, env=env)
                except (OSError, RuntimeError) as exc:
                    report["errors"].append(f"pair {number} {side}: {exc}")
                    continue
                pair[side] = reply
                environment = reply["environment"]
                common = {k: environment[k] for k in ("python", "implementation", "architecture", "dependencies")}
                if common_environment is None:
                    common_environment = common
                if common != common_environment:
                    report["errors"].append(f"pair {number} {side}: Python or dependency versions differ")
                if reply["fixture_sha256"] != report["fixture_sha256"] or reply["threads"] != THREAD_ENV:
                    report["errors"].append(f"pair {number} {side}: fixture or thread settings differ")
                identity = (reply["prefix"], reply["engine_package"], environment["engine_build_id"])
                if baselines.setdefault(side, identity) != identity:
                    report["errors"].append(f"pair {number} {side}: Engine installation changed")
        if len(baselines) == 2 and baselines["base"][0] == baselines["head"][0]:
            report["errors"].append("head and base must use separate Python environments")
    report["rows"] = comparison_rows(report)
    report["status"] = ("invalid" if report["errors"] else
                        "regression" if any(row["regression"] for row in report["rows"]) else "pass")
    return report


def comparison_markdown(report: dict) -> str:
    lines = [f"# Engine comparison — {report['status']}", ""]
    for side in ("base", "head"):
        run = next((pair[side] for pair in report["pairs"] if side in pair), None)
        if run is not None:
            lines.append(f"- {side}: `{run['environment']['engine_build_id']}` (`{run['python_executable']}`)")
    lines += [f"- Pair order: {', '.join(' → '.join(p['order']) for p in report['pairs'])}",
              f"- Regression: strictly above {REGRESSION_RATIO:.2f} in two of three pairs for the same gated row.",
              "", "Each pair shows base → head time (percentage change).",
              "", "| fixture | scope | gate | pair 1 | pair 2 | pair 3 | above threshold |",
              "|---|---|---|---|---|---|---|"]
    for row in report["rows"]:
        timings = {p["number"]: f"{p['base_s'] * 1000:.3f} → {p['head_s'] * 1000:.3f} ms "
                                f"({p['ratio'] - 1:+.2%})" for p in row["pairs"]}
        pairs = " | ".join(timings.get(number, "—") for number in range(1, len(PAIR_ORDERS) + 1))
        gate = "gated" if row["gated"] else "diagnostic"
        lines.append(f"| {row['fixture']} | {row['scope']} | {gate} | {pairs} | {row['over_threshold']} |")
    lines += ["", "### Inclusive phase times (seconds)", "",
              "| fixture | scope | pair | phase | base (n) | head (n) | head − base |", "|---|---|---|---|---|---|---|"]
    for row in report["rows"]:
        for pair in row["pairs"]:
            for name, phase in pair["phases"].items():
                base, head = (f"{phase[s]['median']:.6f} ({phase[s]['n']})" if phase[s] is not None else "absent"
                              for s in ("base", "head"))
                delta = "—" if phase["delta_s"] is None else f"{phase['delta_s']:+.6f}"
                lines.append(f"| {row['fixture']} | {row['scope']} | {pair['number']} | {name} | {base} | {head} | {delta} |")
    if report["errors"]:
        lines += ["", "### Invalid comparison", "", *(f"- {error}" for error in report["errors"])]
    return "\n".join(lines) + "\n"


class StopProbe(RunMonitor):
    """Observe real phase boundaries and checkpoints without adding either to the Engine."""

    def __init__(self, target: str, trigger: str):
        super().__init__()
        self.target = target
        self.trigger = trigger
        self.occurrences: dict[str, int] = {}
        self.checkpoints: set[str] = set()
        self.request: dict | None = None
        self.requested_at_ns = 0
        self.position = None

    def request_stop(self, name: str) -> None:
        phases = [frame[0] for frame in self.stack]
        if self.trigger == "phase_entry":
            phases.append(name)
        self.request = {"phase": name, "phases": phases, "occurrence": self.occurrences[name], "trigger": self.trigger}
        if name == "preflight" and self.estimate is not None:
            self.request["estimate_stage"] = self.estimate["stage"]
        self.requested_at_ns = time.perf_counter_ns()
        self.cancel(f"benchmark stop requested in {name}")

    def enter(self, name: str, total: int | None, unit: str) -> None:
        self.occurrences[name] = self.occurrences.get(name, 0) + 1
        target = self.target == name and self.occurrences[name] == 1
        self.position = "phase_entry"
        if target and self.trigger == "phase_entry":
            self.request_stop(name)
        super().enter(name, total, unit)
        if target and self.trigger == "phase_started":
            self.request_stop(name)

    def step(self, count: int) -> None:
        self.position = "checkpoint"
        if self.stack:
            name = self.stack[-1][0]
            if self.occurrences[name] == 1:
                self.checkpoints.add(name)
        super().step(count)


def stop_worker(fixture: str, phase: str, trigger: str) -> dict:
    from os_optics.local.json_api import run_project

    project = document(fixture)
    monitor = StopProbe(phase, trigger)
    with monitored(monitor):
        reply = run_project(project)
        returned_ns = time.perf_counter_ns()
    error_code = (reply.get("error") or {}).get("code")
    if not phase:
        if not reply["ok"]:
            raise RuntimeError(f"complete JSON API discovery run returned {error_code}")
        return {"phases": {name: name in monitor.checkpoints for name in monitor.occurrences}}

    record = reply.get("stopped") or {}
    execution = record.get("outcome", {}).get("execution", {})
    stop = record.get("stop", {})
    row = {"request": monitor.request, "stop": stop or None, "received_at": monitor.position if stop else None,
           "code": error_code, "outcome": execution.get("outcome"), "latency_ms": None}
    if monitor.request is None:
        row["error"] = "stop request was not triggered"
    elif (reply["ok"] or error_code != "RUN_STOPPED" or stop.get("cause") != STOP_CALLER
          or execution.get("outcome") != "CANCELLED" or "files" in reply):
        row["error"] = "expected caller RUN_STOPPED with CANCELLED execution and no run files"
    else:
        row["latency_ms"] = (returned_ns - monitor.requested_at_ns) / 1_000_000
    return row


def exercise_stops(fixtures: tuple[str, ...] = STOP_FIXTURES) -> dict:
    report = {"fixtures": {}, "phases": [], "errors": []}
    choices = {}
    with tempfile.TemporaryDirectory(prefix="bench_stops_") as temp:
        directory = Path(temp)
        for fixture in fixtures:
            try:
                discovery = worker_json(sys.executable, "--_stop-worker", fixture, "", "", directory=directory)
            except (OSError, RuntimeError) as exc:
                report["errors"].append(f"{fixture} discovery: {exc}")
                continue
            report["fixtures"][fixture] = {"phase_checkpoints": discovery["phases"],
                                           "sha256": digest((HERE / fixture / "project.json").read_bytes())}
            for phase, checkpoint in discovery["phases"].items():
                if phase not in choices or (checkpoint and not choices[phase][1]):
                    choices[phase] = fixture, checkpoint
        for phase in RUN_PHASES:
            row = {"phase": phase, "latency_ms": None}
            report["phases"].append(row)
            if phase not in choices:
                row["error"] = "phase not reached by any stop fixture"
                continue
            fixture, checkpoint = choices[phase]
            trigger = "phase_started" if checkpoint else "phase_entry"
            row.update(fixture=fixture, trigger=trigger)
            try:
                row.update(worker_json(sys.executable, "--_stop-worker", fixture, phase, trigger, directory=directory))
            except (OSError, RuntimeError) as exc:
                row["error"] = str(exc)
    report["errors"].extend(f"{row['phase']}: {row['error']}" for row in report["phases"] if "error" in row)
    return report


def stops_markdown(report: dict) -> str:
    lines = ["## Stop latency (request to JSON API reply)", "",
             "| phase | fixture | trigger | stopped in | received at | latency (ms) | status |",
             "|---|---|---|---|---|---|---|"]
    for row in report["phases"]:
        latency = "—" if row["latency_ms"] is None else f"{row['latency_ms']:.3f}"
        stopped_in = (row.get("stop") or {}).get("phase", "—")
        lines.append(f"| {row['phase']} | {row.get('fixture', '—')} | {row.get('trigger', '—')} | {stopped_in} | "
                     f"{row.get('received_at') or '—'} | {latency} | {row.get('error', row.get('code', '—'))} |")
    if report["errors"]:
        lines += ["", "Stop exercise errors:", *(f"- {error}" for error in report["errors"])]
    return "\n".join(lines) + "\n"


CANDIDATES = HERE / "candidates.json"


def candidate_documents(spec: dict) -> list[dict]:
    """The designs of one candidate set of ``candidates.json``: its base fixture with one component moved by each offset
    (``offsets_mm``, ``component``, ``axis``), or with one surface radius of a declared model set to each value
    (``radii_mm``, ``model``, ``surface``)."""

    base = document(spec["base"])
    candidates = []
    if "offsets_mm" in spec:
        for offset in spec["offsets_mm"]:
            candidate = copy.deepcopy(base)
            component = next(c for c in candidate["components"] if c["instance_id"] == spec["component"])
            component["nominal_pose"]["position_mm"][spec["axis"]] += offset
            candidates.append(candidate)
        return candidates
    for radius in spec["radii_mm"]:
        candidate = copy.deepcopy(base)
        model = next(m for m in candidate["optical_models"] if m["model_id"] == spec["model"])
        surface = next(s for s in model["model"]["surfaces"] if s["surface_id"] == spec["surface"])
        surface["radius_mm"] = radius
        candidates.append(candidate)
    return candidates


def parametric_loop(spec: dict) -> tuple[ParametricSession, list[dict]]:
    """A ``ParametricSession`` on the base of a candidate set, with the one variable the set varies, and the values of its
    candidates (``candidate_documents``' order)."""

    from os_optics.local import ParametricSession  # here, not at the top: see the TYPE_CHECKING import

    base = document(spec["base"])
    if "offsets_mm" in spec:
        position = next(c for c in base["components"] if c["instance_id"] == spec["component"])["nominal_pose"]["position_mm"]
        variable = {"pose_of": spec["component"], "axis": "xyz"[spec["axis"]]}
        values = [{"v": position[spec["axis"]] + offset} for offset in spec["offsets_mm"]]
    else:
        variable = f"optical_models/{spec['model']}/model/surfaces/{spec['surface']}/radius_mm"
        values = [{"v": float(radius)} for radius in spec["radii_mm"]]
    return ParametricSession(base, {"v": variable}, outputs=("readings",)), values


def bench_alternating(repeats: int) -> list[dict]:
    """Time A,B,A,B with the previous one-entry limit and the default. Verify the result JSON after timing."""
    spec = json.loads(CANDIDATES.read_text(encoding="utf-8"))["pose"]
    candidates = candidate_documents(spec)[:2]
    fresh = [EvaluationSession().evaluate(c).result.model_dump_json() for c in candidates]
    rows = []
    for settings in ({"identity_cache_size": 1}, {}):
        samples = []
        for _ in range(repeats):
            session = EvaluationSession(**settings)
            _ = session.build_id
            start = time.perf_counter()
            results = [session.evaluate(c).result for c in candidates * 2]
            samples.append(time.perf_counter() - start)
            if [r.model_dump_json() for r in results] != fresh * 2:
                raise MismatchError("alternating results differ from fresh results")
        rows.append({"identity_cache_size": session.state.identity_cache_size, "seconds": spread(samples),
                     "beam_traces": session.state.executions["beam_trace"]})
    return rows


def bench_candidates(name: str, spec: dict, repeats: int) -> dict:
    """The candidate set ``name`` (``spec``: one entry of ``candidates.json``) evaluated with ``readings`` in one session,
    ``repeats`` times, against the same designs through ``run_optical_project`` and through a ``ParametricSession``."""

    candidates = candidate_documents(spec)
    loops = []
    session = None
    evaluations: list = []
    held: list[int] = []
    first: list[float] = []
    later: list[float] = []
    for _ in range(repeats):
        session = EvaluationSession()
        evaluations, held = [], []
        t0 = time.perf_counter()
        for candidate in candidates:
            t1 = time.perf_counter()
            evaluations.append(session.evaluate(candidate, outputs=("readings",)))
            (later if evaluations[1:] else first).append(time.perf_counter() - t1)
            held.append(len(session._compiled))  # (the compiled elements the session holds; a count, read between candidates)
        loops.append(time.perf_counter() - t0)
    assert session is not None
    parametric_first: list[float] = []
    parametric_later: list[float] = []
    parametric = None
    for _ in range(repeats):
        parametric, values = parametric_loop(spec)
        for index, candidate in enumerate(values):
            t1 = time.perf_counter()
            evaluation = parametric.evaluate(candidate)
            (parametric_later if index else parametric_first).append(time.perf_counter() - t1)
            mine, theirs = evaluation.result.model_dump(mode="json"), evaluations[index].result.model_dump(mode="json")
            if evaluation.engine_input_hash != evaluations[index].engine_input_hash or mine != theirs:
                raise MismatchError(f"{name} candidate {index}: the ParametricSession evaluation differs from the session's")
    assert parametric is not None
    runs = []
    t0 = time.perf_counter()
    for candidate in candidates:
        runs.append(run_optical_project(candidate))
    through_runs = time.perf_counter() - t0
    for index, (evaluation, run) in enumerate(zip(evaluations, runs, strict=True)):
        check_retained(evaluation.results(), load_run(run), f"{name} candidate {index} of {spec['base']}")
    outcomes = sorted({execution_text(execution(run)) for run in runs})  # (one value when every run ended the same way)
    per = [loop / len(candidates) for loop in loops]
    return {"set": name, "candidates": len(candidates), "what": spec["what"],
            "session_readings_loop_s": spread(loops), "session_seconds_per_evaluation": spread(per),
            "session_evaluations_per_s": len(candidates) / statistics.median(loops),
            "run_optical_project_loop_s": through_runs, "run_optical_project_execution": outcomes,
            "run_optical_project_evaluations_per_s": len(candidates) / through_runs,
            "session_per_run_optical_project": statistics.median(per) / (through_runs / len(candidates)),
            "compiled_elements_held": held, "each_equals_its_run": True, "statistics": session.statistics(),
            "first_candidate_s": spread(first), "later_candidate_s": spread(later),
            "later_per_first": statistics.median(later) / statistics.median(first),
            "parametric_later_candidate_s": spread(parametric_later), "parametric_first_candidate_s": spread(parametric_first),
            "parametric_paths": parametric.statistics()["candidates"], "parametric_equals_session": True}


#: The analyses measured per fixture: (label, query, plane, request).
ANALYSES = {
    "double_gauss": (("imaging", "imaging", "image", None), ("imaging, convergence false", "imaging", "image", {"convergence": False}),
                     ("imaging, diffraction false", "imaging", "image", {"diffraction": False}),
                     ("imaging, both false", "imaging", "image", {"convergence": False, "diffraction": False}),
                     ("imaging, convergence false, launch_grid 128", "imaging", "image", {"convergence": False, "launch_grid": 128}),
                     ("ghosts", "ghosts", "image", None), ("ghosts, convergence false", "ghosts", "image", {"convergence": False})),
    "coherent_field": (("field", "field", "P", None), ("field, refinement false", "field", "P", {"refinement": False})),
}
ANALYSES["double_gauss_field"] = ANALYSES["double_gauss"]


def coherent_field_project() -> dict:
    """A sampled Gaussian field (w = 0.3 mm, 128 x 128 points of 0.02 mm, 633 nm, 1024 rays) and a plane 5 mm on in free space."""

    count, pitch, w = 128, 0.02, 0.3
    axis = [(i - 0.5 * (count - 1)) * pitch for i in range(count)]
    amplitude = [[math.sqrt(math.exp(-2.0 * (x ** 2 + y ** 2) / w ** 2)) for x in axis] for y in axis]
    source = {"instance_id": "S", "optical_role": "source", "custom_part": {"custom_part_key": "sampled", "description": "Sampled source."},
              "nominal_pose": {"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": [0.5, 0.5, 0.5, 0.5]},
              "source_model": {"model_kind": "SAMPLED_FIELD", "wavelength_nm": 633.0, "power_w": 0.001,
                               "grid": {"column_count": count, "row_count": count, "pitch_mm": [pitch, pitch]},
                               "amplitude": amplitude, "phase_rad": [[0.0] * count for _ in range(count)], "amplitude_unit": "RELATIVE",
                               "polarization": {"kind": "LINEAR", "angle_deg": 0.0}, "ray_sampling": {"sample_count": 1024, "seed": 0}}}
    plane = {"observation_id": "P", "pose": {"position_mm": [5.0, 0.0, 0.0], "quaternion_wxyz": [0.5, 0.5, 0.5, 0.5]},
             "aperture": {"shape": "circle", "radius_mm": 5.0}}
    return {"schema": "opensci.project", "project_schema_version": "2.0", "components": [source], "observations": [plane], "targets": []}


def _analysis(results, query: str, plane: str, request):
    return getattr(results, query)(plane, request)


def _comparable(doc) -> dict:
    dump = doc.model_dump(mode="json", by_alias=True)
    dump["identity"]["physical"].pop("run_result_hash")
    return dump


def bench_analyses(name: str, repeats: int, before: dict) -> dict:
    project = coherent_field_project() if name == "coherent_field" else document(name)
    t0 = time.perf_counter()
    complete = EvaluationSession().evaluate(project, outputs=("complete",))
    complete_s = time.perf_counter() - t0
    out: dict = {"fixture": name, "complete_s": complete_s, "complete_execution": execution(complete), "analyses": []}
    reference = {}
    for label, query, plane, request in ANALYSES[name]:
        seconds = []
        for _ in range(repeats):
            results = complete.results()
            t0 = time.perf_counter()
            doc = _analysis(results, query, plane, request)
            seconds.append(time.perf_counter() - t0)
        reference[label] = doc
        quantities = doc.quantities
        row = {"analysis": label, "request": request, "seconds": spread(seconds), "complete": doc.execution.complete,
               "quantities": len(quantities),
               "not_computed": sum(1 for q in quantities if q.state.value == "NOT_COMPUTED"),
               "convergence_checked": sum(1 for q in quantities if q.convergence is not None and q.convergence.method.value != "NONE")}
        if request is None and before.get(name, {}).get(query):
            row["before"] = spread(before[name][query])
        out["analyses"].append(row)
    if "imaging" in reference:
        session = EvaluationSession()
        t0 = time.perf_counter()
        readings = session.evaluate(project, outputs=("readings",))
        t1 = time.perf_counter()
        doc = readings.results().imaging("image")
        t2 = time.perf_counter()
        if _comparable(doc) != _comparable(reference["imaging"]):
            raise MismatchError(f"{name}: the imaging of a readings evaluation differs from the complete evaluation's")
        out["follow_up"] = {"readings_s": t1 - t0, "imaging_s": t2 - t1, "readings_plus_imaging_s": t2 - t0,
                            "complete_plus_imaging_s": complete_s + reference_seconds(out, "imaging"), "equals_complete": True}
    return out


def reference_seconds(out: dict, label: str) -> float:
    return next(row["seconds"]["median"] for row in out["analyses"] if row["analysis"] == label)


def analyses_markdown(rows: list[dict]) -> list[str]:
    fmt = lambda s: f"{s['median']:.3f} [{s['min']:.3f}..{s['max']:.3f}]"  # noqa: E731
    lines = ["Analyses on the results of a complete evaluation held in memory (s, median [min..max]); `before`: the same default "
             "request measured earlier (`--before`):", "",
             "| fixture | analysis | seconds | / default | before | quantities | not computed | convergence checked | analysis complete |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        default = {}
        for item in row["analyses"]:
            if item["request"] is None:
                default[item["analysis"].split(",")[0]] = item["seconds"]["median"]
            base = default.get(item["analysis"].split(",")[0])
            lines.append(f"| {row['fixture']} | {item['analysis']} | {fmt(item['seconds'])} | "
                         f"{item['seconds']['median'] / base:.2f} | {fmt(item['before']) if 'before' in item else ''} | "
                         f"{item['quantities']} | {item['not_computed']} | {item['convergence_checked']} | {item['complete']} |")
    lines += ["", "The complete evaluation held: "
              + "; ".join(f"{row['fixture']} {execution_text(row['complete_execution'])}" for row in rows)
              + ". A PARTIAL one stopped at the named budget: `complete + imaging s` follows that budget."]
    follow = [row for row in rows if "follow_up" in row]
    if follow:
        lines += ["", "Follow-up imaging without a complete evaluation (one session; the document equals the complete one's):", "",
                  "| fixture | readings s | imaging s | readings + imaging s | complete + imaging s |", "|---|---|---|---|---|"]
        for row in follow:
            f = row["follow_up"]
            lines.append(f"| {row['fixture']} | {f['readings_s']:.3f} | {f['imaging_s']:.3f} | {f['readings_plus_imaging_s']:.3f} | "
                         f"{f['complete_plus_imaging_s']:.3f} |")
    return lines + [""]


#: The fresh-process commands, timed by this process: (label, arguments after ``python -m os_optics``, the exit codes of a
#: finished command); ``{project}`` and ``{out}`` are filled per run. ``project run`` is the command that was profiled
#: reports; it exits 3 when the run is PARTIAL (double_gauss: its untraced-light probes reach ``max_trace_steps``). The
#: fixtures' targets pass, so 1 (also the exit of an uncaught exception) and 2 are failures here.
COMMANDS = (
    ("os-optics --version", ("--version",), (0,)),
    ("os-optics project run --out-dir D --pupil-rays NONE --ray-data summary",
     ("project", "run", "{project}", "--out-dir", "{out}", "--pupil-rays", "NONE", "--ray-data", "summary", "--progress", "none"),
     (0, 3)),
    ("os-optics project evaluate --outputs readings", ("project", "evaluate", "{project}", "--outputs", "readings", "--progress", "none"),
     (0,)),
)


def fresh_processes(name: str, runs: int, commands=COMMANDS) -> list[dict]:
    """Wall seconds of each of ``commands`` in a new Python process, ``runs`` times, on fixture ``name``. Raises
    ``RuntimeError`` when a command exits with a code it does not finish with."""

    rows = []
    for label, arguments, finished in commands:
        seconds = []
        for _ in range(runs):
            with tempfile.TemporaryDirectory(prefix="bench_evaluation_cli_") as directory:
                command = [sys.executable, "-m", "os_optics",
                           *(a.format(project=HERE / name / "project.json", out=Path(directory) / "run") for a in arguments)]
                t0 = time.perf_counter()
                reply = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
                seconds.append(time.perf_counter() - t0)
            if reply.returncode not in finished:
                raise RuntimeError(f"{' '.join(command)} exited {reply.returncode}: {reply.stderr[-2000:]}")
        rows.append({"fixture": name, "command": label, "seconds": spread(seconds)})
    return rows


def markdown(report: dict) -> str:
    lines = [f"# bench_evaluation -- os-optics {report['engine_version']}, Python {report['python']}, {report['platform']}",
             "", f"repeats per measurement: {report['repeats']} (median [min..max] s)", "",
             "| fixture | complete (evaluate) | complete execution | run_optical_project | readings | readings / complete | "
             "extend to plane_bounds | fresh complete | readings phases | complete Python alloc peak MiB | "
             "readings Python alloc peak MiB | run files bytes | write run files s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda s: f"{s['median']:.3f} [{s['min']:.3f}..{s['max']:.3f}]"  # noqa: E731
    for row in report["fixtures"]:
        ratio = row["readings"]["seconds"]["median"] / row["complete"]["seconds"]["median"]
        lines.append(f"| {row['fixture']} | {fmt(row['complete']['seconds'])} | {execution_text(row['complete']['execution'])} | "
                     f"{fmt(row['run_optical_project']['seconds'])} | "
                     f"{fmt(row['readings']['seconds'])} | {ratio:.3f} | {row['follow_up']['extend_to_plane_bounds_s']:.3f} | "
                     f"{row['follow_up']['fresh_complete_s']:.3f} | {', '.join(row['readings']['phases_entered'])} | "
                     f"{row['complete']['allocation_peak_bytes'] / 2**20:.1f} | {row['readings']['allocation_peak_bytes'] / 2**20:.1f} | "
                     f"{sum(row['run_files_bytes'].values())} | {fmt(row['write_s'])} |")
    lines += ["", "A PARTIAL complete evaluation stopped at the named budget: its time, and every ratio against it, follows "
              "that budget.",
              "Allocation peaks are of one evaluation in a session whose build id is already identified; identifying it "
              f"(`engine_build_id()`, once per session): {report['engine_build_id_allocation_peak_bytes'] / 2**20:.1f} MiB.",
              "Every row: the readings equal the complete run's (per plane: frame, arrivals, sampled light, coherent sums, "
              "traced power), readings extended to plane_bounds equals a fresh evaluation, and the extension's complete run "
              "writes the run files run_optical_project writes."]
    lines += ["", "| Double Gauss A,B,A,B | beam traces | readings loop s |", "|---|---|---|"]
    for row in report["alternating"]:
        lines.append(f"| identity_cache_size={row['identity_cache_size']} | {row['beam_traces']} | {fmt(row['seconds'])} |")
    lines += ["", "Candidate loops (readings in one session against run_optical_project per design; each candidate's "
              "readings equal its own run_optical_project run; compiled elements held: by the session after the first "
              "candidate and after the last):", "",
              "| set | designs | one session, loop s | evaluations / s | run_optical_project, loop s | "
              "run_optical_project execution | evaluations / s | "
              "session / run_optical_project per design | compiled elements held |", "|---|---|---|---|---|---|---|---|---|"]
    for c in report["candidates"].values():
        lines.append(f"| {c['set']}: {c['what']} | {c['candidates']} | {fmt(c['session_readings_loop_s'])} | "
                     f"{c['session_evaluations_per_s']:.1f} | {c['run_optical_project_loop_s']:.3f} | "
                     f"{', '.join(c['run_optical_project_execution'])} | "
                     f"{c['run_optical_project_evaluations_per_s']:.2f} | {c['session_per_run_optical_project']:.3f} | "
                     f"{c['compiled_elements_held'][0]} / {c['compiled_elements_held'][-1]} |")
    lines.append("")
    lines += ["", "Per candidate (s; the first candidate, then each later one; a ParametricSession over the same designs, its "
              "variable the moved position or the varied radius, each result equal to the session loop's):", "",
              "| set | first | later, each | later / first | ParametricSession first | ParametricSession later, each | "
              "ParametricSession paths |", "|---|---|---|---|---|---|---|"]
    for c in report["candidates"].values():
        paths = c["parametric_paths"]
        lines.append(f"| {c['set']} | {fmt(c['first_candidate_s'])} | {fmt(c['later_candidate_s'])} | {c['later_per_first']:.3f} | "
                     f"{fmt(c['parametric_first_candidate_s'])} | {fmt(c['parametric_later_candidate_s'])} | "
                     f"lowered {paths['lowered']}, reposed {paths['reposed']}, identical {paths['identical']} |")
    lines.append("")
    for c in report["candidates"].values():
        lines.append(f"Session statistics after the {c['set']} loop: `{json.dumps(c['statistics'], sort_keys=True)}`")
    lines.append("")
    lines += ["Fresh processes (wall seconds measured by the parent: interpreter start, imports and the command):", "",
              "| fixture | command | seconds |", "|---|---|---|"]
    for row in report["fresh_processes"]:
        lines.append(f"| {row['fixture']} | `{row['command']}` | {fmt(row['seconds'])} |")
    lines += ["", "Phases of a complete evaluation (median s; untraced_light: its probe traces, against the readings "
              "evaluation's median):", ""]
    for row in report["fixtures"]:
        phases = row["complete"]["phases"]
        probes = (f" (untraced_light / readings {phases['untraced_light']['median'] / row['readings']['seconds']['median']:.1f})"
                  if "untraced_light" in phases and row["readings"]["seconds"]["median"] > 0.0 else "")
        lines.append(f"- {row['fixture']}: " + ", ".join(f"{p} {v['median']:.3f}" for p, v in sorted(phases.items(), key=lambda kv: -kv[1]["median"]))
                     + probes)
    lines += ["", "Executions per capability, one complete evaluation: "
              + "; ".join(f"{row['fixture']}: {json.dumps(row['complete']['executions'], sort_keys=True)}" for row in report["fixtures"])]
    return "\n".join(lines) + "\n"


def write_report(args: argparse.Namespace, report: dict, text: str) -> None:
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    if args.markdown:
        Path(args.markdown).write_text(text, encoding="utf-8")
    print(text)


def analysis_calls(gauss):
    """Small analysis workloads, sharing the regression suite's explicit inputs. Setup is outside the timer."""
    sys.path.insert(0, str(HERE.parents[1] / "tests"))
    try:
        import cold_stop_cases as cold
        import sensor_imaging_cases as sensor
        import test_cavity_analysis as cavity
        import test_detector_response as detector
        import test_focal_field as focus
        import test_modulator_run as modulator
        import test_pupil_field as pupil
        import test_thermal_sweep as thermal
        from through_focus_cases import COARSE
    finally:
        sys.path.pop(0)

    from os_optics.results.cold_stop import cold_stop
    from os_optics.results.sensor_imaging import sensor_imaging

    field = identified_session().evaluate(coherent_field_project()).results()
    dmd = modulator.native_project("modulator.dmd_tilt", modulator.DMD_PARAMETERS,
                                   {"kind": "UNIFORM", "content": "BINARY", "value": "1"})
    device = identified_session().evaluate(dmd).results()
    singlet = thermal.singlet_project()
    temperatures = thermal.request((0.0, 20.0, 60.0), "L", expansion={"material_cte_per_K": {thermal.CROWN: thermal.CTE[thermal.CROWN]},
                                                                    "mount_cte_per_K": thermal.BARREL})
    mirrors = cavity.two_mirror_cavity("100", "100", 50.0)
    sensor_lens = sensor.asymmetric()
    sensor_request = sensor.ask((0, 0), (5, 0), samples=(33, 65))
    irradiance = detector.uniform_map(0.001)
    return {
        "imaging": lambda: gauss.imaging("image", COARSE),
        "through_focus_imaging": lambda: gauss.through_focus_imaging("image", {"focus_offsets_mm": [-0.04, 0, 0.04], "imaging": COARSE}),
        "sensor_imaging": lambda: sensor_imaging(sensor_lens, sensor_request),
        "cold_stop": lambda: cold_stop(cold.dewar(), cold.ask()),
        "ghosts": lambda: gauss.ghosts("image", {"convergence": False}),
        "field": lambda: field.field("P"),
        "focal_field": lambda: focus.focal_field(focus.request(output={"samples": 9})),
        "modulator_field": lambda: device.modulator_field("M", {"output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": 1}}),
        "pupil_field": lambda: pupil.pupil_field(pupil.request(pixels=64, fft=256)),
        "irradiance_map": lambda: field.irradiance_map("P", samples=41),
        "detector_response": lambda: detector.detector_response(irradiance, detector.FULL),
        "cavity": lambda: cavity.cavity_analysis(mirrors, {"components": ["M1", "M2"], "wavelength_nm": 1064.0}),
        "paraxial": lambda: thermal.paraxial_analysis(singlet, {"components": ["L"], "wavelength_nm": thermal.WAVELENGTH}),
        "thermal": lambda: thermal.thermal_sweep(singlet, temperatures),
    }


def descriptor_costs(repeats: int) -> dict:
    """Wall milliseconds per selection (including required work), analysis on a prepared input, or write."""
    from os_optics.evaluation.capabilities import LOCAL, PRESETS, level_capabilities
    from os_optics.local import json_api

    json_api.install_catalog((HERE.parents[1] / "tests/fixtures/catalog/test_optical_catalog.v2.json").read_bytes())
    discovery = len(json.dumps(json_api.capabilities()).encode())
    gauss = document("double_gauss")
    project = identified_session().evaluate(gauss, outputs="complete")
    rows = {}

    def add(name, samples):
        rows[name] = spread([1000 * s for s in samples])
        print(name, rows[name]["median"], file=sys.stderr, flush=True)

    for name, call in analysis_calls(project.results()).items():
        samples = []
        for _ in range(repeats):
            seconds, value, _ = timed(call)
            if isinstance(value, dict) and value.get("status") == "UNAVAILABLE":
                raise MismatchError(f"{name} unavailable: {value.get('reason')}")
            samples.append(seconds)
        add(name, samples)
    add("run_files", write_seconds(project.run(), repeats))
    for name in (*[row.id for row in level_capabilities(LOCAL)], *PRESETS):
        candidate = document("emitter") if name == "secondary_rays" else gauss
        samples = []
        for _ in range(repeats):
            session = identified_session()
            seconds, value, _ = timed(lambda: session.evaluate(candidate, outputs=(name,)))
            if name not in PRESETS and name not in value.executed:
                raise MismatchError(f"{name} did not execute")
            samples.append(seconds)
        add(name, samples)
    return {"capabilities_bytes": discovery, "milliseconds": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--costs", action="store_true", help="measure descriptor costs only (test extra required)")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--fixtures", default=",".join(FIXTURES))
    parser.add_argument("--candidates", default=str(CANDIDATES), help="the candidate sets (default: benchmarks/evaluation/candidates.json)")
    parser.add_argument("--cold-runs", type=int, default=3, help="runs of each fresh-process command, on the first fixture")
    parser.add_argument("--json")
    parser.add_argument("--markdown")
    parser.add_argument("--analyses", action="store_true", help="also run the analyses section")
    parser.add_argument("--analyses-only", action="store_true", help="run the analyses section alone")
    parser.add_argument("--analyses-fixtures", default=",".join(ANALYSES), help="the fixtures of the analyses section")
    parser.add_argument("--before", help="earlier timings of the default analyses: {fixture: {analysis: [seconds, ...]}}")
    parser.add_argument("--compare", metavar="BASE_PYTHON", help="compare with an Engine installed in a separate venv")
    parser.add_argument("--exercise-stops", action="store_true", help="also time caller cancellation in each complete run phase")
    parser.add_argument("--_compare-worker", metavar="WORKLOAD", help=argparse.SUPPRESS)
    parser.add_argument("--_stop-worker", nargs=3, metavar=("FIXTURE", "PHASE", "TRIGGER"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args._compare_worker:
        workload = json.loads(Path(args._compare_worker).read_bytes())
        print(json.dumps(comparison_worker(workload), allow_nan=False))
        return 0
    if args._stop_worker:
        print(json.dumps(stop_worker(*args._stop_worker), allow_nan=False))
        return 0
    fixtures = args.fixtures.split(",")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.costs:
        report = descriptor_costs(args.repeats)
        lines = [f"capabilities() bytes: {report['capabilities_bytes']}", "", "| selection | median ms |", "|---|---:|"]
        lines.extend(f"| {name} | {s['median']:.3f} |" for name, s in report["milliseconds"].items())
        write_report(args, report, "\n".join(lines))
        return 0
    if args.compare:
        if args.analyses or args.analyses_only or args.before or args.exercise_stops:
            parser.error("--compare benchmarks fixture evaluations only")
        if len(fixtures) != len(set(fixtures)) or set(fixtures) - set(FIXTURES + ON_REQUEST_FIXTURES):
            parser.error("--compare requires distinct named evaluation fixtures")
        report = compare(args.compare, fixtures, args.repeats)
        write_report(args, report, comparison_markdown(report))
        return {"pass": 0, "regression": 1, "invalid": 2}[report["status"]]
    report = {"engine_version": __version__, "python": platform.python_version(), "platform": platform.platform(),
              "processor": platform.processor(), "repeats": args.repeats, "fixtures": [], "fresh_processes": []}
    before = json.loads(Path(args.before).read_text(encoding="utf-8")) if args.before else {}
    try:
        if not args.analyses_only:
            report["engine_build_id_allocation_peak_bytes"] = allocation_peak(engine_build_id)
            for name in fixtures:
                report["fixtures"].append(bench_fixture(name, args.repeats))
                print(f"{name}: done", file=sys.stderr, flush=True)
            report["alternating"] = bench_alternating(args.repeats)
            sets = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
            report["candidates"] = {name: bench_candidates(name, spec, args.repeats) for name, spec in sets.items()}
            report["fresh_processes"] = fresh_processes(fixtures[0], args.cold_runs) if args.cold_runs > 0 else []
            report["configurations"] = bench_configurations(args.repeats)
        if args.analyses or args.analyses_only:
            report["analyses"] = []
            for name in args.analyses_fixtures.split(","):
                report["analyses"].append(bench_analyses(name, args.repeats, before))
                print(f"analyses {name}: done", file=sys.stderr, flush=True)
    except MismatchError as exc:
        print(f"MISMATCH: {exc}", file=sys.stderr)
        return 1
    if args.analyses_only:
        text = "\n".join([f"# bench_evaluation analyses -- os-optics {report['engine_version']}, Python {report['python']}, {report['platform']}", "",
                          f"repeats per measurement: {report['repeats']}", ""]) + "\n"
    else:
        text = markdown(report) + configurations_markdown(report["configurations"])
    if "analyses" in report:
        text += "\n" + "\n".join(analyses_markdown(report["analyses"])) + "\n"
    if args.exercise_stops:
        report["stops"] = exercise_stops()
        text += "\n" + stops_markdown(report["stops"])
    write_report(args, report, text)
    return 1 if report.get("stops", {}).get("errors") else 0


# ------------------------------------------------------------------------------------------------------ configurations
# A Project with configurations (tests/fixtures/configurations/zoom_35_70_105.json: a three-group zoom of ideal thin lenses,
# configurations wide / mid / tele). ``run_configured_project`` runs them through one evaluation session -- one lowering
# per configuration, before anything is traced, each element compiled once, the Engine build identified once -- against
# the same work done configuration by configuration: every configuration lowered (``lower_project``), then each run with
# ``run_optical_project`` (its own session: lowered again, compiled again, the build identified again). It asserts that
# each configuration's run files are byte-identical either way.

CONFIGURED = HERE.parent.parent / "tests" / "fixtures" / "configurations" / "zoom_35_70_105.json"


def bench_configurations(repeats: int) -> dict:
    from os_optics.local import ProjectDocumentV2, lower_project, run_configured_project
    from os_optics.local.configurations import configurations_run_files

    data = CONFIGURED.read_bytes()
    project = ProjectDocumentV2.model_validate_json(data)
    ids = [c.configuration_id for c in project.configurations]

    def separately() -> dict:
        for cid in ids:  # (every configuration lowered before any is traced)
            lower_project(project.configured(cid))
        return {cid: run_artifact_files(run_optical_project(project.configured(cid))) for cid in ids}

    shared, apart = [], []
    files = alone = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        files = configurations_run_files(run_configured_project(data))
        shared.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        alone = separately()
        apart.append(time.perf_counter() - t0)
    assert files is not None and alone is not None
    for cid in ids:
        prefix = f"configurations/{cid}/"
        mine = {name[len(prefix):]: value for name, value in files.items() if name.startswith(prefix)}
        if mine != alone[cid]:
            raise MismatchError(f"configuration {cid}: the run of configurations wrote other files than its own run")
    return {"fixture": CONFIGURED.name, "configurations": ids, "run_configured_project_s": spread(shared),
            "lowered_then_run_separately_s": spread(apart), "run_files_bytes": sum(len(v) for v in files.values()),
            "files_equal": True}


def configurations_markdown(row: dict) -> str:
    fmt = lambda s: f"{s['median']:.3f} [{s['min']:.3f}..{s['max']:.3f}]"  # noqa: E731
    return "\n".join([
        "", f"Configurations ({row['fixture']}: {', '.join(row['configurations'])}; run files byte-identical either way):", "",
        "| run | seconds (with run files) |", "|---|---|",
        f"| run_configured_project (one session) | {fmt(row['run_configured_project_s'])} |",
        f"| each lowered, then run_optical_project each | {fmt(row['lowered_then_run_separately_s'])} |", ""])


if __name__ == "__main__":
    raise SystemExit(main())
