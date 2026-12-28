"""The selective-evaluation benchmark (``benchmarks/bench_evaluation.py``) and its fixtures stay usable.

The benchmark measures time and is not run here at its size. These tests run the whole benchmark (``main``) with one
repeat on small inputs -- the branching fixture, two-design candidate sets on the emitter fixture, the configurations and
the ``coherent_field`` analyses -- so its comparisons of fixtures, candidates and configurations and its report writer
run; they run one fresh-process command and check that an unexpected exit code stops the benchmark; they evaluate every
fixture it ships and check its candidate sets and that its comparison catches a difference. The fresh processes of
``project run`` and ``project evaluate`` and the analyses of the double Gauss fixtures, with their comparison of a
follow-up imaging, run only in a measurement.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from os_optics.local import EvaluationSession, run_optical_project
from os_optics.results import load_run

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_evaluation.py"


def _benchmark(script=SCRIPT):
    spec = importlib.util.spec_from_file_location(script.stem, script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BENCH = _benchmark()
BATCH = _benchmark(SCRIPT.with_name("bench_evaluation_batch.py"))

#: Two-design candidate sets on the emitter fixture (a declared biconvex lens ``L`` placed as component ``LENS``).
SMALL_CANDIDATES = {
    "pose": {"base": "emitter", "component": "LENS", "axis": 0, "offsets_mm": [0.0, 0.1], "what": "the lens moved"},
    "prescription": {"base": "emitter", "model": "L", "surface": "S1", "radii_mm": ["60", "61"], "what": "a radius varied"},
    "identical": {"base": "emitter", "component": "LENS", "axis": 0, "offsets_mm": [0.0, 0.0], "what": "the design twice"},
}


def test_the_whole_benchmark_runs_on_small_inputs_and_writes_its_report(tmp_path):
    candidates = tmp_path / "candidates.json"
    candidates.write_text(json.dumps(SMALL_CANDIDATES), encoding="utf-8")
    report_json, report_md = tmp_path / "bench.json", tmp_path / "bench.md"

    code = BENCH.main(["--repeats", "1", "--fixtures", "branching", "--candidates", str(candidates), "--cold-runs", "0",
                       "--analyses", "--analyses-fixtures", "coherent_field", "--json", str(report_json),
                       "--markdown", str(report_md)])

    assert code == 0  # 1 on any MismatchError the benchmark raises
    report = json.loads(report_json.read_text(encoding="utf-8"))
    (row,) = report["fixtures"]
    follow = row["follow_up"]
    assert follow["extension_equals_fresh"] and follow["run_files_equal"]
    assert "plane_bounds" in follow["extension_executed"] and "beam_trace" in follow["extension_reused"]
    assert "untraced_light" not in row["readings"]["executions"]
    assert row["write_s"]["n"] == 1 and sum(row["run_files_bytes"].values()) > 0
    assert 0 < row["readings"]["allocation_peak_bytes"] < row["complete"]["allocation_peak_bytes"]
    assert row["complete"]["execution"] == {"outcome": "COMPLETED", "termination": "COMPLETED", "exhausted": []}

    assert [row["beam_traces"] for row in report["alternating"]] == [4, 2]
    pose, prescription = report["candidates"]["pose"], report["candidates"]["prescription"]
    for loop in (pose, prescription):
        assert loop["candidates"] == 2 and loop["each_equals_its_run"]
        assert loop["session_evaluations_per_s"] > 0 and loop["session_per_run_optical_project"] > 0
        assert loop["run_optical_project_execution"] == ["COMPLETED"]  # (the runs the session loop is divided by)
    held = pose["compiled_elements_held"][0]
    assert held > 0
    # (the prescription loop keeps the first candidate's elements with the second's: os-optics#201)
    assert pose["compiled_elements_held"] == [held, held] and prescription["compiled_elements_held"] == [held, 2 * held]
    assert pose["statistics"]["compiled_elements"] == held and pose["statistics"]["reused_elements"] == held
    assert prescription["statistics"]["compiled_elements"] == 2 * held and prescription["statistics"]["reused_elements"] == 0
    identical = report["candidates"]["identical"]
    assert identical["candidates"] == 2 and identical["each_equals_its_run"] and identical["parametric_equals_session"]
    assert identical["statistics"]["executions"]["ray_paths"] == identical["statistics"]["executions"]["model_scope"] == 1
    assert identical["first_candidate_s"]["n"] == identical["later_candidate_s"]["n"] == 1 and identical["later_per_first"] > 0
    assert identical["parametric_paths"] == {"evaluated": 2, "lowered": 1, "reposed": 0, "identical": 1}
    assert pose["parametric_paths"] == {"evaluated": 2, "lowered": 1, "reposed": 1, "identical": 0}
    assert prescription["parametric_paths"] == {"evaluated": 2, "lowered": 2, "reposed": 0, "identical": 0}

    assert report["configurations"]["files_equal"]
    (analyses,) = report["analyses"]
    assert [(a["analysis"], a["complete"]) for a in analyses["analyses"]] == [("field", True), ("field, refinement false", True)]
    # (the outcome of the complete evaluation the analyses are run on, apart from each analysis document's own)
    assert analyses["complete_execution"] == {"outcome": "COMPLETED", "termination": "COMPLETED", "exhausted": []}

    text = report_md.read_text(encoding="utf-8")
    assert "| branching |" in text and "| COMPLETED |" in text
    assert "| pose: the lens moved | 2 |" in text and "| prescription: a radius varied | 2 |" in text
    assert f"| {held} / {held} |" in text
    assert "\n\nConfigurations (" in text and "\n\nAnalyses on the results" in text
    assert "| run_optical_project execution |" in text and "| analysis complete |" in text
    assert "The complete evaluation held: coherent_field COMPLETED." in text


def test_published_batch_distributions_follow_the_raw_pairs():
    report = json.loads(BENCH.CANDIDATES.with_name("batch-samples.json").read_bytes())
    repeats = report["repeats"]
    assert len(report["orders"]) == repeats > 1
    assert {row["set"] for row in report["rows"]} == {"pose", "prescription", "identical", "mixed"}
    sizes = {row["candidates"] for row in report["rows"] if row["set"] == "mixed"}
    assert len(sizes) > 1
    for n in sizes:
        assert {r["sources"] for r in report["rows"] if r["set"] == "mixed" and r["candidates"] == n} == {1, 2}
    for row in report["rows"]:
        n = row["candidates"]
        for mode in ("batch", "serial"):
            sample = row[mode]
            times = sample["seconds"]
            assert len(times) == len(sample["cpu_seconds"]) == repeats and min(times) > 0
            assert sample["paths"]["evaluated"] == n
            assert sample["wall_seconds"] == BENCH.spread(times)
            assert sample["seconds_per_candidate"] == BENCH.spread([t / n for t in times])
            assert sample["candidates_per_s"] == BENCH.spread([n / t for t in times])
        pairs = zip(row["batch"]["seconds"], row["serial"]["seconds"], strict=True)
        assert row["batch_per_serial"] == BENCH.spread([batch / serial for batch, serial in pairs])


def test_batch_distributions_cover_both_design_sizes_and_the_same_candidates_in_both_orders(tmp_path, monkeypatch):
    candidates = tmp_path / "candidates.json"
    candidates.write_text(json.dumps(SMALL_CANDIDATES), encoding="utf-8")
    monkeypatch.setattr(BENCH, "CANDIDATES", candidates)
    report_json, report_md = tmp_path / "batch.json", tmp_path / "batch.md"
    assert BATCH.main(["--sizes", "6", "--repeats", "2", "--json", str(report_json), "--markdown", str(report_md)]) == 0
    report = json.loads(report_json.read_bytes())
    assert report["orders"] == [["serial", "batch"], ["batch", "serial"]]
    pose, prescription, identical, single, double = report["rows"]
    assert [row["distinct_inputs"] for row in report["rows"]] == [2, 2, 1, 6, 6]
    assert pose["batch"]["paths"]["reposed"] == 1 and prescription["batch"]["paths"]["lowered"] == 2
    assert identical["batch"]["paths"]["identical"] == 1
    assert [(row["sources"], row["components"]) for row in (single, double)] == [(1, 2), (2, 3)]
    for row in (single, double):
        assert row["batch"]["paths"] == {"evaluated": 6, "lowered": 3, "reposed": 3, "identical": 0}
        assert row["serial"]["paths"]["lowered"] == 6
        assert f"| mixed | {row['fixture']} | {row['sources']} | 6 |" in report_md.read_text(encoding="utf-8")
    for row in report["rows"]:
        n = row["candidates"]
        assert len(row["ordered_results_sha256"]) == len(row["input_sha256"]) == 64
        for mode in ("batch", "serial"):
            samples = row[mode]
            assert len(samples["seconds"]) == len(samples["cpu_seconds"]) == 2
            assert samples["wall_seconds"] == BENCH.spread(samples["seconds"])
            assert samples["seconds_per_candidate"] == BENCH.spread([s / n for s in samples["seconds"]])
            assert samples["candidates_per_s"] == BENCH.spread([n / s for s in samples["seconds"]])
        paired = zip(row["batch"]["seconds"], row["serial"]["seconds"], strict=True)
        assert row["batch_per_serial"] == BENCH.spread([b / s for b, s in paired])


@pytest.mark.parametrize("problem", ["reordered", "missing", "changed_result", "partial"])
def test_batch_benchmark_rejects_an_incorrect_or_incomplete_sample(problem, tmp_path, monkeypatch):
    candidates = tmp_path / "candidates.json"
    candidates.write_text(json.dumps({"pose": SMALL_CANDIDATES["pose"]}), encoding="utf-8")
    monkeypatch.setattr(BENCH, "CANDIDATES", candidates)
    original = BATCH.ParametricSession.evaluate_batch

    def broken(session, values):
        results = original(session, values)
        if problem == "changed_result":
            results[0] = SimpleNamespace(engine_input_hash=results[0].engine_input_hash, result=results[1].result)
            return results
        if problem == "partial":
            monkeypatch.setattr(BENCH, "execution", lambda ev: {"outcome": "PARTIAL", "exhausted": ["max_paths"]})
            return results
        return results[::-1] if problem == "reordered" else results[:-1]

    monkeypatch.setattr(BATCH.ParametricSession, "evaluate_batch", broken)
    output = tmp_path / "report.json"
    assert BATCH.main(["--sizes", "6", "--repeats", "1", "--json", str(output)]) == 1
    assert not output.exists()


@pytest.mark.parametrize("args", [["--sizes", "3"], ["--sizes", "7"], ["--sizes", "6", "6"], ["--repeats", "0"]])
def test_batch_grid_requires_whole_distinct_sweeps_and_positive_repeat_count(args):
    with pytest.raises(SystemExit) as error:
        BATCH.main(args)
    assert error.value.code == 2


def test_a_fresh_process_that_exits_otherwise_than_its_command_finishes_stops_the_benchmark():
    assert [(label, finished) for label, _arguments, finished in BENCH.COMMANDS] == [
        ("os-optics --version", (0,)),
        ("os-optics project run --out-dir D --pupil-rays NONE --ray-data summary", (0, 3)),  # 3: a PARTIAL run
        ("os-optics project evaluate --outputs readings", (0,)),
    ]
    (row,) = BENCH.fresh_processes("branching", 1, commands=BENCH.COMMANDS[:1])
    assert row["command"] == "os-optics --version" and row["seconds"]["n"] == 1

    expected_partial = ("os-optics --version", ("--version",), (3,))
    with pytest.raises(RuntimeError, match="--version exited 0"):
        BENCH.fresh_processes("branching", 1, commands=(expected_partial,))


def _comparison_samples(ratios):
    execution = {"outcome": "COMPLETED", "termination": "COMPLETED", "limits": {"max_trace_steps": 2048},
                 "exhausted_by_phase": {"untraced_light": ["max_trace_steps"]}}
    return {scope: {"seconds": [seconds * 10], "execution": [copy.deepcopy(execution)], "phase_seconds": {"trace": [0.01]}}
            for scope, seconds in zip(BENCH.SCOPES, ratios, strict=True)}


def test_comparison_uses_interleaved_workers_and_writes_results_before_failing(tmp_path, monkeypatch):
    calls = []
    base_python = tmp_path / "base-python"
    report_file = tmp_path / "compare.json"
    report_md = tmp_path / "compare.md"
    head_ratios = [(1.12, 1.00, 2.00, 1.10), (1.00, 1.13, 2.00, 1.12), (1.11, 1.00, 2.00, 1.13)]
    for expected in ("regression", "invalid"):
        calls.clear()

        def worker(python, mode, workload_path, *, directory, env):
            assert mode == "--_compare-worker" and BENCH.THREAD_ENV.items() <= env.items()
            assert env["OPENSCI_CATALOG_CHECK_INTERVAL"] == "0"
            assert Path(env["OPENSCI_CATALOG_DIR"]).parent == directory
            assert Path(workload_path).parent == directory
            workload = json.loads(Path(workload_path).read_bytes())
            assert workload["repeats"] == 1 and tuple(workload["scopes"]) == BENCH.SCOPES
            is_head = python != str(base_python)
            calls.append("head" if is_head else "base")
            pair = (len(calls) - 1) // 2
            if expected == "invalid" and len(calls) == 2:
                raise RuntimeError("worker timed out")
            dependencies = {"numpy": "2"} if expected == "invalid" and is_head else {"numpy": "1"}
            samples = _comparison_samples(head_ratios[pair] if is_head else (1, 1, 1, 1))
            if is_head:
                samples["complete"]["phase_seconds"]["targets"] = [0.0021]
            return {"environment": {"engine_build_id": python, "python": "3.13", "implementation": "CPython",
                                    "architecture": "arm64", "dependencies": dependencies},
                    "prefix": python, "python_executable": python, "engine_package": python, "pid": len(calls),
                    "fixture_sha256": {n: BENCH.digest(s.encode("utf-8")) for n, s in workload["projects"].items()},
                    "threads": BENCH.THREAD_ENV, "fixtures": {"branching": samples}}

        monkeypatch.setattr(BENCH, "worker_json", worker)
        code = BENCH.main(["--compare", str(base_python), "--fixtures", "branching", "--repeats", "1",
                           "--json", str(report_file), "--markdown", str(report_md)])
        assert calls == ["base", "head", "head", "base", "base", "head"]
        report = json.loads(report_file.read_bytes())
        assert report["status"] == expected
        complete, readings, wrapper, write = report["rows"]
        assert write["gated"] and write["scope"] == "write_run_files"
        assert not readings["regression"] and not wrapper["gated"] and not wrapper["regression"]
        text = report_md.read_text(encoding="utf-8")
        if expected == "regression":
            assert write["regression"] and write["over_threshold"] == 2
            assert code == 1 and complete["regression"] and wrapper["over_threshold"] == 3
            assert complete["pairs"][0]["phases"]["targets"]["base"] is None
            assert "absent" in text and "diagnostic" in text
            assert "10000.000 → 11200.000 ms (+12.00%)" in text
        else:
            assert code == 2 and "timed out" in text and "dependency versions differ" in text
            assert "head" in report["pairs"][1]


def test_comparison_gate_uses_each_row_and_strict_threshold():
    report = {"repeats": 1, "fixture_sha256": {"branching": "digest"}, "pairs": [], "errors": []}
    for number, ratios in enumerate([(1.18, 1.00, 1.6, 1.10), (1.10, 1.19, 1.6, 1.10), (1.02, 1.00, 1.6, 1.11)], 1):
        report["pairs"].append({"number": number, "base": {"fixtures": {"branching": _comparison_samples((1, 1, 1, 1))}},
                                "head": {"fixtures": {"branching": _comparison_samples(ratios)}}})
    complete, readings, diagnostic, write = BENCH.comparison_rows(report)
    assert write["over_threshold"] == 1 and not write["regression"]
    assert [row["over_threshold"] for row in (complete, readings, diagnostic)] == [1, 1, 3]
    assert all(not row["regression"] for row in (complete, readings, diagnostic))
    assert report["errors"] == []
    samples = report["pairs"][0]["head"]["fixtures"]["branching"]
    samples["complete"]["execution"][0]["exhausted_by_phase"] = {"primary": ["max_trace_steps"]}
    samples["readings"]["seconds"] = [float("nan")]
    del samples["run_optical_project"]
    BENCH.comparison_rows(report)
    assert any("effective budgets or settings differ" in e for e in report["errors"])
    assert any("invalid timing samples" in e for e in report["errors"])
    assert any("run_optical_project" in e for e in report["errors"])


def test_worker_reports_nonzero_exit_and_timeout(tmp_path, monkeypatch):
    def failed(command, **kw):
        assert command[:2] == [sys.executable, "-I"]
        assert kw["cwd"] == tmp_path
        return subprocess.CompletedProcess(command, 3, stdout="", stderr="worker error")

    monkeypatch.setattr(BENCH.subprocess, "run", failed)
    with pytest.raises(RuntimeError, match="worker exited 3: worker error"):
        BENCH.worker_json(sys.executable, "--_compare-worker", "input", directory=tmp_path)

    def timed_out(command, **kw):
        raise subprocess.TimeoutExpired(command, kw["timeout"])

    monkeypatch.setattr(BENCH.subprocess, "run", timed_out)
    with pytest.raises(RuntimeError, match="timed out"):
        BENCH.worker_json(sys.executable, "--_compare-worker", "input", directory=tmp_path)


@pytest.mark.parametrize(("phase", "trigger", "stopped_in", "received_at"), [
    ("trace", "phase_started", "trace", "checkpoint"),
    ("reply", "phase_entry", "reply", "phase_entry"),
    ("preflight", "phase_started", "trace", "phase_entry"),
])
def test_stop_measures_from_request_to_real_json_api_reply(phase, trigger, stopped_in, received_at):
    row = BENCH.stop_worker("branching", phase, trigger)
    assert "error" not in row
    assert row["code"] == "RUN_STOPPED" and row["outcome"] == "CANCELLED" and row["latency_ms"] >= 0
    assert row["request"]["phase"] == phase and row["request"]["occurrence"] == 1
    assert row["request"]["trigger"] == trigger
    assert row["stop"]["phase"] == stopped_in and row["stop"]["cause"] == "CALLER"
    assert row["received_at"] == received_at
    if phase == "preflight":
        assert row["request"]["estimate_stage"] == "before_trace"


def test_stop_rejects_other_causes(monkeypatch):
    from os_optics.local import json_api

    real_run = json_api.run_project

    def resource_stop(project):
        return real_run(project, resource_limits={"max_artifact_mib": 1})

    monkeypatch.setattr(json_api, "run_project", resource_stop)
    row = BENCH.stop_worker("double_gauss_field", "reply", "phase_entry")
    assert row["stop"]["cause"] == "ARTIFACT_LIMIT"
    assert row["latency_ms"] is None and "error" in row


def test_exercise_stops_reports_missing_phases_and_worker_failures(monkeypatch):
    def worker(_python, _mode, _fixture, phase, _trigger, **kw):
        if not phase:
            return {"phases": {"trace": True}}
        raise RuntimeError("worker timed out")

    monkeypatch.setattr(BENCH, "worker_json", worker)
    report = BENCH.exercise_stops(("branching",))
    assert [row["phase"] for row in report["phases"]] == list(BENCH.RUN_PHASES)
    assert all(row["latency_ms"] is None for row in report["phases"])
    assert "trace: worker timed out" in report["errors"]
    assert "reply: phase not reached by any stop fixture" in report["errors"]


def test_the_field_of_a_readings_evaluation_equals_the_complete_run_s():
    project = BENCH.coherent_field_project()
    readings = EvaluationSession().evaluate(project, outputs=("readings",))
    complete = load_run(run_optical_project(project))

    assert readings.result.evaluation is not None
    for request in (None, {"refinement": False}):
        assert BENCH._comparable(readings.results().field("P", request)) == BENCH._comparable(complete.field("P", request))


@pytest.mark.parametrize("name", BENCH.FIXTURES + BENCH.ON_REQUEST_FIXTURES)
def test_every_fixture_evaluates_its_readings_without_the_plane_bounds(name):
    session = EvaluationSession()
    evaluation = session.evaluate(BENCH.document(name), outputs=("readings",))

    executions = session.statistics()["executions"]
    assert "untraced_light" not in executions and "plane_bounds" not in executions
    monitors = evaluation.results().monitors()
    assert monitors and all(m["quantity_state"] in ("NOT_COMPUTED", "OUT_OF_MODEL_SCOPE") for m in monitors)


def test_the_pose_set_moves_one_component_of_its_base():
    spec = json.loads(BENCH.CANDIDATES.read_text(encoding="utf-8"))["pose"]
    base = BENCH.document(spec["base"])
    candidates = BENCH.candidate_documents(spec)

    assert len(candidates) == len(spec["offsets_mm"]) > 1
    position = next(c for c in base["components"] if c["instance_id"] == spec["component"])["nominal_pose"]["position_mm"]
    for offset, candidate in zip(spec["offsets_mm"], candidates, strict=True):
        moved = next(c for c in candidate["components"] if c["instance_id"] == spec["component"])
        assert moved["nominal_pose"]["position_mm"][spec["axis"]] == position[spec["axis"]] + offset
        rest = [c for c in candidate["components"] if c["instance_id"] != spec["component"]]
        assert rest == [c for c in base["components"] if c["instance_id"] != spec["component"]]
        assert candidate["optical_models"] == base["optical_models"]


def test_the_prescription_set_changes_one_radius_of_its_base():
    spec = json.loads(BENCH.CANDIDATES.read_text(encoding="utf-8"))["prescription"]
    base = BENCH.document(spec["base"])
    candidates = BENCH.candidate_documents(spec)

    assert len(candidates) == len(set(spec["radii_mm"])) > 1
    for radius, candidate in zip(spec["radii_mm"], candidates, strict=True):
        assert candidate["components"] == base["components"]
        expected = copy.deepcopy(base)
        model = next(m for m in expected["optical_models"] if m["model_id"] == spec["model"])
        next(s for s in model["model"]["surfaces"] if s["surface_id"] == spec["surface"])["radius_mm"] = radius
        assert candidate == expected
    assert spec["radii_mm"][len(candidates) // 2] == next(
        s["radius_mm"] for m in base["optical_models"] if m["model_id"] == spec["model"]
        for s in m["model"]["surfaces"] if s["surface_id"] == spec["surface"])  # (the base design is the middle candidate)


def test_the_retained_check_compares_a_readings_evaluation_with_a_run_and_catches_a_difference():
    project = BENCH.document("emitter")  # its plane holds sampled light and no arrival
    readings = EvaluationSession().evaluate(project, outputs=("readings",)).results()
    run = load_run(run_optical_project(project))
    BENCH.check_retained(readings, run, "emitter")

    class Altered:
        def monitors(self):
            return run.monitors()

        def monitor(self, plane):
            document = copy.deepcopy(run.monitor(plane))
            document["sampled_light"][0]["power_W"] = 0.0 if document["sampled_light"][0]["power_W"] else 1.0
            return document

    assert readings.monitor("D")["sampled_light"], "the emitter fixture's plane holds sampled light"
    with pytest.raises(BENCH.MismatchError, match="sampled_light at D"):
        BENCH.check_retained(readings, Altered(), "emitter")


def test_comparison_times_only_writes_of_one_prepared_run(monkeypatch):
    prepared = []
    directories = []

    class Run:
        def write_artifacts(self, directory):
            assert not directory.exists()
            directories.append(directory)
            directory.mkdir()

    def prepare(project):
        prepared.append(Run())
        return prepared[-1]

    monkeypatch.setattr(BENCH, "run_optical_project", prepare)
    rows = list(BENCH.fixture_samples({}, "write_run_files", 3))
    assert len(prepared) == 1 and len(rows) == len(set(directories)) == 3
    assert all(value is prepared[0] and seconds > 0 for seconds, value, _, _ in rows)
