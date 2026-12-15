"""Repeated ParametricSession readings, batched and one at a time.

    python benchmarks/bench_evaluation_batch.py --sizes 6 24 96 --repeats 5 --json batches.json

Measure the three original candidate sets and a mixed radius/pose sweep on the one- and two-source double Gauss.
Each timing starts with a fresh session and prepared candidate values. It includes the first lowering, returning
all evaluations in memory and (for the batch) ordering the inputs. Setup and exact checks are outside the clock.
Both calls run in one process. Alternate the order of calls and traverse the grid in reverse on alternate passes.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

if __package__:
    from . import bench_evaluation as bench
else:
    import bench_evaluation as bench

from os_optics.local import ParametricSession


def inputs(spec: dict) -> tuple[ParametricSession, list[dict]]:
    """Interleave three prescriptions at every position, so only the batch can group like prescriptions."""

    if "poses" not in spec:
        return bench.parametric_loop(spec)
    session = ParametricSession(bench.document(spec["base"]), {
        "x": {"pose_of": "LENS", "axis": "x"},
        "r": "optical_models/lens-L1/model/surfaces/S1/radius_mm",
    }, outputs=("readings",))
    x, count = session.nominal()["x"], spec["poses"]
    return session, [{"x": x + (i / (count - 1) - 0.5), "r": radius}
                     for i in range(count) for radius in (26.58, 27.08, 27.58)]


def sample(spec: dict, mode: str) -> tuple[float, float, dict, list[tuple[str, str]]]:
    session, values = inputs(spec)
    gc.collect()  # dispose of previous evaluations before either timer starts
    cpu = time.process_time()
    start = time.perf_counter()
    evaluations = session.evaluate_batch(values) if mode == "batch" else [session.evaluate(v) for v in values]
    seconds = time.perf_counter() - start
    cpu = time.process_time() - cpu

    if len(evaluations) != len(values):
        raise bench.MismatchError(f"{mode}: expected {len(values)} evaluations, got {len(evaluations)}")
    results = []
    for index, ev in enumerate(evaluations):
        execution = bench.execution(ev)
        if execution["outcome"] != "COMPLETED" or execution["exhausted"]:
            raise bench.MismatchError(f"{mode} candidate {index}: {execution}")
        results.append((ev.engine_input_hash, ev.result.model_dump_json()))
    return seconds, cpu, session.statistics()["candidates"], results


def measure_pair(row: dict, spec: dict, order: tuple[str, str]) -> None:
    reference = None
    for mode in order:
        seconds, cpu, paths, results = sample(spec, mode)
        if reference is None:
            reference = results
        elif results != reference:
            raise bench.MismatchError(f"{row['set']} on {spec['base']}: ordered Engine inputs or results differ")
        series = row.setdefault(mode, {"seconds": [], "cpu_seconds": [], "paths": paths})
        if series["paths"] != paths:
            raise bench.MismatchError(f"{mode}: candidate reuse changed between repeats")
        series["seconds"].append(seconds)
        series["cpu_seconds"].append(cpu)
    fingerprint = bench.digest(json.dumps(reference).encode())
    if row.setdefault("ordered_results_sha256", fingerprint) != fingerprint:
        raise bench.MismatchError(f"{row['set']} on {spec['base']}: results changed between repeats")
    row["candidates"] = len(reference)
    row["distinct_inputs"] = len({key for key, _ in reference})


def benchmark(sizes: list[int], repeats: int) -> dict:
    cases = list(json.loads(bench.CANDIDATES.read_bytes()).items())
    for size in sizes:
        cases.extend(("mixed", {"base": fixture, "poses": size // 3})
                     for fixture in ("double_gauss", "double_gauss_field"))
    rows = []
    for name, spec in cases:
        project = bench.document(spec["base"])
        rows.append({"set": name, "fixture": spec["base"], "components": len(project["components"]),
                     "sources": sum(c["optical_role"] == "source" for c in project["components"]),
                     "input_sha256": bench.digest(json.dumps([project, spec], sort_keys=True).encode())})
    report = {"environment": bench.runtime_metadata(), "threads": {k: os.environ.get(k) for k in bench.THREAD_ENV},
              "repeats": repeats, "outputs": ["readings"], "orders": [], "rows": rows}
    # Pay lazy import costs before measuring. No session or candidate products survive into a timed call.
    warm, values = inputs(cases[0][1])
    warm.evaluate(values[0])
    del warm
    for i in range(repeats):
        order = ("batch", "serial") if i % 2 else ("serial", "batch")
        report["orders"].append(order)
        indices = range(len(rows))
        for index in reversed(indices) if i % 2 else indices:
            measure_pair(rows[index], cases[index][1], order)
        print(f"batch pass {i + 1}/{repeats} done", file=sys.stderr, flush=True)

    for row in rows:
        for mode in ("batch", "serial"):
            series = row[mode]
            series["wall_seconds"] = bench.spread(series["seconds"])
            series["seconds_per_candidate"] = bench.spread([s / row["candidates"] for s in series["seconds"]])
            series["candidates_per_s"] = bench.spread([row["candidates"] / s for s in series["seconds"]])
        row["batch_per_serial"] = bench.spread([b / s for b, s in zip(row["batch"]["seconds"], row["serial"]["seconds"], strict=True)])
    return report


def markdown(report: dict) -> str:
    def fmt(values: dict, scale: int = 1) -> str:
        return f"{scale * values['median']:.3f} [{scale * values['min']:.3f}..{scale * values['max']:.3f}]"

    lines = ["# ParametricSession readings", "",
             f"Pairs per row = {report['repeats']}, median [min..max]. All ordered input hashes and Engine results agree.", "",
             "| set | fixture | sources | candidates | batch s | batch ms/candidate | batch candidates/s | serial ms/candidate | batch/serial |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in report["rows"]:
        batch = row["batch"]
        lines.append(f"| {row['set']} | {row['fixture']} | {row['sources']} | {row['candidates']} | "
                     f"{fmt(batch['wall_seconds'])} | {fmt(batch['seconds_per_candidate'], 1000)} | "
                     f"{fmt(batch['candidates_per_s'])} | {fmt(row['serial']['seconds_per_candidate'], 1000)} | "
                     f"{fmt(row['batch_per_serial'])} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sizes", nargs="+", type=int, default=[6, 24, 96], help="mixed candidate counts, three radii per pose")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json")
    parser.add_argument("--markdown")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if len(set(args.sizes)) != len(args.sizes) or any(n < 6 or n % 3 for n in args.sizes):
        parser.error("--sizes requires distinct multiples of three with at least two poses (six candidates)")
    try:
        report = benchmark(args.sizes, args.repeats)
    except bench.MismatchError as exc:
        print(f"MISMATCH: {exc}", file=sys.stderr)
        return 1
    bench.write_report(args, report, markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
