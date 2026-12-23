"""Time through-focus imaging of a run against one ordinary imaging analysis and against separate runs with the plane moved.

This measures cost only. It accepts nothing and qualifies no lens. Each mode is one process with single-threaded BLAS, so that its
peak memory is its own, for example::

    for mode in nominal shared separate; do
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python benchmarks/bench_through_focus.py \
            examples/through_focus/project.json examples/through_focus/request.json --monitor sensor --offsets 9 --mode $mode
    done

``--imaging`` changes settings of the request, such as ``'{"fields": ["AXIS", "EDGE"]}'``. ``--part 1/2`` runs every second offset of
``separate``, so that its cost can be measured in several processes and added up. The 9 default offsets are among the 17.

``nominal`` is ``RunResults.imaging`` at the plane as it stands. ``shared`` is ``RunResults.through_focus_imaging``. ``separate``
moves the plane in the Project, evaluates it and calls ``RunResults.imaging``, once per offset. Dense traces, launched rays and tracing
time are counted by this script around the Engine's dense tracer, not read from the report. The evaluation of the nominal run is
timed apart (``evaluate_s``).
"""

from __future__ import annotations

import argparse
import copy
import json
import resource
import time
from pathlib import Path

import numpy as np

from os_optics.local import EvaluationSession
from os_optics.math.pose import Pose
from os_optics.results import imaging_trace


class Counter:
    """Dense imaging traces made in this process."""

    def __init__(self) -> None:
        self.calls = self.rays = 0
        self.seconds = 0.0
        original = imaging_trace._ImagingTracer.run

        def run(tracer):
            self.calls += 1
            self.rays += sum(len(source.pupil_layout) * len(source.spectrum) for source in tracer.scene.sources)
            start = time.perf_counter()
            try:
                return original(tracer)
            finally:
                self.seconds += time.perf_counter() - start

        imaging_trace._ImagingTracer.run = run


def moved(project: dict, monitor: str, offset: float) -> dict:
    out = copy.deepcopy(project)
    pose = next(o for o in out["observations"] if o["observation_id"] == monitor)["pose"]
    normal = Pose.from_quat(np.zeros(3), np.array(pose["quaternion_wxyz"], dtype=float)).rotation[:, 2]
    pose["position_mm"] = (np.array(pose["position_mm"], dtype=float) + offset * normal).tolist()
    return out


def evaluated(project: dict):
    return EvaluationSession().evaluate(project, outputs=("readings",)).results()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project")
    parser.add_argument("request", help="a through-focus-imaging-request; its offsets are replaced")
    parser.add_argument("--monitor", required=True)
    parser.add_argument("--mode", choices=("nominal", "shared", "separate"), required=True)
    parser.add_argument("--offsets", type=int, default=9, help="number of positions, evenly spaced over --span-mm about the plane")
    parser.add_argument("--span-mm", type=float, default=0.16)
    parser.add_argument("--imaging", type=json.loads, default={}, help="JSON object merged into the request's imaging settings")
    parser.add_argument("--part", default="1/1", help="K/N: with --mode separate, only every Nth offset from the Kth")
    args = parser.parse_args()
    project = json.loads(Path(args.project).read_text(encoding="utf-8"))
    imaging = json.loads(Path(args.request).read_text(encoding="utf-8"))["imaging"] | args.imaging
    offsets = np.linspace(-args.span_mm / 2, args.span_mm / 2, args.offsets).round(9).tolist() if args.offsets > 1 else [0.0]

    counter = Counter()
    start = time.perf_counter()
    results = evaluated(project)
    report = {"mode": args.mode, "offsets": len(offsets) if args.mode != "nominal" else 1, "evaluate_s": round(time.perf_counter() - start, 2)}
    start, cpu = time.perf_counter(), time.process_time()
    if args.mode == "nominal":
        results.imaging(args.monitor, imaging)
    elif args.mode == "shared":
        doc = results.through_focus_imaging(args.monitor, {"focus_offsets_mm": offsets, "imaging": imaging})
        report["paths"] = {path: sum(p["execution"]["path"] == path for p in doc["positions"]) for path in ("NOMINAL", "SHARED", "RETRACED")}
        report["refused"] = sum(p["status"] == "REFUSED" for p in doc["positions"])
        report["report_traces"] = doc["traces"]
    else:
        first, step = map(int, args.part.split("/"))
        report["measured_offsets_mm"] = offsets[first - 1::step]
        for offset in report["measured_offsets_mm"]:
            evaluated(moved(project, args.monitor, offset)).imaging(args.monitor, imaging)
    seconds = time.perf_counter() - start
    report.update(elapsed_s=round(seconds, 2), cpu_s=round(time.process_time() - cpu, 2), dense_traces=counter.calls, dense_rays=counter.rays,
                  dense_trace_s=round(counter.seconds, 2), everything_else_s=round(seconds - counter.seconds, 2),
                  peak_rss_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
