"""Time sensor imaging of a Project over one field height and four azimuths per relative height.

This measures cost only. It accepts nothing and qualifies no lens. Run one process with single-threaded BLAS, for example::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python benchmarks/bench_sensor_imaging.py \
        examples/sensor_imaging/project.json --observation sensor --height-mm 3.4 --frequency 50 --samples 65 129

``--heights 1`` with ``--azimuths 0`` times a single field. ``--compare-shifts`` also times fresh traces at every focus position.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path

from os_optics.local import EvaluationSession, sensor_imaging
from os_optics.results.sensor_imaging import unavailable_quantities


def request(args: argparse.Namespace, focal_mm: float, shifts: list[float]) -> dict:
    fields = []
    for relative in args.heights:
        angle = math.degrees(math.atan(relative * args.height_mm / focal_mm))
        fields += [{"field_id": f"{relative:g}@{a:g}", "angle_deg": angle, "azimuth_deg": a} for a in (args.azimuths if relative else [0.0])]
    return {"observation_id": args.observation, "reference_wavelength_nm": args.lines[len(args.lines) // 2],
            "spectrum": [{"wavelength_nm": nm, "weight": 1.0} for nm in args.lines], "fields": fields,
            "frequencies_cyc_per_mm": [args.frequency], "pupil_samples": args.samples, "sensor_shifts_mm": shifts,
            "stop_surface_id": args.stop, "convergence": {"mtf_absolute": args.mtf_tolerance, "relative_illumination_absolute": args.light_tolerance},
            "interface_loss": not args.lossless, "bulk_loss": not args.lossless}


def timed(project: dict, asked: dict, session: EvaluationSession) -> tuple[dict, float]:
    start = time.perf_counter()
    doc = sensor_imaging(project, asked, session=session, clock=time.perf_counter)
    return doc, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project")
    parser.add_argument("--observation", default="image")
    parser.add_argument("--stop")
    parser.add_argument("--focal-mm", type=float, help="focal length that turns heights into angles (default: measured)")
    parser.add_argument("--height-mm", type=float, required=True)
    parser.add_argument("--heights", type=float, nargs="+", default=[0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 1])
    parser.add_argument("--azimuths", type=float, nargs="+", default=[0, 90, 180, 270])
    parser.add_argument("--lines", type=float, nargs="+", default=[486.13, 587.56, 656.27])
    parser.add_argument("--frequency", type=float, required=True)
    parser.add_argument("--samples", type=int, nargs="+", default=[129, 257, 513])
    parser.add_argument("--shifts", type=float, nargs="+", default=[0.0])
    parser.add_argument("--mtf-tolerance", type=float, default=0.005)
    parser.add_argument("--light-tolerance", type=float, default=0.01)
    parser.add_argument("--lossless", action="store_true", help="leave out interface and bulk loss")
    parser.add_argument("--compare-shifts", action="store_true")
    args = parser.parse_args()

    project, session = json.loads(Path(args.project).read_text(encoding="utf-8")), EvaluationSession()
    focal = args.focal_mm
    if focal is None:
        probe = request(argparse.Namespace(**{**vars(args), "heights": [0.0], "samples": [args.samples[0]]}), 1.0, [0.0])
        focal = timed(project, {**probe, "mtf": False, "relative_illumination": False}, session)[0]["focal_length"]["value"]
    asked = request(args, focal, args.shifts)
    doc, seconds = timed(project, asked, session)
    levels = [level for item in doc["fields"] for level in item["levels"]]
    rays = sum(level["rays_traced"] for level in levels)
    report = {"surfaces": len(doc["train"]["surfaces"]), "focal_length_mm": focal, "fields": len(asked["fields"]), "seconds": round(seconds, 2),
              "rays": rays, "us_per_ray": round(1e6 * seconds / max(rays, 1), 2),
              "peak_rss_MiB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
              "seconds_by_level": {str(n): round(sum(v["seconds"] for v in levels if v["pupil_samples"] == n), 2) for n in args.samples},
              "fields_by_last_level": {str(n): sum(item["levels"][-1]["pupil_samples"] == n for item in doc["fields"]) for n in args.samples},
              "status": sorted({trace["status"] for item in doc["fields"] for trace in item["traces"]}), "unavailable": sorted({r for *_, r in unavailable_quantities(doc)}),
              "extremes": doc["positions"][0]["extremes"]}
    if args.compare_shifts:
        report["seconds_fresh_shifts"] = round(sum(timed(project, {**asked, "sensor_shifts_mm": [s]}, session)[1] for s in args.shifts), 2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
