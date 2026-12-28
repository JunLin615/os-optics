"""Compare complete and primary-only views and mesh sizes on the same extended emitter and compound objective."""

import json
from pathlib import Path
import statistics
import time

from os_optics.local import EvaluationSession
from os_optics.optical_view import scene_glb_bytes


def measure(make, repeats=3):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = make()
        samples.append(time.perf_counter() - start)
    return result, statistics.median(samples)


def benchmark(name):
    project = json.loads((Path(__file__).parent / "evaluation" / name / "project.json").read_bytes())
    if name == "emitter":
        project["components"][0]["source_model"]["sampling"]["sample_count"] = 8192
    full, view_s = measure(lambda: EvaluationSession().evaluate(project, outputs=("view",)).optical_view)
    primary, primary_s = measure(lambda: EvaluationSession().evaluate(project, outputs=("primary_view",)).primary_view)
    export, export_s = measure(lambda: scene_glb_bytes(full))
    display, display_s = measure(lambda: scene_glb_bytes(full, display=True))
    return dict(fixture=name, view_s=view_s, primary_s=primary_s, paths=len(full.beam_paths),
                primary_paths=len(primary.beam_paths), export_s=export_s, display_s=display_s,
                export_bytes=len(export), display_bytes=len(display))


if __name__ == "__main__":
    for fixture in ("emitter", "double_gauss_field"):
        print(json.dumps(benchmark(fixture)), flush=True)
