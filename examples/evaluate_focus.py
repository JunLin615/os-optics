"""Run python examples/evaluate_focus.py after os-optics catalog sync."""

import json
import tempfile
from copy import deepcopy

from os_optics.local import EvaluationSession, example_project, json_api
from os_optics.optical_view import scene_glb_bytes


def main():
    project = example_project().payload()
    session = EvaluationSession()
    readings = session.evaluate(project, outputs=("readings",))
    print("Readings", json.dumps(readings.requirements()))

    # Tighten just the spot-radius limit to 1 µm. Scope includes the trace, but it need not run again.
    candidate = deepcopy(project)
    spot = next(t for t in candidate["targets"] if t["target_id"] == "spot_radius")
    spot["maximum"] = 0.001  # mm
    score = session.evaluate(candidate, targets=("spot_radius",))
    print("Threshold", json.dumps({"coverage": score.requirements(), "scope": score.describe_scope()["executed"],
                                   "reused": score.reused}))
    view = session.evaluate(candidate, outputs=("view",))
    print("GLB", len(scene_glb_bytes(view.optical_view)))
    run = view.write_run(tempfile.mkdtemp(prefix="focus-", dir="."))
    print("Manifest", run.artifacts.manifest_path)

    # A JSON host can keep the same intermediate products in a prepared handle.
    handle = json_api.prepare_evaluation(project)["handle"]
    try:
        initial = json_api.evaluate_prepared(handle, outputs=["readings"])
        edited = json_api.evaluate_prepared(handle, document=candidate, targets=["spot_radius"])
        scene = json_api.evaluate_prepared(handle, outputs=["view"])["optical_scene"]
        glb = json_api.optical_scene_glb(scene)["files"]["optical_scene.glb"]
        print("Prepared", json.dumps({"readings": initial["requirements"], "coverage": edited["requirements"],
                                      "reused": edited["reuse"]["reused"], "glb_bytes": len(glb)}))
    finally:
        json_api.release_evaluation(handle)


if __name__ == "__main__":
    main()
