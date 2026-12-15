"""Exercise the public Python and prepared JSON workflows in the runnable focus example."""

import json
import runpy
from pathlib import Path

from os_optics.local import json_api, verify_run_artifacts

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "evaluate_focus.py"


def test_focus_example_reports_coverage_reuse_and_writes_a_complete_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    released = []
    release = json_api.release_evaluation

    def track_release(handle):
        reply = release(handle)
        released.append(reply["released"])
        return reply

    monkeypatch.setattr(json_api, "release_evaluation", track_release)
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert released == [True]
    lines = dict(line.split(" ", 1) for line in capsys.readouterr().out.splitlines())
    first, score, prepared = (json.loads(lines[key]) for key in ("Readings", "Threshold", "Prepared"))
    assert [row["target_id"] for row in first["not_assessed"]] == ["focus_position", "spot_radius"]
    assert score["coverage"]["unmet"] == ["spot_radius"]
    assert [row["target_id"] for row in score["coverage"]["not_assessed"]] == ["focus_position"]
    assert {"beam_trace", "plane_readings"} <= set(score["reused"]) <= set(score["scope"])
    assert prepared["readings"] == first and prepared["coverage"] == score["coverage"]
    assert prepared["reused"] == score["reused"]
    assert int(lines["GLB"]) == prepared["glb_bytes"] > 0
    manifest = Path(lines["Manifest"])
    assert manifest.name == "manifest.json" and manifest.is_file()
    assert verify_run_artifacts(manifest.parent) == ()
    saved = json.loads((manifest.parent / "project.json").read_bytes())
    assert next(t for t in saved["targets"] if t["target_id"] == "spot_radius")["maximum"] == 0.001
