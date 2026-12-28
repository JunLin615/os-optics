"""Local preview only. Use original bindings for every re-open and optical export."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from os_optics.assembly_plan.translation_stage_plan import TranslationStagePlanner, parse_stage_json
from os_optics.cli import main
from os_optics.local import run_optical_project
from test_mechanical_translation_stage import VARIANTS, catalog_bytes, stage_row


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture
def inputs():
    mechanical = catalog_bytes(*(stage_row(v) for v in VARIANTS))
    origin = [187.48799, 137.5, 46.]
    observation = dict(observation_id="P", pose=dict(position_mm=origin, quaternion_wxyz=[.5] * 4),
                       aperture=dict(shape="circle", radius_mm=2.5))
    source = dict(
        instance_id="SRC", optical_role="source", custom_part=dict(custom_part_key="test", description="Trial"),
        nominal_pose=dict(position_mm=[157.48799, 137.5, 46.], quaternion_wxyz=[.5] * 4),
        source_model=dict(model_kind="GAUSSIAN_BEAM", wavelength_nm=780., power_w=.001, waist_radius_mm=.1,
                          waist_position_mm=0., m2=1., polarization=dict(kind="LINEAR", angle_deg=0.)),
    )
    project = dict(schema="opensci.project", project_schema_version="2.0", components=[source],
                   observations=[observation], targets=[], environment={"pressure_pa": "0"})
    request = dict(stage_sku="OS-MECH-STAGE-XY-T25", board_sku="OS-MECH-TEST-BREADBOARD-300X300-M6G25",
                   holes=[[6, 4], [6, 6], [8, 4], [8, 6]], payload="VIRTUAL_PLATE_50X50X8",
                   positions_mm={"upper": 3.}, reference_from_min_mm={"upper": 12.5})
    return mechanical, project, request


def test_only_bound_observation_moves(inputs):
    mechanical, project, request = inputs
    project["observations"].append(dict(project["observations"][0], observation_id="fixed"))
    planner = TranslationStagePlanner(mechanical, encode(project), "P")
    arrivals = []
    for step in (0, 2, 3):
        choices = request | {"positions_mm": {"upper": step}}
        plan = planner.plan(choices)
        assert plan["stroke_basis"] == {"upper": "PREVIEW_ASSUMPTION"}
        assert plan["placement"]["remaining_mm"]["lower"] is None
        assert not plan["purchase_bom"]
        assert [p["quantity"] for p in plan["design_bom"]["parts"] if p["role"] == "TRANSLATION_STAGE"] == [1]
        trial = planner.optical_project(plan, choices)
        assert trial["observations"][0]["pose"]["position_mm"][1] == 137.5 + step
        assert trial["observations"][1]["pose"]["position_mm"][1] == 137.5
        assert trial["components"][0]["nominal_pose"] == project["components"][0]["nominal_pose"]
        # Keep the coincident, unbound control out of this independent ray test.
        trial["observations"].pop()
        arrivals.append(len(run_optical_project(trial).result.observations[0].arrivals))
    assert arrivals == [1, 1, 0]
    assert project["observations"][0]["pose"]["position_mm"][1] == 137.5


def test_reopen_needs_original_inputs_even_for_a_valid_replacement_plan(inputs):
    mechanical, project, req = inputs
    planner = TranslationStagePlanner(mechanical)
    plan = planner.plan(req)
    assert planner.reopen(json.loads(encode(plan)), req) == plan
    for other in (req | {"positions_mm": {"upper": 4}}, req | {"order": ["upper", "lower"]},
                  req | {"holes": [[4, 4], [4, 6], [6, 4], [6, 6]]}):
        with pytest.raises(ValueError, match="STALE"):
            planner.reopen(planner.plan(other), req)
    fake = deepcopy(plan)
    fake["placement"]["anchor_mm"][1] += 1
    del fake["digest"]
    fake["digest"] = sha256(encode(fake)).hexdigest()
    with pytest.raises(ValueError, match="STALE"):
        planner.reopen(fake, req)
    with pytest.raises(ValueError, match="OBSERVATION_BINDING_REQUIRED"):
        planner.optical_project(plan, req)
    with pytest.raises(ValueError, match="UNKNOWN_OBSERVATION"):
        TranslationStagePlanner(mechanical, encode(project), "missing")
    changed = TranslationStagePlanner(mechanical, encode(project), "P")
    with pytest.raises(ValueError, match="STALE"):
        changed.reopen(plan, req)
    project["observations"][0]["pose"]["position_mm"][1] += 1
    with pytest.raises(ValueError, match="OBSERVATION_NOT_AT_REFERENCE"):
        TranslationStagePlanner(mechanical, encode(project), "P").plan(req)


def test_stage_cli_round_trip_and_output_protection(inputs, tmp_path, capsys):
    mechanical, project, request = inputs
    for name, data in [("m", mechanical), ("p", encode(project)), ("r", encode(request))]:
        (tmp_path / name).write_bytes(data)
    cmd = ["assembly", "plan", "translation-stage", "--request", str(tmp_path / "r"),
           "--mechanical", str(tmp_path / "m"), "--project", str(tmp_path / "p"), "--observation", "P"]
    saved = tmp_path / "plan.json"
    html = tmp_path / "preview.html"
    assert main([*cmd, "--out", str(saved), "--html", str(html)]) == 0
    assert b"opensci-view-document" in html.read_bytes()
    assert json.loads(capsys.readouterr().out) == json.loads(saved.read_bytes())
    assert main([*cmd, "--reopen", str(saved), "--project-out", str(tmp_path / "trial")]) == 0
    assert json.loads((tmp_path / "trial").read_bytes())["observations"][0]["pose"]["position_mm"][1] == 140.5
    assert main([*cmd, "--out", str(tmp_path / "p")]) != 0
    assert (tmp_path / "p").read_bytes() == encode(project)
    assert main([*cmd, "--out", str(tmp_path / "new"), "--html", str(tmp_path / "new")]) != 0
    assert not (tmp_path / "new").exists()
    (tmp_path / "r").write_bytes(encode(request | {"catalog": 3}))
    assert main(cmd) != 0
    with pytest.raises(ValueError, match="DUPLICATE"):
        parse_stage_json(b'{"positions_mm":{"X":1,"X":2}}')
