"""The component command operates on the synchronized catalog without expanding ordinary eligibility."""

from copy import deepcopy
from hashlib import sha256
import json

import pytest
from test_component_mount import OBS, _case, _observation
from test_plan_cli import run
from test_plan_embedded_collision import document, packed
from test_plan_gimbal import GIMBAL, mechanical  # noqa: F401

from os_optics.assembly_plan.component_trials import LIBRARY, ComponentTrials, TrialError, _bind_project, encode
from os_optics.assembly_plan.mechanical import load_mechanical_catalog


def _sha(raw):
    return sha256(raw).hexdigest()


@pytest.fixture
def data(mechanical):  # noqa: F811
    base = packed(document())
    part = next(p for p in json.loads(mechanical)["identities"] if p["opensci_sku"] == GIMBAL)
    bounds = [-40, -40, 0, 40, 40, 60]
    part["collision"] = dict(
        mode="screen",
        quality="reviewed",
        bounds_mm=bounds,
        bodies=[dict(kind="box", id="b0", min_mm=bounds[:3], max_mm=bounds[3:])],
    )
    project = _observation(14, 20)
    request = dict(
        sku=GIMBAL,
        instance_id=OBS,
        trial_seat_mm=[14, 0, 20],
        trial_seat_source="test",
        virtual_reference=True,
        preview_assumption=True,
        pitch_deg=2,
        yaw_deg=-3,
    )
    case = _case(project, request)
    blocked = dict(deepcopy(case), id="obstructed", optical_path_status="BLOCKED")
    entry = dict(sku=GIMBAL, kind="gimbal", identity=part, cases=[case, blocked])
    library = dict(
        schema=LIBRARY, schema_version="1.0", mechanical_sha256=_sha(base), optical_sha256=_sha(b"{}"), entries=[entry]
    )
    return base, library


def _trials(data):
    base, doc = data
    raw = encode(doc)
    return ComponentTrials(base, b"{}", raw, trusted_sha256=_sha(raw))


def test_scope_and_counterexamples(data):
    trials = _trials(data)
    with pytest.raises(TrialError, match="INTERFACE_LIBRARY_REQUIRED"):
        trials.solve(GIMBAL, "example", place=True)
    assert trials.candidates(kind="fixed_lens")["count"] == 0
    assert (
        trials.candidates(match={"identity": {"holds": {"size_mm": 38.1}}, "request": {"pitch_deg": 2}})["count"] == 1
    )
    assert trials.candidates(match={"request": {"preview_assumption": 1}})["count"] == 0
    assert trials.candidates(match={"request": {"trial_seat_mm": [14, 0, 21]}})["count"] == 0
    with pytest.raises(TrialError, match="FILTER"):
        trials.candidates(match={"post_thread": "M4"})
    assert trials.candidates()["candidates"][0]["case_ids"] == ["example"]
    preview = trials.inspect(GIMBAL)
    assert preview["cases"][1]["refusal"] == "BLOCKED_OPTICAL_PATH"
    with pytest.raises(TrialError, match="BLOCKED_OPTICAL_PATH") as exc:
        trials.solve(GIMBAL, "obstructed")
    assert exc.value.details["alternatives"] == ["example"]
    preview["cases"][0]["request"]["yaw_deg"] = 0
    with pytest.raises(TrialError, match="REQUEST_CONFLICT") as exc:
        trials.solve(GIMBAL, "example", request=preview["cases"][0]["request"])
    assert exc.value.details["fields"] == ["yaw_deg"]
    with pytest.raises(TrialError, match="NOT_LISTED"):
        trials.solve("OS-MECH-TEST-OTHER", "example")
    assert all(p.opensci_sku != GIMBAL for p in load_mechanical_catalog(data[0]).identities)


def test_independent_pins_and_unchanged_incumbents(data):
    base, doc = data
    pin = _sha(encode(doc))
    with pytest.raises(TrialError, match="DIGEST_MISMATCH"):
        ComponentTrials(base, b"{}", encode(doc) + b" ", trusted_sha256=pin)
    for old, optical in [(base, b"[]"), (base + b" ", b"{}")]:
        with pytest.raises(TrialError, match="STALE_COMPONENT_LIBRARY"):
            ComponentTrials(old, optical, encode(doc), trusted_sha256=pin)
    doc["entries"].append(deepcopy(doc["entries"][0]))
    with pytest.raises(TrialError, match="IDENTITY_CONFLICT"):
        _trials(data)
    doc["entries"].pop()
    doc["entries"][0]["cases"].append(doc["entries"][0]["cases"][0])
    with pytest.raises(TrialError, match="INVALID_COMPONENT_CASE"):
        _trials(data)


@pytest.mark.parametrize(
    ("field", "bad"),
    [("kind", "three_point"), ("sku", "OS-MECH-TEST-UNKNOWN"), ("mode", "unverified"), ("mode", "solid")],
)
def test_identity_and_collision_roles_are_bound(data, field, bad):
    entry = data[1]["entries"][0]
    if field == "mode":
        entry["identity"]["collision"]["mode"] = bad
    else:
        entry[field] = bad
    with pytest.raises(TrialError, match="PROFILE_MISMATCH"):
        _trials(data)


def test_external_free_observation_and_replay(data):
    trials = _trials(data)
    original = trials.solve(GIMBAL, "example")
    project = _observation(24, 35)
    project["observations"][0]["observation_id"] = "target"
    placed = trials.solve(GIMBAL, "example", project=project, instance="target")
    assert placed["external_project"]["translation_mm"] == [10, 0, 15]
    assert placed["result"]["body_poses"]["base"]["position_mm"] == [10, 0, 15]
    assert placed["result"]["instance_id"] == "target"
    assert placed["status"] == "INCOMPLETE" and placed["purchase_bom"] == []
    assert trials.reopen(placed, project=project) == placed
    with pytest.raises(TrialError, match="ORIGINAL_PROJECT_REQUIRED"):
        trials.reopen(placed)
    with pytest.raises(TrialError, match="FREE_OBSERVATION_REQUIRED"):
        trials.solve(GIMBAL, "example", project=project, instance="absent")
    project["observations"][0]["pose"]["position_mm"][0] += 1
    with pytest.raises(TrialError, match="STALE_COMPONENT_TRIAL"):
        trials.reopen(placed, project=project)
    project["observations"][0]["pose"]["quaternion_wxyz"] = [1, 0, 0, 0]
    with pytest.raises(ValueError, match="REFERENCE_MISMATCH"):
        trials.solve(GIMBAL, "example", project=project, instance="target")
    assert trials.reopen(original) == original
    original["result"]["purchase_bom"] = [{"quantity": 1}]
    original["digest"] = _sha(encode({k: v for k, v in original.items() if k != "digest"}))
    with pytest.raises(TrialError, match="STALE_COMPONENT_TRIAL"):
        trials.reopen(original)


def test_clear_edge_cannot_substitute_a_different_beam():
    reference = _observation(14, 20)
    reference["components"] = [
        dict(
            instance_id="SRC",
            optical_role="source",
            custom_part=dict(custom_part_key="test-laser", description="Customer laser"),
            nominal_pose=dict(position_mm=[-2, 0, 20], quaternion_wxyz=[0.5] * 4),
            source_model=dict(
                model_kind="GAUSSIAN_BEAM",
                wavelength_nm=780.0,
                power_w=0.001,
                waist_radius_mm=0.1,
                waist_position_mm=12.0,
                m2=1.0,
                polarization=dict(kind="LINEAR", angle_deg=0.0),
            ),
        )
    ]
    case = _case(reference, dict(instance_id=OBS))
    moved = deepcopy(reference)
    moved["observations"][0]["pose"]["position_mm"][0] += 3
    entry = {"kind": "clear_edge"}
    with pytest.raises(TrialError, match="REFERENCE_BEAM_MISMATCH"):
        _bind_project(entry, case, moved, OBS)
    moved["components"][0]["nominal_pose"]["position_mm"][0] += 3
    assert _bind_project(entry, case, moved, OBS)[1]["translation_mm"] == [3, 0, 0]
    moved["components"][0]["source_model"]["waist_radius_mm"] = 5
    with pytest.raises(TrialError, match="REFERENCE_BEAM_MISMATCH"):
        _bind_project(entry, case, moved, OBS)


def test_component_cli(data, tmp_path, monkeypatch):
    base, doc = data
    path = tmp_path / "library.json"
    path.write_bytes(encode(doc))
    mechanical_path = tmp_path / "mechanical.json"
    mechanical_path.write_bytes(base)
    optical_path = tmp_path / "optical.json"
    optical_path.write_bytes(b"{}")
    monkeypatch.setenv("OS_OPTICS_COMPONENT_LIBRARY", str(path))
    monkeypatch.setenv("OS_OPTICS_COMPONENT_SHA256", _sha(path.read_bytes()))

    def command(*args):
        return run(
            "assembly", "plan", "component", *args, "--catalog", str(optical_path), mechanical=[str(mechanical_path)]
        )

    assert command("list", "--match", '{"identity":{"gimbal":{"slot_fastener":"M6"}}}')[1]["count"] == 1
    assert command("list", "--match", '{"identity":{},"identity":{}}')[0] == 65
    assert command("show", GIMBAL)[1]["cases"][0]["id"] == "example"
    dest = str(tmp_path / "trial.json")
    assert command("solve", GIMBAL, "--case", "obstructed", "--out", dest)[0] == 65
    args = ("solve", GIMBAL, "--case", "example", "--out", dest)
    code, saved, _ = command(*args)
    assert code == 0 and saved["result"]["design_bom"]["parts"][0]["sku"] == GIMBAL
    assert command(*args)[0] == 64
    assert command("reopen", dest)[1] == saved
    for option in ("--project", "--request", "--out"):
        code, failure, _ = command("solve", GIMBAL, "--case", "example", option, "")
        assert code == 65 and failure["error"]["code"] == "EMPTY_COMPONENT_ARGUMENT"
    req = str(tmp_path / "request.json")
    proj = str(tmp_path / "project.json")
    show = ("show", GIMBAL, "--case", "example", "--request-out", req, "--project-out")
    assert command(*show, req)[0] == 65
    assert command(*show, proj)[0] == 0
    assert command(*show, proj)[0] == 64
    external = str(tmp_path / "external.json")
    solve = ("solve", GIMBAL, "--case", "example", "--project", proj, "--request", req)
    code, tied, _ = command(*solve, "--out", external)
    assert code == 0 and tied["external_project"]["instance"] == OBS
    assert command("reopen", external)[0] == 65
    assert command("reopen", external, "--project", proj)[1] == tied
    (tmp_path / "request.json").write_text("{}")
    assert command(*solve)[1]["error"]["code"] == "COMPONENT_REQUEST_CONFLICT"
    assert mechanical_path.read_bytes() == base
