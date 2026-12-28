"""Search and seat a different catalog prescription without moving or duplicating any native part."""

from copy import deepcopy
import json

import pytest

from local_helpers import ALONG_X, ALONG_Y, FIXTURE_CATALOG, PCV_FN50, element, plane, project, source
from os_optics.assembly_plan import derive_plan
from os_optics.assembly_plan.component_trials import TrialError, encode
from os_optics.assembly_plan.composition import CompositionPlanner, digest
from os_optics.assembly_plan.composition_layout import Layout
from os_optics.assembly_plan.kernel.geometry import Pose
from os_optics.local import load_public_catalog
from test_component_micro import inputs  # noqa: F401
from test_composition_support import MOUNT, package, sha  # noqa: F401
from test_plan_lens_seat import packed


def _planner(tmp_path, files, direction=ALONG_X):
    base, raw = files
    doc = json.loads(raw)
    # The anchor is in the centre of a cell. Use a fork that reaches the next row of holes.
    catalog = json.loads(base)
    fork = next(row for row in catalog["identities"] if row["kind"] == "FORK_CLAMP")
    fork["slot_end_mm"] = 45
    fork["body"]["max_mm"][0] = fork["collision"]["bodies"][0]["max_mm"][0] = 50
    base = packed(catalog)
    doc["bindings"]["mechanical_sha256"] = sha(base)
    optical = FIXTURE_CATALOG.read_bytes()
    doc["bindings"]["optical_sha256"] = sha(optical)
    library = json.loads(next(iter(doc["libraries"].values())))
    library.update(doc["bindings"])
    raw = encode(library)
    doc["libraries"] = {sha(raw): raw.decode()}
    doc["recipes"]["seated"].update(conditions=["example disc"])
    raw = encode(doc)
    end = (40, 0, 0) if direction == ALONG_X else (0, 40, 0)
    model = project(
        [source(position=tuple(-v for v in end), quaternion=direction), element("L", "lens", PCV_FN50, quaternion=direction)],
        [plane("T", end, direction)],
    )
    path = tmp_path / "plan"
    derive_plan(model, out_dir=path, catalog=load_public_catalog(optical), mechanical=[base],
                options={"beam_height_mm": 125.0})
    return CompositionPlanner(base, optical, raw, trusted_sha256=sha(raw), plan=path)


def _proposal(planner):
    response = planner.candidates(instance="L")
    assert list(response["recipes"]) == ["seated"]
    row = response["recipes"]["seated"]
    assert row["sku"] == MOUNT and row["choice"] == {"recipe": "seated", "instance": "L"}
    assert row["requires"] == ["CHANGE_STUD", "CHANGE_RING"]
    choice = dict(row["choice"], approve=row["requires"])
    return dict(board_sku=response["board_sku"], base_digest=response["bindings"]["base_digest"],
                groups=[dict(id="extra", choices=[choice], locked=True, require_board=True)])


@pytest.mark.parametrize("axis", [ALONG_X, ALONG_Y])
def test_bind_one_existing_lens_at_its_real_height(tmp_path, package, axis):  # noqa: F811
    planner = _planner(tmp_path, package, axis)
    original = planner.native[0]
    request = _proposal(planner)
    snapshot = planner.solve(request)
    group = snapshot["groups"]["extra"]
    assert group["insertion_mm"] == pytest.approx(25)
    assert group["reference"]["conditions"] == ["example disc"] and "conditions" not in group
    assert group["beam_height_mm"] == 125 and group["optical_sku"] == PCV_FN50
    assert group["scope"] == "NOMINAL" and group["seat"]["remaining_mm"] > 0
    parts = snapshot["design_bom"]["parts"]
    item, = [p for p in parts if p["role"] == "OPTIC"]
    assert item["id"] == group["target"] and item["project_instance"] == "L"
    assert item["sku"] == PCV_FN50 and item["parent"] == "extra.mount"
    assert item["pose"] == json.loads(original.item(item["id"]).placement.pose_in_lab.model_dump_json())
    assert snapshot["screening"]["beam_segments"] == 2 and not snapshot["screening"]["risks"]
    assert not snapshot["purchase_bom"] and snapshot["physical_fit"] == "UNVERIFIED"
    assert len(parts) == len(original.items) + 4 and planner.reopen(snapshot) == snapshot
    view = planner.scene(snapshot)
    mount, = [part for part in view.parts if part.part_id == "extra.mount"]
    assert mount.facts["display_source"] == "CATALOG_PRIMITIVES" and mount.meshes
    assert len([p for p in view.parts if p.part_id == item["id"]]) == 1
    assert planner.native[0] == original
    changed = planner.solve(dict(request, occupied=[group["grid"]]))
    assert changed["groups"]["extra"]["grid"] != group["grid"]
    assert changed["groups"]["extra"]["optical_pose"] == group["optical_pose"]
    preview = deepcopy(request)
    preview["groups"][0]["choices"][0]["approve"].append("GEOMETRY_ONLY")
    limited = planner.solve(preview)
    assert limited["groups"]["extra"]["scope"] == "GEOMETRY_ONLY"
    assert planner.reopen(limited) == limited


def test_locked_target_rejections_and_replay(tmp_path, package):  # noqa: F811
    planner = _planner(tmp_path, package)
    req = _proposal(planner)
    first = planner.solve(req)
    grid = first["groups"]["extra"]["grid"]
    for change, code in [
        (dict(approve=[]), "APPROVAL_REQUIRED"),
        (dict(instance="other"), "PROJECT_TARGET_REQUIRED"),
        (dict(grid=grid), "BOARD_HOLE_OCCUPIED"),
        (dict(grid=[False, 1]), "INVALID_BOARD_HOLE"),
        (dict(grid=[0, 0]), "SLOT_OUT_OF_REACH"),
    ]:
        bad = deepcopy(req)
        bad["groups"][0]["choices"][0].update(change)
        with pytest.raises(TrialError) as error:
            planner.solve(dict(bad, occupied=[grid]))
        assert error.value.details["failures"][0]["reason"] == code
    second = dict(req["groups"][0], id="again")
    with pytest.raises(TrialError) as error:
        planner.solve(dict(req, groups=[*req["groups"], second]))
    assert error.value.details["failures"][0]["reason"] == "PROJECT_TARGET_UNAVAILABLE"
    with pytest.raises(TrialError, match="STALE_BASE_PLAN"):
        planner.solve(dict(req, base_digest="0" * 64))
    forged = deepcopy(first)
    forged["groups"]["extra"]["target"] = "other"
    forged["digest"] = digest({k: v for k, v in forged.items() if k != "digest"})
    with pytest.raises(TrialError, match="STALE_OR_INCONSISTENT_COMPOSITION"):
        planner.reopen(forged)


def test_bore_does_not_waive_an_unrelated_or_oblique_beam(tmp_path, package):  # noqa: F811
    planner = _planner(tmp_path, package)
    req = _proposal(planner)
    state = Layout(planner, planner.catalog.member(req["board_sku"]), {})
    state.group = "extra"
    item = state.target("L")
    x, y, z = state.rows[item]["pose"]["position_mm"]
    profile = dict(mode="solid", quality="derived", bounds_mm=[-8, -8, -8, 8, 8, 8],
                   bodies=[dict(id="body", kind="box", min_mm=[-8] * 3, max_mm=[8] * 3)])
    for dy, ends in [(0, ("another", "endpoint")), (40, ("L", "T"))]:
        state.beams = [("test", (x, y, z), (x + 20, y + dy, z), ends)]
        with pytest.raises(TrialError, match="BEAM_AXIS_OBSTRUCTED"):
            state.add("mount", MOUNT, "OPTIC_MOUNT", Pose((x, y, z)), state.board_id, bore=(item, 5), profile=profile)
