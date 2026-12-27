"""Project placement, editing and cache integrity for a supported tube."""
from copy import deepcopy
import json

import pytest

import derive_helpers as h
from os_optics.assembly_plan.mechanical import canonical_mechanical_bytes, seal_mechanical_document
from os_optics.assembly_plan.tube_plan import TubePlanner
from os_optics.cli import main
from test_mechanical_lens_tube import TUBE_SKU, trial_doc  # noqa: F401
from test_mechanical_tube_clamp import CLAMP, POST, trial  # noqa: F401
from test_plan_fork_clamp import catalog


@pytest.fixture
def kit(trial_doc, trial):  # noqa: F811
    _, post, jaw = trial
    doc = catalog()
    doc["schema_version"] = "1.2"
    for member in doc["identities"]:
        if member["opensci_sku"] == POST:
            member.update(top_stud_removable=True, upper_tapped_thread="M4", upper_thread_marked_depth_mm=7)
    jaw.update(clamp_inner_diameter_mm=30.5, centre_height_mm=25.4)
    doc["identities"].extend([jaw, next(i for i in trial_doc["identities"] if i["kind"] == "LENS_TUBE")])
    doc["identities"].sort(key=lambda row: row["opensci_sku"])
    raw = canonical_mechanical_bytes(seal_mechanical_document(doc))
    board = next(i["opensci_sku"] for i in doc["identities"] if i["kind"] == "BREADBOARD" and i["size_y_mm"] == 300)
    fields = dict(tube_sku=TUBE_SKU, clamp_sku=CLAMP, fork_sku="OS-MECH-TEST-FORK", board_sku=board,
                  translation_mm=[101.49960159204453, 112.5, 60.4], post_xy_mm=[112.5, 112.5], a_mm=3.)
    project = json.dumps(h.project().payload()).encode()
    planner = TubePlanner(raw, h.OPTICAL_FIXTURE.read_bytes(), project=project, instance="L1")
    return planner, fields, raw, project


def test_fork_near_edge_checks_only_the_selected_orientation(kit):
    planner, fields, _, _ = kit
    fields["translation_mm"][0] += 150
    fields["post_xy_mm"][0] += 150
    # At X=262.5 on a 300 mm board, the 42 mm fork clears inward and overhangs outward.
    assert planner.derive(planner.request(dict(fields, hole=[9, 4])))["placement"]["hole"] == [9, 4]
    with pytest.raises(ValueError, match="BOARD_EDGE_CLEARANCE_UNCONFIRMED"):
        planner.derive(planner.request(dict(fields, hole=[11, 4])))


def test_project_placement_reopen_move_and_integrity(kit):
    planner, fields, _, _ = kit
    plan = planner.derive(planner.request(fields))
    assert planner.reopen(json.loads(json.dumps(plan))) == plan
    p = plan["placement"]
    assert p["post_sku"] == POST and p["insertion_mm"] == 15
    assert p["center_mm"] == 12.7 and len(plan["mates"]) == 7
    assert plan["purchase_bom"] == []
    assert plan["design_bom"]["accessories"][-1]["basis"] == "SECOND_RING_ADDED_FOR_TRIAL"
    with pytest.raises(ValueError, match="NO_REACHABLE_FREE_HOLE"):
        planner.edit(plan, {"rotation_deg": 90, "post_xy_mm": None})
    moved = planner.edit(plan, {"rotation_deg": 90, "translation_mm": [112.5, 101.49960159204453, 60.4]})
    assert moved["placement"]["axis"] == pytest.approx([0., 1., 0.])
    assert moved["placement"]["clamp_center_mm"] == p["clamp_center_mm"]
    other = planner.edit(plan, {"occupied": [p["hole"]]})
    assert other["placement"]["hole"] != p["hole"]
    for key in ("placement", "mates", "design_bom", "purchase_bom"):
        stale = deepcopy(plan)
        stale[key] = None
        with pytest.raises(ValueError, match="STALE"):
            planner.reopen(stale)


@pytest.mark.parametrize("patch", [
    {"origin_mm": [1, 0, 0]}, {"axis": [0, 1, 0]}, {"remove_stud": False}, {"head_height_mm": 8},
    {"screw_length_mm": 12}, {"post_sku": "missing"}, {"center_mm": 6},
    {"hole": [3, 4], "occupied": [[3, 4]]}, {"end_keepouts_mm": [12, 12]}, {"head_diameter_mm": True},
])
def test_invalid_connection_refused(kit, patch):
    planner, fields, _, _ = kit
    with pytest.raises(ValueError):
        planner.derive(planner.request({**fields, **patch}))


def test_cli_derives_and_reopens_the_bound_plan(kit, tmp_path, capsys):
    _, fields, raw, project = kit
    mechanical, design, request, plan = (tmp_path / name for name in ("hardware", "project", "input", "plan"))
    mechanical.write_bytes(raw)
    design.write_bytes(project)
    request.write_text(json.dumps(fields))
    args = ["assembly", "plan", "tube", "--project", str(design), "--instance", "L1",
            "--catalog", str(h.OPTICAL_FIXTURE), "--mechanical", str(mechanical)]
    assert main([*args, "--request", str(request), "--out", str(plan)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert main([*args, "--reopen", str(plan)]) == 0
    assert json.loads(capsys.readouterr().out) == first
    assert main([*args, "--reopen", str(plan), "--out", str(plan)]) == 64
    assert json.loads(plan.read_bytes()) == first


def test_known_collision_blocks_the_pinned_hole_and_moves_automatic_fixation(kit):
    _, fields, raw, project = kit
    doc = json.loads(raw)
    region = dict(min_mm=[18, 7, 6], max_mm=[23, 11, 8])
    for item in doc["identities"]:
        if item["kind"] == "POST_HOLDER":
            item.update(knob_solid_mm=region)
        elif item["kind"] == "FORK_CLAMP":
            item.update(arm_solid_mm=region, contact_thickness_mm=8, slot_end_mm=38)
    mechanical = canonical_mechanical_bytes(seal_mechanical_document(doc))
    planner = TubePlanner(mechanical, h.OPTICAL_FIXTURE.read_bytes(), project=project, instance="L1")
    fields.update(post_xy_mm=[100., 112.5], translation_mm=[88.99960159204453, 112.5, 60.4])
    with pytest.raises(ValueError, match="KNOB_INTERFERENCE"):
        planner.derive(planner.request(dict(fields, hole=[5, 4])))
    automatic = planner.derive(planner.request(fields))
    assert automatic["placement"]["hole"] != [5, 4]
    assert "KNOB_OUTLINE_OVERLAP" not in automatic["unverified"]
    opposite = planner.edit(automatic, {"hole": [2, 4]})
    assert opposite["placement"]["hole"] == [2, 4]
