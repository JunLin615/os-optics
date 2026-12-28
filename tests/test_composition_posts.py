"""An explicitly approved post substitution is a fresh fit on the existing Project, never a relabeled stock trial."""

from copy import deepcopy
import json

import pytest

from os_optics.assembly_plan import derive_plan
from os_optics.assembly_plan.component_trials import TrialError
from os_optics.assembly_plan.composition import digest
from os_optics.assembly_plan.composition_mounts import post_joint
from os_optics.assembly_plan.composition_posts import reselect_joint
from test_component_micro import inputs as inputs
from test_composition_support import package as package
from test_composition_target import _planner as lens
from test_iris_kernel import HOLDER, POST
from test_plan_lens_seat import packed
from test_project_fit import _planner as plate

SHORT = POST.replace("L75", "L50")


def _short(files, **changes):
    base, raw = files
    doc = json.loads(base)
    post = deepcopy(next(row for row in doc["identities"] if row["opensci_sku"] == POST))
    post.update(opensci_sku=SHORT, length_mm=50, upper_thread_marked_depth_mm=6)
    post.update(changes)
    post["visual"][0]["length_mm"] = 50
    body, stud = post["collision"]["bodies"]
    body["max_mm"][2] = 50
    stud["center_mm"][2] -= 25
    doc["identities"].append(post)
    doc["identities"].sort(key=lambda row: row["opensci_sku"])
    return packed(doc), raw


def _lower(planner, tmp_path, height):
    path = tmp_path / "lower"
    derive_plan(planner.native[1].project.payload(), out_dir=path, catalog=planner.optical,
                mechanical=[planner.mechanical], options={"beam_height_mm": height})
    planner.path = path
    planner._bind()


def _request(rows, recipe):
    entry = rows["recipes"][recipe]
    return dict(board_sku=rows["board_sku"], base_digest=rows["bindings"]["base_digest"],
                groups=[dict(id="seat", require_board=True, choices=[dict(entry["choice"], approve=entry["requires"])])])


def test_reselect_post_preserves_original_choice_and_checks_changed_stud_collision_and_view(tmp_path, package):
    planner = lens(tmp_path, _short(package))
    original = _request(planner.candidates(instance="L"), "seated")
    old = planner.solve(original)
    assert "post_sku" not in old["groups"]["seat"]
    original["groups"][0]["choices"][0]["approve"].append("RESELECT_POST")
    first = planner.solve(original)["groups"]["seat"]
    assert first["post_sku"] == first["reference_post_sku"] == POST and not first["post_reselected"]
    assert planner.reopen(old) == old

    _lower(planner, tmp_path, 95)
    found = planner.candidates(instance="L")
    row = found["recipes"]["seated"]
    assert row["requires"] == ["CHANGE_STUD", "CHANGE_RING", "RESELECT_POST"]
    assert row["post_sku"] == SHORT and row["holder_sku"] == HOLDER and not row["holder_reselected"]
    req = _request(found, "seated")
    snapshot = planner.solve(req)
    seat = snapshot["groups"]["seat"]
    assert seat["post_reselected"] and seat["post_fit"]["top_z_mm"] == 70
    assert seat["insertion_mm"] == 30 and seat["stud_fit"]["post_mark_margin_mm"] == 1
    post, = (p for p in snapshot["design_bom"]["parts"] if p["id"] == "seat.post")
    assert post["sku"] == SHORT and post["pose"]["position_mm"][2] == 20
    assert [box[2::3] for box in post["bounds_mm"]] == [[20, 70], [65, 70], [70, 73]]
    assert planner.reopen(snapshot) == snapshot
    assert any(p.part_id == "seat.post" and p.meshes for p in planner.scene(snapshot).parts)
    stale = deepcopy(snapshot)
    stale["groups"]["seat"]["post_sku"] = POST
    stale["digest"] = digest({k: v for k, v in stale.items() if k != "digest"})
    with pytest.raises(TrialError, match="STALE_OR_INCONSISTENT_COMPOSITION"):
        planner.reopen(stale)
    choice = req["groups"][0]["choices"][0]
    choice["grid"] = seat["grid"]
    with pytest.raises(TrialError) as occupied:
        planner.solve(dict(req, occupied=[seat["grid"]]))
    assert occupied.value.details["failures"][0]["details"]["failures"][0]["reason"] == "BOARD_HOLE_OCCUPIED"
    choice["approve"][-1] = "RESELECT_SUPPORT"
    with pytest.raises(TrialError) as refused:
        planner.solve(req)
    assert refused.value.details["failures"][0]["reason"] == "NO_COMPATIBLE_HOLDER"


@pytest.mark.parametrize("change,error", [
    (dict(upper_effective_thread_depth_mm=4), "INVALID_STUD_INSERTION"),
    (dict(upper_tapped_thread="M3"), "STUD_THREAD_MISMATCH"),
    (dict(top_stud_removable=False), "REMOVE_ORIGINAL_STUD_REQUIRED"),
    (dict(top_relief_mm=3), "POST_END_MISMATCH"),
])
def test_post_replacement_does_not_inherit_the_original_rod_checks(tmp_path, package, change, error):
    planner = lens(tmp_path, _short(package, **change))
    _lower(planner, tmp_path, 95)
    found = planner.candidates(instance="L")
    assert not found["recipes"]
    assert found["rejected"]["seated"]["details"]["failures"][0]["reason"] == error


def test_bottom_relief_counts_against_contact_after_shortening_the_rod(tmp_path, package):
    # A 30 mm insertion now has only 4 mm of full-diameter contact. The holder requires at least 5 mm.
    planner = lens(tmp_path, _short(package, bottom_relief_mm=26))
    _lower(planner, tmp_path, 95)
    found = planner.candidates(instance="L")
    assert not found["recipes"] and found["rejected"]["seated"]["reason"] == "NO_COMPATIBLE_SUPPORT"


def test_lowering_the_axis_may_require_both_independent_approvals(tmp_path, package):
    base, raw = _short(package)
    doc = json.loads(base)
    lower = deepcopy(next(row for row in doc["identities"] if row["opensci_sku"] == HOLDER))
    lower.update(opensci_sku=HOLDER.replace("H50", "H40"), height_mm=40, through_depth_mm=40)
    tube, = (part for part in lower["visual"] if part["length_mm"] > 5)
    tube["length_mm"] = 35
    lower["collision"]["bodies"][0].update(height_mm=40, center_mm=[0, 0, 20])
    doc["identities"].append(lower)
    doc["identities"].sort(key=lambda row: row["opensci_sku"])
    planner = lens(tmp_path, (packed(doc), raw))
    _lower(planner, tmp_path, 79)
    found = planner.candidates(instance="L")
    req = _request(found, "seated")
    seat = planner.solve(req)["groups"]["seat"]
    assert seat["holder_reselected"] and seat["post_reselected"]
    assert seat["holder_sku"] == lower["opensci_sku"] and seat["post_sku"] == SHORT and seat["insertion_mm"] == 36
    for approval in ("RESELECT_SUPPORT", "RESELECT_POST"):
        omitted = deepcopy(req)
        omitted["groups"][0]["choices"][0]["approve"].remove(approval)
        with pytest.raises(TrialError, match="FIXED_LAYOUT_REJECTED"):
            planner.solve(omitted)


def test_post_replacement_keeps_preview_opt_in_and_measurement_bound_to_reference(tmp_path, inputs):
    planner = plate(_short(inputs), tmp_path, restricted=True)
    _lower(planner, tmp_path, 95)
    assert not planner.candidates(instance="HWP")["recipes"]
    found = planner.candidates(instance="HWP", geometry_only=True)
    assert found["recipes"]["plate"]["requires"] == ["GEOMETRY_ONLY", "RESELECT_POST"]
    snapshot = planner.solve(_request(found, "plate"))
    seat = snapshot["groups"]["seat"]
    assert seat["scope"] == "GEOMETRY_ONLY" and seat["post_sku"] == SHORT and not snapshot["purchase_bom"]
    assert seat["joint"]["margins_mm"]["upper_thread_marked_depth_mm"] == 2
    assert "POST_END_EQUIVALENCE_ASSUMED" in seat["joint"]["warnings"]
    assert "measurement_sha256" not in seat["joint"]
    assert seat["joint"]["reference_measurement_sha256"] == planner.recipes["plate"]["joint"]["evidence"]["measurement_sha256"]
    assert planner.reopen(snapshot) == snapshot


def _replacement(planner):
    spec = deepcopy(planner.recipes["plate"])
    spec["joint"]["request"] = dict(mode="REPLACE", model="short")
    replacement = dict(thread="M4", model="short", length_mm=6, mount_insert_mm=4)
    spec["joint"]["evidence"].update(mode="REPLACE", replacement=replacement, gauge_depth_mm=4)
    return spec


def test_stock_tip_with_another_post_thread_cannot_borrow_the_reference_gauge(tmp_path, inputs):
    planner = plate(_short(inputs, upper_tapped_thread="M3"), tmp_path)
    spec = planner.recipes["plate"]
    with pytest.raises(TrialError, match="STUD_THREAD_MISMATCH"):
        reselect_joint(planner, spec, post_joint(planner, spec), SHORT)


def test_replacement_stud_uses_actual_post_limits_and_both_collision_segments(tmp_path, inputs):
    planner = plate(_short(inputs, upper_effective_thread_depth_mm=2), tmp_path)
    spec = _replacement(planner)
    joint = post_joint(planner, spec)
    changed = reselect_joint(planner, spec, joint, SHORT)
    assert changed["margins_mm"]["upper_effective_thread_depth_mm"] == 0
    assert "AT_AXIAL_LIMIT" in changed["warnings"]
    body, inside, tip = changed["post_collision"]["bodies"]
    assert body["max_mm"][2] == 50
    assert (inside["center_mm"][2], inside["height_mm"]) == (49, 2)
    assert (tip["center_mm"][2], tip["height_mm"]) == (52, 4)
    assert joint == post_joint(planner, spec)
    spec["joint"]["post"] = planner.identities[SHORT]
    with pytest.raises(TrialError, match="JOINT_IDENTITY_MISMATCH"):
        post_joint(planner, spec)


@pytest.mark.parametrize("change,error", [
    (dict(upper_effective_thread_depth_mm=1), "STUD_INSERTION_OVERRUN"),
    (dict(upper_tapped_thread="M3"), "STUD_THREAD_MISMATCH"),
    (dict(top_stud_removable=False), "REMOVE_ORIGINAL_STUD_REQUIRED"),
])
def test_replacement_stud_rejects_wrong_tapped_end(tmp_path, inputs, change, error):
    planner = plate(_short(inputs, **change), tmp_path)
    spec = _replacement(planner)
    with pytest.raises(TrialError, match=error):
        reselect_joint(planner, spec, post_joint(planner, spec), SHORT)
