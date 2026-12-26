"""Synthetic assumed post joint with an otherwise non-attachable mount."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_post_joint import _joint, _update

from os_optics.assembly_plan.component_trials import TrialError
from os_optics.assembly_plan.post_joint import solve_joint
from os_optics.assembly_plan.reference_post import _attachment, place


def _case(conflict=False):
    raw = _joint("REPLACE" if conflict else "ALIGN_ONLY")
    if conflict:
        _update(raw, "identity", cube_seat={"model_version_conflict": True})
    params = dict(
        pilot_diameter_mm=dict(value=4.2, basis="MEASURED"),
        screened_depth_mm=dict(value=raw["evidence"]["gauge_depth_mm"], basis="MEASURED"),
        seat_origin_mm=dict(value=[0, 0, 0], basis="ASSUMED" if conflict else "INFERRED"),
        mount_thread=dict(value="M5", basis="ASSUMED"),
        stud_length_mm=dict(value=9, basis="SELECTED"),
        stud_end=dict(value="FLAT", basis="ASSUMED"),
        mount_insert_mm=dict(value=4, basis="ASSUMED"),
        post_insert_mm=dict(value=5, basis="DERIVED", uses_assumptions=True),
    )
    return raw, params


@pytest.mark.parametrize("conflict", [False, True])
def test_reference_joint_preserves_source_limits_and_replaces_only_once(conflict):
    raw, params = _case(conflict)
    before = deepcopy(raw)
    shape, stud, removed, joint = _attachment(raw, params)
    assert raw == before
    legacy = solve_joint(**raw)
    assert legacy["connection"] == joint["source_connection"] == ("VIRTUAL_ONLY" if conflict else "ALIGN_ONLY")
    assert joint["connection"] == "ASSUMED_REFERENCE" and joint["physical_fit"] == "UNVERIFIED"
    assert joint["source_warnings"] == legacy["warnings"]
    assert "UNFASTENED_ALIGNMENT" not in joint["warnings"]
    assert ("MODEL_VERSION_CONFLICT" if conflict else "MOUNT_THREAD_UNKNOWN") in joint["warnings"]
    assert shape["bounds_mm"][-1] == 64
    assert removed == [dict(purpose="ORIGINAL_STUD", model="M5", quantity=1)]
    assert stud["basis"] == "ASSUMED" and stud["quantity"] == 1 and stud["thread"] == "M5"
    assert stud["mount_insert_mm"] == 4 and stud["post_insert_mm"] == 5
    assert raw["identity"].get("post_thread") == ("M5" if conflict else None)


@pytest.mark.parametrize(
    "field, update, reason",
    [
        ("mount_thread", {"basis": "MEASURED"}, "INVALID_JOINT_BASIS"),
        ("mount_thread", {"value": "M4"}, "REFERENCE_STUD_MISMATCH"),
        ("post_insert_mm", {"uses_assumptions": False}, "INVALID_JOINT_BASIS"),
        ("post_insert_mm", {"value": 3}, "INVALID_STUD_INSERTION"),
        ("seat_origin_mm", {"value": [0, 1, 0]}, "POST_FACE_MISMATCH"),
        ("stud_end", {"value": "CONE"}, "REFERENCE_STUD_MISMATCH"),
        ("screened_depth_mm", {"value": 10}, "UNREVIEWED_PILOT_SCREEN"),
        ("pilot_diameter_mm", {"value": 5}, "UNREVIEWED_PILOT_SCREEN"),
        ("mount_insert_mm", {"value": True}, "INVALID_STUD_INSERTION"),
        ("mount_insert_mm", {"value": float("nan")}, "INVALID_STUD_INSERTION"),
    ],
)
def test_reference_joint_rejects_modified_limits_and_false_certainty(field, update, reason):
    raw, params = _case()
    params[field].update(update)
    with pytest.raises(TrialError, match=reason):
        _attachment(raw, params)


def test_reference_checks_both_ends_and_never_relaxes_the_known_trial():
    raw, params = _case()
    params["mount_insert_mm"]["value"] = 8
    params["post_insert_mm"]["value"] = 1
    with pytest.raises(TrialError, match="INVALID_STUD_INSERTION"):
        _attachment(raw, params)
    raw, params = _case()
    _update(raw, "post", upper_effective_thread_depth_mm=4.9)
    with pytest.raises(TrialError, match="STUD_INSERTION_OVERRUN"):
        _attachment(raw, params)
    raw, params = _case(True)
    params["mount_insert_mm"]["value"] = 3
    params["post_insert_mm"]["value"] = 6
    with pytest.raises(TrialError, match="QUARANTINED_JOINT_CHANGED"):
        _attachment(raw, params)
    with pytest.raises(TrialError, match="UNSUPPORTED_REFERENCE_JOINT"):
        _attachment(_joint(), params)


def test_conflicting_model_requires_its_own_authorization_before_any_placement():
    raw, params = _case(True)
    planner = SimpleNamespace(identities={"M": raw["identity"], "P": raw["post"]})
    spec = dict(sku="M", support=dict(post_sku="P"), joint=raw, reference=dict(parameters=params))
    choice = dict(approve=["REFERENCE_ASSEMBLY", "TRIAL_OPTIC", "REMOVE_ORIGINAL_STUD", "REPLACEMENT_STUD"])
    with pytest.raises(TrialError, match="APPROVAL_REQUIRED") as exc:
        place(planner, None, spec, choice)
    assert exc.value.details["actions"] == ["ACCEPT_MODEL_CONFLICT"]
