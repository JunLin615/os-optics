"""A hypothetical reducer on the measured bottom pilot must leave the original bore untyped."""

from copy import deepcopy

import pytest
from test_plan_clear_edge import row as edge  # noqa: F401

from os_optics.assembly_plan.component_trials import TrialError
from os_optics.assembly_plan.mount_receiver import solve_receiver
from os_optics.assembly_plan.reference_mirror import _joint, place
from os_optics.assembly_plan.translation_stage_plan import _digest


@pytest.fixture
def case(edge):  # noqa: F811
    request = dict(case_id="central-plane", installation_face="Z_LOW")
    receiver = dict(opensci_sku="example")
    evidence = dict(
        identity_digest=_digest(edge),
        receiver_digest=_digest(receiver),
        tested_request=request,
        bore_interval_mm=[1, 8],
        protrusion_bounds_mm=[-12, 1, -3, -9, 6, 4],
    )
    original = solve_receiver(edge, receiver, request, evidence)
    post = dict(length_mm=80, diameter_mm=13, upper_tapped_thread="M5", upper_thread_marked_depth_mm=6)
    parameters = dict(
        mount_thread=dict(value="M8", basis="ASSUMED"),
        mount_pitch_mm=dict(value=1, basis="ASSUMED"),
        post_thread=dict(value="M5", basis="DOCUMENTED"),
        post_insert_mm=dict(value=3, basis="ASSUMED"),
        mount_insert_mm=dict(value=6, basis="ASSUMED"),
        pilot_diameter_mm=dict(value=7, basis="MEASURED"),
        entry_diameter_mm=dict(value=8.5, basis="MEASURED"),
        adjuster_gap_mm=dict(value=4, basis="MEASURED"),
        bearing_area_mm2=dict(value=35, basis="MEASURED"),
        stud_length_mm=dict(value=9, basis="DERIVED", uses_assumptions=True),
        pilot_overlap_mm=dict(value=5, basis="DERIVED", uses_assumptions=True),
    )
    return post, original, parameters


def test_both_ends_of_reducer_are_distinct_and_pilot_is_still_untyped(case):
    before = deepcopy(case)
    stud, joint = _joint(*case)
    assert stud["basis"] == "ASSUMED"
    assert (stud["post_thread"], stud["mount_thread"]) == ("M5", "M8")
    assert stud["post_insert_mm"] + stud["mount_insert_mm"] == stud["length_mm"]
    assert joint["connection"] == "ASSUMED_REFERENCE" and joint["physical_fit"] == "UNVERIFIED"
    assert joint["pilot_margin_mm"] == 2 and joint["post_radial_margin_mm"] > 0
    assert case == before and case[1]["geometry_status"] == "LOCAL_ONLY"


@pytest.mark.parametrize(
    "key, change, code",
    [
        ("mount_thread", dict(basis="MEASURED"), "INVALID_MIRROR_BASIS"),
        ("mount_thread", dict(value="M9"), "REFERENCE_STUD_MISMATCH"),
        ("post_thread", dict(value="M4"), "REFERENCE_STUD_MISMATCH"),
        ("mount_pitch_mm", dict(value=0.8), "REFERENCE_STUD_MISMATCH"),
        ("entry_diameter_mm", dict(value=8), "REFERENCE_STUD_MISMATCH"),
        ("post_insert_mm", dict(value=True), "INVALID_MIRROR_DIMENSION"),
        ("mount_insert_mm", dict(value=1), "STUD_INSERTION_OVERRUN"),
        ("stud_length_mm", dict(value=10), "STUD_INSERTION_OVERRUN"),
        ("pilot_overlap_mm", dict(uses_assumptions=False), "INVALID_MIRROR_BASIS"),
        ("pilot_overlap_mm", dict(value=4), "PILOT_INTERVAL_MISMATCH"),
        ("bearing_area_mm2", dict(value=100), "MIRROR_POST_CLEARANCE"),
        ("adjuster_gap_mm", dict(value=0.1), "MIRROR_POST_CLEARANCE"),
    ],
)
def test_reference_cannot_relabel_thread_or_override_witnesses(case, key, change, code):
    case[2][key].update(change)
    with pytest.raises(TrialError, match=code):
        _joint(*case)


def test_clearance_witnesses_are_bottom_only_and_respect_known_depth(case):
    post, original, _ = case
    original["installation_face"] = "Y_LOW"
    with pytest.raises(TrialError, match="UNREVIEWED_MIRROR_FACE"):
        _joint(*case)
    original["installation_face"] = "Z_LOW"
    post["upper_effective_thread_depth_mm"] = 2
    with pytest.raises(TrialError, match="STUD_INSERTION_OVERRUN"):
        _joint(*case)
    post["upper_effective_thread_depth_mm"] = 4
    original["checks"]["protrusion_bounds_mm"] = [-9, -2, -3, 1, 6, 4]
    with pytest.raises(TrialError, match="MIRROR_POST_CLEARANCE"):
        _joint(*case)


def test_general_preview_permission_does_not_authorize_tapping():
    choice = dict(approve=["REFERENCE_ASSEMBLY", "REMOVE_ORIGINAL_STUD", "REPLACEMENT_STUD", "TRIAL_OPTIC"])
    with pytest.raises(TrialError, match="APPROVAL_REQUIRED") as exc:
        place(None, None, None, choice)
    assert exc.value.details["actions"] == ["ASSUMED_TAPPED_MOUNT"]
