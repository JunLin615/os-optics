"""Screen only the bound nominal axis through a static accessory's known opening."""

from types import SimpleNamespace

import pytest

from os_optics.assembly_plan.component_trials import TrialError
from os_optics.assembly_plan.composition import _validate
from os_optics.assembly_plan.composition_layout import Layout, envelope, yaw
from os_optics.assembly_plan.kernel.geometry import Pose, rotate


def _screen(*, request=None, kind="IRIS_DIAPHRAGM", angle=0, offset=0, bend=0, reverse=False,
            opening=6.0, fit=4.0, instance="stop", split=False, truncated=False, bound=True, shifted=False):
    board = SimpleNamespace(identity="base", size_x_mm=200, size_y_mm=200, thickness_mm=10)
    tube = kind == "LENS_TUBE"
    height = 0 if tube else 15
    bounds = [0, -10, -10, 10, 10, 10] if tube else [-4, -20, 0, 4, 20, 35]
    part = dict(kind=kind, collision=envelope(bounds), centre_height_mm=height, aperture_range_mm=[1, 16],
                ring_opening_mm=8, bore_diameter_mm=12, clamp_inner_diameter_mm=20)
    planner = SimpleNamespace(native=None, identities={"part": part})
    if kind == "MOUNT":
        part.update(mount_kind="SELF_CENTERING", self_centering=dict(optic_axis_origin_mm=[0, 0, height]))
    state = Layout(planner, board, {"check_openings": True} if request is None else request)
    frame = Pose((70.0, 90.0, 65.0 - height), yaw(angle))
    centre = frame.apply((0, 0, height))
    placement = dict(axis=rotate(frame.rotation, (1, 0, 0)), optic_mm=centre, clamp_center_mm=centre,
                     tube_start_mm=centre, opening_diameter_mm=opening, fit=dict(trial_clear_aperture_mm=fit))
    if kind == "MOUNT" and fit:
        placement["verified_bore_mm"] = fit
    state.add("target", "target", "COMPONENT" if kind == "IRIS_DIAPHRAGM" else "OPTIC",
              Pose(centre), None, project_instance="stop")
    state.group = "carrier"
    # An optic in a tube can be axially displaced from the clamp.
    target_x = 5 if tube else (-12 if kind == "TUBE_CLAMP" else 0)
    xs = (20, target_x, -20) if reverse else (-20, target_x, 20)
    a, b, c = (frame.apply((x, offset, height + (bend if x == target_x else 0))) for x in xs)
    state.beams = [("beam", a, b, ("source", instance))]
    if not truncated:
        state.beams.append(("branch" if split else "beam", b, c, (instance, "end")))
    if shifted:
        frame = Pose(frame.apply((0, 0, 1)), frame.rotation)
    state.add("accessory", "part", kind, frame, "board", opening=("target" if bound else None, placement))
    return state.export()


def test_optional_check_preserves_the_original_design_and_old_results():
    legacy = _screen(request={})
    assert legacy == _screen(request={"check_openings": False})
    assert "openings" not in legacy["screening"]
    assert len(legacy["screening"]["risks"]) == 2
    checked = _screen()
    assert legacy["design_bom"] == checked["design_bom"]
    assert checked["purchase_bom"] == [] and not checked["screening"]["risks"]
    assert [r["segment"] for r in checked["screening"]["openings"]] == [0, 1]
    with pytest.raises(TrialError, match="INVALID_OPENING_CHECK"):
        _validate(dict(board_sku="base", groups=[], check_openings=1))


@pytest.mark.parametrize("kind,margin,count", [
    ("IRIS_DIAPHRAGM", 3, 2), ("LENS_TUBE", 2, 2), ("TUBE_CLAMP", 2, 1), ("MOUNT", 2, 2),
])
def test_reverse_axis_at_a_yaw_uses_the_real_setting_or_loaded_fit(kind, margin, count):
    result = _screen(kind=kind, reverse=True, angle=18)["screening"]
    assert not result["risks"] and len(result["openings"]) == count
    for row in result["openings"]:
        assert row["item"] == "accessory" and row["instance"] == "stop" and row["beam"] == "beam"
        assert row["axis_clearance_mm"] == pytest.approx(margin)
        assert row["scope"] == "NOMINAL_AXIS_ONLY"


@pytest.mark.parametrize("options", [
    dict(instance="neighbour"), dict(split=True), dict(truncated=True), dict(shifted=True), dict(bound=False),
    dict(opening=17), dict(kind="LENS_TUBE", fit=None), dict(kind="TUBE_CLAMP", fit=None),
    dict(kind="MOUNT", fit=None), dict(kind="MOUNT", instance="another"),
])
def test_unknown_openings_and_incomplete_or_unrelated_traversals_keep_the_warning(options):
    result = _screen(**options)["screening"]
    assert not result["openings"]
    assert {r["code"] for r in result["risks"]} == {"BEAM_ENVELOPE_OVERLAP"}


@pytest.mark.parametrize("offset,bend,risk", [
    (1, 0, "BEAM_AXIS_OFF_CENTER"), (0, 1, "BEAM_AXIS_OBLIQUE"),
    (3, 0, "BEAM_OPENING_MARGIN_EXHAUSTED"), (0, 4, "BEAM_OPENING_MARGIN_EXHAUSTED"),
])
def test_decentring_obliquity_and_rim_contact_are_not_passes(offset, bend, risk):
    result = _screen(offset=offset, bend=bend)["screening"]
    assert [r["code"] for r in result["risks"]] == [risk, risk]
    assert all(r["axis_clearance_mm"] == 3 - max(offset, bend) for r in result["openings"])
