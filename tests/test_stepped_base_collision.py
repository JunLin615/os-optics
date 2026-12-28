"""Ordinary and composed supports agree on the footprint of a documented stepped base."""

from dataclasses import replace
import json

import pytest
import test_component_micro
from test_composition_support import package as package, request, sha
from test_iris_kernel import BOARD, FORK, HOLDER, POST
from test_plan_collision import box, cylinder
from test_plan_lens_seat import packed

from os_optics.assembly_plan.component_trials import TrialError
from os_optics.assembly_plan.composition import CompositionPlanner
from os_optics.assembly_plan.composition_layout import Layout, yaw
from os_optics.assembly_plan.kernel.assemble import collision_bodies, holder_bodies
from os_optics.assembly_plan.kernel.geometry import Pose, YawBox, overlap_depth

micro_inputs = test_component_micro.inputs


@pytest.fixture
def inputs(micro_inputs):
    data, case = micro_inputs
    doc = json.loads(data)
    holder = next(p for p in doc["identities"] if p["opensci_sku"] == HOLDER)
    holder["basis"].update({"base.diameter_mm": "DATASHEET", "base.thickness_mm": "DATASHEET",
                            "tube_diameter_mm": "DATASHEET", "height_mm": "DATASHEET"})
    # Outward rounding is asymmetric. The lower collar and flange share one proxy.
    holder["collision"]["bodies"] = [
        box("b0", [-16.001, -16.001, -0.001], [16.001, 16, 12]),
        dict(cylinder(12.58, 45), id="b1", center_mm=[0, 0, 27.5]),
        box("b2", [-7, -21, 32], [7, -10, 47]),
    ]
    return packed(doc), case


@pytest.fixture
def planner(package):
    data, library = package
    return CompositionPlanner(data, b"{}", library, trusted_sha256=sha(library))


def test_post_holder_on_existing_board_and_new_support(planner):
    # The two square proxies overlap by 1 mm, while the axis separation is 43.24 mm.
    for legacy in (True, False):
        state = Layout(planner, planner.catalog.member(BOARD), {}, legacy=legacy)
        state.add("native", HOLDER, "POST_HOLDER", Pose((100, 100, 0)), "board")
        state.group = "observation"
        if legacy:
            with pytest.raises(TrialError, match="INTER_GROUP_COLLISION"):
                state.add("screen", HOLDER, "POST_HOLDER", Pose((131, 130.14, 0)), "board")
        else:
            state.add("screen", HOLDER, "POST_HOLDER", Pose((131, 130.14, 0)), "board")
            assert not state.risks
            state.group = "other"
            with pytest.raises(TrialError, match="INTER_GROUP_COLLISION"):
                state.add("touching", HOLDER, "POST_HOLDER", Pose((122, 78, 0)), "board")


def test_ordinary_pair_keeps_the_knob_clamp_and_padding(planner):
    part = planner.catalog.member(HOLDER)
    pair = part.paired(planner.catalog.member(POST), planner.catalog.member(FORK))
    base, tube, knob, fork = holder_bodies(pair, "left", Pose((100, 100, 0), yaw(90)), fork=True)
    assert base.cylindrical and base.z_range() == (-0.001, 12)
    assert tube.cylindrical and not knob.cylindrical and not fork.cylindrical
    corner = collision_bodies(part, "corner", Pose((131, 130.14, 0)))[0]
    near = collision_bodies(part, "near", Pose((132.001, 100, 0)))[0]
    assert overlap_depth(base, corner) < 0
    assert overlap_depth(base, near) == pytest.approx(0.001)
    assert overlap_depth(base.inflated(6), corner.inflated(6)) > 0
    assert overlap_depth(knob, YawBox("obstacle", (99, 80, 36), (101, 81, 37), Pose((0, 0, 0)))) > 0
    assert overlap_depth(fork, YawBox("obstacle", (99, 138, 1), (101, 139, 2), Pose((0, 0, 0)))) > 0


def test_clear_bases_do_not_hide_a_knob(planner):
    state = Layout(planner, planner.catalog.member(BOARD), {})
    state.add("first", HOLDER, "POST_HOLDER", Pose((100, 100, 0)), "board")
    state.group = "new"
    with pytest.raises(TrialError, match="INTER_GROUP_COLLISION") as exc:
        state.add("second", HOLDER, "POST_HOLDER", Pose((100, 133, 0)), "board")
    # 33 mm separates the bases. The side control extends 21 mm towards a 12.58 mm barrel.
    assert exc.value.details["depth_mm"] == pytest.approx(0.58)


def test_custom_profiles_are_not_refined_by_sku(planner):
    state = Layout(planner, planner.catalog.member(BOARD), {})
    state.add("first", HOLDER, "POST_HOLDER", Pose((100, 100, 0)), "board")
    state.group = "new"
    diagonal = Pose((124, 124, 0))
    state.add("ordinary", HOLDER, "POST_HOLDER", diagonal, "board")
    with pytest.raises(TrialError, match="INTER_GROUP_COLLISION"):
        state.add("custom", HOLDER, "POST_HOLDER", diagonal, "board", profile=planner.identities[HOLDER]["collision"])


@pytest.mark.parametrize("issue", ["assumed", "missing", "off_center", "protruding", "merged", "tilted",
                                   "no_tube", "no_knob"])
def test_uncertain_or_inconsistent_shapes_stay_boxes(planner, issue):
    part = planner.catalog.member(HOLDER)
    pose = Pose((100, 100, 0))
    foot, tube, knob = part.collision.bodies
    if issue in ("assumed", "missing"):
        basis = dict(part.basis)
        del basis["base.diameter_mm"]
        if issue == "assumed":
            basis["base.diameter_mm"] = "PREVIEW_ASSUMPTION"
        part = replace(part, basis=tuple(basis.items()))
    elif issue == "tilted":
        pose = Pose(pose.position, (0.8, 0.6, 0, 0))
    elif issue in ("no_tube", "no_knob"):
        bodies = (foot, knob) if issue == "no_tube" else (foot, tube)
        part = replace(part, collision=part.collision.model_copy(update={"bodies": bodies}))
    else:
        foot = foot.model_copy(update={"max_mm": dict(
            off_center=(15.5, 16, 12), protruding=(18, 16, 12), merged=(16, 16, 50))[issue]})
        part = replace(part, collision=part.collision.model_copy(update={"bodies": (foot, tube, knob)}))
    assert not collision_bodies(part, "unknown", pose)[0].cylindrical


def test_legacy_replay_preserves_rejected_choice_and_exact_position(planner):
    spec = request()
    first = planner.solve(spec)
    sleeve = next(p for p in first["design_bom"]["parts"] if p["role"] == "POST_HOLDER")
    x, y, _ = sleeve["pose"]["position_mm"]
    spec["obstacles_mm"] = [[x - 15, y + 14, 1, x - 14, y + 15, 2]]
    spec["groups"][0]["choices"].append(request((9, 5))["groups"][0]["choices"][0])
    old = planner._replay([spec], legacy_count=1)
    current = planner.solve(spec)
    assert old["occupied"][0]["grid"] == [9, 5]
    assert current["occupied"][0]["grid"] == [6, 5]
    assert old["search"]["failures"][0]["reason"] == "INTER_GROUP_COLLISION"
    assert not current["search"]["failures"]
    assert planner.reopen(old) == old
    assert planner.reopen(current) == current
