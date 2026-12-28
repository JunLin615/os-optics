"""The optical prescription determines split-beam displacement. An aligned opening and an offset one
on the same beam must remain distinguishable, including after offline replay and a board rotation.
"""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

import local_helpers as optics
import plan_helpers as plans
from os_optics import assembly_plan as ap
from os_optics.assembly_plan.component_trials import TrialError
from os_optics.assembly_plan.composition_layout import Layout, envelope, yaw
from os_optics.assembly_plan.composition_openings import opening_checks
from os_optics.assembly_plan.contract import AssemblyPlanError, AssemblyPlanRevisionV1
from os_optics.assembly_plan.kernel.geometry import Pose, YawBox, rotate
from os_optics.assembly_plan.run_axes import matched_axes
from os_optics.local import run_optical_project
from os_optics.viewer.composition import _screened_beams
from os_optics.viewer import plan_view_scene


def _project():
    iris = dict(instance_id="IR", optical_role="aperture", optical_model_id="stop",
                nominal_pose=dict(position_mm=[35., -0.332727, 0.], quaternion_wxyz=list(optics.ALONG_X)),
                custom_part=dict(custom_part_key="iris", description="Manual iris"))
    doc = optics.project(
        [optics.source(position=(-80., 0., 0.)),
         optics.element("BS", "splitter", optics.PLATE_BS, (0., 0., 0.), optics.FOLD_X_TO_Y), iris],
        [dict(optics.plane("R", (0., 60., 0.), optics.ALONG_Y), absorbing=True),
         dict(optics.plane("T", (60., 0., 0.)), absorbing=True),
         optics.plane("pass", (30., 0., 0.))],
    )
    model = dict(model_kind="APERTURE_STOP", model_version="1", status="SPECIFIED", opening_radius_mm="3", edge_radius_mm="8")
    return dict(doc, optical_models=[dict(model_id="stop", model=model)])


def _plan(tmp_path, run, project=None):
    catalog = plans.catalog()
    path = tmp_path / "plan"
    ap.derive_plan(project or _project(), catalog=catalog, out_dir=path, mechanical=plans.MECHANICAL, run=run)
    return ap.open_plan(path, catalog=catalog, mechanical=plans.MECHANICAL)


@pytest.fixture
def split(tmp_path):
    run = tmp_path / "run"
    run_optical_project(_project(), catalog=plans.catalog(), output_dir=run)
    plan = _plan(tmp_path, run)
    run.rename(tmp_path / "unmounted")
    return plan


def _screen(rev, context, offset=0.0, *, enable=True):
    board = context.kcatalog.member(rev.item(rev.board_item_id).identity.opensci_sku)
    iris = dict(kind="IRIS_DIAPHRAGM", collision=envelope([-3, -8, -8, 3, 8, 8]), centre_height_mm=0, aperture_range_mm=[1, 6])
    state = Layout(SimpleNamespace(native=(rev, context, []), identities={"iris": iris}), board, {"check_openings": enable})
    frame = Pose(rev.frame.translation_mm, yaw(rev.frame.yaw_deg))
    point = frame.apply((35., -0.332727 + offset, 0.))
    placement = dict(axis=rotate(frame.rotation, (1., 0., 0.)), optic_mm=point, opening_diameter_mm=6)
    state.group = "stop"
    state.add("iris", "iris", "IRIS_DIAPHRAGM", Pose(point, frame.rotation), state.board_id,
              opening=(state.targets["IR"], placement))
    return state.export()["screening"]


def test_derive_replay_and_view_preserve_the_split_and_both_plate_surfaces(split):
    rev, context = split.head, split.context()
    before = _screen(rev, context, enable=False)
    assert "chief_axes" not in before and "openings" not in before
    actual = _screen(rev, context)
    assert not actual["risks"] and len(actual["openings"]) == 2
    assert {v["path_id"] for v in actual["chief_axes"].values()} == {"SRC#0", "SRC#0.0"}
    for opening in actual["openings"]:
        assert opening["scope"] == "RUN_CHIEF_AXIS_ONLY"
        assert opening["axis_clearance_mm"] == pytest.approx(3)
    paths = matched_axes(rev, context)
    assert paths["beam-1"].through == ("SRC", "BS", "BS", "IR", "T")
    assert paths["beam-1a"].through == ("BS", "R")
    scene = plan_view_scene(rev, context)
    view = list(_screened_beams(rev, context, scene.beams))
    assert [b.facts["path_id"] for b in view] == ["SRC#0", "SRC#0.0"]
    assert view[0].runs[0][1][3, 1] == pytest.approx(rev.frame.translation_mm[1] - 0.332727)
    assert view[1].runs[0][1][-1, 1] == pytest.approx(rev.frame.translation_mm[1] + 60)
    data = rev.payload()
    data["bindings"]["optics_run"]["chief_axes"][0]["points_design_mm"][0][1] += 1.
    with pytest.raises(ValueError, match="digest"):
        AssemblyPlanRevisionV1.model_validate(data)


def test_true_offset_and_rim_contact_are_still_reported(split):
    rev = split.edit([dict(op="set_frame", translation_mm=[100., 100., 105.], yaw_deg=90)]).revision
    context = split.context(rev)
    assert not _screen(rev, context)["risks"]
    for offset, code in [(0.332727, "BEAM_AXIS_OFF_CENTER"), (3.0, "BEAM_OPENING_MARGIN_EXHAUSTED")]:
        screen = _screen(rev, context, offset)
        assert [r["code"] for r in screen["risks"]] == [code, code]
        assert screen["openings"][0]["max_axis_offset_mm"] == pytest.approx(offset)


def test_filter_can_create_a_split_even_without_a_splitter_role(tmp_path):
    project = _project()
    project["components"][1] = optics.element("BS", "filter", optics.DICHROIC, (0., 0., 0.), optics.FOLD_X_TO_Y)
    run = tmp_path / "run"
    run_optical_project(project, catalog=plans.catalog(), output_dir=run)
    plan = _plan(tmp_path, run, project)
    assert set(matched_axes(plan.head, plan.context())) == {"beam-1", "beam-1a"}


def test_opaque_part_on_displaced_axis_is_blocked_and_unknown_bore_keeps_its_warning(split):
    rev, context = split.head, split.context()
    board = context.kcatalog.member(rev.item(rev.board_item_id).identity.opensci_sku)
    frame = Pose(rev.frame.translation_mm, yaw(rev.frame.yaw_deg))
    # This stop blocks the displaced beam but is too narrow to intersect the nominal axis.
    point = frame.apply((22., -0.332727, 0.))
    box = YawBox("stop", (-0.1,) * 3, (0.1,) * 3, Pose(point))
    state = Layout(SimpleNamespace(native=(rev, context, []), identities={}), board, {"check_openings": True})
    state.group = "opaque"
    with pytest.raises(TrialError, match="BEAM_AXIS_OBSTRUCTED"):
        state._check("solid", box)
    state._check("screen", box)
    assert state.risks == [dict(code="BEAM_ENVELOPE_OVERLAP", item="stop", beam="beam-1")]


def test_undetected_child_keeps_the_whole_board_nominal(tmp_path):
    project = _project()
    project["observations"][0]["absorbing"] = False
    folder = tmp_path / "run"
    run_optical_project(project, catalog=plans.catalog(), output_dir=folder)
    plan = _plan(tmp_path, folder, project)
    assert len(plan.context().beam_axes) == 2
    assert plan.head.bindings.optics_run.chief_axes is None
    assert {r["code"] for r in _screen(plan.head, plan.context())["risks"]} == {"BEAM_AXIS_OFF_CENTER"}


def test_mixed_parent_or_ambiguous_branch_does_not_replace_nominal_axes(split):
    rev, context = split.head, split.context()
    bound = rev.bindings.optics_run
    root, child = bound.chief_axes
    for other in (child.model_copy(update={"parent_path_id": "different-source"}),
                  child.model_copy(update={"through": root.through, "points_design_mm": root.points_design_mm})):
        trace = bound.model_copy(update={"chief_axes": (root, other)})
        changed = rev.model_copy(update={"bindings": rev.bindings.model_copy(update={"optics_run": trace})})
        assert not matched_axes(changed, context)
        assert _screen(changed, context)["risks"]


def test_missing_branch_changed_route_record_or_project_cannot_clear_a_nominal_warning(split):
    rev, context = split.head, split.context()
    root, child = context.beam_axes
    for other in (replace(context, beam_axes=(root,)),
                  replace(context, beam_axes=(root, replace(child, through=("BS", "other")))),
                  replace(context, project=context.project.model_copy(update={"targets": ()}), local_validation=None)):
        assert not matched_axes(rev, other)
        assert {r["code"] for r in _screen(rev, other)["risks"]} == {"BEAM_AXIS_OFF_CENTER"}
    changed = _project()
    changed["components"][-1]["nominal_pose"]["position_mm"][1] = 0.
    changed = type(context.project).model_validate(changed)
    assert not matched_axes(rev, context.with_project(changed))


def test_record_only_stays_nominal_and_rebinding_a_verified_run_upgrades_only_the_new_head(tmp_path):
    folder = tmp_path / "run"
    record = run_optical_project(_project(), catalog=plans.catalog(), output_dir=folder).local_validation
    plan = _plan(tmp_path, record)
    legacy = plan.head
    assert "chief_axes" not in legacy.payload()["bindings"]["optics_run"]
    assert len(_screen(legacy, plan.context())["risks"]) == 2
    bound = plan.bind_run(folder).revision
    assert not _screen(bound, plan.context())["risks"]
    assert plan.revision(1) == legacy
    result = folder / "simulation_result.json"
    data = json.loads(result.read_bytes())
    data["paths"][0]["segments"][0]["end_mm"][1] += 1
    result.write_text(json.dumps(data))
    with pytest.raises(AssemblyPlanError):
        plan.bind_run(folder)
    assert plan.head == bound


def test_multi_surface_visit_cannot_hide_a_bend_or_stitch_separate_arms():
    part = dict(kind="LENS_TUBE", ring_opening_mm=8, bore_diameter_mm=8, collision=envelope([0, -10, -10, 10, 10, 10]))
    placement = dict(tube_start_mm=(0, 0, 0), axis=(1, 0, 0), fit=dict(trial_clear_aperture_mm=6))
    points = [(-10, 0, 0), (3, 0, 0), (5, 3, 0), (7, 0, 0), (20, 0, 0)]
    names = ("source", "lens", "lens", "lens", "exit")
    beams = [("beam", a, b, names[i:i+2]) for i, (a, b) in enumerate(zip(points, points[1:], strict=False))]
    checks = opening_checks(beams, "lens", part, placement, Pose((0, 0, 0)), traced=True)
    assert len(checks) == 4 and all(r["risk"] == "BEAM_OPENING_MARGIN_EXHAUSTED" for r in checks.values())
    beams[2] = ("other", *beams[2][1:])
    assert not opening_checks(beams, "lens", part, placement, Pose((0, 0, 0)), traced=True)


def test_one_binding_per_projection_and_no_writer_readback(tmp_path, monkeypatch):
    from os_optics.assembly_plan import projection
    from os_optics.local import json_api, verify_run_artifacts
    from os_optics.optical_view import builder

    calls = []
    for module, name in ((builder, "_bind"), (builder, "_check_trace"), (projection, "check_local_validation_binding")):
        def counted(*args, original=getattr(module, name), label=name, **kwargs):
            calls.append(label)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    directory = tmp_path / "run"
    opened = []
    original_open = type(directory).open

    def track_open(path, mode="r", *args, **kwargs):
        if path.parent == directory and "r" in mode:
            opened.append(path.name)
        return original_open(path, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(type(directory), "open", track_open)
        reply = json_api.run_project(_project(), output_dir=str(directory))
    assert reply["ok"], reply.get("error")
    assert "ray_data.json" not in opened
    assert calls == ["_check_trace"]
    plan = _plan(tmp_path, directory)
    calls.clear()
    package = projection.project_plan_package(plan.head, plan.context())
    assert calls == ["check_local_validation_binding"]
    assert package.manifest.binding.local_validation_hash is not None
    assert package.scene.beam_reference.engine_result_hash == plan.context().local_validation.result_hash
    (directory / "ray_data.json").write_bytes(b"{}")
    assert any("ray_data.json" in problem for problem in verify_run_artifacts(directory))
