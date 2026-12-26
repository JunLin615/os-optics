"""Normal plan revisions, not the standalone translation-stage command."""

import copy
import json
import math

import pytest

from derive_helpers import optical_catalog
from os_optics import assembly_plan as ap
from os_optics.assembly_plan.check import check_content
from os_optics.assembly_plan.contract import AssemblyPlanError
from os_optics.assembly_plan.kernel.stage_selection import select_translation_stage
from os_optics.assembly_plan.translation_stage_plan import TranslationStagePlanner
from os_optics.local import run_optical_project
from os_optics.viewer.translation_stage import plan_translation_stage_scene
from test_mechanical_translation_stage import VARIANTS, catalog_bytes, stage_row
from test_plan_translation_stage import inputs  # noqa: F401


@pytest.fixture
def trial(tmp_path, inputs):
    mechanical, project, request = inputs
    doc = tmp_path / "parts.json"
    doc.write_bytes(mechanical)
    options = dict(observation_id="P", board_sku=request["board_sku"], payload=request["payload"],
                   required_normal="+Z", local_axes=["X", "Z"], assume_midstroke=True)
    return project, options, dict(mechanical=[str(doc)], catalog=optical_catalog()), tmp_path / "plan"


def derive(trial):
    project, options, sources, folder = trial
    ap.derive_plan(project, out_dir=folder, options={"translation_stage": options}, **sources)
    return ap.open_plan(folder, **sources)


def adjust(key, delta):
    return dict(op="adjust", item_id="stg-1", range_id="rng-stg-1-" + key, delta=delta)


def test_free_observation_moves_without_moving_design_or_board(trial):
    project, _, sources, folder = trial
    plan = derive(trial)
    first = plan.head.item("stg-1")
    assert first.stage.stage_sku == "OS-MECH-STAGE-XY-T25"
    assert first.stage.local_directions["upper"] == (1, 0, 0)
    arrivals = []
    for delta, y in [(0, 0), (2, 2), (1, 3)]:
        if delta:
            assert plan.edit([adjust("upper", delta)]).result.project_changed
        plan = ap.open_plan(folder, **sources)
        stage = plan.head.item("stg-1").stage
        assert stage.holes == first.stage.holes
        assert stage.positions_mm == {"lower": 0, "upper": y}
        assert stage.remaining_mm["upper"] == (-12.5 - y, 12.5 - y)
        assert plan.project().payload()["components"][0]["nominal_pose"] == project["components"][0]["nominal_pose"]
        arrivals.append(len(run_optical_project(plan.project().payload()).result.observations[0].arrivals))
        assert plan.check().status.evidence.preview_assumption_items == ("stg-1",)
        assert plan_translation_stage_scene(plan.head, plan.context()).identity["plan_revision"] == plan.head.revision
    assert arrivals == [1, 1, 0]
    assert plan.verify() == []
    with pytest.raises(AssemblyPlanError):
        ap.purchase_bom(plan)
    with pytest.raises(AssemblyPlanError):
        plan.edit([adjust("upper", 1), adjust("upper", 9)])
    assert plan.head.revision == 3
    result = ap.derive_plan(plan.project(), from_plan=folder, **sources)
    assert result.revision.item("stg-1").stage.anchor_mm == stage.anchor_mm


def test_swap_resolves_travel_at_fixed_target_and_rejects_incompatible_axis(trial):
    project, options, _, _ = trial
    project["observations"][0]["pose"].update(position_mm=[186.715681, 195.95, 62.489919], quaternion_wxyz=[1, 0, 0, 0])
    options["required_normal"] = "+Y"
    plan = derive(trial)
    assert plan.head.item("stg-1").stage.stage_sku == "OS-MECH-STAGE-XZ-T25"
    swap = dict(op="set_hardware", item_id="stg-1", opensci_sku="OS-MECH-STAGE-XYZ-T25")
    with pytest.raises(AssemblyPlanError):
        plan.edit([swap])
    moved = plan.edit([adjust("z", 2)])
    changed = plan.edit([swap])
    stage = changed.revision.item("stg-1").stage
    assert changed.project.content_hash() == moved.project.content_hash()
    assert stage.axis_keys == ("X", "Y", "Z")
    assert stage.positions_mm == pytest.approx(dict(X=-0.784242, Y=3.225862, Z=-11.010195))
    assert stage.warnings != moved.revision.item("stg-1").stage.warnings
    with pytest.raises(AssemblyPlanError):
        plan.edit([swap | {"opensci_sku": "OS-MECH-STAGE-YZ-T25"}])
    assert plan.head.revision == 3


def test_no_assumed_range_and_no_occupied_mount(trial):
    _, options, _, _ = trial
    options["assume_midstroke"] = False
    options["holes"] = [[6, 4], [6, 6], [8, 4], [8, 6]]
    options["occupied"] = [[6, 4]]
    with pytest.raises(AssemblyPlanError, match="HOLE_OCCUPIED"):
        derive(trial)
    del options["occupied"]
    plan = derive(trial)
    assert plan.head.item("stg-1").placement.ranges == ()
    with pytest.raises(AssemblyPlanError):
        plan.edit([adjust("upper", 1)])


def test_snapshot_recomputed_even_with_fresh_digest(trial):
    plan = derive(trial)
    for key in ("positions_mm", "holes", "anchor_mm", "local_directions", "taps_mm"):
        content = copy.deepcopy(plan.head.content())
        data = next(i["stage"] for i in content["items"] if "stage" in i)
        if key == "positions_mm":
            data[key]["lower"] += 1
        elif key == "anchor_mm":
            data[key][0] += 1
        elif key == "local_directions":
            data[key]["upper"][0] = -1
        else:
            data[key][0][0] += 1
        with pytest.raises(AssemblyPlanError, match="stage verification failed"):
            check_content(json.loads(json.dumps(content)), plan.context())


def test_rederive_uses_installed_pose_and_reopens_ordered_moves(trial):
    _, options, sources, folder = trial
    options.update(holes=[[6, 4], [6, 6], [8, 4], [8, 6]], yaw_deg=0,
                   obstacles=[dict(min_mm=[216, 112, 40], max_mm=[223, 119, 59])])
    plan = derive(trial)
    with pytest.raises(AssemblyPlanError, match="COLLISION"):
        plan.edit([adjust("lower", 10), adjust("upper", 10)])
    plan.edit([adjust("upper", 10), adjust("lower", 10)])
    assert plan.head.revision == 2
    result = ap.derive_plan(plan.project(), from_plan=folder, **sources)
    stage = result.revision.item("stg-1").stage
    assert stage.start_positions_mm == stage.positions_mm == {"upper": 10, "lower": 10}
    reopened = ap.open_plan(folder, **sources)
    assert reopened.head.revision == 3
    with pytest.raises(AssemblyPlanError, match="outside the mechanical policy range"):
        ap.derive_plan(plan.project(), from_plan=folder, options={"beam_height_mm": 1}, **sources)
    assert plan.head.revision == 3
    with pytest.raises(AssemblyPlanError, match="TARGET_UNREACHABLE"):
        ap.derive_plan(plan.project(), from_plan=folder, options={"beam_height_mm": 25}, **sources)
    assert plan.head.revision == 3


def test_reopen_replays_edit_after_resealing_false_start(trial):
    from os_optics.assembly_plan.directory import history_line_bytes, revision_bytes

    _, _, sources, folder = trial
    plan = derive(trial)
    plan.edit([adjust("upper", 10), adjust("lower", 10)])
    content = plan.head.content()
    stage = next(i["stage"] for i in content["items"] if "stage" in i)
    stage["start_positions_mm"] = stage["positions_mm"]
    stage["start_anchor_mm"] = stage["anchor_mm"]
    forged = check_content(content, plan.context()).revision(content)
    for path in (folder / "plan.json", plan.directory.revision_file(2)):
        path.write_bytes(revision_bytes(forged))
    lines = plan.history()
    last = lines[-1]
    lines[-1] = last.model_copy(update={
        "result_digest": forged.content_digest,
        "result": last.result.model_copy(update={"content_digest": forged.content_digest}),
    })
    (folder / "history.jsonl").write_bytes(b"".join(map(history_line_bytes, lines)))
    assert plan.verify() == []
    with pytest.raises(AssemblyPlanError, match="STAGE_EDIT_REPLAY_MISMATCH"):
        ap.open_plan(folder, **sources)


def test_auto_selection_rejects_an_equally_reachable_substitution(trial):
    project, options, sources, _ = trial
    project["observations"][0]["pose"].update(position_mm=[186.715681, 195.95, 64.489919], quaternion_wxyz=[1, 0, 0, 0])
    options["required_normal"] = "+Y"
    plan = derive(trial)
    candidate = ap.derive_plan(project, options={"translation_stage": dict(options, stage_sku="OS-MECH-STAGE-XYZ-T25")}, **sources)
    content = candidate.revision.content()
    content["derive_options"] = plan.head.content()["derive_options"]
    assert plan.head.item("stg-1").stage.stage_sku == "OS-MECH-STAGE-XZ-T25"
    with pytest.raises(AssemblyPlanError, match="STAGE_SNAPSHOT_MISMATCH"):
        check_content(content, plan.context())


def test_refix_recomputes_four_holes_and_signed_axis_positions(trial):
    _, _, sources, folder = trial
    plan = derive(trial)
    fix = dict(op="set_fixation", item_id="stg-1", hole=[6, 4], base_yaw_deg=90)
    changed = plan.edit([fix])
    stage = changed.revision.item("stg-1").stage
    assert stage.directions_mm["lower"] == (0, 1, 0)
    assert stage.positions_mm == pytest.approx({"lower": 0.01201, "upper": 0.01201})
    with pytest.raises(AssemblyPlanError):
        plan.edit([fix | {"hole": [5, 4]}])
    with pytest.raises(AssemblyPlanError):
        plan.edit([fix | {"base_yaw_deg": 45}])
    plan.edit([dict(op="set_board", opensci_sku=stage.board_sku)])
    assert ap.open_plan(folder, **sources).head.item("stg-1").stage == stage


@pytest.fixture
def lift_inputs(inputs):
    _, project, request = inputs
    row = stage_row(VARIANTS[0])
    for name in ("locking", "thread_scope", "output_thread", "auxiliary_spec", "auxiliary_uv_mm",
                 "output_taps_uv_mm", "base_counterbores_uv_mm"):
        del row[name]
        del row["basis"][name]
    row.update(opensci_sku="OS-MECH-LIFT-Z", guide_axes=["Z"], axis_keys=["Z"],
               total_travel_mm=25.4, output_origin_mm=[0, 0, 90], output_size_mm=[62, 62],
               base_through_uv_mm=[[-25, -25], [-25, 25], [25, -25], [25, 25]],
               base_bore_diameter_mm=7,
               output_taps=[dict(thread="M6-6H", uv_mm=[u, v])
                            for u in (-12.5, 12.5) for v in (-12.5, 12.5)])
    row["basis"].update(dict.fromkeys(("base_through_uv_mm", "base_bore_diameter_mm", "output_taps"), "CAD_DERIVED"))
    # Include M4 taps alongside the four M6 load taps.
    row["output_taps"].insert(0, dict(thread="M4-6H", uv_mm=[0, 0]))
    project["observations"][0]["pose"].update(position_mm=[187.5, 137.5, 98], quaternion_wxyz=[1, 0, 0, 0])
    options = dict(observation_id="P", board_sku=request["board_sku"], payload=request["payload"],
                   required_normal="+Z", local_axes=["Z"], holes=request["holes"])
    return project, options, row, request


@pytest.mark.parametrize("case", ["reference", "low_stop", "missing_tap", "wrong_thread"])
def test_z_lift_reference_and_replay(tmp_path, lift_inputs, case):
    project, options, row, request = lift_inputs
    if case == "missing_tap":
        row["output_taps"].pop(1)
    elif case == "wrong_thread":
        row["output_taps"][1]["thread"] = "M4-6H"
        row["output_taps"].sort(key=lambda tap: (tap["thread"], tap["uv_mm"]))
    mechanical = tmp_path / "lift.json"
    mechanical.write_bytes(catalog_bytes(row))
    assumed = case == "low_stop"
    if assumed:
        options["assume_reference_at_min"] = True
    trial = project, options, dict(mechanical=[str(mechanical)], catalog=optical_catalog()), tmp_path / "plan"
    if case in {"missing_tap", "wrong_thread"}:
        direct = TranslationStagePlanner(mechanical.read_bytes())
        direct_request = request | dict(stage_sku=row["opensci_sku"], positions_mm={}, reference_from_min_mm={})
        with pytest.raises(ValueError, match="PAYLOAD_PATTERN_MISMATCH"):
            direct.plan(direct_request)
        with pytest.raises(AssemblyPlanError, match="PAYLOAD_PATTERN_MISMATCH"):
            derive(trial)
        return
    plan = derive(trial)
    stage = plan.head.item("stg-1").stage
    assert len(stage.payload_holes_mm) == 4
    assert len(stage.taps_mm) == 5
    assert stage.body_offsets_mm == {"base": (0, 0, 0), "Z": (0, 0, 0)}
    assert stage.remaining_mm == {"Z": (0, 25.4) if assumed else None}
    assert ("PREVIEW_ASSUMPTION" in stage.warnings) == bool(assumed)
    if not assumed:
        assert "assume_reference_at_min" not in plan.head.content()["derive_options"]["translation_stage"]
        with pytest.raises(AssemblyPlanError):
            plan.edit([adjust("z", 1)])
    else:
        with pytest.raises(AssemblyPlanError):
            plan.edit([adjust("z", -0.01)])
        plan.edit([adjust("z", 25.4)])
        _, _, sources, folder = trial
        plan = ap.open_plan(folder, **sources)
        moved = plan.head.item("stg-1").stage
        assert moved.body_offsets_mm == {"base": (0, 0, 0), "Z": (0, 0, 25.4)}
        assert moved.remaining_mm == {"Z": (-25.4, 0)}
        with pytest.raises(AssemblyPlanError):
            plan.edit([adjust("z", 0.01)])
    assert plan.verify() == []
    scene = plan_translation_stage_scene(plan.head, plan.context())
    assert scene.identity["plan_revision"] == plan.head.revision
    assert [part.facts.get("body_key") for part in scene.parts if part.part_id in {"stg-1", "stg-1.slide.Z"}] == ["base", "Z"]


@pytest.mark.parametrize(("anchor_z", "remaining"), [
    (math.nextafter(98., -math.inf), None),
    (98., (0., 25.4)),
    (123.4, (-25.4, 0.)),
    (math.nextafter(123.4, math.inf), None),
])
@pytest.mark.parametrize("entry_point", ["selection", "derive"])
def test_assumed_lift_stroke_endpoints(tmp_path, lift_inputs, anchor_z, remaining, entry_point):
    project, options, row, _ = lift_inputs
    data = catalog_bytes(row)
    position = project["observations"][0]["pose"]["position_mm"]
    position[2] = anchor_z
    options.update(assume_reference_at_min=True, stage_sku=row["opensci_sku"])

    def solve():
        if entry_point == "selection":
            request = {key: value for key, value in options.items() if key != "observation_id"}
            planner = TranslationStagePlanner(data)
            return select_translation_stage(planner.catalog, **request, target_anchor_mm=position,
                                            quaternion_wxyz=[1, 0, 0, 0])
        mechanical = tmp_path / "lift.json"
        mechanical.write_bytes(data)
        result = ap.derive_plan(project, options={"translation_stage": options},
                                mechanical=[str(mechanical)], catalog=optical_catalog())
        return result.revision.item("stg-1").stage.model_dump()

    if remaining is None:
        error = ValueError if entry_point == "selection" else AssemblyPlanError
        with pytest.raises(error, match="TRAVEL_EXCEEDED"):
            solve()
    else:
        stage = solve()
        assert stage["positions_mm"] == {"Z": -remaining[0]}
        assert tuple(stage["remaining_mm"]["Z"]) == remaining
