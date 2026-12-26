"""Standalone clamp overlays using only synthetic catalog and project inputs."""

from copy import deepcopy

import pytest

import derive_helpers as h
from os_optics.assembly_plan.component_trials import LIBRARY, TrialError, encode, trial_document
from os_optics.assembly_plan.composition import LIBRARY as COMPOSITION_LIBRARY, CompositionPlanner, digest
from os_optics.assembly_plan.laser_clamp_plan import LaserClampPlanner
from test_component_accessory import _case
from test_component_trials import _sha
from test_mechanical_laser_clamp import SKU
from test_mechanical_laser_clamp import row as laser_row  # noqa: F401
from test_plan_embedded_collision import document, packed
from test_translation_stage_kernel import BOARD

HOLES = [[5, 3], [8, 3]]
SHIFTED = [[4, 3], [7, 3]]


@pytest.fixture
def inputs(laser_row):  # noqa: F811
    mechanical = packed(document())
    lo, hi = laser_row["pose_min_mm"], laser_row["pose_max_mm"]
    laser_row["collision"] = dict(mode="screen", quality="reviewed", bounds_mm=lo+hi,
                                  bodies=[dict(kind="box", id="b0", min_mm=lo, max_mm=hi)])
    trial = trial_document(mechanical, [laser_row])
    request = dict(clamp_sku=SKU, board_sku=BOARD, spacer_height_mm=25, spacer_diameter_mm=16,
                   sections=[dict(start_mm=0, end_mm=210, diameter_mm=40, grippable=True)])
    cases = []
    for name, y in (("straight", 87.5), ("other", 212.5)):
        source = h.project().payload()["components"][0]
        source["instance_id"] = name
        source["nominal_pose"]["position_mm"] = [283, y, 87]
        project = dict(schema="opensci.project", project_schema_version="2.0", components=[source])
        plan = LaserClampPlanner(trial, encode(project), name).plan(request)
        cases.append(dict(_case(plan, project), id=name, optical_path_status="UNVERIFIED"))
    cases.append(dict(deepcopy(cases[0]), id="blocked", optical_path_status="BLOCKED"))
    pins = dict(mechanical_sha256=_sha(mechanical), optical_sha256=_sha(b"{}"))
    entry = dict(sku=SKU, kind="laser_clamp", identity=laser_row, cases=cases)
    components = encode(dict(schema=LIBRARY, schema_version="1.0", entries=[entry], **pins))
    recipes = {c["id"]: dict(sku=SKU, kind="laser_clamp", case=c["id"], requires=["SUPPORT_SPACER"]) for c in cases}
    library = dict(schema=COMPOSITION_LIBRARY, schema_version="1.0", bindings=pins,
                   libraries={_sha(components): components.decode()}, recipes=recipes)
    return mechanical, library


@pytest.fixture
def planner(inputs):
    mechanical, library = inputs
    return CompositionPlanner(mechanical, b"{}", encode(library), trusted_sha256=digest(library))


def _group(name="A", recipe="straight", *, locked=False, **options):
    choice = {"recipe": recipe, "approve": ["SUPPORT_SPACER"], **options}
    return dict(id=name, locked=locked, choices=[choice])


def _request(*groups, **options):
    return dict(board_sku=BOARD, groups=list(groups), **options)


def test_standalone_supports_have_two_joints_one_source_and_no_purchase(planner):
    candidates = planner.candidates(SKU)
    candidates["recipes"]["straight"]["requires"].clear()
    assert planner.candidates(SKU)["recipes"]["straight"]["requires"] == ["SUPPORT_SPACER"]
    result = planner.solve(_request(_group()))
    assert (result["status"], result["physical_fit"]) == ("INCOMPLETE", "UNVERIFIED")
    group = result["groups"]["A"]
    assert group["sku"] == SKU and group["placement"]["holes"] == HOLES
    assert group["placement"]["board_clearance_mm"] == pytest.approx(5.3404)
    parts = {p["id"]: p for p in result["design_bom"]["parts"]}
    assert set(parts) == {"board", "A.clamp", "A.source", "A.spacer.1", "A.spacer.2"}
    assert {j["parent"] for j in result["attachments"] if j["child"] == "A.clamp"} == {"A.spacer.1", "A.spacer.2"}
    assert parts["A.source"]["parent"] == "A.clamp"
    assert parts["A.source"]["pose"]["position_mm"] == [283, 87.5, 87]
    assert [r["purpose"] for r in result["design_bom"]["accessories"]] == ["M6_SUPPORT_CONNECTION"]
    assert result["purchase_bom"] == []
    with pytest.raises(TrialError, match="COMPOSITION_PURCHASE_FORBIDDEN"):
        planner.purchase_bom(result)
    scene = planner.scene(result)
    assert scene.identity["composition_digest"] == result["digest"]
    assert {p.part_id: p.facts["position_mm"] for p in scene.parts} == {
        name: p["pose"]["position_mm"] for name, p in parts.items()
    }


@pytest.mark.parametrize(("choice", "reason"), [
    (dict(approve=[]), "APPROVAL_REQUIRED"),
    (dict(recipe="blocked"), "BLOCKED_OPTICAL_PATH"),
    (dict(recipe="unlisted"), "UNKNOWN_RECIPE"),
    (dict(instance="unlisted"), "UNKNOWN_SOURCE"),
    (dict(spacer_height_mm=5), "UNSUPPORTED_CHOICE"),
    (dict(holes=HOLES), "NO_FREE_HOLE_PAIR"),
])
def test_fixed_choice_rejections_do_not_silently_reselect(planner, choice, reason):
    with pytest.raises(TrialError, match="FIXED_LAYOUT_REJECTED") as exc:
        planner.solve(_request(_group(**choice), occupied=[[5, 3]]))
    failure, = exc.value.details["failures"]
    assert failure["group"] == "A" and failure["reason"] == reason
    if reason == "APPROVAL_REQUIRED":
        assert failure["details"]["actions"] == ["SUPPORT_SPACER"]


def test_occupied_hole_moves_only_the_clamp_and_preserves_reservation(planner):
    result = planner.solve(_request(_group(), occupied=[[5, 3]]))
    placement = result["groups"]["A"]["placement"]
    assert placement["origin_mm"] == [283, 87.5, 87]
    assert placement["holes"] == SHIFTED
    assert {tuple(r["grid"]): r["owner"] for r in result["occupied"]} == {
        (5, 3): "reserved", (4, 3): "A", (7, 3): "A",
    }
    with pytest.raises(TrialError, match="BOARD_HOLE_OCCUPIED"):
        planner.solve(_request(_group(), occupied=[[5, 3], [5, 3]]))
    with pytest.raises(TrialError, match="INVALID_BOARD_HOLE"):
        planner.solve(_request(_group(), occupied=[[True, 3]]))


def test_rejected_spacer_reservations_are_rolled_back_before_retry(planner):
    group = _group(holes=HOLES)
    group["choices"].extend(_group(holes=SHIFTED)["choices"])
    request = _request(group, obstacles_mm=[[135, 85, 3, 137, 89, 5]])
    with pytest.raises(TrialError, match="SEARCH_BUDGET_EXHAUSTED") as exc:
        planner.solve(dict(request, budget=1))
    assert exc.value.details["attempts"] == 1
    result = planner.solve(request)
    failure, = result["search"]["failures"]
    assert failure["reason"] == "INTER_GROUP_COLLISION"
    assert "A.spacer.1" in failure["details"]["items"]
    assert result["search"]["attempts"] == 2
    assert [r["grid"] for r in result["occupied"]] == SHIFTED
    assert planner.reopen(result) == result


def test_edit_keeps_the_locked_group_and_shares_one_board(planner):
    locked = _group(locked=True)
    initial = planner.solve(_request(locked))
    other = _group("B", "other")
    request = _request(other, locked)
    result = planner.edit(initial, request, expected_base=initial["digest"])
    assert planner.reopen(result) == result
    assert result["history"] == [dict(request=initial["request"], digest=initial["digest"])]
    assert result["groups"]["A"] == initial["groups"]["A"]
    assert [p["sku"] for p in result["design_bom"]["parts"]].count(BOARD) == 1
    assert len(result["occupied"]) == 4
    assert result["groups"]["B"]["placement"]["holes"] == [[5, 8], [8, 8]]
    with pytest.raises(TrialError, match="STALE_COMPOSITION_REVISION"):
        planner.edit(result, request, expected_base=initial["digest"])
    with pytest.raises(TrialError, match="LOCKED_GROUP_REMOVED"):
        planner.edit(result, _request(other), expected_base=result["digest"])
    with pytest.raises(TrialError, match="LOCKED_GROUP_CHANGED"):
        planner.edit(result, _request(_group()), expected_base=result["digest"])
    with pytest.raises(TrialError, match="FIXED_LAYOUT_REJECTED") as exc:
        planner.edit(result, _request(locked, occupied=[[5, 3]]), expected_base=result["digest"])
    assert exc.value.details["failures"][0]["reason"] == "LOCKED_PLACEMENT_CHANGED"
    for tamper in ("history", "occupied", "purchase_bom"):
        invalid = deepcopy(result)
        if tamper == "history":
            invalid["history"][0]["digest"] = "0" * 64
        elif tamper == "occupied":
            invalid["occupied"].pop()
        else:
            invalid["purchase_bom"].append(dict(sku=SKU))
        invalid.pop("digest")
        invalid["digest"] = digest(invalid)
        with pytest.raises(TrialError, match="STALE_OR_INCONSISTENT_COMPOSITION"):
            planner.reopen(invalid)


def test_composition_pins_are_independent(inputs):
    mechanical, library = inputs
    with pytest.raises(TrialError, match="COMPOSITION_LIBRARY_DIGEST_MISMATCH"):
        CompositionPlanner(mechanical, b"{}", encode(library), trusted_sha256="0" * 64)
    with pytest.raises(TrialError, match="STALE_COMPOSITION_INPUTS"):
        CompositionPlanner(mechanical, b"{} ", encode(library), trusted_sha256=digest(library))
    key, = library["libraries"]
    library["libraries"][key] += " "
    with pytest.raises(TrialError, match="LIBRARY_DIGEST_MISMATCH"):
        CompositionPlanner(mechanical, b"{}", encode(library), trusted_sha256=digest(library))
