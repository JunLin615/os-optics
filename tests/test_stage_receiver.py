"""A screen, an unladen plate and a loaded detector have different evidence."""

from copy import deepcopy
from itertools import product

import pytest

from os_optics.assembly_plan.component_trials import TrialError
from os_optics.assembly_plan.composition import digest
from os_optics.assembly_plan.composition_layout import Layout
from os_optics.assembly_plan.composition_receivers import endpoint
from os_optics.assembly_plan.workflow import open_plan
from test_component_micro import inputs as inputs
from test_iris_kernel import BOARD
from test_mechanical_detector_adapter import row
from test_mechanical_observation_screen import SKU as PANEL
from test_mechanical_translation_stage import VARIANTS, stage_row
from test_plan_cli import run
from test_project_screen import _bound, _planner
from test_reference_screen import _reject


def _box(a, b, c, d):
    return dict(mode="screen", quality="reviewed", bounds_mm=[-a, -b, c, a, b, d],
                bodies=[dict(id="b0", kind="box", min_mm=[-a, -b, c], max_mm=[a, b, d])])


@pytest.fixture
def table(tmp_path, inputs):
    # Local +Y points towards a free absorbing plane. The adapter faces -Y after half a turn.
    stage = stage_row(VARIANTS[-1])
    stage.update(output_origin_mm=[0, 40, 87], collision=_box(33, 40, 0, 110))
    adapter = dict(row(), collision=_box(32.5, 32.5, 0, 8))
    sku = stage["opensci_sku"]
    recipe = dict(kind="stage", sku=sku, adapter=adapter, requires=["ADAPTER"],
                  stage=dict(stage_sku=sku, payload=adapter["opensci_sku"]))
    p = _planner(tmp_path, inputs, height=87, extra_part=stage, recipes={"head": recipe})
    plan = open_plan(p.path, catalog=p.optical, mechanical=p.sources)
    plan.edit([dict(op="set_frame", translation_mm=[137.5, 77.5, 87], yaw_deg=0)])
    p._bind()
    choice = dict(recipe="head", approve=["ADAPTER"], yaw_deg=180,
                  holes=[[4, 8], [4, 10], [6, 8], [6, 10]])
    request = dict(board_sku=BOARD, base_digest=p.pins["base_digest"], stage_targets={"table": "T"},
                   groups=[dict(id="table", choices=[choice], require_board=True)])
    return p, request, choice


def _load(choice):
    choice["approve"].append("ASSUMED_RECEIVER")
    choice["receiver"] = dict(kind="CAMERA", size_mm=[22, 20, 32], active_size_mm=[10, 8], spacer_mm=20)
    return choice["receiver"]


def test_blocked_stage_reports_the_original_choice_and_the_obstacle(table):
    from os_optics.assembly_plan.composition_feedback import blockers

    planner, request, _ = table
    x, y, _ = planner.solve(request)["groups"]["table"]["placement"]["base_mm"]
    request["obstacles_mm"] = [[0, 0, 1, 1, 1, 2], [x, y, 1, x + 1, y + 1, 2]]
    with pytest.raises(TrialError, match="FIXED_LAYOUT_REJECTED") as err:
        planner.solve(request)
    failure, = err.value.details["failures"]
    assert failure["reason"] == "STAGE_ENVELOPE_OBSTACLE"
    assert failure["choice_index"] == 0
    assert failure["details"] == {"obstacle": "keepout-1", "obstacle_group": None}
    assert blockers(err.value.code, err.value.details)["conflicting_items"] == {"keepout-1": 1}


def test_a_blocked_loaded_table_does_not_spend_the_budget_on_a_later_table(table):
    planner, request, choice = table
    request["check_receivers"] = True
    x, y, _ = planner.solve(request)["groups"]["table"]["placement"]["base_mm"]

    def placement(i, j, yaw):
        return dict(recipe="head", approve=["ADAPTER"], yaw_deg=yaw,
                    holes=[[i, j], [i, j + 2], [i + 2, j], [i + 2, j + 2]])

    # First table position is three columns to the right, in a keep-out.
    blocked = placement(7, 8, 180)
    _load(blocked)
    _load(choice)
    request["groups"][0]["choices"] = [blocked, choice]
    request["obstacles_mm"] = [[x + 74, y - 1, 5, x + 76, y + 1, 6]]
    options = [placement(i, j, yaw) for i, j, yaw in product(range(1, 9), range(3, 8), [0, 90, 180, 270])]
    options[1] = placement(1, 8, 180)
    request["groups"].append(dict(id="spare", choices=options, require_board=True))
    request.update(budget=2, order_budget=2)
    snapshot = planner.solve(request)
    assert planner.reopen(snapshot) == snapshot
    assert snapshot["groups"]["table"]["choice"] == choice
    assert snapshot["screening"]["receivers"]["T"]["status"] == "RECEIVER_PREVIEW"
    assert len(snapshot["occupied"]) == 8 and not snapshot["screening"]["risks"]
    search = snapshot["search"]
    assert search["failures"][0]["reason"] == "STAGE_ENVELOPE_OBSTACLE"
    assert (search["attempts"], search["skipped"], search["untested"]) == (2, 159, 159)
    # A valid preview can be found before the offset score has been optimized.
    assert search["budget_exhausted"] and search["stop_reason"] == "ATTEMPT_LIMIT"


def test_empty_plate_and_supported_camera_replay_independently(table):
    p, request, choice = table
    before = p.solve(request)
    assert "receivers" not in before["screening"]
    request["check_receivers"] = True
    empty = p.solve(request)["screening"]
    assert empty["receivers"]["T"]["status"] == "ADAPTER_ONLY"
    assert empty["detector_offsets"]["table"]["target_uvn_mm"] == pytest.approx([0, 0, 52])
    assert empty["detector_offsets"]["table"]["incident_uvn"] == pytest.approx([0, 0, -1])
    _load(choice)
    snapshot = p.solve(request)
    assert snapshot["physical_fit"] == "UNVERIFIED" and not snapshot["purchase_bom"]
    assert snapshot["screening"]["receivers"]["T"]["status"] == "RECEIVER_PREVIEW"
    assert not snapshot["screening"]["risks"]
    parts = {i["id"]: i for i in snapshot["design_bom"]["parts"]}
    assert parts["table.receiver"]["sku"] is None
    assert parts["table.receiver"]["parent"] == "table.bracket"
    assert parts["table.bracket"]["parent"] == "table.adapter"
    fit = snapshot["groups"]["table"]["receiver"]
    assert fit["margin_mm"] == pytest.approx(1)
    assert fit["front_mm"] == pytest.approx([137.5, 137.5, 87])
    assert parts["table.receiver"]["pose"]["position_mm"] == pytest.approx([137.5, 153.5, 87])
    assert p.reopen(snapshot) == snapshot and p.reopen(before) == before
    assert any(part.part_id == "table.receiver" for part in p.scene(snapshot).parts)
    snapshot["groups"]["table"]["receiver"]["front_mm"][2] += 10
    snapshot["digest"] = digest({k: v for k, v in snapshot.items() if k != "digest"})
    with pytest.raises(TrialError, match="STALE_OR_INCONSISTENT"):
        p.reopen(snapshot)


def test_catalog_panel_on_adapter_requires_replacing_kit_hardware(table):
    p, request, choice = table
    _load(choice)
    choice["receiver"] = dict(kind="SCREEN", sku=PANEL, spacer_mm=49)
    _reject(p, request, "APPROVAL_REQUIRED")
    choice["approve"].append("REPLACE_SCREEN_SUPPORT")
    snap = p.solve(request)
    assert snap["groups"]["table"]["receiver"]["size_mm"] == [75, 75, 3]
    assert len(snap["design_bom"]["removed"]) == 2
    assert sum(i["sku"] == PANEL for i in snap["design_bom"]["parts"]) == 1
    choice["receiver"]["size_mm"] = [2, 2, 2]
    _reject(p, request, "CATALOG_RECEIVER_DIMENSIONS_LOCKED")


def test_actual_pose_coverage_and_authorization_are_independent(table):
    p, request, choice = table
    data = _load(choice)
    choice["approve"].remove("ASSUMED_RECEIVER")
    _reject(p, request, "APPROVAL_REQUIRED")
    choice["approve"].append("ASSUMED_RECEIVER")
    for change, reason in (
        (dict(spacer_mm=19.9), "RECEIVER_FACE_MISMATCH"),
        (dict(offset_uv_mm=[3, 0]), "RECEIVER_AREA_TOO_SMALL"),
        (dict(active_size_mm=[23, 10]), "ACTIVE_AREA_OUTSIDE_RECEIVER"),
        (dict(spacer_mm=True), "INVALID_RECEIVER_SPACER"),
        (dict(offset_uv_mm=[60, 0], spacer_mm=0), "RECEIVER_BRACKET_REQUIRED"),
        (dict(active_diameter_mm=8), "INVALID_RECEIVER_AREA"),
    ):
        choice["receiver"] = dict(data, **change)
        _reject(p, request, reason)
    choice["receiver"] = data
    data.pop("active_size_mm")
    data.update(kind="POWER_SENSOR", active_diameter_mm=8, offset_uv_mm=[0.6, 0.8])
    assert p.solve(request)["groups"]["table"]["receiver"]["margin_mm"] == pytest.approx(0)
    _reject(p, dict(request, obstacles_mm=[[136, 143, 86, 140, 147, 89]]), "INTER_GROUP_COLLISION")
    choice.update(yaw_deg=90)
    _reject(p, request, "RECEIVER_ORIENTATION_MISMATCH")


def test_explicit_load_cannot_disappear_from_search(table):
    p, request, choice = table
    empty = deepcopy(choice)
    _load(choice)
    with pytest.raises(TrialError, match="STAGE_TARGET_REQUIRED"):
        p.solve(dict(request, stage_targets={}))
    request["groups"][0]["choices"].append(empty)
    with pytest.raises(TrialError, match="MIXED_RECEIVER_CHOICES"):
        p.solve(request)


def test_receiver_offsets_use_active_centre_in_both_frames(table):
    from os_optics.assembly_plan.composition_stage import detector_offsets

    p, request, _ = table
    state = Layout(p, p.catalog.member(BOARD), dict(request, check_receivers=True))
    state.results = p.solve(request)["groups"]
    state.project["observations"][0]["aperture"]["center_offset_mm"] = [1, 2]
    centre = endpoint(state, "T")["point_mm"]
    offsets = detector_offsets(state, request["stage_targets"])["table"]
    assert offsets["target_mm"] == pytest.approx(centre)
    assert offsets["distance_mm"] == pytest.approx((52**2 + 1 + 4)**0.5)
    assert offsets["target_uvn_mm"][2] == pytest.approx(52)


def test_query_distinguishes_plates_and_freestanding_screens(tmp_path, inputs):
    p = _planner(tmp_path, inputs)
    result = p.candidates(observation="T")
    assert result["target"]["diameter_mm"] == 6
    candidate = result["recipes"]["mounted"]
    assert candidate["choice"] == dict(recipe="mounted", observation="T")
    assert "PROJECT_SCREEN" in candidate["requires"] and "STANDALONE_SPOT" not in candidate["requires"]
    assert not result["adapters"]
    assert p.solve(dict(_bound(p), groups=[], check_receivers=True))["screening"]["receivers"]["T"]["status"] == "UNASSIGNED"
    with pytest.raises(TrialError, match="UNKNOWN_OBSERVATION"):
        p.candidates(observation="missing")
    with pytest.raises(TrialError, match="CONFLICTING_COMPOSITION_TARGETS"):
        p.candidates(observation="T", instance="L")
    stage = Layout(p, p.catalog.member(BOARD), {})
    obs = stage.project["observations"][0]
    obs["absorbing"] = False
    with pytest.raises(TrialError, match="ABSORBING_OBSERVATION_REQUIRED"):
        endpoint(stage, "T")
    obs["absorbing"] = True
    obs["device_instance_id"] = "L"
    with pytest.raises(TrialError, match="OBSERVATION_ALREADY_ATTACHED"):
        endpoint(stage, "T")
    del obs["device_instance_id"]
    obs["aperture"] = dict(shape="rectangle", half_width_mm=3, half_height_mm=4, center_offset_mm=[1, 1])
    assert endpoint(stage, "T")["diameter_mm"] == 10
    stage.beams = []
    with pytest.raises(TrialError, match="NO_FRONT_TERMINAL_HIT"):
        endpoint(stage, "T")
    req = _bound(p)
    req["groups"].append(dict(req["groups"][0], id="copy"))
    _reject(p, req, "RECEIVER_ALREADY_PLACED")


def test_cli_lists_pose_and_mounting_only_options(table, tmp_path):
    from local_helpers import FIXTURE_CATALOG

    p, _, _ = table
    mechanical = tmp_path / "mechanical.json"
    mechanical.write_bytes(p.mechanical)
    code, doc, _ = run("assembly", "plan", "compose", "list", "--plan", str(p.path), "--observation", "T",
                       "--catalog", str(FIXTURE_CATALOG), "--library", str(tmp_path / "inputs.json"),
                       "--library-sha256", p.pins["library_sha256"], mechanical=[str(mechanical)])
    assert code == 0 and doc["adapters"]["head"]["scope"] == "ADAPTER_ONLY"
    assert doc["adapters"]["head"]["facing_yaw_deg"] == [180]
    assert doc["target"]["point_mm"] == pytest.approx([137.5, 137.5, 87])
