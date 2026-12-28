"""A centered adapter replaces the host trial optic and follows the same occupied receiver."""

from copy import deepcopy
from hashlib import sha256

import pytest
from test_component_interface import _library, _load
from test_component_mount import OBS, _case, _observation
from test_component_stack_screen import _stack
from test_mount_receiver import _case as connection, slotted as slotted
from test_plan_component_catalog import stage_document
from test_plan_embedded_collision import packed
from test_plan_gimbal import mechanical as mechanical
from test_translation_stage_kernel import BOARD, HOLES

from os_optics.assembly_plan.component_trials import TrialError, encode
from os_optics.assembly_plan.composition import LIBRARY, CompositionPlanner, digest
from os_optics.assembly_plan.reference_ring import _section


def _measurements():
    values = dict(
        entry_x_mm=-1,
        transition_x_mm=19,
        bore_mm=52,
        major_mm=51.7,
        body_thickness_mm=13,
        internal_span_mm=13,
        ring_mm=3,
        end_reserve_mm=1,
        insertion_mm=19,
        external_thread_span_mm=11,
        host_thread_span_mm=18,
    )
    params = {k: dict(value=v, basis="ASSUMED", source="test fixture") for k, v in values.items()}
    for key in ("insertion_mm", "host_thread_span_mm", "external_thread_span_mm"):
        params[key].update(basis="DERIVED", uses_assumptions=True)
    return params


@pytest.fixture
def fixture(slotted):
    gimbal, _ = slotted
    gimbal["gimbal"].update(retainer_thread="SM2", retainer_count=1, pivot_mm=[12, 0, 30])
    gimbal.update(centre_height_mm=30)
    gimbal["holds"]["size_mm"] = 50.8
    lo, hi = [-25, -35, 0], [25, 35, 65]
    gimbal["collision"] = dict(
        mode="screen", quality="reviewed", bounds_mm=lo + hi, bodies=[dict(id="b0", kind="box", min_mm=lo, max_mm=hi)]
    )
    host = gimbal["opensci_sku"]
    req = dict(
        sku=host,
        instance_id=OBS,
        trial_seat_mm=[12, 0, 30],
        trial_seat_source="fixture",
        virtual_reference=True,
        preview_assumption=True,
        pitch_deg=0,
        yaw_deg=0,
    )
    trial = _case(_observation(12, 30), req)
    doc, motor = stage_document()
    base = packed(doc)
    _, sku, stack = _library()
    stack["entries"][0]["cases"][0]["required_accessories"] = [dict(purpose="drawing_pair", quantity=2, thickness_mm=3)]
    stack["mechanical_sha256"] = sha256(base).hexdigest()
    packed_host = dict(stack, entries=[dict(identity=gimbal, sku=host, kind="gimbal", cases=[trial])])
    libraries = {digest(x): encode(x).decode() for x in (stack, packed_host)}
    actions = [
        "REFERENCE_ASSEMBLY",
        "REMOVE_HOST_RETAINER",
        "ASSUMED_INSERTION",
        "ASSUMED_FASTENER",
        "STAGE",
        "RING_PAIR",
        "TRIAL_OPTIC",
    ]
    stage = dict(
        stage_sku=motor["opensci_sku"],
        payload="EMPTY",
        holes=HOLES,
        yaw_deg=0,
        reference_from_min_mm={"upper": 12.5, "lower": 12.5},
    )
    receiver = connection(
        gimbal,
        motor,
        thread="M6",
        head_diameter_mm=9,
        case_id=trial["id"],
        facts=dict(shank_margin_mm=0.2),
        hole_uv_mm=[12.5, 12.5],
    )
    recipes = dict(
        host=dict(sku=host, case=trial["id"], kind="receiver", stage=stage, receiver=receiver),
        ring=dict(
            sku=sku,
            case="test",
            host_recipe="host",
            kind="reference_ring",
            stage=stage,
            reference=dict(parameters=_measurements(), warnings=["no fit claim"]),
            requires=actions,
            missing=["THREAD_STOP"],
        ),
    )
    pins = dict(mechanical_sha256=stack["mechanical_sha256"], optical_sha256=stack["optical_sha256"])
    data = dict(schema=LIBRARY, schema_version="1.0", bindings=pins, recipes=recipes, libraries=libraries)
    planner = CompositionPlanner(base, b"{}", encode(data), trusted_sha256=digest(data))
    req = dict(board_sku=BOARD, groups=[dict(id="stack", choices=[dict(recipe="ring", approve=actions)])])
    return planner, req


def test_carrier_removes_previous_optic_and_retainer_and_replays_stage_motion(fixture):
    planner, request = fixture
    snapshot = planner.solve(request)
    bom = snapshot["design_bom"]
    assert len(snapshot["occupied"]) == 4 and not snapshot["purchase_bom"]
    assert len(bom["parts"]) == 5 and bom["parts"][-1]["parent"] == "stack.adapter"
    assert bom["parts"][-3]["role"] == "MOUNT"
    assert bom["parts"][-2]["parent"] == "stack.mount"
    assert [r["role"] for r in bom["removed"]] == ["SUPPLIED_RING"]
    assert all(r["purpose"] != "VIRTUAL_REFERENCE_PLANE" for r in bom["accessories"])
    assert bom["accessories"][-1]["quantity"] == 2
    child = deepcopy(request)
    child["groups"][0]["choices"][0].update(yaw_deg=90, positions_mm={"upper": 3})
    moved = planner.edit(snapshot, child, expected_base=snapshot["digest"])
    assert planner.reopen(moved) == moved
    group = moved["groups"]["stack"]
    assert group["scope"] == "ASSUMED_REFERENCE"
    assert group["reference_fit"]["body_interval_mm"] == [5, 18]
    assert group["reference_fit"]["recess_each_mm"] == 1
    x, y, z = group["mount_datum"]["position_mm"]
    assert group["adapter_pose"]["position_mm"] == pytest.approx([x, y + 11.5, z + 30])
    assert [b["position_mm"][1] for b in group["trial_bodies"]] == pytest.approx([y + 11.5, y + 7.5, y + 15.5])
    for options, reason in [
        (dict(approve=["REFERENCE_ASSEMBLY"]), "APPROVAL_REQUIRED"),
        (dict(occupied_output_uv_mm=[[12.5, 12.5]]), "OUTPUT_HOLE_OCCUPIED"),
        (dict(insertion_mm=15), "UNSUPPORTED_CHOICE"),
    ]:
        bad = deepcopy(request)
        bad["groups"][0]["choices"][0].update(options)
        with pytest.raises(TrialError) as exc:
            planner.solve(bad)
        assert exc.value.details["failures"][0]["reason"] == reason


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("insertion_mm", 20, "ADAPTER_AXIAL_OVERRUN"),
        ("body_thickness_mm", 14, "RING_DIMENSION_CONFLICT"),
        ("bore_mm", 51, "ADAPTER_BORE_CONFLICT"),
        ("end_reserve_mm", False, "INVALID_RING_DIMENSION"),
        ("external_thread_span_mm", 2, "REFERENCE_THREAD_CONFLICT"),
        ("ring_mm", 2, "ADAPTER_STACK_MISMATCH"),
    ],
)
def test_host_section_refuses_impossible_placements(field, value, error):
    base, sku, doc = _library()
    planner = _load(base, doc)
    result = planner.solve(sku, "test", place=True)["result"]
    params = _measurements()
    params[field]["value"] = value
    with pytest.raises(TrialError, match=error):
        _section(params, planner.inspect(sku)["identity"], result)


def test_missing_body_size_stays_assumed_and_ring_pair_must_fit():
    base, sku, doc = _stack()
    planner = _load(base, doc)
    result = planner.solve(sku, "test", place=True)["result"]
    part = planner.inspect(sku)["identity"]
    params = _measurements()
    params["ring_mm"]["value"] = 1.5
    assert _section(params, part, result)["recess_each_mm"] == 3.5
    for key in ("insertion_mm", "host_thread_span_mm", "external_thread_span_mm"):
        altered = deepcopy(params)
        altered[key].update(basis="MEASURED", uses_assumptions=False)
        with pytest.raises(TrialError, match="ASSUMED_THREAD_RANGE_REQUIRED"):
            _section(altered, part, result)
    params["internal_span_mm"]["value"] = 5
    with pytest.raises(TrialError, match="ADAPTER_STACK_OVERRUN"):
        _section(params, part, result)
    params["body_thickness_mm"]["basis"] = "DOCUMENTED"
    with pytest.raises(TrialError, match="ASSUMED_BODY_REQUIRED"):
        _section(params, part, result)
