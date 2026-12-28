"""Native component motion and conservative support gates with neutral fixtures."""

from copy import deepcopy
import json
from math import cos, radians, sqrt, tan

import pytest

from derive_helpers import optical_catalog, project
from mechanical_fixture import OPENSCI_FIXTURE, fixture_document
from os_optics import assembly_plan as ap
from os_optics.assembly_plan.kernel.catalog import KThreePoint, THREE_POINT_SUPPORT_UNSUPPORTED
from os_optics.assembly_plan.kernel.geometry import add, rotate
from os_optics.assembly_plan.mechanical import MechanicalCatalogError, load_mechanical_catalog
from os_optics.assembly_plan.three_point import ThreePointPlanner, three_point_support
from os_optics.assembly_plan.translation_stage_plan import _digest
from plan_helpers import hardware, item_of
from test_mechanical_translation_stage import catalog_bytes

SKU = "OS-MECH-TEST-THREE-POINT"
PIVOT = (4, -10, 8)


@pytest.fixture
def row():
    source = fixture_document(OPENSCI_FIXTURE)["identities"]
    mount = deepcopy(next(item for item in source if item.get("mount_kind") == "KINEMATIC"))
    mount.update(opensci_sku=SKU, centre_height_mm=18, post_fastening=[], mechanisms=[])
    mount.pop("post_thread")
    mount["holds"] = dict(shape="ROUND", size_mm=30, size_tolerance_mm=0, transmissive=False)
    mount["basis"] = {key: value for key, value in mount["basis"].items()
                      if key in {"holds.size_mm", "centre_height_mm", "envelope", "visual"}}
    mount["three_point"] = dict(
        installation_faces={
            "Y_LOW": dict(origin_mm=[0, 0, 0], axes=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                          slot_width_mm=5, slot_center_distance_mm=7),
            "X_LOW": dict(origin_mm=[0, -18, 18], axes=[[1, 0, 0], [0, 0, -1], [0, 1, 0]],
                          slot_width_mm=5, slot_center_distance_mm=7),
        },
        adjuster_centres_mm=[list(PIVOT), [4, -10, 28], [4, 10, 8]],
        seat_centre_mm=[7, 0, 18], seat_diameter_mm=32, seat_depth_mm=3, bare_bore_diameter_mm=29,
    )
    return mount


@pytest.mark.parametrize("invalid", [
    "legacy", "post_thread", "range", "side_bool", "wrong_pivot", "plane", "size", "height",
])
def test_wire_rejects_invalid_three_point(row, invalid):
    config = row["three_point"]
    version = "1.2"
    if invalid == "legacy":
        version = "1.1"
    elif invalid == "post_thread":
        row["post_thread"] = "M4"
    elif invalid == "range":
        row["holds"]["thickness_max_mm"] = 3
    elif invalid == "side_bool":
        config["installation_faces"]["X_LOW"]["axes"][0][0] = True
    elif invalid == "wrong_pivot":
        config["adjuster_centres_mm"].reverse()
    elif invalid == "plane":
        config["adjuster_centres_mm"][2][0] += 0.001
    elif invalid == "size":
        row["holds"]["size_mm"] = 32
    elif invalid == "height":
        row["centre_height_mm"] += 1
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(catalog_bytes(row, version=version))


@pytest.mark.parametrize(("field", "value", "error_type"), [
    ("size_tolerance_mm", False, "float_type"),
    ("size_mm", "100", "float_type"),
    ("transmissive", 0, "bool_type"),
])
def test_wire_refuses_coercion_of_three_point_holds(row, field, value, error_type):
    row["holds"]["size_mm"] = 100
    row["three_point"].update(bare_bore_diameter_mm=95, seat_diameter_mm=103)
    load_mechanical_catalog(catalog_bytes(row))
    row["holds"][field] = value
    with pytest.raises(MechanicalCatalogError) as refusal:
        load_mechanical_catalog(catalog_bytes(row))
    assert any(problem["loc"].endswith(f"holds.{field}") and problem["type"] == error_type
               for problem in refusal.value.problems)


@pytest.fixture
def preview(row):
    half = sqrt(0.5)
    project = {"schema": "opensci.project", "project_schema_version": "2.0", "observations": [
        dict(observation_id="TRIAL", pose=dict(position_mm=[9, 0, 18], quaternion_wxyz=[half, 0, half, 0])),
    ]}
    planner = ThreePointPlanner(catalog_bytes(row), project)
    return planner, dict(sku=SKU, instance_id="TRIAL", trial_thickness_mm=2,
                         virtual_reference=True, preview_assumption=True)


def world(pose, local):
    return add(pose["position_mm"], rotate(tuple(pose["quaternion_wxyz"]), local))


def test_motion_and_reverse_displacements(preview):
    planner, request = preview
    mount = planner.catalog.member(SKU)
    assert isinstance(mount, KThreePoint)
    assert planner.catalog.restricted_to({SKU}).member(SKU) == mount
    assert all(item.identity != SKU for item in planner.catalog.mounts)
    base = planner.plan(**request)
    side_request = request | dict(installation_face="X_LOW")
    side = planner.edit(base, request, installation_face="X_LOW")
    assert planner.reopen(side, **side_request) == side
    assert side["project_hash"] == base["project_hash"]
    assert side["support_interface"]["key"] == "base.side"
    assert side["body_poses"]["base"] == side["body_poses"]["carrier"]
    assert world(side["body_poses"]["base"], (0, -18, 18)) == pytest.approx((0, 0, 0))

    tip, tilt = 0.25, -0.25
    slope = tan(radians(tip))
    for angles, expected in [
        (dict(tip_deg=tip), [0, 20 * slope, 0]),
        (dict(tilt_deg=tilt), [0, 0, 20 * slope]),
        (dict(tip_deg=tip, tilt_deg=tilt), [0, 20 * slope / cos(radians(tilt)), 20 * slope]),
    ]:
        moved = planner.edit(base, request, **angles)
        carrier = moved["body_poses"]["carrier"]
        assert moved["body_poses"]["base"] == base["body_poses"]["base"]
        assert carrier["position_mm"] != base["body_poses"]["carrier"]["position_mm"]
        assert world(carrier, PIVOT) == pytest.approx(PIVOT)
        assert moved["actuator_displacements_mm"] == pytest.approx(expected)
        assert moved["mechanical_limits_deg"] is None
        assert moved["purchase_bom"] == []
        assert moved["project_hash"] != base["project_hash"]
        assert world(carrier, (9, 0, 18)) == pytest.approx(moved["project"]["observations"][0]["pose"]["position_mm"])
        assert planner.reopen(moved, **(request | angles)) == moved


@pytest.mark.parametrize("angles", [
    dict(tip_deg=89),
    dict(tilt_deg=-89),
    dict(tip_deg=-0.250001),
    dict(tilt_deg=0.250001),
    dict(tip_deg=0.250001, tilt_deg=-0.25),
    dict(tip_deg=0.25, tilt_deg=-0.250001),
])
def test_trial_rejects_angles_outside_preview_domain(preview, angles):
    planner, request = preview
    with pytest.raises(ValueError, match="^THREE_POINT_ANGLE_OUTSIDE_PREVIEW_DOMAIN"):
        planner.plan(**(request | angles))


def test_edit_rejects_out_of_domain_from_valid_combined_endpoint(preview):
    planner, request = preview
    request |= dict(tip_deg=-0.25, tilt_deg=0.25)
    snapshot = planner.plan(**request)
    assert snapshot["mechanical_limits_deg"] is None
    assert snapshot["actuator_displacements_mm"][1:] == pytest.approx([
        -20 * tan(radians(0.25)) / cos(radians(0.25)), -20 * tan(radians(0.25)),
    ])
    before = deepcopy(snapshot)
    with pytest.raises(ValueError, match="^THREE_POINT_ANGLE_OUTSIDE_PREVIEW_DOMAIN"):
        planner.edit(snapshot, request, tilt_deg=0.250001)
    assert snapshot == before
    assert planner.reopen(snapshot, **request) == before


@pytest.mark.parametrize("reseal", [False, True])
def test_boolean_or_resealed_snapshot_cannot_be_reopened(preview, reseal):
    planner, request = preview
    snapshot = planner.plan(**request)
    decoded = json.loads(json.dumps(snapshot))
    assert planner.reopen(decoded, **request) == snapshot
    decoded["actuator_displacements_mm"][0] = False
    if reseal:
        decoded["digest"] = _digest({key: value for key, value in decoded.items() if key != "digest"})
    with pytest.raises(ValueError, match="STALE_OR_INCONSISTENT_THREE_POINT_PLAN"):
        planner.reopen(decoded, **request)
    with pytest.raises(ValueError, match="STALE_OR_INCONSISTENT_THREE_POINT_PLAN"):
        planner.edit(decoded, request, tip_deg=0.25)
    with pytest.raises(ValueError, match="INVALID_THREE_POINT_NUMBERS"):
        planner.plan(**request, tip_deg=False)
    with pytest.raises(ValueError, match="THREE_POINT_RETENTION_UNESTABLISHED"):
        planner.plan(**(request | dict(virtual_reference=False)))


def test_m4_post_and_native_plan_swap_are_refused(tmp_path, row):
    mechanical = catalog_bytes(row)
    optical = optical_catalog()
    original = project("folded", optical)
    planner = ThreePointPlanner(mechanical, original)
    post = next(part for part in planner.catalog.posts if part.top_thread == "M4")
    for face in ("Y_LOW", "X_LOW"):
        with pytest.raises(ValueError, match=f"^{THREE_POINT_SUPPORT_UNSUPPORTED}$"):
            three_point_support(planner.catalog, SKU, receiver_sku=post.identity, installation_face=face)
    path = tmp_path / "parts.json"
    path.write_bytes(mechanical)
    out = tmp_path / "plan"
    args = dict(catalog=optical, mechanical=[str(path)])
    ap.derive_plan(original, out_dir=out, **args)
    plan = ap.open_plan(out, **args)
    initial = plan.head
    bom = ap.design_bom(plan)
    mirror = item_of(plan.head, "OS-OPT-TEST-MIR-FLAT")
    current = hardware(plan.head, mirror.item_id)["MOUNT"]
    with pytest.raises(ap.AssemblyPlanError) as caught:
        plan.edit([dict(op="set_hardware", item_id=current.item_id, opensci_sku=SKU)])
    assert caught.value.details["reason"] == THREE_POINT_SUPPORT_UNSUPPORTED
    reopened = ap.open_plan(out, **args)
    assert reopened.head == initial
    assert reopened.head.revision == 1
    assert ap.design_bom(reopened) == bom
