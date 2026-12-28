"""Wire, rigid frame, and native support refusal tests with neutral fixtures."""

from copy import deepcopy
import json
from math import sqrt

import pytest

from derive_helpers import optical_catalog, project
from mechanical_fixture import OPENSCI_FIXTURE, fixture_document
from os_optics import assembly_plan as ap
from os_optics.assembly_plan.clear_edge import ClearEdgePlanner, clear_edge_support
from os_optics.assembly_plan.kernel.catalog import KClearEdge, KPost
from os_optics.assembly_plan.kernel.geometry import add, rotate
from os_optics.assembly_plan.mechanical import (
    MechanicalCatalogError,
    load_mechanical_catalog,
    mechanical_content_digest,
)
from os_optics.assembly_plan.translation_stage_plan import _digest
from plan_helpers import hardware, item_of
from test_mechanical_translation_stage import catalog_bytes


SKU = "OS-MECH-TEST-OPEN-SIDE"


@pytest.fixture
def row():
    source = fixture_document(OPENSCI_FIXTURE)["identities"]
    part = deepcopy(next(r for r in source if r.get("mount_kind") == "KINEMATIC"))
    part.update(opensci_sku=SKU, centre_height_mm=18, post_fastening=[], mechanisms=[])
    part.pop("post_thread")
    part["holds"].update(size_mm=30, size_tolerance_mm=0, transmissive=False)
    for field in ("thickness_min_mm", "thickness_max_mm", "clear_aperture_mm", "retainer_depth_mm", "rear_depth_mm"):
        part["holds"].pop(field, None)
        part["basis"].pop(f"holds.{field}", None)
    for key in tuple(part["basis"]):
        if key.startswith(("mechanism.", "holds.thickness")) or key == "post_thread":
            part["basis"].pop(key)
    part["clear_edge"] = dict(
        handedness="LEFT", bore_diameter_mm=7, placeholder_thickness_mm=3,
        installation_faces={
            "Z_LOW": dict(origin_mm=[0, 0, 0], axes=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                          opening_direction_y=1),
            "Y_LOW": dict(origin_mm=[2, 7, 9], axes=[[1, 0, 0], [0, 0, 1], [0, -1, 0]],
                          opening_direction_y=-1),
        },
    )
    return part


@pytest.mark.parametrize("invalid", ["legacy", "post_thread", "sign", "optical_flip", "mount_range"])
def test_wire_rejects_invalid_clear_edge(row, invalid):
    version = "1.2"
    if invalid == "legacy":
        version = "1.1"
    elif invalid == "post_thread":
        row["post_thread"] = "M4"
    elif invalid == "mount_range":
        row["holds"]["thickness_max_mm"] = 3
    elif invalid == "sign":
        row["clear_edge"]["installation_faces"]["Y_LOW"]["opening_direction_y"] = 0
    else:
        row["clear_edge"]["installation_faces"]["Y_LOW"]["axes"][0] = [-1, 0, 0]
    with pytest.raises(MechanicalCatalogError, match="(?i)invalid"):
        load_mechanical_catalog(catalog_bytes(row, version=version))


@pytest.mark.parametrize(("field", "value"), [
    ("transmissive", True),
    ("retainer_depth_mm", 3),
    ("rear_depth_mm", 3),
])
def test_resealed_catalog_refuses_asserted_clear_edge_optical_fit(row, field, value):
    original = load_mechanical_catalog(catalog_bytes(row))
    row["holds"][field] = value
    tampered = catalog_bytes(row)
    document = json.loads(tampered)
    assert document["content_digest"] == mechanical_content_digest(document) != original.content_digest
    with pytest.raises(MechanicalCatalogError) as exc:
        load_mechanical_catalog(tampered)
    assert any("without asserted fit or travel" in problem["msg"] for problem in exc.value.problems)


@pytest.fixture
def virtual_preview(row):
    original = {
        "schema": "opensci.project",
        "project_schema_version": "2.0",
        "observations": [
            dict(observation_id="TRIAL", pose=dict(
                position_mm=[8, 0, 18], quaternion_wxyz=[sqrt(0.5), 0, sqrt(0.5), 0])),
        ],
    }
    planner = ClearEdgePlanner(catalog_bytes(row), original)
    request = dict(sku=SKU, instance_id="TRIAL", virtual_reference=True, preview_assumption=True,
                   trial_seat_mm=[8, 0, 18], trial_seat_source="Synthetic reference geometry")
    return planner, request


@pytest.mark.parametrize("reseal", [False, True])
def test_reopen_and_edit_refuse_a_boolean_in_the_numeric_pose(virtual_preview, reseal):
    planner, request = virtual_preview
    original = planner.plan(**request)
    snapshot = json.loads(json.dumps(original))
    assert planner.reopen(snapshot, **request) == original
    snapshot["installation_pose"]["position_mm"][0] = False
    # Python equality alone equates False with zero.
    assert snapshot == original
    if reseal:
        snapshot["digest"] = _digest({key: value for key, value in snapshot.items() if key != "digest"})
    with pytest.raises(ValueError, match="^STALE_OR_INCONSISTENT_CLEAR_EDGE_PLAN$"):
        planner.reopen(snapshot, **request)
    with pytest.raises(ValueError, match="^STALE_OR_INCONSISTENT_CLEAR_EDGE_PLAN$"):
        planner.edit(snapshot, request)


def test_side_pose_uses_its_own_opening_and_preserves_axis_and_body(virtual_preview):
    planner, request = virtual_preview
    half = sqrt(0.5)
    mount = planner.catalog.member(SKU)
    assert isinstance(mount, KClearEdge)
    assert not any(part.identity == SKU for part in planner.catalog.mounts)
    assert planner.catalog.restricted_to({SKU}).member(SKU) == mount
    base = planner.plan(**request)
    side = dict(installation_face="Y_LOW", position_mm=[2, 7, 9], quaternion_wxyz=[half, half, 0, 0])
    moved = planner.edit(base, request, **side)
    assert moved["warnings"] == base["warnings"] == ["SUPPORT_PLANE_CLEARANCE_UNVERIFIED"]
    assert moved["project_hash"] == base["project_hash"]
    assert moved["handedness"] == base["handedness"] == "LEFT"
    assert moved["optical_axis_lab"] == pytest.approx([1, 0, 0])
    assert base["opening_direction_lab"] == pytest.approx([0, 1, 0])
    assert moved["opening_direction_lab"] == pytest.approx([0, 0, -1])
    assert moved["body_poses"]["base"] == moved["body_poses"]["carrier"]
    pose = moved["body_poses"]["base"]
    side_origin = mount.clear_edge.installation_faces.y_low.origin_mm
    assert add(pose["position_mm"], rotate(tuple(pose["quaternion_wxyz"]), side_origin)) == pytest.approx([2, 7, 9])
    assert moved["support_interface"]["key"] == "base.side" and moved["purchase_bom"] == []
    assert planner.reopen(moved, **(request | side)) == moved
    with pytest.raises(ValueError, match="STALE_OR_INCONSISTENT_CLEAR_EDGE_PLAN"):
        planner.reopen(moved | {"opening_direction_lab": [0, 1, 0]}, **(request | side))
    with pytest.raises(ValueError, match="CLEAR_EDGE_PROJECT_REFERENCE_MISMATCH"):
        planner.edit(base, request, installation_face="Y_LOW")
    with pytest.raises(ValueError, match="CLEAR_EDGE_MOTION_UNESTABLISHED"):
        planner.edit(base, request, pitch_deg=1)
    with pytest.raises(ValueError, match="CLEAR_EDGE_RETENTION_UNESTABLISHED"):
        planner.plan(**(request | dict(virtual_reference=False)))


def test_m4_post_and_native_plan_swap_are_refused(tmp_path, row):
    mechanical = catalog_bytes(row)
    optical = optical_catalog()
    original = project("folded", optical)
    planner = ClearEdgePlanner(mechanical, original)
    post = next(part for part in planner.catalog.posts if isinstance(part, KPost) and part.top_thread == "M4")
    for face in ("Z_LOW", "Y_LOW"):
        with pytest.raises(ValueError, match="^CLEAR_EDGE_SUPPORT_CHAIN_UNSUPPORTED$"):
            clear_edge_support(planner.catalog, SKU, receiver_sku=post.identity, installation_face=face)
    path = tmp_path / "parts.json"
    path.write_bytes(mechanical)
    out = tmp_path / "plan"
    args = dict(catalog=optical, mechanical=[str(path)])
    ap.derive_plan(original, out_dir=out, **args)
    plan = ap.open_plan(out, **args)
    mirror = item_of(plan.head, "OS-OPT-TEST-MIR-FLAT")
    current = hardware(plan.head, mirror.item_id)["MOUNT"]
    with pytest.raises(ap.AssemblyPlanError) as caught:
        plan.edit([dict(op="set_hardware", item_id=current.item_id, opensci_sku=SKU)])
    assert caught.value.details["reason"] == "CLEAR_EDGE_SUPPORT_CHAIN_UNSUPPORTED"
    assert ap.open_plan(out, **args).head.revision == 1
