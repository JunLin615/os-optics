"""Component-level preview and normal chain refusal for a slotted spherical mount."""

from copy import deepcopy
from dataclasses import replace
from math import sqrt
import json

import pytest

from derive_helpers import optical_catalog, project
from mechanical_fixture import OPENSCI_FIXTURE, fixture_document
from os_optics import assembly_plan as ap
from os_optics.assembly_plan.gimbal import GimbalPlanner, gimbal_clip, gimbal_pose, gimbal_support, gimbal_trial_clip
from os_optics.assembly_plan.kernel.geometry import rotate
from os_optics.assembly_plan.mechanical import (
    MechanicalCatalogError,
    canonical_mechanical_bytes,
    load_mechanical_catalog,
    seal_mechanical_document,
)
from plan_helpers import BOARD_450, hardware, item_of
from test_mechanical_translation_stage import catalog_bytes


MIRROR = "OS-OPT-TEST-MIR-FLAT"
GIMBAL = "OS-MECH-TEST-GIMBAL-38"


@pytest.fixture
def mechanical():
    source = fixture_document(OPENSCI_FIXTURE)["identities"]
    row = deepcopy(next(r for r in source if r.get("mount_kind") == "KINEMATIC"))
    row.update(opensci_sku=GIMBAL, centre_height_mm=20, post_fastening=[], mechanisms=[],
               gimbal=dict(slot_fastener="M6", slot_width_mm=6.4, pivot_mm=[10, 0, 20]))
    row["holds"].update(size_mm=38.1, size_tolerance_mm=0, transmissive=False)
    for field in ("thickness_min_mm", "thickness_max_mm"):
        row["holds"].pop(field, None)
    row.pop("post_thread")
    for key in tuple(row["basis"]):
        if key.startswith(("mechanism.", "holds.thickness")) or key == "post_thread":
            row["basis"].pop(key)
    return catalog_bytes(row)


@pytest.mark.parametrize(("section", "field", "value", "message"), [
    ("holds", "thickness_min_mm", 0, "gimbal must omit legacy optic thickness limits"),
    ("holds", "thickness_max_mm", 10, "gimbal must omit legacy optic thickness limits"),
    ("gimbal", "slot_width_mm", 5.9, "open slot must clear the nominal fastener shank"),
    ("gimbal", "slot_width_mm", 6, "open slot must clear the nominal fastener shank"),
    (None, "centre_height_mm", 20.0000001, "centre_height_mm must equal pivot Z"),
    ("gimbal", "pivot_mm", [True, 0, 20], "valid number"),
    ("gimbal", "seat_mm", ["13", 0, 20], "valid number"),
])
def test_resealed_catalog_rejects_invalid_gimbal(mechanical, section, field, value, message):
    document = json.loads(mechanical)
    mount = next(row for row in document["identities"] if row["opensci_sku"] == GIMBAL)
    (mount if section is None else mount[section])[field] = value
    encoded = canonical_mechanical_bytes(seal_mechanical_document(document))
    with pytest.raises(MechanicalCatalogError) as caught:
        load_mechanical_catalog(encoded)
    assert any(message in problem["msg"] for problem in caught.value.problems)


@pytest.mark.parametrize("field", ["post_thread", "post_fastening"])
def test_ordinary_mount_diagnoses_missing_post_field(field):
    document = fixture_document(OPENSCI_FIXTURE)
    mount = next(row for row in document["identities"] if row.get("mount_kind") == "FIXED")
    mount.pop(field)
    encoded = canonical_mechanical_bytes(seal_mechanical_document(document))
    with pytest.raises(MechanicalCatalogError) as caught:
        load_mechanical_catalog(encoded)
    assert any(field in problem["msg"] for problem in caught.value.problems)


def test_project_catalog_version_checked_before_mirror_dimensions(mechanical):
    optical = optical_catalog()
    original = project("folded", optical).payload()
    mirror = next(c for c in original["components"] if c["optical_role"] == "mirror")
    mirror["product"]["catalog_version"] = optical.catalog_version
    new_release = optical.model_copy(update={"catalog_version": "2026-12-04.1"})
    assert new_release.catalog_version != optical.catalog_version
    planner = GimbalPlanner(mechanical, json.dumps(original).encode(), optical_catalog=new_release)
    with pytest.raises(ValueError, match="^CATALOG_VERSION_MISMATCH$"):
        planner.plan(sku=GIMBAL, instance_id=mirror["instance_id"], preview_assumption=True)


def test_rotate_readback_virtual_plane_and_refuse_real_mirror_swap(mechanical):
    optical = optical_catalog()
    original = project("folded", optical).payload()
    original["observations"].append(dict(observation_id="DEMO", pose=dict(
        position_mm=[13, 0, 20], quaternion_wxyz=[sqrt(.5), 0, sqrt(.5), 0])))
    planner = GimbalPlanner(mechanical, json.dumps(original).encode(), optical_catalog=optical)
    mirror = next(c for c in original["components"] if c["optical_role"] == "mirror")
    with pytest.raises(ValueError, match="GIMBAL_OPTIC_DIAMETER_MISMATCH"):
        planner.plan(sku=GIMBAL, instance_id=mirror["instance_id"], preview_assumption=True)
    mount = planner.catalog.member(GIMBAL)
    with pytest.raises(ValueError, match="GIMBAL_PREVIEW_ASSUMPTION_AND_PIVOT_REQUIRED"):
        gimbal_pose(mount, pitch_deg=1)
    request = dict(sku=GIMBAL, instance_id="DEMO", trial_seat_mm=[13, 0, 20], trial_seat_source="fixture",
                   virtual_reference=True, preview_assumption=True)
    reference = planner.plan(**request)
    moved = planner.edit(reference, request, pitch_deg=1, yaw_deg=2)
    assert planner.reopen(moved, **(request | dict(pitch_deg=1, yaw_deg=2))) == moved
    assert reference["project"]["components"] == moved["project"]["components"]
    assert moved["project_hash"] != reference["project_hash"]
    assert moved["body_poses"]["base"] == reference["body_poses"]["base"]
    body = moved["body_poses"]["carrier"]
    pivot = mount.gimbal.pivot_mm
    assert [x + y for x, y in zip(body["position_mm"], rotate(tuple(body["quaternion_wxyz"]), pivot))] == pytest.approx(pivot)


def test_nominal_board_top_and_production_fit_gate(mechanical):
    planner = GimbalPlanner(mechanical, b'{"schema":"opensci.project","project_schema_version":"2.0"}')
    mount = planner.catalog.member(GIMBAL)
    support = gimbal_support(planner.catalog, GIMBAL, receiver_sku=BOARD_450, hole=(0, 0), fastener="M6")
    assert support["reference_mm"][2] == 0 and support["status"] == "NOMINAL_ONLY"
    with pytest.raises(ValueError, match="GIMBAL_RECEIVER_HOLE_UNKNOWN"):
        gimbal_support(planner.catalog, GIMBAL, receiver_sku=BOARD_450, hole=(-1, 0), fastener="M6")
    trial = gimbal_trial_clip(mount, diameter_mm=38.1, thickness_mm=4, shoulder_x_mm=10, entry_x_mm=17,
                             shoulder_bore_mm=35, ring_bore_mm=34, ring_thickness_mm=2, recess_mm=1, source="fixture")
    assert trial["status"] == "VIRTUAL_TRIAL_ONLY"
    with pytest.raises(ValueError, match="GIMBAL_RETAINER_FIT_UNESTABLISHED"):
        gimbal_clip(mount, diameter_mm=38.1, thickness_mm=4, flat_back=True)


@pytest.mark.parametrize("width", [None, 5.9, 6.0, float("inf")])
def test_support_requires_positive_clearance(mechanical, width):
    planner = GimbalPlanner(mechanical, b'{"schema":"opensci.project","project_schema_version":"2.0"}')
    mount = planner.catalog.member(GIMBAL)
    # Programmatic catalog views can bypass wire validation. The solver must check them too.
    uncertain = replace(mount, gimbal=mount.gimbal.model_copy(update={"slot_width_mm": width}))
    catalog = replace(planner.catalog, gimbals=(uncertain,))
    with pytest.raises(ValueError, match="GIMBAL_SLOT_CLEARANCE_NOT_ESTABLISHED"):
        gimbal_support(catalog, GIMBAL, receiver_sku=BOARD_450, hole=(0, 0), fastener="M6")


def test_flat_back_risk_flag_does_not_diagnose_a_specific_interference(mechanical):
    document = json.loads(mechanical)
    row = next(row for row in document["identities"] if row["opensci_sku"] == GIMBAL)
    row["gimbal"]["flat_back_interference"] = True
    mount = load_mechanical_catalog(canonical_mechanical_bytes(seal_mechanical_document(document))).identity(GIMBAL)
    optic = dict(diameter_mm=38.1, thickness_mm=2)
    with pytest.raises(ValueError, match="^GIMBAL_RETAINER_FIT_UNESTABLISHED$"):
        gimbal_clip(mount, **optic, flat_back=True)
    # A self-consistent stack at a different position is still unverified with this risk flag.
    with pytest.raises(ValueError, match="^GIMBAL_RETAINER_FIT_UNESTABLISHED$"):
        gimbal_trial_clip(mount, **optic, shoulder_x_mm=100, entry_x_mm=105, shoulder_bore_mm=35,
                          ring_bore_mm=34, ring_thickness_mm=2, recess_mm=1, source="fixture")


def test_normal_plan_swap_refuses_gimbal_before_saving(tmp_path, mechanical):
    document = tmp_path / "parts.json"
    document.write_bytes(mechanical)
    assert load_mechanical_catalog(mechanical).identity(GIMBAL).post_thread is None
    optical = optical_catalog()
    path = tmp_path / "plan"
    args = dict(catalog=optical, mechanical=[str(document)])
    ap.derive_plan(project("folded", optical), out_dir=path, **args)
    plan = ap.open_plan(path, **args)
    mirror = item_of(plan.head, MIRROR)
    current = hardware(plan.head, mirror.item_id)["MOUNT"]
    with pytest.raises(ap.AssemblyPlanError) as error:
        plan.edit([dict(op="set_hardware", item_id=current.item_id, opensci_sku=GIMBAL)])
    assert error.value.details.get("reason") == "GIMBAL_SUPPORT_CHAIN_UNSUPPORTED", error.value.details
    assert ap.open_plan(path, **args).head.revision == 1
