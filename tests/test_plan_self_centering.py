"""Self-centering preview motion, provenance, and generic support refusal."""

from copy import deepcopy
import json
from math import sqrt

import pytest

from derive_helpers import optical_catalog, project
from mechanical_fixture import OPENSCI_FIXTURE, fixture_document
from os_optics import assembly_plan as ap
from os_optics.assembly_plan.kernel.catalog import KSelfCentering, SELF_CENTERING_SUPPORT_UNSUPPORTED
from os_optics.assembly_plan.kernel.geometry import add, rotate
from os_optics.assembly_plan.mechanical import (
    MechanicalCatalogError,
    canonical_mechanical_bytes,
    load_mechanical_catalog,
)
from os_optics.assembly_plan.self_centering import SelfCenteringPlanner, self_centering_support
from os_optics.assembly_plan.translation_stage_plan import _digest
from plan_helpers import hardware, item_of
from test_cli_catalog_mechanical import _cli
from test_mechanical_translation_stage import catalog_bytes

SKU = "OS-MECH-TEST-SELF-CENTERING"
OBS = "TRIAL"


@pytest.fixture
def row():
    mount = deepcopy(next(item for item in fixture_document(OPENSCI_FIXTURE)["identities"]
                          if item.get("mount_kind") == "KINEMATIC"))
    mount.update(opensci_sku=SKU, mount_kind="SELF_CENTERING", centre_height_mm=18, post_fastening=[], mechanisms=[])
    del mount["post_thread"], mount["holds"]
    mount["basis"] = {key: value for key, value in mount["basis"].items()
                      if key in {"centre_height_mm", "envelope", "visual"}}
    mount["basis"].update({
        "self_centering": "CAD_DERIVED",
        "self_centering.diameter_range_mm": "DATASHEET",
        "self_centering.bottom_tap": "DATASHEET",
        "self_centering.jaws": "PREVIEW_ASSUMPTION",
    })
    mount["self_centering"] = dict(
        optic_axis_origin_mm=[0, 0, 18], diameter_min_mm=3, diameter_max_mm=40,
        bottom_tap=dict(thread="M4", nominal_depth_mm=5, effective_depth_mm=None),
        jaws=[dict(body_key=f"jaw_{index}", pivot_mm=[0, y, z])
              for index, (y, z) in enumerate(((0, 28), (8, 13), (-8, 13)), 1)],
    )
    return mount


@pytest.fixture
def setup(row):
    mechanical = catalog_bytes(row)
    half = sqrt(0.5)
    reference_project = dict(schema="opensci.project", project_schema_version="2.0", observations=[
        dict(observation_id=OBS, pose=dict(position_mm=[0, 0, 18], quaternion_wxyz=[half, 0, half, 0])),
    ])
    report = dict(sku=SKU, thickness_mm=1, axial_offset_mm=0, optic_centre_x_mm=-7, evidence_sha256="a" * 64)
    cases = [
        dict(report, case_id="reference", diameter_mm=41, status="CAD_REFERENCE", pose="reference",
             jaw_angles_deg=[0, 0, 0]),
        dict(report, case_id="trial", diameter_mm=39, status="CONTACT_VERIFIED", pose="trial",
             jaw_angles_deg=[2, 2.01, 1.99]),
        dict(report, case_id="thick_trial", diameter_mm=38, thickness_mm=3, status="CONTACT_VERIFIED", pose="trial",
             jaw_angles_deg=[2, 2.01, 1.99]),
        dict(report, case_id="wrong_thickness", diameter_mm=39, thickness_mm=3, status="REJECTED", pose="trial"),
        dict(report, case_id="axial_offset", diameter_mm=39, axial_offset_mm=0.1, status="REJECTED", pose="trial"),
    ]
    evidence = dict(mechanical_digest=load_mechanical_catalog(mechanical).content_digest, cases=cases)
    return mechanical, reference_project, evidence


def _request(case):
    return {key: case[key] for key in ("sku", "case_id", "diameter_mm", "thickness_mm", "axial_offset_mm", "pose")}


def test_motion_and_discrete_edit(setup, row):
    mechanical, project, evidence = setup
    planner = SelfCenteringPlanner(mechanical, project, evidence, trusted_evidence_sha256=_digest(evidence))
    member = planner.catalog.member(SKU)
    assert isinstance(member, KSelfCentering)
    assert planner.catalog.restricted_to({SKU}).member(SKU) == member
    assert member not in planner.catalog.mounts
    reference, trial, thick, wrong_thickness, axial_offset = [
        dict(_request(case), instance_id=OBS) for case in evidence["cases"]
    ]
    original = planner.plan(**reference)
    assert original["geometry_status"] == "CAD_REFERENCE"
    assert original["diameter_mm"] > row["self_centering"]["diameter_max_mm"]
    assert all(pose == original["body_poses"]["base"] for pose in original["body_poses"].values())
    edited = planner.edit(original, reference, **trial)
    assert edited["geometry_status"] == "CONTACT_VERIFIED"
    assert edited["body_poses"]["base"] == original["body_poses"]["base"]
    assert edited["project_hash"] != edited["reference_project_hash"]
    assert edited["project"]["observations"][0]["pose"]["position_mm"] == [-7, 0, 18]
    assert edited["optic_face_centres_mm"] == [[-7.5, 0, 18], [-6.5, 0, 18]]
    assert edited["purchase_bom"] == []
    for jaw in row["self_centering"]["jaws"]:
        body = edited["body_poses"][jaw["body_key"]]
        pivot = tuple(jaw["pivot_mm"])
        assert add(body["position_mm"], rotate(tuple(body["quaternion_wxyz"]), pivot)) == pytest.approx(pivot)
        assert body["quaternion_wxyz"] != edited["body_poses"]["base"]["quaternion_wxyz"]
    thickened = planner.edit(edited, trial, **thick)
    assert thickened["body_poses"] == edited["body_poses"]
    assert thickened["optic_face_centres_mm"] == [[-8.5, 0, 18], [-5.5, 0, 18]]
    assert planner.reopen(json.loads(json.dumps(thickened)), **thick) == thickened
    for negative in (wrong_thickness, axial_offset):
        with pytest.raises(ValueError, match="SELF_CENTERING_GEOMETRY_REJECTED"):
            planner.edit(edited, trial, **negative)
    for changed in (dict(diameter_mm=39.000001), dict(axial_offset_mm=0.000001)):
        with pytest.raises(ValueError, match="SELF_CENTERING_OUTSIDE_EVIDENCE_DOMAIN"):
            planner.edit(edited, trial, **changed)


def test_placed_motion_recomputes_contact_plane_and_pivots(setup, row):
    mechanical, project, evidence = setup
    half = sqrt(0.5)
    position = (4, 5, 6)
    yaw = (half, 0, 0, half)
    project["observations"][0]["pose"] = {
        "position_mm": [4, 5, 24],
        "quaternion_wxyz": [0.5, -0.5, 0.5, 0.5],  # yaw composed with +Y quarter turn
    }
    planner = SelfCenteringPlanner(mechanical, project, evidence, trusted_evidence_sha256=_digest(evidence))
    trial = dict(_request(evidence["cases"][1]), instance_id=OBS)
    snapshot = planner.plan(**trial, position_mm=position, quaternion_wxyz=yaw)
    assert snapshot["optical_axis_lab"] == pytest.approx([0, 1, 0], abs=1e-12)
    assert snapshot["optic_centre_mm"] == pytest.approx([4, -2, 24])
    for jaw in row["self_centering"]["jaws"]:
        body = snapshot["body_poses"][jaw["body_key"]]
        pivot = tuple(jaw["pivot_mm"])
        actual = add(body["position_mm"], rotate(tuple(body["quaternion_wxyz"]), pivot))
        assert actual == pytest.approx(add(position, rotate(yaw, pivot)))


def test_pins_reject_modified_evidence_and_resealed_snapshot(setup):
    mechanical, project, evidence = setup
    pin = _digest(evidence)
    changed = deepcopy(evidence)
    changed["cases"][0]["status"] = "CONTACT_VERIFIED"
    with pytest.raises(ValueError, match="SELF_CENTERING_EVIDENCE_DIGEST_MISMATCH"):
        SelfCenteringPlanner(mechanical, project, changed, trusted_evidence_sha256=pin)
    with pytest.raises(ValueError, match="SELF_CENTERING_CONTACT_OUTSIDE_NOMINAL_DIAMETER"):
        SelfCenteringPlanner(mechanical, project, changed, trusted_evidence_sha256=_digest(changed))
    changed = deepcopy(evidence)
    changed["mechanical_digest"] = "b" * 64
    with pytest.raises(ValueError, match="SELF_CENTERING_EVIDENCE_MECHANICAL_MISMATCH"):
        SelfCenteringPlanner(mechanical, project, changed, trusted_evidence_sha256=_digest(changed))

    planner = SelfCenteringPlanner(mechanical, project, evidence, trusted_evidence_sha256=pin)
    request = dict(_request(evidence["cases"][1]), instance_id=OBS)
    edited = planner.plan(**request)
    altered = {key: value for key, value in edited.items() if key != "digest"}
    altered["body_poses"]["jaw_1"]["position_mm"][0] += 1
    altered["digest"] = _digest(altered)
    with pytest.raises(ValueError, match="STALE_OR_INCONSISTENT_SELF_CENTERING_PLAN"):
        planner.reopen(altered, **request)


def test_wire_requires_holds_for_historical_mounts_and_forbids_claims_on_preview(row):
    valid = catalog_bytes(row)
    assert load_mechanical_catalog(valid).identity(SKU).holds is None
    with pytest.raises(MechanicalCatalogError) as refusal:
        load_mechanical_catalog(catalog_bytes(row, version="1.1"))
    assert any("self_centering requires mechanical schema 1.2" in issue["msg"] for issue in refusal.value.problems)
    historical = deepcopy(next(item for item in fixture_document(OPENSCI_FIXTURE)["identities"]
                               if item.get("mount_kind") == "FIXED"))
    holds = historical.pop("holds")
    historical["opensci_sku"] = "OS-MECH-TEST-INVALID"
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(catalog_bytes(historical))
    incorrect_basis = deepcopy(row)
    incorrect_basis["basis"]["self_centering.jaws"] = "CAD_DERIVED"
    with pytest.raises(MechanicalCatalogError) as refusal:
        load_mechanical_catalog(catalog_bytes(incorrect_basis))
    assert any("jaw pivot lines require PREVIEW_ASSUMPTION" in issue["msg"] for issue in refusal.value.problems)
    row["holds"] = holds
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(catalog_bytes(row))


@pytest.mark.parametrize("jaw_index", range(3))
@pytest.mark.parametrize("pivot_x", [-1.0, 1e-9])
def test_wire_rejects_pivot_off_reference_plane(row, jaw_index, pivot_x):
    valid = catalog_bytes(row)
    assert load_mechanical_catalog(valid).identity(SKU).self_centering.jaws[jaw_index].pivot_mm[0] == 0
    row["self_centering"]["jaws"][jaw_index]["pivot_mm"][0] = pivot_x
    # Reseal the complete catalog so rejection is specific to the axial coordinate.
    with pytest.raises(MechanicalCatalogError) as refusal:
        load_mechanical_catalog(catalog_bytes(row))
    issue, = refusal.value.problems
    assert issue["loc"].endswith(f"self_centering.jaws.{jaw_index}.pivot_mm")
    assert "pivot_mm must lie on X=0" in issue["msg"]


def test_cli_unfiltered_and_size_filter(tmp_path, row, empty_catalog_store):
    path = tmp_path / "parts.json"
    path.write_bytes(catalog_bytes(row))
    base = ("catalog", "mechanical", "list", "--mechanical", str(path), "--kind", "MOUNT")
    code, result = _cli(*base)
    preview = next(r for r in result["identities"] if r["opensci_sku"] == SKU)
    assert code == 0 and "holds" not in preview["facts"]
    assert preview["facts"]["nominal_diameter_range_mm"] == [3, 40]
    for diameter in ("3", "25", "40"):
        code, result = _cli(*base, "--optic-diameter", diameter)
        assert code == 0 and result["diameter_screen"]["matches"][SKU] == "NOMINAL_JAW_RANGE"
        assert result["diameter_screen"]["physical_fit"] == "UNVERIFIED"
    for diameter in ("2.99", "40.01"):
        code, result = _cli(*base, "--optic-diameter", diameter)
        assert code == 0 and SKU not in result["diameter_screen"]["matches"]
    code, result = _cli(*base, "--holds-size", "50.8")
    assert code == 0 and [r["opensci_sku"] for r in result["identities"]] == ["OS-MECH-TEST-LENS-MOUNT-FIXED-D50"]


def test_generic_plan_refuses_swap_and_preserves_bom(setup, tmp_path):
    mechanical, reference_project, evidence = setup
    planner = SelfCenteringPlanner(mechanical, reference_project, evidence, trusted_evidence_sha256=_digest(evidence))
    post = next(part for part in planner.catalog.posts if part.top_thread == "M4")
    with pytest.raises(ValueError, match=SELF_CENTERING_SUPPORT_UNSUPPORTED):
        self_centering_support(planner.catalog, SKU, receiver_sku=post.identity)
    catalog = optical_catalog()
    path = tmp_path / "parts.json"
    path.write_bytes(mechanical)
    out = tmp_path / "plan"
    args = dict(catalog=catalog, mechanical=[str(path)])
    ap.derive_plan(project("folded", catalog), out_dir=out, **args)
    plan = ap.open_plan(out, **args)
    before = {file.relative_to(out): file.read_bytes() for file in out.rglob("*") if file.is_file()}
    bom = ap.design_bom(plan)
    mirror = item_of(plan.head, "OS-OPT-TEST-MIR-FLAT")
    current = hardware(plan.head, mirror.item_id)["MOUNT"]
    with pytest.raises(ap.AssemblyPlanError) as caught:
        plan.edit([dict(op="set_hardware", item_id=current.item_id, opensci_sku=SKU)])
    assert caught.value.details["reason"] == SELF_CENTERING_SUPPORT_UNSUPPORTED
    reopened = ap.open_plan(out, **args)
    assert reopened.head == plan.head
    assert ap.design_bom(reopened) == bom
    assert {file.relative_to(out): file.read_bytes() for file in out.rglob("*") if file.is_file()} == before


def test_unmarked_bottom_tap_retains_thread_without_a_depth_claim(row):
    tap = row["self_centering"]["bottom_tap"]
    tap["nominal_depth_mm"] = None
    mount = load_mechanical_catalog(catalog_bytes(row)).identity(SKU)
    assert mount.self_centering.bottom_tap.thread == "M4"
    assert mount.self_centering.bottom_tap.nominal_depth_mm is None
    assert mount.self_centering.bottom_tap.effective_depth_mm is None
    assert not mount.post_fastening
    for depth in (0, -1, "5", True):
        tap["nominal_depth_mm"] = depth
        with pytest.raises(MechanicalCatalogError):
            load_mechanical_catalog(catalog_bytes(row))


@pytest.mark.parametrize("depths", [
    {},
    {"nominal_depth_mm": None},
    {"effective_depth_mm": None},
    {"nominal_depth_mm": None, "effective_depth_mm": None},
    {"nominal_depth_mm": 5.25, "effective_depth_mm": None},
    {"nominal_depth_mm": 5},
])
def test_bottom_tap_round_trip(row, depths):
    row["self_centering"]["bottom_tap"] = {"thread": "M4", **depths}
    raw = catalog_bytes(row)
    assert canonical_mechanical_bytes(load_mechanical_catalog(raw)) == raw
