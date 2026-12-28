"""Native catalog, static trial, replay and round mount regressions."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from math import sqrt

import pytest

from derive_helpers import optical_catalog, project
from kernel_fixture import catalog as round_catalog, reference_request
from mechanical_fixture import OPENSCI_FIXTURE, fixture_document
from os_optics import assembly_plan as ap
from os_optics.assembly_plan.kernel import AssemblyResolutionRefusal, ChainPins, resolve_assembly
from os_optics.assembly_plan.kernel.catalog import KRectangularFilter, RECTANGULAR_FILTER_SUPPORT_UNSUPPORTED
from os_optics.assembly_plan.mechanical import MechanicalCatalogError, MechanicalSourceKind, load_mechanical_catalog, mechanical_catalog_json_schema
from os_optics.assembly_plan.mechanical import load_mechanical_document
from os_optics.assembly_plan.rectangular_filter import RectangularFilterPlanner, rectangular_filter_support
from os_optics.assembly_plan.translation_stage_plan import _digest
from plan_helpers import hardware, item_of
from test_cli_catalog_mechanical import _cli
from test_mechanical_translation_stage import catalog_bytes

SKU = "OS-MECH-RECT-FILTER-30"
HALF = sqrt(0.5)


@pytest.fixture
def mount():
    row = deepcopy(next(item for item in fixture_document(OPENSCI_FIXTURE)["identities"]
                        if item.get("mount_kind") == "KINEMATIC"))
    for key in ("holds", "post_thread", "centre_height_mm", "post_fastening", "mechanisms"):
        del row[key]
    row["envelope"] = {"min_mm": [-6, -15, 0], "max_mm": [13, 15, 15]}
    row.update(opensci_sku=SKU, mount_kind="RECTANGULAR_FILTER", rectangular_filter=dict(
        base_width_mm=30, seat_height_mm=10, clamp_spacing_mm=22.5, reference_gap_mm=2.5,
        reference_centre_x_mm=-2.25, nominal_max_thickness_mm=4,
        contact_kind="PAD_PAIR", bottom_hole=dict(clearance_diameter_mm=5, counterbore_diameter_mm=8,
                                                  counterbore_depth_mm=4.6),
    ))
    row["basis"] = {"rectangular_filter": "CAD_DERIVED", "envelope": "CAD_DERIVED"}
    return row


@pytest.fixture
def trial(mount):
    mechanical = catalog_bytes(mount)
    reference = dict(schema="opensci.project", project_schema_version="2.0", observations=[
        dict(observation_id="P", pose=dict(position_mm=[0, 0, 25], quaternion_wxyz=[HALF, 0, HALF, 0])),
    ])
    cases = [
        dict(case_id="square", width_mm=30, height_mm=30),
        dict(case_id="rectangle", width_mm=22.5, height_mm=20),
        dict(case_id="too_narrow", width_mm=22, height_mm=20),
        dict(case_id="overhang", width_mm=31, height_mm=20),
        dict(case_id="wrong_thickness", width_mm=30, height_mm=30, thickness_mm=3),
        dict(case_id="lifted", width_mm=30, height_mm=30, lift_mm=0.5),
    ]
    for index, case in enumerate(cases):
        case.setdefault("thickness_mm", 2.5)
        case.setdefault("lift_mm", 0)
        case.update(sku=SKU, evidence_sha256="a" * 64, status="CONTACT_VERIFIED" if index < 2 else "REJECTED")
    return mechanical, reference, dict(mechanical_digest=load_mechanical_catalog(mechanical).content_digest, cases=cases)


def request(case):
    return {"instance_id": "P", **{key: value for key, value in case.items() if key not in ("status", "evidence_sha256")}}


def test_static_preview_and_edit(trial):
    mechanical, reference, evidence = trial
    raw = json.dumps(evidence).encode()
    planner = RectangularFilterPlanner(mechanical, reference, raw, trusted_evidence_sha256=sha256(raw).hexdigest())
    square, rectangle, *rejected = map(request, evidence["cases"])
    original = planner.plan(**square)
    base = original["installation_pose"]
    assert original["body_poses"] == {"base": base}
    assert original["axis_height_mm"] == 25
    assert original["optic_centre_mm"] == [-2.25, 0, 25]
    assert original["optic_face_centres_mm"] == [[-3.5, 0, 25], [-1, 0, 25]]
    assert original["support_interface"] == dict(key="base.bottom", kind="COUNTERBORED_CLEARANCE_HOLE",
                                                 status="FASTENING_UNVERIFIED")
    assert original["purchase_bom"] == []
    assert original["project"]["observations"][0]["pose"]["position_mm"] == original["optic_centre_mm"]
    with pytest.raises(ValueError, match="RECTANGULAR_FILTER_PROJECT_REFERENCE_MISMATCH"):
        planner.plan(**rectangle)
    placed_rectangle = rectangle | {"position_mm": (0, 0, 5)}
    edited = planner.edit(original, square, **placed_rectangle)
    assert edited["axis_height_mm"] == 20
    assert edited["optic_centre_mm"] == original["optic_centre_mm"]
    assert edited["body_poses"]["base"]["position_mm"] == [0, 0, 5]
    assert planner.reopen(json.loads(json.dumps(edited)), **placed_rectangle) == edited
    assert planner.reopen(original, **square) == original
    for negative in rejected:
        with pytest.raises(ValueError, match="RECTANGULAR_FILTER_GEOMETRY_REJECTED"):
            planner.edit(original, square, **negative)
    with pytest.raises(ValueError, match="RECTANGULAR_FILTER_OUTSIDE_EVIDENCE_DOMAIN"):
        planner.edit(original, square, width_mm=29.99)
    altered = {key: value for key, value in edited.items() if key != "digest"} | {"axis_height_mm": 0}
    with pytest.raises(ValueError, match="STALE_OR_INCONSISTENT_RECTANGULAR_FILTER_PLAN"):
        planner.reopen(altered | {"digest": _digest(altered)}, **placed_rectangle)


def test_rotated_base(trial):
    mechanical, reference, evidence = trial
    reference["observations"][0]["pose"] = dict(position_mm=[4, 5, 31], quaternion_wxyz=[.5, -.5, .5, .5])
    planner = RectangularFilterPlanner(mechanical, reference, evidence, trusted_evidence_sha256=_digest(evidence))
    result = planner.plan(**request(evidence["cases"][0]), position_mm=(4, 5, 6), quaternion_wxyz=(HALF, 0, 0, HALF))
    assert result["optical_axis_lab"] == pytest.approx([0, 1, 0], abs=1e-12)
    assert result["optic_centre_mm"] == pytest.approx([4, 2.75, 31])


def test_pins_and_signed_geometry(trial):
    mechanical, reference, evidence = trial
    pin = _digest(evidence)
    changed = deepcopy(evidence)
    changed["cases"][0]["lift_mm"] = 0.5
    with pytest.raises(ValueError, match="RECTANGULAR_FILTER_EVIDENCE_DIGEST_MISMATCH"):
        RectangularFilterPlanner(mechanical, reference, changed, trusted_evidence_sha256=pin)
    with pytest.raises(ValueError, match="INVALID_RECTANGULAR_FILTER_PREVIEW_GEOMETRY"):
        RectangularFilterPlanner(mechanical, reference, changed, trusted_evidence_sha256=_digest(changed))
    changed = evidence | {"mechanical_digest": "b" * 64}
    with pytest.raises(ValueError, match="RECTANGULAR_FILTER_EVIDENCE_MECHANICAL_MISMATCH"):
        RectangularFilterPlanner(mechanical, reference, changed, trusted_evidence_sha256=_digest(changed))


def test_wire_contract_and_catalog_filters(mount, tmp_path, empty_catalog_store):
    raw = catalog_bytes(mount)
    identity = load_mechanical_catalog(raw).identity(SKU)
    assert identity.rectangular_filter.reference_centre_x_mm == -2.25
    assert {"holds", "post_thread", "centre_height_mm"}.isdisjoint(identity.payload())
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(catalog_bytes(mount, version="1.1"))
    with pytest.raises(MechanicalCatalogError, match="explicit local mechanical preview"):
        load_mechanical_document(raw, source=MechanicalSourceKind.STORE)
    for field, value in (("centre_height_mm", 25), ("post_thread", "M4"), ("rectangular_filter", None)):
        with pytest.raises(MechanicalCatalogError):
            load_mechanical_catalog(catalog_bytes(mount | {field: value}))
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(catalog_bytes(mount | {"rectangular_filter": mount["rectangular_filter"] |
                                                       {"reference_gap_mm": "2.5"}}))
    catalog_path = tmp_path / "mechanical.json"
    catalog_path.write_bytes(raw)
    cmd = ("catalog", "mechanical", "list", "--mechanical", str(catalog_path), "--kind", "MOUNT")
    code, result = _cli(*cmd)
    assert code == 0
    row = next(row for row in result["identities"] if row["opensci_sku"] == SKU)
    assert row["facts"]["rectangular_filter"]["base_width_mm"] == 30
    assert row["facts"].get("holds") is None
    code, result = _cli(*cmd, "--holds-size", "50.8")
    assert code == 0
    assert SKU not in {row["opensci_sku"] for row in result["identities"]}


def test_generic_swap_refusal_preserves_bom_and_history(trial, tmp_path):
    mechanical, reference, evidence = trial
    planner = RectangularFilterPlanner(mechanical, reference, evidence, trusted_evidence_sha256=_digest(evidence))
    member = planner.catalog.member(SKU)
    assert isinstance(member, KRectangularFilter)
    assert member not in planner.catalog.mounts
    assert planner.catalog.restricted_to({SKU}).member(SKU) == member
    receiver = next(post for post in planner.catalog.posts if post.top_thread == "M4")
    with pytest.raises(ValueError, match=RECTANGULAR_FILTER_SUPPORT_UNSUPPORTED):
        rectangular_filter_support(planner.catalog, SKU, receiver_sku=receiver.identity)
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
    with pytest.raises(ap.AssemblyPlanError) as refusal:
        plan.edit([dict(op="set_hardware", item_id=current.item_id, opensci_sku=SKU)])
    assert refusal.value.details["reason"] == RECTANGULAR_FILTER_SUPPORT_UNSUPPORTED
    assert ap.design_bom(ap.open_plan(out, **args)) == bom
    assert {file.relative_to(out): file.read_bytes() for file in out.rglob("*") if file.is_file()} == before


def test_pinned_generic_resolution_refuses_static_mount(trial):
    mechanical, reference, evidence = trial
    planner = RectangularFilterPlanner(mechanical, reference, evidence, trusted_evidence_sha256=_digest(evidence))
    round_request = reference_request()
    baseline = round_catalog()
    with_preview = replace(baseline, rectangular_filters=planner.catalog.rectangular_filters)
    assert resolve_assembly(round_request, with_preview) == resolve_assembly(round_request, baseline)
    optic, = round_request.optics
    pinned = replace(round_request, optics=(replace(optic, pins=ChainPins(mount=SKU)),))
    with pytest.raises(AssemblyResolutionRefusal) as refusal:
        resolve_assembly(pinned, with_preview)
    assert refusal.value.details["reason"] == RECTANGULAR_FILTER_SUPPORT_UNSUPPORTED


@pytest.mark.parametrize("diameter", [3, 4])
def test_mounting_bore_requires_m4_clearance(mount, diameter):
    mount["rectangular_filter"]["bottom_hole"]["clearance_diameter_mm"] = diameter
    with pytest.raises(MechanicalCatalogError) as refusal:
        load_mechanical_catalog(catalog_bytes(mount))
    assert any("M4 clearance diameter must exceed 4 mm" in issue["msg"] for issue in refusal.value.problems)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("seat_height_mm", 100, "seat height must lie inside the envelope"),
    ("reference_centre_x_mm", 100, "reference gap faces must lie inside the envelope"),
    ("reference_centre_x_mm", -5, "reference gap faces must lie inside the envelope"),
    ("reference_centre_x_mm", 12, "reference gap faces must lie inside the envelope"),
    ("base_width_mm", 31, "seat width must lie inside the envelope"),
    ("clamp_spacing_mm", 31, "clamp spacing must fit the base width"),
])
def test_mount_datums_are_bounded(mount, field, value, error):
    mount["rectangular_filter"][field] = value
    with pytest.raises(MechanicalCatalogError) as refusal:
        load_mechanical_catalog(catalog_bytes(mount))
    assert any(error in issue["msg"] for issue in refusal.value.problems)


def test_envelope_accepts_reference_rounding_within_fact_tolerance(mount):
    mount["envelope"] = {"min_mm": [-3.4999995, -14.9999995, 0], "max_mm": [-1.0000005, 14.9999995, 9.9999995]}
    assert load_mechanical_catalog(catalog_bytes(mount)).identity(SKU) is not None


def test_rolled_rectangle_cannot_exchange_height_and_width(trial):
    mechanical, reference, evidence = trial
    # A quarter turn about the unchanged +X light axis moves the width from +Y to +Z.
    reference["observations"][0]["pose"] = dict(position_mm=[0, 0, 20], quaternion_wxyz=[.5, .5, .5, .5])
    planner = RectangularFilterPlanner(mechanical, reference, evidence, trusted_evidence_sha256=_digest(evidence))
    with pytest.raises(ValueError, match="RECTANGULAR_FILTER_PROJECT_REFERENCE_MISMATCH"):
        planner.plan(**request(evidence["cases"][1]))


def test_equivalent_numeric_requests_share_digest_and_reopen(trial):
    mechanical, reference, evidence = trial
    negative_zero_evidence = deepcopy(evidence)
    negative_zero_evidence["cases"][0]["lift_mm"] = -0.0
    planner = RectangularFilterPlanner(mechanical, reference, negative_zero_evidence,
                                       trusted_evidence_sha256=_digest(negative_zero_evidence))
    integer_request = request(evidence["cases"][0])
    float_request = integer_request | dict(width_mm=30.0, height_mm=30.0, lift_mm=-0.0,
                                          position_mm=(0.0, -0.0, 0.0),
                                          quaternion_wxyz=(1.0, -0.0, 0.0, -0.0))
    original = planner.plan(**integer_request)
    equivalent = planner.plan(**float_request)
    assert original["digest"] == equivalent["digest"]
    assert planner.reopen(original, **float_request) == equivalent
    assert planner.reopen(equivalent, **integer_request) == original
    assert json.dumps(original["installation_pose"]) == (
        '{"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}'
    )
    assert json.dumps(original["lift_mm"]) == "0.0"
    assert type(original["width_mm"]) is float


@pytest.mark.parametrize("change", [
    {"width_mm": True}, {"lift_mm": False},
    {"position_mm": (False, 0, 0)}, {"quaternion_wxyz": (True, 0, 0, 0)},
])
def test_normalization_keeps_booleans_invalid(trial, change):
    mechanical, reference, evidence = trial
    planner = RectangularFilterPlanner(mechanical, reference, evidence, trusted_evidence_sha256=_digest(evidence))
    with pytest.raises(ValueError, match="INVALID_RECTANGULAR_FILTER_NUMBERS"):
        planner.plan(**(request(evidence["cases"][0]) | change))


def test_mount_schema_requires_height_only_for_non_rectangular_mounts(mount):
    schema = mechanical_catalog_json_schema()["$defs"]["MountIdentityV1"]
    assert schema["if"]["properties"]["mount_kind"] == {"const": "RECTANGULAR_FILTER"}
    assert schema["then"]["not"]["required"] == ["centre_height_mm"]
    assert "centre_height_mm" in schema["else"]["required"]
    assert schema["else"]["properties"]["centre_height_mm"] == {"type": "number"}

    ordinary = deepcopy(next(row for row in fixture_document(OPENSCI_FIXTURE)["identities"]
                             if row.get("mount_kind") == "KINEMATIC"))
    assert load_mechanical_catalog(catalog_bytes(mount)).identity(SKU) is not None
    ordinary["opensci_sku"] = "OS-MECH-TEST-MOUNT-HEIGHT"
    assert load_mechanical_catalog(catalog_bytes(ordinary)).identity(ordinary["opensci_sku"]) is not None
    del ordinary["centre_height_mm"]
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(catalog_bytes(ordinary))
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(catalog_bytes(ordinary | {"centre_height_mm": None}))
    with pytest.raises(MechanicalCatalogError):
        load_mechanical_catalog(catalog_bytes(mount | {"centre_height_mm": None}))
