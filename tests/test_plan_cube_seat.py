"""Public 1.1 cube seats keep nominal geometry and real-world evidence distinct."""

from dataclasses import replace

import pytest

import catalog3_products as optical
import local_helpers as local
import mechanical_fixture as mechanical
from kernel_fixture import BEAM_X, look
from os_optics import assembly_plan as ap
from os_optics.assembly_plan.kernel import AssemblyResolutionRequestV2, KernelCatalog, resolve_assembly, resolve_optic_chain
from os_optics.assembly_plan.kernel.beam import cube_ports
from os_optics.assembly_plan.kernel.catalog import OpticMechanicsV1
from os_optics.assembly_plan.kernel.models import OpticRequest
from os_optics.assembly_plan.kernel.resolve import mount_incompatibility
from os_optics.assembly_plan.mechanical import (MechanicalCatalogError, MechanicalSources, VisualPrimitiveV1,
                                               canonical_visual, seal_mechanical_document)
from os_optics.assembly_plan.mechanical import canonical_mechanical_bytes as canonical
from os_optics.local import load_public_catalog
from test_plan_fork_clamp import catalog as fork_catalog

MOUNT = "OS-MECH-TEST-CUBE"
ALTERNATE = "OS-MECH-TEST-CUBE-ALT"
WRONG = "OS-MECH-TEST-CUBE-WRONG"


def add_mount(doc, edge, height, groove, intrusion, conflict, *, sku=MOUNT):
    item = mechanical._mount(
        sku, "CUBE_PLATFORM", "Test cube platform", "测试方体座",
        [mechanical._box((-edge, -edge, 0), (edge, edge, height))],
        ((-edge, -edge, 0), (edge, edge, height)),
        {"shape": "CUBE", "size_mm": edge, "size_tolerance_mm": 0.05, "transmissive": True},
        {"centre_height_mm": "PREVIEW_ASSUMPTION", "post_thread": "PREVIEW_ASSUMPTION"}, centre=height + edge / 2)
    item["cube_seat"] = dict(support_height_mm=height, intrusion_mm=intrusion, model_version_conflict=conflict)
    if groove is not None:
        item["cube_seat"]["groove_width_mm"] = groove
    doc["identities"].append(item)
    doc["identities"].sort(key=lambda i: i["opensci_sku"])
    return item


@pytest.mark.parametrize("edge,height,groove,intrusion,conflict,centre", [
    (10., 6.4, None, .409, True, 11.4),
    (12.7, 6.35, 12.72, 0., False, 12.7),
    (15., 6.4, 15., .459, False, 13.9),
    (20., 6.4, 20., .459, False, 16.4),
    (25.4, 6.4, 25.5, .409, False, 19.1),
])
def test_nominal_cube_chains(edge, height, groove, intrusion, conflict, centre):
    doc = fork_catalog()
    add_mount(doc, edge, height, groove, intrusion, conflict)
    catalog = KernelCatalog.from_sources(MechanicalSources.of(canonical(seal_mechanical_document(doc))))
    half = edge / 2
    body = VisualPrimitiveV1.model_validate(mechanical._box((-half,) * 3, (half,) * 3))
    optics = OpticMechanicsV1(optical_sku=optical.CUBE, category="BEAMSPLITTER_CUBE", shape="CUBE", size_mm=edge,
                             thickness_mm=edge, axial_min_mm=-half, axial_max_mm=half, transmissive=True,
                             visual=(body,), color_rgb=(.5, .5, .5))
    request = OpticRequest("C", optical.CUBE, "splitter", (0., 0., 0.), BEAM_X, (), optics, cube_ports(edge))
    chain = resolve_optic_chain(request, catalog)
    assert chain.mount.identity == MOUNT and chain.mount.centre_height_mm == pytest.approx(centre)
    details = {check.kind: check for check in chain.checks}
    seat = details["CUBE_SEAT_NOMINAL"].context
    assert seat["support_height_mm"] == height
    assert seat["model_version_conflict"] is conflict
    assert seat["intrusion_mm"] == intrusion
    assert seat["intrusion_status"] == ("DETECTED" if intrusion else "NOT_DETECTED")
    assert seat.get("groove_width_mm") == groove
    assert details["CUBE_SEAT_PHYSICAL_FIT"].status == details["MOUNT_BEAM_CLEARANCE"].status == "NOT_RUN"
    assert {p["port_id"]: p["direction_in_mount"] for p in seat["ports"]} == {
        "IN": [1., 0., 0.], "OUT_T": [1., 0., 0.], "OUT_R": [0., 1., 0.]}
    assembly = resolve_assembly(AssemblyResolutionRequestV2(optics=(request,)), catalog)
    for result in (chain, assembly):
        checks = {check.kind: check for check in result.checks}
        envelope = checks["INTRA_CHAIN_ENVELOPE"]
        assert envelope.status == "NOT_RUN"
        assert envelope.context == {"reason": "CUBE_SEAT_STATIC_UNVERIFIED"}
        assert checks["CUBE_SEAT_NOMINAL"].context["intrusion_mm"] == intrusion
        assert checks["CUBE_SEAT_PHYSICAL_FIT"].status == "NOT_RUN"
    rolled = replace(request, rotation_design=look((1., 0., 0.), (0., 1., 0.)))
    assert mount_incompatibility(rolled, chain.mount, catalog.posts) == "CUBE_SEAT_ORIENTATION"
    blocker = VisualPrimitiveV1.model_validate(mechanical._box((-1., half, centre - 1), (1., half + 3, centre + 1)))
    recorded = replace(chain.mount, visual=(blocker,), basis=(*chain.mount.basis, ("visual", "CAD_DERIVED")))
    assert mount_incompatibility(request, recorded, catalog.posts) == "CUBE_SEAT_PORT_BLOCKED"


def test_v10_and_inconsistent_height_are_refused():
    doc = mechanical.opensci_document()
    mount = add_mount(doc, 12.7, 6.35, None, 0., False)
    with pytest.raises(MechanicalCatalogError) as old_schema:
        MechanicalSources.of(canonical(seal_mechanical_document(doc)))
    assert "cube_seat requires mechanical schema 1.1" in str(old_schema.value.problems)
    doc["schema_version"] = "1.1"
    mount["centre_height_mm"] = 14.
    with pytest.raises(MechanicalCatalogError) as wrong_height:
        MechanicalSources.of(canonical(seal_mechanical_document(doc)))

    assert "support_height_mm" in str(wrong_height.value.problems)

def test_preview_rechecks_swapped_mount_and_roll(tmp_path):
    doc = fork_catalog()
    add_mount(doc, 12.7, 6.35, 12.72, 0., False)
    alternate_mount = add_mount(doc, 12.7, 6.4, 12.72, .409, True, sku=ALTERNATE)
    lip = mechanical._box((-6., 6.35 - .409, 6.4), (6., 8., 9.4))
    alternate_mount["visual"] = [v.payload() for v in canonical_visual(
        VisualPrimitiveV1.model_validate(row) for row in [*alternate_mount["visual"], lip])]
    alternate_mount["envelope"]["max_mm"][2] = 9.4
    add_mount(doc, 10., 6.4, None, 0., False, sku=WRONG)
    path = tmp_path / "mechanical.json"
    path.write_bytes(canonical(seal_mechanical_document(doc)))
    optical_doc = optical.catalog3_document(optical.cube())
    optical_doc["products"][0]["commercial_readiness"] = "ORDERABLE"
    cat = load_public_catalog(optical_doc)
    component = dict(instance_id="C", optical_role="splitter",
                     product=dict(optical_sku=optical.CUBE, catalog_version=optical.CATALOG_VERSION),
                     nominal_pose=dict(position_mm=[0., 0., 0.], quaternion_wxyz=BEAM_X), retained_dofs=[])
    project = local.project([local.source(position=(-40., 0., 0.)), component],
                            [local.plane("T", (50., 0., 0.)), local.plane("R", (0., 50., 0.), local.ALONG_Y)])
    ap.derive_plan(project, out_dir=tmp_path / "plan", catalog=cat, mechanical=[str(path)])
    plan = ap.open_plan(tmp_path / "plan", catalog=cat, mechanical=[str(path)])
    finding, = [f for f in plan.head.findings if f.code.value == "CUBE_SEAT_PREVIEW_ASSUMPTION"]
    assert finding.severity.value == "WARNING"
    assert not any(f.severity.value == "ERROR" for f in plan.head.findings)
    mount = next(i for i in plan.head.items if i.role.value == "MOUNT")
    optic = next(i for i in plan.head.items if i.design_instance_id == "C")
    scene = ap.plan_preview(plan).scene
    seat_mate = next(m for m in scene.mates if m.part_a_ref == optic.item_id)
    assert seat_mate.interface_designation == "CUBE12.7-SEAT"
    assert seat_mate.b_in_a.position_mm == (0., 0., 0.)
    assert next(m for m in scene.mates if m.part_a_ref == mount.item_id).interface_designation == "M4"
    assert {tuple(a.through) for a in scene.beam_reference.beam_axes} == {("SRC", "C", "T"), ("C", "R")}
    alternate = ALTERNATE if mount.identity.opensci_sku == MOUNT else MOUNT
    swapped = plan.edit([{"op": "set_hardware", "item_id": mount.item_id, "opensci_sku": alternate}]).revision
    swapped_finding, = [f for f in swapped.findings if f.code.value == "CUBE_SEAT_PREVIEW_ASSUMPTION"]
    assert swapped_finding.details["model_version_conflict"] != finding.details["model_version_conflict"]
    assert swapped.item(mount.item_id).placement.pose_in_lab.position_mm[2] != mount.placement.pose_in_lab.position_mm[2]
    assert not any(f.severity.value == "ERROR" for f in swapped.findings)
    assert mount.item_id in swapped.status.evidence.preview_assumption_items
    assert ap.plan_preview(plan, revision=swapped.revision).scene.mates
    bad = plan.edit([{"op": "set_hardware", "item_id": mount.item_id, "opensci_sku": WRONG}]).revision
    assert any(f.code.value == "INTERFACE_MISMATCH" and f.details["rule"] == "SIZE" for f in bad.findings)
    plan.edit([{"op": "set_hardware", "item_id": mount.item_id, "opensci_sku": MOUNT}])
    rolled = plan.edit([{"op": "move_optic", "item_id": optic.item_id, "delta_design_mm": [0., 0., 0.], "quaternion_wxyz": look((1., 0., 0.), (0., 1., 0.))}]).revision
    assert any(f.code.value == "INTERFACE_MISMATCH" and f.details["rule"] == "CUBE_SEAT_ORIENTATION" for f in rolled.findings)
