"""Estimated axial stops on rotation mounts only model bare, parallel round plates."""

from dataclasses import replace

import pytest

import derive_helpers as h
import mechanical_fixture as mechanical
from kernel_fixture import BEAM_X, ROTATION, catalog
from plan_helpers import LENS, derive, finding, hardware

from os_optics import assembly_plan as ap
from os_optics.assembly_plan.contract import AssemblyPlanErrorCode
from os_optics.assembly_plan.interfaces import _seat_findings, resolved_chains
from os_optics.assembly_plan.kernel import (AssemblyResolutionRefusal, AssemblyResolutionRequestV2, resolve_assembly,
                                             resolve_optic_chain)
from os_optics.assembly_plan.kernel.beam import cube_ports
from os_optics.assembly_plan.kernel.lens_seat import LensProfile
from os_optics.assembly_plan.kernel.models import OpticRequest
from os_optics.assembly_plan.kernel.resolve import mount_incompatibility
from os_optics.assembly_plan.mechanical import canonical_mechanical_bytes, seal_mechanical_document
from os_optics.assembly_plan.optics import mechanics_of

WARNING = "ROTATION_SEAT_PREVIEW_ASSUMPTION"
STOP = 3.75
NOMINAL = replace(ROTATION, seat_stop_x_mm=STOP, basis=(*ROTATION.basis, ("seat_stop_x_mm", "PREVIEW_ASSUMPTION")))


def request(product):
    return OpticRequest("A", product.optical_sku, "waveplate", (0., 0., 0.), BEAM_X, (), mechanics_of(product))


def test_rotation_stop_is_opt_in_and_only_holds_a_bare_plate():
    products = h.optical_catalog()
    posts = catalog().posts
    lens = request(products.get(LENS))
    assert mount_incompatibility(lens, NOMINAL, posts) == "ROTATION_SEAT_BARE_PLATE_REQUIRED"
    with pytest.raises(AssemblyResolutionRefusal) as exc:
        resolve_optic_chain(lens, catalog(mounts=(NOMINAL,)))
    assert exc.value.code == "NO_COMPATIBLE_MOUNT"
    for mount in (ROTATION, replace(NOMINAL, seat_stop_x_mm=None), replace(NOMINAL, mount_kind="FIXED"),
                  replace(NOMINAL, basis=(("seat_stop_x_mm", "CAD_DERIVED"),))):
        assert mount_incompatibility(lens, mount, posts) is None
    plate = request(products.get(h.HWP))
    assert mount_incompatibility(plate, NOMINAL, posts) is None
    for patch in (dict(category="MIRROR"), dict(curved=True), dict(transmissive=False), dict(thickness_mm=1.9)):
        changed = replace(plate, mechanics=replace(plate.mechanics, **patch))
        assert mount_incompatibility(changed, NOMINAL, posts) == "ROTATION_SEAT_BARE_PLATE_REQUIRED"
    for change in (dict(ports=cube_ports(25.4)), dict(lens_profile=LensProfile.flat(25.4, 2.0)), dict(optical_sku=LENS)):
        assert mount_incompatibility(replace(plate, **change), NOMINAL, posts) == "ROTATION_SEAT_BARE_PLATE_REQUIRED"
    for update in (dict(inner_radius_mm=1.), dict(base_mm=(.1, 0., 0.)), dict(radius_mm=13.), dict(length_mm=1.),
                   dict(axis="x"), dict(finish="METAL")):
        visual = (plate.mechanics.visual[0].model_copy(update=update),)
        changed = replace(plate, mechanics=replace(plate.mechanics, visual=visual))
        assert mount_incompatibility(changed, NOMINAL, posts) == "ROTATION_SEAT_BARE_PLATE_REQUIRED"


def test_flat_plate_forms_can_use_different_axial_datums():
    cat = h.optical_catalog()
    plates = [p for p in cat.products if p.form.value in {
        "PLATE_BEAMSPLITTER", "DICHROIC_MIRROR", "LINEAR_POLARIZER", "PLANE_WINDOW", "HALF_WAVE_PLATE"}]
    plates.append(cat.get(h.HWP).model_copy(update={"form": "BANDPASS_FILTER"}))
    requests = [request(p) for p in plates]
    assert {r.mechanics.category for r in requests} == {"FILTER", "WAVEPLATE", "POLARIZER", "WINDOW", "BEAMSPLITTER_PLATE"}
    for optic in requests:
        chain = resolve_optic_chain(optic, catalog(mounts=(NOMINAL,)))
        warning, = [c for c in chain.checks if c.kind == WARNING]
        assert warning.context["origin_x_mm"] + optic.mechanics.axial_max_mm == pytest.approx(STOP)


def test_housing_wedge_curvature_and_catalogue_envelope_are_not_flat_plate_evidence():
    cat = h.optical_catalog()
    product = cat.get(h.HWP)
    housed = h.optical_catalog(**{h.HWP: {"delivered_form": "HOUSED", "opensci_mounting": "NOT_AVAILABLE"}}).get(h.HWP)
    geometry, specs = product.design_geometry, product.specifications
    window = next(p for p in cat.products if p.form.value == "PLANE_WINDOW")
    inconsistent = window.simulation_models[0].model_copy(update={"edge_radius_mm": "13"})
    for other in (housed, product.model_copy(update={"form": "GLAN_TAYLOR_PRISM"}),
                  window.model_copy(update={"simulation_models": (inconsistent,)}),
                  product.model_copy(update={"simulation_models": ()}),
                  product.model_copy(update={"design_geometry": geometry.model_copy(update={"z_max_mm": "2.1"})}),
                  product.model_copy(update={"design_geometry": geometry.model_copy(update={"diameter_mm": "25.41"})}),
                  product.model_copy(update={"specifications": specs.model_copy(update={"wedge_angle_deg": specs.thickness_mm})}),
                  product.model_copy(update={"simulation_models": cat.get(LENS).simulation_models})):
        assert mount_incompatibility(request(other), NOMINAL, catalog().posts) == "ROTATION_SEAT_BARE_PLATE_REQUIRED"


def test_rotation_assumption_is_disclosed_by_both_solvers():
    plate = request(h.optical_catalog().get(h.HWP))
    source = catalog(mounts=(NOMINAL,))
    for result in (resolve_optic_chain(plate, source),
                   resolve_assembly(AssemblyResolutionRequestV2(optics=(plate,)), source)):
        issue, = [c for c in result.checks if c.kind == WARNING]
        assert issue.status == "NOT_RUN"
        assert any(a.endswith("mount.seat_stop_x_mm") for a in result.assumptions)
        assert issue.context["seat_stop_x_mm"] == STOP
        assert issue.context["origin_x_mm"] == STOP - plate.mechanics.axial_max_mm


def test_plan_rechecks_the_actual_stop_and_keeps_the_assumption_on_edit(tmp_path, monkeypatch):
    doc = mechanical.opensci_document()
    mount, = (m for m in doc["identities"] if m["opensci_sku"] == h.ROTATION_MOUNT)
    mount["seat_stop_x_mm"] = STOP
    mount["basis"]["seat_stop_x_mm"] = "PREVIEW_ASSUMPTION"
    path = tmp_path / "mechanical.json"
    path.write_bytes(canonical_mechanical_bytes(seal_mechanical_document(doc)))
    project = h.with_hwp(h.project("focus"), gap_mm=55.)
    plan = derive(tmp_path, project=project, mechanical=[str(path)])
    ctx = plan.context()
    chain, = [c for c in resolved_chains(plan.head, ctx) if c.optic.design_instance_id == "HWP"]
    assert chain.mount_view.identity == h.ROTATION_MOUNT
    assert chain.mount.item_id in plan.head.status.evidence.preview_assumption_items
    warning, = finding(plan.head, WARNING)
    assert warning.basis.value == "PREVIEW_ASSUMPTION" and warning.severity.value == "WARNING"
    assert not finding(plan.head, "INTERFACE_MISMATCH")
    poses = chain.poses()
    assert poses.optic.position[0] - poses.mount.position[0] == pytest.approx(STOP - 2)
    with monkeypatch.context() as patch:
        flipped = replace(poses.optic, rotation=(.5, .5, -.5, -.5))
        patch.setattr(chain, "poses", lambda: replace(poses, optic=flipped))
        error, = _seat_findings(chain, ctx)
        assert error.details["rule"] == "ROTATION_SEAT_ORIENTATION"
    chain.mount_view = replace(chain.mount_view, seat_stop_x_mm=STOP + .1)
    error, = _seat_findings(chain, ctx)
    assert error.details["rule"] == "ROTATION_SEAT_CONTACT"
    rotation, = [r for r in chain.optic.placement.ranges if r.kind.value == "MOUNT_AXIAL_ROTATION"]
    edited = plan.edit([dict(op="adjust", item_id=chain.optic.item_id, range_id=rotation.range_id, delta=30.)],
                       require_check=True).revision
    assert finding(edited, WARNING) and not finding(edited, "INTERFACE_MISMATCH")
    op = {"op": "set_hardware", "item_id": hardware(plan.head, "opt-1")["MOUNT"].item_id,
          "opensci_sku": h.ROTATION_MOUNT}
    with pytest.raises(ap.AssemblyPlanError) as exc:
        plan.edit([op], require_check=True)
    assert exc.value.code == AssemblyPlanErrorCode.PLAN_CHECK_REFUSED and plan.head.revision == edited.revision
    incompatible = plan.edit([op]).revision
    assert any(f.details["rule"] == "ROTATION_SEAT_BARE_PLATE_REQUIRED" and f.severity.value == "ERROR"
               for f in finding(incompatible, "INTERFACE_MISMATCH"))
