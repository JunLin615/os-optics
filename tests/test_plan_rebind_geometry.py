"""Rebinding an anchor must use the same optical geometry as a fresh derivation."""

import catalog3_products as optical
import derive_helpers as h
import local_helpers as local
import mechanical_fixture as mechanical
from kernel_fixture import BEAM_X
from plan_helpers import finding
from test_plan_cube_seat import add_mount as add_cube_seat
from test_plan_fork_clamp import catalog as fork_catalog
from test_plan_lens_seat import add_mount as add_lens_seat, packed

from os_optics import assembly_plan as ap
from os_optics.assembly_plan.detail import nothing_to_dimension
from os_optics.assembly_plan.mechanical import VisualPrimitiveV1, canonical_visual
from os_optics.assembly_plan.projection import project_plan
from os_optics.local import load_public_catalog


def _without_mounts():
    doc = fork_catalog()
    doc["identities"] = [i for i in doc["identities"] if i["kind"] != "MOUNT"]
    return doc


def _rebind(tmp_path, project, catalog, document):
    """Start without mounts, then bind the document containing the new seat."""
    path = tmp_path / "plan"
    initial = ap.derive_plan(project, out_dir=path, catalog=catalog, mechanical=[packed(_without_mounts())]).revision
    assert finding(initial, "MOUNT_NOT_FOUND")

    after = [packed(document)]
    direct = ap.derive_plan(project, catalog=catalog, mechanical=after).revision
    plan = ap.open_plan(path, catalog=catalog, mechanical=after)
    rebound = plan.edit([{"op": "rebind_catalogs"}]).revision
    assert rebound.item("opt-1").mounting.value == "ANCHOR"
    assert finding(rebound, "MOUNT_NOT_FOUND") == finding(direct, "MOUNT_NOT_FOUND")
    context = plan.context(rebound)
    preview = project_plan(rebound, context).package
    remedy = nothing_to_dimension(preview, rebound, context)
    assert bool(remedy.details["mountable"]) == (direct.item("opt-1").mounting.value == "CHAIN")
    return direct


def test_rebind_uses_the_lens_prescription_to_clear_a_mount_refusal(tmp_path):
    catalog = h.optical_catalog()
    doc = _without_mounts()
    add_lens_seat(doc, sku="OS-MECH-TEST-LENS-SEAT", size=25.4, trial=25.4, shoulder_bore=24., ring_bore=23.)
    direct = _rebind(tmp_path, h.project("focus", catalog), catalog, doc)
    assert direct.item("opt-1").mounting.value == "CHAIN"


def test_rebind_keeps_a_mount_refusal_when_a_lip_blocks_a_published_cube_port(tmp_path):
    product = optical.cube()
    product["commercial_readiness"] = "ORDERABLE"
    for port in product["frame"]["ports"]:
        port["point_mm"][1] = "2"
    catalog = load_public_catalog(optical.catalog3_document(product))
    cube = local.element("C", "splitter", optical.CUBE, quaternion=BEAM_X, catalog_version=optical.CATALOG_VERSION)
    project = local.project([local.source(position=(-40., 0., 0.)), cube],
                            [local.plane("T", (50., 0., 0.)), local.plane("R", (0., 50., 0.), local.ALONG_Y)])

    doc = _without_mounts()
    seat = add_cube_seat(doc, 12.7, 6.35, 12.72, 0., False)
    # The lip clears the nominal centre line but blocks the reflected port 2 mm above it.
    lip = mechanical._box((-1., 7., 14.), (1., 9., 15.))
    shapes = (VisualPrimitiveV1.model_validate(row) for row in [*seat["visual"], lip])
    seat["visual"] = [v.payload() for v in canonical_visual(shapes)]
    seat["envelope"]["max_mm"][2] = 15.
    seat["basis"]["visual"] = "CAD_DERIVED"
    direct = _rebind(tmp_path, project, catalog, doc)
    refusal, = finding(direct, "MOUNT_NOT_FOUND")
    assert any(row["reason"] == "CUBE_SEAT_PORT_BLOCKED" for row in refusal.details["near_misses"])
