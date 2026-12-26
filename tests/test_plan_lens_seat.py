"""Local previews of fixed lens seats use the two annular contacts."""

from dataclasses import replace

import pytest

import mechanical_fixture as mechanical
from kernel_fixture import BEAM_X
from os_optics.assembly_plan.kernel import AssemblyResolutionRequestV2, KernelCatalog, resolve_assembly, resolve_optic_chain
from os_optics.assembly_plan.kernel.lens_seat import WARNING_CODE, LensProfile, lens_profile_of, lens_seat_details
from os_optics.assembly_plan.kernel.models import OpticRequest
from os_optics.assembly_plan.kernel.resolve import Incidence, mount_incompatibility
from os_optics.assembly_plan.mechanical import MechanicalSources, canonical_mechanical_bytes, seal_mechanical_document
from os_optics.assembly_plan.optics import mechanics_of
from test_plan_fork_clamp import catalog as fork_catalog

SKU = "OS-OPT-LENS-PCX-D30-F40-T9-R20P6-NBK7-AR400-700-W587P6"
MOUNT = "OS-MECH-TEST-LENS-SEAT"
PRODUCT = {
    "optical_sku": SKU, "category": "LENS", "form": "PLANO_CONVEX_LENS",
    "design_geometry": {"kind": "CYLINDER", "diameter_mm": "30", "z_min_mm": "0", "z_max_mm": "9"},
    "simulation_models": [{
        "model_kind": "SURFACE_SEQUENCE", "edge_radius_mm": "15", "surfaces": [
            {"vertex_z_mm": "0", "radius_mm": "20.6", "clear_radius_mm": "13.5", "traced": "TRANSMITTED"},
            {"vertex_z_mm": "9", "clear_radius_mm": "13.5", "traced": "TRANSMITTED"},
        ],
    }],
}


def add_mount(doc, *, sku=MOUNT, size=30., trial=30., span=9., ring=2., shoulder_bore=28., ring_bore=26.5,
              height=25., depth=10., thread="M4", flat_only=False):
    bounds = ((-depth / 2, -trial / 2 - 2, 0.), (depth / 2, trial / 2 + 2, height + trial / 2 + 2))
    item = mechanical._mount(
        sku, "FIXED", "Fixed lens seat", "固定透镜座", [mechanical._box(*bounds)], bounds,
        {"shape": "ROUND", "size_mm": size, "size_tolerance_mm": 0., "transmissive": True,
         "clear_aperture_mm": min(shoulder_bore, ring_bore)}, {}, centre=height,
    )
    item["post_thread"] = thread
    item["basis"]["lens_seat"] = "PREVIEW_ASSUMPTION"
    item["lens_seat"] = dict(trial_diameter_mm=trial, span_mm=span, ring_thickness_mm=ring,
                             shoulder_bore_mm=shoulder_bore, ring_bore_mm=ring_bore, shoulder_x_mm=span - depth / 2,
                             flat_only=flat_only, unshimmed_only=flat_only)
    doc["identities"].append(item)
    doc["identities"].sort(key=lambda row: row["opensci_sku"])
    return item


def packed(doc):
    return canonical_mechanical_bytes(seal_mechanical_document(doc))


def request():
    from types import SimpleNamespace

    product = SimpleNamespace(optical_sku=SKU, form=PRODUCT["form"],
                              design_geometry=SimpleNamespace(**PRODUCT["design_geometry"]))
    return OpticRequest("L", SKU, "lens", (0., 0., 0.), BEAM_X, (), mechanics_of(product),
                        lens_profile=lens_profile_of(PRODUCT))


def test_47_real_prescription_and_refusals():
    doc = fork_catalog()
    add_mount(doc)
    catalog = KernelCatalog.from_sources(MechanicalSources.of(packed(doc)))
    optic = request()
    chain = resolve_optic_chain(optic, catalog, beam_height_mm=55.)
    assert chain.mount.identity == MOUNT
    assembly = resolve_assembly(AssemblyResolutionRequestV2(optics=(optic,)), catalog)
    for result in (chain, assembly):
        warning, = [check for check in result.checks if check.kind == WARNING_CODE]
        assert warning.status == "NOT_RUN"
        assert warning.context["required_mm"] == pytest.approx(4.173, abs=.001)
        assert warning.context["remaining_mm"] == pytest.approx(2.827, abs=.001)
        assert warning.context["origin_x_mm"] == -5.
        assert warning.context["locking"] == warning.context["entrance"] == "NOT_RUN"
    mount = chain.mount
    assert mount_incompatibility(replace(optic, lens_profile=None), mount, catalog.posts) == "LENS_SEAT_PROFILE_REQUIRED"
    assert mount_incompatibility(replace(optic, lens_profile=LensProfile.flat(30., 7.1)), mount, catalog.posts) == "OPTIC_TOO_THICK"
    assert mount_incompatibility(replace(optic, lens_profile=LensProfile.flat(30., 7.)), mount, catalog.posts) is None
    assert mount_incompatibility(optic, mount, catalog.posts, incidence=Incidence(1., 14.),
                                 policy=catalog.policy) == "BEAM_CLIPPED_AT_INCIDENCE"
    reason, flipped = lens_seat_details(mount.lens_seat, optic.mechanics, optic.lens_profile, flipped=True)
    assert reason is None
    assert flipped["origin_x_mm"] != -5.


def test_47_project_derive_reopen_preview_and_flip(tmp_path):
    import local_helpers as local
    from kernel_fixture import look
    from os_optics import assembly_plan as ap
    from os_optics.local import load_public_catalog
    from os_optics.viewer.assembly import part_check_status

    document = local.catalog_document()
    product = next(p for p in document["products"] if p["optical_sku"] == local.PCX_F100)
    product["design_geometry"].update(diameter_mm="30", z_max_mm="9")
    product["specifications"]["outer_diameter_mm"]["value"] = "30"
    product["specifications"]["thickness_mm"]["value"] = "9"
    product["specifications"]["clear_aperture_diameter_mm"]["value"] = "27"
    model = product["simulation_models"][0]
    model["edge_radius_mm"] = "15"
    model["surfaces"][0].update(radius_mm="20.6", clear_radius_mm="13.5")
    model["surfaces"][1].update(vertex_z_mm="9", clear_radius_mm="13.5")
    cat = load_public_catalog(document)
    assert lens_profile_of(cat.get(local.PCX_F100)) == lens_profile_of(PRODUCT)
    doc = fork_catalog()
    add_mount(doc)
    tight = f"{MOUNT}-THICK-RING"
    add_mount(doc, sku=tight, ring=5.)
    path = tmp_path / "mechanical.json"
    path.write_bytes(packed(doc))
    component = local.element("L", "lens", local.PCX_F100)
    project = local.project([local.source(position=(-40., 0., 0.)), component], [local.plane("T", (50., 0., 0.))])
    ap.derive_plan(project, out_dir=tmp_path / "plan", catalog=cat, mechanical=[str(path)], options={"beam_height_mm": 55.})
    plan = ap.open_plan(tmp_path / "plan", catalog=cat, mechanical=[str(path)])
    warning, = [f for f in plan.head.findings if f.code.value == WARNING_CODE]
    assert warning.severity.value == "WARNING"
    assert warning.details["origin_x_mm"] == -5.
    checked = ap.check_plan(plan)
    assert checked.findings == plan.head.findings
    assert not any(f.severity.value == "ERROR" for f in checked.findings)
    assert not any(i.code.value.startswith("BEAM_AXIS_") for i in checked.validation.issues)
    package = ap.plan_preview(plan)
    mount = next(p for p in package.scene.parts if p.identity.opensci_sku == MOUNT)
    lens = next(p for p in package.scene.parts if p.identity.opensci_sku == local.PCX_F100)
    assert mount.geometry.triangle_count > 384
    assert lens.geometry.triangle_count > 128
    status = part_check_status(package, findings=checked.findings)
    assert status[mount.part_ref]["check_status"] == "WARNING"
    assert status[lens.part_ref]["check_status"] == "WARNING"
    assert not any(m.b_in_a.position_mm != (0., 0., 0.) for m in package.scene.mates if m.part_a_ref == lens.part_ref)
    swapped = plan.edit([{"op": "set_hardware", "item_id": mount.part_ref, "opensci_sku": tight}]).revision
    assert any(f.code.value == "INTERFACE_MISMATCH" and f.details["rule"] == "OPTIC_TOO_THICK"
               for f in swapped.findings)
    restored = plan.edit([{"op": "set_hardware", "item_id": mount.part_ref, "opensci_sku": MOUNT}]).revision
    assert warning in restored.findings
    flip = plan.edit([{"op": "move_optic", "item_id": lens.part_ref, "delta_design_mm": [0., 0., 0.],
                       "quaternion_wxyz": look((-1., 0., 0.), (0., 0., 1.))}]).revision
    reversed_warning, = [f for f in flip.findings if f.code.value == WARNING_CODE]
    assert reversed_warning.details["flipped"] is True
    assert reversed_warning.details["origin_x_mm"] != -5.
    assert ap.check_plan(plan).findings == flip.findings
    rederived = plan.edit([{"op": "rederive_chain", "item_id": lens.part_ref, "keep": [mount.part_ref]}]).revision
    reopened = ap.open_plan(tmp_path / "plan", catalog=cat, mechanical=[str(path)])
    warning, = [f for f in ap.check_plan(reopened).findings if f.code.value == WARNING_CODE]
    assert warning.details == reversed_warning.details
    assert warning.details["required_mm"] == pytest.approx(3.511585, abs=1e-6)
    assert rederived.item(mount.part_ref).placement.pose_in_lab == flip.item(mount.part_ref).placement.pose_in_lab
    assert rederived.item(lens.part_ref).placement.pose_in_lab == flip.item(lens.part_ref).placement.pose_in_lab


@pytest.mark.parametrize("todo,diameter,trial,depth,span,ring,shoulder,bore,height,thread", [
    (38, 5., 5., 5., 4.5, 1.75, 4., 3.8, 10., "M3"),
    (39, 6., 6., 5., 4.5, 1.75, 5., 4.8, 10., "M3"),
    (40, 7., 7., 5., 4.5, 1.75, 6., 5.8, 10., "M3"),
    (41, 8., 8., 5., 4.5, 1.75, 7., 6.8, 10., "M3"),
    (42, 9., 9., 5., 4.5, 1.75, 8., 7.8, 12.5, "M3"),
    (43, 10., 10., 5., 4.5, 1.75, 9., 8.8, 12.5, "M3"),
    (44, 12.7, 12.7, 7.5, 7., 2., 11.5, 11., 15., "M4"),
    (45, 20., 19.8, 10., 9., 2., 18., 19., 20., "M4"),
    (46, 25.4, 25.4, 10., 9., 2., 23.3, 22., 25., "M4"),
    (47, 30., 30., 10., 9., 2., 28., 26.5, 25., "M4"),
    (48, 38.1, 38.1, 12., 11., 2.5, 35., 36., 30., "M4"),
    (49, 50.8, 50.8, 12., 11., 2.5, 47.7, 47.5, 35., "M4"),
    (50, 76.2, 76.2, 15., 14., 2.5, 72., 73., 50., "M4"),
    (91, 101.6, 101.6, 20., 19., 4., 97.5, 97., 65., "M4"),
])
def test_reviewed_flat_trial_limits(todo, diameter, trial, depth, span, ring, shoulder, bore, height, thread):
    from os_optics.assembly_plan.kernel.lens_seat import flat_lens_fit

    doc = fork_catalog()
    add_mount(doc, size=diameter, trial=trial, depth=depth, span=span, ring=ring, shoulder_bore=shoulder, ring_bore=bore,
              height=height, thread=thread, flat_only=todo == 45)
    catalog = KernelCatalog.from_sources(MechanicalSources.of(packed(doc)))
    mount = catalog.member(MOUNT)
    seat = mount.lens_seat
    limit = span - ring
    reason, fit = flat_lens_fit(seat, trial, limit)
    assert reason is None
    assert fit["remaining_mm"] == 0.
    assert fit["ring_outer_x_mm"] == fit["entrance_x_mm"] == -depth / 2
    assert flat_lens_fit(seat, trial, limit + .1)[0] == "OPTIC_TOO_THICK"
    if todo == 45:
        assert flat_lens_fit(seat, diameter, limit)[0] == "SIZE_MISMATCH"
        assert flat_lens_fit(seat, trial, limit - 1., washer_mm=1.)[0] == "LENS_SEAT_UNSHIMMED_ONLY"
        assert lens_seat_details(seat, request().mechanics, request().lens_profile)[0] == "LENS_SEAT_FLAT_TRIAL_ONLY"
    elif todo == 48:
        assert flat_lens_fit(seat, trial, 6.5)[1]["remaining_mm"] == 2.
    elif todo == 91:
        assert flat_lens_fit(seat, trial, 14., washer_mm=1.)[1]["remaining_mm"] == 0.
    elif thread == "M3":
        candidate = request()
        candidate = replace(candidate, mechanics=replace(candidate.mechanics, size_mm=trial),
                            lens_profile=LensProfile.flat(trial, 1.))
        m4_posts = tuple(post for post in catalog.posts if post.top_thread == "M4")
        assert m4_posts and mount_incompatibility(candidate, mount, m4_posts) == "NO_POST_FOR_INTERFACE"


def test_lens_seat_catalog_constraints_and_unsupported_profile():
    from copy import deepcopy
    from os_optics.assembly_plan.mechanical import MechanicalCatalogError, MechanicalSourceKind, load_mechanical_document

    doc = fork_catalog()
    add_mount(doc)
    with pytest.raises(MechanicalCatalogError, match="explicit local"):
        load_mechanical_document(packed(doc), source=MechanicalSourceKind.STORE)
    for invalid in (
        {"ring_thickness_mm": 9.}, {"ring_bore_mm": 30.}, {"shoulder_x_mm": 6.},
        {"flat_only": 1}, {"flat_only": True}, {"unshimmed_only": 1}, {"trial_diameter_mm": "30"},
    ):
        with pytest.raises(MechanicalCatalogError):
            malformed = deepcopy(doc)
            next(m for m in malformed["identities"] if m["opensci_sku"] == MOUNT)["lens_seat"].update(invalid)
            MechanicalSources.of(packed(malformed))
    doc = mechanical.opensci_document()
    add_mount(doc)
    with pytest.raises(MechanicalCatalogError) as old_schema:
        MechanicalSources.of(packed(doc))
    assert "lens_seat requires mechanical schema 1.1" in str(old_schema.value.problems)
    for fields in ({"radius_mm": "14"}, {"aspheric_coefficients": ["0.01"]}, {"radius_mm": "NaN"}):
        unsupported = deepcopy(PRODUCT)
        unsupported["simulation_models"][0]["surfaces"][0].update(fields)
        assert lens_profile_of(unsupported) is None


def test_achromat_must_rank_against_its_kept_reversed_mount():
    from copy import deepcopy
    from kernel_fixture import look
    from os_optics.assembly_plan.chain import place_single_chain
    from os_optics.assembly_plan.kernel import ChainPins
    from os_optics.assembly_plan.kernel.geometry import Pose, rotate

    product = deepcopy(PRODUCT)
    faces = product["simulation_models"][0]["surfaces"]
    faces[0]["radius_mm"] = "34.04"
    faces[1].update(radius_mm="-29.38", vertex_z_mm="8.5")
    faces.append({**faces[1], "radius_mm": "-161.5", "vertex_z_mm": "10.5"})
    profile = lens_profile_of(product)
    doc = fork_catalog()
    add_mount(doc)
    catalog = KernelCatalog.from_sources(MechanicalSources.of(packed(doc)))
    mount = catalog.member(MOUNT)
    optic = request()
    mechanics = replace(optic.mechanics, thickness_mm=10.5, axial_max_mm=10.5)
    optic = replace(optic, mechanics=mechanics, lens_profile=profile)
    reason, forward = lens_seat_details(mount.lens_seat, mechanics, profile)
    assert reason == "OPTIC_TOO_THICK"
    assert forward["required_mm"] == pytest.approx(7.207413, abs=1e-6)

    pose = Pose((100., 50., 55.), look((-1., 0., 0.), (0., 0., 1.)))
    pins = ChainPins(mount=MOUNT)
    forward = place_single_chain(optic, pose, catalog, catalog.boards[0], pins=pins)
    assert not forward.resolved
    reverse = place_single_chain(optic, pose, catalog, catalog.boards[0], pins=pins, reversed_mount_axis=(1., 0., 0.))
    assert reverse.resolved
    assert reverse.mount.identity == MOUNT
    assert rotate(reverse.poses.mount.rotation, (1., 0., 0.)) == (1., 0., 0.)
    chain = resolve_optic_chain(replace(optic, pins=pins), catalog, beam_height_mm=55., lens_flipped=True)
    warning, = [c for c in chain.checks if c.kind == WARNING_CODE]
    assert warning.context["required_mm"] == pytest.approx(6.943300, abs=1e-6)
    assert reverse.poses.mount.position[0] == pytest.approx(pose.position[0] - warning.context["origin_x_mm"], abs=1e-6)
