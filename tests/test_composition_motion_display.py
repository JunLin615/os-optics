"""A replayed assembly must retain its solved bodies, datums and substitutions in the detailed view."""

from math import sqrt
from types import SimpleNamespace

import numpy as np
import pytest

from os_optics.viewer.composition_display import static_part
from os_optics.viewer.model import ViewMesh


class Bodies:
    def __init__(self, *keys):
        self.keys = keys
        self.mesh = ViewMesh(np.array([[2., 0., 0.], [3., 0., 0.], [2., 1., 0.]]), np.array([[0, 1, 2]]),
                             (.3, .4, .5), 1., "body", normals=np.tile([1., 0., 0.], (3, 1)))

    def select_bodies(self, sku, chain, *, assembly_sha256):
        assert sku == "SKU" and chain == self.keys and assembly_sha256 == "a" * 64
        return {k: ((self.mesh,), dict(display_source="GLB", display_body_key=k, display_fidelity="F2_VENDOR_VISUAL",
                                       display_sha256=f"file-{k}")) for k in chain}, {}


def _pose(x=0., y=0., z=0., *, rotated=False):
    q = sqrt(.5)
    return dict(position_mm=[x, y, z], quaternion_wxyz=[q, 0., 0., q] if rotated else [1., 0., 0., 0.])


def _place(role, data, assets, pose, group, **row):
    planner = SimpleNamespace(identities={"SKU": data}, sources=SimpleNamespace(identity=lambda sku: None),
                              pins={"library_sha256": "a" * 64})
    placement = dict(id="instance", sku="SKU", role=role, pose=pose, **row)
    return static_part(planner, assets, placement, group, "board")


def test_moving_layers_use_cumulative_lab_offsets_once():
    assets = Bodies("base", "X", "Z")
    offsets = {"X": [0., 5., 0.], "Z": [0., 5., -1.], "base": [0., 0., 0.]}
    identity = dict(kind="TRANSLATION_STAGE", axis_keys=["X", "Z"])
    mount = _pose(100., 50., 20., rotated=True)
    part, _ = _place("TRANSLATION_STAGE", identity, assets, mount, {}, axis_offsets_mm=offsets)
    assert part.part_class == "STAGE"
    assert list(part.facts["display_bodies"]) == list(assets.keys)
    for mesh, key in zip(part.meshes, assets.keys, strict=True):
        np.testing.assert_allclose(mesh.positions[0], np.array([100., 52., 20.]) + offsets[key])
        np.testing.assert_allclose(mesh.normals[0], [0., 1., 0.], atol=1e-12)
        assert part.facts["display_bodies"][key]["display_sha256"] == f"file-{key}"
    del offsets["Z"]
    missing, why = _place("TRANSLATION_STAGE", identity, assets, mount, {}, axis_offsets_mm=offsets)
    assert missing is None and why["display_fallback"]


def test_moving_mirror_uses_solved_pose_even_with_assumed_support():
    assets = Bodies("base", "carrier")
    base = _pose(100., 20., 30.)
    carrier = _pose(99., 20., 31., rotated=True)
    group = dict(body_poses=dict(base=base, carrier=carrier))
    part, _ = _place("MOUNT", dict(kind="MOUNT", gimbal={}), assets, base, group, placement_basis="ASSUMED_REFERENCE")
    assert part.facts["placement_basis"] == "ASSUMED_REFERENCE"
    np.testing.assert_allclose(part.meshes[1].positions[0], [99., 22., 31.])
    assert part.facts["display_bodies"]["carrier"]["position_mm"] == carrier["position_mm"]


def test_jaw_rotation_is_local_to_evidence_pivot_before_base_pose():
    keys = ("jaw_1", "jaw_2", "jaw_3")
    assets = Bodies("base", *keys)
    identity = dict(kind="MOUNT", self_centering=dict(jaws=[dict(body_key=k, pivot_mm=[0., 0., 1.]) for k in keys]))
    group = dict(fit=dict(jaw_angles_deg=dict.fromkeys(keys, 90.)))
    pose = _pose(100., 50., 20., rotated=True)
    part, _ = _place("MOUNT", identity, assets, pose, group)
    assert len(part.meshes) == 4
    for mesh in part.meshes[1:]:
        np.testing.assert_allclose(mesh.positions[0], [99., 52., 21.])
    assert assets.mesh.positions[0].tolist() == [2., 0., 0.]
    del group["fit"]["jaw_angles_deg"]["jaw_2"]
    missing, why = _place("MOUNT", identity, assets, pose, group)
    assert missing is None and why["display_fallback"]


def _mesh(points):
    return ViewMesh(np.array(points, dtype=float), np.array([[0, 1, 2]]), (.2, .3, .4), 1., "body")


def _ring(x, width, inner, outer, z=0.):
    return _mesh([(x, inner, z), (x, -inner, z), (x + width, 0., z + outer), (x + width, 0., z - outer)])


def test_plan_rotator_translates_only_unique_front_retainer_and_preserves_package(tmp_path):
    from hashlib import sha256

    import derive_helpers as h
    import mechanical_fixture as mechanical
    from plan_helpers import derive
    from test_plan_lens_seat import packed
    from test_viewer_display_geometry import Assets, _binding, _entry

    from os_optics._vendor.shared_contracts.assembly_preview import AppearanceV1
    from os_optics._vendor.shared_contracts.display_geometry import DISPLAY_GLB_GENERATOR
    from os_optics.assembly_plan.glb import Primitive, part_glb_bytes, tessellate
    from os_optics.assembly_plan.projection import project_plan
    from os_optics.viewer import plan_view_scene
    from os_optics.viewer.model import quat_matrix

    doc = mechanical.opensci_document()
    sku = h.ROTATION_MOUNT
    mount = next(m for m in doc["identities"] if m["opensci_sku"] == sku)
    mount["seat_stop_x_mm"] = 3.75
    mount["basis"]["seat_stop_x_mm"] = "PREVIEW_ASSUMPTION"
    path = tmp_path / "mechanical.json"
    path.write_bytes(packed(doc))
    plan = derive(tmp_path, project=h.with_hwp(h.project("focus"), gap_mm=55.), mechanical=[str(path)])
    revision, context = plan.head, plan.context()
    initial = project_plan(revision, context)
    assert any(f["plate_front_x_mm"] == 1.75 for f in initial.seat_fits.values())
    body = Primitive("CYLINDER", "METAL", axis="x", base_mm=(-5., 0., 20.), length_mm=10., radius_mm=18., inner_radius_mm=13.)
    ring = Primitive("CYLINDER", "DARK", axis="x", base_mm=(-4., 0., 20.), length_mm=2., radius_mm=13., inner_radius_mm=11.)

    def preview(*primitives):
        shape = tessellate(primitives)
        appearance = AppearanceV1(base_color_rgb=(.2, .3, .4), finish="METAL")
        raw = part_glb_bytes("display", shape, appearance, generator=DISPLAY_GLB_GENERATOR)
        digest = sha256(raw).hexdigest()
        ref = dict(opensci_sku=sku, lod=0, sha256=digest, size_bytes=len(raw), fidelity="F2_VENDOR_VISUAL",
                   cacheable=True, bounds_min_mm=shape.bounds_min_mm, bounds_max_mm=shape.bounds_max_mm,
                   triangle_count=shape.triangle_count, deviation_mm=0.)
        assets = Assets(_binding(revision), [_entry(sku, ref)], {digest: raw})
        scene = plan_view_scene(revision, context, display=assets)
        return next(p for p in scene.parts if p.sku == sku)

    part = preview(body, ring)
    assert part.facts["display_source"] == "GLB"
    assert part.facts["display_ring_shift_mm"] == pytest.approx(3.75)
    inverse = quat_matrix(part.facts["quaternion_wxyz"])
    local = [(m.positions - part.facts["position_mm"]) @ inverse for m in part.meshes]
    assert sorted(m[:, 0].max() for m in local) == pytest.approx([1.75, 5.])
    fallback = preview(body)
    assert fallback.facts["display_source"] == "package"
    assert "retaining ring" in fallback.facts["display_fallback"]
    assert project_plan(revision, context).package.files == initial.package.files


def test_two_ended_replacement_stud_and_removed_tip():
    from os_optics.viewer.composition_display import _fit_hardware

    post = dict(length_mm=20., top_stud_removable=True, top_thread="M4")
    tip = _mesh([(0., -2., 18.), (0., 2., 18.), (0., 2., 25.)])
    body = _mesh([(0., 0., 0.), (6., 0., 20.), (0., 6., 20.)])
    removal = {"purpose": "ORIGINAL_STUD"}
    replacement = dict(purpose="REPLACEMENT_STUD", length_mm=10., post_insert_mm=6., mount_insert_mm=4.,
                       post_thread="M4", mount_thread="M3")
    row = dict(role="POST")
    stripped, facts = _fit_hardware((tip, body), row, post, {}, [removal])
    assert stripped == (body,) and facts["display_stud"] == "removed"
    changed, facts = _fit_hardware((tip, body), row, post, {}, [removal, replacement])
    assert facts["display_stud"] == "preview_estimate"
    xyz = changed[1].positions
    assert (xyz[:, 2].min(), xyz[:, 2].max()) == (14., 24.)
    assert xyz[xyz[:, 2] == 24., 0].max() == 1.5
    replacement["length_mm"] = 7.
    assert not _fit_hardware((tip, body), row, post, {}, [removal, replacement])[0]


def test_tube_uses_solved_intervals_and_turns_the_assumed_second_retainer_outward():
    from os_optics.viewer.display_fittings import fit_tube

    body = _ring(0., 25., 13., 15.)
    ring = _ring(1., 2., 11.5, 13.)
    identity = dict(ring_starts_mm=[1.], ring_opening_mm=23., ring_thickness_mm=2.)
    fit = dict(ring_intervals_mm=[[1., 3.], [6., 8.]], assumed_added_ring_count=1)
    meshes, changes = fit_tube((body, ring), identity, fit)
    assert changes["display_added_rings"] == 1
    np.testing.assert_allclose(meshes[2].positions[0], [8., -11.5, 0.])
    np.testing.assert_allclose(meshes[1].positions, ring.positions)
    fit["assumed_added_ring_count"] = 0
    assert not fit_tube((body, ring), identity, fit)[0]


@pytest.mark.parametrize("has_reference_blades", [True, False])
def test_aperture_is_drawn_at_the_solved_opening_with_or_without_source_blades(has_reference_blades):
    from os_optics.viewer.display_fittings import fit_iris

    outer = _ring(-3., 6., 7., 12., 13.)
    blades = _ring(-1., 2., 2., 8., 13.)
    identity = dict(centre_height_mm=13., aperture_range_mm=[1., 12.], core_radius_mm=10.)
    meshes, changes = fit_iris((outer, blades) if has_reference_blades else (outer,), identity, 8.)
    assert changes["display_opening_mm"] == 8. and len(meshes) == 2
    x, y, z = meshes[1].positions.T
    assert np.hypot(y, z - 13.).min() == pytest.approx(4., abs=.002)
    assert x.min() < 0 < x.max() and meshes[0] is outer
    assert not fit_iris((outer, blades, blades), identity, 8.)[0]


def test_contact_drives_clamp_tip_and_knob_but_not_bushing():
    from os_optics.viewer.display_fittings import fit_laser

    pose = _pose(100., 70., 20., rotated=True)
    identity = dict(ring_bore_diameter_mm=60., knob_radius_mm=6., tip_plane_radius_mm=8., contact_points_per_ring=1)
    placement = dict(ring_centres_mm=[[100., 75., 80.]], contacts_mm=[[80., 75., 80.]], tip_retraction_mm=[12.])

    def item(r):
        return _mesh([(5., r, 60.), (6., r + 1., 60.), (5., r + 1., 61.)])

    tip, sleeve, knob = item(8.), item(30.), item(46.)
    meshes, facts = fit_laser((tip, sleeve, knob), pose, identity, placement)
    assert facts["display_tip_retraction_mm"] == [12.]
    np.testing.assert_allclose(meshes[0].positions[0], [5., 20., 60.])
    np.testing.assert_allclose(meshes[2].positions[0], [5., 58., 60.])
    assert meshes[1] is sleeve and not fit_laser((sleeve, knob), pose, identity, placement)[0]
