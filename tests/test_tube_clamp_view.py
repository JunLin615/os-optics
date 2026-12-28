"""Board-space Viewer meshes for the closed and axially sectioned tube chain."""
from math import atan2, degrees
from types import SimpleNamespace

import numpy as np
import pytest

from os_optics.assembly_plan import glb
from os_optics.assembly_plan.kernel.catalog import KBoard, KClamp, KHolder, KLensTube, KPost, KTubeClamp, KernelCatalog
from os_optics.assembly_plan.kernel.lens_seat import LensProfile, LensSurface
from os_optics.viewer.model import camera_presets, view_document
from os_optics.viewer.tube_clamp import tube_clamp_scene


def _cylinder(z, length, radius, inner=0.):
    return glb.Primitive("CYLINDER", "BODY", axis="z", base_mm=(0., 0., z),
                         length_mm=length, radius_mm=radius, inner_radius_mm=inner)


@pytest.fixture
def catalog():
    tube = SimpleNamespace(
        opensci_sku="tube", length_mm=25.4, outer_diameter_mm=30.5, cad_bore_mm=26.3,
        ring_thickness_mm=2., ring_opening_mm=23., ring_starts_mm=(1.,), ring_thread="SM1",
        bore=SimpleNamespace(thread="SM1", gender="INTERNAL", pitch_mm=.635, nominal_length_mm=25.4,
                             front_depth_mm=None, rear_depth_mm=None),
    )
    clamp = SimpleNamespace(
        body_thickness_mm=12., centre_height_mm=25.4, overall_height_mm=47.5, overall_width_mm=44.2,
        outer_diameter_mm=44., clamp_inner_diameter_mm=30.5, mounting_lower_cylinder_span_cad_mm=4.,
        mounting_counterbore_diameter_cad_mm=8.2, mounting_clearance_diameter_cad_mm=5.,
        mounting_holes=(SimpleNamespace(kind="tapped", spec="M6-6H"), SimpleNamespace(kind="counterbore", spec="M4")),
    )
    fork = KClamp(identity="fork", fork=SimpleNamespace(thread="M6", body=SimpleNamespace(max_mm=(67.2, 16.5, 6.))),
                  visual=(glb.Primitive("BOX", "BODY", min_mm=(0., 12.8, 5.), max_mm=(16.5, 16.5, 6.)),))
    holder = KHolder(identity="holder", post_diameter_mm=12., height_mm=25., tube_diameter_mm=25.,
                     insertion_min_mm=11., insertion_max_mm=25., base=SimpleNamespace(),
                     visual=(_cylinder(0., 5., 16.), _cylinder(5., 20., 12.5, 6.)))
    return KernelCatalog(
        policy=None, mounts=(), posts=(KPost(identity="post", diameter_mm=12., length_mm=20., top_thread="M4"),),
        holders=(holder,), clamps=(fork,), lens_tubes=(KLensTube(identity="tube", tube=tube),),
        tube_clamps=(KTubeClamp(identity="clamp", clamp=clamp),),
        boards=(KBoard(identity="board", size_x_mm=150., size_y_mm=150., thickness_mm=12.,
                       pitch_mm=25., edge_offset_mm=12.5, thread="M6"),),
    )


def _plan(axis, flipped):
    shift = 17.600398408 if flipped else 12.7
    return SimpleNamespace(
        tube_sku="tube", clamp_sku="clamp", post_sku="post", holder_sku="holder", fork_sku="fork",
        board_sku="board", optical_sku="optic", tube_start_mm=tuple(np.array([100., 100., 55.4]) - shift * axis),
        clamp_center_mm=(100., 100., 55.4), post_top_mm=(100., 100., 30.), axis=tuple(axis),
        hole_xy_mm=(62.5, 87.5), yaw_deg=degrees(atan2(-12.5, -37.5)), a_mm=3., flipped=flipped,
        head_diameter_mm=6.8, head_height_mm=3.5, screw_length_mm=7.,
    )


def _points(part):
    return np.concatenate([mesh.positions for mesh in part.meshes])


@pytest.mark.parametrize(("axis", "flipped"), [(np.array([1., 0., 0.]), False),
                                                (np.array([-.6, .8, 0.]), True)])
def test_tube_clamp_view_full_and_section(catalog, axis, flipped):
    plan = _plan(axis, flipped)
    profile = LensProfile(25.4, LensSurface(0., 51.5), LensSurface(3.6, None), 22.86)
    full, section = [tube_clamp_scene(plan, catalog, profile, section=cut) for cut in (False, True)]
    assert full.identity["section"] is False and section.identity["section"] is True
    assert full.bounds_min == pytest.approx([0., 0., -12.])
    assert full.bounds_max == pytest.approx([150., 150., 77.5])
    assert full.focus_max[0] < full.bounds_max[0]
    pieces = {part.part_id: part for part in full.parts}
    cuts = {part.part_id: part for part in section.parts}
    assert pieces.keys() == cuts.keys() == {
        "optic", "tube", "minus", "plus", "clamp", "post", "clamp.screw", "holder", "fork", "fork.screw", "board",
    }
    relative = _points(pieces["tube"]) - plan.tube_start_mm
    assert [(relative @ axis).min(), (relative @ axis).max()] == pytest.approx([0., 25.4], abs=2e-6)
    axial_clamp = (_points(pieces["clamp"]) - plan.clamp_center_mm) @ axis
    assert [axial_clamp.min(), axial_clamp.max()] == pytest.approx([-6., 6.])
    assert [p[2] for p in pieces["clamp"].bounds] == pytest.approx([30., 77.5])
    assert [p[2] for p in pieces["post"].bounds] == pytest.approx([10., 30.])
    assert pieces["post"].facts["top_stud"] == "REMOVED"
    assert pieces["post"].facts["insertion_mm"] == 15.
    assert [p[2] for p in pieces["holder"].bounds] == pytest.approx([0., 25.])
    assert [p[2] for p in pieces["clamp.screw"].bounds] == pytest.approx([27., 37.5])
    assert pieces["clamp.screw"].facts["supply"] == "UNVERIFIED"
    assert pieces["plus"].part_class == "TRIAL_RING"
    assert pieces["optic"].facts["origin_board_mm"] == pytest.approx(
        np.asarray(plan.tube_start_mm) + (6.6 if flipped else 1.699601592) * axis)
    assert pieces["board"].facts["occupied_hole_xy_mm"] == [62.5, 87.5]
    assert np.mean(pieces["fork.screw"].bounds, axis=0)[:2] == pytest.approx(plan.hole_xy_mm)
    fork_arm_direction = np.array([-3., -1.]) / np.sqrt(10)
    fork_points = _points(pieces["fork"])[:, :2] - plan.post_top_mm[:2]
    assert (fork_points @ fork_arm_direction).max() == pytest.approx(16.5)
    transverse = np.cross([0., 0., 1.], axis)
    presets = camera_presets(section)
    assert presets["path_horizontal"]["view_direction"] == pytest.approx(-transverse)
    assert np.dot(presets["iso"]["view_direction"], transverse) < 0.
    for key in ("tube", "minus", "plus", "clamp", "post", "holder", "clamp.screw"):
        assert ((_points(cuts[key]) - plan.clamp_center_mm) @ transverse).min() >= -1e-7
        assert ((_points(pieces[key]) - plan.clamp_center_mm) @ transverse).min() < -1.
    for key in ("optic", "fork", "fork.screw", "board"):
        np.testing.assert_array_equal(_points(cuts[key]), _points(pieces[key]))
    for part in cuts.values():
        for mesh in part.meshes:
            assert np.isfinite(mesh.positions).all() and mesh.triangles.size
            assert 0 <= mesh.triangles.min() <= mesh.triangles.max() < len(mesh.positions)
    doc = view_document(section)
    assert any(note["code"] == "TRIAL_M4_FASTENER" for note in doc["notes"])


def test_missing_width_keeps_a_marked_interface(catalog):
    from dataclasses import replace

    jaw = catalog.tube_clamps[0]
    jaw.clamp.overall_width_mm = None
    ring = glb.Primitive("CYLINDER", "BODY", base_mm=(-6., 0., 25.4), axis="x", length_mm=12.,
                         radius_mm=22., inner_radius_mm=15.25)
    reduced = replace(catalog, tube_clamps=(replace(jaw, visual=(ring,)),))
    plan = _plan(np.array([1., 0., 0.]), False)
    profile = LensProfile(25.4, LensSurface(0., 51.5), LensSurface(3.6, None), 22.86)
    for section in (False, True):
        scene = tube_clamp_scene(plan, reduced, profile, section=section)
        part = next(p for p in scene.parts if p.part_id == "clamp")
        assert part.facts["geometry"] == "INTERFACE_ONLY"
        assert any(note["code"] == "CLAMP_ENVELOPE_UNKNOWN" for note in scene.notes)
