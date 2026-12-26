"""Geometry checks at the board-space Viewer boundary for both iris sizes."""

from dataclasses import replace
from math import atan2, degrees
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from os_optics.assembly_plan import glb
from os_optics.assembly_plan.kernel.catalog import KBoard, KClamp, KHolder, KIris, KPost, KernelCatalog
from os_optics.assembly_plan.kernel.iris import IrisPlacement
from os_optics.viewer.iris import iris_scene
from os_optics.viewer.model import camera_presets, view_document


def _cylinder(z, length, radius, inner=0.):
    return glb.Primitive("CYLINDER", "BODY", axis="z", base_mm=(0., 0., z),
                         length_mm=length, radius_mm=radius, inner_radius_mm=inner)


@pytest.fixture
def support():
    fork = KClamp(
        identity="fork", fork=SimpleNamespace(thread="M6", screw_seat_height_mm=4.5,
                                                  screw_head_height_mm=4., screw_head_diameter_mm=10., body=SimpleNamespace(max_mm=(60., 16.5, 6.))),
        visual=(glb.Primitive("BOX", "BODY", min_mm=(0., 12.8, 5.), max_mm=(55., 16.5, 6.)),),
    )
    return KernelCatalog(
        policy=None, mounts=(), clamps=(fork,),
        posts=(KPost(identity="post", diameter_mm=12., length_mm=75., top_thread="M4"),),
        holders=(KHolder(identity="holder", post_diameter_mm=12., height_mm=45., tube_diameter_mm=25.,
                         insertion_min_mm=18.516025404, insertion_max_mm=45., base=SimpleNamespace(),
                         visual=(_cylinder(0., 5., 16.), _cylinder(5., 40., 12.5, 6.))),),
        boards=(KBoard(identity="board", size_x_mm=300., size_y_mm=300., thickness_mm=12.,
                       pitch_mm=25., edge_offset_mm=12.5, thread="M6"),),
    )


def _points(part):
    return np.concatenate([mesh.positions for mesh in part.meshes])


def _shadow(part, origin, across):
    faces = []
    for mesh in part.meshes:
        relative = mesh.positions - origin
        plane = np.column_stack((relative @ across, relative[:, 2]))
        for face in mesh.triangles:
            triangle = Polygon(plane[face])
            if triangle.area > 1e-10:
                faces.append(triangle)
    return unary_union(faces)


@pytest.mark.parametrize(
    ("height", "diameter", "thickness", "core", "openings", "axis"),
    [
        (12.8, 24.4, 6., 10.4775, (1., 8., 12.), (1., 0., 0.)),
        (22.6, 44., 8., 18.51025, (1.5, 13., 25.), (-.6, .8, 0.)),
    ],
)
def test_iris_full_and_section(support, height, diameter, thickness, core, openings, axis):
    iris = SimpleNamespace(body_diameter_mm=diameter, body_thickness_mm=thickness,
                           core_radius_mm=core, centre_height_mm=height, axis_offset_mm=1.)
    catalog = replace(support, irises=(KIris(identity="iris", iris=iris),))
    origin = np.array([100., 100., 105.])
    top = 105. - height
    across = np.cross([0., 0., 1.], axis)
    p = IrisPlacement(
        iris_sku="iris", post_sku="post", holder_sku="holder", fork_sku="fork", board_sku="board",
        optic_mm=tuple(origin), axis=axis, post_top_mm=(100., 100., top),
        opening_diameter_mm=openings[1], insertion_mm=120. - top, insertion_range_mm=(18.516025404, 45.),
        hole=(5, 4), hole_xy_mm=(137.5, 112.5), yaw_deg=degrees(atan2(12.5, 37.5)),
        stud_length_mm=6., stud_projection_mm=2., post_engagement_mm=4.,
        core_clearance_mm=height - core - 2., contact_uncertainties=("THREAD_ENGAGEMENT",),
    )
    full, cut = [iris_scene(p, catalog, section=section) for section in (False, True)]
    pieces = {part.part_id: part for part in full.parts}
    sections = {part.part_id: part for part in cut.parts}
    assert pieces.keys() == sections.keys() == {"iris", "iris.stud", "post", "holder", "fork", "fork.screw", "board"}
    assert full.identity["section"] is False and cut.identity["section"] is True
    assert camera_presets(cut)["path_horizontal"]["view_direction"] == pytest.approx(-across)
    axial = (_points(pieces["iris"]) - origin) @ axis
    assert (axial.min(), axial.max()) == pytest.approx((-thickness / 2, thickness / 2))
    assert [point[2] for point in pieces["iris"].bounds] == pytest.approx([top, 104. + diameter / 2])
    assert [point[2] for point in pieces["post"].bounds] == pytest.approx([top - 75., top])
    assert [point[2] for point in pieces["iris.stud"].bounds] == pytest.approx([top - 4., top + 2.])
    assert [point[2] for point in pieces["holder"].bounds] == pytest.approx([0., 45.])
    assert np.mean(pieces["fork.screw"].bounds, axis=0)[:2] == pytest.approx(p.hole_xy_mm)
    assert pieces["fork.screw"].facts["head"] == "CATALOG"
    assert pieces["fork.screw"].bounds[1][2] == pytest.approx(8.5)
    assert full.bounds_min == pytest.approx([0., 0., -12.])
    assert full.bounds_max == pytest.approx([300., 300., 104. + diameter / 2])
    for key in ("iris", "iris.stud", "post", "holder"):
        assert ((_points(sections[key]) - origin) @ across).min() >= -1e-7
        assert ((_points(pieces[key]) - origin) @ across).min() < -1.
    for key in ("fork", "fork.screw", "board"):
        np.testing.assert_array_equal(_points(sections[key]), _points(pieces[key]))

    for scene in (full, cut):
        for part in scene.parts:
            for mesh in part.meshes:
                assert np.isfinite(mesh.positions).all() and mesh.triangles.size
                assert 0 <= mesh.triangles.min() <= mesh.triangles.max() < len(mesh.positions)
    assert any(note["code"] == "TRIAL_M4_STUD" for note in view_document(cut)["notes"])

    for opening in openings:
        adjusted = p.model_copy(update={"opening_diameter_mm": opening})
        for section in (False, True):
            updated = iris_scene(adjusted, catalog, section=section)
            parts = {part.part_id: part for part in updated.parts}
            # Project the actual triangles of the entire assembly onto the
            # optical plane. Even at maximum aperture the circle is unobstructed.
            shadow = unary_union([_shadow(part, origin, across) for part in parts.values()])
            assert shadow.distance(Point(0., 0.)) == pytest.approx(opening / 2, abs=1e-7)
            if not section:
                for key in pieces.keys() - {"iris"}:
                    np.testing.assert_array_equal(_points(parts[key]), _points(pieces[key]))
