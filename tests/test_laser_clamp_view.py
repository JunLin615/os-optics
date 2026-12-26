"""Check the solved-placement contract at the native Viewer boundary."""
import numpy as np
import pytest

from test_mechanical_laser_clamp import SKU, row  # noqa: F401 (pytest fixture)

from os_optics.assembly_plan.kernel.catalog import KBoard, KLaserClamp, KernelCatalog
from os_optics.assembly_plan.mechanical import LaserClampIdentityV1
from os_optics.viewer.laser_clamp import laser_clamp_scene
from os_optics.viewer.model import camera_presets, view_document
from os_optics.viewer.page import standalone_html


@pytest.fixture
def catalog(row):
    clamp = LaserClampIdentityV1.model_validate(row)
    board = KBoard(identity="board", size_x_mm=450., size_y_mm=300., thickness_mm=12.,
                   pitch_mm=25., edge_offset_mm=12.5, thread="M6")
    return KernelCatalog(policy=None, mounts=(), clamps=(), posts=(), holders=(), boards=(board,),
                         laser_clamps=(KLaserClamp(identity=SKU, laser_clamp=clamp),))


def _placement(catalog, axis, diameters, depth):
    clamp = catalog.member(SKU).laser_clamp
    axis = np.asarray(axis)
    up = np.array([0., 0., 1.])
    across = np.cross(up, axis)
    base = np.array([203., 137.5, 25.]) if axis[0] else np.array([162.5, 128., 25.])
    midpoint = base + clamp.ring_axis_height_mm * up
    centres = [midpoint + x * axis for x in clamp.ring_centres_x_mm]
    contacts = [centre + diameter / 2 * (y * across + z * up)
                for centre, diameter in zip(centres, diameters, strict=True)
                for y, z in clamp.contact_directions_yz]
    return {
        "clamp_sku": SKU, "board_sku": "board", "axis": axis.tolist(),
        "origin_mm": (midpoint + (80. - depth) * axis).tolist(),
        "sections": [{"start_mm": lo, "end_mm": hi, "diameter_mm": d, "grippable": grip}
                     for lo, hi, d, grip in ((0., 10., diameters[1], False),
                                             (10., 80., diameters[1], True),
                                             (80., 150., diameters[0], True),
                                             (150., 160., diameters[0], False))],
        "emission_depth_mm": depth, "spacer_height_mm": 25., "spacer_diameter_mm": 16.,
        "holes": [[6, 5], [9, 5]] if axis[0] else [[6, 3], [6, 6]],
        "depth_mm": 80., "base_origin_mm": base.tolist(),
        "ring_centres_mm": [v.tolist() for v in centres], "ring_diameters_mm": list(diameters),
        "contacts_mm": [p.tolist() for p in contacts],
        "tip_retraction_mm": [d / 2 - clamp.tip_plane_radius_mm for d in diameters],
        "insertion_clearance_mm": (60. - max(diameters)) / 2,
        "board_clearance_mm": 5.3404, "spacer_clearance_mm": 6.5, "opening_clearance_mm": 2.0344,
        "warnings": ["ZERO_INSERTION_CLEARANCE"] if max(diameters) == 60. else [],
    }


def _vertices(part):
    return np.concatenate([mesh.positions for mesh in part.meshes])


@pytest.mark.parametrize(("axis", "diameters", "depth"), [
    ((1., 0., 0.), (40., 40.), 0.),
    ((0., 1., 0.), (45., 30.), 3.),
    ((1., 0., 0.), (60., 25.), -2.),
])
def test_views(catalog, axis, diameters, depth):
    placement = _placement(catalog, axis, diameters, depth)
    base = np.asarray(placement["base_origin_mm"])
    emission = np.asarray(placement["origin_mm"])
    across = np.cross([0., 0., 1.], axis)
    front = emission + depth * np.asarray(axis)
    ring_ids = [f"ring.{i}" for i in (1, 2)]

    for section in (False, True):
        scene = laser_clamp_scene(catalog, placement, section=section)
        parts = {part.part_id: part for part in scene.parts}
        screws = [f"{ring}.screw.{j}" for ring in ring_ids for j in ((1, 2) if section else (1, 2, 3))]
        assert len(scene.parts) == len(parts)
        assert set(parts) == {"source", "base", "base.adjuster", "spacer.1", "spacer.2", "board",
                              *ring_ids, *screws}
        assert {key for key, part in parts.items() if part.sku is not None} == {"base", "board"}
        assert scene.markers[0].marker_id == "source.emission"
        assert scene.markers[0].position == pytest.approx(emission)
        assert camera_presets(scene)["path_horizontal"]["view_direction"] == pytest.approx(-across)
        assert scene.identity["warnings"] == placement["warnings"]
        source_x = (_vertices(parts["source"]) - front) @ axis
        assert [source_x.min(), source_x.max()] == pytest.approx([-160., 0.])
        assert parts["base.adjuster"].bounds[0][2] == pytest.approx(5.3404)
        assert parts["base.adjuster"].facts["spacer_clearance_mm"] == 6.5
        for i, ring_id in enumerate(ring_ids):
            spacer = parts[f"spacer.{i + 1}"]
            assert [bound[2] for bound in spacer.bounds] == pytest.approx([0., 25.], abs=2e-6)
            hole_xy = 12.5 + 25. * np.asarray(placement["holes"][i])
            assert spacer.facts["top_mm"][:2] == pytest.approx(hole_xy)
            centre = np.asarray(placement["ring_centres_mm"][i])
            ring_x = (_vertices(parts[ring_id]) - centre) @ axis
            assert [ring_x.min(), ring_x.max()] == pytest.approx([-6.5, 6.5])
            for j, contact in enumerate(placement["contacts_mm"][3 * i:3 * i + 3], 1):
                screw_id = f"{ring_id}.screw.{j}"
                if screw_id not in parts:
                    continue
                radial = (np.asarray(contact) - centre) / (diameters[i] / 2)
                tip = (_vertices(parts[screw_id]) - centre) @ radial
                assert tip.min() == pytest.approx(diameters[i] / 2)
                assert parts[screw_id].facts["engagement"] == "UNVERIFIED"
        for key, part in parts.items():
            if section and key != "board":
                assert ((_vertices(part) - base) @ across).min() >= -2e-6
            for mesh in part.meshes:
                assert np.isfinite(mesh.positions).all()
                assert 0 <= mesh.triangles.min() <= mesh.triangles.max() < len(mesh.positions)
        assert b"<html" in standalone_html(view_document(scene))
