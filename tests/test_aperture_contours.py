"""Fit and separation of finite through holes, independent of their enclosing circles."""

from __future__ import annotations

import math
from dataclasses import replace
from decimal import Decimal

import numpy as np
import pytest

from os_optics._vendor.shared_contracts.design_catalog import PosedSurfaceV1
from os_optics.contracts.optics import (
    CircularAperture,
    DShapedAperture,
    EllipticalAperture,
    PolygonAperture,
    RectangularAperture,
)
from os_optics.local import run_optical_project
from os_optics.local.compile import hole_region
from os_optics.local.json_api import check_project, run_project
from os_optics.optics.apertures import contains_contour, hole_problem, inside
from os_optics.scene.lower import lower_aperture

from catalog3_products import _posed, _set_model
from declared_helpers import declared_component, with_models
from local_helpers import ALONG_X, POWER_W, arrivals, project, source


def _mirror(holes, *, y=0.0, **outer):
    """A one-face reflector, local +X along design +Y, with a plane behind the mirror."""
    surface = _posed(
        1,
        (0, 0, 0),
        (0, 0, -1),
        (1, 0, 0),
        back="AIR",
        traced="REFLECTED",
        holes=holes,
        **(outer or {"clear_half_widths_mm": ["0.775", "0.775"]}),
    )
    model = _set_model([surface], None, ["IDEAL_SURFACE_FIGURE", "TRANSMITTED_LIGHT_NOT_TRACED"])
    document = project(
        [source(position=(-2, y, 0), waist_mm=0.01), declared_component("M", "mirror", "mirror")],
        [{"observation_id": "behind", "pose": {"position_mm": [2, 0, 0], "quaternion_wxyz": list(ALONG_X)}}],
    )
    body = {"kind": "BOX", "center_mm": ["0", "0", "0"], "half_extents_mm": ["1", "1", "0.1"], "status": "NOMINAL"}
    return with_models(document, [{"model_id": "mirror", "model": model, "design_geometry": body}])


def _slot(x, half, height=None):
    return {"center_mm": [x, "0"], "half_widths_mm": [half, height or half]}


@pytest.mark.parametrize("half", ["0.54", "0.62"])
def test_square_hole_keeps_its_stated_width_in_preflight_and_trace(half):
    # A 1.24 mm square through a 1.55 mm square leaves 0.155 mm on each side.
    # A pencil beam near the edge of the opening goes through, one on the rim reflects.
    holes = [_slot("0", half)]
    passing = _mirror(holes, y=float(half) - 0.05)
    checked = check_project(passing)
    assert checked["ok"], checked
    assert checked["project"]["optical_models"][0]["model"]["surfaces"][0]["holes"] == holes
    (beam,) = arrivals(run_optical_project(passing).result, "behind")
    assert beam.beam.power_W == pytest.approx(POWER_W)
    assert not arrivals(run_optical_project(_mirror(holes, y=float(half) + 0.05)).result, "behind")


@pytest.mark.parametrize(
    ("holes", "reason"),
    [
        ([_slot("0.155000001", "0.62")], None),  # at the Project's inclusive edge tolerance
        ([_slot("0.155000002", "0.62")], "hole 0 does not lie inside"),
        ([_slot("-0.38", "0.32", "0.61"), _slot("0.38", "0.32", "0.61")], None),  # intersecting bounding circles
        ([_slot("-0.32", "0.32", "0.61"), _slot("0.32", "0.32", "0.61")], None),  # a shared edge
        ([_slot("-0.31", "0.32", "0.61"), _slot("0.32", "0.32", "0.61")], "holes 0 and 1 are not apart"),
    ],
)
def test_project_preflight_and_execution_agree(holes, reason):
    doc = _mirror(holes)
    for operation in (check_project, run_project):
        result = operation(doc)
        if reason:
            assert not result["ok"] and reason in str(result["error"]), result
        else:
            assert result["ok"], result


def test_circular_hole_inside_a_round_aperture_with_its_bounding_square_outside():
    doc = _mirror([{"center_mm": ["0.05", "0"], "radius_mm": "0.7"}], clear_radius_mm="0.8")
    assert check_project(doc)["ok"]
    assert run_project(doc)["ok"]


def test_preflight_includes_the_geometry_actually_representable_by_the_engine():
    # Decimal centre + half width is exactly the aperture half width plus 1e-9.
    # In the Engine the first half width rounds down and the hole's rounds up.
    doc = _mirror(
        [_slot("0.50000000100000002", "0.50000000000000008")], clear_half_widths_mm=["1.0000000000000001", "1"]
    )
    for operation in (check_project, run_project):
        result = operation(doc)
        assert not result["ok"]
        assert "hole 0 does not lie inside the clear aperture after conversion" in str(result["error"])


def _rectangle(x, y, a, b):
    return lower_aperture(RectangularAperture(center_offset_mm=(x, y), half_width_mm=a, half_height_mm=b))


def _circle(x, y, r):
    return lower_aperture(CircularAperture(center_offset_mm=(x, y), radius_mm=r))


def _ellipse(x, y, a, b, angle=0.0):
    return lower_aperture(EllipticalAperture(center_offset_mm=(x, y), semi_axes_mm=(a, b), rotation_deg=angle))


def _cap(x, y, r, flat, angle):
    return lower_aperture(
        DShapedAperture(center_offset_mm=(x, y), radius_mm=r, flat_distance_mm=flat, flat_angle_deg=angle)
    )


def _polygon(*vertices):
    return lower_aperture(PolygonAperture(vertices_mm=vertices))


def _fits(outer, inner, tol=1e-9):
    return hole_problem(outer, (inner,), tol) is None


def _apart(a, b):
    aperture = _rectangle(0, 0, 20, 20)
    forward = hole_problem(aperture, (a, b), 1e-9)
    reverse = hole_problem(aperture, (b, a), 1e-9)
    assert forward == reverse
    if forward is not None:
        assert "not apart" in forward
    return forward is None


def test_offsets_and_shape_specific_extrema():
    assert _fits(_circle(1, 2, 5), _rectangle(3, 2, 1, 4))  # (3, 4) from the aperture's centre
    assert not _fits(_circle(1, 2, 5), _rectangle(3.01, 2, 1, 4))
    assert _fits(_rectangle(2, 1, 1, 2), _ellipse(2, 1, 2, 1, 90))
    assert not _fits(_rectangle(2, 1, 1, 2), _ellipse(2, 1, 2, 1, 89))
    assert _fits(_rectangle(0, 0, 1, 1), _cap(2, 0, 2, -1.8, 0))  # the disc's centre lies outside
    assert _fits(_cap(0, 0, 2, 0.5, 90), _rectangle(0, -0.5, 1, 1))
    assert not _fits(_cap(0, 0, 2, 0.5, 90), _rectangle(0, -0.49, 1, 1))
    assert _fits(_ellipse(0, 0, 5, 2), _ellipse(1, 0, 4, 1))
    assert not _fits(_ellipse(0, 0, 5, 2), _ellipse(1.01, 0, 4, 1))


@pytest.mark.parametrize("angle", [0.0, 17.5, 90.0])
def test_oblique_tangency_of_a_decentred_ellipse(angle):
    # Semi-axes (2, 1), displaced by d along the minor axis. Squared radius
    # 4(1-u²) + (d+u)² is largest at u=d/3, generally between display vertices.
    d = 0.95
    theta = math.radians(angle)
    hole = _ellipse(-d * math.sin(theta), d * math.cos(theta), 2, 1, angle)
    assert _fits(hole, hole, 0)  # rotation cannot alter an ellipse's own radii
    far = math.sqrt(4 + 4 * d * d / 3)
    assert contains_contour(_circle(0, 0, far), hole, 1e-9)
    assert not _fits(_circle(0, 0, far - 1e-7), hole)


def test_concave_contour_needs_whole_segments_and_arcs():
    # The gap is x in (-1, 1), y > 0. All four corners of the bridge fit but its top edge does not.
    shape = _polygon((-3, -3), (3, -3), (3, 3), (1, 3), (1, 0), (-1, 0), (-1, 3), (-3, 3))
    bridge = _rectangle(0, 1, 2, 0.5)
    assert not _fits(shape, bridge)
    assert _fits(shape, _rectangle(0, -1, 3, 1))
    assert _fits(shape, _ellipse(0, -1, 2.5, 1))
    assert not _fits(shape, _ellipse(0, -0.99, 2.5, 1))
    assert _fits(shape, _ellipse(0, -1 + 0.5e-9, 2.5, 1))
    assert not _fits(shape, _ellipse(0, -1 + 0.5e-9, 2.5, 1), 0.0)
    assert not _fits(shape, _ellipse(0, -1 + 1.5e-9, 2.5, 1))
    assert not _fits(shape, _ellipse(-2, 1, 4, 0.5e-9))  # the minor semi-axis fits inside the tolerance band
    assert not _fits(shape, _circle(0, 1, 0.5))  # centre in the gap
    assert _fits(shape, _cap(0, -0.5, 1, 0.5 + 0.5e-9, 90))
    assert not _fits(shape, _cap(0, -0.5, 1, 0.5 + 2e-9, 90))
    assert _fits(shape, shape)
    assert not _apart(shape, shape)
    assert _apart(shape, _rectangle(0, 1, 1, 1))
    assert not _apart(shape, bridge)


def test_polygon_shared_edges_remain_boundaries_at_zero_tolerance():
    # Other edge extensions split the oblique edge at fractions that cannot
    # all be represented exactly as decimals.
    region = _polygon((0, 0), (4, 1), (5, 1), (2, 2), (0, 1))
    assert _fits(region, region, 0)
    assert not _apart(region, region)
    assert _apart(region, _polygon((0, 0), (4, 0), (4, 1)))


def test_intersections_distinguish_tangencies_clipped_caps_and_enclosure():
    long = _ellipse(0, 0, 4, 0.2)
    assert _apart(long, _ellipse(0, 0.4, 4, 0.2))
    assert not _apart(long, _ellipse(0, 0.39999, 4, 0.2))
    assert not _apart(long, _ellipse(0, 0, 4, 0.2, 90))
    assert not _apart(long, _circle(2, 0, 0.05))  # nested
    assert _apart(_cap(0, 0, 3, 0, 0), _cap(0, 0, 3, 0, 180))
    assert not _apart(_cap(0, 0, 3, 0, 0), _cap(0, 0, 3, 0.001, 180))
    assert _apart(_rectangle(0, 0, 1, 1), _circle(4, 5, 5))
    assert not _apart(_rectangle(0, 0, 1, 1), _circle(4, 5, 5.001))
    diamond = _polygon((0, -1), (1, 0), (0, 1), (-1, 0))
    assert _apart(diamond, _rectangle(1, 1, 0.5, 0.5))
    assert not _apart(diamond, _rectangle(1, 1, 0.51, 0.5))


@pytest.mark.parametrize(("center", "r", "flat"), [(2, 2, -1.8), (0.6, 1, 0.5)])
def test_cap_cut_on_either_side_of_the_centre(center, r, flat):
    # The farthest two points are where the flat meets the arc.
    hole = _cap(center, 0, r, flat, 0)
    reach = math.sqrt(r * r + center * center + 2 * center * flat)
    assert _fits(_circle(0, 0, reach), hole)
    assert not _fits(_circle(0, 0, reach - 1e-7), hole)


@pytest.mark.parametrize(("angle", "opposite"), [(1, -179), (17.3, -162.7), (46, -134), (137.2, -42.8)])
@pytest.mark.parametrize("flat", [0, 0.3, -0.7])
def test_opposite_rotated_flats_share_one_boundary(angle, opposite, flat):
    first = _cap(0, 0, 1, flat, angle)
    second = _cap(0, 0, 1, -flat, opposite)
    assert _fits(first, first, 0)
    assert first.axis == (-second.axis[0], -second.axis[1])
    assert _apart(first, second)
    assert not _apart(first, _cap(0, 0, 1, -flat, opposite + 1e-6))


@pytest.mark.parametrize("offset", [0.0, 1000.0, -1000.0])
def test_micro_apertures_share_the_same_flat_under_translation(offset):
    aperture = _rectangle(offset, offset, 1.0, 1.0)
    first = _cap(offset, offset, 0.0001, 0.00003, 31)
    second = _cap(offset, offset, 0.0001, -0.00003, -149)
    moved = _cap(offset, offset, 0.0001, -0.000029, -149)
    for a, b in ((first, second), (second, first)):
        assert hole_problem(aperture, (a, b), 1e-9) is None
    for a, b in ((first, moved), (moved, first)):
        assert "not apart" in hole_problem(aperture, (a, b), 1e-9)


def test_clipped_discs_can_miss_even_with_overlapping_boxes():
    disc = _circle(0, 0, 1)
    # x+y is at most sqrt(2) in the disc and at least 2.2 + 0.2*sqrt(2) in the cap.
    assert _apart(disc, _cap(1.1, 1.1, 1, -0.2, -135))
    assert not _apart(disc, _cap(1.6, 0, 1, 0, 0))
    half = _cap(0, 0, 1, 0, 0)
    for y in (-1.01, 0.8):
        assert not _apart(half, _rectangle(0, y, 0.1, 0.03))


@pytest.mark.parametrize(
    "opening",
    [
        {"radius_mm": "0.5"},
        {"half_widths_mm": ["0.5", "0.5"]},
        {"half_widths_mm": ["0.5", "0.3"], "shape": {"kind": "ELLIPSE"}},
        {"radius_mm": "0.7", "shape": {"kind": "D_SHAPE", "flat_side": "+X", "flat_mm": "0.5"}},
        {
            "half_widths_mm": ["0.5", "0.5"],
            "shape": {"kind": "POLYGON", "vertices_mm": [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]},
        },
    ],
)
@pytest.mark.parametrize("offset", [0, 1])
def test_hole_edge_belongs_to_the_surface_in_both_representations(opening, offset):
    doc = _mirror([{"center_mm": [str(offset), "0"], **opening}], clear_half_widths_mm=["2", "1"])
    model = doc["optical_models"][0]["model"]
    surface = PosedSurfaceV1.model_validate(model["surfaces"][0])
    face = replace(_rectangle(0, 0, 2, 1), holes=(hole_region(surface.holes[0]),))
    rim = offset + 0.5
    edge = rim - 1e-9
    x = np.array([rim - 2e-9, np.nextafter(edge, 0.0), edge, rim - 0.5e-9, rim, rim + 0.5e-9])
    expected = [False, False, True, True, True, True]
    assert [surface.aperture_contains(Decimal(str(t)), Decimal(0)) for t in x] == expected
    assert inside(face, x, np.zeros_like(x), 1e-9).tolist() == expected
    assert inside(face, x, np.zeros_like(x), 0.0).tolist() == [False, False, False, False, True, True]


def test_open_rectangle_keeps_the_last_representable_point_at_both_ends():
    # Both mathematical endpoints fall between adjacent binary64 coordinates.
    hole = _rectangle(1000, 0, 0.50000000000002, 0.5)
    face = replace(_rectangle(1000, 0, 1, 1), holes=(hole,))
    x = np.array([np.nextafter(999.5, 0), 999.5, 1000.5, np.nextafter(1000.5, np.inf)])
    assert inside(face, x, np.zeros_like(x), 0.0).tolist() == [True, False, False, True]


@pytest.mark.parametrize("hole", [_ellipse(0, 0, 1e-9, 0.1), _circle(0, 0, 0.5e-9), _rectangle(0, 0, 0.5e-9, 0.1)])
def test_tolerance_does_not_reopen_a_sub_tolerance_hole(hole):
    face = replace(_rectangle(0, 0, 1, 1), holes=(hole,))
    with np.errstate(all="raise"):
        assert inside(face, np.zeros(1), np.zeros(1), 1e-9).tolist() == [True]


def test_declared_sub_tolerance_hole_has_no_point_outside_the_rim():
    doc = _mirror([{"center_mm": [0, 0], "radius_mm": "5e-10"}])
    face = PosedSurfaceV1.model_validate(doc["optical_models"][0]["model"]["surfaces"][0])
    assert face.aperture_contains(Decimal(0), Decimal(0))
