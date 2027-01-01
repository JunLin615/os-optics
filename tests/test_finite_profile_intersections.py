"""Finite profile, opaque flange and wall contacts in the same non-sequential trace. All dimensions are synthetic."""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics import ValidationRequest, builders as B
from os_optics.config import DEFAULT_NUMERICAL_CONFIG as CFG
from os_optics.contracts import (
    CircularAperture,
    EllipticalAperture,
    PlaneSurface,
    ProfileEdge,
    ProjectSnapshot,
    RectangularAperture,
    RefractInteraction,
    SphereSurface,
)
from os_optics.errors import EngineInputError
from os_optics.contracts.optics import BiconicSag, ToroidalSag, XyPolynomialSag, XySagTerm
from os_optics.local import lower_project
from os_optics.local.compile import _contains
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.rays.footprint.bounds import cap_extent, inside_cap
from os_optics.optics.rays.share_bounds import _sag_range_between, _sag_ranges_between, _wall_contact
from os_optics.optics.rays.tracer import Tracer
from os_optics.optics.surfaces.geometry import PlaneBatch, SphereBatch, intersect, sag_entry_times, support_of
from os_optics.scene.lower import lower_scene

from declared_helpers import declared_component, nbk7, sequence, surface
from local_helpers import plane, project, source
from test_sag_surfaces import GLASS, GLASS_N, RefSag, Y_UP, Z, element, ref_plane, ref_snell, sag, unit


def _scene(*surfaces):
    design = ProjectSnapshot(components=(element("E", *surfaces),))
    return lower_scene(design, CFG, MaterialLibrary(design.materials, CFG))[0].surfaces


def _native(back, *, opaque=False, edge="2", front=None):
    model = sequence([front or surface(1, "0", clear="1.5"), back], ["N-BK7"], edge=edge)
    if opaque:
        model["approximations"].append("EDGE_AS_OPAQUE_RIM")
    design = project([source(), declared_component("E", "lens", "lens", quaternion=(1, 0, 0, 0))], [plane("P", (100.0, 0.0, 0.0))])
    design.update(optical_models=[{"model_id": "lens", "model": model}], model_materials=[nbk7()])
    request = lower_project(design).request
    # Replaying a request, without the original Project, must retain exactly the same mechanical boundaries.
    replay = ValidationRequest.model_validate_json(request.model_dump_json())
    assert replay == request
    lib = MaterialLibrary(replay.project.materials, CFG)
    scene, _ = lower_scene(replay.project, CFG, lib)
    return replay, scene, lib


def _hits(s, origins, directions):
    o = np.array(origins, dtype=float)
    d = np.array([unit(v) for v in directions])
    hit = intersect(s, o, d, CFG)
    if s.geometry == "sag":
        assert np.all(sag_entry_times(s, o, d, CFG) <= hit.t)
    else:
        batch = (PlaneBatch if s.geometry == "plane" else SphereBatch)([s])
        assert batch.times(o, d, CFG)[0].tobytes() == hit.t.tobytes()
    return hit


def test_compiled_profile_stops_at_its_edge_and_the_real_flange_still_blocks():
    # Back surface z=1+r^4 to r=1, then z=2 out to r=2. The spurious continuation at r=1.5 would be z=6.0625.
    request, scene, _ = _native(surface(2, "1", clear="0.8", edge_radius_mm="1", aspheric_coefficients=["1"]))
    front, back = next(c for c in request.project.components if c.instance_id == "E").surfaces
    assert "profile_edge" not in front.model_dump()
    assert back.profile_edge.edge.radius_mm == 1.0 and back.profile_edge.walls_to == ("S1",)
    s = scene.surfaces[scene.surface_index["E/S2"]]
    assert support_of(s).p1 == 2.0 and s.profile_edge.p1 == 1.0
    # The footprint's interval bounds must not extrapolate the quartic to the glass radius.
    assert _sag_range_between(s, 1.5, 2.0)[1] == 1.0
    _, high = _sag_ranges_between(s, np.array([0.0, 1.5]), np.array([0.5, 2.0]))
    assert high == pytest.approx([0.5**4, 1.0])
    hit = _hits(s, [(1.5, 0, 3), (1.5, 0, 8), (1.5, 0, 1), (2.1, 0, 1), (0.9, 0, 3), (0.6, 0, 3),
                    (0.5, 0, 4), (1, 0, 3), (2, 0, 3)],
                [Z, (0, 0, -1), Z, Z, (0, 0, -1), (0, 0, -1), (0.5, 0, -1), (0, 0, -1), (0, 0, -1)])
    assert np.isinf(hit.t[[0, 3]]).all()
    assert hit.point[[1, 2, 6], 0] == pytest.approx([1.5, 1.5, 1.5])
    assert hit.point[[1, 2, 4, 5, 6, 7, 8], 2] == pytest.approx([2, 2, 1 + 0.9**4, 1 + 0.6**4, 2, 2, 2])
    assert not hit.inside[[1, 2, 4, 6, 7, 8]].any() and hit.inside[5]
    np.testing.assert_allclose(hit.normal[[1, 2, 6]], [Z, Z, Z], atol=1e-14)


@pytest.mark.parametrize("radius, clear", [("0.3", "0.1"), ("3.6", "2.8")])
def test_reconstructed_mount_radius_can_round_either_side_of_the_equator(radius, clear):
    # 0.1 + 0.2 rounds high, 2.8 + 0.8 low. Both spheres end at their equators.
    front = surface(1, "0", radius=radius, clear=clear)
    _, scene, _ = _native(surface(2, "7", clear=radius), edge=radius, front=front, opaque=True)
    back = scene.surfaces[scene.surface_index["E/S2"]]
    assert back.walls[0].axial_limits == pytest.approx((float(radius) - 7, 0.0), abs=1e-12)
    hit = _hits(back, [(5, 0, 5), (5, 0, float(radius) - 1e-8)], [(-1, 0, 0)] * 2)
    assert hit.chief_on_wall and hit.point[0, 0] == pytest.approx(float(radius), abs=1e-12)
    assert np.isinf(hit.t[1])


def test_sphere_flange_can_extend_beyond_the_parent_sphere():
    _, scene, _ = _native(surface(2, "2", radius="1.25", clear="0.8", edge_radius_mm="1"))
    s = scene.surfaces[scene.surface_index["E/S2"]]
    assert s.geometry == "sphere"
    hit = _hits(s, [(1.1, 0, 4), (1.6, 0, 4), (0.75, 0, 4)], [(0, 0, -1)] * 3)
    assert hit.point[:, 2] == pytest.approx([2.5, 2.5, 2.25])
    assert hit.inside.tolist() == [False, False, True]
    assert not inside_cap(s, hit.point[2], 0.5)
    assert cap_extent(CFG, s, np.zeros(3), np.array(Z)) == pytest.approx([2.0, 2.5], abs=1e-10)
    assert cap_extent(CFG, s, np.zeros(3), np.array((1.0, 0, 0))) == pytest.approx([-2.0, 2.0], abs=1e-8)
    side = _hits(s, [(3, 0, 2.4), (3, 0, 2.6)], [(-1, 0, 0)] * 2)
    assert side.chief_on_wall and side.point[0] == pytest.approx([2.0, 0.0, 2.4])
    assert np.isinf(side.t[1])


@pytest.mark.parametrize("opaque", [False, True])
def test_equal_edges_close_the_wall_when_declared_opaque(opaque):
    # A skew ray enters glass at x=1.25, then runs out of the side before reaching the back face.
    request, scene, lib = _native(surface(2, "3", clear="2"), opaque=opaque)
    s = scene.surfaces[scene.surface_index["E/S2"]]
    hit = _hits(s, [(1.5, 0, 1), (3, 0, 1), (3, 0, 4), (3, 0, -1)], [(1, 0, 0), (-1, 0, 0), (-1, 0, 0), (-1, 0, 0)])
    if not opaque:
        assert "profile_edge" not in request.model_dump_json()
        assert np.isinf(hit.t).all()
        return
    assert np.isinf(hit.t[2:]).all()
    np.testing.assert_allclose(hit.point[:2], [(2, 0, 1), (2, 0, 1)])
    np.testing.assert_allclose(hit.normal[:2], [(1, 0, 0), (1, 0, 0)])
    assert not hit.inside[:2].any()
    laser = B.laser("src", position=(0.25, 0.0, -1.0), direction=(1.0, 0.0, 1.0), up=Y_UP,
                    waist_radius_mm=0.01, wavelength_nm=632.8)
    lens = next(c for c in request.project.components if c.instance_id == "E")
    design = ProjectSnapshot(components=(laser, lens), materials=request.project.materials,
                             observations=(B.observation_plane("image", position=(0, 0, 6), normal=Z, up=Y_UP, radius_mm=10),))
    scene, _ = lower_scene(design, CFG, lib)
    result = Tracer(scene, lib, CFG).run()
    path = result.paths[0]
    assert path.termination == "CLIPPED"
    report = next(i for i in result.issues if i.code == "CLIPPED")
    assert report.numerical_context["contact"] == "side_wall"
    assert "suggested_min_aperture_radius_mm" not in report.numerical_context
    assert [seg.end_surface_id for seg in path.segments] == ["E/S1", "E/S2"]
    glass_index = path.segments[1].refractive_index
    assert path.segments[1].end_mm == pytest.approx((2.0, 0.0, 0.75 * math.sqrt(2 * glass_index**2 - 1)), abs=1e-10)


def _wall_cut_trace(thickness, front_radius):
    request, _, lib = _native(surface(2, thickness, clear="2"), opaque=True, front=surface(1, "0", clear=front_radius))
    laser = B.laser("src", position=(0.25, 0.0, -1.0), direction=(1.0, 0.0, 1.0), up=Y_UP,
                    waist_radius_mm=0.07, wavelength_nm=632.8, power_W=0.001)
    lens = next(c for c in request.project.components if c.instance_id == "E")
    design = ProjectSnapshot(components=(laser, lens), materials=request.project.materials,
                             observations=(B.observation_plane("image", position=(0, 0, 6), normal=Z, up=Y_UP,
                                                              radius_mm=10, absorbing=True),))
    scene, _ = lower_scene(design, CFG, lib)
    return Tracer(scene, lib, CFG).run()


@pytest.mark.parametrize("thickness, chief_on_wall", [("1.40", False), ("1.45", True)])
def test_wall_cut_uses_the_passing_pupil_fraction_and_balances_power(thickness, chief_on_wall):
    # Keep the entrance wide so the wall is the first cut. At 1.40 the chief passes while marginal rays
    # hit the wall. At 1.45 the chief hits the wall and a passing sample becomes the new reference.
    out = _wall_cut_trace(thickness, "2")
    assert out.paths[0].termination == "DETECTED"
    ctx = next(i for i in out.issues if i.code == "GEOMETRIC_POWER_BASIS").numerical_context
    assert 0 < ctx["pupil_rays_cut"] < ctx["pupil_rays_live"]
    assert ctx["transmitted_fraction"] == pytest.approx(1 - ctx["pupil_rays_cut"] / ctx["pupil_rays_live"])
    clips = [i for i in out.issues if i.code == "CLIPPED"]
    assert bool(clips) is chief_on_wall
    if chief_on_wall:
        assert clips[0].numerical_context["contact"] == "side_wall"
        assert clips[0].numerical_context["reference_promoted"] is True
        assert clips[0].numerical_context["pupil_rays_on_wall"] == ctx["pupil_rays_cut"]
        assert clips[0].numerical_context["pupil_rays_passing"] == ctx["pupil_rays_live"] - ctx["pupil_rays_cut"]
    assert sum(flow.power_W for flow in out.power_flows) == pytest.approx(0.001, abs=1e-12)


def test_wall_after_entrance_truncation_keeps_an_upper_bound_without_promoting_a_ray():
    # The first rim removes a Gaussian tail. The surviving field cannot be split again by promoting a pupil ray.
    out = _wall_cut_trace("1.45", "1.5")
    assert out.paths[0].termination == "CLIPPED"
    ctx = next(i for i in out.issues if i.code == "CLIPPED").numerical_context
    assert ctx["contact"] == "side_wall" and ctx["reference_promoted"] is False
    assert 0 < ctx["pupil_rays_on_wall"] < ctx["pupil_rays_live"]
    assert not any(i.code == "GEOMETRIC_POWER_BASIS" for i in out.issues)
    assert any(f.surface_id == "E/S1" and f.kind == "APERTURE_TRUNCATION" and f.power_W > 0 for f in out.power_flows)
    assert not any(f.kind == "DETECTED" for f in out.power_flows)
    limit = next(i for i in out.issues if i.code == "OUT_OF_MODEL_SCOPE").numerical_context
    pending, = [f for f in out.power_flows if f.kind == "TERMINATED_OUT_OF_MODEL"]
    assert pending.surface_id == "E/S2" and 0 < pending.power_W < 0.001
    assert pending.power_W == pytest.approx(limit["power_upper_bound_W"], abs=1e-12)
    assert sum(flow.power_W for flow in out.power_flows) == pytest.approx(0.001, abs=1e-12)


def test_wall_and_profile_are_both_considered_on_an_oblique_ray():
    _, scene, _ = _native(surface(2, "1", clear="0.8", edge_radius_mm="1", aspheric_coefficients=["1"]))
    s = scene.surfaces[scene.surface_index["E/S2"]]
    hit = _hits(s, [(0.9, 0, 1.3), (3, 0, 2.5), (3, 0, 2.5), (0.75, 0, 1 + 0.75**4)],
                [(1, 0, 0.2), (-1, 0, -1), (-1, 0, 0), (-1, 0, 0)])
    assert hit.point[0] == pytest.approx((2, 0, 1.52))
    assert hit.point[1] == pytest.approx((2, 0, 1.5))
    assert np.isinf(hit.t[2])
    # Starting on the face must not hide its second, real intersection inside the clear aperture.
    assert hit.point[3] == pytest.approx((-0.75, 0, 1 + 0.75**4), abs=1e-9)
    assert hit.inside.tolist() == [False, False, True, True]
    # Bounds use the same wall in the back vertex frame. An on-axis tube and points beyond either end are clear.
    r2 = np.array([4.0, 0.0, 4.0, 4.0])
    z = np.array([0.52, 0.52, -1.1, 1.1])
    assert _wall_contact(s, r2, r2, z, z, 1.0e-9).tolist() == [True, False, False, False]


def test_through_holes_stay_open_while_the_flange_still_blocks():
    edge = ProfileEdge(edge=CircularAperture(radius_mm=1.0))
    hole = CircularAperture(radius_mm=0.1, center_offset_mm=(0.3, 0.0))
    face = sag("s", c=0.0, coeffs=(1.0,), aperture=CircularAperture(radius_mm=0.8), margin=1.2)
    (s,) = _scene(face.model_copy(update={"profile_edge": edge, "holes": (hole,)}))
    hit = _hits(s, [(0.3, 0, 3), (0.6, 0, 3), (1.5, 0, 3)], [(0, 0, -1)] * 3)
    assert np.isinf(hit.t[0]) and hit.inside[1] and not hit.inside[2]
    assert hit.point[1:, 2] == pytest.approx([0.6**4, 1.0])


def test_decentred_ellipse_fits_the_round_edge_even_when_its_bounding_box_does_not():
    # The squared radius 0.81*(1-u²) + (0.25+0.3*u)² stays below 1.
    # The bounding box reaches sqrt(0.9²+0.55²) > 1.
    clear = EllipticalAperture(semi_axes_mm=(0.9, 0.3), center_offset_mm=(0.0, 0.25))
    edge = CircularAperture(radius_mm=1.0)
    assert _contains(edge, clear)
    assert not _contains(CircularAperture(radius_mm=0.9), clear)
    face = sag("s", coeffs=(0.1,), aperture=clear)
    (s,) = _scene(face.model_copy(update={"profile_edge": ProfileEdge(edge=edge),
                                         "mount_outline": CircularAperture(radius_mm=1.2)}))
    hits = _hits(s, [(0.85, 0.25, 3), (1.1, 0, 3)], [(0, 0, -1)] * 2)
    assert hits.inside.tolist() == [True, False]


def test_rectangular_profile_holds_height_along_each_half_line():
    edge = ProfileEdge(edge=RectangularAperture(half_width_mm=1.0, half_height_mm=1.5), walls_to=("front",))
    outer = RectangularAperture(half_width_mm=2.0, half_height_mm=2.5)
    front = PlaneSurface(surface_id="front", origin_mm=(0.0, 0.0, -1.0), normal=Z, aperture_u_axis=(1, 0, 0),
                         aperture=outer, interaction=RefractInteraction())
    back = sag("back", aperture=CircularAperture(radius_mm=0.8), c=1.0, k=-1).model_copy(
        update={"profile_edge": edge, "mount_outline": outer})
    _, s = _scene(front, back)
    # z=(x^2+y^2)/2. (1.5,0.75) maps to (1,0.5), (0.6,1.8) to (0.5,1.5).
    hit = _hits(s, [(1.5, 0.75, 4), (0.6, 1.8, 4), (1.5, 0.75, -0.5), (3, 0.5, 0.25)],
                [(0, 0, -1), (0, 0, -1), Z, (-1, 0, 0)])
    assert hit.point[:, 2] == pytest.approx([0.625, 1.25, 0.625, 0.25], abs=1e-9)
    assert hit.normal[0] == pytest.approx(unit((1 / 6, -1 / 3, 1.0)), abs=1e-10)
    assert hit.point[3] == pytest.approx((2.0, 0.5, 0.25))
    assert not hit.inside.any()


def test_near_equator_roots_use_the_actual_conic_domain_in_both_directions():
    s = sag("back", c=1.0, k=0.0, coeffs=(0.01,), aperture=CircularAperture(radius_mm=0.9), margin=0.6)
    (s,) = _scene(s.model_copy(update={"profile_edge": ProfileEdge(edge=CircularAperture(radius_mm=1.0))}))
    hit = _hits(s, [(0.7, 0, 0.95), (1.2, 0, 0.95), (1.2, 0, 1.02)], [(1, 0, 0), (-1, 0, 0), (-1, 0, 0)])
    x = hit.point[:2, 0]
    assert 0.99 < x[0] < 1.0 and x[0] == pytest.approx(x[1], abs=1e-10)
    assert 1.0 - np.sqrt(1.0 - x*x) + 0.01 * x**4 == pytest.approx([0.95, 0.95], abs=1e-9)
    assert np.isinf(hit.t[2]) and not hit.inside[:2].any()


def test_equator_roundoff_does_not_drop_the_profile_or_its_flange():
    s = sag("back", c=0.2, k=0.0, coeffs=(0.00008,), aperture=CircularAperture(radius_mm=4.5), margin=3.0)
    edge = ProfileEdge(edge=CircularAperture(radius_mm=5.0))
    (s,) = _scene(s.model_copy(update={"profile_edge": edge}))
    assert s.flange_z == pytest.approx(5.05, abs=1e-12)
    hit = _hits(s, [(6, 0, 10), (5, 0, 10)], [(0, 0, -1)] * 2)
    assert hit.point[:, 2] == pytest.approx([5.05, 5.05], abs=1e-10)
    assert not hit.inside.any() and np.isfinite(hit.normal).all()


def test_three_roots_in_a_sign_changing_interval_cannot_hide_an_opaque_first_contact():
    # F vanishes at radii 0.84, 0.85 and 0.86, all within a single coarse bracket in each direction.
    p = np.poly([x*x for x in (0.84, 0.85, 0.86)])[::-1]
    face = sag("s", c=2 * p[1], k=-1.0, coeffs=tuple(p[2:]), aperture=CircularAperture(radius_mm=0.85), margin=0.35)
    (s,) = _scene(face.model_copy(update={"profile_edge": ProfileEdge(edge=CircularAperture(radius_mm=1.0))}))
    h = _hits(s, [(1.5, 0, -p[0]), (-1.5, 0, -p[0]), (0.86, 0, -p[0]), (0.85, 0, -p[0])],
              [(-1, 0, 0), (1, 0, 0), (-1, 0, 0), (-1, 0, 0)])
    assert h.point[:, 0] == pytest.approx([0.86, -0.86, 0.85, 0.84], abs=1e-9)
    assert h.inside.tolist() == [False, False, True, True]


def _quadratic(a2, radius=1.0):
    return XyPolynomialSag(normalization_radius_mm=radius, terms=(
        XySagTerm(x_power=0, y_power=2, value_mm=a2 * radius * radius),
        XySagTerm(x_power=2, y_power=0, value_mm=a2 * radius * radius),
    ))


@pytest.mark.parametrize("normalization", [1.0, 4.0])
def test_matching_xy_terms_preserve_radial_multiple_roots_and_freeform_evidence(normalization):
    p = np.poly([x*x for x in (0.845, 0.85, 0.867)])[::-1]
    edge = ProfileEdge(edge=CircularAperture(radius_mm=1.0))
    shape = _quadratic(p[1], normalization)
    face = sag("s", c=0.0, k=-1.0, coeffs=tuple(p[2:]), aperture=CircularAperture(radius_mm=0.85), margin=0.35)
    (s,) = _scene(face.model_copy(update={"profile_edge": edge, "sag_shape": shape}))
    h = _hits(s, [(0, 0, -p[0]), (1.5, 0, -p[0])], [(1, 0, 0), (-1, 0, 0)])
    assert h.point[:, 0] == pytest.approx([0.845, 0.867], abs=1e-9)
    assert h.inside.tolist() == [True, False]
    assert s.freeform.kind == "XY_POLYNOMIAL" and s.freeform.stats.solved_rays > 0


def test_asymmetric_xy_terms_keep_their_azimuth_dependent_rim():
    edge = ProfileEdge(edge=CircularAperture(radius_mm=1.0))
    shape = XyPolynomialSag(normalization_radius_mm=1.0, terms=(
        XySagTerm(x_power=2, y_power=0, value_mm=0.2), XySagTerm(x_power=0, y_power=2, value_mm=0.3)))
    base = sag("s", c=0.0, aperture=CircularAperture(radius_mm=0.8), margin=1.2)
    face = base.model_copy(update={"profile_edge": edge, "sag_shape": shape})
    (s,) = _scene(face)
    hit = _hits(s, [(1.5, 0, 3), (0, 1.5, 3)], [(0, 0, -1)] * 2)
    assert hit.point[:, 2] == pytest.approx([0.2, 0.3])
    assert not hit.inside.any()
    with pytest.raises(EngineInputError, match="rotational profile"):
        _scene(face.model_copy(update={"profile_edge": edge.model_copy(update={"explicit_flat": True})}))


def test_symmetric_xy_quadratic_reaches_equator_and_flat_flange():
    edge = ProfileEdge(edge=CircularAperture(radius_mm=5.0), explicit_flat=True)
    face = sag("s", c=0.2, k=0.0, coeffs=(0.0000008,), aperture=CircularAperture(radius_mm=4.5), margin=3.0)
    (s,) = _scene(face.model_copy(update={"profile_edge": edge, "sag_shape": _quadratic(0.00198)}))
    hit = _hits(s, [(6, 0, 10), (5, 0, 10), (4.8, 0, 5.0), (5.3, 0, 5.0)],
                [(0, 0, -1), (0, 0, -1), (1, 0, 0), (-1, 0, 0)])
    assert hit.point[:2, 2] == pytest.approx([5.05, 5.05], abs=1e-10)
    assert hit.point[2, 0] == pytest.approx(hit.point[3, 0], abs=1e-9)
    assert 4.99 < hit.point[2, 0] < 5.0
    assert not hit.inside.any()


def test_two_crossings_in_one_sample_interval_are_found_in_both_directions():
    # z=(r^2-1)^2-1. A ray just above the minimum has two roots only about 32 nm apart.
    # A ray the same distance below it must miss. The signs at the original bracket endpoints agree.
    (s,) = _scene(sag("s", c=-4.0, k=-1.0, coeffs=(1.0,), aperture=CircularAperture(radius_mm=1.5)))
    z = -1.0 + 1e-9
    outside, inside = math.sqrt(1 + math.sqrt(z + 1)), math.sqrt(1 - math.sqrt(z + 1))
    hit = _hits(s, [(1.4, 0, z), (0.6, 0, z), (outside, 0, z), (1.4, 0, -1.0 - 1e-9)],
                [(-1, 0, 0), (1, 0, 0), (-1, 0, 0), (-1, 0, 0)])
    assert hit.point[:3, 0] == pytest.approx([outside, inside, inside], abs=1e-9)
    assert np.isinf(hit.t[3])


@pytest.mark.parametrize("shape", [BiconicSag(radius_x_mm=1.0, radius_y_mm=2.0),
                                   ToroidalSag(radius_y_mm=1.0, radius_of_rotation_mm=2.0)])
def test_reject_an_undefined_profile_at_a_flange_or_either_end_of_a_wall(shape):
    # A clear aperture of 0.8 lies in the domain. Holding the shape at 1.2 would leave a hole in the solid.
    face = sag("s", c=0.0, k=0.0, coeffs=(), aperture=CircularAperture(radius_mm=0.8), margin=0.7)

    def profile(**values):
        return type(face).model_validate({**face.model_dump(), "sag_shape": shape, **values})

    def disc(radius, **values):
        return PlaneSurface(surface_id="end", origin_mm=(0.0, 0.0, 2.0), normal=Z, aperture_u_axis=(1, 0, 0),
                            aperture=CircularAperture(radius_mm=radius), interaction=RefractInteraction(), **values)

    with pytest.raises(EngineInputError, match="profile edge"):
        _scene(profile(profile_edge=ProfileEdge(edge=CircularAperture(radius_mm=1.2))))
    with pytest.raises(EngineInputError, match="profile edge"):
        _scene(profile(mount_margin_mm=0.4, profile_edge=ProfileEdge(walls_to=("end",))), disc(1.2))
    with pytest.raises(EngineInputError, match="profile edge"):
        _scene(profile(mount_margin_mm=0.4), disc(1.2, profile_edge=ProfileEdge(walls_to=("s",))))
    (s,) = _scene(profile(profile_edge=ProfileEdge(edge=CircularAperture(radius_mm=0.95))))
    hit = _hits(s, [(1.4, 0, 2), (0, 1.4, 2)], [(0, 0, -1)] * 2)
    assert np.isfinite(hit.t).all() and not hit.inside.any()
    s, _ = _scene(profile(mount_margin_mm=0.15, profile_edge=ProfileEdge(walls_to=("end",))), disc(0.95))
    side = _hits(s, [(1.6, 0, 1.4), (0, 1.6, 1.4)], [(-1, 0, 0), (0, -1, 0)])
    assert side.t == pytest.approx([0.65, 0.65]) and side.wall.all()


def test_profile_edge_cannot_clip_the_clear_aperture_or_reference_an_unknown_wall():
    clear = CircularAperture(radius_mm=1.0)
    face = sag("back", aperture=clear, margin=1.0)
    with pytest.raises(EngineInputError, match="clear aperture"):
        _scene(face.model_copy(update={"profile_edge": ProfileEdge(edge=CircularAperture(radius_mm=0.8))}))
    with pytest.raises(EngineInputError, match="wall endpoint"):
        _scene(face.model_copy(update={"profile_edge": ProfileEdge(edge=clear, walls_to=("missing",))}))
    with pytest.raises(ValueError, match="round profile"):
        SphereSurface(surface_id="cap", center_mm=(0, 0, 3), radius_mm=3, cap_axis=Z, aperture_radius_mm=1,
                      profile_edge=ProfileEdge(edge=CircularAperture(radius_mm=4)), interaction=RefractInteraction())


@pytest.mark.parametrize("launch", [(0.0, 0.0, -3.0), (1.4, -0.3, -3.0), (-3.2, 0.15, -3.0)])
def test_finite_object_ray_chain_against_decimal_reference(launch):
    # Aim from a finite point through a real stop at z=-1. Use a 40-digit bisection and Snell reference for
    # each stage, including the oblique skew ray. No element sequence is imposed on the Engine trace.
    start = np.array(launch)
    aim = (0.0, 0.1 if start[0] < 0.0 else 0.0, -1.0)
    direction = unit(np.array(aim) - start)
    light = B.laser("src", position=launch, direction=tuple(direction), up=Y_UP, waist_radius_mm=0.01, wavelength_nm=633.0)
    stop = B.aperture_stop("stop", position=(0.0, 0.0, -1.0), axis=Z, radius_mm=0.2, up=Y_UP)
    clear = CircularAperture(radius_mm=3.0)
    front = sag("front", c=0.06, k=-1.0, coeffs=(0.0002,), aperture=clear, margin=1.5, pos="glass")
    back = sag("back", z=1.0, c=-0.03, k=-0.5, coeffs=(-0.0001,), aperture=clear, margin=1.5, neg="glass").model_copy(
        update={"profile_edge": ProfileEdge(edge=CircularAperture(radius_mm=3.2), walls_to=("front",))})
    design = ProjectSnapshot(components=(light, stop, element("E", front, back)), materials=(GLASS,),
                             observations=(B.observation_plane("image", position=(0, 0, 5), normal=Z, up=Y_UP, radius_mm=20, absorbing=True),))
    lib = MaterialLibrary(design.materials, CFG)
    scene, _ = lower_scene(design, CFG, lib)
    path = Tracer(scene, lib, CFG).run().paths[0]
    assert [seg.end_surface_id for seg in path.segments] == ["stop/stop", "E/front", "E/back", "observation/image"]
    assert path.segments[0].end_mm == pytest.approx(aim, abs=1e-10)
    p = ref_plane(start, direction, -1.0)
    for i, (ref, n1, n2) in enumerate(((RefSag(0, 0.06, -1, (0.0002,)), 1.0, GLASS_N),
                                        (RefSag(1, -0.03, -0.5, (-0.0001,)), GLASS_N, 1.0)), 1):
        point, normal = ref.hit(p, direction, 6.0)
        assert path.segments[i].end_mm == pytest.approx(point, abs=1e-9)
        assert unit(np.subtract(path.segments[i].end_mm, path.segments[i].start_mm)) == pytest.approx(direction, abs=1e-9)
        direction = ref_snell(direction, normal, n1, n2)
        p = point
    assert path.segments[-1].end_mm == pytest.approx(ref_plane(p, direction, 5.0), abs=1e-9)
