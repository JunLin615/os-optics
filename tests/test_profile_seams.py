"""Physical ownership of a circular seam, including the vertical tangent of the conic domain."""

import math

import numpy as np
import pytest

from os_optics.config import DEFAULT_NUMERICAL_CONFIG as CFG
from os_optics.contracts import CircularAperture, ProfileEdge, ProjectSnapshot, RefractInteraction, SphereSurface
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.surfaces.geometry import RimBatch, SphereBatch, intersect, intersect_candidate, sag_entry_times
from os_optics.scene.lower import lower_scene

from test_sag_surfaces import element, sag, unit


def _face(kind, *, sign=1, clear=0.8, radius=1.0):
    edge = ProfileEdge(edge=CircularAperture(radius_mm=1.0))
    if kind == "sphere":
        face = SphereSurface(surface_id="s", center_mm=(0, 0, sign * radius), cap_axis=(0, 0, -sign),
                             radius_mm=radius, aperture_radius_mm=clear, mount_margin_mm=1.5 - clear,
                             interaction=RefractInteraction(), profile_edge=edge)
    else:
        coeffs = (sign * 0.125,) if kind == "A4" else ()
        face = sag("s", c=sign / radius, coeffs=coeffs, aperture=CircularAperture(radius_mm=clear), margin=1.5 - clear)
        face = face.model_copy(update={"profile_edge": edge})
    return _lower(face)


def _lower(face):
    project = ProjectSnapshot(components=(element("E", face),))
    scene, _ = lower_scene(project, CFG, MaterialLibrary(project.materials, CFG))
    return scene.surfaces[0]


def _check(s, origins, directions, cfg=CFG):
    o = np.array(origins, dtype=float)
    d = np.array([unit(v) for v in directions])
    hit = intersect(s, o, d, cfg)
    if s.geometry == "sphere":
        caps = SphereBatch([s], separate_rims=True).times(o, d, cfg)
        table = RimBatch([s]).apply(caps.copy(), o, d, cfg)
        assert table[0].tobytes() == hit.t.tobytes()
        replay = intersect_candidate(s, o, d, cfg, cap_t=caps[0], rim_t=table[0])
        for field in ("t", "point", "normal", "inside"):
            assert getattr(replay, field).tobytes() == getattr(hit, field).tobytes()
    elif s.coefficients:
        assert np.all(sag_entry_times(s, o, d, cfg) <= hit.t)
    return hit


@pytest.mark.parametrize("kind", ["conic", "A4", "sphere"])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("clear", [0.8, 1.0])
def test_equatorial_seam_has_the_face_normal_and_aperture_in_both_directions(kind, sign, clear):
    # At x=1 the graph z = 1 - sqrt(1-x²) [+ x⁴/8] ends with a vertical tangent.
    # z = z_edge + 2(1-x) touches no other point of this graph. Mirror the whole setup for negative c.
    s = _face(kind, sign=sign, clear=clear)
    z = 1.125 if kind == "A4" else 1.0
    offsets = [0.25, -0.25, 0.46875, -0.15625]
    h = _check(s, [(1 + x, 0, sign * (z - 2*x)) for x in offsets],
               [(-1, 0, 2*sign), (1, 0, -2*sign)] * 2)
    assert h.t == pytest.approx(np.abs(offsets) * math.sqrt(5), abs=1e-14)
    np.testing.assert_allclose(h.point, [(1, 0, sign*z)] * 4, atol=1e-14, rtol=0)
    normal = 1 if kind == "sphere" else -sign
    np.testing.assert_allclose(h.normal, [(normal, 0, 0)] * 4, atol=1e-14, rtol=0)
    assert h.inside.tolist() == [clear == 1.0] * 4


@pytest.mark.parametrize("kind", ["conic", "A4", "sphere"])
def test_rays_straddling_the_equator_reach_the_correct_patch(kind):
    # The flange intercept is at x=1+delta/2, closer than the aperture tolerance to the true edge.
    # For negative delta the plane is empty there. The ray meets the nearly vertical profile instead.
    s = _face(kind, clear=1.0)
    z = 1.125 if kind == "A4" else 1.0
    delta = 1e-9
    h = _check(s, [(1.25, 0, z - 0.5 + dz) for dz in (delta, -delta)] +
               [(0.75, 0, z + 0.5 + dz) for dz in (delta, -delta)], [(-1, 0, 2)] * 2 + [(1, 0, -2)] * 2)
    assert h.inside.tolist() == [False, True, False, True]
    np.testing.assert_allclose(h.point[::2], [(1 + delta/2, 0, z)] * 2, atol=1e-14, rtol=0)
    np.testing.assert_allclose(h.point[1::2], [(1, 0, z-delta)] * 2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(h.normal[::2], [s.normal] * 2, atol=1e-14, rtol=0)
    assert np.all(np.abs(h.normal[1::2, 0]) > 0.999999)


@pytest.mark.parametrize("kind", ["conic", "A4", "sphere"])
def test_a_trimmed_profile_cannot_continue_into_the_first_fraction_of_the_flange(kind):
    # No vertical tangent here. The untrimmed height at 1+delta would exceed the actual flange height.
    s = _face(kind, clear=1.0, radius=1.25)
    z = 0.625 if kind == "A4" else 0.5
    delta = 5e-10
    h = _check(s, [(1 + delta, 0, 1), (1 + delta, 0, 0), (0.75, 0, z + delta)],
               [(0, 0, -1), (0, 0, 1), (1, 0, 0)])
    assert not h.inside[:2].any()
    np.testing.assert_allclose(h.point[:2, 2], [z, z], atol=1e-14, rtol=0)
    np.testing.assert_allclose(h.normal[:2], [s.normal] * 2, atol=1e-14, rtol=0)
    assert np.isinf(h.t[2])


@pytest.mark.parametrize("kind", ["conic", "A4", "sphere"])
def test_seam_never_overrides_a_nearer_root_or_creates_a_hit_above_the_profile(kind):
    # The chord from (0,0) to (1,z_edge) meets both the vertex and the equator.
    # Start beyond each end, at the vertex and at the seam, then skim above the entire graph.
    s = _face(kind)
    z = 1.125 if kind == "A4" else 1.0
    h = _check(s, [(x, 0, z*x) for x in (-0.25, 1.25, 0, 1)] + [(1.25, 0, z + 5e-10), (0, 0, z + 5e-10)],
               [(1, 0, z), (-1, 0, -z)] * 2 + [(-1, 0, 0), (1, 0, 0)])
    np.testing.assert_allclose(h.point[:4], [(0, 0, 0), (1, 0, z), (1, 0, z), (0, 0, 0)], atol=1e-12, rtol=0)
    assert h.inside[:4].tolist() == [True, False, False, True]
    assert np.isinf(h.t[4:]).all()


@pytest.mark.parametrize("kind", ["conic", "A4", "sphere"])
def test_one_float_past_a_fixed_coordinate_is_not_on_the_seam(kind):
    # A fixed height or radius involves no rounding from advancing along the ray.
    s = _face(kind, clear=1.0)
    z = 1.125 if kind == "A4" else 1.0
    above = np.nextafter(z, math.inf)
    outside = np.nextafter(1.0, math.inf)
    h = _check(s, [(1.25, 0, above), (1.25, 0, z), (outside, 0, 2), (1, 0, 2)],
               [(-1, 0, 0)] * 2 + [(0, 0, -1)] * 2)
    assert np.isinf(h.t[0])
    assert h.t[1:] == pytest.approx([0.25, 2 - z, 2 - z], abs=1e-14)
    assert h.inside[1:].tolist() == [True, False, True]
    assert h.normal[2] == pytest.approx(s.normal)
    assert h.normal[1, 2] == h.normal[3, 2] == 0.0


@pytest.mark.parametrize("kind", ["conic", "A4", "sphere"])
def test_passing_above_the_seam_does_not_invent_a_first_hit(kind):
    # Positive slope this time. At r=1 the ray is already above the graph, and at the
    # height of the flange it is inside the hole in the annulus. Only the far root is real.
    s = _face(kind)
    z = 1.125 if kind == "A4" else 1.0
    offset = 5e-10
    h = _check(s, [(1.25, 0, z + 0.5 + offset), (0.75, 0, z - 0.5 + offset)], [(-1, 0, -2), (1, 0, 2)])
    x, _, height = h.point[0]
    assert 0.5 < x < 0.61 and h.inside[0]
    assert height == pytest.approx(1 - math.sqrt(1 - x*x) + (z - 1)*x**4, abs=1e-12)
    assert np.isinf(h.t[1])


@pytest.mark.parametrize("kind", ["conic", "A4", "sphere"])
@pytest.mark.parametrize("radius", [1.0, 1.25])
def test_oblique_reconstruction_can_round_to_either_side_of_the_circle(kind, radius):
    s = _face(kind, clear=1.0, radius=radius)
    axial = math.sqrt(radius * radius - 1)
    z = radius - axial + (0.125 if kind == "A4" else 0)
    # Both Pythagorean triples have unit radius. The plane projections round in opposite directions.
    cases = [(4/5, 3/5, 0.25), (12/13, 5/13, 0.25), (4/5, 3/5, 3.0)]
    h = _check(s, [(1.75*u, 1.75*v, z - 0.75*m) for u, v, m in cases], [(-u, -v, m) for u, v, m in cases])
    assert h.inside.all()
    np.testing.assert_allclose(h.point, [(u, v, z) for u, v, _ in cases], atol=1e-14, rtol=0)
    orientation = 1 if kind == "sphere" else -1
    # Multiply through by the sphere's axial height to keep the normal finite at the equator.
    radial = 1 + (0.5 * axial if kind == "A4" else 0)
    normals = [orientation * unit((radial*u, radial*v, -axial)) for u, v, _ in cases]
    np.testing.assert_allclose(h.normal, normals, atol=1e-14, rtol=0)


def test_a_wide_shallow_profile_cannot_swallow_a_real_axial_clearance():
    # All sag heights lie in [0, 1e-20] mm. Both rays start above it and travel upwards.
    edge = ProfileEdge(edge=CircularAperture(radius_mm=1.0))
    face = sag("s", c=0.0, coeffs=(1e-20,), aperture=CircularAperture(radius_mm=0.8), margin=0.7)
    s = _lower(face.model_copy(update={"profile_edge": edge}))
    h = _check(s, [(1.25, 0, 1e-15), (0.75, 0, 1e-15)], [(-1, 0, 1e-15), (1, 0, 1e-15)])
    assert np.isinf(h.t).all()
