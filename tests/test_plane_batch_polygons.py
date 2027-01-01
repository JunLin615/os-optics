"""Polygon stacks must keep the per-surface aperture rule and the existing order of projections."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from os_optics.config import DEFAULT_NUMERICAL_CONFIG as CFG
from os_optics.optics import apertures
from os_optics.optics.surfaces import geometry
from os_optics.scene.model import ApertureG, InteractionG, SurfaceG

TRIANGLE = ((-2., -1.), (2., -1.), (0., 2.))
SQUARE = ((-1., -1.), (1., -1.), (1., 1.), (-1., 1.))
NOTCH = ((-2., -1.), (2., -1.), (2., 1.), (0., .25), (-2., 1.))
MASK = ApertureG("rectangle", .375, .125, .125, -.25)


def _face(region, height=0.):
    u, v, n = np.eye(3)
    return SurfaceG(surface_id="plate/f", owner_id="plate", geometry="plane", origin=np.array([0., 0., height]),
                    normal=n, u_axis=u, v_axis=v, center=np.zeros(3), radius=0.0, cap_axis=n, aperture=region,
                    mount_margin=0., medium_pos="air", medium_neg="air", interaction=InteractionG(kind="absorber"))


def _control(monkeypatch, faces):
    # Same plane projection and tie handling, only the membership operation changes.
    code = geometry._support_code
    with monkeypatch.context() as m:
        m.setattr(geometry, "_support_code", lambda r: geometry._OTHER_SHAPE if r.shape == "polygon" else code(r))
        return geometry.PlaneBatch(faces)


@pytest.mark.parametrize("aperture", [
    ApertureG("circle", .5),
    ApertureG("rectangle", .5, .5),
    ApertureG("rectangle", .5, .5, holes=(MASK,)),
    ApertureG("polygon", vertices=tuple((x / 2, y / 2) for x, y in SQUARE)),
    ApertureG("polygon", vertices=((-0.5, -0.5), (.5, -.5), (.5, .25), (.25, .5), (-.5, .5)), holes=(MASK,)),
    ApertureG("ellipse", .5, .75),
])
def test_projection_uses_the_intersection_point_at_the_tolerance_edge(aperture):
    face = replace(_face(aperture), origin=np.array([1., 0., 0.]))
    x = .900000001
    # (o.x - 1) + t*d.x lands on the upper tolerance edge, (o.x + t*d.x) - 1 just outside.
    o = np.array([[a, 0., .8] for a in (np.nextafter(x, 0.), x, np.nextafter(x, np.inf))])
    d = np.tile([.6, 0., -.8], (len(o), 1))
    cfg = CFG.model_copy(update={"aperture_edge_tol_mm": 1e-9})
    expected = geometry.intersect(face, o, d, cfg).t
    assert np.isfinite(expected).tolist() == [True, False, False]
    batch = geometry.PlaneBatch([face, _face(ApertureG("none"))])
    assert batch.times(o, d, cfg)[0].tobytes() == expected.tobytes()
    assert batch.times(o[1:2], d[1:2], cfg)[0].tobytes() == expected[1:2].tobytes()


def test_cached_direction_columns_do_not_alias_a_mutable_single_ray():
    batch = geometry.PlaneBatch([_face(ApertureG("rectangle", .25, .25))])
    o, d = np.array([[0., 0., 1.]]), np.array([[0., 0., -1.]])
    same = d.copy()
    assert batch.times(o, d, CFG).item() == 1.
    d[:] = [.6, 0., -.8]
    assert batch.times(o, same, CFG).item() == 1.
    assert np.isinf(batch.times(o, d, CFG)).all()


def test_a_notch_a_shifted_hole_and_their_boundaries_remain_distinct():
    region = ApertureG("polygon", vertices=NOTCH, holes=(MASK,))
    batch = geometry.PlaneBatch([_face(region)])
    p = np.array([[0., 1., 1.], [0., .25, 1.], [.125, -.25, 1.], [.5, -.25, 1.], [1., 0., 1.]])
    directions = np.tile([0., 0., -1.], (len(p), 1))
    with np.errstate(all="raise"):
        t = batch.times(p, directions, CFG.model_copy(update={"aperture_edge_tol_mm": 0.}))
    assert np.isfinite(t).tolist() == [[False, True, False, True, True]]


@pytest.mark.parametrize("with_hole", [True, False])
def test_stacked_edges_keep_the_same_hits_across_sizes_offsets_and_tolerances(monkeypatch, with_hole):
    faces = []
    targets = []
    for verts, offset in product((TRIANGLE, SQUARE, NOTCH), (0., .001, 1e6)):
        hole = replace(MASK, offset_u=offset + .125, offset_v=-offset - .25)
        region = ApertureG("polygon", offset_u=offset, offset_v=-offset, vertices=verts,
                           holes=(hole,) if with_hole else ())
        faces.append(_face(region))
        for x, y in (*verts, (.5, -.25), (-.25, -.25), (-.25, -.125), (0., .25), (0., -1.)):
            x, y = x + offset, y - offset
            targets.extend((a, b, 1.) for a, b in product(
                (np.nextafter(x, -np.inf), x, np.nextafter(x, np.inf)),
                (np.nextafter(y, -np.inf), y, np.nextafter(y, np.inf))))
    origin = np.array(targets)
    directions = np.tile([0., 0., -1.], (len(origin), 1))
    reference = _control(monkeypatch, faces)
    batch = geometry.PlaneBatch(faces)
    assert all(v == geometry._POLYGON for v in batch.shape)
    for tol in (0., 1e-9, .12, .125, .3, 0.):
        cfg = CFG.model_copy(update={"aperture_edge_tol_mm": tol})
        for skip in (slice(None), slice(None, 0), slice(1, 2), slice(None, None, -3)):
            a, b = origin[skip], directions[skip]
            got, expected = batch.times(a, b, cfg), reference.times(a, b, cfg)
            assert got.shape == expected.shape and got.tobytes() == expected.tobytes()


def test_mixed_stacks_do_not_treat_nonrectangular_or_multiple_openings_as_rectangles(monkeypatch):
    circle = ApertureG("circle", .15, offset_u=-.6)
    triangle = ApertureG("polygon", vertices=tuple((x * .1, y * .1) for x, y in TRIANGLE))
    regions = [ApertureG("polygon", vertices=SQUARE, holes=h)
               for h in ((), (MASK,), (circle,), (MASK, circle), (triangle,))]
    assert [geometry._support_code(a) for a in regions[2:]] == [geometry._OTHER_SHAPE] * 3
    regions.extend([ApertureG("none"), ApertureG("rectangle", 1., 1.), circle, triangle])
    rng = np.random.default_rng(29155)
    faces = []
    for i, ap in enumerate(regions * 3):
        u, v, n = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        faces.append(replace(_face(ap, i * .01), normal=n, u_axis=u, v_axis=v))
    batch, ref = geometry.PlaneBatch(faces), _control(monkeypatch, faces)
    o, d = rng.normal(size=(2, 2049, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    d[0] = faces[0].u_axis
    for a, b in [(o, d), (o + d, d), (o[::-1], -d[::-1]), (o[:0], d[:0])]:
        assert batch.times(a, b, CFG).tobytes() == ref.times(a, b, CFG).tobytes()


def test_an_edge_whose_squared_length_underflows_keeps_the_endpoint_test():
    tiny = ApertureG("polygon", vertices=((0., 0.), (1e-170, 0.), (1., 1.), (0., 1.)))
    with np.errstate(all="raise"):
        batch = geometry.PlaneBatch([_face(tiny)])
        assert batch.shape[0] == geometry._OTHER_SHAPE
        got = batch.times(np.array([[1e-150, .2, 1.]]), np.array([[0., 0., -1.]]), CFG)
    assert got.item() == 1.


def test_nonhorizontal_edges_keep_the_scalar_crossing_even_outside_the_straddle(monkeypatch):
    flat = ApertureG("polygon", vertices=((0., 0.), (1., 1e-310), (1., 2.), (0., 2.)))
    faces = [_face(flat)]
    for batch in (geometry.PlaneBatch(faces), _control(monkeypatch, faces)):
        with np.errstate(all="raise"), pytest.raises(FloatingPointError, match="overflow"):
            batch.times(np.array([[1., 1., 1.]]), np.array([[0., 0., -1.]]), CFG)


def test_polygon_batch_does_not_start_one_python_membership_per_face(monkeypatch):
    planes = [_face(ApertureG("polygon", vertices=verts, holes=holes))
              for verts, holes in product((TRIANGLE, NOTCH), ((), (MASK,)))] * 5
    batch = geometry.PlaneBatch(planes)
    monkeypatch.setattr(apertures, "inside", lambda *args: pytest.fail("unexpected scalar path"))
    with np.errstate(all="raise"):
        times = batch.times(np.array([[0., 0., 1.]]), np.array([[0., 0., -1.]]), CFG)
    assert times.shape == (20, 1) and np.all(times == 1.)
