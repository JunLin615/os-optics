"""Exact comparisons of rectangular openings with the original per-plane membership tests."""

from dataclasses import replace

import numpy as np
import pytest

from os_optics.config import DEFAULT_NUMERICAL_CONFIG as CFG
from os_optics.optics import apertures
from os_optics.optics.surfaces import geometry
from os_optics.scene.model import ApertureG, InteractionG, SurfaceG


def _plane(aperture, origin=(0, 0, 0), frame=None, **kwargs):
    u, v, normal = np.eye(3) if frame is None else frame
    return SurfaceG(surface_id="mask/face", owner_id="mask", geometry="plane", origin=np.asarray(origin, dtype=float),
                    normal=normal, u_axis=u, v_axis=v, center=np.zeros(3), radius=0.0, cap_axis=normal,
                    aperture=aperture, mount_margin=0.0, medium_pos="air", medium_neg="air",
                    interaction=InteractionG(kind="absorber"), **kwargs)


def _slow_batch(monkeypatch, planes):
    # Keep the batch projection order, restoring the one-call-per-surface test used for every perforated plane.
    code = geometry._support_code
    with monkeypatch.context() as patch:
        patch.setattr(geometry, "_support_code", lambda ap: geometry._OTHER_SHAPE if ap.holes else code(ap))
        return geometry.PlaneBatch(planes)


def _config(tol):
    return CFG.model_copy(update={"aperture_edge_tol_mm": tol})


def test_strict_openings_use_the_plane_frame_and_keep_the_material_on_both_rims():
    hole = ApertureG("rectangle", 0.50000000000002, 0.25, 1000.0, 0.5)
    surface = _plane(ApertureG("rectangle", 1.25, 1.0, 1000.25, 0.25, holes=(hole,)))
    # Both intended x endpoints lie between consecutive binary64 coordinates. The outer x interval
    # is [999, 1001.5]. The y rim and the masked area are tested independently of the x endpoints.
    x = [np.nextafter(999.5, 0), 999.5, 1000.5, np.nextafter(1000.5, np.inf),
         999.0, np.nextafter(999.0, 0), 1001.5, np.nextafter(1001.5, np.inf), 1000.0, 1000.0, 1000.0]
    o = np.zeros((len(x), 3))
    o[:, 0], o[:, 1], o[:, 2] = x, 0.5, 1.0
    o[-3:, 1] = (0.25, np.nextafter(0.25, 1.0), 0.75)
    d = np.broadcast_to([0., 0., -1.], o.shape)
    cfg = _config(0.0)
    t = geometry.PlaneBatch([surface]).times(o, d, cfg)[0]
    assert np.isfinite(t).tolist() == [True, False, False, True, True, False, True, False, True, False, True]
    assert t.tobytes() == geometry.intersect(surface, o, d, cfg).t.tobytes()


@pytest.mark.parametrize("mixed", [False, True])
def test_tilted_and_mixed_planes_keep_every_time_across_tolerances_and_ray_counts(monkeypatch, mixed):
    hole = ApertureG("rectangle", 0.62, 0.34, -0.11, 0.23)
    mask = ApertureG("rectangle", 1.0, 0.9, 0.07, -0.07, holes=(hole,))
    tilted = np.array([[0.8, 0., -0.6], [0., 1., 0.], [0.6, 0., 0.8]])
    planes = [_plane(mask), _plane(mask, (1.7, 2.1, -3.), tilted),
              replace(_plane(mask, (0., 0., 2.)), mount_margin=0.25),
              _plane(replace(mask, holes=(replace(hole, p1=0.5e-9, offset_u=0.),)), (0., 0., -1.)),
              _plane(mask, (1e9, -1e9, -1e8), tilted),
              _plane(mask, outline=replace(mask, p1=2.0, p2=2.0))]
    if mixed:
        circle = ApertureG("circle", 0.2)
        pair = (replace(hole, p1=0.1, offset_u=-0.4), replace(hole, p1=0.2, offset_u=0.4))
        planes[1:1] = [_plane(circle), _plane(ApertureG()), _plane(replace(mask, holes=())),
                       _plane(replace(mask, holes=pair)), _plane(replace(mask, holes=(circle,))),
                       _plane(ApertureG("ellipse", 2., 3., holes=(hole,)))]
    batch, ref = geometry.PlaneBatch(planes), _slow_batch(monkeypatch, planes)
    rng = np.random.default_rng(330)
    o = rng.uniform(-2., 2., (437, 3))
    d = rng.standard_normal(o.shape)
    d /= np.linalg.norm(d, axis=1)[:, None]
    o[-45:] += [1e9, -1e9, -1e8]
    # Each nearly parallel direction would arrive at x=0.8 if treated as a valid ray.
    eps = CFG.parallel_dot_tol
    d[:3, :2] = (1., 0.)
    d[:3, 2] = np.nextafter(eps, [0., eps, np.inf])
    o[:3] = (-0.2, 0., 0.)
    o[:3, 2] = -d[:3, 2]
    d[3:5] = (0., 0., -1.)
    o[3:5] = ((0., 0., 4.), (0.9, 0., 1.))
    for tol in (0., 1e-9, 1e-4, 0.):
        cfg = _config(tol)
        for origins, directions in ((o, d), (o + d, d), (o[:1], d[:1]), (o[:0], d[:0]), (o[::-2], -d[::-2])):
            got = batch.times(origins, directions, cfg)
            expected = ref.times(origins, directions, cfg)
            assert got.shape == expected.shape and got.tobytes() == expected.tobytes()
        table = batch.times(o, d, cfg)
        assert np.isfinite(table[0, :3]).tolist() == [False, False, True]
        assert bool(np.isfinite(table[-3, 3])) == (tol >= 0.5e-9)


def test_extreme_extent_uses_the_scalar_outer_limit_even_with_numpy_overflow_checks(monkeypatch):
    mask = ApertureG("rectangle", 1e308, 1e308, holes=(ApertureG("rectangle", 0.1, 0.1),))
    planes = [_plane(mask)]
    o, d = np.array([[0., 0., 1.]]), np.array([[0., 0., -1.]])
    with np.errstate(all="raise"):
        got = geometry.PlaneBatch(planes).times(o, d, _config(1e308))
        expected = _slow_batch(monkeypatch, planes).times(o, d, _config(1e308))
    assert got.tobytes() == expected.tobytes() and got.item() == 1.0


def test_repeated_calls_keep_just_the_current_tolerance_and_only_for_this_batch(monkeypatch):
    hole = ApertureG("rectangle", 0.5, 0.2)
    face = _plane(ApertureG("rectangle", 1., 1., holes=(hole,)))
    batch = geometry.PlaneBatch([face])
    other = geometry.PlaneBatch([replace(face, aperture=replace(face.aperture, holes=(replace(hole, p1=0.4),)))])
    count = []
    bounds = apertures.rectangular_hole_bounds

    def measured(ap, tol):
        count.append((ap.p1, tol))
        return bounds(ap, tol)

    monkeypatch.setattr(apertures, "rectangular_hole_bounds", measured)
    o = np.array([[0.45, 0., 1.]])
    d = np.array([[0., 0., -1.]])
    for _ in range(3):
        assert np.isinf(batch.times(o, d, _config(0.))).all()
        assert np.isfinite(other.times(o, d, _config(0.))).all()
    for _ in range(3):
        assert np.isfinite(batch.times(o, d, _config(0.1))).all()
    assert np.isinf(batch.times(o, d, _config(0.))).all()
    assert count == [(0.5, 0.), (0.4, 0.), (0.5, 0.1), (0.5, 0.)]
    assert geometry.PlaneBatch([]).times(o, d, CFG).shape == (0, 1)
