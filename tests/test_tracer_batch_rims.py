"""The next-contact table and the selected hit agree at round walls, finite caps and their seams."""

from dataclasses import replace

import numpy as np
import pytest

from os_optics.config import DEFAULT_NUMERICAL_CONFIG as CFG
from os_optics.math.vectors import dot
from os_optics.optics.surfaces import rim
from os_optics.optics.surfaces.geometry import PlaneBatch, RimBatch, SphereBatch, intersect, intersect_candidate
from os_optics.scene.model import ApertureG, InteractionG, SurfaceG


def _round_pair(frame, shift):
    """A 1.25 mm sphere cut at r=1, held to r=2, with its back plane two mm behind the sphere centre."""
    u, v, z = frame
    center = np.array(shift, dtype=float)
    support = ApertureG("circle", 2.0)
    sphere = SurfaceG(surface_id="lens/outer", owner_id="lens", geometry="sphere", origin=center + 1.25 * z,
                      normal=z, u_axis=u, v_axis=v, center=center, radius=1.25, cap_axis=z,
                      aperture=ApertureG("circle", 0.75), aperture_radius=0.75, mount_margin=1.25,
                      medium_pos="air", medium_neg="glass", interaction=InteractionG(kind="refract"),
                      profile_edge=ApertureG("circle", 1.0))
    plane = replace(sphere, surface_id="lens/back", geometry="plane", origin=center - 2 * z, normal=-z,
                    u_axis=-u, aperture=support, aperture_radius=2.0, mount_margin=0.0, profile_edge=None)
    return (replace(sphere, walls=(rim.wall(sphere, plane, support),)),
            replace(plane, walls=(rim.wall(plane, sphere, support),)))


def _rays():
    rng = np.random.default_rng(4372)
    o = rng.uniform(-4, 4, (900, 3))
    d = rng.normal(size=o.shape)
    # Hit the wall from inside and outside, cross the cylinder twice, graze it, start on it, and miss it.
    o[:6] = [(0, 0, 0), (-3, 0, 0), (-3, 0, -3), (-3, 2, 0), (-2, 0, 0), (-3, 2.5, 0)]
    d[:6] = (1, 0, 0)
    d[2, 2] = 0.3
    # Bracket the joins using the actual aperture tolerance, including the representable points on either side.
    for j, boundary in enumerate((1 + CFG.aperture_edge_tol_mm, 2 + CFG.aperture_edge_tol_mm)):
        rows = slice(6 + 3 * j, 9 + 3 * j)
        o[rows] = (0, 0, 3)
        o[rows, 0] = np.nextafter(boundary, [0, boundary, np.inf])
        d[rows] = (0, 0, -1)
    return o, d / np.sqrt(dot(d, d))[:, None]


@pytest.mark.parametrize("mixed", [False, True])
def test_round_wall_tables_are_bit_identical_to_full_intersection_in_either_direction(mixed):
    frames = [(np.eye(3), (0, 0, 0)), (np.diag([1, -1, -1]), (0, 0, 1))]
    if mixed:
        # A rigidly tilted, translated lens and an owner with two walls share the same batch.
        frames.append((np.array([[0.8, 0, -0.6], [0, 1, 0], [0.6, 0, 0.8]]), (0.1, -0.6, 0.3)))
    pairs = [_round_pair(frame, shift) for frame, shift in frames]
    o, d = _rays()
    hit = intersect(pairs[0][0], o, d, CFG)
    assert hit.wall[:6].tolist() == [True, True, True, True, True, False]
    assert hit.point[2] == pytest.approx([2.0, 0.0, -1.5])  # Only the far cylinder root is in the slab.
    for batch_type, group in zip((SphereBatch, PlaneBatch), zip(*pairs)):
        surfaces = list(group)
        if mixed:
            first = surfaces[0]
            surfaces.append(replace(first, walls=first.walls + (replace(first.walls[0], axial_limits=None),)))
        batch = batch_type(surfaces)
        for origins, directions in ((o, d), (o + d, -d), (o[::-2], d[::-2]), (o[:1], d[:1])):
            expected = np.stack([intersect(s, origins, directions, CFG).t for s in surfaces])
            got = batch.times(origins, directions, CFG)
            assert got.shape == expected.shape and got.tobytes() == expected.tobytes()


@pytest.mark.parametrize("batch_type, row", [(SphereBatch, 0), (PlaneBatch, 1)])
def test_selected_hit_reuses_only_a_matching_unfiltered_row(batch_type, row, monkeypatch):
    s = _round_pair(np.eye(3), (0, 0, 0))[row]
    origins = np.array([(0.2, 0.0, 3.0), (1.2, 0.0, 3.0), (3.0, 0.0, 0.0)])
    directions = np.array([(0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0)])
    expected = [intersect(s, origins[:n], directions[:n], CFG) for n in (1, 3)]
    calls = []
    solve = rim.opaque_hit

    def counted(*args):
        calls.append(1)
        return solve(*args)

    monkeypatch.setattr(rim, "opaque_hit", counted)
    batch = batch_type([s])
    for n, want in zip((1, 3), expected):
        o, d = origins[:n], directions[:n]
        table = batch.times(o, d, CFG)
        table.setflags(write=False)
        cap = batch_type([s], separate_rims=True).times(o, d, CFG)[0] if batch_type is SphereBatch else None
        got = intersect_candidate(s, o, d, CFG, cap_t=cap, rim_t=table[0])
        # Only a packet that actually meets the rim needs the opaque contact and its normal.
        assert len(calls) == (0 if n == 1 else 1)
        _same_hit(got, want)


def _same_hit(got, want):
    for name in ("t", "point", "normal", "inside", "u", "v", "wall"):
        a, b = getattr(got, name), getattr(want, name)
        if b is None:
            assert a is None
        else:
            assert a.shape == b.shape and a.tobytes() == b.tobytes()


def test_a_plain_sphere_can_replay_its_exact_cap_winner_without_a_rim_row():
    sphere, _ = _round_pair(np.eye(3), (0, 0, 0))
    s = replace(sphere, walls=(), profile_edge=None, mount_margin=0.5)
    batch = SphereBatch([s], separate_rims=True)
    o, d = _rays()
    for origins, directions in ((o, d), (o + d, -d), (o[::-2], d[::-2])):
        cap = batch.times(origins, directions, CFG)[0]
        cap.setflags(write=False)
        got = intersect_candidate(s, origins, directions, CFG, cap_t=cap, rim_t=None)
        _same_hit(got, intersect(s, origins, directions, CFG))


def test_aperture_square_overflow_still_refuses_the_contact():
    sphere, plane = _round_pair(np.eye(3), (0, 0, 0))
    cfg = CFG.model_copy(update={"aperture_edge_tol_mm": 1e200})
    o, d = np.array([[0.5, 0.0, 3.0]]), np.array([[0.0, 0.0, -1.0]])
    with np.errstate(over="ignore"):
        for s, batch in ((sphere, SphereBatch), (plane, PlaneBatch)):
            with pytest.raises(OverflowError, match="square overflows"):
                intersect(s, o, d, cfg)
            with pytest.raises(OverflowError, match="square overflows"):
                batch([s]).times(o, d, cfg)


def test_a_retired_ray_cannot_create_a_finite_wall_distance():
    sphere, plane = _round_pair(np.eye(3), (0, 0, 0))
    o, d = _rays()
    o[1], o[5], d[7] = np.nan, np.inf, np.nan
    o[9, 1], d[11, 2] = -np.inf, np.inf
    o[13], d[13] = (4, 0, 0), 0.0
    with np.errstate(invalid="ignore"):
        for s, batch in ((sphere, SphereBatch), (plane, PlaneBatch)):
            got = batch([s]).times(o, d, CFG)[0]
            assert got.tobytes() == intersect(s, o, d, CFG).t.tobytes()
            assert np.isinf(got[[1, 5, 7, 9, 11, 13]]).all()


def test_a_single_rim_table_can_mix_planes_and_spheres_with_plain_and_tilted_faces():
    pair = _round_pair(np.eye(3), (0, 0, 0))
    oblique = _round_pair(np.array([[0.8, 0, -0.6], [0, 1, 0], [0.6, 0, 0.8]]), (0.1, -0.6, 0.3))
    o, d = _rays()
    spheres = [pair[0], oblique[0], replace(pair[0], walls=())]
    planes = [pair[1], oblique[1]]
    table = RimBatch([*planes, *spheres])
    for origins, directions in ((o, d), (o + d, -d)):
        caps = SphereBatch(spheres, separate_rims=True).times(origins, directions, CFG)
        flats = PlaneBatch(planes, separate_rims=True).times(origins, directions, CFG)
        faces = np.vstack([flats, caps])
        expected = np.stack([intersect(s, origins, directions, CFG).t for s in [*planes, *spheres]])
        assert (expected < faces).any()
        nearest = table.apply(faces, origins, directions, CFG)
        assert nearest.tobytes() == expected.tobytes()
        for i, sphere in enumerate(spheres):
            hit = intersect_candidate(sphere, origins, directions, CFG, cap_t=caps[i], rim_t=nearest[i + len(planes)])
            want = intersect(sphere, origins, directions, CFG)
            _same_hit(hit, want)
