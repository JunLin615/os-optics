"""Certified train geometry against closed forms and dense scans written here. All dimensions are synthetic, in mm."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from decimal import Decimal, localcontext
from types import SimpleNamespace

import numpy as np
import pytest

from os_optics import ValidationRequest
from os_optics.config import NumericalConfig
from os_optics.contracts import CircularAperture, SphereSurface
from os_optics.contracts.optics import RefractInteraction
from os_optics.results.direct_pupil import direct_pupil
from os_optics.results.train_geometry import train_geometry
from os_optics.scene.model import ApertureG, FreeformG, InteractionG, SurfaceG
from os_optics._vendor.shared_contracts.common.sag_shapes import SagForm

from test_radiometry import _request, _slab, _stop
from test_sag_surfaces import sag

Z = np.array([0.0, 0.0, 1.0])
EDGE = NumericalConfig().aperture_edge_tol_mm


def _frame(normal):
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    u = np.cross([0.0, 1.0, 0.0], n)
    u /= np.linalg.norm(u)
    return n, u, np.cross(n, u)


def face(sid, z, c=0.0, *, k=0.0, coeffs=(), r=10.0, margin=0.0, edge=None, normal=Z, xy=(0.0, 0.0), radius=None, **changes):
    """A refracting face with its vertex at (x, y, z): a sag surface, or a sphere cap when ``radius`` is given."""
    n, u, v = _frame(normal)
    vertex = np.array([*xy, z], dtype=float)
    rim = None if edge is None else ApertureG("circle", edge)
    sphere = radius is not None
    return replace(SurfaceG(
        sid, "part", "sphere" if sphere else "sag", np.zeros(3) if sphere else vertex, n, u, v, vertex - (radius or 0.0) * n,
        radius or 0.0, n, ApertureG("circle", r), margin, "air", "air", InteractionG("refract"), aperture_radius=r if sphere else 0.0,
        curvature=c, conic=k, coefficients=tuple(coeffs), profile_edge=rim), **changes)


def stop(sid, z, r=5.0, *, margin=0.0, normal=Z, aperture=None, xy=(0.0, 0.0), **changes):
    n, u, v = _frame(normal)
    return SurfaceG(sid, "part", "plane", np.array([*xy, z], dtype=float), n, u, v, np.zeros(3), 0.0, np.zeros(3),
                    aperture or ApertureG("circle", r), margin, "air", "air", InteractionG("aperture_stop"), **changes)


def train(*faces, sensor=60.0, normal=Z, media=None, active=None):
    n, u, v = _frame(normal)
    image = SurfaceG("part/image", "part", "plane", np.array([0.0, 0.0, sensor]), n, u, v, np.zeros(3), 0.0, np.zeros(3), ApertureG(),
                     0.0, "air", "air", InteractionG("observe", active_aperture=active))
    media = media or tuple("glass" if i % 2 else "air" for i in range(len(faces) + 1))
    return SimpleNamespace(faces=faces, media=media, image=image, axis=Z, cfg=NumericalConfig())


def profile(c, k, coeffs, rho, edge=math.inf):
    """An independent sag, held beyond ``edge``."""
    rho = np.minimum(rho, edge)
    root = np.sqrt(np.maximum(1.0 - (1.0 + k) * c * c * rho * rho, 0.0))
    return c * rho * rho / (1.0 + root) + sum(a * rho ** (2 * i + 4) for i, a in enumerate(coeffs))


def height(s, x, y, edge=math.inf):
    """z of a sag face over global (x, y), by bisection on its implicit equation. NaN outside its aperture ``edge``."""
    lo, hi = np.full(np.shape(x), s.origin[2] - 30.0), np.full(np.shape(x), s.origin[2] + 30.0)

    def residual(z):
        p = np.stack((x - s.origin[0], y - s.origin[1], z - s.origin[2]), axis=-1)
        w = p @ s.normal
        rho = np.sqrt(np.maximum((p * p).sum(axis=-1) - w * w, 0.0))
        return w - profile(s.curvature, s.conic, s.coefficients, rho, min(edge, 1.2 * s.aperture.p1)), rho

    for _ in range(60):
        middle = 0.5 * (lo + hi)
        above = residual(middle)[0] > 0.0
        lo, hi = np.where(above, lo, middle), np.where(above, middle, hi)
    return np.where(residual(lo)[1] <= s.aperture.p1 + 1e-9, lo, np.nan)


def ring(depth, r=10.0):
    """Coefficients A4..A16 of ``depth * 16 / 0.75^6 * s^6 (1 - s)^2``, ``s = (rho / r)^2``: zero at the centre and the edge,
    ``depth`` on the ring ``rho = r sqrt(3) / 2``."""
    scale = depth * 16.0 / 0.75**6
    return (0.0, 0.0, 0.0, 0.0, scale / r**12, -2.0 * scale / r**14, scale / r**16)


def only(t, where="clear_aperture"):
    (gap,) = train_geometry(t)["gaps"]
    return gap[where]


def test_biconvex_edge_and_centre_match_circles():
    r1, r2, r, ct = 50.0, 40.0, 10.0, 6.0
    front = face("a", 0.0, radius=r1, r=r, normal=-Z)  # convex towards the object
    rear = face("b", ct, radius=r2, r=r)
    g = train_geometry(train(front, rear))
    (gap,) = g["gaps"]
    edge = ct - (r1 - math.sqrt(r1**2 - r**2)) - (r2 - math.sqrt(r2**2 - r**2))
    found = gap["clear_aperture"]
    assert gap["kind"] == "ELEMENT" and gap["status"] == "CLEAR" and gap["centre_mm"] == ct
    assert found["minimum"]["value_mm"] == pytest.approx(edge, abs=1e-13)
    assert edge - 1e-9 <= found["minimum"]["bound_mm"] <= edge + 1e-13
    assert found["minimum"]["place"] == "EDGE" and found["minimum"]["radius_mm"] == r
    assert found["edge"]["minimum"]["value_mm"] == found["edge"]["maximum"]["value_mm"] == pytest.approx(edge, abs=1e-13)
    assert found["maximum"]["value_mm"] == pytest.approx(ct, abs=1e-13) and found["maximum"]["place"] == "CENTRE"
    assert ct <= found["maximum"]["bound_mm"] <= ct + 1e-9
    points = found["minimum"]
    assert points["rear_point_mm"][2] - points["front_point_mm"][2] == pytest.approx(edge, abs=1e-13)
    assert g["summary"]["status"] == "CLEAR"


def test_meniscus_and_equal_faces():
    found = only(train(face("a", 0.0, 1 / 30), face("b", 2.0, 1 / 60)))
    edge = 2.0 - (30 - math.sqrt(800)) + (60 - math.sqrt(3500))
    assert found["minimum"]["value_mm"] == pytest.approx(edge, abs=1e-13)
    same = only(train(face("a", 0.0, 0.05, k=0.3, coeffs=(1e-5, 2e-8)), face("b", 2.0, 0.05, k=0.3, coeffs=(1e-5, 2e-8))))
    for key in ("minimum", "maximum"):
        assert same[key]["value_mm"] == 2.0 and same[key]["bound_mm"] == pytest.approx(2.0, abs=1e-12)


@pytest.mark.parametrize("key,sign", [("minimum", -1.0), ("maximum", 1.0)])
def test_interior_ring_of_an_order_16_asphere(key, sign):
    # The even terms cancel at the vertex and at the edge. Halfway out they are still 9 times smaller than on the ring.
    found = only(train(face("a", 0.0), face("b", 3.0, coeffs=ring(sign * 0.4))))
    x = found[key]
    assert x["value_mm"] == pytest.approx(3.0 + sign * 0.4, abs=2e-12)
    assert x["radius_mm"] == pytest.approx(10 * math.sqrt(0.75), abs=1e-5) and x["place"] == "INTERIOR" and x["converged"]
    assert 0.0 <= sign * (x["bound_mm"] - x["value_mm"]) <= 1.1e-9
    assert found["edge"][key]["value_mm"] == pytest.approx(3.0, abs=1e-12)
    # the vertex, the edge and the middle all miss it
    coarse = 3.0 + profile(0.0, 0.0, ring(sign * 0.4), np.array([0.0, 5.0, 10.0]))
    assert np.all(np.abs(coarse - 3.0) < 0.05)


def test_mixed_order_16_profile_against_40_digits_and_a_dense_scan():
    a = dict(c=0.045, k=-0.8, coeffs=(2e-5, -3e-7, 4e-9, -2e-11, 1e-14))
    b = dict(c=0.02, k=1.5, coeffs=(-1e-5, 5e-7, -6e-9, 2e-11, 2e-13, -4e-15, 1.2e-17))
    found = only(train(face("a", 0.0, **a), face("b", 2.0, **b)))
    rho = np.linspace(0.0, 10.0, 1_000_001)
    scan = 2.0 + profile(b["c"], b["k"], b["coeffs"], rho) - profile(a["c"], a["k"], a["coeffs"], rho)
    low, high = found["minimum"], found["maximum"]
    assert low["bound_mm"] <= scan.min() + 1e-13 and low["value_mm"] <= scan.min() + 1e-9
    assert high["bound_mm"] >= scan.max() - 1e-13 and high["value_mm"] >= scan.max() - 1e-9
    assert low["converged"] and low["value_mm"] - low["bound_mm"] < 1.1e-9
    with localcontext() as context:
        context.prec = 40

        def exact(shape, x):
            c, k = Decimal(shape["c"]), Decimal(shape["k"])
            base = c * x * x / (1 + (1 - (1 + k) * c * c * x * x).sqrt())
            return base + sum(Decimal(q) * x ** (2 * i + 4) for i, q in enumerate(shape["coeffs"]))

        for found_at in (low, high):
            at = Decimal(found_at["radius_mm"])
            assert abs(float(2 + exact(b, at) - exact(a, at) - Decimal(found_at["value_mm"]))) < 1e-13


def test_an_air_gap_that_overlaps_only_at_mid_radius_is_a_proven_conflict():
    lens = [face("a", 0.0), face("b", 2.0), face("c", 2.3, coeffs=ring(-0.4)), face("d", 6.0)]
    g = train_geometry(train(*lens))
    assert [x["kind"] for x in g["gaps"]] == ["ELEMENT", "AIR", "ELEMENT"]
    assert [x["status"] for x in g["gaps"]] == ["CLEAR", "OVERLAP", "CLEAR"]
    (conflict,) = g["summary"]["proven_conflicts"]
    assert conflict["surface_ids"] == ["b", "c"] and conflict["kind"] == "AIR"
    assert conflict["evidence"]["value_mm"] == pytest.approx(-0.1, abs=1e-12)
    assert conflict["evidence"]["radius_mm"] == pytest.approx(10 * math.sqrt(0.75), abs=1e-5)
    air = g["gaps"][1]
    assert air["centre_mm"] == pytest.approx(0.3) and air["clear_aperture"]["edge"]["minimum"]["value_mm"] == pytest.approx(0.3)
    # immersed: air between glasses is a gap, and so is the medium that surrounds the train
    immersed = train_geometry(train(*lens[:3], media=("water", "air", "water", "water")))
    assert [x["kind"] for x in immersed["gaps"]] == ["AIR", "AIR"]


def test_contact_is_neither_clear_nor_a_conflict():
    ring_contact = train_geometry(train(face("a", 0.0), face("b", 0.4, coeffs=ring(-0.4))))
    vertex_contact = train_geometry(train(face("a", 0.0, -0.02), face("b", 0.0, 0.02)))
    crossed = train_geometry(train(face("a", 0.0, -0.02), face("b", -1e-8, 0.02)))
    for g in (ring_contact, vertex_contact):
        assert g["gaps"][0]["status"] == "TOUCHING" and not g["summary"]["proven_conflicts"] and not g["summary"]["unresolved"]
        assert abs(g["gaps"][0]["clear_aperture"]["minimum"]["value_mm"]) <= EDGE
    assert crossed["gaps"][0]["status"] == "OVERLAP"
    # tilting one vertex about the contact: 0.02 rho^2 - 1e-3 x falls to -1e-6 / 0.08 beside it
    tilted = train_geometry(train(face("a", 0.0, -0.02), face("b", 0.0, 0.02, normal=(1e-3, 0.0, 1.0))))
    assert tilted["gaps"][0]["status"] == "OVERLAP"
    low = tilted["gaps"][0]["clear_aperture"]["minimum"]
    assert low["bound_mm"] <= -1.25e-5 * (1 - 1e-4) and low["value_mm"] == pytest.approx(-1.25e-5, rel=0.51)
    assert low["value_mm"] - low["bound_mm"] <= 0.5 * abs(low["value_mm"]) + 1e-12
    level = train_geometry(train(face("a", 0.0, -0.02), face("b", 0.0, 0.02, normal=(1e-8, 0.0, 1.0))))
    assert level["gaps"][0]["status"] == "TOUCHING" and not level["gaps"][0]["measured_along"] == "COMMON_AXIS"


def test_a_cemented_interface_is_one_face_between_two_elements():
    g = train_geometry(train(face("a", 0.0, 0.02), face("b", 5.0, -0.03), face("c", 7.0, -0.01), media=("air", "crown", "flint", "air")))
    assert [(x["kind"], x["medium"], x["centre_mm"]) for x in g["gaps"]] == [("ELEMENT", "crown", 5.0), ("ELEMENT", "flint", 2.0)]


def _scan(a, b, steps=401):
    """Dense lateral scan of the separation over the points both apertures contain."""
    reach = max(a.aperture.p1, b.aperture.p1)
    x, y = np.meshgrid(np.linspace(-reach, reach, steps), np.linspace(-reach, reach, steps))
    gap = height(b, x, y) - height(a, x, y)
    phi = np.linspace(0.0, 2 * math.pi, 8001)
    rims = []
    for s, other in ((a, b), (b, a)):  # the rims themselves, which a square grid misses
        r = s.aperture.p1
        ring3 = (s.origin + r * np.cos(phi)[:, None] * s.u_axis + r * np.sin(phi)[:, None] * s.v_axis
                 + profile(s.curvature, s.conic, s.coefficients, r) * s.normal)
        z = height(other, ring3[:, 0], ring3[:, 1])
        rims.append((z - ring3[:, 2]) * (1.0 if s is a else -1.0))
    edge = np.concatenate(rims)
    return np.concatenate((gap.ravel(), edge)), edge


@pytest.mark.parametrize("tilt,offset,coeffs", [
    ((0.004, -0.002), (0.05, 0.02), ()),
    ((0.03, 0.01), (-0.4, 0.3), (2e-5, -4e-7, 2e-9)),
    ((0.0, 0.0), (3.0, 0.0), ()),
    ((2e-5, 0.0), (0.0, 1e-4), ring(-0.4, 9.0)),
    ((0.15, 0.0), (0.0, 6.0), (1e-5,)),
])
def test_tilted_and_decentred_pairs_against_a_dense_scan(tilt, offset, coeffs):
    a = face("a", 0.0, 0.03, k=-0.5, r=10.0)
    b = face("b", 2.5, 0.012, k=0.4, coeffs=coeffs, r=9.0, normal=(*tilt, 1.0), xy=offset)
    found = only(train(a, b))
    scan, edge = _scan(a, b)
    for key, sign in (("minimum", 1.0), ("maximum", -1.0)):
        for part, values in ((found, scan), (found["edge"], edge)):
            x = part[key]
            reference = np.nanmin(sign * values)
            assert x["converged"], (key, x)
            assert sign * x["bound_mm"] <= reference + 1e-11  # bisection and rims are good to 1e-12
            assert sign * x["value_mm"] <= reference + 1.1e-5
            # the scan has no point below the true extremum, and its own spacing of 0.05 mm limits how close it comes
            assert sign * x["value_mm"] >= reference - 5e-4
    p, q = (np.array(found["minimum"][key]) for key in ("front_point_mm", "rear_point_mm"))
    assert q - p == pytest.approx([0.0, 0.0, found["minimum"]["value_mm"]], abs=1e-12)
    assert height(b, q[0], q[1]) == pytest.approx(q[2], abs=1e-9) and height(a, p[0], p[1]) == pytest.approx(p[2], abs=1e-9)


def test_a_tilted_rigid_element_keeps_its_thickness():
    n, _, _ = _frame((0.05, 0.02, 1.0))
    straight = only(train(face("a", 0.0, 0.02), face("b", 4.0, -0.02, coeffs=ring(-0.4))))
    at = 4.0 * n
    b = face("b", at[2], -0.02, coeffs=ring(-0.4), normal=n, xy=at[:2])
    (gap,) = train_geometry(train(face("a", 0.0, 0.02, normal=n), b))["gaps"]
    assert gap["measured_along"] == "COMMON_AXIS" and gap["direction"] == pytest.approx(n)
    assert gap["clear_aperture"]["minimum"]["value_mm"] == pytest.approx(straight["minimum"]["value_mm"], abs=1e-12)
    assert gap["clear_aperture"]["minimum"]["radius_mm"] == pytest.approx(straight["minimum"]["radius_mm"], abs=1e-6)


def test_bounds_hold_for_many_random_coaxial_profiles():
    rng = np.random.default_rng(20261223)
    rho = np.linspace(0.0, 1.0, 20001)
    interior = 0
    for _ in range(300):
        r = 10.0 ** rng.uniform(-0.3, 1.7)
        shapes = []
        for _side in range(2):
            c = rng.uniform(-0.9, 0.9) / r
            k = rng.uniform(-3.0, 0.23)
            powers = 2 * np.arange(rng.integers(0, 9)) + 4
            shapes.append((c, k, tuple(rng.normal(size=len(powers)) * 0.1 * r / r**powers.astype(float))))
        z = 0.2 * r * rng.random()
        a, b = (face(name, at, s[0], k=s[1], coeffs=s[2], r=r) for name, at, s in zip("ab", (0.0, z), shapes, strict=True))
        found = only(train(a, b))
        scan = z + profile(*shapes[1], r * rho) - profile(*shapes[0], r * rho)
        rounding = 1e-13 * r
        low, high = found["minimum"], found["maximum"]
        assert low["converged"] and high["converged"]
        assert low["bound_mm"] <= scan.min() + rounding and low["value_mm"] <= scan.min() + 1e-9
        assert high["bound_mm"] >= scan.max() - rounding and high["value_mm"] >= scan.max() - 1e-9
        assert low["value_mm"] >= scan.min() - 1e-4 * r and low["bound_mm"] <= low["value_mm"]
        assert (found["status"] == "OVERLAP") == (scan.min() < -EDGE) or abs(scan.min()) < 1e-6
        interior += low["place"] == "INTERIOR"
    assert interior > 40


def test_bounds_hold_for_random_tilted_pairs():
    rng = np.random.default_rng(7)
    for _ in range(40):
        a, b = (face(name, z, rng.uniform(-0.05, 0.05), k=rng.uniform(-2, 1), coeffs=rng.normal(size=4) * 0.2 / 10.0 ** np.array([4, 6, 8, 10]),
                     r=rng.uniform(5, 10), normal=(*rng.normal(size=2) * 10.0 ** rng.uniform(-5, -1.3), 1.0), xy=rng.normal(size=2) * 0.2)
                for name, z in (("a", 0.0), ("b", 1.0)))
        found = only(train(a, b))
        scan = _scan(a, b, 121)[0]
        assert found["minimum"]["converged"] and found["maximum"]["converged"]
        assert found["minimum"]["bound_mm"] <= np.nanmin(scan) + 1e-11 and found["minimum"]["value_mm"] <= np.nanmin(scan) + 1.1e-5
        assert found["maximum"]["bound_mm"] >= np.nanmax(scan) - 1e-11 and found["maximum"]["value_mm"] >= np.nanmax(scan) - 1.1e-5


def test_the_flange_beyond_the_clear_aperture_limits_the_rear_clearance():
    # Concave towards the sensor: the profile reaches 1.010 mm behind the vertex at 10 mm, and holds that to the 13 mm mount.
    last = face("b", 4.0, 0.02, r=8.0, margin=5.0, edge=10.0)
    g = train_geometry(train(face("a", 0.0), last, sensor=20.0))
    rear = g["rear_clearance"]
    sag10 = 50.0 - math.sqrt(2400.0)
    assert rear["vertex_back_distance_mm"] == 16.0 and rear["vertex_surface_id"] == "b" and rear["status"] == "CLEAR"
    assert rear["minimum"]["value_mm"] == pytest.approx(16.0 - sag10, abs=1e-13) and rear["minimum"]["surface_id"] == "b"
    assert rear["minimum"]["radius_mm"] >= 10.0 - 1e-6 and 0.0 <= rear["minimum"]["value_mm"] - rear["minimum"]["bound_mm"] < 1e-9
    whole = g["gaps"][0]["mechanical_support"]  # only common to 10 mm: the front face has no mount ring
    assert whole["edge"]["minimum"]["radius_mm"] == 10.0
    # a tilted sensor meets the flange first, at its outer rim on the side that leans towards it
    tilt = 0.05
    tilted = train_geometry(train(face("a", 0.0), last, sensor=20.0, normal=(tilt, 0.0, 1.0)))["rear_clearance"]
    assert tilted["minimum"]["value_mm"] == pytest.approx(16.0 - sag10 - 13.0 * tilt, abs=1e-12)
    assert tilted["minimum"]["point_mm"] == pytest.approx([13.0, 0.0, 4.0 + sag10]) and tilted["vertex_back_distance_mm"] == 16.0


def test_rear_clearance_of_a_tilted_curved_face_matches_a_dense_scan():
    last = face("b", 4.0, 0.03, k=0.2, coeffs=(-3e-5, 1e-7), r=9.0, normal=(0.04, -0.03, 1.0), xy=(0.2, 0.1))
    t = train(face("a", 0.0), last, sensor=20.0, normal=(-0.02, 0.05, 1.0))
    rear = train_geometry(t)["rear_clearance"]["minimum"]
    rho, phi = np.meshgrid(np.linspace(0, 9, 1001), np.linspace(0, 2 * math.pi, 1441))
    p = (last.origin + (rho * np.cos(phi))[..., None] * last.u_axis + (rho * np.sin(phi))[..., None] * last.v_axis
         + profile(last.curvature, last.conic, last.coefficients, rho)[..., None] * last.normal)
    distance = (t.image.origin - p) @ t.image.normal / t.image.normal[2]
    assert rear["bound_mm"] <= distance.min() + 1e-12 and distance.min() - 1e-4 <= rear["value_mm"] <= distance.min() + 1e-9
    assert (t.image.origin - np.array(rear["point_mm"])) @ t.image.normal / t.image.normal[2] == pytest.approx(rear["value_mm"], abs=1e-12)


def test_track_length_names_its_reference_points():
    # A mount flange 2.02 mm in front of the first vertex, and a stop plate farther out still.
    front = face("a", 0.0, -0.04, r=8.0, margin=2.0)
    g = train_geometry(train(stop("s", -3.0, 5.0, margin=4.0), front, face("b", 4.0), sensor=30.0, media=("air", "air", "glass", "air")))
    track = g["track_length"]
    assert track["first_vertex_mm"] == 30.0 and track["first_vertex_surface_id"] == "a"
    assert track["front_most_refracting_point"]["value_mm"] == pytest.approx(30.0 + 25.0 - math.sqrt(525.0), abs=1e-12)
    assert track["front_most_point"] == {**track["front_most_point"], "value_mm": 33.0, "surface_id": "s"}


def test_glass_behind_the_sensor_plane():
    lens = face("a", 0.0), face("b", 4.0, 0.03)
    inside = train_geometry(train(*lens, sensor=5.0))
    assert inside["rear_clearance"]["status"] == "OVERLAP"
    assert inside["summary"]["proven_conflicts"][0]["kind"] == "SENSOR_PLANE"
    # beside a 2 mm die only the plane is crossed, which proves nothing about the die
    beside = train_geometry(train(*lens, sensor=5.0, active=ApertureG("circle", 2.0)))
    assert not beside["summary"]["proven_conflicts"] and beside["summary"]["status"] == "UNRESOLVED"
    assert beside["summary"]["unresolved"][0]["kind"] == "SENSOR_PLANE"


def test_hemisphere_is_valid_and_vertical_at_its_equator():
    g = train_geometry(train(face("a", 0.0, radius=5.0, r=5.0, normal=-Z), face("b", 7.0, r=6.0)))
    row = g["surface_validity"][0]
    assert row["status"] == "VALID" and row["clear_aperture"]["smallest_radicand"] == 0.0
    assert row["clear_aperture"]["steepest_slope"]["value_deg"] == 90.0
    low = g["gaps"][0]["clear_aperture"]["minimum"]
    assert low["value_mm"] == pytest.approx(2.0, abs=1e-12) and low["radius_mm"] == 5.0
    assert 1.999999 < low["bound_mm"] <= 2.0  # sqrt(eps) R is all that a radicand of zero determines
    tilted = train_geometry(train(face("a", 0.0, radius=5.0, r=5.0, normal=-Z), face("b", 7.0, r=6.0, normal=(0.01, 0, 1))))
    assert tilted["gaps"][0]["status"] == "UNRESOLVED" and "steep" in tilted["gaps"][0]["clear_aperture"]["reason"]
    json.dumps(tilted, allow_nan=False)


def test_a_profile_that_ends_inside_its_aperture_is_reported_not_raised():
    clear = train_geometry(train(face("a", 0.0, 0.125, r=10.0), face("b", 9.0)))
    row = clear["surface_validity"][0]
    assert row["status"] == "INVALID" and not row["clear_aperture"]["defined"] and row["domain_radius_mm"] == 8.0
    assert row["clear_aperture"]["smallest_radicand"] == pytest.approx(1 - 100 / 64) and "8 mm" in row["reason"]
    low = clear["gaps"][0]["clear_aperture"]["minimum"]
    assert clear["gaps"][0]["status"] == "UNRESOLVED" and low["bound_mm"] is None and low["value_mm"] == pytest.approx(1.0)
    assert clear["summary"]["status"] == "INVALID_SURFACE" and not clear["summary"]["proven_conflicts"]
    ring_only = train_geometry(train(face("a", 0.0, 0.125, r=7.0, margin=2.0), face("b", 9.0, r=9.0)))
    assert ring_only["surface_validity"][0]["clear_aperture"]["defined"] and not ring_only["surface_validity"][0]["mechanical_support"]["defined"]
    assert ring_only["gaps"][0]["clear_aperture"]["status"] == "CLEAR" and ring_only["gaps"][0]["status"] == "UNRESOLVED"
    # an attained overlap is a conflict whether or not the rest of the profile exists
    crossing = train_geometry(train(face("a", 0.0, 0.125, r=10.0), face("b", 5.0)))
    assert crossing["summary"]["status"] == "CONFLICT" and crossing["summary"]["invalid_surfaces"]


def test_unsupported_faces_are_named():
    lens = face("a", 0.0), face("b", 4.0), face("c", 8.0)
    for change, word in ((dict(cylindrical=True), "cylindrical"), (dict(linear=0.1), "axicon"),
                         (dict(aperture=ApertureG("rectangle", 4.0, 3.0)), "circle"), (dict(curvature=math.nan), "finite")):
        g = train_geometry(train(lens[0], replace(lens[1], **change), lens[2]))
        json.dumps(g, allow_nan=False)
        assert g["surface_validity"][1]["status"] == "UNSUPPORTED" and word in g["surface_validity"][1]["reason"]
        assert [x["status"] for x in g["gaps"]] == ["UNRESOLVED", "UNRESOLVED"] and word in g["gaps"][0]["clear_aperture"]["reason"]
        assert g["summary"]["status"] == "UNRESOLVED" and g["rear_clearance"]["minimum"]["bound_mm"] is None
    outline = train_geometry(train(lens[0], replace(lens[1], outline=ApertureG("rectangle", 12.0, 12.0))))
    assert outline["gaps"][0]["clear_aperture"]["status"] == "CLEAR" and outline["gaps"][0]["status"] == "UNRESOLVED"


def test_slopes_and_turning_points():
    r = 10.0
    # h = 1e-3 rho^4 - 1e-5 rho^6 / 1.5: h' = 4e-3 rho^3 (1 - rho^2 / 100) is largest at rho^2 = 60 and turns at 10
    g = train_geometry(train(face("a", 0.0, coeffs=(1e-3, -1e-5 / 1.5), r=11.0), face("b", 30.0, 0.05, r=r)))
    first, second = g["surface_validity"]
    slope = first["clear_aperture"]["steepest_slope"]
    tangent = max(4e-3 * 60**1.5 * 0.4, abs(4e-3 * 11**3 * (1 - 1.21)))
    assert slope["value_deg"] == pytest.approx(math.degrees(math.atan(tangent)), abs=1e-7)
    assert 0.0 <= slope["bound_deg"] - slope["value_deg"] < 1e-6
    assert first["turning_points"]["complete"] and first["turning_points"]["radii_mm"] == pytest.approx([10.0], abs=1e-9)
    assert (first["polynomial_terms"], first["highest_order"], second["highest_order"]) == (2, 6, 2)
    assert second["turning_points"] == {"radii_mm": [], "complete": True}
    assert second["clear_aperture"]["steepest_slope"]["value_deg"] == pytest.approx(30.0, abs=1e-10)
    assert second["clear_aperture"]["smallest_radicand"] == pytest.approx(0.75)
    waves = train_geometry(train(face("a", 0.0, 1e-3, coeffs=ring(-0.4)), face("b", 5.0)))["surface_validity"][0]["turning_points"]
    x = np.linspace(1e-3, 10.0, 200001)
    y = np.gradient(profile(1e-3, 0.0, ring(-0.4), x), x)
    crossings = x[1:-2][(y[1:-2] > 0) != (y[2:-1] > 0)]
    assert waves["complete"] and waves["radii_mm"] == pytest.approx(crossings, abs=1e-3) and len(crossings) == 2


def test_stop_opening_and_plate():
    # The convex rear vertex reaches 0.5 mm through the opening. Its plate still clears the glass behind it.
    first, second = face("a", 0.0), face("b", 4.0, -0.05, r=8.0)
    s = stop("s", 3.5, 5.0, margin=3.0)
    g = train_geometry(train(first, s, second, media=("air", "glass", "glass", "air")))
    assert [x["stop_surface_id"] for x in g["stops"]] == ["s", "s"]
    before, after = g["stops"]
    assert before["opening"]["status"] == before["status"] == "CLEAR" and before["centre_mm"] == 3.5
    sag5 = 20 - math.sqrt(375)
    assert after["opening"]["status"] == "CROSSES_OPENING" and after["opening"]["minimum"]["value_mm"] == pytest.approx(0.5 - sag5)
    assert after["plate"]["maximum"]["value_mm"] == pytest.approx(0.5 - sag5) and after["status"] == "OVERLAP"
    assert g["summary"]["proven_conflicts"][0]["kind"] == "STOP_PLATE"
    # reversed curvature: the vertex passes the plane while the plate stays in front of the glass
    poking = train_geometry(train(stop("s", 0.2, 5.0, margin=3.0), face("a", 0.0, 0.05, r=8.0), face("b", 6.0), media=("air", "air", "glass", "air")))
    (gap,) = poking["stops"]
    assert gap["opening"]["status"] == "CROSSES_OPENING" and gap["opening"]["minimum"]["value_mm"] == pytest.approx(-0.2)
    assert gap["plate"]["minimum"]["value_mm"] == pytest.approx(sag5 - 0.2) and gap["plate"]["minimum"]["place"] == "INNER_EDGE"
    assert gap["status"] == "CLEAR" and poking["summary"]["status"] == "CLEAR"
    bare = train_geometry(train(stop("s", 0.2, 5.0), face("a", 0.0, 0.05, r=8.0)))
    assert bare["stops"][0]["status"] == "NOT_APPLICABLE" and bare["summary"]["status"] == "CLEAR"


def test_obscurations_and_shaped_stops_are_stated():
    aperture = ApertureG("rectangle", 3.0, 2.0)
    outline = ApertureG("circle", 8.0)
    central = replace(face("a", 0.0), aperture=ApertureG("circle", 10.0, obstruction=2.0))
    lens = central, face("b", 5.0, 0.02), face("c", 9.0)
    for normal in (Z, (0.01, 0.0, 1.0)):
        s = stop("s", 4.5, aperture=aperture, outline=outline, normal=normal)
        g = train_geometry(train(lens[0], s, *lens[1:], media=("air", "glass", "glass", "air", "air")))
        json.dumps(g, allow_nan=False)
        assert g["obscuration"]["central"] == [
            {"surface_id": "a", "role": "REFRACTING", "radius_mm": 2.0, "clear_radius_mm": 10.0, "area_fraction": pytest.approx(0.04)}]
        assert [x["surface_id"] for x in g["obscuration"]["noncircular_or_decentred"]] == ["s"]
        after = g["stops"][1]
        # the enclosing disc bounds the plate from below, samples of the plate itself attain a value
        assert after["plate"]["minimum"]["bound_mm"] <= after["plate"]["minimum"]["value_mm"]
        assert after["status"] == "CLEAR"
        if normal is Z:
            assert after["opening"]["minimum"]["value_mm"] == pytest.approx(0.5)
            assert after["plate"]["minimum"]["value_mm"] == pytest.approx(0.5 + 50 - math.sqrt(2496), abs=1e-3)
            assert after["plate"]["maximum"]["value_mm"] == pytest.approx(0.5 + 50 - math.sqrt(2436), abs=1e-9)


@pytest.mark.parametrize("tilt", [0.0, 0.002])
def test_mounts_can_meet_outside_a_smaller_face_between_them(tilt):
    # Consecutive gaps are clear inside 5 mm. Beyond it the first rear face bends back through the last one.
    lens = [face("a", 0.0, r=12.0), face("b", 3.0, 0.04, r=12.0), face("c", 5.0, 0.04, r=5.0), face("d", 6.0, r=12.0, normal=(tilt, 0.0, 1.0))]
    g = train_geometry(train(*lens))
    assert [x["status"] for x in g["gaps"]] == ["CLEAR"] * 3
    (outside,) = [x for x in g["nonadjacent"] if x["status"] == "OVERLAP"]
    assert (outside["front_surface_id"], outside["rear_surface_id"], outside["outside_surface_id"]) == ("b", "d", "c")
    expected = 3.0 - (25 - math.sqrt(625 - 144))
    assert outside["mechanical_support"]["minimum"]["value_mm"] == pytest.approx(expected - 12 * tilt, abs=2e-4)
    assert [x["kind"] for x in g["summary"]["proven_conflicts"]] == ["NONADJACENT"]


def test_flanges_of_a_tilted_pair_against_a_dense_scan():
    a = face("a", 0.0, 0.03, r=8.0, margin=3.0, edge=9.0)
    b = face("b", 3.0, 0.01, r=8.0, margin=3.0, edge=8.5, normal=(0.01, 0.005, 1.0), xy=(0.1, -0.2))
    found = only(train(a, b), "mechanical_support")
    x, y = np.meshgrid(np.linspace(-11, 11, 401), np.linspace(-11, 11, 401))
    whole = [replace(s, aperture=ApertureG("circle", 11.0)) for s in (a, b)]
    gap = height(whole[1], x, y, 8.5) - height(whole[0], x, y, 9.0)
    for key, sign in (("minimum", 1.0), ("maximum", -1.0)):
        reference = np.nanmin(sign * gap)
        assert found[key]["converged"] and sign * found[key]["bound_mm"] <= reference + 1e-11
        assert reference - 5e-3 <= sign * found[key]["value_mm"] <= reference + 1.1e-5
    # the common rim runs along both outlines, 11 mm in each face's own plane
    phi = np.linspace(0, 2 * math.pi, 20001)
    rim = []
    for s, other, edge, sign in ((*whole, 9.0, 1.0), (*whole[::-1], 8.5, -1.0)):
        p = (s.origin + 11 * np.cos(phi)[:, None] * s.u_axis + 11 * np.sin(phi)[:, None] * s.v_axis
             + profile(s.curvature, s.conic, s.coefficients, edge) * s.normal)
        rim.append(sign * (height(other, p[:, 0], p[:, 1], 17.5 - edge) - p[:, 2]))
    for key, sign in (("minimum", 1.0), ("maximum", -1.0)):
        reference = np.nanmin(sign * np.concatenate(rim))
        x = found["edge"][key]
        assert sign * x["bound_mm"] <= reference + 1e-11 and sign * x["value_mm"] == pytest.approx(reference, abs=1.1e-5)


def _numbers(x, path=""):
    if isinstance(x, dict):
        for key, value in x.items():
            if not key.endswith("point_mm") and key not in ("axis", "direction", "bound_mm", "bound_deg"):
                yield from _numbers(value, f"{path}/{key}")
    elif isinstance(x, list):
        for i, value in enumerate(x):
            yield from _numbers(value, f"{path}/{i}")
    else:
        yield path, x


def test_a_rigid_motion_of_the_scene_changes_nothing():
    t = train(face("a", 0.0, 0.03, coeffs=(1e-5,), margin=1.0, edge=10.5), stop("s", 5.0, 4.0, margin=5.0),
              face("b", 6.0, -0.02, normal=(0.01, 0.0, 1.0), xy=(0.1, 0.0)), face("c", 8.0, radius=40.0, r=9.0),
              sensor=30.0, normal=(0.02, 0.01, 1.0), media=("air", "glass", "glass", "air", "glass"))
    angle = np.array([0.3, -0.5, 0.7])
    kx = np.array([[0, -angle[2], angle[1]], [angle[2], 0, -angle[0]], [-angle[1], angle[0], 0]])
    s, theta = kx / np.linalg.norm(angle), np.linalg.norm(angle)
    turn = np.eye(3) + math.sin(theta) * s + (1 - math.cos(theta)) * s @ s
    shift = np.array([12.0, -7.0, 31.0])

    def move(x):
        return replace(x, origin=turn @ x.origin + shift, center=turn @ x.center + shift, normal=turn @ x.normal, u_axis=turn @ x.u_axis,
                       v_axis=turn @ x.v_axis, cap_axis=turn @ x.cap_axis)

    moved = SimpleNamespace(faces=tuple(map(move, t.faces)), media=t.media, image=move(t.image), axis=turn @ t.axis, cfg=t.cfg)
    before, after = dict(_numbers(train_geometry(t))), dict(_numbers(train_geometry(moved)))
    assert before.keys() == after.keys()
    for key, value in before.items():
        if isinstance(value, float):
            # a location is as soft as the square root of the 1e-5 mm its value is known to
            assert after[key] == pytest.approx(value, abs=0.2 if key.endswith("radius_mm") else 1.1e-5), key
        elif not key.endswith("place"):
            assert after[key] == value, key


def test_a_lowered_train_from_the_direct_pupil():
    ball = SphereSurface(surface_id="front", center_mm=(0.0, 0.0, 40.0), radius_mm=40.0, cap_axis=(0.0, 0.0, -1.0), aperture_radius_mm=8.0,
                         mount_margin_mm=1.0, medium_negative="glass", interaction=RefractInteraction())
    back = sag("back", z=4.0, c=-0.02, coeffs=(1e-5,), neg="glass", aperture=CircularAperture(radius_mm=8.0), margin=1.0)
    aperture = dict(_stop(6.0), origin_mm=[0, 0, 5.0])
    request = ValidationRequest.model_validate(_request(ball.model_dump(), back.model_dump(), aperture,
                                                        materials=_slab(alpha=0)["project"]["materials"], distance=30.0))
    g = train_geometry(direct_pupil(request, "image", 90.0, None))
    assert json.loads(json.dumps(g, allow_nan=False)) == g
    (gap,) = g["gaps"]
    assert gap["kind"] == "ELEMENT" and gap["medium"] == "glass"
    for part, r in (("clear_aperture", 8.0), ("mechanical_support", 9.0)):
        expected = 4.0 + profile(-0.02, 0.0, (1e-5,), r) - (40 - math.sqrt(1600 - r * r))
        assert gap[part]["minimum"]["value_mm"] == pytest.approx(expected, abs=1e-12)
    assert g["track_length"]["first_vertex_mm"] == pytest.approx(30.0) and g["rear_clearance"]["vertex_back_distance_mm"] == pytest.approx(26.0)
    assert g["summary"]["status"] == "CLEAR" and len(g["stops"]) == 1


# -------------------------------------------------------------------------------- steep rims, wide plates, any orientation


@pytest.mark.parametrize("outer, inner, share, tilt, gap", [
    (20.0, 10.0, 0.99, 0.1, 1e-4), (12.0, 10.0, 0.99, 0.05, 3e-5), (12.0, 10.0, 0.94, 0.15, 3e-5), (12.0, 10.0, 0.999, 0.02, 1e-4)])
def test_a_steep_tilted_rim_that_clears_its_neighbour_is_never_an_overlap(outer, inner, share, tilt, gap):
    # Two spheres touch at the rim of the inner, tilted one and are then moved apart by ``gap`` along z.
    polar = math.asin(share) - tilt
    centre = inner * np.array([math.sin(tilt), math.cos(tilt)])
    touch = centre + inner * np.array([math.sin(polar), -math.cos(polar)])
    middle = touch - outer * np.array([math.sin(polar), -math.cos(polar)])
    front = face("a", middle[1] - outer - gap, 1.0 / outer, r=min(0.9999 * outer, abs(touch[0] - middle[0]) * 1.02), xy=(middle[0], 0.0))
    rear = face("b", 0.0, 1.0 / inner, r=share * inner, normal=(math.sin(tilt), 0.0, math.cos(tilt)))
    row, = train_geometry(train(front, rear))["gaps"]
    least = row["clear_aperture"]["minimum"]
    assert least["value_mm"] == pytest.approx(gap, abs=1e-6) and least["bound_mm"] <= gap
    assert row["status"] != "OVERLAP"
    x, y, z = least["rear_point_mm"]
    assert math.dist((x, y, z), (centre[0], 0.0, centre[1])) == pytest.approx(inner, abs=1e-10)


def test_a_wide_stop_plate_is_checked_against_a_wider_element_behind_a_small_one():
    small = face("a", 1.0, 0.02, r=4.0), face("b", 2.5, -0.02, r=4.0)
    wide = face("c", 4.0, -1.0 / 15.0, r=12.0), face("d", 6.0, -1.0 / 16.0, r=12.0)
    media = ("air", "air", "glass", "air", "glass", "air")
    doc = train_geometry(train(stop("s", 0.0, 3.0, margin=9.0), *small, *wide, media=media))
    found, = [row for row in doc["nonadjacent"] if row["status"] == "OVERLAP"]
    assert (found["front_surface_id"], found["rear_surface_id"], found["outside_surface_id"]) == ("s", "c", "a")
    assert found["mechanical_support"]["minimum"]["value_mm"] == pytest.approx(4.0 - (15.0 - math.sqrt(225.0 - 144.0)), abs=1e-9)
    assert doc["summary"]["status"] == "CONFLICT"
    narrow = train_geometry(train(stop("s", 0.0, 3.0, margin=5.0), *small, *wide, media=media))
    assert narrow["summary"]["status"] == "CLEAR"


def test_a_rigid_rotation_of_the_whole_train_changes_no_clearance():
    tilt = math.radians(0.3)
    parts = [face("a", 0.0, 0.05, r=5.0), face("b", 3.0, -0.04, r=5.0),
             face("c", 4.0, -0.03, k=-1.0, coeffs=(1e-5, -2e-8), r=5.4, normal=(math.sin(tilt), 0.0, math.cos(tilt)), xy=(0.03, 0.0)),
             face("d", 6.0, 0.02, r=5.4, normal=(math.sin(tilt), 0.0, math.cos(tilt)), xy=(0.03, 0.0))]
    plain = train(*parts)
    expected = [row["mechanical_support"]["minimum"]["value_mm"] for row in train_geometry(plain)["gaps"]]
    for seed in range(12):
        turn, triangle = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
        turn = turn * np.sign(np.diag(triangle))
        turn[:, 0] *= np.sign(np.linalg.det(turn))

        def turned(s):
            return replace(s, **{name: turn @ getattr(s, name) for name in ("origin", "normal", "u_axis", "v_axis", "center", "cap_axis")})

        moved = SimpleNamespace(faces=tuple(turned(s) for s in parts), media=plain.media, image=turned(plain.image), axis=turn @ Z, cfg=plain.cfg)
        found = [row["mechanical_support"]["minimum"]["value_mm"] for row in train_geometry(moved)["gaps"]]
        assert found == pytest.approx(expected, abs=2e-5)


@pytest.mark.parametrize("radius, aside", [(5.0, 1.5), (5.0, 3.0), (5.3, 3.0), (4.9, 3.0)])
def test_a_decentred_element_does_not_hide_the_faces_on_either_side_of_it(radius, aside):
    # The rim of the tilted third plate dips below the first one where the second plate, moved aside, no longer reaches.
    tilt = math.radians(6.0)
    normal = (-math.sin(tilt), 0.0, math.cos(tilt))
    z = 2.0 + 5.0 * math.sin(tilt) - 0.05
    parts = [face("a", 1.0, r=5.0), face("b", 2.0, r=5.0), face("c", 2.02, r=radius, xy=(aside, 0.0)), face("d", 2.1, r=radius, xy=(aside, 0.0)),
             face("e", z, r=5.0, normal=normal), face("f", z + 1.0, r=5.0, normal=normal)]
    doc = train_geometry(train(*parts))
    found, = [row for row in doc["nonadjacent"] if (row["front_surface_id"], row["rear_surface_id"]) == ("b", "e")]
    assert found["status"] == "OVERLAP" and doc["summary"]["status"] == "CONFLICT"
    assert found["mechanical_support"]["minimum"]["value_mm"] == pytest.approx(-0.05, abs=1e-4)


def test_only_a_decentred_element_opens_a_common_axis_pair_to_each_other():
    # The bent outer faces share an axis. Seen past the middle plate they cross near the rim.
    outer = face("a", 0.0, r=5.0), face("b", 1.0, 0.02, r=5.0), face("e", 1.2, r=5.0), face("f", 3.0, r=5.0)

    def summary(aside):
        middle = face("c", 1.1, r=5.0, xy=(aside, 0.0)), face("d", 1.15, r=5.0, xy=(aside, 0.0))
        return train_geometry(train(*outer[:2], *middle, *outer[2:]))

    centred, moved = summary(0.0), summary(2.0)
    assert centred["nonadjacent"] == []
    found, = [row for row in moved["nonadjacent"] if (row["front_surface_id"], row["rear_surface_id"]) == ("b", "e")]
    sag_at_rim = 50.0 - math.sqrt(50.0**2 - 5.0**2)
    assert found["mechanical_support"]["minimum"]["value_mm"] == pytest.approx(0.2 - sag_at_rim, abs=1e-4)


def test_the_summary_names_the_contacts_it_leaves_out():
    summary = train_geometry(train(face("a", 0.0), face("b", 3.0)))["summary"]
    assert summary["status"] == "CLEAR" and summary["not_compared"] == ["ELEMENT_SIDES", "STOP_PLATE_PAIRS"]


def _r2(a2, scale=0.5):
    return FreeformG(SagForm("XY_POLYNOMIAL", scale=scale, terms=((2, 0, a2 / scale**2), (0, 2, a2 / scale**2))), "XY_POLYNOMIAL")


@pytest.mark.parametrize("c, k, a2, turns", [(0.0, 0.0, 0.01, False), (0.02, -1.0, -0.004, False), (0.02, -1.0, -0.01, False), (0.03, 0.5, -0.0155, True)])
def test_an_r2_term_adds_to_the_profile(c, k, a2, turns):
    r = 10.0
    lens = face("a", 0.0, c, k=k, r=r, freeform=_r2(a2)), face("b", 8.0)
    g = train_geometry(train(*lens))
    first, gap = g["surface_validity"][0], g["gaps"][0]
    x = np.linspace(0.0, r, 200001)
    y = profile(c, k, (), x) + a2 * x * x
    assert first["status"] == "VALID" and first["vertex_curvature_per_mm"] == pytest.approx(c + 2 * a2, abs=1e-15)
    assert (first["polynomial_terms"], first["highest_order"]) == (1, 2)
    steepest = math.degrees(math.atan(np.abs(np.gradient(y, x)).max()))
    assert first["clear_aperture"]["steepest_slope"]["value_deg"] == pytest.approx(steepest, abs=1e-3)
    assert gap["clear_aperture"]["minimum"]["value_mm"] == pytest.approx((8.0 - y).min(), abs=1e-8)
    assert gap["clear_aperture"]["maximum"]["value_mm"] == pytest.approx((8.0 - y).max(), abs=1e-8)
    turning = first["turning_points"]
    assert turning["complete"] and len(turning["radii_mm"]) == turns
    if turns:
        # c / S + 2 A2 = 0
        assert turning["radii_mm"][0] == pytest.approx(math.sqrt((1 - (c / (2 * a2)) ** 2) / ((1 + k) * c * c)), abs=1e-9)
    unequal = SagForm("XY_POLYNOMIAL", scale=1.0, terms=((2, 0, a2), (0, 2, 2 * a2)))
    refused = train_geometry(train(replace(lens[0], freeform=FreeformG(unequal, "XY_POLYNOMIAL")), lens[1]))["surface_validity"][0]
    assert refused["status"] == "UNSUPPORTED" and "freeform" in refused["reason"]
