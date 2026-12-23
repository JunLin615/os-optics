"""The sequential imaging reference (``sequential_oracle.py``) against closed forms, and its two transfer-function routes
against each other. The Engine appears once: it accepts both fixture requests."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
from scipy import integrate

from os_optics import ValidationRequest
from sequential_oracle import (
    BANDS_NM,
    SELLMEIER,
    WAVELENGTHS_NM,
    WEIGHTS,
    Oracle,
    Star,
    asymmetric_objective,
    direction,
    domain_nodes,
    perfect_conic,
)

LINE = 587.56
AXIS = direction(0.0)
MM = LINE * 1e-6
TILT_DEG, DECENTER_MM = (0.25, 0.1), (0.05, -0.03)
FREQUENCIES = np.array([[50.0, 0.0], [0.0, 50.0]])


def overlap_area(a: float, b: float, d: float) -> float:
    """The common area of two discs of radii a and b at the distance d."""

    if d >= a + b:
        return 0.0
    if d <= abs(a - b):
        return math.pi * min(a, b) ** 2
    x, y = (d * d + a * a - b * b) / (2 * d), (d * d + b * b - a * a) / (2 * d)
    return a * a * math.acos(x / a) + b * b * math.acos(y / b) - d * math.sqrt(a * a - x * x)


def annular_mtf(shift: float, inner: float = 0.0) -> float:
    """The autocorrelation of a uniform annulus of outer radius 1."""

    return ((overlap_area(1, 1, shift) - 2 * overlap_area(1, inner, shift) + overlap_area(inner, inner, shift))
            / (math.pi * (1 - inner**2)) if inner else overlap_area(1, 1, shift) / math.pi)


def disc_projected_solid_angle(radius: float, distance: float, offset: float = 0.0) -> float:
    """``integral cos dOmega`` of a disc parallel to the receiving element (the differential-element-to-disc view factor)."""

    h, r = distance / max(offset, 1e-12), radius / max(offset, 1e-12)
    z = 1 + h * h + r * r
    return math.pi / 2 * (1 - (z - 2 * r * r) / math.sqrt(z * z - 4 * r * r))


def slow_conic(obstruction_mm: float = 0.0):
    """The stigmatic singlet at F/20: over so small a cone the pupil is uniform in direction cosines to about 1e-3."""

    return perfect_conic(stop_radius_mm=1.0, obstruction_mm=obstruction_mm)


def cone(oracle: Oracle) -> float:
    """The numerical aperture: the direction cosine of the axial ray through the rim of the 1 mm stop."""

    return -float(oracle._from_launch(AXIS, [[1.0, 0.0]], LINE).pq[0, 0])


@pytest.fixture(scope="module")
def tilted():
    request, index, extinction = asymmetric_objective(tilt_deg=TILT_DEG, decenter_mm=DECENTER_MM)
    return Oracle(request, index, extinction)


# ------------------------------------------------------------------------------------------------ the fixtures


def test_the_engine_accepts_both_requests():
    objective = asymmetric_objective(tilt_deg=TILT_DEG, decenter_mm=DECENTER_MM, absorption_per_mm=0.01)
    for request, _, _ in (perfect_conic(obstruction_mm=1.0), objective):
        ValidationRequest.model_validate(request)


def test_the_objective_states_published_dispersion_and_a_valid_geometry():
    request, index, _ = asymmetric_objective()
    for material in request["project"]["materials"]:
        b, c = SELLMEIER[material["material_id"]]
        low, high = BANDS_NM[material["material_id"]]
        assert low <= 450.0 and high >= 700.0
        for nm in WAVELENGTHS_NM:
            l2 = (nm / 1000.0) ** 2
            expected = math.sqrt(1 + sum(p * l2 / (l2 - q) for p, q in zip(b, c)))
            assert index[material["material_id"]][nm] == pytest.approx(expected, abs=1e-14)
    assert index["N-BK7"][LINE] == pytest.approx(1.5168, abs=1e-5)
    assert index["F2"][LINE] == pytest.approx(1.6200, abs=5e-5)
    assert index["PMMA"][LINE] == pytest.approx(1.4914, abs=3e-3)
    surfaces = Oracle(request, index).surfaces
    aspheres = [s for s in surfaces if s.even]
    assert len(aspheres) == 4 and all(len(s.even) == 7 and all(s.even) for s in aspheres)
    for one, two in zip(surfaces, surfaces[1:]):
        # neighbours stay apart from the axis to the edge of the wider mount, and an element keeps a thick edge
        reach = max(s.radius + 0.5 for s in (one, two) if s.refracts)
        r2 = np.linspace(0.0, reach, 101) ** 2
        gap = two.origin[2] + two.sag(r2)[0] - one.origin[2] - one.sag(r2)[0]
        assert gap.min() > (0.05 if one.ahead == "air" else 0.4), (one.name, two.name, gap.min())


# ------------------------------------------------------------------------------------------------ closed forms


@pytest.mark.parametrize("offset", [0.0, 3.0, 11.0])
def test_the_projected_solid_angle_of_a_bare_stop(offset):
    request, index, _ = perfect_conic(obstruction_mm=1.5)
    request["project"]["components"] = request["project"]["components"][:1]
    oracle = Oracle(request, index)
    distance = float(oracle.sensor[2])
    expected = disc_projected_solid_angle(4.0, distance, offset) - disc_projected_solid_angle(1.5, distance, offset)
    assert oracle.point_irradiance((0.6 * offset, 0.8 * offset), LINE) == pytest.approx(expected, rel=1e-9)
    if offset == 0.0:
        assert expected == pytest.approx(math.pi * (16 / (16 + distance**2) - 2.25 / (2.25 + distance**2)), rel=1e-9)


def test_a_plate_displaces_and_transmits_by_snell_and_fresnel():
    n, thickness, alpha = 1.5, 4.0, 0.05
    request, index, extinction = perfect_conic(absorption_per_mm=alpha)
    lens = request["project"]["components"][1]
    rear = dict(lens["surfaces"][0], surface_id="rear", origin_mm=[0.0, 0.0, thickness], medium_negative="glass", medium_positive="air")
    lens["surfaces"][1] = rear
    oracle = Oracle(request, index, extinction)
    for theta, azimuth in ((0.0, 0.0), (20.0, 35.0), (40.0, 200.0)):
        d = direction(theta, azimuth)
        ray = oracle._from_launch(d, oracle.chief_launch(d, LINE)[None], LINE, polarized=True)
        a = math.radians(theta)
        b = math.asin(math.sin(a) / n)
        out = (oracle.sensor[2] - thickness) * math.tan(a) + thickness * math.tan(b)
        assert ray.xy[0] == pytest.approx([out * math.cos(math.radians(azimuth)), out * math.sin(math.radians(azimuth))], abs=1e-12)
        ts = 1 - ((math.cos(a) - n * math.cos(b)) / (math.cos(a) + n * math.cos(b))) ** 2
        tp = 1 - ((n * math.cos(a) - math.cos(b)) / (n * math.cos(a) + math.cos(b))) ** 2
        absorbed = math.exp(-alpha * thickness / math.cos(b))
        assert ray.power[0] == pytest.approx((ts**2 + tp**2) / 2 * absorbed, rel=1e-13)
        assert np.sum(ray.field[0] ** 2, axis=1).sum() == pytest.approx((ts**2 + tp**2) * absorbed, rel=1e-13)


def test_the_hyperbolic_singlet_is_stigmatic():
    oracle = Oracle(*perfect_conic(obstruction_mm=1.0))
    assert oracle.efl(LINE) == pytest.approx(40.0, abs=1e-9)
    assert oracle.chief_ray(AXIS, LINE) == pytest.approx((0.0, 0.0), abs=1e-12)
    pupil = oracle.pupil(AXIS, LINE, 24, 96)
    assert np.abs(pupil["xy"]).max() < 1e-12
    assert np.ptp(pupil["path"]) < 1e-12
    # the image of a field turned by theta lies along its azimuth, at f tan(theta) to first order
    u, v = oracle.chief_ray(direction(0.1, 250.0), LINE)
    assert math.degrees(math.atan2(v, u)) % 360 == pytest.approx(250.0, abs=1e-9)
    assert math.hypot(u, v) == pytest.approx(40.0 * math.tan(math.radians(0.1)), rel=1e-5)


def test_the_irradiance_traced_backwards_is_the_flux_traced_forwards():
    """A stigmatic image point receives every ray of the pupil: ``integral T dp dq`` over the forward rays is the irradiance."""

    oracle = Oracle(*perfect_conic(obstruction_mm=1.5, absorption_per_mm=0.02))
    pupil = oracle.pupil(AXIS, LINE, 24, 96)
    forward = float((pupil["weights"] * pupil["jacobian"]) @ pupil["power"])
    assert oracle.point_irradiance((0.0, 0.0), LINE) == pytest.approx(forward, rel=1e-9)


@pytest.mark.parametrize(("inner", "fractions"), [(0.0, (0.1, 0.35, 0.7, 0.95)), (0.4, (0.15, 0.5, 0.8))])
def test_both_routes_give_the_circular_and_the_annular_transfer_function(inner, fractions):
    oracle = Oracle(*slow_conic(inner))
    aperture = cone(oracle)
    turned = np.array([[math.cos(a), math.sin(a)] for a in (0.0, 0.5, 1.7, 4.0)])[: len(fractions)]
    f = 2.0 * aperture / MM * np.array(fractions)[:, None] * turned
    expected = [annular_mtf(2.0 * x, inner) for x in fractions]
    for route, options in (("pupil", {"degree": 10}), ("image", {"half_width_mm": 0.7})):
        h = oracle.otf(AXIS, (LINE,), (1.0,), f, route=route, **options)["transfer"]
        assert np.abs(h.real - expected).max() < 5e-4, route
        assert np.abs(h.imag).max() < 1e-9, route


def test_a_defocused_circular_pupil():
    """``H = overlap integral of cos(k z s x)``: the chord-weighted integral in one dimension, for a slow cone."""

    shift = 0.4
    oracle = Oracle(*slow_conic()).shifted(shift)
    a = cone(oracle)
    f = np.array([[10.0, 0.0], [0.0, 25.0], [40.0, 0.0]])
    expected = []
    for s in np.hypot(*f.T) * MM:
        total = integrate.quad(lambda x: 2 * math.sqrt(max(a * a - (x + s / 2) ** 2, 0.0)) * math.cos(2 * math.pi / MM * shift * s * x),
                               0.0, a - s / 2, epsabs=1e-14)[0]
        expected.append(2 * total / (math.pi * a * a))
    assert min(expected) < 0.5  # the shift matters
    for route, options in (("pupil", {"degree": 12}), ("image", {"half_width_mm": 0.5})):
        h = oracle.otf(AXIS, (LINE,), (1.0,), f, route=route, **options)["transfer"]
        assert np.abs(h - expected).max() < 5e-4, route


@pytest.mark.parametrize("route", ["image", "pupil"])
def test_a_moved_sensor_or_reference_turns_the_phase(route):
    """The image at ``+a`` from the reference has the phase ``-2 pi f.a``."""

    request, index, extinction = perfect_conic()
    moved = copy.deepcopy(request)
    moved["project"]["observations"][0]["pose"]["position_mm"][:2] = [-0.003, 0.002]  # the image is at (0.003, -0.002) there
    f = np.array([[40.0, 0.0], [0.0, 70.0], [35.0, 20.0]])
    a = np.array([0.003, -0.002])
    options = {"route": route, **({"degree": 12} if route == "pupil" else {})}
    centred = Oracle(request, index, extinction).otf(AXIS, (LINE,), (1.0,), f, reference=(0.0, 0.0), **options)["transfer"]
    turned = Oracle(moved, index, extinction).otf(AXIS, (LINE,), (1.0,), f, reference=(0.0, 0.0), **options)["transfer"]
    assert np.abs(turned - centred * np.exp(-2j * math.pi * f @ a)).max() < 1e-7
    assert abs(centred.imag).max() < 1e-9


# ------------------------------------------------------------------------------------------------ domains


def test_a_domain_with_corners_and_a_hole_integrates_exactly():
    """Two unit discs one unit apart, less a small disc cut by the rim of the first."""

    def outer(x):
        return np.stack([np.sum(x**2, axis=1) - 1.0, np.sum((x - [1.0, 0.0]) ** 2, axis=1) - 1.0], axis=1)

    def hole(x):
        return (np.sum((x - [0.5, 0.1]) ** 2, axis=1) / 0.04 - 1.0)[:, None]

    points, weights = domain_nodes(outer, hole, (0.5, 0.0), 0.3, 24, 96)
    assert weights.sum() == pytest.approx(overlap_area(1, 1, 1) - math.pi * 0.04, abs=1e-12)
    assert weights @ points[:, 0] == pytest.approx(0.5 * weights.sum(), abs=1e-12)
    corners = Star(outer, (0.5, 0.0), 0.3).corners()
    assert np.sort(np.abs(np.sin(corners))) == pytest.approx([1.0, 1.0], abs=1e-9)


# ------------------------------------------------------------------------------------------------ the asymmetric train


def test_the_routes_agree_on_the_asymmetric_train(tilted):
    d = direction(12.0, 0.0)
    pupil = tilted.otf(d, WAVELENGTHS_NM, WEIGHTS, FREQUENCIES, route="pupil", degree=18)
    image = tilted.line_otf_image(d, WAVELENGTHS_NM[0], FREQUENCIES, pupil["reference"], half_width_mm=0.06)
    assert np.abs(image["transfer"] - pupil["lines"][0]).max() < 2e-4
    assert np.abs(image["transfer"].imag).max() > 0.1  # coma and lateral color, not a real symmetric image
    assert image["flux"] == pytest.approx(pupil["flux"][0], rel=1e-5)
    assert all(line["fit_error"] < 1e-3 for line in pupil["detail"])
    share = np.array(WEIGHTS) * pupil["flux"]
    assert pupil["transfer"] == pytest.approx(share @ pupil["lines"] / share.sum(), abs=1e-14)
    # the opposite side of the field differs by far more than the routes do
    opposite = tilted.otf(direction(12.0, 180.0), WAVELENGTHS_NM, WEIGHTS, FREQUENCIES, route="pupil", degree=18)
    assert np.abs(np.abs(pupil["transfer"]) - np.abs(opposite["transfer"])).max() > 0.02


def test_the_centred_train_is_symmetric_and_the_tilted_one_is_not(tilted):
    centred = Oracle(*asymmetric_objective())
    image = np.array([centred.chief_ray(direction(12.0, a), LINE) for a in (0.0, 90.0, 180.0, 270.0)])
    assert image[0, 0] > 0.0
    assert image == pytest.approx(image[0, 0] * np.array([[1, 0], [0, 1], [-1, 0], [0, -1]]), abs=1e-9)
    assert centred.point_irradiance(image[0], LINE) == pytest.approx(centred.point_irradiance(image[1], LINE), rel=1e-6)
    left, right = (tilted.point_irradiance(tilted.chief_ray(direction(12.0, a), LINE), LINE) for a in (0.0, 180.0))
    assert abs(left / right - 1.0) > 1e-3


def test_absorption_dims_by_the_glass_path():
    clear = Oracle(*asymmetric_objective())
    dim = Oracle(*asymmetric_objective(absorption_per_mm=0.01))
    ratio = dim.point_irradiance((0.0, 0.0), LINE) / clear.point_irradiance((0.0, 0.0), LINE)
    glass = sum(two.origin[2] - one.origin[2] for one, two in zip(clear.surfaces, clear.surfaces[1:]) if one.ahead != "air")
    assert ratio == pytest.approx(math.exp(-0.01 * glass), rel=5e-3)


def test_the_quadratures_have_converged(tilted):
    point = tilted.chief_ray(direction(12.0, 90.0), LINE)
    coarse, fine = tilted.point_irradiance(point, LINE), tilted.point_irradiance(point, LINE, radial=36, azimuthal=192)
    assert coarse == pytest.approx(fine, rel=1e-6)


@pytest.mark.parametrize("change", ["coating", "outline", "second_stop"])
def test_what_the_reference_does_not_model_is_refused(change):
    request, index, extinction = perfect_conic()
    stop, lens = request["project"]["components"]
    if change == "coating":
        lens["surfaces"][0]["interaction"]["coating"] = {"kind": "constant"}
    elif change == "outline":
        lens["surfaces"][0]["aperture"] = {"shape": "rectangle", "half_width_mm": 1.0, "half_height_mm": 1.0}
    else:
        request["project"]["components"].append(dict(stop, instance_id="STOP2"))
    with pytest.raises(ValueError):
        Oracle(request, index, extinction)
