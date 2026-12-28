"""A source's beam partly met by one opaque screen before the input mirror of a cavity (``os_optics.local.cavity_screen``): the power
behind the screen and its content in the cavity's modes.

The references are written out here. A straight edge: Gaussian integrals in closed form (the error function of a complex argument)
and one-dimensional quadrature (SciPy). A round rim: the cut field on a grid, carried to the input mirror by the Fresnel transfer
function (FFT) and projected there on the cavity's Hermite-Gauss modes, so neither the plane of the overlap nor the
quadrature is the analysis's. The cavity's response: complex field sums. The bound on light not resolved: the same grid's
projections up to a much higher order.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erf, eval_hermite, gammaln, j0, j1

from declared_helpers import declared_component, flint, plano_convex_model, sequence, stop_model, surface, nbk7
from local_helpers import ALONG_X, plane, source
from os_optics.local import json_api
from os_optics.local.cavity_screen import Disc, HalfPlanes, Section, is_clear, mode_content, open_share
from test_cavity_injection import LAMBDA_MM, LAMBDA_NM, PARTIAL, POWER, _airy, _g_mode, cavity
from test_cavity_injection_scope import PEAK, POWERS, _analyse, _fed, _own_quantities_stand, _value

K = 2.0 * math.pi / LAMBDA_MM
ON_RESONANCE = {"source_id": "S", "beam": "SOURCE", "detuning_Hz": 0.0}
MODE = _g_mode(500.0, 500.0, 300.0)
#: The source's waist (0.3 mm) lies 80 mm before the input mirror, the screens 40 mm before it.
Q_SOURCE = complex(40.0, math.pi * 0.3 ** 2 / LAMBDA_MM)
Q_MODE = MODE["q"] - 40.0


def _width(q: complex) -> float:
    return math.sqrt(-LAMBDA_MM / (math.pi * (1.0 / q).imag))


def _hermite_gauss(n: int, x, q: complex):
    """The normalized one-dimensional Hermite-Gauss field of parameter ``q`` (its constant phase left out)."""

    w = _width(q)
    norm = (2.0 / math.pi) ** 0.25 * math.exp(-0.5 * (n * math.log(2.0) + gammaln(n + 1))) / math.sqrt(w)
    return norm * eval_hermite(n, math.sqrt(2.0) * x / w) * np.exp(-0.5j * K * x * x / q)


def _absorber(x: float, *, half=(3.0, 50.0), at: float = -40.0) -> dict:
    """An absorbing plane whose rectangular active area starts at ``x`` (mm along its own u axis) from the beam's axis."""

    out = plane("beside", (at, 0.0, 0.0))
    out.update(absorbing=True, aperture={"shape": "rectangle", "half_width_mm": half[0], "half_height_mm": half[1], "center_offset_mm": [x + half[0], 0.0]})
    return out


def _stop(offset: float, name: str = "A", at: float = -40.0) -> dict:
    return declared_component(name, "aperture", "stop", (at, offset, 0.0), ALONG_X)


def _behind(analysis) -> float:
    """The power behind the screen: the most that arrives, the upper end of an interval that starts at the least that must: the resolved
    modes' power, or the power behind the screen less as much again as the screen took."""

    quantity = analysis.quantity("injected_power_W")
    resolved = sum(row["power_fraction"] for row in analysis.arrays["injection"]["modes"])
    share = analysis.arrays["injection"]["traced_arrival"]["screen"]["open_power_fraction"]
    least = quantity.value * max(resolved, 1.0 - (1.0 - share) / share)
    assert quantity.state.value == "BOUNDED" and quantity.value_basis.kind.value == "UPPER_BOUND" and quantity.interval.kind.value == "PROVEN"
    assert quantity.interval.upper == quantity.value and quantity.interval.lower == pytest.approx(least, rel=1e-12)
    return quantity.value


STOP = stop_model("stop", opening_radius_mm="0.5", edge_radius_mm="12")


@pytest.mark.parametrize("edge", [0.25, 0.1, -0.1])
def test_a_straight_absorbing_edge_beside_the_beam_leaves_the_closed_form_mode_content(edge):
    """An absorbing plane covering x > 0.25 / 0.1 / -0.1 mm of a 0.3 mm beam (its chief ray beside it, or on it in the last case):
    the run stops the whole beam there, and the injection was refused. Behind the edge the power is P (1 + erf(sqrt(2) g / w)) / 2; each
    mode's fraction is |c_m|^2 |d_n|^2 with c_m the overlap up to the edge (m = 0: the error function of a complex argument; else
    quadrature) and d_n the uncut section's. Odd orders m carry light."""

    doc = _fed()
    doc["observations"].append(_absorber(edge))
    analysis = _analyse(doc, ON_RESONANCE)
    share = 0.5 * (1.0 + math.erf(math.sqrt(2.0) * edge / _width(Q_SOURCE)))
    assert _behind(analysis) == pytest.approx(POWER * share, rel=1e-12)

    p = 0.5j * K * (1.0 / Q_SOURCE - (1.0 / Q_MODE).conjugate())
    root = np.sqrt(p)
    front = math.sqrt(2.0 / math.pi) / math.sqrt(_width(Q_SOURCE) * _width(Q_MODE))
    c0 = front * 0.5 * math.sqrt(math.pi) / root * (1.0 + erf(root * edge))
    whole = front * math.sqrt(math.pi) / root
    rows = {(row["m"], row["n"]): row for row in analysis.arrays["injection"]["modes"]}
    assert rows[0, 0]["power_fraction"] == pytest.approx(abs(c0) ** 2 * abs(whole) ** 2 / share, rel=1e-11)
    assert _value(analysis, "mode_matching_efficiency") == rows[0, 0]["power_fraction"]

    def overlap(m: int, high: float) -> float:
        def part(take):
            return quad(lambda x: take(_hermite_gauss(0, x, Q_SOURCE) * np.conj(_hermite_gauss(m, x, Q_MODE))), -2.5, high, epsabs=1e-13, limit=400)[0]
        return part(np.real) ** 2 + part(np.imag) ** 2

    # (which of the section's axes the plane's u axis is depends on the frame: the cut section is the one with odd orders)
    cut_is_x = (1, 0) in rows
    assert cut_is_x != ((0, 1) in rows)
    for m, n in ((1, 0), (2, 0), (3, 2), (5, 4), (0, 2)):
        found = rows[(m, n) if cut_is_x else (n, m)]["power_fraction"]
        assert found == pytest.approx(overlap(m, edge) * overlap(n, 2.5) / share, rel=1e-8, abs=1e-14), (m, n)

    # the powers: every resolved mode at its Gouy-shifted phase by the complex field sum; the rest only adds, at most a resonance's peak
    injected = POWER * share
    expected = injected * sum(row["power_fraction"] * _airy(0.99, 0.009, 0.99, 0.009, 1.0, -(m + n) * MODE["gouy"])["transmitted"]
                              for (m, n), row in rows.items())
    left = _value(analysis, "unresolved_mode_power_fraction")
    transmitted = analysis.quantity("transmitted_power_W")
    assert transmitted.value == pytest.approx(expected, rel=1e-10) and transmitted.value_basis.kind.value == "LOWER_BOUND"
    assert transmitted.interval.lower == transmitted.value
    assert transmitted.interval.upper == pytest.approx(expected + injected * left * PEAK, rel=1e-10)
    budget = analysis.arrays["injection"]["power_budget"]
    assert abs(budget["closure_residual_W"]) < 1e-13 and budget["injected_W"] == _behind(analysis)
    _own_quantities_stand(analysis, _analyse(doc, None))


def _grid_field(offset: float, axis_first: bool):
    """The source's field behind the 12 mm stop centred ``offset`` off the axis, on a grid (each cell weighted by its open area), and
    the open share of its power."""

    count, size = 2048, 16.0
    dx = size / count
    x = (np.arange(count) - count // 2) * dx
    u, v = np.meshgrid(x, x, indexing="ij")
    reach = 12.0 - np.sqrt((u - offset) ** 2 + v ** 2) if axis_first else 12.0 - np.sqrt(u ** 2 + (v - offset) ** 2)
    field = np.outer(_hermite_gauss(0, x, Q_SOURCE), _hermite_gauss(0, x, Q_SOURCE))
    opened = 1.0 - np.clip(reach / dx + 0.5, 0.0, 1.0)
    return x, dx, field * opened, float(np.sum(np.abs(field) ** 2 * opened)) * dx * dx


def _projections(x, dx, field, q: complex, order: int) -> np.ndarray:
    modes = np.array([_hermite_gauss(n, x, q) for n in range(order + 1)])
    return np.abs(np.conj(modes) @ field @ np.conj(modes).T * dx * dx) ** 2


@pytest.mark.parametrize("offset", [12.3, 12.1, 12.02, 11.98])
def test_a_beam_partly_cut_by_a_stop_beside_its_chief_ray_couples_as_the_diffracted_field_does(offset):
    """A stop (opaque from 0.5 to 12 mm) 40 mm in front of the 0.3 mm source, centred 12.3 ... 11.98 mm off the axis: its rim cuts
    0.024 / 0.255 / 0.448 / 0.550 of the beam, and the injection was refused. The cut field is carried 40 mm to the input mirror by the
    Fresnel transfer function and projected there on the cavity's modes: every mode's power agrees with the analysis within the
    grid's error, and the transmission of the light resolved up to order 40 lies in the interval stated from order 10."""

    doc = _fed(extra=(_stop(offset),), models=(STOP,))
    analysis = _analyse(doc, ON_RESONANCE)
    rows = {(row["m"], row["n"]): row["power_fraction"] for row in analysis.arrays["injection"]["modes"]}
    axis_first = (1, 0) in rows and rows[1, 0] > rows.get((0, 1), 0.0)
    x, dx, field, share = _grid_field(offset, axis_first)
    injected = _behind(analysis)
    assert injected == pytest.approx(POWER * share, rel=1e-4)
    f = np.fft.fftfreq(x.size, dx)
    transfer = np.exp(1j * math.pi * LAMBDA_MM * 40.0 * f * f)
    at_mirror = np.fft.ifft2(np.fft.fft2(field) * transfer[:, None] * transfer[None, :])
    found = _projections(x, dx, at_mirror, MODE["q"], 10)
    for (m, n), fraction in rows.items():
        assert injected * fraction == pytest.approx(POWER * found[m, n], abs=1.5e-3 * POWER), (m, n)
    higher = _projections(x, dx, field, Q_MODE, 40)
    transmitted = POWER * sum(higher[m, n] * _airy(0.99, 0.009, 0.99, 0.009, 1.0, -(m + n) * MODE["gouy"])["transmitted"]
                              for m in range(41) for n in range(41 - m))
    listed = POWER * sum(higher[m, n] for m in range(41) for n in range(41 - m))
    interval = analysis.quantity("transmitted_power_W").interval
    assert interval.lower - 2e-3 <= transmitted and transmitted + (injected - listed) * PEAK <= interval.upper + 2e-3
    assert interval.upper < injected * PEAK  # (tighter than all the light on a resonance)
    _own_quantities_stand(analysis, _analyse(doc, None))


def test_a_cut_beam_is_carried_through_the_input_mirror_s_substrate():
    """M1 on a 6 mm plate of index n behind a straight absorbing edge: the eigenmode is taken back through the R = 500 mm face, the
    plate and the gap by hand-written ABCD steps, and the overlap up to the edge is the closed form there."""

    n = float(flint()["dispersion"]["refractive_index"])
    m1 = {"model_id": "m1", "model": sequence([surface(1, "-6", clear="12.7"),
                                               surface(2, "0", radius="500", clear="12.7", traced="REFLECTED", coating_id=PARTIAL["coating_id"])],
                                              ["FLINT"], edge="13")}
    doc = _fed()
    doc["optical_models"] = [m1 if m["model_id"] == "m1" else m for m in doc["optical_models"]]
    doc["model_materials"] = [flint()]
    doc["observations"].append(_absorber(0.1))
    analysis = _analyse(doc, ON_RESONANCE)
    share = 0.5 * (1.0 + math.erf(math.sqrt(2.0) * 0.1 / _width(Q_SOURCE)))
    assert _behind(analysis) == pytest.approx(POWER * share * (1.0 - ((n - 1.0) / (n + 1.0)) ** 2), rel=1e-9)
    q = 1.0 / (1.0 / MODE["q"] - (n - 1.0) / 500.0) - 6.0 / n - 34.0  # (the face's power (1 - n) / R undone; 34 mm from the edge to the plate)
    p = 0.5j * K * (1.0 / Q_SOURCE - (1.0 / q).conjugate())
    c = 2.0 / math.pi / (_width(Q_SOURCE) * _width(q)) * math.pi / p * 0.5 * (1.0 + erf(np.sqrt(p) * 0.1))
    assert _value(analysis, "mode_matching_efficiency") == pytest.approx(abs(c) ** 2 / share, rel=1e-10)


@pytest.mark.parametrize("level, opening", [(1e-2, 0.1525), (1e-4, 0.2155), (1e-9, 0.3225), (1e-9, 0.4)])
def test_a_cut_below_the_negligible_level_still_changes_the_mode_content(level, opening):
    """A centred iris whose opening leaves exp(-2 r^2 / w^2) = 0.96 % / 9.4e-5 / 9.5e-10 / 1.4e-14 of a 0.1 mm beam outside, each below the
    Project's negligible_power_fraction. The beam is narrower than the mode, so the light at its rim counts with its amplitude: the
    first cut takes 15 % off the light coupled into TEM00. The reference is the closed form of two Gaussians over a disc. The uncut
    beam's values, stated as KNOWN there, lie outside what the cut beam transmits."""

    waist = 0.1
    iris = declared_component("P", "aperture", "iris", (-40.0, 0.0, 0.0), ALONG_X)
    doc = cavity("500", "500", 300.0, extra=(source("S", (-41.0, 0.0, 0.0), wavelength_nm=LAMBDA_NM, waist_mm=waist, power_w=POWER), iris),
                 models=(stop_model("iris", opening_radius_mm=str(opening), edge_radius_mm="12"),))
    doc["numerical_settings"] = {"negligible_power_fraction": level}
    analysis = _analyse(doc, {**ON_RESONANCE, "mode_order_max": 60})
    q_beam = complex(1.0, math.pi * waist ** 2 / LAMBDA_MM)
    w, w_mode = _width(q_beam), _width(Q_MODE)
    p = 0.5j * K * (1.0 / q_beam - (1.0 / Q_MODE).conjugate())
    taken = math.exp(-2.0 * opening ** 2 / w ** 2)
    assert taken < level
    coupled = abs(2.0 / (w * w_mode) * (1.0 - np.exp(-p * opening ** 2)) / p) ** 2
    uncut = abs(2.0 / (w * w_mode) / p) ** 2
    assert _value(analysis, "mode_matching_efficiency") == pytest.approx(coupled / (1.0 - taken), rel=1e-10)
    if opening == 0.1525:
        assert coupled / uncut < 0.86
    injected = analysis.quantity("injected_power_W")
    assert injected.value == pytest.approx(POWER * (1.0 - taken), rel=1e-12)
    if level == 1e-9:  # (at most as much again as the iris took misses the mirror: below the level)
        assert injected.state.value == "KNOWN" and injected.interval.lower >= POWER * (1.0 - 2.0 * taken) - 1e-14
    transmitted = analysis.quantity("transmitted_power_W")
    resolved = POWER * (1.0 - taken) * sum(row["power_fraction"] * _airy(0.99, 0.009, 0.99, 0.009, 1.0, -row["order"] * MODE["gouy"])["transmitted"]
                                           for row in analysis.arrays["injection"]["modes"])
    assert transmitted.interval.lower == pytest.approx(resolved, rel=1e-10)


def test_light_the_edge_diffracts_past_the_input_mirror_is_not_stated_as_arriving():
    """A 0.011 mm opening 900 mm in front of the 12.7 mm input mirror lets 5.4 mW through, of which the Airy pattern's encircled
    energy 1 - J0^2 - J1^2 (Fraunhofer: a^2 / (lambda z) = 1e-4) puts 19 % on the mirror. The injected power is bounded and the
    interval holds that; a minimum of 2 mW is not MET. The transmission, a ratio to the power that does arrive, is bounded for every
    share of the light not resolved that misses."""

    a = 0.011
    hole = declared_component("P", "aperture", "hole", (-900.0, 0.0, 0.0), ALONG_X)
    iris = declared_component("Q", "aperture", "iris", (-20.0, 0.0, 0.0), ALONG_X)
    models = (stop_model("hole", opening_radius_mm=str(a), edge_radius_mm="12"), stop_model("iris", opening_radius_mm="1.5", edge_radius_mm="12"))
    targets = [{"target_id": "t", "quantity_id": "injected_power_W", "minimum": 0.002}]

    def analysed(extra):
        doc = cavity("500", "500", 300.0, extra=(source("S", (-901.0, 0.0, 0.0), wavelength_nm=LAMBDA_NM, waist_mm=0.3, power_w=POWER), *extra),
                     models=models[:len(extra)])
        return _analyse(doc, ON_RESONANCE, targets=targets)

    one = analysed((hole,))
    passed = POWER * -math.expm1(-2.0 * a ** 2 / _width(complex(1.0, Q_SOURCE.imag)) ** 2)

    def arriving(radius: float, distance: float) -> float:
        v = K * a * radius / math.hypot(radius, distance)
        return passed * (1.0 - j0(v) ** 2 - j1(v) ** 2)

    assert _behind(one) == pytest.approx(passed, rel=1e-9)
    injected = one.quantity("injected_power_W").interval
    assert injected.lower < arriving(12.7, 900.0) < 0.2 * passed < 0.002 < injected.upper
    assert one.arrays["targets"][0]["assessment"] == "INDETERMINATE"
    transmitted, transmission = one.quantity("transmitted_power_W"), one.quantity("transmission")
    assert transmission.interval.lower == pytest.approx(transmitted.interval.lower / passed, rel=1e-9)
    assert transmission.interval.upper >= transmitted.interval.lower / injected.lower * (1.0 - 1e-12)
    # a second opening on the way passes 0.3 % of that light: nothing is known but the most that can arrive
    two = analysed((hole, iris))
    interval = two.quantity("injected_power_W").interval
    assert two.quantity("injected_power_W").state.value == "BOUNDED" and interval.lower == 0.0 < arriving(1.5, 880.0) < interval.upper
    assert interval.upper == pytest.approx(passed, rel=1e-9) and two.arrays["targets"][0]["assessment"] == "INDETERMINATE"


def test_an_opening_too_small_for_the_thin_screen_bounds_the_injection():
    """An opening of 0.01 mm, 9.4 wavelengths: the model of the thin screen does not hold, and the light behind it spreads past the
    mirror. The injected power, once the traced one as KNOWN, lies between zero and the source's."""

    hole = declared_component("P", "aperture", "hole", (-40.0, 0.0, 0.0), ALONG_X)
    analysis = _analyse(_fed(extra=(hole,), models=(stop_model("hole", opening_radius_mm="0.01", edge_radius_mm="12"),)), ON_RESONANCE)
    injected = analysis.quantity("injected_power_W")
    assert injected.state.value == "BOUNDED" and injected.value is None and (injected.interval.lower, injected.interval.upper) == (0.0, POWER)
    assert analysis.quantity("mode_matching_efficiency").state.value == "OUT_OF_MODEL_SCOPE"


def test_two_edges_the_pupil_samples_do_not_reach_are_not_taken_for_an_uncut_beam():
    """Two stops whose rims lie 0.4 mm to either side of the 0.3 mm beam take 0.4 % each, less than the trace's pupil samples show: the
    injection was the uncut beam's, KNOWN. It is bounded by what the first one lets through."""

    doc = _fed(extra=(_stop(12.4), _stop(-12.4, "B", -20.0)), models=(STOP,))
    analysis = _analyse(doc, ON_RESONANCE)
    injected = analysis.quantity("injected_power_W")
    share = _behind(_analyse(_fed(extra=(_stop(12.4),), models=(STOP,)), ON_RESONANCE)) / POWER
    assert 1.0 - share == pytest.approx(0.5 * math.erfc(math.sqrt(2.0) * 0.4 / _width(Q_SOURCE)), rel=0.02)  # (the rim is nearly straight)
    assert injected.state.value == "BOUNDED" and injected.interval.lower == 0.0 and injected.interval.upper == pytest.approx(POWER * share, rel=1e-12)
    assert analysis.arrays["injection"]["traced_arrival"]["cutting_surfaces"] == ["A/stop", "B/stop"]
    assert analysis.quantity("mode_matching_efficiency").state.value == "OUT_OF_MODEL_SCOPE"


def test_two_screens_in_the_beam_bound_the_powers_by_what_the_first_lets_through():
    """A second screen meets the field the first one diffracted, which is not computed: the injected power lies between 0 and the
    first one's open share of the source's power, and a target below reach is UNMET rather than undecided."""

    doc = _fed(extra=(_stop(12.1, at=-60.0),), models=(STOP,))
    doc["observations"].append(_absorber(0.1, at=-20.0))
    analysis = _analyse(doc, ON_RESONANCE, targets=[{"target_id": "t", "quantity_id": "circulating_power_W", "minimum": 150.0}])
    injected = analysis.quantity("injected_power_W")
    most = _behind(_analyse(_fed(extra=(_stop(12.1, at=-60.0),), models=(STOP,)), ON_RESONANCE))
    assert injected.state.value == "BOUNDED" and injected.value is None and injected.reason == "CAVITY_SOURCE_UNSUPPORTED"
    assert injected.interval.kind.value == "PROVEN" and injected.interval.lower == 0.0 and injected.interval.upper == pytest.approx(most, rel=1e-12)
    for quantity_id in POWERS:
        quantity = analysis.quantity(quantity_id)
        assert quantity.state.value == "BOUNDED" and quantity.value is None and quantity.interval.lower == 0.0
    assert analysis.quantity("transmitted_power_W").interval.upper == pytest.approx(most * PEAK, rel=1e-12)
    assert analysis.quantity("transmission").interval.upper == pytest.approx(PEAK, rel=1e-12)
    assert analysis.arrays["targets"][0]["assessment"] == "UNMET"
    assert "power_budget" not in analysis.arrays["injection"] and analysis.arrays["injection"]["power_W"] is None
    assert analysis.quantity("mode_matching_efficiency").state.value == "OUT_OF_MODEL_SCOPE"


def test_a_lens_partly_met_beside_the_chief_ray_bounds_the_powers_by_the_source_s():
    """A lens whose rim cuts the beam bends that part, which the model does not follow: at most the source's 2 W reach the mirror."""

    lens = declared_component("L", "lens", "pcx", (-40.0, 10.1, 0.0), ALONG_X)
    analysis = _analyse(_fed(extra=(lens,), models=(plano_convex_model("pcx"),), materials=[nbk7()]), ON_RESONANCE)
    injected = analysis.quantity("injected_power_W")
    assert injected.state.value == "BOUNDED" and (injected.interval.lower, injected.interval.upper) == (0.0, POWER)
    assert analysis.quantity("transmitted_power_W").interval.upper == pytest.approx(POWER * PEAK, rel=1e-12)
    # an absorbing edge behind it that takes 0.75 of the undisturbed beam is no bound: the lens may send its light past the edge
    doc = _fed(extra=(lens,), models=(plano_convex_model("pcx"),), materials=[nbk7()])
    doc["observations"].append(_absorber(-0.1, at=-20.0))
    assert _analyse(doc, ON_RESONANCE).quantity("injected_power_W").interval.upper == POWER


def test_a_screen_far_beside_the_beam_does_not_stand_in_the_way_of_a_cut_one():
    """A detector's absorbing face 40 mm beside the axis, behind the edge that cuts the beam: the values are those of the edge alone."""

    alone, beside = _fed(), _fed()
    for doc in (alone, beside):
        doc["observations"].append(_absorber(0.1))
    far = plane("far", (-20.0, 40.0, 0.0))
    far["absorbing"] = True
    beside["observations"].append(far)
    a, b = _analyse(alone, ON_RESONANCE), _analyse(beside, ON_RESONANCE)
    for quantity_id in ("injected_power_W", "mode_matching_efficiency", "transmitted_power_W", "circulating_power_W"):
        assert a.quantity(quantity_id) == b.quantity(quantity_id), quantity_id


def test_a_further_edge_the_modes_reach_limits_the_orders_resolved():
    """An open iris (2.5 mm) behind the cutting edge is clear of the 0.3 mm beam, but a mode of order N has the classical radius
    w sqrt(N + 1): five of them fit in the opening up to N = 1 there (w = 0.32 mm), so the orders stop at 1 and the values are the
    lower bounds of that order."""

    iris = declared_component("B", "aperture", "iris", (-20.0, 0.0, 0.0), ALONG_X)
    doc = _fed(extra=(iris,), models=(stop_model("iris", opening_radius_mm="2.5", edge_radius_mm="12"),))
    doc["observations"].append(_absorber(0.1))
    record = _analyse(doc, ON_RESONANCE).arrays["injection"]
    width = _width(MODE["q"] - 20.0)
    assert 5.0 * width * math.sqrt(2.0) < 2.5 < 5.0 * width * math.sqrt(3.0)
    assert record["resolved_order"] == record["order_limit"] == 1 and max(row["order"] for row in record["modes"]) == 1


def _turned(quaternion, degrees: float):
    """``quaternion`` turned by ``degrees`` about the Project's Z axis (the Hamilton product with the turn on the left)."""

    c, s = math.cos(math.radians(degrees) / 2.0), math.sin(math.radians(degrees) / 2.0)
    w, x, y, z = quaternion
    return (c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w)


def _beside_a_lens(opening: str, *, with_lens: bool = True, quaternion=ALONG_X, targets=None, level: float | None = None,
                   further: tuple[tuple[str, float], ...] = ()):
    """The source 901 mm before the input mirror, a plano-convex lens 11 mm after it, and a stop of round ``opening`` (radius, mm) 870 mm
    before the mirror; ``further``: more stops, each ``(opening, position on the axis in mm)``."""

    lens = (declared_component("L", "lens", "pcx", (-890.0, 0.0, 0.0), ALONG_X),) if with_lens else ()
    hole = (declared_component("P", "aperture", "hole", (-870.0, 0.0, 0.0), quaternion),) if opening else ()
    models = ((plano_convex_model("pcx"),) if with_lens else ()) + ((stop_model("hole", opening_radius_mm=opening, edge_radius_mm="12"),) if opening else ())
    hole += tuple(declared_component(f"P{k}", "aperture", f"hole{k}", (x, 0.0, 0.0), ALONG_X) for k, (_r, x) in enumerate(further))
    models += tuple(stop_model(f"hole{k}", opening_radius_mm=r, edge_radius_mm="12") for k, (r, _x) in enumerate(further))
    doc = cavity("500", "500", 300.0, extra=(source("S", (-901.0, 0.0, 0.0), wavelength_nm=LAMBDA_NM, waist_mm=0.3, power_w=POWER), *lens, *hole),
                 models=models, materials=[nbk7()] if with_lens else None)
    if level is not None:
        doc["numerical_settings"] = {"negligible_power_fraction": level}
    return _analyse(doc, ON_RESONANCE, **({} if targets is None else {"targets": targets}))


def _diffracted_least(full: float, behind: float) -> float:
    """The least that arrives of a beam that a screen cuts from ``full`` to ``behind`` in the trace: the field it takes has at most the
    share ``1 - behind / full`` of the source's power, and taking it lowers the field on the mirror by at most its norm."""

    return max(0.0, math.sqrt(full) - math.sqrt((1.0 - behind / full) * POWER)) ** 2


def test_a_stop_behind_a_lens_does_not_state_the_traced_power_as_arriving():
    """#363: the 0.011 mm opening behind a lens lets the trace's 7.2 mW through, of which the edge diffracts most past the 12.7 mm
    mirror (without the lens 19 % land on it). The injected power is bounded between zero and that, and a 2 mW minimum is not MET. A
    rim 0.6 mm from the axis takes 8e-6 of the beam the lens formed: the interval is as narrow as the field it takes allows."""

    full = _beside_a_lens("").quantity("injected_power_W")
    assert full.state.value == "KNOWN" and full.value < POWER  # (the lens's faces reflect some of the light)
    targets = [{"target_id": "t", "quantity_id": "injected_power_W", "minimum": 0.002}]
    hole = _beside_a_lens("0.011", targets=targets)
    injected = hole.quantity("injected_power_W")
    traced = hole.arrays["injection"]["traced_arrival"]["arriving_W"]
    assert 0.002 < traced < 0.01 * POWER
    assert injected.state.value == "BOUNDED" and injected.value is None and injected.reason == "CAVITY_SOURCE_UNSUPPORTED"
    assert injected.interval.kind.value == "PROVEN" and (injected.interval.lower, injected.interval.upper) == (0.0, traced)
    assert hole.arrays["targets"][0]["assessment"] == "INDETERMINATE"
    assert hole.quantity("mode_matching_efficiency").state.value == "OUT_OF_MODEL_SCOPE"
    rim = _beside_a_lens("0.6").quantity("injected_power_W")
    behind = rim.interval.upper
    assert rim.state.value == "BOUNDED" and 0.0 < 1.0 - behind / full.value < 1e-4
    assert rim.interval.lower == pytest.approx(_diffracted_least(full.value, behind), rel=1e-12) and 0.0 < rim.interval.lower < behind
    # with a negligible level of 1e-2 the 0.6 % between the two is below it: KNOWN, the interval beside the value
    coarse = _beside_a_lens("0.6", level=1e-2).quantity("injected_power_W")
    assert coarse.state.value == "KNOWN" and coarse.value == behind and (coarse.interval.lower, coarse.interval.upper) == (rim.interval.lower, behind)
    assert coarse.convergence.resolution == behind - rim.interval.lower and coarse.value_basis.omitted[0].part.value == "BELOW_NEGLIGIBLE_LEVEL"
    # a stop the beam is clear of keeps the lens's traced power
    assert _beside_a_lens("5").quantity("injected_power_W") == full


def test_a_second_stop_after_one_that_cuts_the_beam_lowers_the_least_that_arrives():
    """Review of #363: a 0.22 mm stop 870 mm before the mirror takes about 21 % of the beam the lens formed, more than the trace's
    Gaussian clip scope (10 %): behind it the trace carries only the sample rays that pass, and a second 0.22 mm stop 1 mm further on
    clears them, though alone it takes about 20 % of the unscreened beam. ``T_2 T_1 - 1 = -T_2 B_1 - B_2``: each stop subtracts the
    field it takes of the unscreened beam, so the least that arrives is ``(sqrt(A0) - sqrt(s_1 P0) - sqrt(s_2 P0))^2``, not the one
    stop's bound."""

    full = _beside_a_lens("").quantity("injected_power_W").value
    one = _beside_a_lens("0.22").quantity("injected_power_W")
    second = _beside_a_lens("", further=(("0.22", -869.0),)).quantity("injected_power_W")
    both = _beside_a_lens("0.22", further=(("0.22", -869.0),))
    injected = both.quantity("injected_power_W")
    s1, s2 = 1.0 - one.interval.upper / full, 1.0 - second.interval.upper / full
    assert 0.15 < s1 < 0.3 and 0.15 < s2 < 0.3
    least = max(0.0, math.sqrt(full) - math.sqrt(s1 * POWER) - math.sqrt(s2 * POWER)) ** 2
    assert injected.state.value == "BOUNDED" and injected.interval.kind.value == "PROVEN"
    assert injected.interval.upper == one.interval.upper
    assert injected.interval.lower == pytest.approx(least, rel=1e-9) and 0.0 < injected.interval.lower < 0.1 * one.interval.lower
    cuts = both.arrays["injection"]["traced_arrival"]["screen_cuts"]
    assert {cut["surface_id"].split("/")[0] for cut in cuts} == {"P", "P0"}
    assert sorted(cut["removed_fraction"] for cut in cuts) == pytest.approx(sorted([s1, s2]))


def test_a_stop_whose_traced_power_is_not_computed_at_the_mirror_still_bounds_the_injected_power():
    """#381: with the stop 870 mm before the mirror opened to 0.23-0.25 mm the trace does not compute the power that reaches the back
    of the mirror (the pupil rays behind the stop do not follow the beam's diffraction within reach of M1's clear aperture; the path's
    ``final_power_W`` is null, bounded by the power behind the stop). That light still arrives: the injected power is a bound, not 0 W
    and not out of scope. The trace still gives the share the stop takes, so the least is the per-screen one, and the interval moves
    with the opening as on both sides of that range (0.22 and 0.28 mm, where the trace computes the power)."""

    full = _beside_a_lens("").quantity("injected_power_W").value
    previous = (0.0, 0.0)
    for opening in ("0.22", "0.23", "0.24", "0.25", "0.28"):
        run = _beside_a_lens(opening)
        injected = run.quantity("injected_power_W")
        arrival = run.arrays["injection"]["traced_arrival"]
        assert injected.state.value == "BOUNDED" and injected.reason == "CAVITY_SOURCE_UNSUPPORTED", opening
        assert injected.interval.kind.value == "PROVEN" and arrival["arriving_at_least_W"] == injected.interval.lower
        lower, upper = injected.interval.lower, injected.interval.upper
        assert 0.0 < lower < upper < full and lower == pytest.approx(_diffracted_least(full, upper), rel=1e-9), opening
        assert lower > previous[0] and upper > previous[1], opening
        previous = (lower, upper)
        if opening in ("0.22", "0.28"):
            assert arrival["arriving_W"] == upper
        else:  # (the power at the mirror is not computed: not known, at most what passes the stop)
            assert arrival["arriving_W"] is None and arrival["arriving_at_most_W"] == upper and arrival["path_ids"] == ["S#0"]
            assert "M1/S1" in arrival["power_unknown_at"]
        assert run.quantity("circulating_power_W").state.value == "BOUNDED"


def test_the_bound_of_a_path_ending_on_the_mirror_is_its_own_not_one_raised_for_a_beam_it_branches(monkeypatch):
    """Review of #381: a modulator raises the bound of each beam it branches off under the parent's path id. The bound the path
    carries to the mirror is the one raised where its own power stops being computed (the end of its last segment with a computed
    power), not the least of every bound under its id: smaller bounds under the same id, before it and after it at that surface, leave
    the injected power's interval as it is."""

    from os_optics.validation import ray_paths

    real = ray_paths.validate_with_ray_paths
    added: list[str] = []

    def with_branch_bounds(request, **kwargs):
        result, paths = real(request, **kwargs)
        own = next((issue for issue in result.issues if (issue.numerical_context or {}).get("power_upper_bound_W") is not None
                    and (issue.numerical_context or {}).get("path_id") == "S#0"), None)
        if own is None:  # (a trace in which the path's power is computed)
            return result, paths
        added.append(own.location)
        bound = float(own.numerical_context["power_upper_bound_W"])

        def branch(location, share):
            return own.model_copy(update={"location": location, "numerical_context": {**own.numerical_context, "branched": True, "power_upper_bound_W": share * bound}})

        issues = list(result.issues)
        at = issues.index(own)
        issues[at:at + 1] = [branch("surface:P/stop", 0.5), own, branch(own.location, 0.25)]
        return result.model_copy(update={"issues": issues}), paths

    plain = _beside_a_lens("0.23").quantity("injected_power_W").interval
    monkeypatch.setattr(ray_paths, "validate_with_ray_paths", with_branch_bounds)
    run = _beside_a_lens("0.23")
    branched = run.quantity("injected_power_W").interval
    assert added == ["surface:M1/S1"] * len(added) and added and (branched.lower, branched.upper) == (plain.lower, plain.upper)
    assert run.arrays["injection"]["traced_arrival"]["arriving_at_most_W"] == plain.upper


def test_two_rims_known_within_the_negligible_level_keep_the_first_rim_alone_as_the_upper_end():
    """Review of #363: two 0.6 mm rims, 870 and 869 mm before the mirror, each take about 8e-6 of the beam the lens formed. With a
    negligible level of 2e-2 the injected power is KNOWN, its value the trace with both rims in place; the interval beside it runs from
    ``(sqrt(A0) - sqrt(s_1 P0) - sqrt(s_2 P0))^2`` to the proven most that arrives, the trace with the first rim alone (not the trace
    with both, which the light the first rim's edge diffracts may exceed)."""

    full = _beside_a_lens("").quantity("injected_power_W").value
    first = _beside_a_lens("0.6").quantity("injected_power_W").interval.upper
    second = _beside_a_lens("", further=(("0.6", -869.0),)).quantity("injected_power_W").interval.upper
    both = _beside_a_lens("0.6", further=(("0.6", -869.0),), level=2e-2)
    injected = both.quantity("injected_power_W")
    traced = both.arrays["injection"]["traced_arrival"]["arriving_W"]
    assert injected.state.value == "KNOWN" and injected.value == traced < first
    least = (math.sqrt(full) - math.sqrt((1.0 - first / full) * POWER) - math.sqrt((1.0 - second / full) * POWER)) ** 2
    assert injected.interval.kind.value == "PROVEN" and injected.interval.upper == first
    assert injected.interval.lower == pytest.approx(least, rel=1e-12) and injected.interval.lower < traced
    assert injected.convergence.resolution == first - injected.interval.lower
    assert injected.value_basis.omitted[0].part.value == "BELOW_NEGLIGIBLE_LEVEL"


def test_a_tilted_stop_does_not_state_the_traced_power_as_arriving():
    """A stop tilted by 10 degrees is left to the trace, which takes its share of the beam: the light its edge diffracts may miss the
    mirror, so the injected power is bounded; tilted, but clear of the beam, it leaves the source's power KNOWN."""

    tilted = _turned(ALONG_X, 10.0)
    for opening in ("0.011", "0.6"):
        injected = _beside_a_lens(opening, with_lens=False, quaternion=tilted).quantity("injected_power_W")
        assert injected.state.value == "BOUNDED" and injected.value is None, opening
        behind = injected.interval.upper
        assert behind < POWER and injected.interval.lower == pytest.approx(_diffracted_least(POWER, behind), rel=1e-12, abs=1e-15), opening
    clear = _beside_a_lens("5", with_lens=False, quaternion=tilted).quantity("injected_power_W")
    assert clear.state.value == "KNOWN" and clear.value == POWER


def test_a_beam_behind_a_screen_without_a_stated_detuning_is_bounded_over_every_detuning():
    """No detuning: TEM00 on resonance is a lower bound per channel, and the interval over every detuning holds it."""

    doc = _fed(extra=(_stop(12.1),), models=(STOP,))
    analysis = _analyse(doc, {"source_id": "S", "beam": "SOURCE"})
    at = analysis.quantity("at_tem00_resonance.transmitted_W")
    fixed = _analyse(doc, ON_RESONANCE).quantity("transmitted_power_W")
    assert at.value == pytest.approx(fixed.value, rel=1e-12) and at.interval.upper == pytest.approx(fixed.interval.upper, rel=1e-12)
    swept = analysis.quantity("transmitted_power_W").interval
    assert swept.lower < fixed.interval.lower and swept.upper >= fixed.interval.upper * (1.0 - 1e-9)


# ------------------------------------------------------------------------------------------------ the integrals themselves


def test_the_open_share_and_the_mode_content_do_not_depend_on_the_frame_of_a_round_beam():
    """A rectangle turned by any angle about the axis of a round beam cuts the same light: the open share, the TEM00 fraction and the
    sum over each order m + n (a rotation mixes modes only within their order) stay, to rounding."""

    section = Section(beam=0.4, mode=0.3, curvature=2.0)
    q_beam, q_mode = (1.0 / complex(math.pi * 0.0 + c, -LAMBDA_MM / (math.pi * w * w)) for c, w in ((2.0 * LAMBDA_MM / math.pi, 0.4), (0.0, 0.3)))
    eta = 2.0 * math.sqrt(q_beam.imag * q_mode.imag) / abs(q_beam - q_mode.conjugate())

    def turned(angle: float):
        c, s = math.cos(angle), math.sin(angle)
        plate = HalfPlanes(((c, s, 0.5), (-c, -s, -0.1), (-s, c, 0.3), (s, -c, 0.2)))  # (0.1 < u < 0.5, -0.2 < v < 0.3)
        share = open_share([(-1.0, plate)], (0.4, 0.4))
        content = mode_content([(-1.0, plate)], (section, section), (eta, eta), 6, share)
        return share, [math.fsum(f for m, n, f in content if m + n == order) for order in range(7)]

    share, orders = turned(0.0)
    def between(a, b):
        return 0.5 * (math.erf(math.sqrt(2.0) * b / 0.4) - math.erf(math.sqrt(2.0) * a / 0.4))
    assert share == pytest.approx(1.0 - between(0.1, 0.5) * between(-0.2, 0.3), rel=1e-13)
    for angle in (0.3, 0.5 * math.pi, 2.0, 1e-9):
        other, also = turned(angle)
        assert other == pytest.approx(share, rel=1e-13) and also == pytest.approx(orders, rel=1e-11), angle


@pytest.mark.parametrize("disc, radii", [((0.0, 0.0, 0.2), (0.3, 0.3)), ((0.35, -0.1, 0.25), (0.3, 0.5)), ((1000.05, 0.0, 1000.0), (0.3, 0.3)),
                                         ((0.0, 60.1, 60.0), (0.2, 0.6))])
def test_the_open_share_of_a_disc_equals_the_integral_over_its_chords(disc, radii):
    """The power a disc takes: the chord integral in closed form (erf), the other by SciPy's adaptive quadrature. A 1 m disc beside the
    beam is a straight edge to 1e-4."""

    cx, cy, r = disc

    def strip(x: float) -> float:
        half = math.sqrt(max(0.0, r * r - (x - cx) ** 2))
        a, b = (math.sqrt(2.0) * (cy + s * half) / radii[1] for s in (-1.0, 1.0))
        return math.sqrt(2.0 / math.pi) / radii[0] * math.exp(-2.0 * x * x / radii[0] ** 2) * 0.5 * (math.erf(b) - math.erf(a))

    low, high = max(cx - r, -6.0 * radii[0]), min(cx + r, 6.0 * radii[0])
    marks = [low + 10.0 ** -k for k in range(1, 7)]  # (the chord opens steeply at the rim)
    taken = quad(strip, low, high, epsabs=1e-14, limit=1000, points=marks)[0]
    assert 1.0 - open_share([(-1.0, Disc(cx, cy, r))], radii) == pytest.approx(taken, abs=1e-10)


def test_a_screen_is_clear_only_where_no_edge_comes_within_five_radii():
    """The clearance is read from the edges, for a beam of radii 0.2 and 0.4 mm along the sections; the difference 1 - share cannot tell."""

    radii = (0.2, 0.4)
    plate = (-1.0, Disc(0.0, 0.0, 12.0))
    assert is_clear([plate, (1.0, Disc(0.0, 0.0, 2.01))], radii) and not is_clear([plate, (1.0, Disc(0.0, 0.0, 1.99))], radii)
    assert not is_clear([plate, (1.0, Disc(0.1, 0.0, 2.01))], radii)
    assert is_clear([(-1.0, Disc(0.0, 14.01, 12.0))], radii) and not is_clear([(-1.0, Disc(0.0, 13.99, 12.0))], radii)
    assert not is_clear([plate], radii) and not is_clear([plate, (1.0, Disc(0.0, 0.0, 5.0)), (-1.0, Disc(0.0, 0.0, 0.05))], radii)
    # (a hole in an absorbing plane; a half plane at 1.01 / 0.99 mm across the narrow section, 2.01 across the wide one)
    assert is_clear([(-1.0, Disc(0.0, 0.0, 6.0)), (1.0, Disc(0.0, 0.0, 2.5))], radii)
    assert is_clear([(-1.0, HalfPlanes(((-1.0, 0.0, -1.01),)))], radii) and not is_clear([(-1.0, HalfPlanes(((-1.0, 0.0, -0.99),)))], radii)
    assert is_clear([(-1.0, HalfPlanes(((0.0, 1.0, -2.01),)))], radii) and not is_clear([(-1.0, HalfPlanes(((0.0, 1.0, -1.99),)))], radii)


# ------------------------------------------------------------------------------------------------ a source of a higher-order mode


@pytest.mark.parametrize("order", [1, 2, 3])
def test_the_bound_of_a_source_with_m2_above_one_holds_for_a_pure_higher_order_mode(order):
    """A source cannot declare its mode order; HG_n0 has M^2 = 2 n + 1 in its section, and a source with that M^2 is bounded as light
    not resolved. The cavity's own HG_n0, all the power in one mode, at every detuning: the complex field sum lies inside the
    interval and reaches its upper end on resonance. The capabilities say so."""

    doc = _fed()
    doc["components"][-1]["source_model"]["m2"] = 2.0 * order + 1.0
    analysis = _analyse(doc, {"source_id": "S", "beam": "SOURCE", "detuning_Hz": 0.0})
    quantity = analysis.quantity("transmitted_power_W")
    assert quantity.state.value == "BOUNDED" and quantity.value is None and quantity.reason == "SOURCE_NOT_FUNDAMENTAL_MODE"
    powers = [POWER * _airy(0.99, 0.009, 0.99, 0.009, 1.0, delta)["transmitted"] for delta in np.linspace(0.0, 2.0 * math.pi, 721)]
    assert quantity.interval.lower <= min(powers) and max(powers) == pytest.approx(quantity.interval.upper, rel=1e-10)
    injection = json_api.capabilities()["cavity_analysis"]["injection"]
    assert any("mode order" in item and "M^2 = 2 m + 1" in item for item in injection["out_of_model"])


def test_a_path_crossing_the_surface_where_its_power_stops_twice_does_not_take_a_first_pass_bound_as_its_own(monkeypatch):
    """#406: where a path crosses the surface at which the trace stops computing its power twice (a modulator crossed on the way out
    and back), a bound raised there under the path's id may come from an earlier pass. The bound the path carries is then
    the power arriving there on its last pass, never the smaller first-pass one: the injected power's upper end is not understated."""

    from os_optics.validation import ray_paths

    real = ray_paths.validate_with_ray_paths
    seen: list[tuple[float, float]] = []

    def crossing_twice(own_raised: bool):
        def trace(request, **kwargs):
            result, paths = real(request, **kwargs)
            own = next((issue for issue in result.issues if (issue.numerical_context or {}).get("power_upper_bound_W") is not None
                        and (issue.numerical_context or {}).get("path_id") == "S#0"), None)
            if own is None:  # (a trace in which the path's power is computed)
                return result, paths
            path = next(path for path in result.paths if path.path_id == "S#0")
            last = max(k for k, segment in enumerate(path.segments) if segment.power_end_W is not None)
            assert "surface:" + path.segments[last].end_surface_id == own.location
            bound = float(own.numerical_context["power_upper_bound_W"])
            seen.append((bound, path.segments[last].power_end_W))
            # (a first pass through the same surface, its power computed, before the pass on which it stops being computed)
            twice = path.model_copy(update={"segments": (*path.segments[:last], path.segments[last], *path.segments[last:])})
            first_pass = own.model_copy(update={"numerical_context": {**own.numerical_context, "power_upper_bound_W": 0.25 * bound}})
            issues = list(result.issues)
            at = issues.index(own)
            issues[at:at + 1] = [first_pass, own] if own_raised else [first_pass]
            return result.model_copy(update={"issues": issues, "paths": tuple(twice if p is path else p for p in result.paths)}), paths
        return trace

    plain = _beside_a_lens("0.23").quantity("injected_power_W").interval
    for own_raised in (True, False):
        monkeypatch.setattr(ray_paths, "validate_with_ray_paths", crossing_twice(own_raised))
        run = _beside_a_lens("0.23")
        twice = run.quantity("injected_power_W").interval
        # (here the power arriving at the mirror's back is the path's own bound: the interval is the plain one)
        assert seen and all(arriving == bound for bound, arriving in seen)
        assert (twice.lower, twice.upper) == (plain.lower, plain.upper)
        assert run.arrays["injection"]["traced_arrival"]["arriving_at_most_W"] == twice.upper


def test_screen_node_budget_is_distinct_from_the_thin_screen_validity_limit():
    doc = _fed(extra=(_stop(12.4),), models=(STOP,))
    analysis = _analyse(doc, ON_RESONANCE, work_limits={"screen_nodes": 1})
    injected = analysis.quantity("injected_power_W")
    assert injected.state.value == "BOUNDED" and injected.interval.upper == POWER
    arrival = analysis.arrays["injection"]["traced_arrival"]
    assert arrival["screen_nodes"] == 1 and arrival["screen_nodes_exceeded"] == ["A/stop"]
