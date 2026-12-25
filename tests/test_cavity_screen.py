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
from scipy.special import erf, eval_hermite, gammaln

from declared_helpers import declared_component, flint, plano_convex_model, sequence, stop_model, surface, nbk7
from local_helpers import ALONG_X, plane
from os_optics.local import json_api
from os_optics.local.cavity_screen import Disc, HalfPlanes, Section, mode_content, open_share
from test_cavity_injection import LAMBDA_MM, PARTIAL, POWER, _airy, _g_mode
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
    assert _value(analysis, "injected_power_W") == pytest.approx(POWER * share, rel=1e-12)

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
    assert abs(budget["closure_residual_W"]) < 1e-13 and budget["injected_W"] == _value(analysis, "injected_power_W")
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
    injected = _value(analysis, "injected_power_W")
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
    assert _value(analysis, "injected_power_W") == pytest.approx(POWER * share * (1.0 - ((n - 1.0) / (n + 1.0)) ** 2), rel=1e-9)
    q = 1.0 / (1.0 / MODE["q"] - (n - 1.0) / 500.0) - 6.0 / n - 34.0  # (the face's power (1 - n) / R undone; 34 mm from the edge to the plate)
    p = 0.5j * K * (1.0 / Q_SOURCE - (1.0 / q).conjugate())
    c = 2.0 / math.pi / (_width(Q_SOURCE) * _width(q)) * math.pi / p * 0.5 * (1.0 + erf(np.sqrt(p) * 0.1))
    assert _value(analysis, "mode_matching_efficiency") == pytest.approx(abs(c) ** 2 / share, rel=1e-10)


def test_two_screens_in_the_beam_bound_the_powers_by_what_the_first_lets_through():
    """A second screen meets the field the first one diffracted, which is not computed: the injected power lies between 0 and the
    first one's open share of the source's power, and a target below reach is UNMET rather than undecided."""

    doc = _fed(extra=(_stop(12.1, at=-60.0),), models=(STOP,))
    doc["observations"].append(_absorber(0.1, at=-20.0))
    analysis = _analyse(doc, ON_RESONANCE, targets=[{"target_id": "t", "quantity_id": "circulating_power_W", "minimum": 150.0}])
    injected = analysis.quantity("injected_power_W")
    most = _value(_analyse(_fed(extra=(_stop(12.1, at=-60.0),), models=(STOP,)), ON_RESONANCE), "injected_power_W")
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
    """An open iris (1.5 mm) behind the cutting edge is clear of the 0.3 mm beam, but a mode of order N has the classical radius
    w sqrt(N + 1): three of them fit in the opening up to N = 1 there (w = 0.32 mm), so the orders stop at 1 and the values are the
    lower bounds of that order."""

    iris = declared_component("B", "aperture", "iris", (-20.0, 0.0, 0.0), ALONG_X)
    doc = _fed(extra=(iris,), models=(stop_model("iris", opening_radius_mm="1.5", edge_radius_mm="12"),))
    doc["observations"].append(_absorber(0.1))
    record = _analyse(doc, ON_RESONANCE).arrays["injection"]
    width = _width(MODE["q"] - 20.0)
    assert 3.0 * width * math.sqrt(2.0) < 1.5 < 3.0 * width * math.sqrt(3.0)
    assert record["resolved_order"] == record["order_limit"] == 1 and max(row["order"] for row in record["modes"]) == 1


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
