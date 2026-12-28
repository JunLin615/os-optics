"""Diffractive phases on refracting faces: ray directions, optical paths, paraxial power, Gaussian beams, scalar efficiency and
the light in the orders the trace does not follow.

The references are written here with numpy alone: a sequential trace that applies the generalised grating equation in one step
at a conic face (the Engine refracts first and adds the order's tangential part after it), a numerical Fourier integral over
one zone for the efficiency, and thin-lens and ABCD algebra for the systems.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from surface_fact_helpers import assert_facts

from os_optics import ValidationRequest, evaluate
from os_optics._vendor.shared_contracts.optical_design import ProjectDocumentV2
from os_optics.assembly_plan.declared import _transmissive
from os_optics.contracts import DiffractivePhase, DiffractiveRelief
from os_optics.local import CavityError, cavity_analysis, paraxial_analysis
from os_optics.optics.surfaces.diffractive import lower_diffractive, order_efficiency
from os_optics.results.geometric_psf import GeometricPSFError, trace_geometric_psf_grid
from os_optics.results.sensor_imaging import sensor_imaging, unavailable_quantities
from os_optics.results.sequential import sequential_train

from declared_helpers import declared_component, nbk7, sequence, surface, with_models
from test_cavity_analysis import two_mirror_cavity
from through_focus_cases import evaluated
from local_helpers import free, plane, project, q_through, rayleigh_range, run, source

LINES = {"F": 486.1327, "d": 587.5618, "C": 656.2725}
NM = 1e-6


def bk7(wavelength_nm: float) -> float:
    lam2 = (wavelength_nm / 1000.0) ** 2
    pairs = ((1.03961212, 0.00600069867), (0.231792344, 0.0200179144), (1.01046945, 103.560653))
    return math.sqrt(1.0 + sum(b * lam2 / (lam2 - c) for b, c in pairs))


# ------------------------------------------------------------------------------------------------ the reference trace


class Face:
    """A rotationally symmetric face about the z axis with an even asphere and a phase ``sum a_i (r / radius)^(2 i)``."""

    def __init__(self, z, curvature=0.0, conic=0.0, terms=(), phase=(), radius=1.0, order=1):
        self.z, self.c, self.k, self.terms, self.phase, self.radius, self.order = z, curvature, conic, terms, phase, radius, order

    def sag(self, s):
        return self.c * s / (1 + math.sqrt(1 - (1 + self.k) * self.c**2 * s)) + sum(a * s ** (i + 2) for i, a in enumerate(self.terms))

    def slope(self, s):
        """d sag / d(r^2)."""
        return self.c / (2 * math.sqrt(1 - (1 + self.k) * self.c**2 * s)) + sum((i + 2) * a * s ** (i + 1) for i, a in enumerate(self.terms))

    def path(self, s, nm):
        """The order's optical path and its derivative with respect to r^2."""
        waves, u = self.order * nm * NM / (2 * math.pi), s / self.radius**2
        return (waves * sum(a * u ** (i + 1) for i, a in enumerate(self.phase)),
                waves * sum((i + 1) * a * u**i for i, a in enumerate(self.phase)) / self.radius**2)


def reference(point, direction, faces, indices, nm, z_end):
    """``(point, direction, optical path)`` at ``z_end`` of one ray through the faces, ``indices`` before, between and after."""
    p, d = np.array(point, float), np.array(direction, float) / np.linalg.norm(direction)
    opl = 0.0
    for face, n1, n2 in zip(faces, indices, indices[1:]):
        t = (face.z - p[2]) / d[2]
        for _ in range(60):
            q = p + t * d
            s = q[0] ** 2 + q[1] ** 2
            g = face.slope(s)
            step = (q[2] - face.z - face.sag(s)) / (d[2] - 2 * g * (q[0] * d[0] + q[1] * d[1]))
            t -= step
        p = p + t * d
        opl += n1 * t
        s = p[0] ** 2 + p[1] ** 2
        g = face.slope(s)
        normal = np.array([-2 * g * p[0], -2 * g * p[1], 1.0]) / math.sqrt(1 + 4 * g * g * s)
        value, first = face.path(s, nm)
        k = n1 * d + np.array([2 * first * p[0], 2 * first * p[1], 0.0])  # (the phase does not depend on z)
        k -= (k @ normal) * normal
        d = (k + math.sqrt(n2 * n2 - k @ k) * normal) / n2
        opl += value
    t = (z_end - p[2]) / d[2]
    return p + t * d, d, opl + indices[-1] * t


# ------------------------------------------------------------------------------------------------ Engine requests


GLASS_INDEX = 1.5
PHASE = {"normalization_radius_mm": 5.0, "coefficients_rad": [-120.0, 9.0, -1.5]}


def face(name, z, curvature, before, after, *, conic=0.0, terms=(), diffractive=None, radius=8.0):
    interaction = {"kind": "refract"} if diffractive is None else {"kind": "refract", "diffractive": diffractive}
    return {"surface_id": name, "geometry": "sag", "origin_mm": [0, 0, z], "normal": [0, 0, 1], "u_axis": [1, 0, 0], "curvature_per_mm": curvature,
            "conic": conic, "aspheric_coefficients": list(terms), "aperture": {"shape": "circle", "radius_mm": radius},
            "medium_negative": before, "medium_positive": after, "interaction": interaction}


def ball(name, z, radius, before, after, diffractive, clear=8.0):
    """A sphere's vertex cap at ``z`` with its centre at ``z + radius``."""
    inside, outside = (after, before) if radius > 0 else (before, after)
    return {"surface_id": name, "geometry": "sphere", "center_mm": [0, 0, z + radius], "radius_mm": abs(radius), "cap_axis": [0, 0, -1 if radius > 0 else 1],
            "aperture_radius_mm": clear, "medium_positive": outside, "medium_negative": inside, "interaction": {"kind": "refract", "diffractive": diffractive}}


def request(faces, *, start=(0.0, 0.0, -20.0), direction=(0.0, 0.0, 1.0), nm=550.0, waist=0.2, end=60.0, absorbing=False, reverse=False, medium=None):
    d = np.array(direction, float) / np.linalg.norm(direction)
    up = np.array([0.0, 1.0, 0.0]) - d[1] * d
    up /= np.linalg.norm(up)
    x = np.cross(up, d)
    m = np.column_stack([x, up, d])
    w = math.sqrt(max(0.0, 1 + np.trace(m))) / 2
    q = [w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)]
    laser = {"instance_id": "laser", "pose": {"position_mm": list(start), "quaternion_wxyz": q},
             "source": {"source_id": "laser", "spectrum": [{"wavelength_nm": nm, "weight": 1.0}], "power_W": 1.0, "waist_radius_x_mm": waist, "waist_radius_y_mm": waist}}
    glass = {"material_id": "glass", "kind": "constant", "valid_wavelength_nm": [300, 2000], "refractive_index": GLASS_INDEX,
             "absorption_coefficient_per_mm": 0}
    sensor = {"observation_id": "sensor", "pose": {"position_mm": [0, 0, end]}, "aperture": {"shape": "circle", "radius_mm": 30}, "absorbing": absorbing}
    if medium:
        sensor["medium"] = medium
    return ValidationRequest.model_validate({"project": {"components": [laser, {"instance_id": "lens", "surfaces": faces}], "materials": [glass],
                                                         "observations": [sensor]}})


def arrival(result):
    (plane_,) = result.observations
    (found,) = plane_.arrivals
    return found


def codes(result):
    return {issue.code for issue in result.issues}


# ------------------------------------------------------------------------------------------------ efficiency


def fourier(order, alpha, levels=None, samples=240_000):
    """The share of one zone's light in ``order``: the Fourier integral of a ramp of ``alpha`` waves, or of its N steps."""
    x = (np.arange(samples) + 0.5) / samples
    ramp = x if levels is None else np.floor(x * levels) / levels
    return abs(np.mean(np.exp(2j * np.pi * (alpha * ramp - order * x)))) ** 2


@pytest.mark.parametrize("levels, share", [(2, 0.405), (4, 0.811), (8, 0.950), (16, 0.987)])
def test_a_multilevel_relief_at_its_design_wavelength_has_the_textbook_efficiency(levels, share):
    assert order_efficiency(1, 1.0, levels) == pytest.approx(share, abs=5e-4)
    assert order_efficiency(1, 1.0, levels) == pytest.approx((math.sin(math.pi / levels) / (math.pi / levels)) ** 2, rel=1e-13)


@pytest.mark.parametrize("levels", (None, 2, 3, 8))
@pytest.mark.parametrize("order, alpha", [(1, 1.0), (1, 1.25), (1, 0.6), (0, 0.6), (2, 1.8), (-1, 1.3), (-1, -0.9), (9, 1.0), (0, 2.0)])
def test_the_efficiency_is_the_fourier_coefficient_of_the_relief(order, alpha, levels):
    assert order_efficiency(order, alpha, levels) == pytest.approx(fourier(order, alpha, levels), abs=2e-9)


@pytest.mark.parametrize("levels", (None, 4))
def test_the_orders_together_carry_all_the_light(levels):
    assert sum(order_efficiency(m, 1.21, levels) for m in range(-20_000, 20_001)) == pytest.approx(1.0, abs=3e-5)


def test_a_germanium_kinoform_loses_light_at_the_edges_of_the_mid_infrared():
    """1.32 um deep in an index of 4.02: 8.349, 6.262 and 5.009 rad of relief and 69.1 %, 100 % and 87.2 % at 3, 4 and 5 um."""
    relief = lower_diffractive(DiffractivePhase(normalization_radius_mm=1.0, coefficients_rad=(1.0,), relief=DiffractiveRelief(depth_um=1.32))).relief
    waves = [relief.delay_waves(nm, 3.02, None) for nm in (3000.0, 4000.0, 5000.0)]
    assert [2 * math.pi * a for a in waves] == pytest.approx([8.349, 6.262, 5.009], abs=1e-3)
    assert [order_efficiency(1, a) for a in waves] == pytest.approx([0.691, 1.0, 0.872], abs=1e-3)


def test_a_relief_depth_and_its_design_wavelength_state_the_same_light():
    depth_nm = 550.0 / (GLASS_INDEX - 1.0)  # (one wave of delay at 550 nm)
    by_depth = {**PHASE, "relief": {"depth_um": depth_nm / 1000.0}}
    by_line = {**PHASE, "relief": {"design_wavelength_nm": 550.0}}
    powers = [arrival(evaluate(request([face("S", 0.0, 0.0, "air", "glass", diffractive=d), face("T", 3.0, 0.0, "glass", "air")], nm=633.0))).beam.power_W
              for d in (by_depth, by_line)]
    fresnel = 0.96**2
    assert powers[0] == pytest.approx(powers[1], rel=1e-12)
    assert powers[1] == pytest.approx(fresnel * np.sinc(1 - 550 / 633) ** 2, rel=1e-12)


# ------------------------------------------------------------------------------------------------ rays


CASES = {
    "on a plane": ((0.0, 0.0, ()), (1.7, -0.9), (0.0, 0.0, 1.0)),
    "on a conic, oblique": ((0.02, -0.6, (3e-6, -4e-9)), (-2.1, 1.3), (0.12, -0.07, 1.0)),
    "on a steep concave conic": ((-0.05, 0.4, ()), (2.4, 2.0), (-0.2, 0.05, 1.0)),
}


@pytest.mark.parametrize("order", (1, -2))
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("first", (True, False))
def test_rays_follow_the_generalised_grating_equation(case, order, first):
    """Position, direction and optical path of an oblique ray through a lens whose front or back conic carries the phase."""
    (curvature, conic, terms), (x, y), direction = CASES[case]
    spec = {**PHASE, "order": order, "ideal_efficiency": True}
    start = (x, y, -10.0)
    nm = 632.8
    conic_face = dict(conic=conic, terms=terms, diffractive=spec)
    if first:
        faces = [face("S", 0.0, curvature, "air", "glass", **conic_face), face("T", 4.0, 0.0, "glass", "air")]
        reference_faces = [Face(0.0, curvature, conic, terms, PHASE["coefficients_rad"], 5.0, order), Face(4.0)]
    else:
        faces = [face("S", 0.0, 0.0, "air", "glass"), face("T", 4.0, curvature, "glass", "air", **conic_face)]
        reference_faces = [Face(0.0), Face(4.0, curvature, conic, terms, PHASE["coefficients_rad"], 5.0, order)]
    found = arrival(evaluate(request(faces, start=start, direction=direction, nm=nm)))
    air = 1.0  # (an Engine request's default surroundings)
    point, d, path = reference(start, direction, reference_faces, [air, GLASS_INDEX, air], nm, 60.0)
    assert found.beam.position_mm == pytest.approx(tuple(point), abs=1e-9)
    assert found.beam.direction == pytest.approx(tuple(d), abs=1e-12)
    assert found.beam.optical_path_length_mm == pytest.approx(path, abs=1e-9)
    assert found.ray_opl_defined


def test_a_phase_between_equal_media_bends_light_by_the_grating_equation():
    spec = {**PHASE, "ideal_efficiency": True}
    result = evaluate(request([face("S", 0.0, 0.0, "air", "air", diffractive=spec)], start=(1.5, 0.0, -10.0), nm=800.0))
    slope = 800.0 * NM / (2 * math.pi) * sum(2 * (i + 1) * a * 1.5 ** (2 * i + 1) / 5.0 ** (2 * i + 2) for i, a in enumerate(PHASE["coefficients_rad"]))
    found = arrival(result)
    assert found.beam.direction[0] == pytest.approx(slope / found.beam.gaussian.medium_index, abs=1e-13)
    assert found.beam.power_W == pytest.approx(1.0, abs=1e-12)


# ------------------------------------------------------------------------------------------------ Gaussian beams


@pytest.mark.parametrize("surface_kind", ("sphere", "conic", "plane"))
@pytest.mark.parametrize("x, tilt", [(0.0, 0.0), (2.0, 0.0), (1.5, 0.15)])
def test_a_beams_wavefront_has_the_curvature_of_its_neighbouring_rays(surface_kind, x, tilt):
    """A collimated beam focused by one face, met off axis and obliquely in the meridional plane: the real part of 1/q along
    and across that plane is the rate at which reference rays beside the chief ray converge."""
    radius = 60.0
    spec = {**PHASE, "ideal_efficiency": True}
    nm, waist, start, direction = 550.0, 0.05, (x, 0.0, -1.0), (tilt, 0.0, 1.0)
    shape = {"sphere": ball("S", 0.0, radius, "air", "glass", spec), "conic": face("S", 0.0, 1 / radius, "air", "glass", conic=-1.7, diffractive=spec),
             "plane": face("S", 0.0, 0.0, "air", "glass", diffractive=spec)}[surface_kind]
    result = evaluate(request([shape], start=start, direction=direction, nm=nm, waist=waist, end=5.0, medium="glass"))
    found = arrival(result)
    g = found.beam.gaussian
    assert g.valid
    air = 1.0  # (an Engine request's default surroundings)
    ref = Face(0.0, {"sphere": 1 / radius, "conic": 1 / radius, "plane": 0.0}[surface_kind], {"sphere": 0.0, "conic": -1.7, "plane": 0.0}[surface_kind],
               (), PHASE["coefficients_rad"], 5.0, 1)
    # A beam whose Rayleigh range z_R is long keeps 1/q = 1/(z + i z_R): the reference takes the q-transfer of its ray matrix.
    d0 = np.array(direction) / np.linalg.norm(direction)
    in_plane, across = np.cross([0.0, 1.0, 0.0], d0), np.array([0.0, 1.0, 0.0])
    h = 1e-4

    def at_plane(offset, angle):
        return reference(np.array(start) + offset, d0 + angle, [ref], [air, GLASS_INDEX], nm, 5.0)

    p0, out, _ = at_plane(np.zeros(3), np.zeros(3))
    axes = {"x": (in_plane, np.cross([0.0, 1.0, 0.0], out)), "y": (across, across)}
    q_in = 1j * math.pi * waist**2 * air / (nm * NM)
    for name, (e_in, e_out) in axes.items():
        m = np.zeros((2, 2))
        for column, (dx, da) in enumerate(((h, 0.0), (0.0, h))):
            (pa, da_, _), (pb, db_, _) = at_plane(dx * e_in, da * e_in), at_plane(-dx * e_in, -da * e_in)
            # (the ray's distance from the chief ray across it: the plane is not perpendicular to the beam)
            back = [p - ((p - p0) @ out) / (v @ out) * v for p, v in ((pa, da_), (pb, db_))]
            m[0, column] = (back[0] - back[1]) @ e_out / (2 * h)
            m[1, column] = (da_ - db_) @ e_out / (2 * h)
        expected = (m[0, 0] * q_in + m[0, 1]) / (m[1, 0] * q_in + m[1, 1])
        along = max(("x", "y"), key=lambda k: abs(np.dot(g.e1 if k == "x" else g.e2, e_out)))
        got = complex(*(g.q_x_mm if along == "x" else g.q_y_mm))
        assert got == pytest.approx(expected, rel=2e-6)


# ------------------------------------------------------------------------------------------------ paraxial systems


def plate(diffractive, *, radius=None, thickness="4", clear="9", nm=633.0, waist=0.5, screen=100.0, absorbing=False):
    """A declared N-BK7 lens with its front radius ``radius`` whose flat back carries the phase."""
    faces = [surface(1, "0", radius=radius, clear=clear), surface(2, thickness, clear=clear, **({"diffractive": diffractive} if diffractive else {}))]
    document = project([source(wavelength_nm=nm, waist_mm=waist), declared_component("L", "lens", "L")], [plane("p", (screen, 0.0, 0.0))])
    if absorbing:
        document["observations"][0]["absorbing"] = True
    return with_models(document, [{"model_id": "L", "model": sequence(faces, ["N-BK7"])}], [nbk7()])


def matrix(document, nm):
    return np.array(paraxial_analysis(document, {"components": ["L"], "wavelength_nm": nm}, catalog=None)["system"]["abcd"])


def test_a_flat_kinoform_has_the_power_and_the_dispersion_of_a_diffractive_lens():
    """``-m lambda A_1 / (pi R^2)`` at every wavelength, and with it the Abbe number ``d / (F - C)``, -3.45."""
    a1, r = -400.0, 10.0
    power = {}
    for name, nm in LINES.items():
        document = plate({"normalization_radius_mm": "10", "coefficients_rad": ["-400", "12"]}, nm=nm)
        power[name] = -matrix(document, nm)[1, 0]
        assert power[name] == pytest.approx(-nm * NM * a1 / (math.pi * r * r), rel=1e-12)
    assert power["d"] / (power["F"] - power["C"]) == pytest.approx(-3.4534, abs=1e-4)


def test_the_gaussian_beam_agrees_with_the_paraxial_matrix():
    document = plate({"normalization_radius_mm": "10", "coefficients_rad": ["-400"], "ideal_efficiency": True}, radius="80")
    found = arrival(run(document).result).beam.gaussian
    m = matrix(document, 633.0)
    q = q_through(free(96.0) @ m @ free(200.0), 1j * rayleigh_range(0.5, 633.0))
    assert complex(*found.q_x_mm) == pytest.approx(q, rel=1e-8)


def achromat(share):
    """A 100 mm plano-convex N-BK7 singlet whose flat back has the part ``share`` of the power in a diffractive phase."""
    n, f = bk7(LINES["d"]), 100.0
    r1 = (n - 1.0) * f / (1.0 - share)
    a1 = -share / f * math.pi * 10.0**2 / (LINES["d"] * NM)
    phase = None if share == 0.0 else {"normalization_radius_mm": "10", "coefficients_rad": [f"{a1:.12g}"], "ideal_efficiency": True}
    return plate(phase, radius=f"{r1:.12g}")


def test_a_hybrid_singlet_corrects_the_primary_colour_of_its_glass():
    nu_glass = (bk7(LINES["d"]) - 1) / (bk7(LINES["F"]) - bk7(LINES["C"]))
    share = -3.452 / (-3.452 - nu_glass)  # (phi_g / nu_g + phi_d / nu_d = 0)
    assert 0.04 < share < 0.06

    def shift(document):
        focal = {name: -1.0 / matrix(document, nm)[1, 0] for name, nm in LINES.items()}
        assert focal["d"] == pytest.approx(100.0, rel=2e-3)  # (the faces are 4 mm apart)
        return focal["C"] - focal["F"]

    plain, hybrid = shift(achromat(0.0)), shift(achromat(share))
    assert plain == pytest.approx(100.0 / nu_glass, rel=0.01)
    assert abs(hybrid) < plain / 40


def test_the_traced_light_of_the_hybrid_has_that_colour_too():
    """The Gaussian beam's waist behind the lens at the F and C lines."""
    nu_glass = (bk7(LINES["d"]) - 1) / (bk7(LINES["F"]) - bk7(LINES["C"]))

    def shift(share):
        out = []
        for nm in (LINES["F"], LINES["C"]):
            document = achromat(share)
            document["components"][0]["source_model"].update(wavelength_nm=nm, waist_radius_mm=1.5)
            out.append(arrival(run(document).result).beam.gaussian.waist_distance_x_mm)
        return out[1] - out[0]

    assert abs(shift(-3.452 / (-3.452 - nu_glass))) < abs(shift(0.0)) / 10


# ------------------------------------------------------------------------------------------------ the power budget


def ledger(result):
    return dict(result.power_budget.total_sinks)


RELIEF = {"normalization_radius_mm": "10", "coefficients_rad": ["-300"], "relief": {"design_wavelength_nm": "587.5618"}}
SINK = "UNTRACED_DIFFRACTION_ORDERS"


def test_light_in_other_orders_is_a_named_loss_and_bounds_what_a_plane_may_receive():
    """The order's share of the transmitted light arrives; the rest and the reflection are one named sink, and an absorbing
    plane states them as what may still reach it."""
    result = run(plate(RELIEF, absorbing=True)).result
    n, nd = bk7(633.0), bk7(587.5618)
    t1 = 1 - ((n - 1) / (n + 1)) ** 2
    share = np.sinc(1 - 587.5618 / 633.0 * (n - 1) / (nd - 1)) ** 2
    sent = 1e-3 * t1 * t1 * share
    found, sinks = arrival(result), ledger(result)
    assert found.beam.power_W == pytest.approx(sent, rel=1e-9)
    assert sinks[SINK] == pytest.approx(1e-3 * t1 - sent, rel=1e-9)
    assert result.power_budget.conserved
    (screen,) = result.observations
    assert not screen.power_complete
    assert screen.power_upper_bound_W >= screen.total_power_W + sinks[SINK] * (1 - 1e-9)
    (note,) = [i for i in result.issues if i.code == "DIFFRACTIVE_ORDERS_NOT_TRACED"]
    assert_facts(note, wavelength_nm=633.0, order=1, efficiency=pytest.approx(share, rel=1e-9))


def test_without_a_relief_the_order_is_traced_and_its_power_is_only_bounded():
    bare = {k: v for k, v in RELIEF.items() if k != "relief"}
    unknown, ideal = run(plate(bare, absorbing=True)).result, run(plate({**bare, "ideal_efficiency": True}, absorbing=True)).result
    issue = next(i for i in unknown.issues if i.code == "DIFFRACTIVE_EFFICIENCY_NOT_STATED")
    assert_facts(issue, wavelength_nm=633.0, order=1)
    a, b = arrival(unknown).beam, arrival(ideal).beam
    assert a.power_W is None and b.power_W > 0
    assert a.gaussian.q_x_mm == b.gaussian.q_x_mm and a.direction == b.direction and a.optical_path_length_mm == b.optical_path_length_mm
    (screen,) = unknown.observations
    assert screen.total_power_W is None
    assert screen.power_upper_bound_W >= b.power_W * (1 - 1e-12)
    assert unknown.power_budget.conserved and ledger(unknown)[SINK] >= b.power_W
    assert not codes(ideal) & {"DIFFRACTIVE_EFFICIENCY_NOT_STATED", "DIFFRACTIVE_ORDERS_NOT_TRACED"}


def test_a_relief_blazed_for_the_opposite_order_sends_the_traced_one_nothing_at_its_design_wavelength():
    away = {**RELIEF, "relief": {"design_wavelength_nm": "633", "blaze_order": -1}}
    result = run(plate(away)).result
    assert ledger(result)[SINK] == pytest.approx(9.58e-4, rel=1e-3)
    assert ledger(result).get("ESCAPED", 0.0) < 1e-15


def test_fine_zones_carry_a_warning_that_the_scalar_efficiency_is_too_high():
    edge = 1.77  # (the outermost rays of the beam; there the last phase is flat, and its finest zones lie further in)
    turned = ["100000", f"{-100000 * 100 / (2 * edge**2):.12g}"]
    specs = [{**RELIEF, "coefficients_rad": a} for a in (["-300"], ["-60000"], turned)]
    found = [run(plate(d, waist=1.5, screen=8.0)).result for d in specs]
    assert ["DIFFRACTIVE_EFFICIENCY_APPROXIMATE" in codes(r) for r in found] == [False, True, True]
    # A quadratic phase has slope 2 |a1| r / R², greatest at the last of eight equal-power rings.
    outer = 1.5 * math.sqrt(math.log(16.0) / 2.0)
    period = 2 * math.pi * 10**2 / (2 * 60000 * outer)
    share = np.sinc(1 - 587.5618 / 633.0 * (bk7(633.0) - 1) / (bk7(587.5618) - 1)) ** 2
    issue = next(i for i in found[1].issues if i.code == "DIFFRACTIVE_EFFICIENCY_APPROXIMATE")
    assert_facts(issue, wavelength_nm=633.0, order=1, efficiency=pytest.approx(share, rel=1e-9),
                 zone_period_mm=pytest.approx(period, rel=1e-9))


def test_a_flat_plate_with_a_phase_is_assembled_as_a_lens():
    """(A tilt that a plane window allows moves the focus of a flat diffractive lens.)"""
    kinds = [_transmissive(ProjectDocumentV2.model_validate(plate(d)).optical_models[0]) for d in (None, RELIEF)]
    assert kinds == ["WINDOW", "LENS"]


def test_an_order_that_does_not_propagate_ends_the_path_with_its_light_accounted_for():
    spec = {**PHASE, "coefficients_rad": [-3.0e5], "ideal_efficiency": True}
    result = evaluate(request([face("S", 0.0, 0.0, "air", "glass", diffractive=spec)], start=(4.0, 0.0, -10.0), end=20.0, medium="glass"))
    issue = next(i for i in result.issues if i.code == "DIFFRACTIVE_ORDER_NONPROPAGATING")
    assert_facts(issue, wavelength_nm=550.0, order=1)
    assert not result.observations[0].arrivals
    assert result.power_budget.conserved and ledger(result)[SINK] == pytest.approx(1.0, abs=1e-9)
    assert result.observations[0].status != "PASS"


# ------------------------------------------------------------------------------------------------ analyses that follow the light


def imaging_request(diffractive, *, curvature=0.02, sensor=93.0):
    stop = {"surface_id": "stop", "geometry": "plane", "origin_mm": [0, 0, -5], "normal": [0, 0, 1], "aperture": {"shape": "circle", "radius_mm": 2.0},
            "interaction": {"kind": "aperture_stop"}}
    base = request([face("S", 0.0, curvature, "air", "glass"), face("T", 4.0, 0.0, "glass", "air", diffractive=diffractive)], end=sensor)
    document = base.model_dump(mode="json", exclude_none=True)
    document["project"]["components"] = [{"instance_id": "stop", "surfaces": [stop]}, document["project"]["components"][1]]
    return ValidationRequest.model_validate(document)


def imaging(engine_request, nm):
    return sensor_imaging(engine_request, {
        "observation_id": "sensor", "spectrum": [{"wavelength_nm": nm, "weight": 1.0}], "reference_wavelength_nm": nm, "optical_axis": [0, 0, 1],
        "fields": [{"field_id": "axis", "angle_deg": 0.0, "azimuth_deg": 0.0}], "frequencies_cyc_per_mm": [20.0], "pupil_samples": [33, 65],
        "sensor_shifts_mm": [0.0], "convergence": {"mtf_absolute": 0.02, "relative_illumination_absolute": 0.02}})


def test_the_sequential_trace_of_imaging_follows_the_order_both_ways():
    spec = {**PHASE, "ideal_efficiency": True}
    train = sequential_train(imaging_request(spec), "sensor", optical_axis=(0.0, 0.0, 1.0))
    medium = train.medium(550.0)
    points = np.array([[0.4, 1.1, -20.0], [-1.3, 0.2, -20.0], [0.0, 0.0, -20.0]])
    directions = np.array([[0.02, -0.01, 1.0], [0.0, 0.03, 1.0], [0.0, 0.0, 1.0]])
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    rays = train.trace(medium, points, directions)
    air = medium.ambient
    for i in range(3):
        point, d, path = reference(points[i], directions[i], [Face(0.0, 0.02), Face(4.0, phase=PHASE["coefficients_rad"], radius=5.0)],
                                   [air, GLASS_INDEX, air], 550.0, 93.0)
        assert rays.point[i] == pytest.approx(point, abs=1e-9) and rays.direction[i] == pytest.approx(d, abs=1e-12)
        assert rays.opl[i] - rays.opl[2] == pytest.approx(path - reference(points[2], directions[2], [Face(0.0), Face(4.0)], [air, GLASS_INDEX, air], 550.0, 93.0)[2],
                                                          abs=1e-9)
    back = train.trace(medium, rays.point, -rays.direction, reverse=True)
    assert np.cross(back.direction, -directions) == pytest.approx(np.zeros((3, 3)), abs=1e-12)
    assert back.interface_power() == pytest.approx(rays.interface_power(), rel=1e-12)

    ahead = train.continue_rays(medium, points, directions)
    ok, hits = train.continue_back(medium, ahead.point, -ahead.direction)
    assert ok.all() and np.array(hits) == pytest.approx(np.array(ahead.hits), abs=1e-9)


def quantity(document, name):
    (value,) = {q["value"] for q in document["quantities"] if q["quantity_id"].endswith(name)}
    return value


def test_the_paraxial_matrix_and_the_beam_hold_for_light_from_the_other_side():
    phase = {"normalization_radius_mm": "10", "coefficients_rad": ["-400"], "ideal_efficiency": True}
    document = plate(phase, radius="80")
    document["components"][1]["nominal_pose"]["quaternion_wxyz"] = [0.5, -0.5, -0.5, 0.5]  # (local +Z along -X)
    m = matrix(document, 633.0)
    n = bk7(633.0)
    power = 400 * 633.0 * NM / (math.pi * 100)
    expected = np.array([[1, 0], [-(n - 1) / 80, 1]]) @ free(4.0 / n) @ np.array([[1, 0], [-power, 1]])
    assert m == pytest.approx(expected, rel=1e-9, abs=1e-12)
    q = q_through(free(100.0) @ m @ free(196.0), 1j * rayleigh_range(0.5, 633.0))
    assert complex(*arrival(run(document).result).beam.gaussian.q_x_mm) == pytest.approx(q, rel=1e-8)


def test_a_cavity_with_a_diffractive_face_is_refused():
    document = two_mirror_cavity("100", "100", 120.0, extra=(declared_component("L", "lens", "L", (60.0, 0.0, 0.0)),))
    lens = plate(RELIEF)
    document["optical_models"] += lens["optical_models"]
    document["model_materials"] = lens["model_materials"]
    with pytest.raises(CavityError, match="diffractive"):
        cavity_analysis(document, {"components": ["M1", "L", "M2"], "wavelength_nm": 1064.0})


@pytest.fixture(scope="module")
def runs():
    """The same lens with an ideal order, with a stated relief and with neither."""
    bare = {k: v for k, v in RELIEF.items() if k != "relief"}
    return {name: evaluated(plate(d, radius="50", waist=1.0, screen=90.0))
            for name, d in (("ideal", {**bare, "ideal_efficiency": True}), ("relief", RELIEF), ("unstated", bare))}


def test_sensor_imaging_transmits_the_orders_share_or_says_that_it_is_not_known():
    specs = {"ideal": {**PHASE, "ideal_efficiency": True}, "relief": {**PHASE, "relief": {"design_wavelength_nm": 500.0}}, "unstated": PHASE}
    documents = {name: imaging(imaging_request(spec), 550.0) for name, spec in specs.items()}
    light = {name: d["fields"][0]["traces"][0]["colours"][0]["transmitted_dc_mm2"] for name, d in documents.items()}
    assert light["relief"] / light["ideal"] == pytest.approx(np.sinc(1 - 500 / 550) ** 2, rel=1e-12)
    # (the slope a ray at a small height leaves with: the front face's power, and behind 4 mm of glass the phase's)
    front, phase = (GLASS_INDEX - 1) * 0.02, 120 * 550 * NM / (math.pi * 25)
    assert documents["ideal"]["focal_length"]["value"] == pytest.approx(1 / (front + phase * (1 - front * 4 / GLASS_INDEX)), rel=1e-6)
    assert not unavailable_quantities(documents["ideal"])
    assert "light in untraced diffraction orders" in documents["relief"]["model"]["not_included"]
    assert {reason for _, _, reason in unavailable_quantities(documents["unstated"])} == {"INTERFACE_RESPONSE_NOT_ESTABLISHED"}


def test_ghosts_bound_the_light_the_structure_sends_elsewhere(runs):
    found = {}
    for name, results in runs.items():
        document = results.ghosts("p").model_dump(mode="json", by_alias=True)
        found[name] = {q["quantity_id"].removeprefix("SRC#0."): q for q in document["quantities"]}
    assert found["relief"]["primary_power_relative_to_line"]["value"] == pytest.approx(
        found["ideal"]["primary_power_relative_to_line"]["value"] * 0.981694, rel=1e-5)
    assert found["relief"]["unlisted_power_upper_relative_to_line"]["value"] >= 0.0569
    unknown = found["unstated"]["primary_power_relative_to_line"]
    assert unknown["state"] == "BOUNDED" and unknown["interval"]["lower"] == 0.0
    assert "unlisted_power_upper_relative_to_primary" not in found["unstated"]


def test_a_transmitted_psf_needs_the_efficiency(runs):
    def grid(name, weighting):
        return trace_geometric_psf_grid(runs[name], "p", source_id="SRC", field_x_deg=[0.0], field_y_deg=[0.0], launch_grid=9, weighting=weighting)

    grid("relief", "transmitted")
    grid("unstated", "uniform")
    with pytest.raises(GeometricPSFError, match="states no efficiency"):
        grid("unstated", "transmitted")
