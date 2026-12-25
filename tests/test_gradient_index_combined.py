"""A gradient-index medium with a radial and an axial gradient, ``n(r, z)^2 = N(z)^2 - (n0 g r)^2`` with
``N(z) = n0 + a1 z + a2 z^2 + a3 z^3`` (``optics/rays/gradient.py`` ``CombinedLegs``), from its legs to a Project's results.

Independent references, computed here: the ray equation ``d/ds (n t) = grad n`` integrated in arc length by SciPy (``integrate``
of the axial tests, with optical path, length and parallel transport), Snell's law and the Fresnel transmittances of the
faces by hand, and the paraxial matrix in the variable ``S = int dz / N`` (SciPy ``quad``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from os_optics._vendor.shared_contracts.optical_design import ProjectDocumentV2
from os_optics.contracts import AxialGradientIndexMaterial
from os_optics.local import LocalRunError, lower_project, run_optical_project
from os_optics.local.compile import ProjectResolver, compile_declared, paraxial_matrix
from os_optics.optics.rays import gradient

from test_gradient_index_axial_faces import (
    G,
    N0,
    TERMS,
    WAVELENGTH,
    axial_material,
    axial_n,
    check_chief,
    integrate,
    plane_entry,
    plane_exit,
    radial_material,
    reference_path,
    rod_project,
    sequence_rod,
    sphere_entry,
    sphere_exit,
)

W = N0 * G


def medium(terms=TERMS, g: float = G):
    """``(n, grad n)`` of the profile as functions of a point."""

    a1, a2, a3 = (*terms, 0.0, 0.0)[:3]
    w2 = (N0 * g) ** 2

    def axis(z):
        return N0 + a1 * z + a2 * z * z + a3 * z ** 3

    def index(r) -> float:
        return math.sqrt(axis(r[2]) ** 2 - w2 * (r[0] ** 2 + r[1] ** 2))

    def grad(r) -> np.ndarray:
        return np.array([-w2 * r[0], -w2 * r[1], axis(r[2]) * (a1 + 2.0 * a2 * r[2] + 3.0 * a3 * r[2] ** 2)]) / index(r)

    return index, grad


def combined_material() -> dict:
    return {**axial_material(), "material_id": "CGRIN", "gradient": radial_material()["gradient"]}


def leg_of(profile, start, tilt, z_end):
    direction = np.array([tilt[0], tilt[1], 1.0]) / math.sqrt(1.0 + tilt[0] ** 2 + tilt[1] ** 2)
    leg, along = gradient.legs(profile, np.array([start[0]]), np.array([start[1]]), np.zeros(1), direction[None, :], 0.0, z_end)
    assert isinstance(leg, gradient.CombinedLegs) and bool(along[0]) and not bool(leg.turns()[0])
    return leg, direction


@pytest.mark.parametrize("start, tilt, terms, g, z_end", [
    ((0.3, 0.0), (0.0, 0.0), TERMS, G, 12.0),
    ((0.2, -0.1), (0.05, 0.08), TERMS, G, 12.0),
    ((0.5, 0.3), (-0.2, 0.25), TERMS, G, 12.0),
    ((0.4, 0.1), (0.1, -0.2), (1e-4,), G, 150.0),  # (seven periods)
    ((0.1, 0.0), (1.0, 0.2), (-0.12,), 0.05, 3.7),  # (steep, towards its turning point: 74 degrees from the axis at the end)
])
def test_combined_legs_match_the_integrated_ray_equation(start, tilt, terms, g, z_end) -> None:
    index, grad = medium(terms, g)
    leg, direction = leg_of(gradient.CombinedProfile(N0, terms, g), start, tilt, z_end)
    e = np.cross(direction, [0.3, 1.0, 0.2])
    e = e / np.linalg.norm(e)
    reference = integrate(index, grad, np.array([*start, 0.0]), direction, lambda r: r[2] - z_end, e)
    x, y, z, dx, dy = leg.at(leg.z_len)
    np.testing.assert_allclose([x[0], y[0], z[0]], reference["point"], atol=1e-8)
    out = np.array([dx[0], dy[0], 1.0]) / math.sqrt(1.0 + dx[0] ** 2 + dy[0] ** 2)
    np.testing.assert_allclose(out, reference["direction"], atol=1e-8)
    assert float(leg.exit_index()[0]) == pytest.approx(index(reference["point"]), rel=1e-9)
    assert float(leg.optical_path()[0]) == pytest.approx(reference["opl"], rel=1e-10)
    assert float(leg.lengths()[0]) == pytest.approx(reference["length"], rel=1e-10)
    points, tangents = leg.points(leg.point_count())
    np.testing.assert_allclose(points[-1, 0], reference["point"], atol=1e-8)
    carried = gradient.transported(points, tangents, e[None, :])[0]
    np.testing.assert_allclose(carried, reference["e"] / np.linalg.norm(reference["e"]), atol=2e-6)
    # the largest distance from the axis on the way
    assert float(leg.largest_r2()[0]) == pytest.approx(float(np.max(np.sum(leg.points(4096)[0][:, 0, :2] ** 2, axis=1))), rel=1e-5)
    # the second half of the leg on its own
    half = leg.between(0.5 * z_end, z_end)
    np.testing.assert_allclose(np.array(half.at(half.z_len))[:, 0], np.array([x[0], y[0], z[0], dx[0], dy[0]]), rtol=1e-9, atol=1e-11)
    assert float((leg.between(0.0, 0.5 * z_end).lengths() + half.lengths())[0]) == pytest.approx(reference["length"], rel=1e-10)


def test_the_two_gradients_alone_are_the_limits_of_the_combined_medium() -> None:
    start, tilt, z_end = (0.4, -0.2), (0.1, 0.15), 12.0
    direction = np.array([[*tilt, 1.0]]) / math.sqrt(1.0 + tilt[0] ** 2 + tilt[1] ** 2)
    args = (np.array([start[0]]), np.array([start[1]]), np.zeros(1), direction, 0.0, z_end)
    for one, combined in ((gradient.Profile(N0, G), gradient.CombinedProfile(N0, (1e-13,), G)),
                          (gradient.AxialProfile(N0, TERMS), gradient.CombinedProfile(N0, TERMS, 1e-7))):
        a, b = gradient.legs(one, *args)[0], gradient.legs(combined, *args)[0]
        np.testing.assert_allclose(np.array(b.at(b.z_len)), np.array(a.at(a.z_len)), rtol=1e-9)
        assert float(b.optical_path(combined)[0]) == pytest.approx(float(a.optical_path(one)[0]), rel=1e-11)
        assert float(b.lengths(combined)[0]) == pytest.approx(float(a.lengths(one)[0]), rel=1e-11)


def test_the_group_path_and_its_dispersion_are_the_integrals_along_the_ray() -> None:
    """``n0(l)``, ``g(l)`` linear and quadratic in the wavelength: ``n - l dn/dl`` and ``l^3 / 2 pi d2n/dl2`` of the profile, by
    finite differences at fixed points of the integrated ray."""

    lam, z_end, start, tilt = 800.0, 12.0, (0.5, 0.2), (-0.1, 0.12)
    dn0, d2n0, dg = -3e-5, 8e-8, 2e-5

    def index_at(r, wavelength):
        x = wavelength - lam
        n0, g = N0 + dn0 * x + 0.5 * d2n0 * x * x, G + dg * x
        on_axis = n0 + TERMS[0] * r[2] + TERMS[1] * r[2] ** 2 + TERMS[2] * r[2] ** 3
        return math.sqrt(on_axis ** 2 - (n0 * g) ** 2 * (r[0] ** 2 + r[1] ** 2))

    index, grad = medium()
    leg, direction = leg_of(gradient.CombinedProfile(N0, TERMS, G, dn0, d2n0, dg), start, tilt, z_end)

    def rhs(_s, y):
        r, n, h = y[:3], index(y[:3]), 5.0
        less, more = index_at(r, lam - h), index_at(r, lam + h)
        return np.concatenate([y[3:6] / n, grad(r), [n - lam * (more - less) / (2.0 * h), lam ** 3 / (2.0 * math.pi) * (more - 2.0 * n + less) / h ** 2]])

    def stop(_s, y):
        return y[2] - z_end

    stop.terminal = True
    y0 = np.concatenate([[*start, 0.0], index((*start, 0.0)) * direction, [0.0, 0.0]])
    end = solve_ivp(rhs, (0.0, 100.0), y0, method="DOP853", rtol=1e-11, atol=1e-13, events=stop).y_events[0][0]
    group, gdd = leg.group(leg.profile, lam, 1.0)
    assert group == pytest.approx(end[6], rel=1e-8)
    assert gdd == pytest.approx(end[7], rel=1e-5)


# ------------------------------------------------------------------------------------------------------- the Project path


def test_a_material_with_both_gradients_lowers_to_one_medium() -> None:
    document = rod_project(sequence_rod("CGRIN", "10", edge="2", clear="1.9"), combined_material())
    (rod,) = [m for m in lower_project(document, catalog=None).request.project.materials if isinstance(m, AxialGradientIndexMaterial)]
    assert rod.coefficients_per_mm == TERMS and rod.gradient.per_mm == G
    # (without a radial gradient the material's JSON form is what it was)
    alone = lower_project(rod_project(sequence_rod("AGRIN", "10", edge="2", clear="1.9"), axial_material()), catalog=None).request
    (axial,) = [m for m in alone.project.materials if isinstance(m, AxialGradientIndexMaterial)]
    assert axial.gradient is None and "gradient" not in axial.model_dump(mode="json")


@pytest.mark.parametrize("start, tilt", [((0.3, 0.0), 0.0), ((0.3, 0.0), 0.05), ((-0.4, 0.2), -0.08)])
def test_a_beam_through_a_combined_rod_follows_the_ray_equation(start, tilt: float) -> None:
    run = run_optical_project(rod_project(sequence_rod("CGRIN", "10", edge="2", clear="1.9"), combined_material(), start=start, tilt=tilt,
                                          out_at=13.0), catalog=None)
    reference = reference_path(start, tilt, plane_entry((0, 0, 0), (0, 0, -1)), plane_exit(10.0), *medium())
    check_chief(run, "project:CGRIN@G1", reference)
    # (about a skew chief ray the transfer couples the beam's axes, as in a radial rod: no Gaussian state, the ray data stand)
    assert {i.code.value for i in run.result.issues} == ({"GAUSSIAN_TWISTED_ASTIGMATISM"} if start[1] else set())


def test_a_beam_through_a_combined_rod_with_curved_faces_follows_the_ray_equation() -> None:
    run = run_optical_project(rod_project(sequence_rod("CGRIN", "10", "8", "-12", edge="2", clear="1.9"), combined_material(),
                                          start=(0.4, -0.2), out_at=14.0), catalog=None)
    reference = reference_path((0.4, -0.2), 0.0, sphere_entry(0.0, 8.0), sphere_exit(10.0, -12.0), *medium())
    check_chief(run, "project:CGRIN@G1", reference)
    assert run.status == "PASS"


def _gap(length: float) -> np.ndarray:
    s = quad(lambda z: 1.0 / axial_n((0, 0, z)), 0.0, length, epsabs=1e-13, epsrel=1e-13)[0]
    return np.array([[math.cos(W * s), math.sin(W * s) / W], [-W * math.sin(W * s), math.cos(W * s)]])


def test_the_gaussian_beam_through_a_combined_rod_takes_its_paraxial_matrix() -> None:
    run = run_optical_project(rod_project(sequence_rod("CGRIN", "10", edge="2", clear="1.9"), combined_material(), waist=0.1, out_at=12.0),
                              catalog=None)
    (arrival,) = next(o for o in run.result.observations if o.observation_id == "OUT").arrivals
    (a, b), (c, d) = _gap(10.0)
    q = complex(0.0, math.pi * 0.1 * 0.1 / (WAVELENGTH * 1e-6))
    expected = (a * q + b) / (c * q + d) + 2.0
    assert arrival.beam.gaussian.valid
    for found in (arrival.beam.gaussian.q_x_mm, arrival.beam.gaussian.q_y_mm):
        assert complex(*found) == pytest.approx(expected, rel=1e-6)


def test_the_paraxial_matrix_of_a_combined_lens_with_curved_faces() -> None:
    document = ProjectDocumentV2.model_validate(rod_project(sequence_rod("CGRIN", "10", "8", "-12", edge="2", clear="1.9"), combined_material()))
    element = compile_declared("G1", document.optical_model("ROD"), ProjectResolver(document))
    first = np.array([[1.0, 0.0], [-(N0 - 1.0) / 8.0, 1.0]])
    last = np.array([[1.0, 0.0], [-(1.0 - axial_n((0, 0, 10.0))) / -12.0, 1.0]])
    np.testing.assert_allclose(np.array(paraxial_matrix(element, WAVELENGTH)), last.dot(_gap(10.0)).dot(first), rtol=1e-12, atol=1e-14)


def test_a_ray_reaching_the_side_of_a_combined_rod_ends_out_of_model_scope() -> None:
    run = run_optical_project(rod_project(sequence_rod("CGRIN", "10", edge="0.6", clear="0.5"), combined_material(), start=(0.3, 0.0), tilt=0.3),
                              catalog=None)
    assert "GRADIENT_INDEX_UNSUPPORTED" in {i.code.value for i in run.result.issues} and run.status == "OUT_OF_MODEL_SCOPE"


@pytest.mark.parametrize("change, match", [
    # (on the axis the index stays above 1.51; at the rod's side sqrt(1.517^2 - (1.6 x 0.45 x 2)^2) = 0.48)
    (lambda m: m["gradient"].update(gradient_constant_per_mm="0.45"), "falls below index 1"),
    (lambda m: m["gradient"].update(gradient_constant_per_mm=None, gradient_rows=[
        {"wavelength_nm": "500", "gradient_constant_per_mm": "0.3"}, {"wavelength_nm": "700", "gradient_constant_per_mm": "0.3"}]), "cover the valid band"),
])
def test_a_combined_medium_outside_the_rules_is_refused(change, match: str) -> None:
    material = combined_material()
    change(material)
    with pytest.raises(LocalRunError, match=match):
        lower_project(rod_project(sequence_rod("CGRIN", "10", edge="2", clear="1.9"), material), catalog=None)
