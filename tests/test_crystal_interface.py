"""The power split at a bare crystal face for any direction of the optic axes (``optics/polarization/crystal_interface.py``), and
the beams of polarizing prisms met by skew light: every transmitted, leaked and rejected beam's direction and power.

The reference is ``anisotropic_interface`` (Berreman's 4 x 4 first-order form, its waves from a numerical eigen-decomposition;
no code shared with the Engine): the incident plane wave is taken through the prism face by face, and each beam's power is the
product of the flux ratios. The two unskewed Glan prisms also have closed forms (Snell's law and the isotropic Fresnel
coefficients at n_o for the rejected ordinary wave).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics import builders as B
from os_optics.errors import ErrorCode
from os_optics.errors.issue_facts import issue_fact_keys
from os_optics.local import run_optical_project
from os_optics.native_library import build_native_model
from os_optics.optics.polarization import crystal_interface, uniaxial

from anisotropic_interface import PlaneWave, _berreman, _frame, _modes, _psi, cross, entering, isotropic_eps, uniaxial_eps
from helpers import arrivals, issue_codes, run
from local_helpers import ALONG_Y, POWER_W
from local_helpers import plane as design_plane
from test_birefringent_crystals import NE, NO, POWER, body, by_mode, crystal, plane, project, source
from test_native_crystals import CLASSES_CRYSTAL, N_O, place, t_normal



# ------------------------------------------------------------------------------------------------- one face, any axes


def _random_unit(rng) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _engine_face(incident: PlaneWave, normal, before, after) -> dict[tuple[str, str | None], float]:
    """The Engine's shares of one incident wave at a face between two media (an index, or a ``uniaxial.Crystal``)."""

    k_in, n = np.real(incident.K)[None, :], np.asarray(normal, dtype=float)[None, :]
    kt = k_in - (k_in @ n[0])[:, None] * n
    s = np.cross(k_in, n)
    s = s / np.linalg.norm(s)
    sides, names = [], []
    for label, medium, forward in (("t", after, True), ("r", before, False)):
        if isinstance(medium, uniaxial.Crystal):
            waves = [uniaxial.outgoing(kt, n, medium, None, mode, forward, s, 1e-12) for mode in (uniaxial.ORDINARY, uniaxial.EXTRAORDINARY)]
            sides.append(crystal_interface.side(waves, kt, n, s, medium, None, forward))
            names += [(label, "o"), (label, "e")]
        else:
            waves = [uniaxial.outgoing(kt, n, None, medium, None, forward, s, 1e-12)]
            sides.append(crystal_interface.side(waves, kt, n, s, None, medium, forward))
            names += [(label, None), (label, None)]
    size = float(np.sqrt(np.vdot(incident.E, incident.E).real))
    field = (incident.E / size)[None, :]
    weight = np.array([incident.flux(n[0]) / (size * size)])
    solved = crystal_interface.solve(field, k_in, weight, n, s, *sides)
    assert abs(solved.balance[0]) < 1e-12
    out: dict[tuple[str, str | None], float] = {}
    for name, amplitude in zip(names, np.concatenate([solved.transmitted[0], solved.reflected[0]])):
        out[name] = out.get(name, 0.0) + abs(amplitude) ** 2
    return out


@pytest.mark.parametrize("kind", ["into a crystal", "out of a crystal", "between two crystals"])
def test_any_face_splits_the_power_as_the_exact_plane_wave_solution(kind: str) -> None:
    """Up to 300 random faces per kind (axes, normal, incidence and polarization, negative and positive crystals, with one or both
    waves totally reflected on either side): each wave's share of the power equals the exact solution's to 1e-11."""

    rng = np.random.default_rng(30)
    evanescent = compared = 0
    for _ in range(300):
        n_o, n_e = rng.uniform(1.35, 2.3, size=2)
        first = uniaxial.Crystal(n_o, n_e, _random_unit(rng), None, None, 633.0)
        m_o, m_e = rng.uniform(1.35, 2.3, size=2)
        second = uniaxial.Crystal(m_o, m_e, _random_unit(rng), None, None, 633.0)
        n_iso = float(rng.uniform(1.0, 1.8))
        direction, normal = _random_unit(rng), _random_unit(rng)
        if direction @ normal < 0.0:
            normal = -normal
        if direction @ normal < 0.05:
            continue
        before = n_iso if kind == "into a crystal" else first
        after = n_iso if kind == "out of a crystal" else second

        def eps(medium):
            return uniaxial_eps(medium.n_o, medium.n_e, medium.axis) if isinstance(medium, uniaxial.Crystal) else isotropic_eps(medium)

        if kind == "into a crystal":
            incident = entering(direction, rng.normal(size=3) + 1j * rng.normal(size=3), n_iso)
        else:  # one of the crystal's waves: of the wave-normal equation at a random direction
            along = float(direction @ first.axis)
            if rng.random() < 0.5:
                incident = PlaneWave(n_o * direction, np.cross(first.axis, direction).astype(complex))
            else:
                index = 1.0 / math.sqrt(along * along / n_o**2 + (1.0 - along * along) / n_e**2)
                d_field = first.axis - along * direction  # (D transverse to the wave normal, in the plane of the axis)
                incident = PlaneWave(index * direction, (np.linalg.inv(eps(first)) @ d_field).astype(complex))
            if incident.flux(normal) <= 1e-3:
                continue
        compared += 1
        exact = cross(incident, normal, eps(before), eps(after))
        assert abs(exact.balance()) < 1e-10
        engine = _engine_face(incident, normal, before, after)
        for label, medium, waves in (("t", after, exact.transmitted), ("r", before, exact.reflected)):
            if not isinstance(medium, uniaxial.Crystal):
                assert engine[(label, None)] == pytest.approx(sum(exact.share(w) for w in waves), abs=1e-11)
                evanescent += not waves
                continue
            want = {"o": 0.0, "e": 0.0}
            for w in waves:
                want["o" if abs(np.linalg.norm(w.K) - medium.n_o) < 1e-9 else "e"] = exact.share(w)
            evanescent += len(waves) < 2
            for mode in ("o", "e"):
                assert engine[(label, mode)] == pytest.approx(want[mode], abs=1e-11), (kind, label, mode)
    assert evanescent > 10 and compared > 270


# ------------------------------------------------------------------------------------------------- whole prisms


def _prism(alpha_deg: float, axis_a, axis_b, *, gap_mm: float = 0.0, side: bool = False):
    """Two prisms along x split by a plane at ``alpha`` (normal (cos alpha, sin alpha, 0)); with ``side`` prism A has a side face at
    y = -6 that the light reflected at the split leaves through."""

    alpha = math.radians(alpha_deg)
    n = np.array([math.cos(alpha), math.sin(alpha), 0.0])
    shift = tuple(float(v) for v in n * gap_mm / 2.0)
    first = [plane("entrance", (-5.0, 0, 0), (-1, 0, 0), "air", "a", radius=6.0)]
    second = []
    if gap_mm == 0.0:
        first.append(plane("split", (0, 0, 0), n, "b", "a"))
    else:
        first.append(plane("split_1", tuple(-v for v in shift), n, "air", "a"))
        second.append(plane("split_2", shift, n, "b", "air"))
    if side:
        first.append(plane("side", (-6.0 / math.tan(2.0 * alpha), -6.0, 0), (0, -1, 0), "air", "a", radius=3.5))
    second.append(plane("exit", (5.0, 0, 0), (1, 0, 0), "air", "b"))
    return [crystal(axis_a, "a"), crystal(axis_b, "b")], [body("A", *first), body("B", *second)], n


def _mode(wave: PlaneWave) -> str:
    return "o" if abs(np.linalg.norm(wave.K) - NO) < 1e-9 else "e"


def _reference(direction, polarization_deg: float, axis_a, axis_b, n, *, gap: bool, basis) -> tuple[dict, dict]:
    """The exact beams behind the exit face and behind prism A's side face: ``{waves taken: (direction, power W)}``."""

    air, eps_a, eps_b = isotropic_eps(1.0), uniaxial_eps(NO, NE, axis_a), uniaxial_eps(NO, NE, axis_b)
    x = np.array([1.0, 0.0, 0.0])
    psi = math.radians(polarization_deg)
    face = cross(entering(direction, math.cos(psi) * basis[0] + math.sin(psi) * basis[1], 1.0), x, air, eps_a)
    through, rejected = {}, {}
    for in_a in face.transmitted:
        share = face.share(in_a)
        split = cross(in_a, n, eps_a, air if gap else eps_b)
        if gap and not split.transmitted:
            for back in split.reflected:
                out = cross(back, np.array([0.0, -1.0, 0.0]), eps_a, air)
                for leaving in out.transmitted:
                    rejected[_mode(in_a) + _mode(back)] = (leaving.ray(), POWER * share * split.share(back) * out.share(leaving))
        for crossing in split.transmitted:
            if gap:
                second = cross(crossing, n, air, eps_b)
                entered = [(w, split.share(crossing) * second.share(w)) for w in second.transmitted]
            else:
                entered = [(crossing, split.share(crossing))]
            for in_b, passed in entered:
                out = cross(in_b, x, eps_b, air)
                for leaving in out.transmitted:
                    through[_mode(in_a) + _mode(in_b)] = (leaving.ray(), POWER * share * passed * out.share(leaving))
    return through, rejected


def _compare(found: dict, expected: dict) -> None:
    for modes, (direction, power) in expected.items():
        if power < 1e-15 * POWER:
            continue
        arrival = found[modes]
        np.testing.assert_allclose(arrival.beam.direction, direction, atol=1e-11)
        assert arrival.beam.power_W == pytest.approx(power, rel=1e-7), modes
    assert all(expected[m][1] > 0.0 for m in found)


Y, Z, X = (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
SKEW = (0.2, 0.75, 0.55)
#: name: (split angle deg, axis A, axis B, air gap mm)
PRISMS = {"glan_taylor": (39.0, Y, Y, 0.02), "glan_foucault": (39.0, Z, Z, 0.02), "skew_axis_glan": (40.0, SKEW, SKEW, 0.02),
          "wollaston": (20.0, Y, Z, 0.0), "rochon": (20.0, X, Z, 0.0), "skew_axis_split": (20.0, SKEW, (0.5, -0.3, 0.8), 0.0)}


@pytest.mark.parametrize("name", sorted(PRISMS))
@pytest.mark.parametrize("skew_deg", [3.0, 8.0])
def test_a_prism_met_by_skew_light_sends_every_beam_the_exact_way_with_the_exact_power(name: str, skew_deg: float) -> None:
    """Light tilted out of the prism's plane by ``skew_deg``, polarized along, across and between: the passed beams, the leakage of
    the rejected polarization and the beam a Glan prism rejects through its side face (each in both waves) equal the exact
    plane-wave solution, direction to 1e-11 and power to 1e-7 of itself down to 1e-15 of the input. Before, the face rule split each wave
    apart with isotropic coefficients and missed the leakage by up to orders of magnitude."""

    alpha, axis_a, axis_b, gap = PRISMS[name]
    materials, bodies, n = _prism(alpha, axis_a, axis_b, gap_mm=gap, side=gap > 0.0)
    tilt = math.radians(skew_deg)
    d = (math.cos(tilt), 0.0, math.sin(tilt))
    basis = laser_basis(d)
    planes = [B.observation_plane("OUT", position=(60.0, 0.0, 0.0), normal=X, radius_mm=100.0),
              B.observation_plane("SIDE", position=(0.0, -40.0, 0.0), normal=(0.0, -1.0, 0.0), radius_mm=100.0)]
    for polarization in (0.0, 90.0, 35.0):
        laser = source(direction=d, position=(-10.0, 0.0, -10.0 * math.tan(tilt)), polarization_deg=polarization)
        result = run(project(materials, [laser, *bodies], *planes))
        assert result.power_budget.conserved
        through, rejected = _reference(d, polarization, axis_a, axis_b, n, gap=gap > 0.0, basis=basis)
        _compare(by_mode(result, "OUT"), through)
        _compare(by_mode(result, "SIDE"), rejected)
        assert bool(rejected) is (gap > 0.0)
        assert "BIREFRINGENT_INTERFACE_APPROXIMATE" not in issue_codes(result)


def laser_basis(d) -> tuple[np.ndarray, np.ndarray]:
    """The polarization axes of ``helpers``' laser of direction ``d``, read from a run without a prism."""

    x_only = run(project([], [source(direction=d, position=(0.0, 0.0, 0.0))], B.observation_plane("P", position=(5.0, 0.0, 0.0), normal=X,
                                                                                                  radius_mm=100.0)))
    (arrival,) = arrivals(x_only, "P")
    return np.array(arrival.beam.basis.e1), np.array(arrival.beam.basis.e2)


# ------------------------------------------------------------------------------------------------- the light a Glan prism rejects


@pytest.mark.parametrize("variant", ["GLAN_TAYLOR", "GLAN_FOUCAULT"])
def test_a_glan_prism_rejects_the_ordinary_beam_by_snells_law_with_the_fresnel_power(variant: str) -> None:
    """The native Glan prisms at normal incidence, closed form: the ordinary half enters at normal incidence, is totally reflected
    at the gap (into ``(sin 2A, -cos 2A)`` of the prism's X-Z plane) and leaves the side face at ``2A - 90 deg`` from its
    normal, refracted by Snell's law, with the isotropic Fresnel transmittance at n_o: s for the Glan-Taylor (its ordinary
    field is across the plane of incidence), p for the Glan-Foucault (its axis is across it)."""

    build = build_native_model("polarizer.glan", {**CLASSES_CRYSTAL["polarizer.glan"], "variant": variant})
    # (local +Z is design +X and local +X design +Y: the side plane faces design +Y)
    side = design_plane("SIDE", (0.0, 40.0, 0.0), ALONG_Y, radius_mm=60.0)
    result = run_optical_project(place(build, planes=[side]), catalog=None).result
    assert result.power_budget.conserved
    (rejected,) = arrivals(result, "SIDE")
    assert [step.split(":")[1] for step in rejected.lineage] == ["refract_o", "tir_o", "refract"]
    double = 2.0 * math.radians(float(build.design["gap_angle_deg"]))
    inside = np.array([math.sin(double), -math.cos(double)])  # (along the side face's normal, along the beam)
    out = np.array([math.sqrt(1.0 - (N_O * inside[1]) ** 2), N_O * inside[1]])
    np.testing.assert_allclose(rejected.beam.direction, (out[1], out[0], 0.0), atol=1e-12)
    a, b = (N_O * inside[0], out[0]) if variant == "GLAN_TAYLOR" else (inside[0], N_O * out[0])
    fresnel_t = 1.0 - ((a - b) / (a + b)) ** 2
    assert rejected.beam.power_W == pytest.approx(0.5 * POWER_W * t_normal(N_O) * fresnel_t, rel=1e-12)


# ------------------------------------------------------------------------------------------------- the gap's interference


def _coherent_factors(direction, polarization_deg: float, axis_a, axis_b, n, gap_mm: float, basis, n_layer: float = 1.0):
    """The strongest passed wave's exact power behind the layer over one fringe of its thickness from ``gap_mm`` up, relative to
    the single passage: the tangential fields of the incident wave and of its two reflected waves are carried through the layer
    by its transfer matrix ``exp(i k0 d D)`` onto the two transmitted waves (one 4 x 4 solve per thickness)."""

    eps_a, eps_b, eps_l = uniaxial_eps(NO, NE, axis_a), uniaxial_eps(NO, NE, axis_b), isotropic_eps(n_layer)
    psi = math.radians(polarization_deg)
    face = cross(entering(direction, math.cos(psi) * basis[0] + math.sin(psi) * basis[1], 1.0), np.array([1.0, 0.0, 0.0]),
                 isotropic_eps(1.0), eps_a)
    best = (0.0, None, None, None)
    for in_a in face.transmitted:
        first = cross(in_a, n, eps_a, eps_l)
        for crossing in first.transmitted:
            second = cross(crossing, n, eps_l, eps_b)
            for in_b in second.transmitted:
                power = face.share(in_a) * first.share(crossing) * second.share(in_b)
                if power > best[0]:
                    best = (power, in_a, in_b, first.share(crossing) * second.share(in_b))
    _power, in_a, in_b, single = best
    k = np.real(in_a.K)
    rot = _frame(k, n)
    xi = float(rot[0] @ k)
    back = _modes(rot @ eps_a @ rot.T, xi)[1]
    fwd = _modes(rot @ eps_b @ rot.T, xi)[0]
    q, vectors = np.linalg.eig(_berreman(eps_l, xi))
    target = min((0, 1), key=lambda i: abs(fwd[i][0] - rot[2] @ in_b.K))
    shares = []
    k0 = 2.0 * math.pi / (633.0e-6)
    fringe = 633.0e-6 / (2.0 * math.sqrt(n_layer**2 - xi * xi))
    for d in gap_mm + np.linspace(0.0, fringe, 2001):
        carry = vectors @ np.diag(np.exp(1j * k0 * d * q)) @ np.linalg.inv(vectors)
        m = np.column_stack([-carry @ back[0][1], -carry @ back[1][1], fwd[0][1], fwd[1][1]])
        amplitude = np.linalg.solve(m, carry @ _psi(rot @ in_a.K, rot @ in_a.E))[2 + target]
        ex, ey, hx, hy = amplitude * fwd[target][1]
        shares.append(float(np.real(ex * np.conj(hy) - ey * np.conj(hx))) / in_a.flux(n))
    return min(shares) / single, max(shares) / single, single


@pytest.mark.parametrize("name,skew_deg", [("glan_taylor", 0.0), ("glan_foucault", 0.0), ("glan_taylor", 4.0), ("skew_axis_glan", 3.0)])
def test_a_glan_prism_states_the_range_its_air_gaps_interference_gives(name: str, skew_deg: float) -> None:
    """The run states between what factors of the traced (single passage) power the gap's interference may put the passed wave:
    equal to the exact coherent transmission scanned over one fringe of the gap's thickness, to 1e-3."""

    alpha, axis_a, axis_b, gap = PRISMS[name]
    materials, bodies, n = _prism(alpha, axis_a, axis_b, gap_mm=gap)
    tilt = math.radians(skew_deg)
    d = (math.cos(tilt), 0.0, math.sin(tilt))
    laser = source(direction=d, position=(-10.0, 0.0, -10.0 * math.tan(tilt)), polarization_deg=20.0)
    result = run(project(materials, [laser, *bodies]))
    (issue,) = [i for i in result.issues if i.code is ErrorCode.CRYSTAL_LAYER_INTERFERENCE]
    facts = issue.numerical_context
    assert set(issue_fact_keys(ErrorCode.CRYSTAL_LAYER_INTERFERENCE)) <= set(facts)
    assert issue.location == "surface:B/split_2" and issue.status.value == "WARNING"
    low, high, _single = _coherent_factors(d, 20.0, axis_a, axis_b, n, gap, laser_basis(d))
    assert high - low > 0.05
    assert facts["power_factor_min"] == pytest.approx(low, abs=1e-3)
    assert facts["power_factor_max"] == pytest.approx(high, abs=1e-3)
    assert facts["layer_thickness_mm"] == pytest.approx(gap, rel=1e-9)


def test_the_gaps_range_is_stated_only_for_a_thin_layer_and_light_coherent_over_it() -> None:
    """No statement for a gap thicker than 1 mm, for light whose coherence length is far below the round trip of the gap, or
    where the prisms touch."""

    def stated(gap_mm: float, **laser) -> bool:
        materials, bodies, _n = _prism(39.0, Y, Y, gap_mm=gap_mm)
        result = run(project(materials, [source(polarization_deg=20.0, **laser), *bodies]))
        return "CRYSTAL_LAYER_INTERFERENCE" in issue_codes(result)

    assert stated(0.02) and stated(0.02, coherence_length_mm=0.05)
    assert not stated(0.02, coherence_length_mm=0.002)
    assert not stated(1.5) and not stated(0.0)
