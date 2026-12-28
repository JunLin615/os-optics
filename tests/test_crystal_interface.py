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
from test_birefringent_crystals import NE, NO, POWER, body, by_mode, crystal, fresnel_t_normal, plane, project, source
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
    apart with isotropic coefficients and missed the leakage by up to orders of magnitude. Every beam's power is in model scope: the
    two waves of each split reach the next face with tangential wave vectors 0.008 and more apart, against a spread of 7e-4 in the
    beam's plane-wave spectrum, so each wave that face sends on from both is two beams going different ways (before, their
    powers there were out of model scope). The Rochon met by light between its waves is the exception: its first prism carries the two waves 3-8 deg from its optic
    axis, nearly as one field (indices 2e-4 to 1.4e-3 apart, walking off 0.1 mm at most from a 0.3 mm beam), and its split face
    still puts the power behind it out of model scope."""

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
        # (the Rochon's first prism carries both waves of the mixed polarization 3-8 deg from its optic axis: they meet the split face
        # nearly as one field)
        scoped = [a for plane_id in ("OUT", "SIDE") for a in arrivals(result, plane_id) if a.power_out_of_scope_at]
        assert bool(scoped) is (name == "rochon" and polarization == 35.0)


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


def _layer_issues(result) -> list:
    return [i for i in result.issues if i.code is ErrorCode.CRYSTAL_LAYER_INTERFERENCE]


def _airy(n: float, alpha_deg: float, polarization: str) -> tuple[float, float]:
    """The least and the most a gap between two like faces passes, over its single passage: ``1 / (1 +- R)^2`` with the Fresnel
    reflectance ``R`` of light of index ``n`` meeting air at ``alpha_deg``."""

    a = math.radians(alpha_deg)
    c, ct = math.cos(a), math.sqrt(1.0 - (n * math.sin(a)) ** 2)
    r = (n * c - ct) / (n * c + ct) if polarization == "s" else (c - n * ct) / (c + n * ct)
    return 1.0 / (1.0 + r * r) ** 2, 1.0 / (1.0 - r * r) ** 2


@pytest.mark.parametrize("alpha_deg", [15.0, 26.3])
@pytest.mark.parametrize("polarization_deg", [45.0, 88.0])
def test_each_beam_that_crosses_a_gap_has_its_own_range(alpha_deg: float, polarization_deg: float) -> None:
    """Both waves of a positive crystal (n_o 1.9929, n_e 2.2154, the axes across the plane of incidence) cross the gap below their
    critical angles: the ordinary beam meets it as p light of index n_o, the extraordinary one as s light of index n_e, and each
    has the range of its own Airy formula. Before, only the ordinary beam's was stated, at 26.3 deg 0.999-1.001 of the passed
    power where the extraordinary beam (98.7 % of the passed light at 88 deg) has 0.354-9.75."""

    n_o, n_e = 1.9929, 2.2154
    materials, bodies, _n = _prism(alpha_deg, Z, Z, gap_mm=0.02)
    materials = [crystal(Z, m.material_id, n_o, n_e) for m in materials]
    result = run(project(materials, [source(polarization_deg=polarization_deg), *bodies]))
    stated = {i.numerical_context["path_id"]: i.numerical_context for i in _layer_issues(result)}
    modes = {p.path_id: p.lineage[0].rsplit("_", 1)[-1] for p in result.paths if any("split_2" in step for step in p.lineage)}
    assert sorted(modes[k] for k in stated) == ["e", "o"]
    for path_id, facts in stated.items():
        index = n_o if modes[path_id] == "o" else n_e
        cosine = math.sqrt(1 - (index * math.sin(math.radians(alpha_deg)))**2)
        assert facts["round_trip_path_mm"] == pytest.approx(2 * 0.02 * cosine)
        assert facts["surface_ids"] == ["A/split_1", "B/split_2"]
        assert facts["material"] == "air" and facts["wavelength_count"] == 1
        low, high = _airy(index, alpha_deg, "p" if modes[path_id] == "o" else "s")
        assert facts["power_factor_min"] == pytest.approx(low, rel=1e-3)
        assert facts["power_factor_max"] == pytest.approx(high, rel=1e-3)


def test_a_spectrum_through_a_gap_states_one_range_for_all_its_lines() -> None:
    """Many lines of one source: one statement per beam, naming the first and the last wavelength."""

    materials, bodies, _n = _prism(39.0, Y, Y, gap_mm=0.02)
    laser = B.laser("L", spectrum=tuple((620.0 + 5.0 * k, 0.25) for k in range(4)), waist_radius_mm=0.3, position=(-30.0, 0.0, 0.0),
                    direction=X, power_W=POWER)
    (issue,) = _layer_issues(run(project(materials, [laser, *bodies])))
    assert issue.numerical_context["wavelength_count"] == 4
    assert issue.numerical_context["material"] == "air"
    assert len(issue.message) <= 220
    assert issue.numerical_context["wavelength_min_nm"] == 620.0 and issue.numerical_context["wavelength_max_nm"] == 635.0


#: Layers whose fringe is far narrower than a degree of round-trip phase (a crystal wave at a face is evanescent):
#: (layer index, tangential wave vector, optic axis before, optic axis beyond, linear polarization in the layer from s, deg)
SHARP_LAYERS = [
    (1.6885, 1.5389, (0.762, 0.069, 0.644), (-0.760, -0.121, -0.639), 36.0),
    (1.6971, 1.5454, (-0.114, -0.595, -0.796), (0.140, 0.547, 0.825), 3.0),
    (1.8023, 1.6448, (-0.997, -0.018, 0.073), (-0.512, -0.859, 0.001), 274.0),
    (1.7091, 1.6463, (0.757, 0.009, -0.653), (-0.719, -0.082, 0.690), 332.0),
]


@pytest.mark.parametrize("layer", SHARP_LAYERS)
def test_a_layers_range_reaches_the_extremes_of_a_sharp_fringe(layer) -> None:
    """The stated range against the reflected fields of the separate solver, taken once around the layer and summed at every
    round-trip phase (fine around each extreme): to 3e-3. Phases 1 degree apart miss the largest factor of each by 75 % or more."""

    n_layer, tangential, axis_a, axis_b, psi_deg = layer
    normal, s = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    first, second = (uniaxial.Crystal(NO, NE, np.array(a) / np.linalg.norm(a), None, None, 633.0) for a in (axis_a, axis_b))
    eps_a, eps_b, eps_l = uniaxial_eps(NO, NE, axis_a), uniaxial_eps(NO, NE, axis_b), isotropic_eps(n_layer)
    q = math.sqrt(n_layer**2 - tangential**2)
    forth, back = np.array([q, tangential, 0.0]), np.array([-q, tangential, 0.0])
    fields = [s.astype(complex), np.cross(forth, s).astype(complex) / n_layer]
    loop, through = np.empty((2, 2), dtype=complex), []
    for j, field in enumerate(fields):
        far = cross(PlaneWave(forth, field), normal, eps_l, eps_b)
        through.append(far.transmitted)
        (returned,) = far.reflected
        (again,) = cross(PlaneWave(back, returned.E), -normal, eps_l, eps_a).reflected
        loop[:, j] = [np.dot(f, again.E) for f in fields]
    psi = math.radians(psi_deg)
    v = np.array([math.cos(psi), math.sin(psi)], dtype=complex)
    # (a transmitted wave's field per unit s and p field: its polarization is fixed, so its amplitude is the sum along it)
    strengths = []
    for a, b in zip(*through):
        unit = a.E / np.linalg.norm(a.E)
        strengths.append((np.array([np.vdot(unit, a.E), np.vdot(unit, b.E)]), PlaneWave(a.K, unit).flux(normal)))
    row = max(strengths, key=lambda r: abs(r[0] @ v) ** 2 * r[1])[0]

    def factor(phase: np.ndarray) -> np.ndarray:
        m = np.eye(2)[None] - np.exp(1j * phase)[:, None, None] * loop[None]
        return np.abs(np.linalg.solve(m, np.broadcast_to(v[None, :, None], (len(phase), 2, 1)))[..., 0] @ row) ** 2 / abs(row @ v) ** 2

    def extreme(pick) -> float:
        phase = np.linspace(0.0, 2.0 * math.pi, 40001)
        for _ in range(3):
            step = phase[1] - phase[0]
            best = phase[pick(factor(phase))]
            phase = np.linspace(best - step, best + step, 2001)
        return float(factor(phase)[pick(factor(phase))])

    lines = np.array([[0.0, tangential, 0.0]]), normal[None], s[None]
    e1 = uniaxial.outgoing(*lines[:2], None, n_layer, None, True, lines[2], 1e-12)
    jones = np.array([np.dot(e1.e1[0], v @ np.array(fields)), np.dot(e1.e2[0], v @ np.array(fields))])
    low, high = crystal_interface.layer_range(jones, *lines, n_layer, first, second, 1e-12)
    assert low == pytest.approx(extreme(np.argmin), rel=3e-3)
    assert high == pytest.approx(extreme(np.argmax), rel=3e-3)


# ------------------------------------------------------------------------------------------------- waves leaving a plate


def _plate(wedge_rad: float = 0.0):
    return [crystal((0.3, 0.8, 0.52))], body("X", plane("front", (0.0, 0.0, 0.0), (-1, 0, 0), "air", "calcite"),
                                             plane("back", (1.0, 0.0, 0.0), (math.cos(wedge_rad), math.sin(wedge_rad), 0.0), "air", "calcite"))


def _cross_terms(result) -> list[float]:
    return [i.numerical_context["cross_term_share_max"] for i in result.issues if i.code is ErrorCode.BIREFRINGENT_INTERFACE_APPROXIMATE]


def test_the_cross_term_stated_at_a_face_is_the_largest_of_its_beams() -> None:
    """Two lasers through one plate at 10 and 45 deg, in either order: the one statement holds the 45 deg light's cross term, 22
    times the other's."""

    materials, block = _plate()

    def at(*angles: float) -> list[float]:
        lasers = []
        for deg in angles:
            d = (math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0)
            lasers.append(B.laser(f"L{deg:.0f}", wavelength_nm=633.0, waist_radius_mm=0.3, position=(-30.0 * d[0], -30.0 * d[1], 0.0),
                                  direction=d, polarization=B.JonesVector.linear(35.0), power_W=POWER))
        return _cross_terms(run(project(materials, [*lasers, block])))

    (small,), (large,) = at(10.0), at(45.0)
    assert large > 20.0 * small
    assert at(10.0, 45.0) == at(45.0, 10.0) == [large]


def test_a_small_wedge_keeps_the_cross_term_and_a_separating_one_does_not() -> None:
    """A plate's wedge of 1e-5 or 1e-3 rad leaves its two waves overlapped with the same fields; one of 5 deg sends them apart."""

    d = (math.cos(math.radians(30.0)), math.sin(math.radians(30.0)), 0.0)
    laser = source(direction=d, position=(-30.0 * d[0], -30.0 * d[1], 0.0), polarization_deg=35.0)

    def at(wedge_rad: float) -> list[float]:
        materials, block = _plate(wedge_rad)
        return _cross_terms(run(project(materials, [laser, block])))

    (flat,) = at(0.0)
    for wedge in (1e-5, 1e-3):
        assert at(wedge) == [pytest.approx(flat, rel=1e-2)]
    assert at(math.radians(5.0)) == []


# ------------------------------------------------------------------------------------------------- total reflection with a leak


@pytest.mark.parametrize("skew_deg", [0.0, 0.01])
def test_light_a_contact_reflects_whole_but_for_a_leak_is_traced_on(skew_deg: float) -> None:
    """The extraordinary wave of a crystal (1.66, 1.72) is totally reflected at 65 deg from calcite; tilted out of the plane by
    0.01 deg it leaks 1e-12 of itself into calcite's ordinary wave. The beam goes on as the reflected one with its power either
    way. Before, the leak took the path and the reflected light was booked as not traced."""

    alpha = math.radians(65.0)
    n = np.array([math.cos(alpha), math.sin(alpha), 0.0])
    materials = [crystal(Z, "a", 1.66, 1.72), crystal(Z, "b")]
    bodies = [body("A", plane("entrance", (-5.0, 0, 0), (-1, 0, 0), "air", "a"), plane("split", (0, 0, 0), n, "b", "a", radius=30.0)),
              body("B", plane("exit", (60.0, 0, 0), (1, 0, 0), "air", "b", radius=30.0))]
    tilt = math.radians(skew_deg)
    d = (math.cos(tilt), 0.0, math.sin(tilt))
    result = run(project(materials, [source(direction=d, position=(-10.0, 0.0, -10.0 * math.tan(tilt)), polarization_deg=90.0), *bodies]))
    assert result.power_budget.conserved
    reflected = [s.power_start_W for p in result.paths if p.lineage[-1] == "A/split:tir_e" for s in p.segments[-1:]]
    assert max(reflected) == pytest.approx(POWER * fresnel_t_normal(1.0, 1.72), rel=1e-6)


# ------------------------------------------------------------------------------------------------- two waves found apart


def _gaussian(x, y, centre, radii, angle, curvature, tilt):
    """A Gaussian field on a grid: an elliptical magnitude ``exp(-(u/a)^2 - (v/b)^2)`` (its 1/e^2 radii ``a``, ``b``, turned by
    ``angle``) about ``centre``, a curved and tilted phase."""

    c, s = math.cos(angle), math.sin(angle)
    dx, dy = x - centre[0], y - centre[1]
    u, v = c * dx + s * dy, -s * dx + c * dy
    return np.exp(-(u / radii[0]) ** 2 - (v / radii[1]) ** 2 + 1j * (curvature * (dx * dx + dy * dy) + tilt[0] * dx + tilt[1] * dy))


def test_the_overlap_bound_holds_for_any_two_gaussian_fields_and_is_tight_for_two_alike() -> None:
    """``crystal.overlap_bound`` against the overlap ``|<u_a, u_b>|`` of two Gaussian fields integrated on a grid: elliptical,
    turned, curved and tilted at random, of radii at most the bound's, it never exceeds the bound; two alike round collimated
    fields ``d`` apart overlap by exactly ``exp(-d^2 / (2 w^2))``, which the bound is."""

    from os_optics.optics.rays.interactions.crystal import overlap_bound

    axis = np.linspace(-6.0, 6.0, 601)
    x, y = np.meshgrid(axis, axis)
    rng = np.random.default_rng(30)

    def overlap(a, b) -> float:
        return float(abs(np.vdot(b, a)) / math.sqrt(np.vdot(a, a).real * np.vdot(b, b).real))

    for _ in range(40):
        radii = [rng.uniform(0.3, 1.0, size=2) for _side in range(2)]
        centre = rng.uniform(-1.5, 1.5, size=2)
        fields = [_gaussian(x, y, (0.0, 0.0) if k == 0 else centre, radii[k], rng.uniform(0, math.pi), rng.normal(scale=2.0),
                            rng.normal(scale=3.0, size=2)) for k in range(2)]
        bound = overlap_bound(float(np.linalg.norm(centre)), float(max(radii[0])), float(max(radii[1])))
        assert overlap(*fields) <= bound * (1.0 + 1e-9) + 1e-12
    for offset in (0.5, 1.0, 2.0):
        alike = [_gaussian(x, y, (k * offset, 0.0), (0.8, 0.8), 0.0, 0.0, (0.0, 0.0)) for k in range(2)]
        assert overlap(*alike) == pytest.approx(math.exp(-offset * offset / (2.0 * 0.64)), rel=1e-9)
        assert overlap_bound(offset, 0.8, 0.8) == pytest.approx(math.exp(-offset * offset / (2.0 * 0.64)), rel=1e-15)


def _displacer_project(waist: float):
    """A 10 mm calcite displacer (axis at 45 deg in its plane: the extraordinary beam walks off 1.08 mm) and a polarizer 10 mm behind
    it, light at 45 deg to the two waves."""

    theta = math.radians(45.0)
    axis = (math.cos(theta), math.sin(theta), 0.0)
    block = body("X", plane("front", (-5.0, 0, 0), (-1, 0, 0), "air", "calcite"), plane("back", (5.0, 0, 0), (1, 0, 0), "air", "calcite"))
    analyzer = B.polarizer("P", position=(15.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), angle_deg=30.0, t_par=0.9, t_perp=1e-5)
    out = B.observation_plane("OUT", position=(40.0, 0.0, 0.0), normal=X, radius_mm=100.0)
    return project([crystal(axis)], [source(polarization_deg=45.0, waist=waist), block, analyzer], out)


def test_a_displacers_beams_apart_cross_a_polarizer_each_with_its_own_power() -> None:
    """The displacer's two beams leave it 1.08 mm apart. A 0.1 mm beam's two overlap there by at most 7e-19 (their footprints):
    the polarizer passes each by Malus' law of its own polarization (the two polarizations orthogonal: the two passed shares add to
    t_par + t_perp), each beam's power as the face's exact normal-incidence Fresnel split gives it. A 0.3 mm beam's two overlap by
    1.6e-3 (the exact overlap of two alike collimated Gaussians, ``exp(-d^2 / (2 w^2))``): their cross term behind the polarizer
    depends on their relative phase, so the power there stays out of model scope. Before, both were."""

    theta = math.radians(45.0)
    before = {"e": 0.5 * fresnel_t_normal(1.0, 1.0 / math.sqrt(math.cos(theta) ** 2 / NO**2 + math.sin(theta) ** 2 / NE**2)) ** 2 * POWER,
              "o": 0.5 * fresnel_t_normal(1.0, NO) ** 2 * POWER}
    result = run(_displacer_project(0.1))
    assert result.power_budget.conserved
    found = by_mode(result, "OUT")
    assert set(found) == {"o", "e"} and not any(a.power_out_of_scope_at for a in found.values())
    assert not [i for i in result.issues if i.code is ErrorCode.OUT_OF_MODEL_SCOPE]
    passed = {mode: found[mode].beam.power_W / before[mode] for mode in found}
    assert passed["o"] + passed["e"] == pytest.approx(0.9 + 1e-5, rel=1e-12)
    assert all(1e-5 < share < 0.9 for share in passed.values())
    close = run(_displacer_project(0.3))
    assert all(a.power_out_of_scope_at == ("P/plate",) for a in arrivals(close, "OUT"))
    assert any(i.code is ErrorCode.OUT_OF_MODEL_SCOPE and i.location == "surface:P/plate" for i in close.issues)


def test_two_displacers_split_each_beam_again_into_four_beams_of_the_exact_powers() -> None:
    """Two 10 mm calcite displacers, the second's axis turned 45 deg about the beam: the second splits each beam of the first, 1.08 mm
    apart, again into its two waves. The four beams leave with the powers and directions of the exact plane-wave solution taken
    face by face (``anisotropic_interface``), and every power is in model scope; before, the second plate's entrance put all four
    out of it (two waves of one split, both split again)."""

    theta, turn = math.radians(45.0), math.radians(45.0)
    axes = [(math.cos(theta), math.sin(theta), 0.0), (math.cos(theta), math.sin(theta) * math.cos(turn), math.sin(theta) * math.sin(turn))]
    plates = [body(f"X{k}", plane("front", (20.0 * k - 5.0, 0, 0), (-1, 0, 0), "air", f"c{k}"),
                   plane("back", (20.0 * k + 5.0, 0, 0), (1, 0, 0), "air", f"c{k}")) for k in range(2)]
    psi = math.radians(30.0)
    laser = source(polarization_deg=30.0, waist=0.1)
    out = B.observation_plane("OUT", position=(60.0, 0.0, 0.0), normal=X, radius_mm=100.0)
    result = run(project([crystal(axes[0], "c0"), crystal(axes[1], "c1")], [laser, *plates], out))
    assert result.power_budget.conserved
    found = by_mode(result, "OUT")
    assert set(found) == {"oo", "oe", "eo", "ee"}
    assert not any(a.power_out_of_scope_at for a in found.values())
    assert not [i for i in result.issues if i.code is ErrorCode.OUT_OF_MODEL_SCOPE and (i.location or "").startswith("surface:")]
    air, eps = isotropic_eps(1.0), [uniaxial_eps(NO, NE, a) for a in axes]
    e1, e2 = laser_basis((1.0, 0.0, 0.0))
    x = np.array(X)
    first = cross(entering(x, math.cos(psi) * e1 + math.sin(psi) * e2, 1.0), x, air, eps[0])
    for in_first in first.transmitted:
        left = cross(in_first, x, eps[0], air)
        between = left.transmitted[0]
        second = cross(between, x, air, eps[1])
        for in_second in second.transmitted:
            last = cross(in_second, x, eps[1], air)
            leaving = last.transmitted[0]
            power = POWER * first.share(in_first) * left.share(between) * second.share(in_second) * last.share(leaving)
            arrival = found[_mode(in_first) + _mode(in_second)]
            np.testing.assert_allclose(arrival.beam.direction, leaving.ray(), atol=1e-12)
            assert arrival.beam.power_W == pytest.approx(power, rel=1e-9)


def test_a_wollastons_two_beams_cross_a_polarizer_each_with_its_own_power() -> None:
    """A Wollaston prism's two beams, its entrance face's two waves, meet its split face with tangential wave vectors 0.06 apart
    (against a spread of 7e-4 in the beam's spectrum): they leave as two beams, and a polarizer behind passes each in proportion
    to its own share of the input -- light at 35 deg gives each beam cos^2 or sin^2 of 35 deg of what light along its wave gives it.
    Before, the polarizer put both powers out of model scope."""

    alpha, axis_a, axis_b, _gap = PRISMS["wollaston"]
    materials, bodies, _n = _prism(alpha, axis_a, axis_b)
    analyzer = B.polarizer("P", position=(30.0, 0.0, 0.0), axis=X, angle_deg=30.0, t_par=0.9, t_perp=1e-5, clear_radius_mm=40.0)
    out = B.observation_plane("OUT", position=(60.0, 0.0, 0.0), normal=X, radius_mm=100.0)

    def beams(polarization_deg: float) -> dict:
        result = run(project(materials, [source(polarization_deg=polarization_deg), *bodies, analyzer], out))
        assert result.power_budget.conserved
        return by_mode(result, "OUT")

    mixed, along_e, along_o = beams(35.0), beams(0.0), beams(90.0)
    assert set(mixed) == {"eo", "oe"} and not any(a.power_out_of_scope_at for a in mixed.values())
    psi = math.radians(35.0)
    assert mixed["eo"].beam.power_W == pytest.approx(math.cos(psi) ** 2 * along_e["eo"].beam.power_W, rel=1e-12)
    assert mixed["oe"].beam.power_W == pytest.approx(math.sin(psi) ** 2 * along_o["oe"].beam.power_W, rel=1e-12)


def test_reversed_displacer_recombines_two_paths_of_one_source() -> None:
    """Equal and opposite walk-off brings the beams together. The analyzer projects them onto the same polarization."""
    plates = [body(f"X{k}", plane("front", (20.0 * k - 5.0, 0, 0), (-1, 0, 0), "air", f"c{k}"),
                   plane("back", (20.0 * k + 5.0, 0, 0), (1, 0, 0), "air", f"c{k}")) for k in range(2)]
    media = [crystal((1, 1, 0), "c0"), crystal((1, -1, 0), "c1")]
    laser = source(polarization_deg=45.0, waist=0.16)
    analyzer = B.polarizer("P", position=(35.0, 0, 0), axis=X, angle_deg=45.0, t_par=1.0, t_perp=0.0)
    out = B.observation_plane("OUT", position=(60.0, 0, 0), normal=X, radius_mm=100.0)
    result = run(project(media, [laser, *plates, analyzer], out))
    found = by_mode(result)
    assert set(found) == {"oo", "ee"}
    assert len({a.beam.source_id for a in found.values()}) == 1
    for a in found.values():
        assert not a.power_out_of_scope_at
        np.testing.assert_allclose(a.uv_mm, (0, 0), atol=1e-12)
    (pair,) = result.interference
    (total,) = result.observations[0].superpositions
    assert {pair.path_id_a, pair.path_id_b} == set(total.path_ids) == {a.beam.path_id for a in found.values()}
    assert pair.coherence_factor == 1.0
    assert abs(total.interference_power_W) > 0.3 * POWER
    assert total.total_power_W == pytest.approx(total.incoherent_power_W + total.interference_power_W)


def test_a_hard_stop_precludes_separation_by_gaussian_spectra() -> None:
    """At a tilted exit the chiefs coincide. A stop cuts 3.4% of the incident power, leaving a valid q but a non-Gaussian spectrum."""
    theta, x = 0.022, 0.3001932084
    block = body("X", plane("front", (0, 0, 0), (-1, 0, 0), "air", "calcite", radius=3.0),
                 plane("back", (x, 0, 0), (math.cos(theta), math.sin(theta), 0), "air", "calcite", radius=3.0))
    laser = source(polarization_deg=45.0, waist=0.5, waist_position_z_mm=30.0)
    analyzer = B.polarizer("P", position=(x + 0.2, 0, 0), axis=X, angle_deg=45.0, t_par=1.0, t_perp=0.0)
    out = B.observation_plane("OUT", position=(x + 0.4, 0, 0), normal=X, radius_mm=100.0)
    stop = B.aperture_stop("stop", position=(-0.001, 0, 0), axis=X, radius_mm=0.65)
    clear = run(project([crystal((0, 0, 1))], [laser, block, analyzer], out))
    clipped = run(project([crystal((0, 0, 1))], [laser, stop, block, analyzer], out))
    assert len(arrivals(clear, "OUT")) == len(arrivals(clipped, "OUT")) == 2
    assert not any(a.power_out_of_scope_at for a in arrivals(clear, "OUT"))
    assert ErrorCode.GAUSSIAN_TRUNCATION in issue_codes(clipped)
    assert all(a.power_out_of_scope_at == ("P/plate",) for a in arrivals(clipped, "OUT"))
