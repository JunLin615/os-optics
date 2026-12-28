"""An LCOS table response that states each level's whole reflection matrix (``TabulatedPhaseResponseV1`` /
``contracts.optics.ModulatorTableResponse``: ``orthogonal_amplitude``, ``orthogonal_phase_rad`` and the coupling elements):
absent, every payload, hash and result is the ideal thin element's as before; stated, the contracts check its lengths and
passivity, the device-plane field is ``M(level) @ E_in`` pixel by pixel, a beam without a stated polarization adds the
coupled halves incoherently and one of unknown polarization is bounded by the extremes of its 2 x 2 form, and the ray
trace reflects a uniform level by the matrix and bounds a pattern's beams by the most either output carries."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from os_optics import SCHEMA_VERSION
from os_optics._vendor.shared_contracts.design_catalog.modulator import ModulatorModelV1, TabulatedPhaseResponseV1
from os_optics.contracts import ModulatorPattern, ModulatorTableResponse
from os_optics.local import lower_project, run_optical_project
from os_optics.manifest import hash_exact
from os_optics.native_library import add_to_project, build_native_model
from os_optics.optics.rays.tracer import MODULATOR_DIFFRACTION_IN_ANALYSIS, MODULATOR_POLARIZATION_COUPLED, MODULATOR_POWER_BOUNDED
from os_optics.results.modulator_field import JONES_ASSUMPTION, modulator_field

from identity_mask import restore_pre_box_budgets
from local_helpers import plane, project, source
from test_modulator_field import HEMISPHERE, oblique, small
from test_modulator_interaction import COUNT, face, lcos, mirror_run

PHASES = ("0", "1.5", "3.0000000001", "4.75")
#: A passive matrix per level (each largest singular value below 1): A, phi; B, psi; C_ab, chi_ab; C_ba, chi_ba.
MATRIX = {"amplitude": ("0.8", "0.75", "0.7", "0.8"), "orthogonal_amplitude": ("0.7", "0.8", "0.6", "0.6"),
          "orthogonal_phase_rad": ("0", "0.1", "0.2", "0.3"), "coupling_ab_amplitude": ("0.1", "0.2", "0.1", "0.05"),
          "coupling_ab_phase_rad": ("0", "1", "2", "3"), "coupling_ba_amplitude": ("0.2", "0.1", "0.3", "0.1"),
          "coupling_ba_phase_rad": ("1", "0", "2", "0")}
#: The Engine input and Project hashes of ``native_scene`` (with and without ``amplitude``) recorded on main before the
#: reflection-matrix fields existed (dd23cc1): a response that states none keeps them. The Engine input states the schema version it is
#: written in, which moves its hash at every new one: ``hash_at_recording`` reads it as of the recording.
RECORDED_HASHES = {
    False: ("a3ca1f58a2f3254af3baa6514e4a201c85248a639de6c85987e2734f956b71eb", "b16daead59f049ba6fbfa3f14aa7a6d8fffce9c4da7364d87047bb11889d0959"),
    True: ("5062b57865910ad01be594510256bef24426f1aee07e20ed51a23f30c3de5c6c", "e28d22c278db213b4a8dbb7687de312ec794b62c5d66a8be6b46731ae67330b7"),
}


def matrices(fields: dict, levels: int) -> np.ndarray:
    """``M_g`` per level ``[g][row][column]`` from the contract's fields, written out independently of the engine."""
    def column(name: str, default: float) -> np.ndarray:
        return np.array([float(v) for v in fields[name]]) if name in fields else np.full(levels, default)

    phi = column("phase_rad", 0.0)
    psi = column("orthogonal_phase_rad", 0.0)
    m = np.zeros((levels, 2, 2), dtype=np.complex128)
    m[:, 0, 0] = column("amplitude", 1.0) * np.exp(1j * (phi + psi))
    m[:, 0, 1] = column("coupling_ab_amplitude", 0.0) * np.exp(1j * column("coupling_ab_phase_rad", 0.0))
    m[:, 1, 0] = column("coupling_ba_amplitude", 0.0) * np.exp(1j * column("coupling_ba_phase_rad", 0.0))
    m[:, 1, 1] = column("orthogonal_amplitude", 1.0) * np.exp(1j * psi)
    return m


def table(**fields) -> dict:
    return {"kind": "TABLE", "wavelength_nm": "500", "phase_rad": list(PHASES), "data_kind": "INDEPENDENTLY_COMPUTED",
            **{name: list(values) for name, values in fields.items()}}


def device(fill: str = "0.81", **fields) -> ModulatorModelV1:
    return small("LCOS_PHASE", fill, phase_responses=[table(**fields)])


def pattern() -> np.ndarray:
    return np.random.default_rng(271).integers(0, len(PHASES), (48, 64))


# ------------------------------------------------------------------------------------------------ contracts


def test_absent_fields_keep_the_exact_earlier_payloads():
    """Without the new fields both contracts dump the keys they always had, even without ``exclude_none``."""
    response = TabulatedPhaseResponseV1.model_validate(table(amplitude=("1", "0.9", "0.8", "1")))
    assert set(response.model_dump(mode="json")) == {"kind", "wavelength_nm", "phase_rad", "amplitude", "data_kind", "source"}
    assert not response.states_jones
    engine = ModulatorTableResponse(wavelength_nm=532.0, phase_rad=(0.0, 1.0), data_kind="measured")
    assert set(engine.model_dump(mode="json")) == {"kind", "wavelength_nm", "phase_rad", "amplitude", "data_kind"}
    stated = TabulatedPhaseResponseV1.model_validate(table(**MATRIX))
    assert stated.states_jones and set(MATRIX) <= set(stated.model_dump(mode="json"))
    assert TabulatedPhaseResponseV1.model_validate(stated.model_dump(mode="json")) == stated


def native_scene(fields: dict) -> dict:
    """A native 1920 x 1200 LCOS at the origin, lit along -Z, showing level 2 of a four-level table at 532 nm."""
    response = {"kind": "TABLE", "wavelength_nm": "532", "phase_rad": list(PHASES), "data_kind": "INDEPENDENTLY_COMPUTED",
                "source": "Synthetic test table", **{k: list(v) for k, v in fields.items()}}
    parameters = {"pixel_count": [1920, 1200], "pitch_um": "8", "fill_factor": "1", "reflectance": "0.9", "width_mm": "17",
                  "height_mm": "11", "thickness_mm": "3", "phase_responses": [response], "model_id": "dev"}
    base = project([source(position=(0.0, 0.0, 100.0), wavelength_nm=532.0, quaternion=(0.0, 1.0, 0.0, 0.0))],
                   [plane("OUT", (0.0, 0.0, 150.0), quaternion=(1.0, 0.0, 0.0, 0.0), radius_mm=100.0)])
    doc = add_to_project(base, build_native_model("modulator.lcos_phase", parameters), instance_id="M", position_mm=(0.0, 0.0, 0.0))
    (component,) = [c for c in doc["components"] if c["instance_id"] == "M"]
    component["modulator_pattern"] = {"kind": "UNIFORM", "content": "LEVELS", "value": "2"}
    return doc


def hash_at_recording(lowered) -> str:
    """The Engine input hash with the schema stamp and numerical settings present at recording."""

    assert lowered.engine_input_hash == hash_exact(lowered.request.model_dump(mode="json"))
    request = lowered.request.model_dump(mode="json")
    assert request["project"]["project_schema_version"] == SCHEMA_VERSION
    request["project"]["project_schema_version"] = "1.14.0"
    restore_pre_box_budgets(request)
    return hash_exact(request)


@pytest.mark.parametrize("with_amplitude", [False, True])
def test_a_project_without_the_fields_keeps_its_recorded_hashes(with_amplitude):
    fields = {"amplitude": ("1", "0.95", "0.9", "0.975")} if with_amplitude else {}
    run = run_optical_project(native_scene(fields))
    lowered = lower_project(native_scene(fields))
    assert run.engine_input_hash == lowered.engine_input_hash
    assert (hash_at_recording(lowered), run.summary()["project_hash"]) == RECORDED_HASHES[with_amplitude]


def test_stated_fields_reach_the_engine_request():
    lowered = lower_project(native_scene(MATRIX))
    assert hash_at_recording(lowered) not in {h for h, _ in RECORDED_HASHES.values()}
    request = lowered.request.model_dump(mode="json")
    (surface,) = [s for c in request["project"]["components"] for s in c["surfaces"] if s["interaction"]["kind"] == "modulator"]
    (response,) = surface["interaction"]["responses"]
    assert {name: response[name] for name in MATRIX} == {name: [float(v) for v in values] for name, values in MATRIX.items()}
    assert ModulatorTableResponse.model_validate(response).model_dump(mode="json") == response


@pytest.mark.parametrize("bad, message", [
    ({"orthogonal_amplitude": ("1", "1", "1")}, "one orthogonal_amplitude per phase entry"),
    ({"coupling_ab_amplitude": ("0.1",) * 4}, "coupling_ab_amplitude and coupling_ab_phase_rad together"),
    ({"orthogonal_amplitude": ("1", "1.01", "1", "1")}, r"orthogonal_amplitude entries lie in \[0, 1\]"),
    # (|aa| = |bb| = 1 and a coupling: the largest singular value is above 1)
    ({"coupling_ba_amplitude": ("0", "0.1", "0", "0"), "coupling_ba_phase_rad": ("0",) * 4}, "passive: level 1"),
])
def test_wrong_lengths_unpaired_elements_and_non_passive_matrices_are_refused(bad, message):
    with pytest.raises(ValidationError, match=message):
        TabulatedPhaseResponseV1.model_validate(table(**bad))
    floats = {name: tuple(float(v) for v in values) for name, values in bad.items()}
    with pytest.raises(ValidationError, match=message):
        ModulatorTableResponse(wavelength_nm=500.0, phase_rad=tuple(float(p) for p in PHASES), data_kind="assumed", **floats)


def test_a_lossless_polarization_rotation_is_passive_within_the_rounding_tolerance():
    """A unitary rotation by 0.3 rad written to 12 digits: its largest singular value is 1 to rounding, which passes."""
    c, s = f"{math.cos(0.3):.12f}", f"{math.sin(0.3):.12f}"
    rotation = {"amplitude": (c,) * 4, "orthogonal_amplitude": (c,) * 4, "coupling_ab_amplitude": (s,) * 4,
                "coupling_ab_phase_rad": (repr(math.pi),) * 4, "coupling_ba_amplitude": (s,) * 4, "coupling_ba_phase_rad": ("0",) * 4}
    response = TabulatedPhaseResponseV1.model_validate({**table(**rotation), "phase_rad": ["0"] * 4})
    assert max(response.largest_field_gains()) == pytest.approx(1.0, abs=1e-11)


def test_a_nearly_unitary_rotation_uses_the_same_gain_for_validation_and_propagation():
    from os_optics.optics.modulator import ModulatorResponseG, field_gains, level_jones

    # A passive rotation sampled on a nine-decimal grid. Its singular values differ by less than 3e-11.
    a, b = "0.054373654", "0.998520659"
    fields = {"amplitude": (a,) * 2, "orthogonal_amplitude": (a,) * 2, "phase_rad": ("0",) * 2,
              "coupling_ab_amplitude": (b,) * 2, "coupling_ba_amplitude": (b,) * 2,
              "coupling_ab_phase_rad": ("0",) * 2, "coupling_ba_phase_rad": ("3.141592654",) * 2}
    expected = np.linalg.svd(matrices(fields, 2), compute_uv=False)
    assert 1.0 < expected[0, 0] < 1.0 + 1e-8
    response = TabulatedPhaseResponseV1.model_validate(table(**fields))
    np.testing.assert_allclose(response.largest_field_gains(), expected[:, 0], rtol=1e-14)
    floats = {name: tuple(map(float, values)) for name, values in fields.items()}
    ModulatorTableResponse(wavelength_nm=500.0, data_kind="assumed", **floats)
    levels = level_jones(np.arange(2), ModulatorResponseG(kind="table", wavelength_nm=500.0, levels=2, data_kind="assumed", **floats))
    largest, smallest = field_gains(levels)
    np.testing.assert_allclose(largest, 1.0, rtol=1e-14)
    np.testing.assert_allclose(smallest, (expected[:, 1] / expected[:, 0]) ** 2, rtol=1e-14)


# ------------------------------------------------------------------------------------------------ MODULATOR_FIELD


def transverse_basis(beam) -> tuple[np.ndarray, np.ndarray]:
    """``a_t``, the direction across the beam nearest the modulated axis (30 deg from +X), and ``b_t = d x a_t``."""
    d = np.asarray(beam.direction)
    axis = np.array([math.cos(math.radians(30.0)), math.sin(math.radians(30.0)), 0.0])
    a_t = axis - np.dot(axis, d) * d
    a_t /= np.linalg.norm(a_t)
    return a_t, np.cross(d, a_t)


def plane_fields(model: ModulatorModelV1, shown, content: str, beam) -> dict:
    return modulator_field(model, shown, content, [beam], {"output": {"kind": "DEVICE_PLANE"}}).arrays


def test_without_the_fields_the_device_plane_and_scalars_are_the_ideal_elements():
    ideal = modulator_field(device(amplitude=("1", "0.9", "0.8", "1")), pattern(), "LEVELS", [oblique()], {"output": {"kind": "DEVICE_PLANE"}})
    assert "reflection_matrix" not in ideal.scalars and JONES_ASSUMPTION not in ideal.scalars["assumptions"]
    assert not any(name.startswith("jones_") or name in ("field_ab", "field_ba") for name in ideal.arrays)
    assert set(ideal.scalars["response"]) == {"kind", "wavelength_nm", "levels", "data_kind", "phase_rad", "amplitude"}


def test_a_lower_orthogonal_amplitude_lowers_the_b_component_by_exactly_that_factor():
    shown = pattern()
    ideal = plane_fields(device(), shown, "LEVELS", oblique())
    lowered = plane_fields(device(orthogonal_amplitude=("0.6",) * 4), shown, "LEVELS", oblique())
    np.testing.assert_allclose(lowered["field_b"], 0.6 * ideal["field_b"], rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(lowered["field_a"], ideal["field_a"], rtol=1e-15, atol=0.0)
    result = modulator_field(device(orthogonal_amplitude=("0.6",) * 4), shown, "LEVELS", [oblique()], {"output": {"kind": "DEVICE_PLANE"}})
    base = modulator_field(device(), shown, "LEVELS", [oblique()], {"output": {"kind": "DEVICE_PLANE"}})
    assert result.scalars["beams"][0]["fractions"]["orthogonal"] == pytest.approx(0.36 * base.scalars["beams"][0]["fractions"]["orthogonal"], rel=1e-14)


@pytest.mark.parametrize("jones", [(1.0 + 0.0j, 0.3j), (0.2 + 0.0j, 1.0 - 0.5j)])
def test_a_stated_coupling_converts_the_device_plane_field_as_m_times_e_in(jones):
    """``E_in`` per pixel in the (a, b) frame is the ideal device's field at phase 0; the coupled device's field must be the
    level's matrix times it, and its x / y components those of ``E_a a_t + E_b b_t``."""
    shown = pattern()
    beam = oblique(jones=jones, position_mm=(0.01, -0.01))
    incident = plane_fields(device(), 0.0, "PHASE_RAD", beam)
    out = plane_fields(device(**MATRIX), shown, "LEVELS", beam)
    rows, columns = out["rows"], out["columns"]
    m = matrices({"phase_rad": PHASES, **MATRIX}, len(PHASES))[shown[np.ix_(rows, columns)]]
    e_a, e_b = incident["field_a"][0], incident["field_b"][0]
    expected_a = m[..., 0, 0] * e_a + m[..., 0, 1] * e_b
    expected_b = m[..., 1, 0] * e_a + m[..., 1, 1] * e_b
    scale = float(np.max(np.abs(e_a) + np.abs(e_b)))
    np.testing.assert_allclose(out["field_a"][0], expected_a, rtol=0.0, atol=1e-13 * scale)
    np.testing.assert_allclose(out["field_b"][0], expected_b, rtol=0.0, atol=1e-13 * scale)
    a_t, b_t = transverse_basis(beam)
    np.testing.assert_allclose(out["field_x"][0], expected_a * a_t[0] + expected_b * b_t[0], rtol=0.0, atol=1e-13 * scale)
    np.testing.assert_allclose(out["field_y"][0], expected_a * a_t[1] + expected_b * b_t[1], rtol=0.0, atol=1e-13 * scale)
    for name, (i, k) in {"jones_aa": (0, 0), "jones_ab": (0, 1), "jones_ba": (1, 0), "jones_bb": (1, 1)}.items():
        np.testing.assert_allclose(out[name], m[..., i, k], rtol=0.0, atol=1e-15)


def test_the_hemisphere_holds_the_delivered_fraction_of_a_coupled_device():
    for beam in (oblique(), oblique(jones=None)):
        result = modulator_field(device(**MATRIX), pattern(), "LEVELS", [beam], HEMISPHERE)
        assert result.scalars["grid_relative_power"] == pytest.approx(result.scalars["delivered_relative_power"], rel=2e-4)
        assert result.scalars["reflection_matrix"] == "STATED" and JONES_ASSUMPTION in result.scalars["assumptions"]


def test_an_unpolarized_beam_adds_the_coupled_halves_incoherently():
    """A uniform level: every pixel reflects ``M``, so the unpolarized delivered fraction is ``fill |M|_F^2 / 2``; the device
    plane carries the incoherent halves ``field_ab`` / ``field_ba``."""
    m = matrices({"phase_rad": PHASES, **MATRIX}, len(PHASES))[1]
    result = modulator_field(device(**MATRIX), 1, "LEVELS", [oblique(jones=None)], {"output": {"kind": "DEVICE_PLANE"}})
    fractions = result.scalars["beams"][0]["fractions"]
    assert fractions["modulated"] == pytest.approx(0.81 * 0.5 * (abs(m[0, 0]) ** 2 + abs(m[0, 1]) ** 2), rel=1e-12)
    assert fractions["orthogonal"] == pytest.approx(0.81 * 0.5 * (abs(m[1, 0]) ** 2 + abs(m[1, 1]) ** 2), rel=1e-12)
    arrays = result.arrays
    assert {"field_ab", "field_ba"} <= set(arrays) and "field_x" not in arrays
    np.testing.assert_allclose(arrays["field_ab"][0], arrays["field_b"][0] * (m[0, 1] / m[1, 1]), rtol=1e-12, atol=0.0)


def test_an_unknown_polarization_is_bounded_by_the_extremes_of_its_two_by_two_form():
    """The delivered fraction of a uniform level lies in ``fill [lambda_min, lambda_max]`` of ``M^H M``; and the hemisphere's
    power of a pattern for any stated polarization lies within the unknown beam's bounds, which a split between a and b alone
    (no cross term) would not hold."""
    m = matrices({"phase_rad": PHASES, **MATRIX}, len(PHASES))[2]
    uniform = modulator_field(device(**MATRIX), 2, "LEVELS", [oblique(polarization_known=False)], {"output": {"kind": "DEVICE_PLANE"}})
    low, high = np.linalg.eigvalsh(m.conj().T @ m)
    assert uniform.scalars["delivered_relative_power_bounds"] == pytest.approx([0.81 * low, 0.81 * high], rel=1e-12)
    # (the bounds are reached: the eigenvectors of M^H M, as Jones vectors E = j_a a_t + j_b b_t of the beam)
    hemisphere = modulator_field(device(**MATRIX), 2, "LEVELS", [oblique(polarization_known=False)], HEMISPHERE)
    a_t, b_t = transverse_basis(oblique())
    reached = []
    for vector in np.linalg.eigh(m.conj().T @ m)[1].T:
        e = vector[0] * a_t + vector[1] * b_t
        stated = modulator_field(device(**MATRIX), 2, "LEVELS", [oblique(jones=(complex(e[0]), complex(e[1])))], HEMISPHERE)
        reached.append(stated.scalars["grid_relative_power"])
    assert hemisphere.scalars["grid_relative_power_bounds"] == pytest.approx(reached, rel=5e-4)
    shown = pattern()
    unknown = modulator_field(device(**MATRIX), shown, "LEVELS", [oblique(polarization_known=False)], HEMISPHERE)
    lower, upper = unknown.scalars["grid_relative_power_bounds"]
    rng = np.random.default_rng(5)
    for _ in range(6):
        j = rng.normal(size=2) + 1j * rng.normal(size=2)
        stated = modulator_field(device(**MATRIX), shown, "LEVELS", [oblique(jones=(complex(j[0]), complex(j[1])))], HEMISPHERE)
        power = stated.scalars["grid_relative_power"]
        assert lower * (1.0 - 1e-12) <= power <= upper * (1.0 + 1e-12)  # (every summed power's interval is exact: rounding only)


# ------------------------------------------------------------------------------------------------ ray trace


def engine_response(**override) -> ModulatorTableResponse:
    fields = dict(amplitude=(0.8, 0.6), orthogonal_amplitude=(0.7, 0.5), orthogonal_phase_rad=(0.0, 0.4), coupling_ab_amplitude=(0.1, 0.2),
                  coupling_ab_phase_rad=(0.0, 1.0), coupling_ba_amplitude=(0.3, 0.1), coupling_ba_phase_rad=(0.0, 2.0))
    fields.update(override)
    return ModulatorTableResponse(wavelength_nm=532.0, phase_rad=(0.0, 1.5), data_kind="assumed", **fields)


@pytest.mark.parametrize("angle_deg, column", [(90.0, 0), (0.0, 1)])
def test_the_trace_reflects_a_uniform_level_by_its_matrix(angle_deg, column):
    """The source is polarized along global Y: with the modulated axis at 90 deg it is all along a, at 0 deg all along b. Level
    0 reflects ``0.9 |M e|^2`` of the power (fill factor 1, reflectance 0.9) and turns the polarization to ``M e``: (0.8, 0.3)
    in (a, b) from a, (0.1, 0.7) from b, both real, so linear at ``atan(M_ba / M_aa)`` (or ``atan(M_ab / M_bb)``) from Y."""
    surface = face(lcos(pattern=ModulatorPattern(content="levels", uniform_value=0.0), fill_factor=1.0, responses=(engine_response(),),
                        modulated_polarization_angle_deg=angle_deg))
    result = mirror_run(surface)
    (arrival,) = result.observations[0].arrivals
    out = (0.8, 0.3) if column == 0 else (0.1, 0.7)
    assert arrival.detected_power_W == pytest.approx(0.9 * (out[0] ** 2 + out[1] ** 2), rel=1e-12)
    along_y = out[0] if column == 0 else out[1]
    assert abs(arrival.polarization_state.major_axis[1]) == pytest.approx(along_y / math.hypot(*out), rel=1e-9)
    assert not any(i.code == "OUT_OF_MODEL_SCOPE" for i in result.issues)
    (line,) = result.power_budget.lines
    assert line.conserved and line.sinks["UNMODELLED_RESPONSE"] == pytest.approx(1.0 - 0.9 * (out[0] ** 2 + out[1] ** 2), rel=1e-9)


def test_without_the_fields_the_trace_of_a_uniform_level_is_unchanged():
    plain = ModulatorTableResponse(wavelength_nm=532.0, phase_rad=(0.0, 1.5), amplitude=(0.8, 0.6), data_kind="assumed")
    diagonal = engine_response(orthogonal_amplitude=None, orthogonal_phase_rad=None, coupling_ab_amplitude=None, coupling_ab_phase_rad=None,
                               coupling_ba_amplitude=None, coupling_ba_phase_rad=None)
    assert diagonal == plain
    run = mirror_run(face(lcos(pattern=ModulatorPattern(content="levels", uniform_value=0.0), fill_factor=1.0, responses=(plain,),
                              modulated_polarization_angle_deg=90.0)))
    assert run.observations[0].arrivals[0].detected_power_W == pytest.approx(0.9 * 0.64, rel=1e-12)


def test_a_pattern_on_a_coupled_device_bounds_both_beams_by_the_most_each_output_carries():
    """Two levels across the array, light all along a: the modulated beam is bounded by ``0.9 max |M_aa|^2`` and the
    orthogonal one, whose output now differs between the levels, by ``0.9 max |M_ba|^2``; both name the coupling."""
    digest = "ab" * 32
    shown = np.zeros((COUNT[1], COUNT[0]))
    shown[:, COUNT[0] // 2:] = 1
    surface = face(lcos(pattern=ModulatorPattern(content="levels", sha256=digest), fill_factor=1.0, responses=(engine_response(),),
                        modulated_polarization_angle_deg=90.0))
    result = mirror_run(surface, {digest: shown})
    bounded = {i.numerical_context["beam"]: i.numerical_context for i in result.issues
               if i.code == "OUT_OF_MODEL_SCOPE" and i.numerical_context.get("cause") == MODULATOR_POWER_BOUNDED}
    assert bounded["MODULATED"]["power_upper_bound_W"] == pytest.approx(0.9 * 0.8 ** 2, rel=1e-12)
    assert bounded["ORTHOGONAL"]["power_upper_bound_W"] == pytest.approx(0.9 * 0.3 ** 2, rel=1e-12)
    for context in bounded.values():
        assert context["reason"] == MODULATOR_DIFFRACTION_IN_ANALYSIS and context["polarization_coupling"] == MODULATOR_POLARIZATION_COUPLED
    (line,) = result.power_budget.lines
    assert line.conserved


def test_a_pattern_whose_orthogonal_row_is_the_same_on_every_level_keeps_a_known_orthogonal_beam():
    """Coupling only from b into a and the same b row on both levels: the b output is uniform, so the orthogonal beam reflects
    specularly with a known power, ``0.9 |M_bb j_b|^2`` for light all along b."""
    digest = "cd" * 32
    shown = np.zeros((COUNT[1], COUNT[0]))
    shown[:, COUNT[0] // 2:] = 1
    response = engine_response(orthogonal_amplitude=(0.7, 0.7), orthogonal_phase_rad=None, coupling_ba_amplitude=None, coupling_ba_phase_rad=None)
    surface = face(lcos(pattern=ModulatorPattern(content="levels", sha256=digest), fill_factor=1.0, responses=(response,),
                        modulated_polarization_angle_deg=0.0))
    result = mirror_run(surface, {digest: shown})
    beams = {i.numerical_context["beam"] for i in result.issues if i.numerical_context.get("cause") == MODULATOR_POWER_BOUNDED}
    assert "ORTHOGONAL" not in beams and "MODULATED" in beams
    known = [a.detected_power_W for a in result.observations[0].arrivals if a.detected_power_W is not None]
    assert known == [pytest.approx(0.9 * 0.49, rel=1e-12)]


def test_the_run_analysis_and_the_trace_agree_on_the_orthogonal_power_of_a_coupled_device():
    """At 30 deg of incidence, light at 45 deg, a two-level stripe pattern whose b row is the same on both levels but whose
    a row couples in light from b: the trace states the orthogonal beam's power (the b output is uniform) and the run's
    ``MODULATOR_FIELD`` analysis (through ``modulator_field_of_run``) the same power as its orthogonal fraction times the
    reflectance; the document names the stated matrix."""
    from os_optics import EngineConfiguration, ValidationRequest
    from os_optics import builders as B
    from os_optics.contracts import EngineeringComponentSnapshot, JonesVector, Observation, Pose3D, ProjectSnapshot
    from os_optics.contracts.optics import CircularAperture
    from os_optics.results.modulator_run import modulator_field_of_run
    from os_optics.validation.pipeline import evaluate

    import test_modulator_field_light as light

    t = math.radians(30.0)
    d = np.array([math.sin(t), 0.0, -math.cos(t)])
    src = B.laser("S", wavelength_nm=light.WAVELENGTH_NM, power_W=1.0, waist_radius_mm=0.5, position=tuple(-30.0 * d), direction=tuple(d),
                  up=(0.0, 1.0, 0.0), polarization=JonesVector.linear(45.0))
    response = engine_response(orthogonal_amplitude=(0.7, 0.7), orthogonal_phase_rad=(0.2, 0.2), coupling_ba_amplitude=None,
                               coupling_ba_phase_rad=None)
    device = EngineeringComponentSnapshot(instance_id="SLM", role="other_optical", pose=Pose3D(), surfaces=(light.face(light.lcos(
        ModulatorPattern(content="levels", sha256=light.DIGEST), fill_factor=1.0, responses=(response,))),))
    plane = Observation(observation_id="D", pose=Pose3D(position_mm=(0.0, 0.0, 60.0)), aperture=CircularAperture(radius_mm=400.0), absorbing=True)
    request = ValidationRequest(project=ProjectSnapshot(name="coupled", components=(src, device), observations=(plane,)),
                                configuration=EngineConfiguration(run_layout=False, run_control=False))
    shown = (np.mgrid[0:light.COUNT[1], 0:light.COUNT[0]][1] // 4 % 2).astype(np.int64)
    patterns = {light.DIGEST: shown}
    result = evaluate(request, patterns=patterns)
    (orthogonal,) = [a for o in result.observations for a in o.arrivals if a.detected_power_W is not None]
    document = modulator_field_of_run(light.as_run(request, patterns), "SLM")
    (beam,) = document.arrays["summary"]["beams"]
    assert beam["fractions"]["orthogonal"] * light.R == pytest.approx(orthogonal.detected_power_W, rel=1e-9)
    assert 0.05 < beam["fractions"]["orthogonal"] < 0.95
    assert document.arrays["summary"]["reflection_matrix"] == "STATED" and "reflection_matrix" in document.arrays["conventions"]
