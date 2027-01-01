"""A modulator pattern that states its reflected field finer than one pixel (``SubpixelFieldV1`` /
``contracts.optics.ModulatorSubpixelField``, ``subpixel_fields`` of the pattern): absent, every payload and hash is as before;
stated, the Project binds the field's file by its SHA-256 and the lowering refuses a malformed one; ``MODULATOR_FIELD``
samples the beam at the sub-pixel positions and propagates them (at one sample per pixel bit for bit the per-pixel result,
and a piecewise-constant field at four samples per pixel the per-pixel result by construction); a smoothed phase step
lowers a blazed grating's first order as an independent Fourier series of the samples predicts; and the ray trace takes the
device as patterned, bounding its beams (``MODULATOR_SUBPIXEL_FIELD``)."""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from os_optics._vendor.shared_contracts.design_catalog.modulator import FilePatternV1, ModulatorModelV1, UniformPatternV1
from os_optics.contracts import ModulatorPattern, ModulatorSubpixelField
from os_optics.local import lower_project, run_optical_project, verify_run_artifacts
from os_optics.local.errors import LocalRunError
from os_optics.native_library import add_to_project, build_native_model
from os_optics.optics.modulator import SubpixelFieldG, subpixel_offsets
from os_optics.optics.rays.tracer import MODULATOR_DIFFRACTION_IN_ANALYSIS, MODULATOR_POWER_BOUNDED, MODULATOR_SUBPIXEL_FIELD
from os_optics.results import load_run
from os_optics.results import modulator_field as kernel
from os_optics.results.modulator_field import SUBPIXEL_ASSUMPTIONS, IncidentBeam, ModulatorFieldError, modulator_field

from local_helpers import plane, project, source
from test_modulator_field import HEMISPHERE, oblique, small
from test_modulator_interaction import COUNT, face, lcos, mirror_run
from test_modulator_jones import MATRIX, PHASES, RECORDED_HASHES, device, hash_at_recording, matrices, native_scene

FIELD = {"wavelength_nm": "532", "oversampling": [2, 2], "file_name": "field.npy", "sha256": "b" * 64, "data_kind": "INDEPENDENTLY_COMPUTED"}
DEVICE_PLANE = {"output": {"kind": "DEVICE_PLANE"}}


def npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def stated(values: np.ndarray, oversampling: tuple[int, int], wavelength_nm: float = 500.0) -> tuple[SubpixelFieldG, ...]:
    return (SubpixelFieldG(wavelength_nm, oversampling, hashlib.sha256(npy(values)).hexdigest(), "assumed", values=values),)


def held(values: np.ndarray, oversampling: tuple[int, int]) -> np.ndarray:
    """Each pixel's value on every one of its samples: the piecewise-constant field at ``oversampling``."""
    return np.repeat(np.repeat(values, oversampling[1], axis=0), oversampling[0], axis=1)


# ------------------------------------------------------------------------------------------------ contracts and hashes


def test_absent_fields_keep_the_exact_earlier_payloads():
    uniform = UniformPatternV1(content="LEVELS", value="2")
    assert set(uniform.model_dump(mode="json")) == {"kind", "content", "value"}
    assert set(FilePatternV1(content="PHASE_RAD", file_name="p.npy", sha256="a" * 64).model_dump(mode="json")) == {"kind", "content", "file_name", "sha256"}
    assert set(ModulatorPattern(content="levels", uniform_value=2.0).model_dump(mode="json")) == {"content", "uniform_value", "sha256"}
    with_field = UniformPatternV1.model_validate({"kind": "UNIFORM", "content": "LEVELS", "value": "2", "subpixel_fields": [FIELD]})
    assert with_field.model_dump(mode="json")["subpixel_fields"][0]["oversampling"] == [2, 2]
    assert UniformPatternV1.model_validate(with_field.model_dump(mode="json")) == with_field


@pytest.mark.parametrize("bad, message", [
    ({"oversampling": [0, 2]}, "1 to 16 samples per pixel"),
    ({"oversampling": [2, 17]}, "1 to 16 samples per pixel"),
    ({"wavelength_nm": "0"}, "wavelength_nm must be positive"),
])
def test_a_field_with_no_samples_or_no_wavelength_is_refused(bad, message):
    with pytest.raises(ValidationError, match=message):
        UniformPatternV1.model_validate({"kind": "UNIFORM", "content": "PHASE_RAD", "value": "0", "subpixel_fields": [{**FIELD, **bad}]})
    if "oversampling" in bad:
        with pytest.raises(ValidationError, match="1 to 16 samples per pixel"):
            ModulatorSubpixelField(wavelength_nm=532.0, oversampling=tuple(bad["oversampling"]), sha256="b" * 64, data_kind="assumed")


def test_a_micromirror_pattern_and_two_fields_at_one_wavelength_are_refused():
    with pytest.raises(ValidationError, match="BINARY pattern"):
        UniformPatternV1.model_validate({"kind": "UNIFORM", "content": "BINARY", "value": "1", "subpixel_fields": [FIELD]})
    with pytest.raises(ValidationError, match="one sub-pixel field per wavelength"):
        FilePatternV1.model_validate({"kind": "FILE", "content": "LEVELS", "file_name": "p.npy", "sha256": "a" * 64,
                                      "subpixel_fields": [FIELD, {**FIELD, "file_name": "other.npy"}]})
    engine = ModulatorSubpixelField(wavelength_nm=532.0, oversampling=(2, 2), sha256="b" * 64, data_kind="assumed")
    with pytest.raises(ValidationError, match="no subpixel_fields"):
        ModulatorPattern(content="binary", uniform_value=1.0, subpixel_fields=(engine,))
    with pytest.raises(ValidationError, match="one sub-pixel field per wavelength"):
        ModulatorPattern(content="levels", uniform_value=1.0, subpixel_fields=(engine, engine))


def small_scene(fields: list[dict] | None = None, *, phase_responses: list[dict] | None = None) -> dict:
    """A native 256 x 192 LCOS (8 um pixels) lit along -Z at 532 nm by a 0.2 mm waist, showing level 2 of a four-level table."""
    response = {"kind": "TABLE", "wavelength_nm": "532", "phase_rad": list(PHASES), "data_kind": "INDEPENDENTLY_COMPUTED", "source": "Synthetic test table"}
    parameters = {"pixel_count": [256, 192], "pitch_um": "8", "fill_factor": "0.9", "reflectance": "0.9", "width_mm": "3",
                  "height_mm": "2.5", "thickness_mm": "3", "phase_responses": phase_responses or [response], "model_id": "dev"}
    base = project([source(position=(0.0, 0.0, 100.0), wavelength_nm=532.0, waist_mm=0.2, quaternion=(0.0, 1.0, 0.0, 0.0))],
                   [plane("OUT", (0.0, 0.0, 150.0), quaternion=(1.0, 0.0, 0.0, 0.0), radius_mm=100.0)])
    doc = add_to_project(base, build_native_model("modulator.lcos_phase", parameters), instance_id="M", position_mm=(0.0, 0.0, 0.0))
    (component,) = [c for c in doc["components"] if c["instance_id"] == "M"]
    component["modulator_pattern"] = {"kind": "UNIFORM", "content": "LEVELS", "value": "2", **({"subpixel_fields": fields} if fields else {})}
    return doc


def a_field(data: bytes, oversampling=(2, 2), name: str = "field.npy") -> dict:
    return {**FIELD, "oversampling": list(oversampling), "file_name": name, "sha256": hashlib.sha256(data).hexdigest()}


SMOOTH = np.exp(1j * np.linspace(0.0, 3.0, 384 * 512)).reshape(384, 512) * 0.95  # (a passive a-a field at 2 x 2 samples per pixel)


def test_a_project_without_a_field_keeps_its_recorded_hashes_and_a_stated_field_is_bound_by_its_digest():
    assert hash_at_recording(lower_project(native_scene({}))) == RECORDED_HASHES[False][0]
    data = npy(SMOOTH)
    lowered = lower_project(small_scene([a_field(data)]), pattern_files={"field.npy": data})
    request = lowered.request.model_dump(mode="json")
    (surface,) = [s for c in request["project"]["components"] for s in c["surfaces"] if s["interaction"]["kind"] == "modulator"]
    (finer,) = surface["interaction"]["pattern"]["subpixel_fields"]
    assert finer == {"wavelength_nm": 532.0, "oversampling": [2, 2], "sha256": hashlib.sha256(data).hexdigest(), "data_kind": "independently_computed"}
    assert lowered.pattern_files == {"field.npy": data} and lowered.patterns[finer["sha256"]].dtype == np.complex128
    plain = lower_project(small_scene()).engine_input_hash
    other = npy(SMOOTH * 0.5)
    changed = lower_project(small_scene([a_field(other)]), pattern_files={"field.npy": other}).engine_input_hash
    assert len({plain, lowered.engine_input_hash, changed}) == 3


def _refusal(doc: dict, files: dict) -> str:
    with pytest.raises(LocalRunError) as refused:
        lower_project(doc, pattern_files=files)
    return json.dumps([p.message for p in refused.value.problems] if getattr(refused.value, "problems", None) else str(refused.value))


@pytest.mark.parametrize("values, message", [
    (np.ones((192, 256), dtype=np.complex128), "its shape is [192, 256]"),
    (np.where(np.arange(384 * 512).reshape(384, 512) == 7, np.nan, 1.0).astype(np.complex128), "not all finite"),
    (SMOOTH / 0.9, "not passive"),
    (np.ones((384, 512), dtype=np.int64), "complex (or real) numbers"),
    (np.tile(np.array([[1.0, 0.1], [0.1, 1.0]], dtype=np.complex128), (384, 512, 1, 1)), "not passive"),
])
def test_a_malformed_field_is_refused(values, message):
    data = npy(values)
    assert message in _refusal(small_scene([a_field(data)]), {"field.npy": data})


@pytest.mark.parametrize("value", [1e79, 1e308j])
def test_an_oversized_finite_subpixel_response_is_refused_without_overflow(value):
    from os_optics.optics.modulator import subpixel_problem

    with np.errstate(over="raise", invalid="raise"):
        for field in (np.array([[value]]), (value * np.eye(2))[None, None, :, :]):
            assert "not passive" in subpixel_problem(field, (1, 1), (1, 1), 1e-8)


def test_a_field_whose_bytes_differ_from_its_digest_or_that_is_missing_is_refused():
    data = npy(SMOOTH)
    assert "has SHA-256" in _refusal(small_scene([a_field(data)]), {"field.npy": npy(SMOOTH * 0.5)})
    assert "is in none of" in _refusal(small_scene([a_field(data)]), {})


def test_an_aa_field_beside_a_response_that_states_its_matrix_is_refused_and_a_whole_matrix_is_taken():
    jones = {"kind": "TABLE", "wavelength_nm": "532", "phase_rad": list(PHASES), "data_kind": "INDEPENDENTLY_COMPUTED",
             **{name: list(values) for name, values in MATRIX.items()}}
    data = npy(SMOOTH)
    assert "state each sample's whole matrix" in _refusal(small_scene([a_field(data)], phase_responses=[jones]), {"field.npy": data})
    whole = np.zeros((384, 512, 2, 2), dtype=np.complex128)
    whole[..., 0, 0], whole[..., 1, 1] = SMOOTH, 0.9
    data = npy(whole)
    lower_project(small_scene([a_field(data)], phase_responses=[jones]), pattern_files={"field.npy": data})


# ------------------------------------------------------------------------------------------------ MODULATOR_FIELD

REQUESTS = (DEVICE_PLANE, {"output": {"kind": "ORDERS", "period_px": [8, 2], "max_order": [3, 1]}},
            {"output": {"kind": "FOURIER_LENS", "focal_length_mm": 100, "half_extent_mm": [1.0, 0.8], "samples": [61, 41]}})


@pytest.mark.parametrize("request_", REQUESTS)
def test_one_sample_per_pixel_is_the_per_pixel_result_bit_for_bit(request_):
    """A field at oversampling 1 equal to each pixel's ``amplitude exp(i phase)`` is the per-pixel model's arithmetic exactly."""
    model = small("LCOS_PHASE", "0.81", phase_responses=[{"kind": "TABLE", "wavelength_nm": "500", "phase_rad": list(PHASES),
                                                           "amplitude": ["1", "0.9", "0.8", "0.95"], "data_kind": "ASSUMED"}])
    shown = np.random.default_rng(3).integers(0, 4, (48, 64))
    amplitude = np.array([1.0, 0.9, 0.8, 0.95])[shown]
    values = amplitude * np.exp(1j * np.array([float(p) for p in PHASES])[shown])
    base = modulator_field(model, shown, "LEVELS", [oblique()], request_)
    fine = modulator_field(model, shown, "LEVELS", [oblique()], request_, subpixel_fields=stated(values, (1, 1)))
    for name, array in base.arrays.items():
        np.testing.assert_array_equal(fine.arrays[name], array, err_msg=name)
    for key in ("delivered_relative_power", "orders", "grid_relative_power"):
        assert fine.scalars.get(key) == base.scalars.get(key)
    record = fine.scalars["subpixel_field"]
    assert record["oversampling"] == [1, 1] and record["form"] == "AA" and record["pixel_mean_rms_difference"] < 1e-15
    assert SUBPIXEL_ASSUMPTIONS[0] in fine.scalars["assumptions"] and "subpixel_field" not in base.scalars


def test_one_sample_per_pixel_preserves_stated_amplitude_without_a_magnitude_round_trip():
    model = small("LCOS_PHASE", "0.81", phase_responses=[{"kind": "TABLE", "wavelength_nm": "500", "phase_rad": list(PHASES),
                                                           "amplitude": ["1", "0.9", "0.8", "0.95"], "data_kind": "ASSUMED"}])
    shown = np.ones((48, 64), dtype=int)
    values = 0.9 * np.exp(1j * np.full(shown.shape, float(PHASES[1])))

    def delivered(fields):
        result = modulator_field(model, shown, "LEVELS", [oblique()], DEVICE_PLANE, subpixel_fields=fields)
        return result.scalars["delivered_relative_power"]

    reference = delivered(())
    assert delivered(stated(values, (1, 1))) == reference
    assert delivered(stated(0.5 * values, (1, 1))) < reference


def test_a_whole_matrix_at_one_sample_per_pixel_is_the_per_level_matrix_result():
    shown = np.random.default_rng(271).integers(0, len(PHASES), (48, 64))
    m = matrices({"phase_rad": PHASES, **MATRIX}, len(PHASES))[shown]
    base = modulator_field(device(**MATRIX), shown, "LEVELS", [oblique()], DEVICE_PLANE)
    fine = modulator_field(device(**MATRIX), shown, "LEVELS", [oblique()], DEVICE_PLANE, subpixel_fields=stated(m, (1, 1)))
    for name in ("field_a", "field_b", "field_x", "field_y"):
        np.testing.assert_allclose(fine.arrays[name], base.arrays[name], rtol=0.0, atol=1e-13 * float(np.max(np.abs(base.arrays[name]))))
    assert fine.scalars["beams"][0]["fractions"] == pytest.approx(base.scalars["beams"][0]["fractions"], rel=1e-12)
    assert fine.scalars["subpixel_field"]["form"] == "MATRIX"
    np.testing.assert_allclose(fine.arrays["subpixel_ba"], m[..., 1, 0], rtol=0.0, atol=1e-15)


def _sub(values: np.ndarray, oversampling: tuple[int, int], aperture: tuple[float, float], x: np.ndarray, y: np.ndarray):
    sx, sy = oversampling
    offsets_x, offsets_y = subpixel_offsets(sx, aperture[0]), -subpixel_offsets(sy, aperture[1])
    return kernel._Sub(stated=None, oversampling=oversampling, aperture=(aperture[0] / sx, aperture[1] / sy), offsets_x=offsets_x,
                       offsets_y=offsets_y, xs=(x[:, None] + offsets_x).ravel(), ys=(y[:, None] + offsets_y).ravel(), values=values)


@pytest.mark.parametrize("oversampling", [(2, 2), (4, 4), (3, 2)])
def test_a_piecewise_constant_field_propagates_exactly_as_its_pixels(oversampling):
    """With the same field on every sample of a pixel, the samples' apertures tile the pixel's and their envelopes sum to its
    envelope (``sum_j (a / s) sinc(a alpha / (s lambda)) exp(-i k alpha dx_j) = a sinc(a alpha / lambda)``): the propagating
    integral of the normalization, on the same samples of the lattice period, and the far field equal the per-pixel ones to
    rounding, term by term."""
    dev = replace(kernel.device_of(small("LCOS_PHASE", "0.81")), limits=kernel.ModulatorFieldLimits(zone_samples=64))
    values = np.random.default_rng(3).normal(size=(12, 16)) + 1j * np.random.default_rng(4).normal(size=(12, 16))
    wavelength, light_dir = 500e-6, (-0.24, 0.24)
    k = math.tau / wavelength
    aperture = (dev.pitch_mm[0] * 0.9, dev.pitch_mm[1] * 0.9)
    pixel = kernel._State(values, light_dir)
    terms = kernel._propagating_terms([pixel], light_dir, dev, aperture, wavelength)
    per_pixel = kernel._propagating_total([pixel], terms, dev, aperture, wavelength)
    x, y = np.arange(16) * dev.pitch_mm[0], -np.arange(12) * dev.pitch_mm[1]
    sub = _sub(held(values, oversampling), oversampling, aperture, x, y)
    samples = kernel._split(kernel._State(sub.values, light_dir), sub)
    assert kernel._subpixel_propagating_total(samples, light_dir, dev, sub, wavelength, k) == pytest.approx(per_pixel, rel=1e-13)
    # the far field: the pixels' envelope times their array factor against the samples'
    alpha, beta = np.linspace(-0.9, 0.4, 57), np.linspace(-0.3, 0.8, 43)
    envelope = kernel._envelope(beta, light_dir[1], aperture[1], wavelength)[:, None] * kernel._envelope(alpha, light_dir[0], aperture[0], wavelength)[None, :]
    far = aperture[0] * aperture[1] * envelope * kernel._array_factor(values, x, y, alpha - light_dir[0], beta - light_dir[1], k)
    envelope = (kernel._envelope(beta, light_dir[1], sub.aperture[1], wavelength)[:, None]
                * kernel._envelope(alpha, light_dir[0], sub.aperture[0], wavelength)[None, :])
    fine = sub.aperture[0] * sub.aperture[1] * envelope * kernel._array_factor(kernel._fine_values(samples, sub), sub.xs, sub.ys,
                                                                              alpha - light_dir[0], beta - light_dir[1], k)
    np.testing.assert_allclose(fine, far, rtol=0.0, atol=1e-12 * float(np.max(np.abs(far))))


def test_the_samples_propagating_integral_is_the_hemispheres_for_any_field():
    """A random field at 2 x 2 samples per pixel: the lattice quadrature against a direct sum over the hemisphere."""
    dev = kernel.device_of(small("LCOS_PHASE", "0.81"))
    rng = np.random.default_rng(8)
    wavelength, light_dir = 500e-6, (-0.24, 0.24)
    k = math.tau / wavelength
    aperture = (dev.pitch_mm[0] * 0.9, dev.pitch_mm[1] * 0.9)
    x, y = np.arange(16) * dev.pitch_mm[0], -np.arange(12) * dev.pitch_mm[1]
    sub = _sub(rng.normal(size=(24, 32)) + 1j * rng.normal(size=(24, 32)), (2, 2), aperture, x, y)
    samples = kernel._split(kernel._State(sub.values, light_dir), sub)
    quadrature = kernel._subpixel_propagating_total(samples, light_dir, dev, sub, wavelength, k)
    grid = np.linspace(-1.0, 1.0, 2001)
    prefactor = sub.aperture[0] * sub.aperture[1] / wavelength
    total = 0.0
    for rows in np.array_split(np.arange(grid.size), 10):
        beta = grid[rows]
        far = kernel._array_factor(sub.values, sub.xs, sub.ys, grid - light_dir[0], beta - light_dir[1], k)
        envelope = (kernel._envelope(beta, light_dir[1], sub.aperture[1], wavelength)[:, None]
                    * kernel._envelope(grid, light_dir[0], sub.aperture[0], wavelength)[None, :])
        gamma = np.sqrt(np.maximum(1.0 - grid[None, :] ** 2 - beta[:, None] ** 2, 0.0))
        total += float(np.sum(gamma * np.abs(prefactor * envelope * far) ** 2))
    assert quadrature == pytest.approx(total * (grid[1] - grid[0]) ** 2, rel=1e-4)


def wide_beam() -> IncidentBeam:
    """A beam 25,000 pitches across, tilted 20 deg: across the array its field varies by less than 1e-6 of its value, across
    one pixel by less than ``2 L (pitch / 2) / w^2`` = 2e-7."""
    return oblique(radius_mm=(50.0, 50.0))


@pytest.mark.parametrize("request_", REQUESTS[1:])
def test_a_piecewise_constant_field_at_four_samples_per_pixel_is_the_per_pixel_result(request_):
    """The propagation is the per-pixel one by construction (above); what differs is the incident beam, taken at the samples
    instead of the pixel centres. For ``wide_beam`` that changes the normalized field by at most ``delta`` = 2e-7, so every
    relative power (a quadratic form of the normalized field of norm at most the delivered fraction) moves by at most ``D (2
    delta + delta^2) (1 + 1 / Q)`` with ``Q`` the propagating share (above 0.99): 1e-6 bounds it."""
    shown = np.random.default_rng(3).uniform(0.0, math.tau, (48, 64))
    model = small("LCOS_PHASE", "0.81")
    base = modulator_field(model, shown, "PHASE_RAD", [wide_beam()], request_)
    fine = modulator_field(model, shown, "PHASE_RAD", [wide_beam()], request_, subpixel_fields=stated(held(np.exp(1j * shown), (4, 4)), (4, 4)))
    if "orders" in base.scalars:
        powers = [(a["relative_power"], b["relative_power"]) for a, b in zip(base.scalars["orders"], fine.scalars["orders"])]
        assert max(abs(a - b) for a, b in powers) < 1e-6 and max(a for a, _ in powers) > 0.01
    else:
        assert fine.scalars["grid_relative_power"] == pytest.approx(base.scalars["grid_relative_power"], abs=1e-6)
        irradiance = base.arrays["relative_irradiance_per_mm2"]
        np.testing.assert_allclose(fine.arrays["relative_irradiance_per_mm2"], irradiance, rtol=0.0, atol=1e-6 * float(np.sum(irradiance)))
    assert fine.scalars["delivered_relative_power"] == pytest.approx(base.scalars["delivered_relative_power"], rel=1e-14)


def test_the_hemisphere_holds_the_delivered_fraction_of_a_field_finer_than_one_pixel():
    rng = np.random.default_rng(12)
    shown = rng.uniform(0.0, math.tau, (48, 64))
    values = 0.9 * np.exp(1j * (held(shown, (3, 3)) + rng.normal(scale=0.5, size=(144, 192))))
    result = modulator_field(small("LCOS_PHASE", "0.81"), shown, "PHASE_RAD", [oblique()], HEMISPHERE, subpixel_fields=stated(values, (3, 3)))
    ideal = modulator_field(small("LCOS_PHASE", "0.81"), shown, "PHASE_RAD", [oblique()], DEVICE_PLANE).scalars["beams"][0]["fractions"]
    fractions = result.scalars["beams"][0]["fractions"]  # (the samples' modulus 0.9 on the modulated axis alone)
    assert fractions["modulated"] == pytest.approx(0.81 * ideal["modulated"], rel=1e-6)
    assert fractions["orthogonal"] == pytest.approx(ideal["orthogonal"], rel=1e-6)
    assert result.scalars["grid_relative_power"] == pytest.approx(result.scalars["delivered_relative_power"], rel=2e-4)


def test_the_device_plane_reports_the_field_at_the_documented_sample_positions():
    """Sample ``(i, j)`` of pixel ``(r, c)`` lies at ``x_c + ((j + 1/2) / s_x - 1/2) a_x``, ``y_r + (1/2 - (i + 1/2) / s_y) a_y``
    with ``a = pitch sqrt(fill_factor)``: sample columns along +X, sample rows along -Y."""
    model = small("LCOS_PHASE", "0.64")
    result = modulator_field(model, 0.0, "PHASE_RAD", [oblique()], DEVICE_PLANE, subpixel_fields=stated(np.ones((96, 256)), (4, 2)))
    arrays = result.arrays
    x0 = (arrays["columns"][0] - 31.5) * 0.002
    y0 = (23.5 - arrays["rows"][0]) * 0.0025
    assert arrays["x_mm"][:4] == pytest.approx(x0 + np.array([-0.375, -0.125, 0.125, 0.375]) * 0.002 * 0.8, abs=1e-15)
    assert arrays["y_mm"][:2] == pytest.approx(y0 + np.array([0.25, -0.25]) * 0.0025 * 0.8, abs=1e-15)
    assert arrays["field_a"].shape[1:] == (arrays["y_mm"].size, arrays["x_mm"].size) == (2 * arrays["rows"].size, 4 * arrays["columns"].size)
    sample = 0.002 * 0.8 / 4 * 0.0025 * 0.8 / 2
    delivered = float(np.sum(np.abs(arrays["field_a"]) ** 2 + np.abs(arrays["field_b"]) ** 2)) * sample
    # (the field at the sample centres: the delivered fraction is its integral over the samples' apertures, to within the
    # midpoint rule's error over a sample)
    assert delivered == pytest.approx(result.scalars["delivered_relative_power"], rel=1e-5)


def blazed_orders(fine: np.ndarray | None, period: int, oversampling: int) -> dict[int, float]:
    """The order table of an 8-pixel blaze across a 256 x 96 LCOS of 2 um pixels (fill factor 1) lit at normal incidence by a
    beam 50 x 15 pixels in radius, the pattern's own per-pixel field or the sub-pixel field ``fine``."""
    model = ModulatorModelV1.model_validate({"mechanism": "LCOS_PHASE", "pixel_count": [256, 96], "pitch_mm": ["0.002", "0.002"],
                                             "fill_factor": "1", "status": "DECLARED", "modulated_polarization_angle_deg": "0"})
    beam = IncidentBeam(position_mm=(0.0, 0.0), direction=(0.0, 0.0, -1.0), radius_mm=(0.1, 0.03), axis_x=(1.0, 0.0, 0.0),
                        wavelength_nm=500.0, jones=(1.0 + 0.0j, 0.0j))
    shown = np.tile(math.tau * (np.arange(256) % period) / period, (96, 1))
    fields = () if fine is None else stated(np.tile(fine, (96 * oversampling, 1)), (oversampling, oversampling))
    result = modulator_field(model, shown, "PHASE_RAD", [beam], {"output": {"kind": "ORDERS", "period_px": [period, 1], "max_order": [3, 0]}},
                             subpixel_fields=fields)
    return {row["p"]: row["relative_power"] for row in result.scalars["orders"]}


def fourier_efficiencies(period_samples: np.ndarray, wavelength_over_period: float) -> dict[int, float]:
    """The share of each propagating order of an infinite grating whose period holds ``N`` equal samples of the field
    ``period_samples`` (piecewise constant across each): ``|c_m|^2 = |(1 / N) sum_n t_n exp(-2 pi i m (n + 1/2) / N)|^2
    sinc^2(m / N)``, weighted by the obliquity ``gamma_m`` and taken over the propagating orders (the scalar model's
    normalization): written out independently of the engine."""
    n = period_samples.size
    orders = np.arange(-60, 61)
    series = np.array([np.sum(period_samples * np.exp(-2j * np.pi * m * (np.arange(n) + 0.5) / n)) / n for m in orders])
    power = np.abs(series) ** 2 * np.sinc(orders / n) ** 2
    sine = orders * wavelength_over_period
    propagating = sine * sine < 1.0
    weighted = np.where(propagating, np.sqrt(np.maximum(1.0 - sine * sine, 0.0)) * power, 0.0)
    return dict(zip(orders.tolist(), (weighted / np.sum(weighted)).tolist()))


def test_a_smoothed_phase_step_lowers_a_blazed_gratings_first_order_as_its_fourier_series_predicts():
    """An 8-pixel blaze at four samples per pixel: the phase of the ideal staircase, smoothed by a Gaussian of 0.8 um (1.6
    samples; inter-pixel fringing) across its 2 pi flyback, loses about a fifth of the first order to the others and puts
    light in the zero order. The analysis's orders equal the samples' Fourier series within 5e-6 (the beam is 25 periods
    across, 15 pixels along the grooves), and the ideal staircase keeps its sinc^2(1/8) = 0.9496 (renormalized over the propagating orders: 0.9604)."""
    period, s = 8, 4
    staircase = np.repeat(math.tau * np.arange(period) / period, s)
    offsets = np.arange(-12, 13)
    kernel_weights = np.exp(-0.5 * (offsets / 1.6) ** 2)
    kernel_weights /= kernel_weights.sum()
    smoothed = sum(w * np.roll(np.tile(staircase, 2), -int(o))[:period * s] for o, w in zip(offsets, kernel_weights))
    lam_over_period = 0.0005 / (period * 0.002)
    ideal_series = fourier_efficiencies(np.exp(1j * staircase), lam_over_period)
    smooth_series = fourier_efficiencies(np.exp(1j * smoothed), lam_over_period)
    ideal = blazed_orders(np.tile(np.exp(1j * staircase), 256 // period), period, s)
    smooth = blazed_orders(np.tile(np.exp(1j * smoothed), 256 // period), period, s)
    for p in range(-3, 4):
        assert ideal[p] == pytest.approx(ideal_series[p], abs=5e-6)
        assert smooth[p] == pytest.approx(smooth_series[p], abs=5e-6)
    assert ideal[1] == pytest.approx(0.9604, abs=1e-4) and ideal[0] < 1e-6
    assert smooth[1] < ideal[1] - 0.15 and smooth[0] > 0.02
    # the per-pixel model holds the incident beam constant across each pixel: within 5e-4 of the same staircase
    assert blazed_orders(None, period, s)[1] == pytest.approx(ideal[1], abs=5e-4)


@pytest.mark.parametrize("values, message", [
    (np.ones((48, 64)), "its shape is [48, 64]"),
    (np.full((96, 128), 1.0 + 1e-6), "not passive"),
    (np.where(np.arange(96 * 128).reshape(96, 128) == 3, np.inf, 1.0), "not all finite"),
])
def test_the_analysis_refuses_a_malformed_field(values, message):
    with pytest.raises(ModulatorFieldError, match=message.replace("[", r"\[").replace("]", r"\]")) as refused:
        modulator_field(small("LCOS_PHASE"), 0.0, "PHASE_RAD", [oblique()], DEVICE_PLANE, subpixel_fields=stated(values, (2, 2)))
    assert refused.value.code == "MODULATOR_FIELD_PATTERN_INVALID"
    with pytest.raises(ModulatorFieldError, match="whole matrix"):
        modulator_field(device(**MATRIX), 1, "LEVELS", [oblique()], DEVICE_PLANE, subpixel_fields=stated(np.ones((96, 128)), (2, 2)))


def test_a_field_at_another_wavelength_leaves_the_per_pixel_model():
    base = modulator_field(small("LCOS_PHASE"), 0.5, "PHASE_RAD", [oblique()], DEVICE_PLANE)
    other = modulator_field(small("LCOS_PHASE"), 0.5, "PHASE_RAD", [oblique()], DEVICE_PLANE,
                            subpixel_fields=stated(np.ones((96, 128)), (2, 2), wavelength_nm=633.0))
    assert "subpixel_field" not in other.scalars
    np.testing.assert_array_equal(other.arrays["field_a"], base.arrays["field_a"])


# ------------------------------------------------------------------------------------------------ ray trace


def test_the_trace_bounds_a_device_whose_pattern_states_a_field_finer_than_one_pixel():
    """A uniform phase with a sub-pixel field, light all along the modulated axis (the source is polarized along Y, the
    modulated axis at 90 deg): the trace takes the device as patterned.
    The modulated beam leaves along the ramp of each pixel's mean field (here none: it stays specular) bounded by ``0.9 x
    0.9555 x aa_max^2``; the a-a form's b row is the ideal one, so the orthogonal beam (no light in it) is known. The issue
    names the sub-pixel field."""
    s = (2, 2)
    fine = np.full((COUNT[1] * s[1], COUNT[0] * s[0]), 0.8 + 0.0j)
    fine[:, ::2] = 0.6j  # (each pixel's left samples: a quarter turn, lower)
    digest = hashlib.sha256(npy(fine)).hexdigest()
    finer = ModulatorSubpixelField(wavelength_nm=532.0, oversampling=s, sha256=digest, data_kind="assumed")
    surface = face(lcos(pattern=ModulatorPattern(content="phase_rad", uniform_value=0.0, subpixel_fields=(finer,)), modulated_polarization_angle_deg=90.0))
    result = mirror_run(surface, {digest: fine})
    bounded = {i.numerical_context["beam"]: i.numerical_context for i in result.issues
               if i.code == "OUT_OF_MODEL_SCOPE" and i.numerical_context.get("cause") == MODULATOR_POWER_BOUNDED}
    modulated = bounded["MODULATED"]
    assert modulated["subpixel_field"] == MODULATOR_SUBPIXEL_FIELD and modulated["reason"] == MODULATOR_DIFFRACTION_IN_ANALYSIS
    assert modulated["power_upper_bound_W"] == pytest.approx(0.9 * 0.9555 * 0.8 ** 2, rel=1e-9)
    (line,) = result.power_budget.lines
    assert line.conserved
    arrivals = result.observations[0].arrivals
    assert all(a.uv_mm == pytest.approx((0.0, 0.0), abs=1e-9) for a in arrivals)
    # without the field the same uniform phase reflects one beam, bounded by the lattice alone and named so
    plain = mirror_run(face(lcos(modulated_polarization_angle_deg=90.0)))
    assert not any(i.numerical_context.get("subpixel_field") for i in plain.issues)


def test_the_trace_steers_by_the_ramp_of_the_pixels_mean_fields():
    """A blaze stated only by its sub-pixel field (a uniform phase pattern): the modulated beam takes the field's own ramp,
    one turn per four pixels along +X, so it leaves toward +X at ``asin(lambda / (4 pitch))``."""
    s = (2, 1)
    columns = np.arange(COUNT[0] * s[0])
    fine = np.tile(np.exp(1j * math.tau * columns / (4 * s[0])), (COUNT[1], 1))
    digest = hashlib.sha256(npy(fine)).hexdigest()
    finer = ModulatorSubpixelField(wavelength_nm=532.0, oversampling=s, sha256=digest, data_kind="assumed")
    surface = face(lcos(pattern=ModulatorPattern(content="phase_rad", uniform_value=0.0, subpixel_fields=(finer,)), modulated_polarization_angle_deg=90.0))
    result = mirror_run(surface, {digest: fine})
    (steered,) = [a for a in result.observations[0].arrivals if a.aoi_deg > 1e-6]
    assert steered.aoi_deg == pytest.approx(math.degrees(math.asin(532e-6 / (4 * 0.5))), rel=1e-6)
    assert steered.uv_mm[0] > 0.0


def test_a_trace_refuses_a_field_whose_array_it_was_not_given():
    finer = ModulatorSubpixelField(wavelength_nm=532.0, oversampling=(2, 2), sha256="c" * 64, data_kind="assumed")
    surface = face(lcos(pattern=ModulatorPattern(content="phase_rad", uniform_value=0.0, subpixel_fields=(finer,))))
    (issue,) = [i for i in mirror_run(surface, {}).issues if i.code == "INVALID_INPUT"]
    assert issue.numerical_context["reason"] == "MODULATOR_FIELD_NOT_SUPPLIED"
    assert issue.numerical_context["sha256"] == "c" * 64


# ------------------------------------------------------------------------------------------------ a run


def test_a_run_copies_the_field_beside_its_project_and_its_analysis_names_it(tmp_path):
    rng = np.random.default_rng(2)
    values = 0.95 * np.exp(1j * rng.normal(scale=0.3, size=(384, 512)))
    data = npy(values)
    (tmp_path / "field.npy").write_bytes(data)
    path = tmp_path / "project.json"
    path.write_text(json.dumps(small_scene([a_field(data)])), encoding="utf-8")
    out = tmp_path / "RUN"
    run = run_optical_project(path, output_dir=out)
    assert (out / "field.npy").read_bytes() == data and run.pattern_files == {"field.npy": data}
    assert verify_run_artifacts(out) == ()
    assert any(i.numerical_context.get("subpixel_field") == MODULATOR_SUBPIXEL_FIELD for i in run.result.issues)
    document = load_run(out, verify=True).modulator_field("M", {"output": {"kind": "ORDERS", "period_px": [8, 8], "max_order": 1}})
    settings = document.settings
    assert settings["subpixel_field"] == {"wavelength_nm": 532.0, "oversampling": [2, 2], "form": "AA",
                                          "sha256": hashlib.sha256(data).hexdigest(), "data_kind": "independently_computed"}
    assert "subpixel_field" in document.arrays["conventions"] and SUBPIXEL_ASSUMPTIONS[0] in document.models[0].assumptions
    (out / "field.npy").write_bytes(npy(values * 0.5))
    assert any("field.npy" in p for p in verify_run_artifacts(out))
