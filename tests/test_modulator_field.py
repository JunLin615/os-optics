"""The ``MODULATOR_FIELD`` kernel's contract and bookkeeping (``os_optics.results.modulator_field``): the request contract and
its schema, the three device forms giving the same result, the propagating normalization against a brute-force sum over the
whole hemisphere, the device-plane field, several beams, the paraxial domain of the Fourier lens and the refusals. The
physics against independent references is ``test_modulator_field_reference.py``."""

from __future__ import annotations

import hashlib
import io
import json
import math

import numpy as np
import pytest

from os_optics._vendor.shared_contracts.design_catalog.modulator import ModulatorModelV1
from os_optics.contracts.modulator_field import ModulatorFieldRequestV1
from os_optics.contracts.optics import ModulatorInteraction
from os_optics.local import json_api
from os_optics.optics.modulator import SubpixelFieldG
from os_optics.results.modulator_field import (
    CollectionPlane,
    IncidentBeam,
    ModulatorFieldError,
    device_of,
    modulator_field,
)
from os_optics.scene.model import ApertureG, ModulatorG, ModulatorPatternG

RNG_SEED = 574


def small(mechanism: str, fill: str = "1", **extra: str) -> ModulatorModelV1:
    document = {"mechanism": mechanism, "pixel_count": [64, 48], "pitch_mm": ["0.002", "0.0025"], "fill_factor": fill, "status": "DECLARED", **extra}
    if mechanism == "LCOS_PHASE":
        document.setdefault("modulated_polarization_angle_deg", "30")
    else:
        document.update(on_tilt_deg="12", off_tilt_deg="-12", tilt_axis_angle_deg="45")
    return ModulatorModelV1.model_validate(document)


def wide_lcos() -> tuple[ModulatorModelV1, IncidentBeam]:
    """A 1024 x 1024 LCOS of 8 um pixels under a normal beam 150 pitches in radius: about 900 x 900 pixels in the region."""
    model = ModulatorModelV1.model_validate({"mechanism": "LCOS_PHASE", "pixel_count": [1024, 1024], "pitch_mm": ["0.008", "0.008"], "fill_factor": "0.5",
                                             "modulated_polarization_angle_deg": "0", "status": "DECLARED"})
    beam = IncidentBeam(position_mm=(0.0, 0.0), direction=(0.0, 0.0, -1.0), radius_mm=(1.2, 1.2), axis_x=(1.0, 0.0, 0.0), wavelength_nm=532.0,
                        jones=(1.0 + 0.0j, 0.0j), power_w=1e-3)
    return model, beam


def oblique(angle_deg: float = 20.0, **extra) -> IncidentBeam:
    s, c = math.sin(math.radians(angle_deg)), math.cos(math.radians(angle_deg))
    d = np.array([-s / math.sqrt(2), s / math.sqrt(2), -c])
    across = np.cross(d, [0.0, 0.0, 1.0])
    values = {"position_mm": (0.0, 0.0), "direction": tuple(d), "radius_mm": (0.02, 0.025), "axis_x": tuple(across / np.linalg.norm(across)),
              "wavelength_nm": 500.0, "jones": (1.0 + 0.0j, 0.3j)}
    values.update(extra)
    return IncidentBeam(**values)


HEMISPHERE = {"output": {"kind": "DIRECTIONS", "half_extent_sine": 2.0, "samples": 2049}}


def test_the_request_contract_and_its_schema():
    request = ModulatorFieldRequestV1.model_validate({"output": {"kind": "FOURIER_LENS", "focal_length_mm": 100, "half_extent_mm": [0.2, 0.1]}})
    assert request.roi_beam_radii == 3.0 and request.output.samples == 201 and request.wavelength_nm is None
    for bad in ({"output": {"kind": "ORDERS", "period_px": [0, 1], "max_order": 2}},
                {"output": {"kind": "FOURIER_LENS", "focal_length_mm": 100, "half_extent_mm": 0.2, "samples": 2}},
                {"output": {"kind": "DIRECTIONS", "half_extent_sine": 0.1}, "roi_beam_radii": 1.0},
                {"output": {"kind": "DEVICE_PLANE"}, "extra": 1}):
        with pytest.raises(ModulatorFieldError) as refused:
            modulator_field(small("LCOS_PHASE"), 0.0, "PHASE_RAD", [oblique()], bad)
        assert refused.value.code == "MODULATOR_FIELD_INVALID"
    schema = json_api.json_schema("modulator-field-request")
    assert schema["ok"] is True and schema["schema"]["title"] == "ModulatorFieldRequestV1"
    assert "modulator-field-request" in json_api.capabilities()["schema_kinds"]


@pytest.mark.parametrize("mechanism, content, fill", [("LCOS_PHASE", "PHASE_RAD", "1"), ("LCOS_PHASE", "PHASE_RAD", "0.7"),
                                                      ("DMD_BINARY_TILT", "BINARY", "1"), ("DMD_BINARY_TILT", "BINARY", "0.7")])
def test_the_propagating_total_is_the_delivered_fraction(mechanism, content, fill):
    """A brute-force sum of the density over the whole hemisphere (bins finer than lambda / the region) against the
    normalization's lattice-period integral: the relative power over every propagating direction is the delivered fraction."""
    rng = np.random.default_rng(RNG_SEED)
    pattern = rng.uniform(0.0, 2 * np.pi, (48, 64)) if content == "PHASE_RAD" else rng.integers(0, 2, (48, 64))
    result = modulator_field(small(mechanism, fill), pattern, content, [oblique()], HEMISPHERE)
    delivered = result.scalars["delivered_relative_power"]
    assert delivered == pytest.approx(float(fill), rel=1e-12)  # unit amplitude: every active aperture delivers
    assert result.scalars["grid_relative_power"] == pytest.approx(delivered, rel=2e-4)
    assert all(kappa >= 1.0 for kappa in result.scalars["beams"][0]["propagating_renormalization"].values())
    json.dumps(result.scalars, allow_nan=False)  # the scalars are JSON-ready


def test_the_three_device_forms_give_the_same_field():
    model = small("DMD_BINARY_TILT", "0.8", mirror_reflectance="0.9")
    interaction = ModulatorInteraction(mechanism="dmd_binary_tilt", pixel_count=(64, 48), pitch_mm=(0.002, 0.0025), fill_factor=0.8,
                                       pattern={"content": "binary", "uniform_value": 1.0}, on_tilt_deg=12.0, off_tilt_deg=-12.0,
                                       tilt_axis_angle_deg=45.0, mirror_reflectance=0.9)
    lowered = ModulatorG("dmd_binary_tilt", (64, 48), (0.002, 0.0025), 0.8, ModulatorPatternG("binary", 1.0), reflectance=0.9,
                         on_tilt_deg=12.0, off_tilt_deg=-12.0, tilt_axis_angle_deg=45.0)
    assert device_of(model) == device_of(interaction) == device_of(lowered)
    pattern = np.random.default_rng(RNG_SEED).integers(0, 2, (48, 64))
    request = {"output": {"kind": "DIRECTIONS", "half_extent_sine": 0.5, "samples": 101}}
    maps = [modulator_field(form, pattern, "BINARY", [oblique(power_w=1e-3)], request) for form in (model, interaction, lowered)]
    for other in maps[1:]:
        assert np.array_equal(other.arrays["relative_density"], maps[0].arrays["relative_density"])
        assert other.scalars["normalization"] == maps[0].scalars["normalization"]


def test_the_device_plane_field_keeps_the_original_pixel_indices_and_the_delivered_power():
    model = small("LCOS_PHASE", "0.81")
    pattern = np.random.default_rng(RNG_SEED).uniform(0.0, 2 * np.pi, (48, 64))
    beam = oblique(position_mm=(0.03, -0.02))
    result = modulator_field(model, pattern, "PHASE_RAD", [beam], {"output": {"kind": "DEVICE_PLANE"}})
    roi, arrays = result.scalars["roi"], result.arrays
    assert arrays["columns"][0] == roi["column0"] > 0 and arrays["rows"][0] == roi["row0"]
    assert np.array_equal(arrays["phase_rad"], pattern[roi["row0"]:roi["row0"] + roi["rows"], roi["column0"]:roi["column0"] + roi["columns"]])
    a_x, a_y = result.scalars["pixel_aperture_mm"]
    # field_x / field_y are the x and y components of a field transverse to the beam: z = -(d_x x + d_y y) / d_z completes it
    d = np.asarray(beam.direction)
    field_z = -(d[0] * arrays["field_x"][0] + d[1] * arrays["field_y"][0]) / d[2]
    delivered = float(np.sum(np.abs(arrays["field_x"][0]) ** 2 + np.abs(arrays["field_y"][0]) ** 2 + np.abs(field_z) ** 2)) * a_x * a_y
    # (the field at the pixel centres: its power sums to the delivered fraction, the field's integral over the apertures, to
    # within the midpoint rule's error over a pixel)
    assert delivered == pytest.approx(result.scalars["delivered_relative_power"], rel=1e-5)
    ab = float(np.sum(np.abs(arrays["field_a"][0]) ** 2 + np.abs(arrays["field_b"][0]) ** 2)) * a_x * a_y
    assert ab == pytest.approx(delivered, rel=1e-12)
    # the modulated axis at 30 deg: a_t its part across the beam, b_t = d x a_t; (x, y) are those of a a_t + b b_t
    axis = np.array([math.cos(math.radians(30.0)), math.sin(math.radians(30.0)), 0.0])
    a_t = axis - np.dot(axis, d) * d
    a_t /= np.linalg.norm(a_t)
    b_t = np.cross(d, a_t)
    assert np.allclose(arrays["field_x"][0], arrays["field_a"][0] * a_t[0] + arrays["field_b"][0] * b_t[0])
    assert np.allclose(arrays["field_y"][0], arrays["field_a"][0] * a_t[1] + arrays["field_b"][0] * b_t[1])


def test_an_unpolarized_beam_puts_half_its_power_in_each_lcos_component():
    result = modulator_field(small("LCOS_PHASE"), 0.0, "PHASE_RAD", [oblique(jones=None)], {"output": {"kind": "DEVICE_PLANE"}})
    fractions = result.scalars["beams"][0]["fractions"]
    assert fractions == {"modulated": pytest.approx(0.5), "orthogonal": pytest.approx(0.5)}
    assert "field_x" not in result.arrays and "field_a" in result.arrays


def test_two_beams_add_in_proportion_to_their_power_on_the_array():
    model = small("LCOS_PHASE")
    request = {"output": {"kind": "DIRECTIONS", "half_extent_sine": 0.4, "samples": 81}}
    one = oblique(power_w=1e-3, label="one")
    two = oblique(position_mm=(0.02, 0.0), power_w=3e-3, label="two")
    both = modulator_field(model, 0.5, "PHASE_RAD", [one, two], request)
    weights = [b["weight"] for b in both.scalars["beams"]]
    assert weights[0] + weights[1] == pytest.approx(1.0) and weights[1] / weights[0] == pytest.approx(
        3.0 * both.scalars["beams"][1]["power_on_array_fraction"] / both.scalars["beams"][0]["power_on_array_fraction"])
    assert both.scalars["reference_beam"] == 1 and both.scalars["normalization"]["beam_weights"] == "STATED"
    with pytest.raises(ModulatorFieldError) as refused:
        modulator_field(model, 0.5, "PHASE_RAD", [oblique(), two], request)
    assert refused.value.code == "MODULATOR_FIELD_BEAM_POWER_UNKNOWN"


def test_the_fourier_lens_states_its_paraxial_domain():
    model = small("LCOS_PHASE")
    inside = modulator_field(model, 0.0, "PHASE_RAD", [oblique()], {"output": {"kind": "FOURIER_LENS", "focal_length_mm": 10, "half_extent_mm": 0.5}})
    outside = modulator_field(model, 0.0, "PHASE_RAD", [oblique()], {"output": {"kind": "FOURIER_LENS", "focal_length_mm": 10, "half_extent_mm": 3.0}})
    assert inside.scalars["validity"]["in_domain"] is True and inside.scalars["validity"]["reason"] is None
    assert outside.scalars["validity"]["in_domain"] is False and outside.scalars["validity"]["reason"] == "NA_ABOVE_SCALAR_LIMIT"


def test_a_beam_from_its_complex_beam_parameter():
    lam = 500e-6
    beam = IncidentBeam.from_q(position_mm=(0.0, 0.0), direction=(0.0, 0.0, -1.0), axis_x=(1.0, 0.0, 0.0), q_mm=(complex(50.0, 100.0), complex(0.0, 100.0)),
                               wavelength_nm=500.0)
    assert beam.radius_mm[1] == pytest.approx(math.sqrt(lam * 100.0 / math.pi))
    assert beam.curvature_radius_mm[0] == pytest.approx(50.0 + 100.0 * 100.0 / 50.0) and beam.curvature_radius_mm[1] is None


@pytest.mark.parametrize("call, code", [
    (lambda: modulator_field(small("LCOS_PHASE"), 0.0, "BINARY", [oblique()], HEMISPHERE), "MODULATOR_FIELD_PATTERN_CONTENT_UNSUPPORTED"),
    (lambda: modulator_field(small("LCOS_PHASE"), np.zeros((64, 48)), "PHASE_RAD", [oblique()], HEMISPHERE), "MODULATOR_FIELD_PATTERN_INVALID"),
    (lambda: modulator_field(small("DMD_BINARY_TILT"), np.full((48, 64), 2), "BINARY", [oblique()], HEMISPHERE), "MODULATOR_FIELD_PATTERN_INVALID"),
    (lambda: modulator_field(small("LCOS_PHASE"), 3, "LEVELS", [oblique()], HEMISPHERE), "MODULATOR_FIELD_RESPONSE_MISSING"),
    (lambda: modulator_field(small("LCOS_PHASE"), 0.0, "PHASE_RAD", [], HEMISPHERE), "MODULATOR_FIELD_NO_BEAMS"),
    (lambda: modulator_field(small("LCOS_PHASE"), 0.0, "PHASE_RAD", [oblique(), oblique(wavelength_nm=600.0)], HEMISPHERE), "MODULATOR_FIELD_WAVELENGTH_REQUIRED"),
    (lambda: modulator_field(small("LCOS_PHASE"), 0.0, "PHASE_RAD", [oblique(position_mm=(5.0, 0.0))], HEMISPHERE), "MODULATOR_FIELD_NO_LIGHT_ON_ARRAY"),
    (lambda: modulator_field(small("LCOS_PHASE"), 0.0, "PHASE_RAD", [oblique(direction=(0.0, 0.0, 1.0))], HEMISPHERE), "MODULATOR_FIELD_BEAM_INVALID"),
    (lambda: modulator_field(*wide_lcos()[:1], 0.0, "PHASE_RAD", wide_lcos()[1:], {"output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": 64}}),
     "MODULATOR_FIELD_GRID_TOO_LARGE"),
    (lambda: modulator_field(small("LCOS_PHASE"), 0.0, "PHASE_RAD", [oblique()], {"output": {"kind": "COLLECTION", "observation_id": "screen"}}),
     "MODULATOR_FIELD_COLLECTION_REQUIRED"),
    (lambda: modulator_field(small("LCOS_PHASE"), 0.0, "PHASE_RAD", [oblique()], {"output": {"kind": "COLLECTION", "observation_id": "screen"}},
                             collection=CollectionPlane((0.0, 0.0, -10.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), ApertureG(shape="circle", p1=1.0))),
     "MODULATOR_FIELD_COLLECTION_INVALID"),
])
def test_refusals_carry_their_code(call, code):
    with pytest.raises(ModulatorFieldError) as refused:
        call()
    assert refused.value.code == code


def test_the_documented_far_field_distance_is_where_the_collection_bound_reaches_its_limit():
    """``COLLECTION_FAR_FIELD_RAYLEIGH_RANGES``: for a beam whose waist lies on the device at normal incidence the projected
    and propagated squared radii differ by ``1 + 1 / K^2`` on both axes, and the bound (two axes) reaches the limit at K."""
    from os_optics.results.modulator_field import (
        COLLECTION_FAR_FIELD_MAX_ERROR,
        COLLECTION_FAR_FIELD_RAYLEIGH_RANGES,
        _gaussian_spread_error,
    )

    k = COLLECTION_FAR_FIELD_RAYLEIGH_RANGES
    assert 2 * _gaussian_spread_error(1 + 1 / (k * k)) == pytest.approx(COLLECTION_FAR_FIELD_MAX_ERROR, rel=2e-3)
    assert _gaussian_spread_error(1.0) == 0.0 and _gaussian_spread_error(2.0) == pytest.approx(_gaussian_spread_error(0.5), rel=1e-12)


def order_table(result) -> list[tuple]:
    scalars = result.scalars
    rows = [(o["p"], o["q"], o["relative_power"], o.get("relative_power_bounds")) for o in scalars["orders"]]
    return rows + [("table", None, scalars["table_relative_power"], scalars.get("table_relative_power_bounds"))]


def subpixel_field(values: np.ndarray) -> tuple[SubpixelFieldG, ...]:
    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=False)
    return (SubpixelFieldG(500.0, (2, 2), hashlib.sha256(buffer.getvalue()).hexdigest(), "assumed", values=values),)


def coupled_lcos() -> ModulatorModelV1:
    table = {"kind": "TABLE", "wavelength_nm": "500", "phase_rad": ["0", "3.14159", "1.0", "2.0"], "data_kind": "ASSUMED",
             "amplitude": ["0.6"] * 4, "orthogonal_amplitude": ["0.5"] * 4, "coupling_ab_amplitude": ["0.5"] * 4,
             "coupling_ab_phase_rad": ["0", "0", "0", "3.14159"], "coupling_ba_amplitude": ["0.2"] * 4, "coupling_ba_phase_rad": ["0", "1", "2", "3"]}
    return ModulatorModelV1.model_validate({"mechanism": "LCOS_PHASE", "pixel_count": [64, 48], "pitch_mm": ["0.001", "0.001"], "fill_factor": "1",
                                            "status": "DECLARED", "modulated_polarization_angle_deg": "0", "phase_responses": [table]})


def normal(pitch_mm: float, **extra) -> IncidentBeam:
    values = {"position_mm": (0.0, 0.0), "direction": (0.0, 0.0, -1.0), "radius_mm": (12.0 * pitch_mm,) * 2, "axis_x": (1.0, 0.0, 0.0),
              "wavelength_nm": 500.0, "jones": (1.0 + 0.0j, 0.0j)}
    values.update(extra)
    return IncidentBeam(**values)


_TABLE_RNG = np.random.default_rng(RNG_SEED)
_PHASES = _TABLE_RNG.uniform(0.0, math.tau, (48, 64))
_MIRRORS = (_TABLE_RNG.random((48, 64)) < 0.5).astype(np.int8)
_LEVELS = np.minimum((np.arange(64)[None, :] % 2) * np.ones((48, 1), int) + 2 * (_TABLE_RNG.random((48, 64)) < 0.3), 3)
_SAMPLES = 0.9 * np.exp(1j * _TABLE_RNG.uniform(0.0, math.tau, (96, 128)))
_MATRICES = np.array([[0.6, 0.4], [0.2, 0.5]])[None, None] * np.exp(1j * _TABLE_RNG.uniform(0.0, math.tau, (96, 128, 2, 2)))
TABLE_CASES = {
    "two LCOS beams": lambda request: modulator_field(small("LCOS_PHASE", fill="0.8"), _PHASES, "PHASE_RAD",
                                                      [oblique(power_w=1e-3, label="a"), oblique(10.0, position_mm=(0.01, 0.0), power_w=2e-3, label="b")], request),
    "micromirrors": lambda request: modulator_field(small("DMD_BINARY_TILT", fill="0.9"), _MIRRORS, "BINARY", [oblique()], request),
    "unknown polarization": lambda request: modulator_field(small("LCOS_PHASE", fill="0.8"), _PHASES, "PHASE_RAD", [oblique(polarization_known=False)], request),
    "coupling matrix, unknown polarization": lambda request: modulator_field(coupled_lcos(), _LEVELS, "LEVELS", [normal(0.001, polarization_known=False)], request),
    "sub-pixel field": lambda request: modulator_field(small("LCOS_PHASE", fill="0.8"), 0.0, "PHASE_RAD", [oblique()], request,
                                                       subpixel_fields=subpixel_field(_SAMPLES)),
}


@pytest.mark.parametrize("period, max_order", [((1, 1), (2, 1)), ((3, 2), (4, 3))])
@pytest.mark.parametrize("case", sorted(TABLE_CASES))
def test_an_order_table_taken_one_lattice_period_at_a_time_is_the_table_taken_at_once(case, period, max_order):
    """A table of more bins than one evaluation holds is taken one lattice period at a time, each beam's array factors on the
    first period only and in strips of rows (``_order_cells``): its orders, their bounds over the polarizations and its total are
    those of the table taken at once, to rounding. One evaluation of 997 bins splits the cells across strips; a period of 3 x 2
    pixels leaves a part of a period at the table's edge."""
    request = {"output": {"kind": "ORDERS", "period_px": list(period), "max_order": list(max_order)}}
    at_once = order_table(TABLE_CASES[case](request))
    request["work_limits"] = {"grid_points": 997}
    by_period = order_table(TABLE_CASES[case](request))
    scale = max(row[2] for row in at_once)
    assert [row[:2] for row in by_period] == [row[:2] for row in at_once]
    for got, expected in zip(by_period, at_once):
        assert abs(got[2] - expected[2]) <= 1e-13 * scale, (got, expected)
        assert (got[3] is None) == (expected[3] is None)
        if expected[3] is not None:
            assert all(abs(a - b) <= 1e-13 * scale for a, b in zip(got[3], expected[3])), (got, expected)


def test_coupled_sub_pixel_matrices_taken_one_lattice_period_at_a_time_hold_their_bounds():
    """A field stated as whole matrices per sample, lit with an unknown polarization: by lattice periods as at once."""
    model = ModulatorModelV1.model_validate({"mechanism": "LCOS_PHASE", "pixel_count": [64, 48], "pitch_mm": ["0.001", "0.001"], "fill_factor": "1",
                                             "status": "DECLARED", "modulated_polarization_angle_deg": "0"})
    request = {"output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": [2, 1]}}

    def table() -> list[tuple]:
        return order_table(modulator_field(model, 0.0, "PHASE_RAD", [normal(0.001, polarization_known=False)], request,
                                           subpixel_fields=subpixel_field(_MATRICES)))

    at_once = table()
    request["work_limits"] = {"grid_points": 997}
    by_period = table()
    scale = max(row[2] for row in at_once)
    for got, expected in zip(by_period, at_once, strict=True):
        assert abs(got[2] - expected[2]) <= 1e-13 * scale and all(abs(a - b) <= 1e-13 * scale for a, b in zip(got[3], expected[3]))


def test_modulator_work_limits_on_requested_and_computed_grids():
    device = small("LCOS_PHASE")
    output = {"kind": "DIRECTIONS", "half_extent_sine": 0.02, "samples": [2050, 3]}
    with pytest.raises(ModulatorFieldError, match="work_limits.samples"):
        modulator_field(device, 0.0, "PHASE_RAD", [oblique()], {"output": output})
    result = modulator_field(device, 0.0, "PHASE_RAD", [oblique()], {"output": output, "work_limits": {"samples": 2050}})
    assert result.arrays["relative_density"].nbytes == 8 * 2050 * 3
    with pytest.raises(ModulatorFieldError, match="work_limits.order_table_points"):
        modulator_field(device, 0.0, "PHASE_RAD", [oblique()], {"output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": 0},
                                                                "work_limits": {"order_table_points": 65535}})
