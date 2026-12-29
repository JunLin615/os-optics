"""Two static Engine calls provide a reference independent of the temporal reduction."""

from types import SimpleNamespace

import numpy as np
import pytest

from os_optics._vendor.shared_contracts.design_catalog.modulator import ModulatorModelV1
from os_optics.results.modulator_field import IncidentBeam, modulator_field
from os_optics.results.modulator_subframes import mean_focal_irradiance

DEVICE = dict(mechanism="LCOS_PHASE", pixel_count=[2, 2], pitch_mm=["0.008", "0.008"], fill_factor="1",
              modulated_polarization_angle_deg="0", status="DECLARED")
MODEL = ModulatorModelV1.model_validate(DEVICE)
BEAMS = [IncidentBeam((0, 0), (0, 0, -1), (1, 1), (1, 0, 0), 633.0, jones=(1, 0))]
REQUEST = {"output": {"kind": "FOURIER_LENS", "focal_length_mm": 10, "half_extent_mm": 0.5, "samples": 3}}
MAP = "relative_irradiance_per_mm2"


def sample(time=0.0, weight=1.0, phase="0", wavelength="633", extra=()):
    table = dict(kind="TABLE", wavelength_nm=wavelength, phase_rad=["0", phase, *extra],
                 data_kind="INDEPENDENTLY_COMPUTED", source="synthetic")
    return SimpleNamespace(time_s=time, weight=weight, response=table)


def static(pattern, frame):
    model = ModulatorModelV1.model_validate(dict(DEVICE, phase_responses=[frame.response]))
    return modulator_field(model, pattern, "LEVELS", BEAMS, REQUEST).arrays[MAP]


def mean(pattern, frames, limit=2, request=REQUEST):
    return mean_focal_irradiance(MODEL, pattern, BEAMS, request, iter(frames), period_s=1, max_frames=limit)


def test_unequal_exposures_of_a_two_column_grating():
    pattern = np.array([[0, 1], [0, 1]])
    a, b = sample(0, 0.25), sample(0.5, 0.75, "3.141592654")
    first, second = static(pattern, a), static(pattern, b)
    assert second[1, 1] < 1e-12 * first[1, 1]
    result = mean(pattern, [a, b])
    np.testing.assert_allclose(result.arrays[MAP], first / 4 + 3 * second / 4, atol=0, rtol=1e-12)
    assert MODEL.phase_responses is None
    records = result.scalars["frames"]
    assert len({s["scalars"]["response_digest"] for s in records}) == 2
    assert all(s["scalars"]["validity"]["in_domain"] for s in records)


def test_piston_retains_power_even_when_coherent_fields_cancel():
    frames = [sample(0, 0.5), sample(0.5, 0.5, "3.141592654")]
    reference = static(1, frames[0])
    assert reference[1, 1] > 0
    np.testing.assert_allclose(mean(1, frames).arrays[MAP], reference, atol=0, rtol=1e-12)
    np.testing.assert_array_equal(mean(1, [sample()]).arrays[MAP], reference)
    np.testing.assert_array_equal(mean(1, [sample(weight=0), sample(0.5)]).arrays[MAP], reference)


@pytest.mark.parametrize("frames, message", [
    ([], "sum to one"), ([sample(weight=0.5)], "sum to one"), ([sample(weight=-1)], "nonnegative"),
    ([sample(weight=float("nan"))], "finite"), ([sample(time=1)], "increase"),
    ([sample(weight=0), sample(time=0)], "increase"),
    ([sample(weight=0), sample(0.5, wavelength="532")], "wavelength"),
    ([sample(weight=0), sample(0.5, extra=["0"])], "level count"),
    ([sample(weight=0), sample(0.2, 0), sample(0.4)], "max_frames"),
])
def test_refuse_ambiguous_or_unbounded_exposures(frames, message):
    with pytest.raises(ValueError, match=message):
        mean(1, frames)


def test_no_implicit_complex_field_average():
    with pytest.raises(ValueError, match="intensity"):
        mean(1, [sample()], request=dict(REQUEST, include_complex_field=True))
