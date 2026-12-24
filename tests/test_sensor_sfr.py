"""The spatial frequency response of a lens on a pixel array against quadrature and the closed-form diffraction limit."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import sequential_oracle as oracle
from os_optics._vendor.shared_contracts.optical_design.detector import DetectorModelV1
from os_optics.results import SequentialError
from os_optics.results import sensor_sfr as sfr
from os_optics.results.sensor_imaging import MTF_AXES, sensor_imaging, unavailable_quantities
from sensor_imaging_cases import ask, asymmetric

NM = 587.56


def _detector(pitch=0.004, fill=0.64):
    return {"pixel_pitch_mm": list(pitch) if isinstance(pitch, tuple) else [pitch, pitch], "fill_factor": fill}


def _perfect(*fields, stop_radius_mm=4.0, **options):
    options = {"samples": (65, 129), "frequencies": (25.0, 50.0, 100.0), "lines": ((NM, 1.0),), "relative_illumination": False,
               "interface_loss": False, "bulk_loss": False, **options}
    return sensor_imaging(oracle.perfect_conic(stop_radius_mm=stop_radius_mm)[0], ask(*(fields or ((0, 0),)), **options))


def _only(doc):
    return doc["positions"][0]["fields"][0]


@pytest.mark.parametrize("pitch", [(0.004, 0.004), (0.0032, 0.0055)])
@pytest.mark.parametrize("fill", [1.0, 0.49])
@pytest.mark.parametrize("angle", [0.0, 30.0, 90.0])
def test_the_pixel_term_is_the_transform_of_its_light_sensitive_area(pitch, fill, angle):
    detector, along = DetectorModelV1(**_detector(pitch, fill)), np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    x, w = np.polynomial.legendre.leggauss(60)
    for frequency in (10.0, 125.0, 400.0):
        integral = 1.0
        for e, p in zip(along, pitch, strict=True):
            integral *= float(w @ np.cos(2 * np.pi * frequency * e * x * p * math.sqrt(fill) / 2)) / 2
        assert sfr.pixel_mtf(detector, along, frequency) == pytest.approx(abs(integral), abs=1e-12)


def test_the_nyquist_frequency_follows_the_direction_on_the_pixel_grid():
    detector = DetectorModelV1(**_detector((0.004, 0.005)))
    assert sfr.nyquist(detector, np.array([1.0, 0.0])) == pytest.approx(125.0)
    assert sfr.nyquist(detector, np.array([0.0, -1.0])) == pytest.approx(100.0)
    square = DetectorModelV1(**_detector(0.004))
    assert sfr.nyquist(square, np.array([1.0, 1.0]) / math.sqrt(2)) == pytest.approx(125.0 * math.sqrt(2))
    # Along any direction two samples per period are left on the axis that limits it, and more on the other.
    for angle in np.radians(np.arange(1, 90, 7)):
        along = np.array([math.cos(angle), math.sin(angle)])
        assert (sfr.nyquist(detector, along) * along * (0.004, 0.005)).max() == pytest.approx(0.5)


def test_a_perfect_lens_gives_the_diffraction_limit_times_the_pixel():
    # Stopped down to f/20, where the lens meets the sine condition closely enough for the textbook limit of a uniform circle.
    doc = _perfect(stop_radius_mm=1.0, detector=_detector(0.01), frequencies=(10.0, 20.0, 40.0), samples=(129, 257))
    row, cutoff = _only(doc), 2 * 0.025 / (NM * 1e-6)

    def expected(f):
        s = f / cutoff
        return 2 / math.pi * (math.acos(s) - s * math.sqrt(1 - s * s)) * math.sin(math.pi * f * 0.008) / (math.pi * f * 0.008)

    for name in MTF_AXES:
        found = row["sfr"][name]
        assert found["nyquist_cyc_per_mm"] == pytest.approx(50.0)
        assert found["sfr_at_nyquist"]["value"] == pytest.approx(expected(50.0), abs=1e-3)
        assert found["sfr_at_nyquist"]["value"] == found["sfr_at_nyquist"]["optical_mtf"]["value"] * found["sfr_at_nyquist"]["pixel_mtf"]
        for point, optical in zip(found["curve"], row["mtf"], strict=True):
            f = point["frequency_cyc_per_mm"]
            assert point["sfr"]["value"] == pytest.approx(expected(f), abs=1e-3) and point["sfr"]["value"] < optical[name]["value"]
        half = found["sfr50_frequency"]
        assert half["between_cyc_per_mm"] == [20.0, 40.0] and half["value"] == pytest.approx(_root(expected), abs=0.5)
    assert doc["positions"][0]["extremes"]["sfr_at_nyquist"]["sagittal"]["field_id"] == "0/0"
    assert unavailable_quantities(doc) == [] and json.loads(json.dumps(doc, allow_nan=False)) == doc


def _root(function, low=1.0, high=80.0):
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if function(middle) > 0.5 else (low, middle)
    return low


def test_a_contrast_reversal_keeps_its_sign_in_the_transfer_and_reads_positive_in_the_response():
    doc = _perfect(detector=_detector(), shifts=(0.17,), frequencies=(10.0, 50.0), samples=(129, 257))
    row = _only(doc)
    transfer, response = row["mtf"][1]["sagittal"], row["sfr"]["sagittal"]["curve"][1]["sfr"]
    assert transfer["transfer"][0] < -0.05 and response["value"] > 0.05
    assert response["value"] == pytest.approx(abs(transfer["transfer"][0]) * row["sfr"]["sagittal"]["curve"][1]["pixel_mtf"], rel=1e-3)
    assert any("contrast reversal" in text for text in doc["model"]["sfr"]["assumptions"])


def test_a_response_above_one_half_is_not_given_a_frequency():
    doc = _perfect(detector=_detector(0.02, 0.25), frequencies=(10.0, 20.0))
    half = _only(doc)["sfr"]["meridional"]["sfr50_frequency"]
    assert (half["status"], half["reason"], half["between_cyc_per_mm"]) == ("UNAVAILABLE", sfr.ABOVE_HALF, [25.0, None])
    assert unavailable_quantities(doc) == []


def test_the_nyquist_transfer_obeys_the_requested_convergence():
    # 5 cycles/mm settles at once in this defocused image. The Nyquist frequency of the same field does not.
    options = dict(shifts=(0.17,), frequencies=(5.0,), samples=(33, 49), mtf=5e-3)
    plain, doc = _perfect(**options), _perfect(detector=_detector(), **options)
    assert unavailable_quantities(plain) == []
    limit = _only(doc)["sfr"]["sagittal"]
    assert limit["sfr_at_nyquist"]["status"] == "UNAVAILABLE" and unavailable_quantities(doc)
    assert limit["sfr50_frequency"]["status"] == "UNAVAILABLE" and limit["sfr50_frequency"]["reason"] == limit["sfr_at_nyquist"]["reason"]


def test_fields_of_a_tilted_lens_use_their_own_directions_and_leave_the_mtf_unchanged():
    fields, options = ((5, 0), (5, 45)), dict(samples=(33, 65), lines=((NM, 1.0),), relative_illumination=False)
    plain, doc = sensor_imaging(asymmetric(), ask(*fields, **options)), sensor_imaging(asymmetric(), ask(*fields, detector=_detector(), **options))
    assert "detector" not in plain["sensor_request"] and "sfr" not in _only(plain) and "sfr" not in plain["model"]
    along, diagonal = doc["positions"][0]["fields"]
    assert along["sfr"]["meridional"]["nyquist_cyc_per_mm"] == pytest.approx(125.0)
    assert diagonal["sfr"]["meridional"]["nyquist_cyc_per_mm"] == pytest.approx(125.0 * math.sqrt(2))
    for before, after in zip(plain["positions"][0]["fields"], doc["positions"][0]["fields"], strict=True):
        assert before["mtf"] == after["mtf"]


def test_fixed_densities_give_readings_of_the_response():
    doc = _perfect(detector=_detector(), samples=(65,), mtf=None, illumination=None)
    at = _only(doc)["sfr"]["meridional"]["sfr_at_nyquist"]
    assert at["reason"] == "CONVERGENCE_NOT_CHECKED" and unavailable_quantities(doc) == []
    assert at["numerical"]["values"] == [at["pixel_mtf"] * at["optical_mtf"]["numerical"]["values"][0]]


@pytest.mark.parametrize("change", [{"detector": {"pixel_pitch_mm": [0.004, 0.004]}}, {"detector": {"fill_factor": 1.0}}, {"detector": _detector(), "mtf": False}])
def test_an_incomplete_detector_is_refused(change):
    request = {**ask((0, 0)), **change}
    with pytest.raises(SequentialError, match="detector needs") as caught:
        sensor_imaging(asymmetric(), request)
    assert caught.value.code == "SENSOR_IMAGING_INVALID"
