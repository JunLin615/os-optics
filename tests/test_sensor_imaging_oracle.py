"""The sensor-imaging report against an oracle that shares no code with the Engine (``sequential_oracle.py``).

The lens is a cemented doublet, a stop and two aspheres with terms up to order 16. The aspheres are tilted and decentred together, so no
two of the four azimuths are alike. The oracle traces with its own root finder, integrates on its own nodes and forms the transfer
function from a fitted pupil; its second route, a plane-wave sum in the image, agreed with that one to 3e-6 on these fields.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from sensor_imaging_cases import ask
from sequential_oracle import WAVELENGTHS_NM, WEIGHTS, Oracle, asymmetric_objective, direction

from os_optics.results.sensor_imaging import sensor_imaging

FIELDS = ((0, 0), (12, 0), (12, 90), (12, 180), (12, 270))
SHIFTS = (0.0, 0.02, -0.02)
REFERENCE_NM = WAVELENGTHS_NM[1]
# Moduli at 50 cycles/mm (along the field's azimuth, across it), computed once by the oracle for each field in focus.
STORED = {"0/0": (0.8114812, 0.8141800), "12/0": (0.6948955, 0.5202065), "12/90": (0.4893747, 0.7140398),
          "12/180": (0.4350562, 0.7065310), "12/270": (0.6613781, 0.4942576)}
# Weighted projected irradiance at the reference chief point over the axial one, from the same oracle.
ILLUMINATION = {"0/0": 1.0, "12/0": 0.78313386, "12/90": 0.76657930, "12/180": 0.76219130, "12/270": 0.78145122}


@pytest.fixture(scope="module")
def case():
    request, index, extinction = asymmetric_objective(tilt_deg=(0.25, 0.1), decenter_mm=(0.05, -0.03))
    asked = ask(*FIELDS, samples=(65, 129), shifts=SHIFTS, lines=list(zip(WAVELENGTHS_NM, WEIGHTS, strict=True)))
    return Oracle(request, index, extinction), sensor_imaging(request, asked)


def _rows(report, position):
    return {row["field_id"]: row for row in report["positions"][position]["fields"]}


def test_chief_rays_and_the_focal_length_match(case):
    oracle, report = case
    for (angle, azimuth), row in zip(FIELDS, _rows(report, 0).values(), strict=True):
        assert row["chief_ray"]["value"] == pytest.approx(oracle.chief_ray(direction(angle, azimuth), REFERENCE_NM), abs=1e-9)
    ideal = _rows(report, 0)["12/0"]["distortion"]["measured_focal_length"]["ideal_mm"][0]
    assert ideal / math.tan(math.radians(12)) == pytest.approx(oracle.efl(REFERENCE_NM), rel=1e-7)


def test_relative_illumination_matches_at_every_azimuth(case):
    values = {name: row["relative_illumination"]["value"] for name, row in _rows(case[1], 0).items()}
    # Two sums of 129 x 129 cells each miss about 5e-4 at the pupil's rim (rms over 13 fields). The next test shows the error fall.
    assert values == pytest.approx(ILLUMINATION, abs=1.5e-3)
    assert values["12/0"] - values["12/180"] > 0.02


def test_relative_illumination_approaches_the_oracle_with_density(case):
    # The remaining error at 129 samples comes from the rim of the pupil and is not a bias: it falls with the density.
    oracle, _ = case
    asked = ask((0, 0), (12, 180), samples=(200, 400), lines=list(zip(WAVELENGTHS_NM, WEIGHTS, strict=True)))
    asked["mtf"] = False
    row = _rows(sensor_imaging(asymmetric_objective(tilt_deg=(0.25, 0.1), decenter_mm=(0.05, -0.03))[0], asked), 0)["12/180"]
    assert row["relative_illumination"]["value"] == pytest.approx(ILLUMINATION["12/180"], abs=1.5e-4)
    points = [oracle.chief_ray(direction(angle, 180), REFERENCE_NM) for angle in (0, 12)]
    axis, edge = (oracle.point_irradiance(point, REFERENCE_NM) for point in points)
    assert edge / axis == pytest.approx(ILLUMINATION["12/180"], abs=1e-3)  # one colour, computed here


def test_both_transfer_axes_match_at_every_azimuth(case):
    _, report = case
    for name, row in _rows(report, 0).items():
        curve = row["mtf"][0]
        assert (curve["meridional"]["value"], curve["sagittal"]["value"]) == pytest.approx(STORED[name], abs=1e-3)
        assert curve["meridional"]["numerical"]["converged"] and curve["sagittal"]["numerical"]["converged"]


@pytest.mark.parametrize("position", [0, 1, 2])
def test_the_complex_transfer_and_the_flux_match_through_focus(case, position):
    # One field at three sensor positions. The Engine reuses one trace for them; the oracle traces each again.
    oracle, report = case
    moved = oracle.shifted(SHIFTS[position]) if position else oracle
    row = _rows(report, position)["12/0"]
    ray = direction(12, 0)
    expected = moved.otf(ray, WAVELENGTHS_NM, WEIGHTS, 50 * np.eye(2), reference=moved.chief_ray(ray, REFERENCE_NM), route="pupil")
    for axis, value in zip(("meridional", "sagittal"), expected["transfer"], strict=True):
        found = complex(*row["mtf"][0][axis]["transfer"])
        assert abs(found - value) < 1e-3
