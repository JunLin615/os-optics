"""Common issue fields for apertures, detector acceptance, materials and coatings."""

import math

import numpy as np
import pytest

from os_optics import builders as B
from os_optics.config import NumericalConfig
from os_optics.contracts import ConstantCoating, ProjectSnapshot, SellmeierMaterial
from os_optics.errors import ErrorCode
from os_optics.errors.issue_facts import ISSUE_FACTS, issue_fact_keys
from os_optics.optics.materials import CoatingEvaluator, MaterialLibrary

from helpers import run
from test_central_obstruction import _project as annular_project

CFG = NumericalConfig()
X = (1.0, 0.0, 0.0)


def _check(issue, code, **expected):
    assert issue.code is code
    assert len(issue.message) <= 220
    assert set(issue_fact_keys(code)) == set(expected)
    for key, value in expected.items():
        assert issue.numerical_context[key] == value, key


def _at(code, *parts, normal=X, radius=10.0):
    laser = B.laser("L", wavelength_nm=633, waist_radius_mm=0.4, position=(0, 0, 20), direction=X)
    detector = B.observation_plane("D", position=(100, 0, 20), normal=normal, radius_mm=radius, acceptance_half_angle_deg=10.0)
    result = run(ProjectSnapshot(components=(laser, *parts), observations=(detector,)))
    return next(i for i in result.issues if i.code is code)


def test_chief_ray_outside_the_rim_uses_clipped():
    stop = B.aperture_stop("A", position=(50, 1.5, 20), axis=X, radius_mm=1.0)
    face = stop.surfaces[0].model_copy(update={"aperture_u_axis": X})
    issue = _at(ErrorCode.CLIPPED, stop.model_copy(update={"surfaces": (face,)}))
    assert issue.location == "surface:A/stop"
    # Local +y is world +z, so local +x is world +y.
    _check(issue, ErrorCode.CLIPPED, path_id="L#0", position_mm=pytest.approx([50, 0, 20]), aoi_deg=pytest.approx(0),
           surface_uv_mm=pytest.approx([-1.5, 0]), aperture_shape="circle", contact="aperture_rim", reference_promoted=False)
    assert ISSUE_FACTS[ErrorCode.BEAM_CENTER_OUTSIDE_APERTURE] == ()


def test_detector_facts_separate_spatial_and_angular_rejection():
    radius = 0.2
    width = math.hypot(0.4, 100 * 633e-6 / (math.pi * 0.4))
    issue = _at(ErrorCode.INCOMPLETE_ENVELOPE, radius=radius)
    assert issue.location == "observation:D"
    _check(issue, ErrorCode.INCOMPLETE_ENVELOPE, path_id="L#0", chief_ray_inside=True,
           capture_margin_mm=pytest.approx(radius - width),
           active_area_power_fraction=pytest.approx(-math.expm1(-2 * (radius / width)**2)))
    angle = math.radians(25)
    missed = _at(ErrorCode.MONITOR_MISSED, normal=(-math.cos(angle), -math.sin(angle), 0))
    _check(missed, ErrorCode.MONITOR_MISSED, path_id="L#0", aoi_deg=pytest.approx(25), acceptance_half_angle_deg=10, detected_power_W=0)


def test_annular_bound_does_not_claim_a_measured_capture_fraction():
    result = run(annular_project(0.5, out_radius=3, absorbing=True))
    issue = next(i for i in result.issues if i.code is ErrorCode.INCOMPLETE_ENVELOPE)
    _check(issue, ErrorCode.INCOMPLETE_ENVELOPE, path_id="SRC#0", chief_ray_inside=True, capture_margin_mm=None,
           active_area_power_fraction=None)
    # The entire outer tail of the original 1 mW Gaussian bounds the missing power.
    width = math.hypot(1, 30 * 633e-6 / math.pi)
    assert issue.numerical_context["annulus_power_beside_upper_W"] == pytest.approx(1e-3 * math.exp(-18 / width**2), rel=1e-6, abs=0)
    assert issue.numerical_context["capture_min_power_fraction"] == CFG.capture_min_power_fraction


def test_missing_material_names_the_request_and_available_media():
    window = B.window("W", position=(20, 0, 20), thickness_mm=2, clear_radius_mm=10, material="unknown")
    issue = _at(ErrorCode.UNKNOWN_MATERIAL, window)
    _check(issue, ErrorCode.UNKNOWN_MATERIAL, material_id="unknown", known=["N-BK7", "air", "fused_silica", "vacuum"])


def test_material_band_and_pole_have_distinct_facts():
    model = SellmeierMaterial(material_id="fixture:glass", valid_wavelength_nm=(400, 900),
                              b=(1.0, 0.0, 0.0), c_um2=(0.25, 1, 2))
    evaluator = MaterialLibrary((model,), CFG).evaluator(model.material_id)
    _, outside = evaluator.index(350)
    _check(outside, ErrorCode.MATERIAL_OUT_OF_RANGE, material="glass", wavelength_nm=350, valid_min_nm=400, valid_max_nm=900)
    _, pole = evaluator.index(500)
    _check(pole, ErrorCode.MATERIAL_INVALID, material_id=model.material_id, wavelength_nm=500, index_failure="SELLMEIER_POLE")
    assert pole.numerical_context["pole_um2"] == (500 / 1000)**2


def test_angular_and_spectral_coating_misses_report_the_band():
    data = ConstantCoating(reflectance_s=0.5, reflectance_p=0.5, transmittance_s=0.5, transmittance_p=0.5,
                           valid_wavelength_nm=(400, 500), max_aoi_deg=40)
    for wavelength, angle in ((450, 45), (550, 10)):
        issue = CoatingEvaluator(data, CFG).coefficients(wavelength, np.array([float(angle)]), location="surface:B").issue
        _check(issue, ErrorCode.COATING_OUT_OF_RANGE, wavelength_nm=wavelength, valid_wavelength_nm=[400, 500])
