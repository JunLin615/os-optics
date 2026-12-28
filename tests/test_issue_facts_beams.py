"""Independent geometry, propagation and conversion checks for the beam notice vocabulary."""

from dataclasses import replace
import math

import numpy as np
import pytest

from os_optics import builders
from os_optics.config import NumericalConfig
from os_optics.contracts import ProjectSnapshot
from os_optics.errors import ErrorCode
from os_optics.errors.issue_facts import ISSUE_FACTS, issue_fact_keys
from os_optics.local import run_optical_project
from os_optics.optics.interference.two_beam import analyse_pair
from os_optics.validation.observations import beam_state, check_gaussian_aberration

from helpers import run
from local_helpers import plane
import test_birefringent_crystals as crystal
from test_gradient_index import grin_project
from test_interferometer_open_phase import _record
import test_second_harmonic as shg


CFG = NumericalConfig()


def _check(issues, code, **expected):
    assert set(issue_fact_keys(code)) == set(expected)
    matches = [issue.numerical_context for issue in issues if issue.code is code]
    assert matches
    for row in matches:
        assert expected.keys() <= row.keys()
    assert any(all(row[key] == value for key, value in expected.items()) for row in matches), matches


def test_beam_codes_have_an_explicit_registry_entry():
    codes = list(ErrorCode)
    group = codes[codes.index(ErrorCode.BULK_LOSS_NOT_ESTABLISHED):codes.index(ErrorCode.GRADIENT_INDEX_UNSUPPORTED) + 1]
    assert all(code in ISSUE_FACTS for code in group)
    assert [code for code in group if not ISSUE_FACTS[code]] == [ErrorCode.GAUSSIAN_INVALIDATED_UPSTREAM]


def test_point_pupil_and_medium_limits():
    source = builders.laser("point", wavelength_nm=633, point_pupil_sine=0.4)
    result = run(ProjectSnapshot(components=(source,)))
    _check(result.issues, ErrorCode.GAUSSIAN_POINT_PUPIL, point_pupil_sine=0.4)
    material, block = crystal.displacer((0, 1, 0))
    material = type(material).model_validate(material.model_dump(exclude={"absorption_coefficient_per_mm"}))
    result = run(crystal.project([material], [crystal.source(), block], crystal.out_plane()))
    _check(result.issues, ErrorCode.BULK_LOSS_NOT_ESTABLISHED, wavelength_nm=crystal.WAVELENGTH)
    inside = crystal.source(medium="calcite", position=(0, 0, 0))
    result = run(crystal.project([material], [inside, block], crystal.out_plane()))
    _check(result.issues, ErrorCode.BIREFRINGENT_MEDIUM_UNSUPPORTED, material="calcite")
    rod = grin_project(planes=[plane("mid", (1, 0, 0))])
    result = run_optical_project(rod, catalog=None).result
    _check(result.issues, ErrorCode.GRADIENT_INDEX_UNSUPPORTED, material="project:GRIN@G1")


def test_plane_spread_and_basis_drift():
    waist = 0.002
    beam = _record("A", 1, (0, 0), waist, 0, (), 0, 100)
    # At 45 degrees the axial footprint covers exactly one beam diameter.
    c = math.sqrt(0.5)
    tilted = replace(beam, plane_normal=np.array([c, 0, c]), plane_u=np.array([c, 0, -c]))
    _, issues = analyse_pair(tilted, replace(tilted, path_id="B"), CFG)
    _check(issues, ErrorCode.GAUSSIAN_PLANE_AXIAL_SPREAD, path_id="A", pair="A@0|B@0",
           axial_spread_mm=pytest.approx(2 * waist), rayleigh_range_mm=pytest.approx(math.pi * waist**2 / 0.000780))
    issues = []
    beam_state(replace(beam, e1=beam.e1 * 1.01), CFG, issues)
    _check(issues, ErrorCode.POLARIZATION_BASIS_DRIFT, path_id="A", deviation=pytest.approx(1.01**2 - 1))


def test_gaussian_ray_spread_in_a_known_waist_plane():
    # Two unit launch offsets give second moment 1/2 per axis. The geometric endpoints are 6 mm apart.
    beam = _record("A", 1, (0, 0), 1, 0, (), 0, 100)
    rays = replace(beam, pupil_points=np.array([[3., 0, 0], [-3., 0, 0]]), pupil_total=2,
                   pupil_launch=np.array([[1., 0], [-1., 0]]), pupil_directions=np.tile(beam.direction, (2, 1)))
    _, issues = check_gaussian_aberration([rays], CFG)
    _check(issues, ErrorCode.GAUSSIAN_ABERRATION_DOMINATED, path_id="A", ray_spread_ratio=pytest.approx(3 * math.sqrt(2)),
           ray_spread_limit=CFG.gaussian_max_ray_spread_ratio, beam_axis="x", at_waist=False, axial_distance_mm=0,
           geometric_rms_mm=3, gaussian_bound_rms_mm=pytest.approx(math.sqrt(0.5)))


def test_oblique_crystal_coating():
    angle = math.radians(10)
    direction = (math.cos(angle), math.sin(angle), 0)
    source = crystal.source(direction=direction, position=tuple(-30 * d for d in direction))
    material, block = crystal.displacer((1, 1, 0))
    front, back = block.surfaces
    coating = crystal.ConstantCoating(reflectance_s=.01, reflectance_p=.01, transmittance_s=.99, transmittance_p=.99)
    front = front.model_copy(update={"interaction": crystal.RefractInteraction(coating=coating)})
    result = run(crystal.project([material], [source, crystal.body("X", front, back)]))
    _check(result.issues, ErrorCode.BIREFRINGENT_INTERFACE_APPROXIMATE, aoi_deg=pytest.approx(10),
           warn_deg=CFG.birefringent_interface_warn_aoi_deg)


def test_crystal_diffraction_transverse_to_the_optic_axis():
    # The two principal curvature coefficients of the extraordinary wave surface here are 1/ne and ne/no².
    material, block = crystal.displacer((0, 1, 0), 10)
    result = run(crystal.project([material], [crystal.source(waist=.02), block], crystal.out_plane()))
    _check(result.issues, ErrorCode.GAUSSIAN_ANISOTROPIC_MEDIUM, path_id="L#0",
           reduced_path_error_mm=pytest.approx(5 * abs(1 / crystal.NE - crystal.NE / crystal.NO**2)),
           reduced_rayleigh_range_mm=pytest.approx(math.pi * .02**2 / .000633),
           birefringent_gaussian_rel_tol=CFG.birefringent_gaussian_rel_tol)


def test_conversion_and_harmonic_walkoff():
    result = run(shg.scene(shg.ppln(10, shg.matched_period()), 10, shg.laser(power=400, waist=.1)))
    _check(result.issues, ErrorCode.NONLINEAR_CONVERSION_OUT_OF_SCOPE, path_id="L#0", wavelength_nm=1064)
    theta, length = shg.bbo_theta(), 5
    result = run(shg.scene(shg.bbo_type_i(theta, length), length, shg.laser(polarization_deg=90)))
    # Type I at normal incidence. Only the harmonic walks off, with a waist smaller by sqrt(2).
    width = length * math.tan(shg.bbo_walkoff(theta, 532))
    _check(result.issues, ErrorCode.HARMONIC_BEAM_NOT_GAUSSIAN, path_id=shg.conversion(result).harmonic_path_id,
           walkoff_widening=pytest.approx((width / (.05 / math.sqrt(2)))**2 / 3),
           nonlinear_harmonic_gaussian_rel_tol=CFG.nonlinear_harmonic_gaussian_rel_tol)
