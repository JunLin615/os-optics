"""The common facts of grating and power notices against fixture inputs and independent calculations."""

import math

import pytest

from os_optics import builders as B
from os_optics.contracts import ProjectSnapshot
from os_optics.errors import ErrorCode
from os_optics.errors.issue_facts import ISSUE_FACTS, issue_fact_keys
from os_optics.local import run_optical_project

from helpers import run
import test_diffraction_grating as grating
from test_exposure_bounds import _folded_partial_mirror
from test_geometric_power_basis import _run, _two_stops
from test_rating_decisions import FIXTURE, _cw, _notice
from test_return_pairs import _lens
from test_surface_and_bulk_scatter import _two_rough_dumps, _with_origin_budget
from test_taken_on_the_way import _scene


def _check(issue, **expected):
    assert len(issue.message) <= 220 and issue.message.endswith(".")
    assert set(issue_fact_keys(issue.code)) == set(expected)
    assert {k: issue.numerical_context[k] for k in expected} == expected


def _one(result, code):
    (issue,) = [i for i in result.issues if i.code is code]
    return issue


def test_codes_that_only_qualify_result_fields_have_no_notice_facts():
    for code in (ErrorCode.POWER_RATING_MISSING, ErrorCode.POWER_RATING_CONDITIONS_MISMATCH,
                 ErrorCode.POWER_RATING_CONDITIONS_NOT_VERIFIED, ErrorCode.COHERENT_BEAMS_BOUNDED,
                 ErrorCode.FAINT_LIGHT_BOUNDED, ErrorCode.FAINT_LIGHT_RECIRCULATES, ErrorCode.UNTRACED_LIGHT_BOUNDED,
                 ErrorCode.POWER_INCOHERENT_SUM):
        assert ISSUE_FACTS[code] == ()


def test_grating_direction_and_power_are_separate_findings():
    density, wavelength = 1200, 650
    model = grating.grating(mode="TRANSMISSION", density=str(density), orders=(-2, -1, 0, 1, 2))
    element = grating.declared_component("G", "other_optical", "g", (0., 0., 0.), grating.ALONG_X)
    result = grating.run([grating.laser(wavelength, power_w=0.002), element], [], [model]).result
    _check(_one(result, ErrorCode.GRATING_RESPONSE_UNAVAILABLE), path_id="SRC#0", wavelength_nm=wavelength,
           incident_power_W=0.002, reason="NO_RESPONSE")
    # At normal incidence the absolute exit sine is |m| lambda / period.
    evanescent = [m for m in range(-2, 3) if abs(m) * wavelength * 1e-6 * density > 1]
    issues = [i for i in result.issues if i.code is ErrorCode.GRATING_ORDER_NONPROPAGATING]
    for issue, m in zip(issues, evanescent, strict=True):
        _check(issue, path_id="SRC#0", wavelength_nm=wavelength, order=m, incidence_deg=0.0)


def test_rating_ratios_use_the_stated_value_and_the_peak_threshold():
    # A 1 W beam, waist radius 0.5 mm, after 100 mm of free propagation.
    radius_sq = 0.5**2 * (1 + (100 * 1064e-6 / (math.pi * 0.5**2))**2)
    peak = 2 * 100 / (math.pi * radius_sq)
    value = 0.4 * peak
    issue, _ = _notice((_cw(value, value_definition="TOTAL_PER_1E2_AREA"),), target=True)
    _check(issue, element_id="M", surface_id="M/face", rating_index=0, regime="CW", unit="W/cm2",
           rating_value=value, rating_wavelength_nm=1064., exposure_value=pytest.approx(peak),
           exposure_is_lower_bound=False, utilization=pytest.approx(2.5), damage_threshold=2 * value,
           threshold_ratio=pytest.approx(1.25), utilization_target=True, rating_status="DECLARED",
           rating_basis=FIXTURE, rating_origin="", exceeded_ratings=1)


def test_power_missing_from_a_traced_reflection():
    result = run_optical_project(_folded_partial_mirror(observation=True)).result
    _check(_one(result, ErrorCode.INCOMPLETE_TRACE), observation_id="DET", untraced_power_W=pytest.approx(1 - 0.01),
           untraced_causes=["UNTRACED_LIGHT_BOUNDED"], untraced_light=["UNTRACED_TRANSMISSION"])


def test_power_of_the_weaker_scatter_origin_outside_the_budget():
    result = _with_origin_budget(_two_rough_dumps(), 1)
    _check(_one(result, ErrorCode.SCATTERED_LIGHT_NOT_FOLLOWED), scattered_power_W=pytest.approx(0.5 * 0.1))


def test_uncoated_curved_lens_can_return_light_at_critical_incidence():
    issues = [i for i in run(_lens()).issues if i.code is ErrorCode.EXPOSURE_BOUND_WITHHELD]
    assert issues
    for issue in issues:
        _check(issue, quantity="exposure_upper_bound", wavelength_nm=[1064.0], cause="RETURN_PAIR_GAIN_BOUND_1")


def test_mirror_on_a_monitor_produces_two_crossings():
    laser = B.laser("A", wavelength_nm=633., power_W=1., waist_radius_mm=1., position=(0, 0, 0), direction=(1, 0, 0))
    mirror = B.mirror("M", position=(50, 0, 0), normal=(-1, 0, 0))
    plane = B.observation_plane("T", position=(50, 0, 0), normal=(1, 0, 0))
    result = run(ProjectSnapshot(components=(laser, mirror), observations=(plane,)))
    _check(_one(result, ErrorCode.SURFACE_COINCIDENT_ARRIVAL), surface_id="M/face", roles=["ARRIVING", "RETURNING"])


def test_samples_at_a_second_stop_after_gaussian_truncation():
    # Equal-power midpoints at (j + 1/2) / 8. The second stop cuts between two full rings.
    rings, points = 8, 12
    live = sum((j + 0.5) / rings < 1 - math.exp(-2.) for j in range(rings))
    result = _run(_two_stops(1., 0.5, rings, points))
    _check(_one(result, ErrorCode.GEOMETRIC_POWER_BASIS), path_id="L#0", reason_code="GAUSSIAN_SEVERE_TRUNCATION",
           pupil_rays_live=live * points, pupil_rays_on_boundary=2 * points)


def test_beam_partial_interception_identifies_the_next_surface():
    result = run(_scene(1., -50., 3., 4.1))
    _check(_one(result, ErrorCode.POWER_TAKEN_BEFORE_PLANE), path_id="S#0", surface_ids=["D/dump"],
           next_surface_id="BS/coating")
