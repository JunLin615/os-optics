"""Independently check the structured interference, plane and beam facts, including notices with long lists."""

from __future__ import annotations

import math

import pytest

from os_optics import builders as B
from os_optics.config import NumericalConfig
from os_optics.contracts import ProjectSnapshot
from os_optics.errors import ErrorCode
from os_optics.errors.issue_facts import issue_fact_keys
from os_optics.local import run_optical_project
from os_optics.optics.interference import analyse_pair
from os_optics.optics.rays.tracer import PowerFlow, SourceInput, TraceOutput
from os_optics.validation.power import build_power_budget

from helpers import run
from test_axicon_surfaces import axicon_project
from test_central_obstruction import OPENING_MM, P_W, PER_RING, RINGS, STOP_X, _annulus, _project, _ring_radii, _stop, _w
from test_interferometer_open_phase import _record
from test_notice_sentences import _follows_the_rule
from test_partial_polarization import bare, unpolarized


def _check(issues, code, **facts):
    (issue,) = [i for i in issues if i.code == code]
    assert set(facts) == set(issue_fact_keys(code))
    for key, expected in facts.items():
        assert issue.numerical_context[key] == expected
    return issue


def test_pair_facts():
    def pair(x=0., angle=0., delays=(), **changes):
        a = _record("a", 1e-3, (0., 0.), 1., 0., delays, 100., 1000.)
        b = _record("b", 1e-3, (x, 0.), 1., angle, (), 100., 1000.)
        for name, value in changes.items():
            setattr(b, name, value)
        return analyse_pair(a, b, NumericalConfig())[1]

    key = "a@0|b@0"
    _check(pair(), ErrorCode.NO_FRINGES, pair=key, crossing_angle_deg=0.)
    _check(pair(wavelength_nm=532.), ErrorCode.WAVELENGTH_MISMATCH, pair=key, wavelength_a_nm=780., wavelength_b_nm=532.)
    _check(pair(angle=90.), ErrorCode.ORTHOGONAL_POLARIZATION, pair=key, polarization_overlap=pytest.approx(0., abs=1e-15))
    _check(pair(coherence_group="other"), ErrorCode.INCOHERENT_SOURCES, observation_id="out", pair_count=1,
           coherence_group_count=2)
    _check(pair(group_opl_mm=None), ErrorCode.COHERENCE_UNDEFINED, pair=key, source_ids=["SRC"])
    event = "S/slm:modulator_open_modulated:+"
    _check(pair(delays=(event + "@0.000000",)), ErrorCode.PHASE_UNDEFINED, pair=key, source_ids=["SRC"], passes=[event])
    # Two equal 1 mm Gaussian envelopes separated by d have normalized overlap exp(-d² / 2).
    _check(pair(x=10.), ErrorCode.BEAMS_NOT_OVERLAPPING, pair=key,
           spatial_overlap_ratio=pytest.approx(math.exp(-50.), rel=1e-12, abs=0.))


def test_polarization_components_and_axicon_path():
    result = run_optical_project(bare(unpolarized()), catalog=None).result
    _follows_the_rule(_check(result.issues, ErrorCode.PARTIAL_POLARIZATION_COMPONENTS, observation_id="OUT", pair_count=1))
    result = run_optical_project(axicon_project()).result
    _check(result.issues, ErrorCode.GAUSSIAN_UNDEFINED_AFTER_AXICON, path_id="SRC#0")


def test_plane_and_power_ledger():
    source = B.laser("L", wavelength_nm=532., waist_radius_mm=0.1, position=(0., 0., 0.), direction=(1., 0., 0.))
    plane = B.observation_plane("P", position=(10., 10., 0.), normal=(1., 0., 0.), radius_mm=1.)
    result = run(ProjectSnapshot(components=(source,), observations=(plane,)))
    _follows_the_rule(_check(result.issues, ErrorCode.OBSERVATION_NOT_REACHED, observation_id="P",
                             beams_crossing_outside_active_area=1))
    trace = TraceOutput(inputs=[SourceInput("S", "S", 0, 780., 1.)],
                        power_flows=[PowerFlow("ESCAPED", 0.75, "S", 0, 780., "S#0", None, None, "ESCAPED")])
    _, issues = build_power_budget(trace, [], NumericalConfig())
    _check(issues, ErrorCode.POWER_BALANCE_RESIDUAL, spectral_index=0, residual_W=0.25, input_power_W=1.)


def test_annular_power_and_pupil_counts():
    result = run(_project(0.5, extra=(_stop("STOP2", 20., 0.6),)))
    radius = _w(STOP_X)
    passed = _annulus(0.5, OPENING_MM, radius)
    power = pytest.approx(P_W * passed, rel=1e-9)
    _check(result.issues, ErrorCode.GAUSSIAN_CENTRAL_OBSTRUCTION, path_id="SRC#0",
           transmitted_fraction=pytest.approx(passed, rel=1e-9),
           obstructed_fraction=pytest.approx(1. - math.exp(-0.5 / radius**2), rel=1e-9),
           transmitted_power_W=power, pupil_rays_continuing=sum(r >= 0.5 for r in _ring_radii()) * PER_RING,
           pupil_ray_count=RINGS * PER_RING)
    _check(result.issues, ErrorCode.ANNULAR_BEAM_NOT_FOLLOWED, path_id="SRC#0",
           power_upper_bound_W=power, untraced_power_W=power)


def test_many_pairs_and_wavelengths_keep_one_short_message():
    from os_optics.validation.exposures import NAMED_RETURNS, _Withheld, _withheld_notices

    pairs = tuple((f"front_{n:03}", f"back_{n:03}") for n in range(40))
    wavelengths = [float(400 + n) for n in range(50)]
    (notice,) = _withheld_notices("element/face", "element", _Withheld(pairs=tuple((w, pairs) for w in wavelengths)))
    _follows_the_rule(notice)
    assert notice.numerical_context["wavelength_nm"] == wavelengths
    assert notice.numerical_context["return_pair_count"] == len(pairs)
    assert notice.numerical_context["return_pair_surfaces"] == [", ".join(p) for p in sorted(pairs)[:NAMED_RETURNS]]
