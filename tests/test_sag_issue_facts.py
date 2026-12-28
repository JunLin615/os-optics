"""Sag refusal facts from declared terms, sampled positions and counted solver failures."""

from types import SimpleNamespace

import numpy as np
import pytest

from os_optics import builders as B
from os_optics.config import NumericalConfig
from os_optics.contracts import ProjectSnapshot
from os_optics.contracts.components import EngineeringComponentSnapshot
from os_optics.contracts.optics import CircularAperture, RefractInteraction, SagSurface
from os_optics.errors import ErrorCode
from os_optics.errors.issue_facts import ISSUE_FACTS, issue_fact_keys
from os_optics.optics.surfaces.geometry import _refine_sag_root
from os_optics.validation.pipeline import _surface_profiles, _take_solver_stats

from helpers import run
from test_freeform_surfaces import _surface


def _scene(shape, **fields):
    face = SagSurface(surface_id="face", origin_mm=(10, 0, 0), normal=(1, 0, 0), u_axis=(0, 1, 0),
                      aperture=CircularAperture(radius_mm=6), interaction=RefractInteraction(), sag_shape=shape,
                      **{"curvature_per_mm": 0.0, **fields})
    return ProjectSnapshot(components=(B.laser("laser", wavelength_nm=532),
                                       EngineeringComponentSnapshot(instance_id="optic", surfaces=(face,))),
                           observations=(B.observation_plane("screen", position=(20, 0, 0), normal=(1, 0, 0)),))


def _noll(*indices):
    return dict(kind="ZERNIKE", normalization_radius_mm=5, indexing="NOLL", normalization="RMS_ORTHONORMAL",
                terms=[dict(index=index, value_mm=0.001) for index in indices])


def _xy(*powers):
    return dict(kind="XY_POLYNOMIAL", normalization_radius_mm=6,
                terms=[dict(x_power=x, y_power=y, value_mm=0.001) for x, y in powers])


@pytest.mark.parametrize("shape,fields,code,expected", [
    (_noll(4), dict(cylindrical=True), ErrorCode.SAG_SHAPE_COMBINATION_NOT_SUPPORTED,
     dict(sag_kind="ZERNIKE", incompatible_fields=["cylindrical"])),
    (dict(kind="BICONIC", radius_x_mm=12), dict(conic=1, curvature_per_mm=0.01), ErrorCode.SAG_SHAPE_COMBINATION_NOT_SUPPORTED,
     dict(sag_kind="BICONIC", incompatible_fields=["curvature_per_mm", "conic"])),
    ({**_noll(4), "normalization": "PEAK_UNIT"}, {}, ErrorCode.SAG_NORMALIZATION_MISMATCH,
     dict(indexing="NOLL", normalization="PEAK_UNIT", expected_normalization="RMS_ORTHONORMAL")),
    (_noll(232), {}, ErrorCode.SAG_TERM_NOT_SUPPORTED,
     dict(term_family="NOLL", term=[232], term_min=1, term_max=21 * 22 // 2, term_problem="OUT_OF_RANGE")),
    ({**_noll(38), "indexing": "FRINGE", "normalization": "PEAK_UNIT"}, {}, ErrorCode.SAG_TERM_NOT_SUPPORTED,
     dict(term_family="FRINGE", term=[38], term_min=1, term_max=37, term_problem="OUT_OF_RANGE")),
    (_xy((3, 18)), {}, ErrorCode.SAG_TERM_NOT_SUPPORTED,
     dict(term_family="XY_POLYNOMIAL", term=[3, 18], term_min=0, term_max=20, term_problem="OUT_OF_RANGE")),
    (_xy((1, 2), (2, 1), (1, 2)), {}, ErrorCode.SAG_TERM_NOT_SUPPORTED,
     dict(term_family="XY_POLYNOMIAL", term=[1, 2], term_min=0, term_max=20, term_problem="DUPLICATE")),
    # The biconic radicand at (-6, 0) is 1 - (6/5)^2 < 0.
    (dict(kind="BICONIC", radius_x_mm=5), {}, ErrorCode.SAG_OUTSIDE_DOMAIN,
     dict(sag_kind="BICONIC", u_mm=-6, v_mm=0, region="CLEAR_APERTURE")),
])
def test_sag_input_refusals(shape, fields, code, expected):
    result = run(_scene(shape, **fields))
    issue, = [issue for issue in result.issues if issue.code == code]
    assert issue.location == "component:optic/surface:face"
    assert set(issue_fact_keys(code)) == set(expected)
    assert {key: issue.numerical_context[key] for key in expected} == expected


def test_a_zernike_aperture_beyond_normalization_is_evidence():
    code = ErrorCode.SAG_APERTURE_BEYOND_NORMALIZATION
    result = run(_scene(_noll(4)))
    assert ISSUE_FACTS[code] == ()
    assert not any(issue.code == code for issue in result.issues)
    profile, = result.surface_profiles
    assert (profile.normalization_radius_mm, profile.aperture_reach_mm) == (5, 6)


def test_iteration_facts_match_aggregate_solver_counts():
    # z = 0.1 x^2. Two horizontal rays at z = 0.4 cross at x = ±2. A secant on [1, 3]
    # starts at |x| = 1.75, so one Newton step exceeds tolerance. The third ray starts on the surface.
    surface = _surface(dict(kind="XY_POLYNOMIAL", normalization_radius_mm=1,
                            terms=[dict(x_power=2, y_power=0, value_mm=0.1)]))
    scene = SimpleNamespace(surfaces=(surface,))
    zeros = np.zeros(3)
    p = (zeros, zeros, np.full(3, 0.4))
    d = (np.array([1, -1, 1]), zeros, zeros)
    bracket = (np.array([1, 1, 2]), np.full(3, 3))
    values = (np.array([0.3, 0.3, 0.0]), np.full(3, -0.5))
    roots = _refine_sag_root(surface, p, d, bracket, values, NumericalConfig(sag_max_iterations=1))
    assert list(roots) == [np.inf, np.inf, 2]
    _, (issue,) = _surface_profiles(scene, _take_solver_stats(scene.surfaces))
    assert issue.code == ErrorCode.SAG_INTERSECTION_NOT_CONVERGED
    assert issue.location == "surface:E/S"
    assert set(issue_fact_keys(issue.code)) == {"non_converged_rays", "max_iterations"}
    assert issue.numerical_context["non_converged_rays"] == 2
    assert issue.numerical_context["max_iterations"] == 1
