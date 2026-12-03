"""Exact arithmetic and shapes of the shared isotropic interface stages."""

import numpy as np
import pytest

from os_optics import NumericalConfig, builders
from os_optics.contracts import ProjectSnapshot
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.polarization.fresnel import fresnel
from os_optics.optics.polarization.interface import interface_amplitudes, interface_fresnel, reflected_candidate
from os_optics.optics.polarization.jones import apply_interface, s_axis
from os_optics.optics.polarization.phases import PhaseValues, coated_interface
from os_optics.optics.rays import tracer as ray_tracer
from os_optics.optics.rays.interactions import interfaces
from os_optics.optics.surfaces.interaction import reflect_dir, refract
from os_optics.scene.lower import lower_scene


@pytest.mark.parametrize("row_indices", [False, True])
def test_interface_critical_angle_and_its_two_adjacent_cosines(row_indices):
    middle = 0.6
    cosine = np.array([np.nextafter(middle, 0.0), middle, np.nextafter(middle, 1.0)])
    direction = np.column_stack([np.sqrt(1.0 - cosine * cosine), np.zeros_like(cosine), -cosine])
    normal = np.broadcast_to([0.0, 0.0, 1.0], direction.shape)
    n1 = np.full(3, 1.25) if row_indices else 1.25
    n2 = np.ones(3) if row_indices else 1.0
    hit = refract(direction, normal, n1, n2, 1e-12)
    assert hit.critical_margin[0] < 0.0 == hit.critical_margin[1] < hit.critical_margin[2]
    np.testing.assert_array_equal(hit.tir, [True, False, False])
    bare = interface_fresnel(n1, n2, hit)
    np.testing.assert_array_equal(bare.tir, hit.tir)
    assert bare.r_s[0].imag != 0.0 and bare.r_p[0].imag != 0.0
    assert bare.T_s[0] == bare.T_p[0] == 0.0
    expected = fresnel(n1, n2, np.maximum(hit.cos_i, np.finfo(float).tiny))
    for actual, target in zip(interface_amplitudes(bare), (expected.tau_s, expected.tau_p, expected.r_s, expected.r_p), strict=True):
        assert actual.shape == (3,) and actual.dtype == np.complex128
        assert actual.tobytes() == target.tobytes()


@pytest.mark.parametrize("count", [1, 3])
def test_coated_amplitudes_and_reflected_rows_match_original_field_order(count):
    direction = np.array([[0.0, 0.0, -1.0], [0.6, 0.0, -0.8], [0.0, 0.8, -0.6]])[:count]
    normal = np.broadcast_to([0.0, 0.0, 1.0], direction.shape)
    e1 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])[:count]
    e2 = np.cross(direction, e1)
    jones = np.broadcast_to(np.array([0.6, 0.8j]), (count, 2))
    coating = (np.full(count, .03), np.full(count, .12), np.full(count, .89), np.full(count, .76))
    phases = PhaseValues(r_s=0.23, t_p=-0.61)
    for array in (direction, normal, e1, e2, jones, *coating):
        array.setflags(write=False)
    result = refract(direction, normal, 1.0, 1.5, 1e-12)
    bare = interface_fresnel(1.0, 1.5, result)
    expected_amplitudes = coated_interface(*coating, bare.tau_s, bare.tau_p, bare.r_s, bare.r_p, phases)
    actual_amplitudes = interface_amplitudes(bare, coating, phases)
    for actual, expected in zip(actual_amplitudes, expected_amplitudes, strict=True):
        assert actual.tobytes() == expected.tobytes()
    _, _, r_s, r_p = actual_amplitudes
    s = s_axis(direction, result.n_oriented, e1, 1e-12)
    assert s[0].tobytes() == e1[0].tobytes()  # the transverse basis at normal incidence
    expected_direction, _, _ = reflect_dir(direction, normal, 1e-12)
    expected_field = apply_interface(jones, e1, e2, direction, s, r_s, r_p, expected_direction)
    actual = reflected_candidate(direction, normal, jones, e1, e2, s, r_s, r_p, 1e-12)
    for got, want in zip(actual, (expected_direction, *expected_field), strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        assert got.tobytes() == want.tobytes()


def test_below_floor_reflections_do_not_evaluate_the_unused_pupil_rows(monkeypatch):
    source = builders.laser("S", wavelength_nm=1064.0, power_W=1.0, waist_radius_mm=0.5,
                            position=(-100.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0))
    window = builders.window("W", thickness_mm=3.0, clear_radius_mm=12.7, material="N-BK7", position=(0.0, 0.0, 0.0))
    project = ProjectSnapshot(components=(source, window))
    cfg = NumericalConfig()
    library = MaterialLibrary(project.materials, cfg)
    scene, _ = lower_scene(project, cfg, library)
    widths = []

    def record(direction, *args):
        widths.append(len(direction))
        return reflected_candidate(direction, *args)

    monkeypatch.setattr(interfaces, "reflected_candidate", record)
    tracer = ray_tracer.Tracer(scene, library, cfg, follow_W={(scene.sources[0].source_id, 0): 0.1})
    assert tracer.include_pupil
    out = tracer.run()
    assert len(out.paths) == 1
    assert widths == [1, 1]  # one report for each face, and both unused branches are below their line's floor
