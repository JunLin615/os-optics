"""The Engine contract refuses a sub-pixel field of the a-a form beside a phase response that states its reflection matrix at
the field's wavelength (``scene.lower``): the a-a form takes each sample's b row as the ideal ``(0, 1)``, which the stated
matrix contradicts, so the field must state each sample's whole matrix. The local workflow refuses it as well
(``local.patterns``); this covers a request that reaches the Engine without it."""

from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest

from os_optics.contracts import ModulatorPattern, ModulatorSubpixelField, ModulatorTableResponse
from os_optics.errors import EngineInputError
from os_optics.config import NumericalConfig
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.scene.lower import lower_scene
from test_modulator_interaction import COUNT, face, lcos, mirror_run, snapshot

SAMPLES = (2, 2)
#: A table that states the orthogonal output (part of its reflection matrix): b is reflected with amplitude 0.6.
STATED = ModulatorTableResponse(wavelength_nm=532.0, phase_rad=(0.0, 1.5), data_kind="assumed", orthogonal_amplitude=(0.6, 0.6))
#: The same table without a matrix.
IDEAL = ModulatorTableResponse(wavelength_nm=532.0, phase_rad=(0.0, 1.5), data_kind="assumed")


def npy(values: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=False)
    return buffer.getvalue()


def a_a_field() -> np.ndarray:
    values = np.full((COUNT[1] * SAMPLES[1], COUNT[0] * SAMPLES[0]), 0.8 + 0j)
    values[:, ::2] = 0.6j
    return values


def whole_field() -> np.ndarray:
    values = np.zeros((COUNT[1] * SAMPLES[1], COUNT[0] * SAMPLES[0], 2, 2), dtype=np.complex128)
    values[..., 0, 0], values[..., 1, 1] = a_a_field(), 0.6
    return values


def surface(values: np.ndarray, response: ModulatorTableResponse, wavelength_nm: float = 532.0):
    digest = hashlib.sha256(npy(values)).hexdigest()
    field = ModulatorSubpixelField(wavelength_nm=wavelength_nm, oversampling=SAMPLES, sha256=digest, data_kind="assumed")
    pattern = ModulatorPattern(content="levels", uniform_value=0.0, subpixel_fields=(field,))
    return face(lcos(pattern=pattern, fill_factor=1.0, responses=(response,), modulated_polarization_angle_deg=0.0)), {digest: values}


def test_the_lowering_refuses_an_a_a_field_beside_a_stated_matrix():
    face_, patterns = surface(a_a_field(), STATED)
    cfg = NumericalConfig()
    snap = snapshot(face_)
    with pytest.raises(EngineInputError) as caught:
        lower_scene(snap, cfg, MaterialLibrary(snap.materials, cfg), patterns=patterns)
    assert caught.value.context["reason"] == "MODULATOR_MATRIX_REQUIRED"
    assert caught.value.context["wavelength_nm"] == 532.0


def test_a_run_refuses_it_instead_of_tracing_the_ideal_b_row():
    """Without the refusal the orthogonal beam was known at the reflectance alone (0.9 W), not 0.9 x 0.6^2 W."""
    face_, patterns = surface(a_a_field(), STATED)
    result = mirror_run(face_, patterns)
    refusals = [issue for issue in result.issues if issue.code == "INVALID_INPUT"]
    assert refusals and refusals[0].numerical_context["reason"] == "MODULATOR_MATRIX_REQUIRED"
    assert refusals[0].numerical_context["sha256"] == hashlib.sha256(npy(a_a_field())).hexdigest()
    assert not result.observations or not any(a.detected_power_W for o in result.observations for a in o.arrivals)


@pytest.mark.parametrize("values, response", [(whole_field(), STATED), (a_a_field(), IDEAL)])
def test_a_whole_matrix_field_or_an_ideal_response_is_accepted(values, response):
    face_, patterns = surface(values, response)
    result = mirror_run(face_, patterns)
    assert not [issue for issue in result.issues if issue.code == "INVALID_INPUT"]
    assert result.observations[0].arrivals


def test_a_matrix_stated_at_another_wavelength_does_not_refuse_the_field():
    other = ModulatorTableResponse(wavelength_nm=633.0, phase_rad=(0.0, 1.5), data_kind="assumed", orthogonal_amplitude=(0.6, 0.6))
    digest = hashlib.sha256(npy(a_a_field())).hexdigest()
    field = ModulatorSubpixelField(wavelength_nm=532.0, oversampling=SAMPLES, sha256=digest, data_kind="assumed")
    pattern = ModulatorPattern(content="levels", uniform_value=0.0, subpixel_fields=(field,))
    face_ = face(lcos(pattern=pattern, fill_factor=1.0, responses=(IDEAL, other), modulated_polarization_angle_deg=0.0))
    cfg = NumericalConfig()
    snap = snapshot(face_)
    lower_scene(snap, cfg, MaterialLibrary(snap.materials, cfg), patterns={digest: a_a_field()})
