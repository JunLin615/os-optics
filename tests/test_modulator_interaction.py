"""The Engine ``modulator`` interaction (``contracts.optics.ModulatorInteraction``): its contract, its lowering onto the
plane frame (in-plane angles from the surface's ``aperture_u_axis``, mirror normals turned with the component pose) and the
interim trace (light on the active face ends out of model scope, light from behind is blocked)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from os_optics import EngineConfiguration, ValidationRequest, validate
from os_optics import builders as B
from os_optics.config import NumericalConfig
from os_optics.contracts import (EngineeringComponentSnapshot, ModulatorInteraction, ModulatorLinearResponse, ModulatorPattern,
                                 ModulatorTableResponse, PlaneSurface, Pose3D, ProjectSnapshot)
from os_optics.contracts.optics import RectangularAperture
from os_optics.errors import EngineInputError
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.modulator import DEG_TO_RAD
from os_optics.optics.rays.tracer import MODULATOR_NOT_TRACED
from os_optics.scene.lower import lower_scene

COUNT = (16, 8)
PITCH = (0.5, 0.5)
HALF = (4.0, 2.0)  # the pixel array's half widths (mm)
QUARTER_TURN_Z = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))  # 90 degrees about +Z: local X -> global +Y


def lcos(**update) -> ModulatorInteraction:
    fields = dict(mechanism="lcos_phase", pixel_count=COUNT, pitch_mm=PITCH, fill_factor=0.9555,
                  pattern=ModulatorPattern(content="phase_rad", uniform_value=0.0), modulated_polarization_angle_deg=0.0,
                  responses=(ModulatorLinearResponse(wavelength_nm=532.0, levels=256, stroke_rad=2.0 * math.pi, data_kind="assumed"),),
                  reflectance=0.9)
    fields.update(update)
    return ModulatorInteraction(**fields)


def dmd(**update) -> ModulatorInteraction:
    fields = dict(mechanism="dmd_binary_tilt", pixel_count=COUNT, pitch_mm=PITCH, fill_factor=0.92,
                  pattern=ModulatorPattern(content="binary", uniform_value=1.0), on_tilt_deg=12.0, off_tilt_deg=-12.0,
                  tilt_axis_angle_deg=45.0, mirror_reflectance=0.88)
    fields.update(update)
    return ModulatorInteraction(**fields)


def face(interaction: ModulatorInteraction, *, half: tuple[float, float] = HALF, u_axis=(1.0, 0.0, 0.0)) -> PlaneSurface:
    return PlaneSurface(surface_id="modulator", origin_mm=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0),
                        aperture=RectangularAperture(half_width_mm=half[0], half_height_mm=half[1]), aperture_u_axis=u_axis,
                        mount_outline=RectangularAperture(half_width_mm=half[0] + 1.0, half_height_mm=half[1] + 1.0),
                        interaction=interaction)


def snapshot(surface: PlaneSurface, *, pose: Pose3D = Pose3D(), from_behind: bool = False) -> ProjectSnapshot:
    z = -100.0 if from_behind else 100.0
    src = B.laser("S", wavelength_nm=532.0, power_W=1.0, waist_radius_mm=0.5, position=(0.0, 0.0, z), direction=(0.0, 0.0, -math.copysign(1.0, z)))
    device = EngineeringComponentSnapshot(instance_id="SLM", role="other_optical", pose=pose, surfaces=(surface,))
    det = B.observation_plane("D", position=(0.0, 0.0, 2.0 * z), normal=(0.0, 0.0, 1.0), radius_mm=20.0, absorbing=True)
    return ProjectSnapshot(name="modulator", components=(src, device), observations=(det,))


def lowered(surface: PlaneSurface, pose: Pose3D = Pose3D()):
    cfg = NumericalConfig()
    snap = snapshot(surface, pose=pose)
    scene, _ = lower_scene(snap, cfg, MaterialLibrary(snap.materials, cfg))
    (surf,) = [s for s in scene.surfaces if s.surface_id.endswith("modulator")]
    return surf.interaction.modulator


# ------------------------------------------------------------------------------------------------ contract


def test_each_mechanism_states_its_own_fields_and_pattern_content():
    assert lcos().kind == "modulator" and dmd().mechanism == "dmd_binary_tilt"
    with pytest.raises(ValidationError, match="modulated_polarization_angle_deg"):
        lcos(modulated_polarization_angle_deg=None)
    with pytest.raises(ValidationError, match="leaves on_tilt_deg unset"):
        lcos(on_tilt_deg=12.0)
    with pytest.raises(ValidationError, match="leaves reflectance unset"):
        dmd(reflectance=0.9)
    with pytest.raises(ValidationError, match="tilt_axis_angle_deg"):
        dmd(tilt_axis_angle_deg=None)
    with pytest.raises(ValidationError, match="differ"):
        dmd(off_tilt_deg=12.0)
    with pytest.raises(ValidationError, match="binary patterns"):
        dmd(pattern=ModulatorPattern(content="phase_rad", uniform_value=0.0))
    with pytest.raises(ValidationError, match="phase_rad or levels"):
        lcos(pattern=ModulatorPattern(content="binary", uniform_value=1.0))
    with pytest.raises(ValidationError, match="one response per wavelength"):
        lcos(responses=(ModulatorLinearResponse(wavelength_nm=532.0, levels=256, stroke_rad=6.0, data_kind="assumed"),
                        ModulatorTableResponse(wavelength_nm=532.0, phase_rad=(0.0, 1.0), data_kind="measured")))
    with pytest.raises(ValidationError, match="pixels along each axis"):
        lcos(pixel_count=(0, 8))
    with pytest.raises(ValidationError, match="pitch_mm"):
        lcos(pitch_mm=(0.5, 0.0))


def test_a_pattern_is_a_uniform_value_or_a_digest_and_its_value_suits_its_content():
    ModulatorPattern(content="levels", sha256="0" * 64)
    with pytest.raises(ValidationError, match="exactly one"):
        ModulatorPattern(content="levels")
    with pytest.raises(ValidationError, match="exactly one"):
        ModulatorPattern(content="levels", uniform_value=1.0, sha256="0" * 64)
    with pytest.raises(ValidationError, match="non-negative integer"):
        ModulatorPattern(content="levels", uniform_value=1.5)
    with pytest.raises(ValidationError, match="0 or 1"):
        ModulatorPattern(content="binary", uniform_value=2.0)
    with pytest.raises(ValidationError):
        ModulatorPattern(content="binary", sha256="ABC")
    with pytest.raises(ValidationError, match="amplitude"):
        ModulatorTableResponse(wavelength_nm=532.0, phase_rad=(0.0, 1.0), amplitude=(1.0,), data_kind="measured")
    with pytest.raises(ValidationError, match="stroke_rad"):
        ModulatorLinearResponse(wavelength_nm=532.0, levels=256, stroke_rad=0.0, data_kind="assumed")


def test_the_other_mechanisms_fields_are_omitted_from_the_document():
    assert set(lcos().model_dump(mode="json")) == {"kind", "mechanism", "pixel_count", "pitch_mm", "fill_factor", "pattern",
                                                   "modulated_polarization_angle_deg", "responses", "reflectance"}
    assert set(dmd(mirror_reflectance=None).model_dump(mode="json")) == {"kind", "mechanism", "pixel_count", "pitch_mm", "fill_factor",
                                                                        "pattern", "on_tilt_deg", "off_tilt_deg", "tilt_axis_angle_deg"}
    assert ModulatorInteraction.model_validate(lcos().model_dump(mode="json")) == lcos()


# ------------------------------------------------------------------------------------------------ lowering


def test_the_lcos_modulated_axis_turns_with_the_plane_and_the_pose():
    m = lowered(face(lcos(modulated_polarization_angle_deg=30.0)))
    assert m.mechanism == "lcos_phase" and m.reflectance == 0.9 and m.pattern.uniform_value == 0.0
    assert m.modulated_axis.tolist() == pytest.approx([math.cos(30.0 * DEG_TO_RAD), math.sin(30.0 * DEG_TO_RAD), 0.0], abs=1e-15)
    (response,) = m.responses
    assert (response.kind, response.wavelength_nm, response.levels, response.stroke_rad) == ("linear", 532.0, 256, 2.0 * math.pi)
    turned = lowered(face(lcos()), Pose3D(quaternion_wxyz=QUARTER_TURN_Z))
    assert turned.modulated_axis.tolist() == pytest.approx([0.0, 1.0, 0.0], abs=1e-15)  # (device +X is global +Y)


def test_the_dmd_mirror_normals_follow_the_tilt_sign_convention_through_the_pose():
    s, c = math.sin(12.0 * DEG_TO_RAD), math.cos(12.0 * DEG_TO_RAD)
    m = lowered(face(dmd(tilt_axis_angle_deg=90.0)))  # (tilt axis +Y: a positive tilt turns the normal toward +X)
    assert m.reflectance == 0.88 and m.on_tilt_deg == 12.0
    assert m.on_normal.tolist() == pytest.approx([s, 0.0, c], abs=1e-15)
    assert m.off_normal.tolist() == pytest.approx([-s, 0.0, c], abs=1e-15)
    assert m.tilt_axis.tolist() == pytest.approx([0.0, 1.0, 0.0], abs=1e-15)
    turned = lowered(face(dmd(tilt_axis_angle_deg=90.0)), Pose3D(quaternion_wxyz=QUARTER_TURN_Z))
    # (device +X is global +Y, device +Y global -X: the on mirror leans toward global +Y)
    assert turned.on_normal.tolist() == pytest.approx([0.0, s, c], abs=1e-15)
    assert turned.tilt_axis.tolist() == pytest.approx([-1.0, 0.0, 0.0], abs=1e-15)
    assert float(np.dot(turned.on_normal, turned.off_normal)) == pytest.approx(math.cos(24.0 * DEG_TO_RAD), abs=1e-15)


def test_a_modulator_plane_states_its_u_axis_and_its_pixel_array_as_clear_aperture():
    with pytest.raises(EngineInputError, match="aperture_u_axis"):
        lowered(face(lcos(), u_axis=None))
    with pytest.raises(EngineInputError, match="pixel array"):
        lowered(face(lcos(), half=(4.5, 2.0)))


# ------------------------------------------------------------------------------------------------ interim trace


def _run(snap: ProjectSnapshot):
    return validate(ValidationRequest(project=snap, configuration=EngineConfiguration(run_layout=False, run_control=False)))


def test_light_on_the_active_face_ends_out_of_model_scope_and_its_power_is_accounted():
    result = _run(snapshot(face(lcos())))
    issues = [i for i in result.issues if i.code == "OUT_OF_MODEL_SCOPE"]
    assert issues and all(i.numerical_context.get("cause") == MODULATOR_NOT_TRACED for i in issues)
    assert not result.observations[0].arrivals
    (line,) = result.power_budget.lines
    assert line.conserved and line.sinks["TERMINATED_OUT_OF_MODEL"] == pytest.approx(1.0, rel=1e-9)


def test_light_from_behind_meets_the_back_of_the_device_and_is_blocked():
    result = _run(snapshot(face(dmd()), from_behind=True))
    assert any(i.code == "BLOCKED_BY_BACK_SIDE" for i in result.issues)
    assert not any(i.code == "OUT_OF_MODEL_SCOPE" for i in result.issues)
    assert not result.observations[0].arrivals
