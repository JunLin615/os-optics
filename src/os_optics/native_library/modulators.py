"""Native spatial light modulators: a ``MODULATOR`` model (``design_catalog.modulator``) from a few generic parameters.

``modulator.lcos_phase`` -- a reflective liquid-crystal-on-silicon phase modulator (``LCOS_PHASE``): a pixel array that
retards the field component along ``modulated_polarization_angle_deg`` by the phase each pixel shows; its optional
``phase_responses`` map drive levels to phase at stated wavelengths, its optional ``reflectance`` is the face's power
reflectance.

``modulator.dmd_tilt`` -- a digital micromirror device (``DMD_BINARY_TILT``): a pixel array of mirrors, each tilted by
``on_tilt_deg`` or ``off_tilt_deg`` about the in-plane axis at ``tilt_axis_angle_deg``; its optional
``mirror_reflectance`` is the mirrors' power reflectance.

Both are rectangular arrays of ``pixel_count = [columns, rows]`` pixels of pitch ``pitch_um`` (``pitch_y_um`` along Y when
the pixels are not square) with ``fill_factor`` the active fraction of a pixel (default 1: an ideal device; state the
device's own value), in the ``z = 0`` plane of a reflecting-face frame. The device face (``width_mm`` x ``height_mm``,
default the pixel array) blocks light between the array and its edge. The pattern a modulator shows is not part of the
model: its component states it (``modulator_pattern``), so one model shows any pattern. The component template shows a
uniform start pattern (``START_PATTERNS``: a flat LCOS, a DMD with every mirror on) so that the component runs as added.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal, localcontext
from typing import Any

from pydantic import TypeAdapter, ValidationError

from .._vendor.shared_contracts.design_catalog import FactStatus, PhaseResponseV1
from .common import BuildContext, NativeBuild, box, default_model_id, face_frame, finish, optical_model
from .errors import invalid
from .numbers import TWO, WORK_CONTEXT, text

UM_PER_MM = Decimal(1000)
#: The drawn thickness of a modulator body behind its face when none is stated.
MODULATOR_THICKNESS_MM = Decimal(2)
_RESPONSES = TypeAdapter(list[PhaseResponseV1])
#: The pattern a native modulator's component template shows, so that the component runs as added: a flat LCOS (phase 0
#: everywhere) and a DMD with every mirror on. Change the component's ``modulator_pattern`` to show another.
START_PATTERNS = {"LCOS_PHASE": {"kind": "UNIFORM", "content": "PHASE_RAD", "value": "0"},
                  "DMD_BINARY_TILT": {"kind": "UNIFORM", "content": "BINARY", "value": "1"}}
LCOS_CLASS = "modulator.lcos_phase"
DMD_CLASS = "modulator.dmd_tilt"


def _pixel_count(values: Mapping[str, Any]) -> tuple[int, int]:
    pair = values["pixel_count"]
    if any(v != v.to_integral_value() for v in pair):
        raise invalid("pixel_count is [columns, rows]: whole numbers of pixels", "pixel_count")
    return int(pair[0]), int(pair[1])


def _phase_responses(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise invalid("phase_responses is a list of phase responses, one per wavelength", "phase_responses")
    try:
        return [item.model_dump(mode="json", exclude_none=True) for item in _RESPONSES.validate_python(list(raw))]
    except ValidationError as exc:
        first = exc.errors(include_url=False)[0]
        where = ".".join(str(p) for p in first["loc"])
        raise invalid(f"phase_responses: {where}: {str(first['msg']).removeprefix('Value error, ')}", "phase_responses") from None


def _build(class_id: str, mechanism: str, own: dict[str, Any], values: Mapping[str, Any], design: dict[str, Any]) -> NativeBuild:
    columns, rows = _pixel_count(values)
    pitch_x = values["pitch_um"]
    pitch_y = values.get("pitch_y_um") or pitch_x
    with localcontext(WORK_CONTEXT):
        pitch = (pitch_x / UM_PER_MM, pitch_y / UM_PER_MM)
        array = (pitch[0] * columns, pitch[1] * rows)
    width, height = values.get("width_mm") or array[0], values.get("height_mm") or array[1]
    if width < array[0] or height < array[1]:
        raise invalid(f"the device face ({text(width)} x {text(height)} mm) holds the whole pixel array ({text(array[0])} x {text(array[1])} mm)", "width_mm")
    physics: dict[str, Any] = {
        "model_kind": "MODULATOR", "model_version": "1", "mechanism": mechanism, "pixel_count": [columns, rows],
        "pitch_mm": [text(pitch[0]), text(pitch[1])], "fill_factor": text(values["fill_factor"]),
        "edge_half_widths_mm": [text(width / TWO), text(height / TWO)], **own, "plane_z_mm": "0", "status": FactStatus.DESIGN_BASIS.value,
    }
    thickness = values.get("thickness_mm") or MODULATOR_THICKNESS_MM
    kind = "lcos" if mechanism == "LCOS_PHASE" else "dmd"
    model_id = values.get("model_id") or default_model_id(kind, f"{columns}x{rows}", pitch_x)
    name = values.get("display_name") or (f"{'LCOS phase modulator' if kind == 'lcos' else 'Digital micromirror device'} "
                                          f"{columns} x {rows}, {text(pitch_x)} um")
    model = optical_model(model_id, name, physics, frame=face_frame(rotational=False),
                          geometry=box(width / TWO, height / TWO, -thickness, Decimal(0)), parameter="pixel_count")
    report = {"pixel_array_mm": [text(array[0]), text(array[1])], "pattern": "stated by the component (modulator_pattern), not by the model",
              "pattern_shape": f"[rows, columns] = [{rows}, {columns}], row 0 at local +Y", **design}
    pattern = START_PATTERNS[mechanism]
    return finish(class_id, model, role="other_optical", values=values, design={**report, "template_pattern": pattern},
                  template_fields={"modulator_pattern": pattern})


def build_lcos_phase(values: Mapping[str, Any], context: BuildContext) -> NativeBuild:
    own: dict[str, Any] = {"modulated_polarization_angle_deg": text(values["modulated_polarization_angle_deg"])}
    if values.get("phase_responses") is not None:
        own["phase_responses"] = _phase_responses(values["phase_responses"])
    if values.get("reflectance") is not None:
        own["reflectance"] = text(values["reflectance"])
    design = {"patterns": "PHASE_RAD phases, or LEVELS drive levels through the phase response at the light's wavelength",
              "reflected_power": "fill_factor x reflectance" if "reflectance" in own else "not known: no reflectance stated"}
    return _build(LCOS_CLASS, "LCOS_PHASE", own, values, design)


def build_dmd_tilt(values: Mapping[str, Any], context: BuildContext) -> NativeBuild:
    on, off = values["on_tilt_deg"], values["off_tilt_deg"]
    if on == off:
        raise invalid("a micromirror's on and off tilts differ", "off_tilt_deg")
    own: dict[str, Any] = {"on_tilt_deg": text(on), "off_tilt_deg": text(off), "tilt_axis_angle_deg": text(values["tilt_axis_angle_deg"])}
    if values.get("mirror_reflectance") is not None:
        own["mirror_reflectance"] = text(values["mirror_reflectance"])
    design = {"patterns": "BINARY mirror states: 1 on, 0 off",
              "reflected_power": "fill_factor x mirror_reflectance" if "mirror_reflectance" in own else "not known: no mirror_reflectance stated"}
    return _build(DMD_CLASS, "DMD_BINARY_TILT", own, values, design)
