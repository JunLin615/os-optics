"""Request-local work limits preserve existing defaults and support independent changes."""

import pytest

from os_optics.local import json_api
from os_optics.results import pupil_field


COLD_STOP = {"interface": {"observation_id": "fpa", "cold_stop": {"surface_id": "shield/stop"}}, "wavelength_nm": 4000}
PUPIL = {"wavelength_nm": 633, "focal_length_mm": 200, "illumination": {"kind": "UNIFORM", "power_w": 0.001},
         "sampling": {"pixel_count": [8, 8], "pitch_mm": [0.1, 0.1], "fft_size": [4098, 16]}}

FOCAL = {"wavelength_nm": 633, "objective": {"model": "IDEAL_APLANATIC", "numerical_aperture": 0.2, "focal_length_mm": 10},
         "illumination": {"kind": "UNIFORM", "power_w": 1}, "polarization": {"kind": "UNPOLARIZED"}}

SENSOR = {"observation_id": "det", "fields": [{"field_id": "F", "angle_deg": 0}], "spectrum": [{"wavelength_nm": 633, "weight": 1}],
          "reference_wavelength_nm": 633, "frequencies_cyc_per_mm": [20], "pupil_samples": [1027]}


@pytest.mark.parametrize(("kind", "request_data", "key", "n"), [
    ("detector-model", {"pixel_count": [4098, 1]}, "pixel_count", 4098),
    ("cold-stop-request", {**COLD_STOP, "direction_samples": 257}, "direction_samples", 257),
    ("cold-stop-request", {**COLD_STOP, "refinements": 7}, "refinements", 7),
    ("cold-stop-request", {**COLD_STOP, "points_uv_mm": [[0, 0]] * 257}, "detector_points", 257),
    ("pupil-field-request", PUPIL, "fft_size", 4098),
    ("focal-field-request", {**FOCAL, "output": {"samples": 203}}, "samples", 203),
    ("sensor-imaging-request", SENSOR, "pupil_samples", 1027),
    ("imaging-request", {"launch_grid": 257}, "launch_grid", 257),
    ("through-focus-imaging-request", {"focus_offsets_mm": list(range(102))}, "focus_offsets_mm", 102),
    ("ghost-request", {"max_bounce_order": 6}, "max_bounce_order", 6),
    ("field-request", {"padding": 9}, "padding", 9),
    ("modulator-field-request", {"output": {"kind": "ORDERS", "period_px": [8193, 1], "max_order": 1}}, "period_px", 8193),
    ("modulator-field-request", {"output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": [65, 0]}}, "max_order", 65),
])
def test_analysis_work_limits_are_local_and_discoverable(kind, request_data, key, n):
    model = json_api.SCHEMA_MODELS[kind]
    with pytest.raises(ValueError, match=f"work_limits.{key}"):
        model.model_validate(request_data)
    parsed = model.model_validate({**request_data, "work_limits": {key: n}})
    assert model.model_validate_json(parsed.model_dump_json()) == parsed
    assert getattr(parsed.work_limits, key) == n
    schema = json_api.json_schema(kind)["schema"]
    fields = schema["$defs"][type(parsed.work_limits).__name__]["properties"]
    assert fields[key]["default"] < n
    assert all(field["description"] and field["preflight_cost"] for field in fields.values())
    for value in (False, 0, -1):
        with pytest.raises(ValueError):
            model.model_validate({**request_data, "work_limits": {key: value}})


def test_an_explicit_large_transform_keeps_parseval_and_respects_the_output_limit():
    result = pupil_field({**PUPIL, "work_limits": {"fft_size": 4098}})
    assert result["status"] == "OK"
    assert result["pupil"]["fft_size"] == [4098, 16]
    assert result["power"]["parseval_relative_residual"] < 1e-12
    small = pupil_field({**PUPIL, "work_limits": {"fft_size": 4098, "output_points": 10},
                         "output": {"half_extent_mm": [0.2, 0.2]}})
    assert small["reason"] == "GRID_INVALID" and small["max_output_points"] == 10


def test_omitting_limits_preserves_settings_and_the_original_fft_guard():
    basic = {**PUPIL, "sampling": {"pixel_count": [8, 8], "pitch_mm": [0.1, 0.1]}}
    for kind, data in (("detector-model", {}), ("cold-stop-request", COLD_STOP), ("pupil-field-request", basic), ("focal-field-request", FOCAL), ("sensor-imaging-request", {**SENSOR, "pupil_samples": [17]}),
                       ("through-focus-imaging-request", {"focus_offsets_mm": [0]}), ("imaging-request", {}), ("ghost-request", {}), ("field-request", {}),
                       ("modulator-field-request", {"output": {"kind": "DEVICE_PLANE"}})):
        assert "work_limits" not in json_api.SCHEMA_MODELS[kind].model_validate(data).model_dump_json()
    assert pupil_field({**basic, "work_limits": {"fft_size": 15}})["reason"] == "GRID_INVALID"


def test_capabilities_show_the_same_defaults_and_costs_as_the_request_schemas():
    limits = json_api.capabilities()["analysis_work_limits"]
    assert limits["imaging-request"]["launch_grid"]["default"] == 256
    assert limits["pupil-field-request"]["fft_size"]["default"] == 4096
    for kind, entries in limits.items():
        assert kind.endswith("-work-limits") or "work_limits" in json_api.SCHEMA_MODELS[kind].model_fields
        assert all(row["meaning"] and row["preflight_cost"] for row in entries.values())


def test_capabilities_remains_registered_and_exposes_direct_call_limits():
    caps, _ = json_api.call_method("capabilities")
    assert "_analysis_work_limits" not in caps["json_api_methods"]
    assert caps["analysis_work_limits"]["irradiance-work-limits"]["samples"]["default"] == 1001
    assert caps["analysis_work_limits"]["forward-radiometry-work-limits"]["pilot_samples_per_stratum"]["default"] == 4096


def test_cold_stop_point_and_layer_limits_are_independent():
    model = json_api.SCHEMA_MODELS["cold-stop-request"]
    layer = {"role": "WINDOW", "surface_ids": ["front", "back"]}
    interface = {**COLD_STOP["interface"], "layers": [layer, layer],
                 "detector": {"pixel_pitch_mm": [0.01, 0.01], "pixel_count": [20, 20]}}
    request = {**COLD_STOP, "interface": interface, "point_grid": [17, 16]}
    with pytest.raises(ValueError, match="work_limits.detector_points"):
        model.model_validate(request)
    assert model.model_validate({**request, "work_limits": {"detector_points": 272}}).point_grid == (17, 16)
    explicit = {**request, "points_uv_mm": [[0, 0]]}
    for name in ("layers", "faces_per_layer"):
        with pytest.raises(ValueError, match=f"work_limits.{name}"):
            model.model_validate({**explicit, "work_limits": {name: 1}})
    assert model.model_validate({**explicit, "work_limits": {"detector_points": 1}}).points_uv_mm == ((0, 0),)
