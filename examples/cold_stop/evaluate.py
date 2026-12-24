"""Match a relayed mid-wave infrared lens to the cold stop of a cooled detector, at two positions of its relay.

A silicon objective behind the aperture stop forms an intermediate image. A silicon relay images it onto the detector and the
aperture stop onto the cold stop. Run ``python examples/cold_stop/evaluate.py`` from a checkout.
"""

from os_optics.local import json_api
from os_optics.native_library import add_to_project, build_native_model

SILICON = {"constant_index": "3.43", "valid_band_nm": [3000, 5000], "material_id": "SILICON-MWIR"}
WAVELENGTH_NM = 4000
#: Class, parameters and position (mm) of each component. The detector is at z = 0.
PARTS = {
    "STOP": ("aperture.circular", {"opening_diameter_mm": "16", "plate_diameter_mm": "40"}, -113.0),
    "OBJECTIVE": ("lens.singlet", {"focal_length_mm": "50", "design_wavelength_nm": "4000", "material": SILICON, "diameter_mm": "25.4",
                                   "form": "BEST_FORM"}, -111.0),
    "RELAY": ("lens.singlet", {"focal_length_mm": "15", "design_wavelength_nm": "4000", "material": SILICON, "diameter_mm": "25.4",
                               "form": "PLANO_EXIT"}, -32.0),
    "WINDOW": ("plate.window", {"material": SILICON, "thickness_mm": "1", "diameter_mm": "18"}, -15.0),
    "COLDSTOP": ("aperture.circular", {"opening_diameter_mm": "3.6", "plate_diameter_mm": "18"}, -10.8),
}
#: How far each configuration moves the relay along the axis (mm).
RELAY_SHIFTS = {"near": 0.0, "far": 1.0}


def pose(z):
    return {"position_mm": [0, 0, z], "quaternion_wxyz": [1, 0, 0, 0]}


def build_project():
    source = {"instance_id": "SRC", "optical_role": "source", "custom_part": {"custom_part_key": "beam", "description": "Axial beam. The analysis does not use it."},
              "nominal_pose": pose(-130), "selected_parameters": [], "retained_dofs": [],
              "source_model": {"model_kind": "GAUSSIAN_BEAM", "wavelength_nm": WAVELENGTH_NM, "power_w": 0.001, "waist_radius_mm": 2.0,
                               "waist_position_mm": 0.0, "m2": 1.0, "polarization": {"kind": "LINEAR", "angle_deg": 0.0}}}
    project = {"schema": "opensci.project", "project_schema_version": "2.0", "components": [source], "targets": [],
               "observations": [{"observation_id": "fpa", "pose": pose(0), "aperture": {"shape": "rectangle", "half_width_mm": 3, "half_height_mm": 2.5}}]}
    for name, (class_id, parameters, z) in PARTS.items():
        project = add_to_project(project, build_native_model(class_id, parameters), instance_id=name, position_mm=(0, 0, z))
    relay = PARTS["RELAY"][2]
    return {**project, "configurations": [
        {"configuration_id": cid, "component_poses": [{"instance_id": "RELAY", "nominal_pose": pose(relay + shift)}]}
        for cid, shift in RELAY_SHIFTS.items()]}


REQUEST = {
    "interface": {
        "observation_id": "fpa",
        "cold_stop": {"surface_id": "COLDSTOP/stop", "opening_diameter_mm": 3.6, "opening_tolerance_mm": [0.05, 0.10], "axial_tolerance_mm": 0.05},
        "cold_shield_height": {"value_mm": 10.8, "datum": "COLD_STOP", "tolerance_mm": 0.2},
        "layers": [{"role": "WINDOW", "surface_ids": ["WINDOW/S1", "WINDOW/S2"]}],
        "detector": {"pixel_pitch_mm": [0.015, 0.015], "pixel_count": [320, 256]},
    },
    "wavelength_nm": WAVELENGTH_NM,
    "stop_surface_id": "STOP/stop",
    "convergence_absolute": 0.002,
}


def main():
    reply = json_api.cold_stop(build_project(), REQUEST)
    if not reply["ok"]:
        raise SystemExit(reply["error"])
    analysis = reply["analysis"]
    for quantity in analysis["quantities"]:
        value = quantity["value"]
        print(f"{quantity['quantity_id']:48} {quantity['reason'] if value is None else f'{value:.4f}'} {quantity['unit']}")
    print("worst configuration:", analysis["arrays"]["across_configurations"]["worst_configuration"])


if __name__ == "__main__":
    main()
