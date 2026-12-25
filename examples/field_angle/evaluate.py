"""Evaluate a lens at stated field angles by turning its source, and compare each image height with ``f tan(theta)``.

Run ``python examples/field_angle/evaluate.py`` from a checkout. It reuses the lens of the sensor-imaging example. A field
angle is the source turned about the axis across the beam. The source is moved across as well, so that its axis passes
the centre of the aperture stop and the beam's central ray is the chief ray. A ``position_u_mm`` target reads where that
ray meets the image plane. The plane's aperture is set wide enough that no off-axis beam misses it.
"""

import json
import math
import sys
from pathlib import Path

from os_optics.local import json_api

LENS = Path(__file__).resolve().parents[1] / "sensor_imaging" / "project.json"
FIELDS_DEG = (0.0, 5.0, 10.0)
STOP_Z_MM = 0.0  # the doublet's aperture stop; nothing comes before it, so it is also the entrance pupil
SOURCE_Z_MM = -20.0
PLANE_HALF_WIDTH_MM = 6.0


def at_field(lens, angle_deg):
    """The Project with its source turned by ``angle_deg`` about y, aimed through the stop centre."""

    project = json.loads(json.dumps(lens))
    source = next(c for c in project["components"] if c["optical_role"] == "source")
    half = math.radians(angle_deg) / 2
    source["nominal_pose"] = {
        "position_mm": [-(STOP_Z_MM - SOURCE_Z_MM) * math.tan(math.radians(angle_deg)), 0.0, SOURCE_Z_MM],
        "quaternion_wxyz": [math.cos(half), 0.0, math.sin(half), 0.0],
    }
    plane = project["observations"][0]
    plane["aperture"] = {"shape": "rectangle", "half_width_mm": PLANE_HALF_WIDTH_MM, "half_height_mm": PLANE_HALF_WIDTH_MM}
    project["targets"] = [{"target_id": "image_height", "observation_id": plane["observation_id"], "metric": "position_u_mm",
                           "unit": "mm", "target_value": 0.0, "tolerance_abs": PLANE_HALF_WIDTH_MM}]
    return project


def image_height(project):
    """The chief-ray image height in mm, or the issue codes that say why there is none."""

    reply = json_api.evaluate_project(project, outputs=["requirements"])
    if not reply["ok"]:
        sys.exit(json.dumps(reply["error"], indent=2))
    (target,) = reply["targets"]
    return target["value"], [issue["code"] for issue in reply["issues"]]


def main():
    lens = json.loads(LENS.read_text(encoding="utf-8"))
    focal_length = json_api.sensor_imaging(lens, {
        "observation_id": "sensor", "spectrum": [{"wavelength_nm": 587.56, "weight": 1.0}], "reference_wavelength_nm": 587.56,
        "fields": [{"field_id": "axis", "angle_deg": 0}], "frequencies_cyc_per_mm": [50], "pupil_samples": [33],
    })["focal_length"]["value"]
    axis, _ = image_height(at_field(lens, 0.0))
    print(f"focal length {focal_length:.4f} mm  axial image point u = {axis:.4f} mm")
    for angle in FIELDS_DEG[1:]:
        height, issues = image_height(at_field(lens, angle))
        if height is None:
            sys.exit(f"{angle} deg: no image height ({', '.join(issues)})")
        ideal = focal_length * math.tan(math.radians(angle))
        print(f"{angle:>4} deg  height {height - axis:.4f} mm  f tan(theta) {ideal:.4f} mm  "
              f"distortion {(height - axis - ideal) / ideal:+.4%}")


if __name__ == "__main__":
    main()
