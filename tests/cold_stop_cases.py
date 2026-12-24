"""Infrared trains with a cold stop whose exit pupil follows from geometry alone."""

from __future__ import annotations

COLD = "dewar/opening"
SILICON = 3.4


def plane(name, z, radius, **options):
    return {"surface_id": name, "geometry": "plane", "origin_mm": [0, 0, z], "normal": [0, 0, 1],
            "aperture": {"shape": "circle", "radius_mm": radius}, "interaction": {"kind": "aperture_stop"}, **options}


def face(name, z, radius, before, after, curvature=0.0):
    return {**plane(name, z, radius), "geometry": "sag", "u_axis": [1, 0, 0], "curvature_per_mm": curvature, "conic": 0.0, "aspheric_coefficients": [],
            "medium_negative": before, "medium_positive": after, "interaction": {"kind": "refract"}}


def dewar(*, stop_z=-40.0, stop_diameter=10.0, cold_z=-19.1, opening=4.8, window=None, layers=(), extra=(), lens=()):
    """A stop, optional lens and window faces, a cold stop and the detector at z = 0. ``window`` is ``(front z, thickness)``."""

    components = [{"instance_id": "lens", "surfaces": [plane("stop", stop_z, 0.5 * stop_diameter), *lens]},
                  {"instance_id": "dewar", "surfaces": [plane("opening", cold_z, 0.5 * opening), *extra]}]
    if window is not None:
        front, thickness = window
        components.append({"instance_id": "window", "surfaces": [face("front", front, 9.0, "air", "silicon"),
                                                                 face("back", front + thickness, 9.0, "silicon", "air")]})
    return {"project": {
        "components": [*components, *layers],
        "materials": [{"material_id": "silicon", "kind": "constant", "refractive_index": SILICON, "valid_wavelength_nm": [3000, 5000]}],
        "observations": [{"observation_id": "fpa", "aperture": {"shape": "rectangle", "half_width_mm": 6, "half_height_mm": 6}}]}}


def ask(*, cold=None, interface=None, **options):
    return {"interface": {"observation_id": "fpa", "cold_stop": {"surface_id": COLD, **(cold or {})}, **(interface or {})},
            "wavelength_nm": 4000.0, **options}
