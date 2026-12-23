"""Original public lens for sensor-imaging tests: a cemented glass doublet and a polymer asphere of order 16 behind one stop.

It is a test object, not a product design: f = 20 mm, about f/2.9, 10 degrees half field. The glass and polymer data are published
Sellmeier coefficients for N-BK7, N-SF5 type glass and PMMA. Tilt or decentre of one component gives a genuinely asymmetric assembly.
"""

from __future__ import annotations

import math

CROWN = ((1.03961212, 0.231792344, 1.01046945), (0.00600069867, 0.0200179144, 103.560653))
FLINT = ((1.52481889, 0.187085527, 1.42729015), (0.011254756, 0.0588995392, 129.141675))
POLYMER = ((1.1819,), (0.011313,))
#: Curvatures (1/mm), gaps (mm) and even coefficients A4 to A16 of the polymer faces.
OPTIMIZED = {
    "stop_gap": 11.0, "air_gap": 6.26284, "back": 10.557, "c1": 0.102031, "c2": -0.0521259, "c3": 0.0299909, "c4": 0.106054, "c5": 0.0493405,
    "a4": (8.35554e-05, -3.94055e-06, -6e-08, -6e-10, -6e-12, -6e-14, -6e-16),
    "a5": (0.0006, -6e-06, -3.54696e-08, 6e-10, 6e-12, 6e-14, 6e-16),
}
#: Published lines and an arbitrary weighting.
LINES = ((486.13, 0.25), (587.56, 0.5), (656.27, 0.25))


def _material(name, law, absorption):
    b, c = law
    return {"material_id": name, "kind": "sellmeier", "valid_wavelength_nm": [450, 700], "b": list(b), "c_um2": list(c),
            "absorption_coefficient_per_mm": absorption}


def _face(name, z, curvature, before, after, radius, coefficients=()):
    return {"surface_id": name, "geometry": "sag", "origin_mm": [0, 0, z], "normal": [0, 0, 1], "u_axis": [1, 0, 0],
            "curvature_per_mm": curvature, "conic": 0.0, "aspheric_coefficients": list(coefficients),
            "aperture": {"shape": "circle", "radius_mm": radius}, "medium_negative": before, "medium_positive": after,
            "interaction": {"kind": "refract"}}


def _pose(x=0.0, y=0.0, z=0.0, tilt_x_deg=0.0, tilt_y_deg=0.0):
    a, b = math.radians(tilt_x_deg) / 2, math.radians(tilt_y_deg) / 2
    q = [math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a) * math.sin(b)]
    return {"position_mm": [x, y, z], "quaternion_wxyz": q}


def objective(*, polymer=None, doublet=None, absorption=0.0, stop_radius=3.5, obstruction=0.0, sensor_z=None, extra=(), rear_radius=6.0):
    """Engine request. ``polymer`` and ``doublet`` are pose keywords about each component's front vertex."""

    x = OPTIMIZED
    stop = {"surface_id": "stop", "geometry": "plane", "origin_mm": [0, 0, 0], "normal": [0, 0, 1],
            "aperture": {"shape": "circle", "radius_mm": stop_radius, "obstruction_radius_mm": obstruction},
            "interaction": {"kind": "aperture_stop"}}
    z1 = x["stop_gap"]
    z2 = z1 + 5.0 + x["air_gap"]
    image = z2 + 3.0 + x["back"] if sensor_z is None else sensor_z
    components = [
        {"instance_id": "stop", "surfaces": [stop]},
        {"instance_id": "doublet", "pose": _pose(z=z1, **(doublet or {})), "surfaces": [
            _face("front", 0.0, x["c1"], "air", "crown", 5.2), _face("cement", 3.5, x["c2"], "crown", "flint", 5.2),
            _face("back", 5.0, x["c3"], "flint", "air", 5.4)]},
        {"instance_id": "polymer", "pose": _pose(z=z2, **(polymer or {})), "surfaces": [
            _face("front", 0.0, x["c4"], "air", "polymer", 6.0, x["a4"]), _face("back", 3.0, x["c5"], "polymer", "air", rear_radius, x["a5"])]},
        *extra]
    return {"project": {
        "components": components,
        "materials": [_material("crown", CROWN, absorption), _material("flint", FLINT, absorption), _material("polymer", POLYMER, absorption)],
        "observations": [{"observation_id": "sensor", "pose": {"position_mm": [0, 0, image]},
                          "aperture": {"shape": "rectangle", "half_width_mm": 6, "half_height_mm": 6}}]}}


def asymmetric(**options):
    """The objective with its polymer element 0.03 mm off centre along x and tilted by 0.3 degrees about y."""

    return objective(polymer={"x": 0.03, "tilt_y_deg": 0.3}, **options)


def ask(*fields, samples=(65, 129), frequencies=(50.0,), shifts=(0.0,), lines=LINES, mtf=0.005, illumination=0.01, **options):
    """A sensor-imaging request. Each field is ``(angle, azimuth)`` in degrees."""

    return {"observation_id": "sensor", "spectrum": [{"wavelength_nm": nm, "weight": weight} for nm, weight in lines],
            "reference_wavelength_nm": 587.56, "optical_axis": [0, 0, 1],
            "fields": [{"field_id": f"{angle:g}/{azimuth:g}", "angle_deg": angle, "azimuth_deg": azimuth} for angle, azimuth in fields],
            "frequencies_cyc_per_mm": list(frequencies), "pupil_samples": list(samples), "sensor_shifts_mm": list(shifts),
            "convergence": {"mtf_absolute": mtf, "relative_illumination_absolute": illumination}, **options}
