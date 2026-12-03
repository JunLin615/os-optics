"""System-level evidence of the modulator analysis (``MODULATOR_FIELD``) through the normal entry points.

    python scripts/modulator_system_evidence.py --workdir DIR [--scenario slm-vortex-fourier|dmd-diffraction-orders]

Each scenario builds a Project the way a user does -- a Gaussian source and an observation plane, a generic modulator
added with ``os-optics native build modulator.lcos_phase|modulator.dmd_tilt --into PROJECT``, its pattern written as a
``.npy`` file beside the Project and named in the component's ``modulator_pattern``, edits with ``os-optics project
update --ops`` -- saves it, runs it with ``os-optics project run`` and analyses the run with ``os-optics results
modulator RUN --device M --request FILE``. Every number the engine reports is printed beside a reference computed here
with numpy / scipy only (no engine code), and the script prints one JSON document.

``slm-vortex-fourier``: a 532 nm Gaussian beam (1/e^2 radius 0.5 mm, its waist on the device) at normal incidence on an
LCOS phase modulator of 1920 x 1200 pixels at 8 um (fill factor 0.9555, no stated reflectance) showing a charge +5
vortex ``5 atan2(y, x)`` (row 0 at +Y); the back focal plane of an ideal f = 100 mm lens: the ring diameter against the
Hankel integral ``E(rho) ~ int exp(-r^2/w^2) J_5(2 pi r rho / (lambda f)) r dr``, the signed winding of the focal
field's phase (+5, and -5 for the reversed vortex), a blazed 8-pixel ramp rising along +X (first order at
``u = +lambda f / (8 pitch)``) and its reverse; the run reopened from ``RUN/project.json`` and run again; the device
switched to the internal test catalog's LCOS with ``set_component_product``.

``dmd-diffraction-orders``: a 532 nm Gaussian beam (0.2 mm, waist on the device) on a micromirror array of 1920 x 1080
mirrors at 7.56 um (fill factor 0.92, mirror reflectance 0.88, +/-12 deg about the in-plane 45 deg diagonal), lit at
24 deg along the diagonal so that the on mirrors send it along the device normal: all on and all off against the law of
reflection about the Rodrigues-rotated mirror normals (run arrivals and the strongest lattice order); stripes of 8
columns (4 on, 4 off): order directions against the grating equation and order powers against a plane-wave array factor
x tilted-mirror envelope, each mirror state sending out the power its mirrors receive; an observation plane's active area
(radius 9 mm, 3 m away: about ten Rayleigh ranges of the beam, the far field the collection's projection needs) moved
across the strongest order (collected power), and the same angular size 100 mm away (inside the Rayleigh range: its
collected power out of the model's domain, beside an independent Gaussian-propagation estimate); an absorbing plane put between them (refused); the mirror reflectance removed (absolute powers
bounded, relative ones unchanged); the run reopened and run again; the device switched to the test catalog's DMD.

The devices are generic test devices; the catalog is the repository's internal test catalog
(``tests/fixtures/catalog/test_modulators.v3_7.json``). ``tests/test_modulator_system.py`` runs both scenarios and
asserts the tolerances.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import integrate, optimize, special

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "tests" / "fixtures" / "catalog" / "test_modulators.v3_7.json"
CATALOG_VERSION = "2000-01-01.1"
SLM_SKU = "OS-OPT-TEST-SLM-1920X1200-8UM"
DMD_SKU = "OS-OPT-TEST-DMD-1920X1080-7P56UM"
WAVELENGTH_NM = 532.0
POWER_W = 0.001
DEVICE = "M"
#: The catalog devices' values as native parameters (the same physics; the drawn body may differ).
SLM_PARAMETERS = {"pixel_count": [1920, 1200], "pitch_um": "8", "fill_factor": "0.9555", "modulated_polarization_angle_deg": "0",
                  "width_mm": "17", "height_mm": "11", "thickness_mm": "2", "model_id": "slm",
                  "phase_responses": [{"kind": "LINEAR", "wavelength_nm": w, "levels": 256, "stroke_rad": s, "data_kind": "ASSUMED",
                                       "source": "Synthetic test fixture value"} for w, s in (("450", "7.5"), ("532", "6.5"), ("808", "4.25"))]}
DMD_PARAMETERS = {"pixel_count": [1920, 1080], "pitch_um": "7.56", "fill_factor": "0.92", "mirror_reflectance": "0.88",
                  "on_tilt_deg": "12", "off_tilt_deg": "-12", "tilt_axis_angle_deg": "45",
                  "width_mm": "16", "height_mm": "10", "thickness_mm": "3", "model_id": "dmd"}
#: The DMD collection plane: in the far field of the 0.2 mm beam on the device (Rayleigh range about 236 mm, 283 mm along
#: the stretched footprint), and the same angular size of active area 100 mm away, inside it.
COLLECT_DISTANCE_MM = 3000.0
COLLECT_RADIUS_MM = 9.0
NEAR_DISTANCE_MM = 100.0
#: Vacuum around the elements: the wavelength in the medium is the vacuum wavelength (the references assume index 1).
VACUUM = {"pressure_pa": "0"}


# ------------------------------------------------------------------------------------------------ command line


def cli(*args: Any) -> tuple[int, Any]:
    """Run ``os-optics ARGS`` in this process: ``(exit code, its JSON output, or the text when it is not JSON)``."""

    from os_optics.cli import main

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main([str(a) for a in args])
    text = out.getvalue()
    try:
        return code, json.loads(text)
    except ValueError:
        return code, text


def must(code_doc: tuple[int, Any], what: str, expected: int = 0) -> Any:
    code, doc = code_doc
    if code != expected:
        raise RuntimeError(f"{what}: exit {code}, expected {expected}: {json.dumps(doc)[:2000] if not isinstance(doc, str) else doc[:2000]}")
    return doc


def write_json(path: Path, value: Any) -> Path:
    path.write_text(json.dumps(value, indent=1), encoding="utf-8")
    return path


def npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def show_pattern(project: Path, name: str, array: np.ndarray, content: str) -> dict[str, Any]:
    """Write ``array`` beside ``project`` as ``name`` and make it the pattern the device shows (the component's
    ``modulator_pattern``)."""

    data = npy(array)
    (project.parent / name).write_bytes(data)
    return show(project, {"kind": "FILE", "content": content, "file_name": name, "sha256": hashlib.sha256(data).hexdigest()})


def show(project: Path, pattern: dict[str, Any]) -> dict[str, Any]:
    doc = json.loads(project.read_text(encoding="utf-8"))
    (device,) = [c for c in doc["components"] if c["instance_id"] == DEVICE]
    device["modulator_pattern"] = pattern
    write_json(project, doc)
    return pattern


def run(project: Path, out_dir: Path) -> dict[str, Any]:
    must(cli("project", "run", project, "--out-dir", out_dir, "--progress", "none", "--catalog", CATALOG), f"project run {project}")
    return json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))


def analyse(run_dir: Path, request: dict[str, Any], expected: int = 0) -> Any:
    path = write_json(run_dir.parent / "modulator_request.json", request)
    return must(cli("results", "modulator", run_dir, "--device", DEVICE, "--request", path), f"results modulator {run_dir}", expected)


def update(project: Path, ops: list[dict[str, Any]], out: Path) -> None:
    path = write_json(project.parent / "ops.json", ops)
    must(cli("project", "update", project, "--ops", path, "-o", out), f"project update {project}")


def source(position: np.ndarray, direction: np.ndarray, waist_mm: float, waist_position_mm: float) -> dict[str, Any]:
    return {"instance_id": "SRC", "optical_role": "source", "custom_part": {"custom_part_key": "evidence-laser", "description": "Evidence laser."},
            "nominal_pose": {"position_mm": [float(v) for v in position], "quaternion_wxyz": list(quaternion_z_to(direction))},
            "source_model": {"model_kind": "GAUSSIAN_BEAM", "wavelength_nm": WAVELENGTH_NM, "power_w": POWER_W, "waist_radius_mm": waist_mm,
                             "waist_position_mm": waist_position_mm, "m2": 1.0, "polarization": {"kind": "LINEAR", "angle_deg": 0.0}}}


def observation(observation_id: str, position: np.ndarray, normal: np.ndarray, radius_mm: float, *, absorbing: bool = False) -> dict[str, Any]:
    plane: dict[str, Any] = {"observation_id": observation_id,
                             "pose": {"position_mm": [float(v) for v in position], "quaternion_wxyz": list(quaternion_z_to(normal))},
                             "aperture": {"shape": "circle", "radius_mm": radius_mm}}
    if absorbing:
        plane["absorbing"] = True
    return plane


def new_project(directory: Path, components: list[dict[str, Any]], observations: list[dict[str, Any]], class_id: str,
                parameters: dict[str, Any]) -> Path:
    """A Project file with the source and planes, and the native modulator added at the origin facing +Z."""

    directory.mkdir(parents=True, exist_ok=True)
    project = write_json(directory / "project.json", {"schema": "opensci.project", "project_schema_version": "2.0", "environment": VACUUM,
                                                       "components": components, "observations": observations, "targets": []})
    params = write_json(directory / "native_params.json", parameters)
    must(cli("native", "build", class_id, "--params-json", params, "--into", project, "--instance-id", DEVICE, "--position", "0,0,0"),
         f"native build {class_id}")
    return project


# ------------------------------------------------------------------------------------------------ geometry (independent)


def quaternion_z_to(direction: np.ndarray) -> tuple[float, float, float, float]:
    """The rotation (w, x, y, z) taking +Z to ``direction`` about the axis perpendicular to both."""

    d = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    axis = np.cross([0.0, 0.0, 1.0], d)
    s, c = float(np.linalg.norm(axis)), float(d[2])
    if s < 1e-15:
        return (1.0, 0.0, 0.0, 0.0) if c > 0 else (0.0, 1.0, 0.0, 0.0)
    half = 0.5 * math.atan2(s, c)
    return (math.cos(half), *(float(v) for v in math.sin(half) * axis / s))


def rotate(q: tuple[float, float, float, float], v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    u = np.array([x, y, z])
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def reflect(d: np.ndarray, n: np.ndarray) -> np.ndarray:
    return d - 2.0 * float(np.dot(d, n)) * n


def tilted_normal(tilt_deg: float, axis_deg: float) -> np.ndarray:
    """The face normal +Z turned by ``tilt_deg`` about the in-plane axis at ``axis_deg`` from +X (Rodrigues)."""

    t, a = math.radians(tilt_deg), math.radians(axis_deg)
    axis, n = np.array([math.cos(a), math.sin(a), 0.0]), np.array([0.0, 0.0, 1.0])
    return n * math.cos(t) + np.cross(axis, n) * math.sin(t) + axis * float(np.dot(axis, n)) * (1.0 - math.cos(t))


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.atan2(float(np.linalg.norm(np.cross(a, b))), float(np.dot(a, b))))


# ------------------------------------------------------------------------------------------------ references (independent)


def hankel_ring_diameter_um(w_mm: float, wavelength_nm: float, f_mm: float, charge: int) -> float:
    """The diameter of the brightest ring of a charge-``charge`` vortex Gaussian ``exp(-r^2/w^2) exp(i l phi)`` in the back
    focal plane: the maximum of ``|int_0^inf exp(-r^2/w^2) J_l(2 pi r rho / (lambda f)) r dr|^2`` over rho."""

    scale = 2.0 * math.pi / (wavelength_nm * 1e-6 * f_mm)

    def minus_irradiance(rho: float) -> float:
        value, _ = integrate.quad(lambda r: math.exp(-(r / w_mm) ** 2) * special.jv(abs(charge), scale * r * rho) * r, 0.0, 6.0 * w_mm, limit=400)
        return -value * value

    rhos = np.linspace(0.01, 0.2, 191)
    start = float(rhos[int(np.argmin([minus_irradiance(r) for r in rhos]))])
    best = optimize.minimize_scalar(minus_irradiance, bounds=(start - 0.002, start + 0.002), method="bounded", options={"xatol": 1e-9})
    return 2.0 * float(best.x) * 1000.0


def dmd_orders_reference(d_in: np.ndarray, n_on: np.ndarray, n_off: np.ndarray, pitch_mm: float, fill: float, wavelength_nm: float,
                         states: np.ndarray) -> dict[tuple[int, int], float]:
    """Relative powers of the orders of a micromirror array showing ``states`` (one period of columns, every row alike) to a
    plane wave along ``d_in``, the plane-wave limit of the scalar model: order ``(p, q)`` at ``alpha_0 + p lambda / (P
    pitch)``, ``beta_0 + q lambda / pitch`` (``alpha_0, beta_0`` the flat face's reflection); amplitude ``sum_j E_s(j)
    exp(-i k (alpha - alpha_0) x_j)`` with ``E_s = sinc(a (alpha - alpha_s) / lambda) sinc(a (beta - beta_s) / lambda)``,
    ``a = pitch sqrt(fill)``, ``(alpha_s, beta_s)`` the reflection about the state's mirror normal; the flux conserved per
    state: the sum over each state's mirrors alone (``A_s``) is scaled so that ``sum gamma |A_s|^2`` over the propagating
    orders is ``fill x`` its share of the mirrors (a tilted mirror sends out the power it receives, whichever direction it
    leaves in); power ``gamma |A_on + A_off|^2`` normalized so the propagating orders hold ``fill``."""

    lam = wavelength_nm * 1e-6
    period = states.size
    a = pitch_mm * math.sqrt(fill)
    spec, on, off = reflect(d_in, np.array([0.0, 0.0, 1.0])), reflect(d_in, n_on), reflect(d_in, n_off)
    gx, gy = lam / (period * pitch_mm), lam / pitch_mm
    pp = np.arange(-math.ceil(2.0 / gx) - 1, math.ceil(2.0 / gx) + 2)
    qq = np.arange(-math.ceil(2.0 / gy) - 1, math.ceil(2.0 / gy) + 2)
    p, q = np.meshgrid(pp, qq)
    alpha, beta = spec[0] + p * gx, spec[1] + q * gy
    gamma2 = 1.0 - alpha * alpha - beta * beta
    x = np.arange(period) * pitch_mm
    gamma = np.where(gamma2 > 0.0, np.sqrt(np.maximum(gamma2, 0.0)), 0.0)
    amplitude = np.zeros(alpha.shape, dtype=complex)
    for value, centre in ((1, on), (0, off)):
        mirrors = np.flatnonzero(np.asarray(states) == value)
        if mirrors.size == 0:
            continue
        envelope = np.sinc(a * (alpha - centre[0]) / lam) * np.sinc(a * (beta - centre[1]) / lam)
        alone = envelope * sum(np.exp(-2j * math.pi / lam * (alpha - spec[0]) * x[j]) for j in mirrors)
        amplitude += alone * math.sqrt(fill * mirrors.size / period / float(np.sum(gamma * np.abs(alone) ** 2)))
    weight = gamma * np.abs(amplitude) ** 2
    relative = fill * weight / weight.sum()
    return {(int(pi), int(qi)): float(r) for pi, qi, r in zip(p.ravel(), q.ravel(), relative.ravel()) if r > 0.0}


def rayleigh_range_mm(waist_mm: float, wavelength_nm: float) -> float:
    return math.pi * waist_mm * waist_mm / (wavelength_nm * 1e-6)


def gaussian_disk_fraction(waists_mm: tuple[float, float], wavelength_nm: float, distance_mm: float, radius_mm: float) -> float:
    """The fraction of a Gaussian beam (1/e^2 waist radii ``waists_mm`` along its two axes, the waists at the start)
    propagated ``distance_mm`` (Fresnel: ``w(L) = w0 sqrt(1 + (L / z_R)^2)`` per axis) that passes a centred disk of
    ``radius_mm``: a midpoint sum over the disk."""

    w = [w0 * math.sqrt(1.0 + (distance_mm / rayleigh_range_mm(w0, wavelength_nm)) ** 2) for w0 in waists_mm]
    t = (np.arange(1601) + 0.5) / 1601 * 2.0 * radius_mm - radius_mm
    x, y = np.meshgrid(t, t)
    irradiance = 2.0 / (math.pi * w[0] * w[1]) * np.exp(-2.0 * (x * x / (w[0] * w[0]) + y * y / (w[1] * w[1])))
    return float(np.sum(irradiance[x * x + y * y <= radius_mm * radius_mm])) * (t[1] - t[0]) ** 2


# ------------------------------------------------------------------------------------------------ reading the documents


def quantity(doc: dict[str, Any], quantity_id: str) -> dict[str, Any]:
    return next(q for q in doc["quantities"] if q["quantity_id"] == quantity_id)


def complex_map(entry: dict[str, Any]) -> np.ndarray:
    return np.asarray(entry["re"]) + 1j * np.asarray(entry["im"])


def peak_position(u: np.ndarray, values: np.ndarray) -> float:
    """The position of the largest of ``values`` on the grid ``u``, refined by the parabola through it and its neighbours."""

    i = int(np.argmax(values))
    if 0 < i < values.size - 1:
        a, b, c = values[i - 1], values[i], values[i + 1]
        return float(u[i] + 0.5 * (a - c) / (a - 2.0 * b + c) * (u[1] - u[0]))
    return float(u[i])


def winding(field: np.ndarray, centre: int, half: int) -> float:
    """The phase winding of ``field`` (rows v, columns u) around the square of half side ``half`` samples about
    ``(centre, centre)``, counter-clockwise in (u, v): the sum of the wrapped phase steps over 2 pi."""

    lo, hi = centre - half, centre + half
    loop = ([(lo, c) for c in range(lo, hi)] + [(r, hi) for r in range(lo, hi)] + [(hi, c) for c in range(hi, lo, -1)]
            + [(r, lo) for r in range(hi, lo, -1)])
    values = np.array([field[r, c] for r, c in loop] + [field[lo, lo]])
    steps = np.angle(values[1:] / values[:-1])
    return float(np.sum(steps) / (2.0 * math.pi))


def same_physics(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Two analysis documents report the same physics: the same quantities and arrays (their settings and run identity may
    name another run)."""

    return a["quantities"] == b["quantities"] and a["arrays"] == b["arrays"]


def power_lines(run_dir: Path) -> list[dict[str, Any]]:
    """The run's power ledger per source and wavelength (input, every sink, power at each monitor, residual)."""

    return must(cli("results", "power-budget", run_dir), f"results power-budget {run_dir}")["lines"]


def element_model(manifest: dict[str, Any]) -> dict[str, Any]:
    return next(m for m in manifest["element_models"] if m["instance_id"] == DEVICE)


# ------------------------------------------------------------------------------------------------ scenarios


def slm_vortex_fourier(workdir: Path) -> dict[str, Any]:
    """The LCOS scenario (module docstring)."""

    root = workdir / "slm-vortex-fourier"
    f_mm, w_mm, distance = 100.0, 0.5, 100.0
    nx, ny, pitch = 1920, 1200, 0.008
    x = (np.arange(nx) - 0.5 * (nx - 1)) * pitch
    y = (0.5 * (ny - 1) - np.arange(ny)) * pitch  # (row 0 at +Y)
    vortex = (5.0 * np.arctan2(y[:, None], x[None, :])).astype(np.float32)
    blaze = np.tile((2.0 * math.pi * (np.arange(nx) % 8) / 8.0).astype(np.float32), (ny, 1))
    components = [source(np.array([0.0, 0.0, distance]), np.array([0.0, 0.0, -1.0]), w_mm, distance)]
    planes = [observation("OUT", np.array([0.0, 0.0, 150.0]), np.array([0.0, 0.0, 1.0]), 50.0)]
    out: dict[str, Any] = {"wavelength_nm": WAVELENGTH_NM, "beam_radius_mm": w_mm, "focal_length_mm": f_mm, "pixel_count": [nx, ny], "pitch_um": 8.0}

    def project_with(name: str, pattern: np.ndarray) -> tuple[Path, Path]:
        project = new_project(root / name, components, planes, "modulator.lcos_phase", SLM_PARAMETERS)
        show_pattern(project, f"{name}.npy", pattern, "PHASE_RAD")
        return project, project.parent / "RUN"

    line = {"output": {"kind": "FOURIER_LENS", "focal_length_mm": f_mm, "half_extent_mm": [0.15, 0.0005], "samples": [1501, 3]}}
    square = {"output": {"kind": "FOURIER_LENS", "focal_length_mm": f_mm, "half_extent_mm": 0.15, "samples": 61}, "include_complex_field": True}

    def ring(run_dir: Path) -> tuple[float, dict[str, Any]]:
        doc = analyse(run_dir, line)
        focal = doc["arrays"]["focal_plane"]
        u, row = np.asarray(focal["u_mm"]), np.asarray(focal["relative_irradiance_per_mm2"])[1]
        middle = u.size // 2
        return (peak_position(u[middle:], row[middle:]) - peak_position(u[:middle + 1], row[:middle + 1])) * 1000.0, doc

    def wound(run_dir: Path) -> float:
        doc = analyse(run_dir, square)
        field = complex_map(doc["arrays"]["focal_plane"]["field_a"])[0]
        return winding(field, 30, 18)

    project, run_dir = project_with("vortex", vortex)
    manifest = run(project, run_dir)
    diameter, ring_doc = ring(run_dir)
    out["vortex"] = {"ring_diameter_um": diameter, "reference_ring_diameter_um": hankel_ring_diameter_um(w_mm, WAVELENGTH_NM, f_mm, 5),
                     "winding": wound(run_dir), "reference_winding": 5,
                     "delivered_relative_power": quantity(ring_doc, "delivered_relative_power")["value"],
                     "delivered_power_W": quantity(ring_doc, "delivered_power_W"), "settings": ring_doc["settings"],
                     "identity": ring_doc["identity"]["physical"]}
    out["vortex"]["relative_difference"] = out["vortex"]["ring_diameter_um"] / out["vortex"]["reference_ring_diameter_um"] - 1.0

    reversed_project, reversed_run = project_with("reversed", -vortex)
    run(reversed_project, reversed_run)
    out["reversed_vortex"] = {"winding": wound(reversed_run), "reference_winding": -5, "ring_diameter_um": ring(reversed_run)[0]}

    expected_u = WAVELENGTH_NM * 1e-6 * f_mm / (8 * pitch)
    blaze_line = {"output": {"kind": "FOURIER_LENS", "focal_length_mm": f_mm, "half_extent_mm": [1.2, 0.0005], "samples": [481, 3]}}
    for name, pattern, sign in (("blaze_rising_x", blaze, 1.0), ("blaze_falling_x", -blaze, -1.0)):
        blaze_project, blaze_run = project_with(name, pattern)
        run(blaze_project, blaze_run)
        doc = analyse(blaze_run, blaze_line)
        focal = doc["arrays"]["focal_plane"]
        u = np.asarray(focal["u_mm"])
        peak = float(u[int(np.argmax(np.asarray(focal["relative_irradiance_per_mm2"])[1]))])
        out[name] = {"first_order_u_mm": peak, "reference_u_mm": sign * expected_u, "focal_sample_mm": float(u[1] - u[0])}

    # reopened from the run directory and run again
    again = run(run_dir / "project.json", root / "vortex" / "RUN_AGAIN")
    rerun_diameter, rerun_doc = ring(root / "vortex" / "RUN_AGAIN")
    out["rerun"] = {"engine_input_hash_equal": again["engine_run"]["input_hash"] == manifest["engine_run"]["input_hash"],
                    "result_hash_equal": again["engine_run"]["result_hash"] == manifest["engine_run"]["result_hash"],
                    "analysis_identity_equal": rerun_doc["identity"]["physical"] == ring_doc["identity"]["physical"],
                    "analysis_equal": same_physics(rerun_doc, ring_doc), "ring_diameter_um": rerun_diameter}

    # the same instance switched to the test catalog's LCOS
    switched = project.parent / "catalog_project.json"
    update(project, [{"op": "set_component_product", "instance_id": DEVICE, "optical_sku": SLM_SKU, "catalog_version": CATALOG_VERSION}], switched)
    catalog_run = project.parent / "RUN_CATALOG"
    catalog_manifest = run(switched, catalog_run)
    _, catalog_doc = ring(catalog_run)
    out["catalog_switch"] = {"analysis_equal": same_physics(catalog_doc, ring_doc),
                             "power_budget_equal": power_lines(catalog_run) == power_lines(run_dir),
                             "declared": {"element_model": element_model(manifest), "simulated_parts": manifest["simulated_parts"],
                                          "status": manifest["status"]},
                             "catalog": {"element_model": element_model(catalog_manifest), "simulated_parts": catalog_manifest["simulated_parts"],
                                         "status": catalog_manifest["status"]}}
    return out


def dmd_diffraction_orders(workdir: Path) -> dict[str, Any]:
    """The DMD scenario (module docstring)."""

    root = workdir / "dmd-diffraction-orders"
    pitch, fill, reflectance, period = 0.00756, 0.92, 0.88, 8
    n_on, n_off = tilted_normal(12.0, 45.0), tilted_normal(-12.0, 45.0)
    normal = np.array([0.0, 0.0, 1.0])
    d_in = reflect(normal, n_on)  # (the direction whose reflection about the on normal is the device normal)
    distance = 100.0
    components = [source(-distance * d_in, d_in, 0.2, distance)]
    planes = [observation("OUT", np.array([0.0, 0.0, 60.0]), normal, 100.0)]
    project = new_project(root, components, planes, "modulator.dmd_tilt", DMD_PARAMETERS)
    lam = WAVELENGTH_NM * 1e-6
    spec = reflect(d_in, normal)
    out: dict[str, Any] = {"wavelength_nm": WAVELENGTH_NM, "incidence_deg": angle_deg(-d_in, normal), "beam_radius_mm": 0.2,
                           "reference_direction": {"engine": None, "reference": [float(spec[0]), float(spec[1])],
                                                   "flat_reflection_deg": angle_deg(spec, normal)}}
    lattice = {"output": {"kind": "ORDERS", "period_px": [1, 1], "max_order": 5}}
    for name, value, n_state in (("all_on", "1", n_on), ("all_off", "0", n_off)):
        show(project, {"kind": "UNIFORM", "content": "BINARY", "value": value})
        run_dir = root / f"RUN_{name}"
        run(project, run_dir)
        monitor = must(cli("results", "monitor", run_dir, "OUT"), "results monitor")
        # (the plane also sees the incoming beam on its way to the device; the device returns along +z)
        (arrival,) = [a for a in monitor["arrivals"] if a["beam"]["direction"][2] > 0.0]
        direction = np.asarray(arrival["beam"]["direction"], dtype=float)
        expected = reflect(d_in, n_state)
        doc = analyse(run_dir, lattice)
        rows = doc["arrays"]["orders"]["rows"]
        strongest = max(rows, key=lambda r: r["relative_power"])
        nearest = (round((expected[0] - spec[0]) / (lam / pitch)), round((expected[1] - spec[1]) / (lam / pitch)))
        out[name] = {"run_direction": direction.tolist(), "reference_direction": expected.tolist(),
                     "run_power_W": arrival["beam"]["power_W"], "run_power_upper_bound_W": arrival.get("power_upper_bound_W"),
                     "angle_to_reference_deg": angle_deg(direction, expected), "angle_from_normal_deg": angle_deg(direction, normal),
                     "strongest_lattice_order": [strongest["p"], strongest["q"]], "nearest_lattice_order": list(nearest),
                     "strongest_order_relative_power": strongest["relative_power"]}
        out["reference_direction"]["engine"] = doc["arrays"]["summary"]["reference_direction"][:2]

    # stripes of 8 columns, 4 on and 4 off
    states = (np.arange(period) < period // 2).astype(np.uint8)
    show_pattern(project, "stripes.npy", np.tile(np.tile(states, 1920 // period), (1080, 1)), "BINARY")
    run_dir = root / "RUN"
    manifest = run(project, run_dir)
    orders_request = {"output": {"kind": "ORDERS", "period_px": [period, 1], "max_order": [40, 6]}}
    orders = analyse(run_dir, orders_request)
    reference = dmd_orders_reference(d_in, n_on, n_off, pitch, fill, WAVELENGTH_NM, states)
    rows = {(r["p"], r["q"]): r for r in orders["arrays"]["orders"]["rows"]}
    top = sorted(reference, key=lambda k: -reference[k])[:10]
    out["orders"] = {"rows": [{"p": p, "q": q, "relative_power": rows[(p, q)]["relative_power"], "reference": reference[(p, q)],
                               "alpha": rows[(p, q)]["alpha"], "beta": rows[(p, q)]["beta"],
                               "grating_alpha": float(spec[0] + p * lam / (period * pitch)), "grating_beta": float(spec[1] + q * lam / pitch)}
                              for p, q in top],
                     "incident_power_on_array_W": quantity(orders, "incident_power_on_array_W"),
                     "table_relative_power": quantity(orders, "table_relative_power")["value"],
                     "table_power_W": quantity(orders, "table_power_W")}

    # an observation plane's active area moved across the strongest order, in the far field of the beam on the device
    p0, q0 = top[0]
    o = np.array([spec[0] + p0 * lam / (period * pitch), spec[1] + q0 * lam / pitch, 0.0])
    o[2] = math.sqrt(1.0 - o[0] ** 2 - o[1] ** 2)
    u_axis = rotate(quaternion_z_to(o), np.array([1.0, 0.0, 0.0]))
    collection = {"output": {"kind": "COLLECTION", "observation_id": "C"}}
    centre = COLLECT_DISTANCE_MM * o
    spacing = COLLECT_DISTANCE_MM * lam / (period * pitch)
    with_plane = root / "collect.json"
    update(project, [{"op": "add_observation", "observation": observation("C", centre, o, COLLECT_RADIUS_MM)}], with_plane)
    scan = []
    for shift in (0.0, 0.25 * spacing, 0.5 * spacing, 0.75 * spacing, spacing):
        moved = root / "collect_moved.json"
        update(with_plane, [{"op": "set_observation_pose", "observation_id": "C", "position_mm": [float(v) for v in centre + shift * u_axis]}], moved)
        scan_run = root / "RUN_COLLECT"
        run(moved, scan_run)
        doc = analyse(scan_run, collection)
        scan.append({"shift_mm": shift, "collected_relative_power": quantity(doc, "collected_relative_power"),
                     "collected_power_W": quantity(doc, "collected_power_W"), "far_field": doc["arrays"]["collection"]["far_field"]})
    # the same area's angular size 100 mm away: inside the beam's Rayleigh range, where projecting directions is not valid
    near = root / "collect_near.json"
    near_radius = COLLECT_RADIUS_MM * NEAR_DISTANCE_MM / COLLECT_DISTANCE_MM
    update(project, [{"op": "add_observation", "observation": observation("C", NEAR_DISTANCE_MM * o, o, near_radius)}], near)
    run(near, root / "RUN_NEAR")
    near_doc = analyse(root / "RUN_NEAR", collection)
    gamma_in = abs(float(d_in[2]))
    out["collection"] = {"order": [p0, q0], "order_relative_power": rows[(p0, q0)]["relative_power"],
                         "next_order_relative_power": rows[(p0 + 1, q0)]["relative_power"], "order_spacing_mm": spacing,
                         "aperture_radius_mm": COLLECT_RADIUS_MM, "distance_mm": COLLECT_DISTANCE_MM,
                         "rayleigh_range_mm": rayleigh_range_mm(0.2 * float(o[2]) / gamma_in, WAVELENGTH_NM), "scan": scan,
                         "near": {"distance_mm": NEAR_DISTANCE_MM, "aperture_radius_mm": near_radius,
                                  "collected_relative_power": quantity(near_doc, "collected_relative_power"),
                                  "collected_power_W": quantity(near_doc, "collected_power_W"),
                                  "far_field": near_doc["arrays"]["collection"]["far_field"],
                                  "independent_gaussian_estimate": rows[(p0, q0)]["relative_power"] * gaussian_disk_fraction(
                                      (0.2 * float(o[2]) / gamma_in, 0.2), WAVELENGTH_NM, NEAR_DISTANCE_MM, near_radius)}}
    blocked = root / "collect_blocked.json"
    update(with_plane, [{"op": "add_observation", "observation": observation("B", 0.5 * centre, o, 50.0, absorbing=True)}], blocked)
    run(blocked, root / "RUN_BLOCKED")
    refusal = analyse(root / "RUN_BLOCKED", collection, expected=1)
    out["collection"]["obstructed"] = refusal["error"]

    # the mirror reflectance removed
    doc = json.loads(project.read_text(encoding="utf-8"))
    (declared,) = [m for m in doc["optical_models"] if m["model_id"] == "dmd"]
    model = {k: v for k, v in declared["model"].items() if k != "mirror_reflectance"}
    unstated = root / "no_reflectance.json"
    update(project, [{"op": "update_optical_model", "model_id": "dmd", "changes": {"model": model}}], unstated)
    run(unstated, root / "RUN_NO_REFLECTANCE")
    bare = analyse(root / "RUN_NO_REFLECTANCE", orders_request)
    out["reflectance_removed"] = {"relative_equal": [r["relative_power"] for r in bare["arrays"]["orders"]["rows"]]
                                  == [r["relative_power"] for r in orders["arrays"]["orders"]["rows"]],
                                  "table_power_W": quantity(bare, "table_power_W"),
                                  "with_reflectance_table_power_W": quantity(orders, "table_power_W")}

    # reopened from the run directory and run again
    again = run(run_dir / "project.json", root / "RUN_AGAIN")
    rerun = analyse(root / "RUN_AGAIN", orders_request)
    out["rerun"] = {"engine_input_hash_equal": again["engine_run"]["input_hash"] == manifest["engine_run"]["input_hash"],
                    "result_hash_equal": again["engine_run"]["result_hash"] == manifest["engine_run"]["result_hash"],
                    "analysis_identity_equal": rerun["identity"]["physical"] == orders["identity"]["physical"],
                    "analysis_equal": same_physics(rerun, orders)}

    # the same instance switched to the test catalog's DMD
    switched = root / "catalog_project.json"
    update(project, [{"op": "set_component_product", "instance_id": DEVICE, "optical_sku": DMD_SKU, "catalog_version": CATALOG_VERSION}], switched)
    catalog_manifest = run(switched, root / "RUN_CATALOG")
    catalog_doc = analyse(root / "RUN_CATALOG", orders_request)
    out["catalog_switch"] = {"analysis_equal": same_physics(catalog_doc, orders),
                             "power_budget_equal": power_lines(root / "RUN_CATALOG") == power_lines(run_dir),
                             "declared": {"element_model": element_model(manifest), "simulated_parts": manifest["simulated_parts"],
                                          "status": manifest["status"]},
                             "catalog": {"element_model": element_model(catalog_manifest), "simulated_parts": catalog_manifest["simulated_parts"],
                                         "status": catalog_manifest["status"]}}
    return out


SCENARIOS = {"slm-vortex-fourier": slm_vortex_fourier, "dmd-diffraction-orders": dmd_diffraction_orders}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workdir", required=True, help="a directory for the Projects and runs (created)")
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), action="append", help="one scenario (repeat); default: both")
    args = parser.parse_args(argv)
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    results = {name: SCENARIOS[name](workdir) for name in (args.scenario or SCENARIOS)}
    json.dump(results, sys.stdout, indent=1, default=float)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
