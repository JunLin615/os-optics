"""The ``MODULATOR_FIELD`` analysis of a run: a placed modulator resolved by its instance id, the run's light on it, and the
analysis document (``RunResults.modulator_field``, ``os-optics results modulator``, ``json_api.run_results`` kind
``modulator``).

The kernel (``results/modulator_field.py``) computes; this module wires it to a run:

* **The device** is the compiled element of the run: the run's Engine request (``engine_request.json``) is lowered again
  (``scene.lower.lower_scene``) with the run's pattern store (the ``.npy`` files beside it, by SHA-256), and the
  component's ``modulator`` surface gives the device (``ModulatorG``: grid, pitch, fill factor, response or tilts, whichever
  the Project declared or its catalog product carried -- they lower to the same element), its pose (the surface's origin
  and axes: device +X, +Y, +Z) and its pattern (the uniform value, or the array of the store with its own dtype).
* **The light on it** comes from tracing the run's request again in-process (as ``results imaging`` does; the run's
  files, result and hashes are untouched): every ``SurfaceHit`` of the trace on the device's face, the beam state there
  before its clear aperture acts, is one TEM00 beam, taken into the device frame (position, direction, Gaussian radii and
  curvatures along the beam's own axes, the Jones vector projected on the device's x / y, power). A beam whose power the
  run does not know is a bound (``power_taken_at``, a branch whose power is bounded) or unknown (``power_scope``); a hit
  without a valid Gaussian state, or with ``M^2`` above 1, is refused (``MODULATOR_FIELD_BEAM_INVALID``). Light that meets
  the back of the device delivers nothing and is left out.
* **A COLLECTION output** collects through the active area of an observation plane of the run, in the device frame; an
  element of the run (any physical surface, or another absorbing plane) between the device's lit spots and that area is
  refused (``MODULATOR_FIELD_COLLECTION_OBSTRUCTED``): the analysis projects each direction straight to the plane.

The document (``analysis.document``): identity = Engine build, the run's Engine input hash and result hash, the settings
hash; ``models`` the ``scalar_fraunhofer_pixelated_modulator`` basis; ``settings`` the device id, the configuration of a
configuration run, the method, the pattern (content and SHA-256 or uniform value), the content digest of the phase
response used, the wavelength, the power normalization and the request. Its quantities state relative values (fractions
of the power incident on the pixel array) as ``KNOWN`` and absolute ones as ``KNOWN``, ``BOUNDED`` (the reason in the
quantity: ``REFLECTANCE_NOT_STATED``, ``INCIDENT_POWER_UNKNOWN``) or ``UNKNOWN``; a focal-plane map past the scalar
model's sine limit is ``OUT_OF_MODEL_SCOPE`` with its estimate's value basis.

The diffraction angles are those of the vacuum wavelength: the medium in front of the device is taken as index 1 (its
index at the wavelength is reported in the model's validity checks; in air the angles are 1/n = 0.9997 of these).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..analysis import completed, document
from ..contracts.analysis import (
    AnalysisResultV1,
    Interval,
    IntervalKind,
    ModelBasis,
    Quantity,
    QuantityScope,
)
from ..contracts.basis import ValidityCheck, ValueBasis, ValueKind
from ..contracts.modulator_field import CollectionOutputV1, DevicePlaneOutputV1, FourierLensOutputV1
from ..contracts.request import ValidationRequest
from ..errors import EngineInputError
from ..errors.status import QuantityState
from ..optics import apertures
from ..optics.materials.library import MaterialLibrary
from ..optics.rays.decisions import _surface_balls
from ..optics.rays.tracer import Tracer
from ..scene.lower import lower_scene
from ..scene.model import Scene, SurfaceG
from . import modulator_field as kernel
from .modulator_field import (
    BOUNDED,
    KNOWN,
    MODEL_ID,
    MODEL_NAME,
    MODULATOR_FIELD_ANALYSIS,
    MODULATOR_FIELD_ANALYSIS_VERSION,
    CollectionPlane,
    IncidentBeam,
    ModulatorFieldError,
)

#: The request of a modulator analysis that states none: the reflected field at the illuminated pixels (the one output
#: without parameters).
DEFAULT_REQUEST: dict[str, Any] = {"output": {"kind": "DEVICE_PLANE"}}
METHOD = ("scalar Fraunhofer diffraction of the illuminated pixel region: matrix Fourier transform (two matrix products) "
          "of the pixel field times the pixel aperture's envelope")
# refusal codes this module adds to the kernel's (ModulatorFieldError.code)
NOT_A_MODULATOR = "MODULATOR_FIELD_NOT_A_MODULATOR"
OBSERVATION_NOT_FOUND = "MODULATOR_FIELD_OBSERVATION_NOT_FOUND"
COLLECTION_OBSTRUCTED = "MODULATOR_FIELD_COLLECTION_OBSTRUCTED"
PATTERN_NOT_IN_RUN = "MODULATOR_FIELD_PATTERN_NOT_IN_RUN"
#: A beam's M^2 above 1 by more than this is no TEM00 beam.
M2_TOLERANCE = 1e-9
#: Points per side of the grid over an aperture's bounding box that the obstruction check looks through.
OBSTRUCTION_GRID = 33
#: Significant digits of the document's scalars, and the share of a map's largest value its entries are rounded to (as the
#: focal-field document: a value at the level of the arithmetic's rounding reads the same in every runtime).
SIGNIFICANT_DIGITS = 12
MAP_ROUNDING = 1e-9

CONVENTIONS = {
    "device_frame": "x along the device's +X (u), y along +Y (v = n x u), z along the active face's outward normal n; light "
                    "arrives from +Z and leaves toward +Z. Pixel (row r, column c) is centred at x = (c - (Nx - 1) / 2) pitch_x, "
                    "y = ((Ny - 1) / 2 - r) pitch_y: row 0 at +Y. Arrays keep the original pixel indices.",
    "directions": "alpha, beta are direction cosines along device +X and +Y of the outgoing light; alpha_0, beta_0 the specular "
                  "(zero-order) direction of the reference beam (the strongest).",
    "fourier_lens": "u = f (alpha - alpha_0) along device +X, v = f (beta - beta_0) along +Y: a phase rising along +X puts its "
                    "first order at u = +lambda f / period.",
    "orders": "alpha_pq = alpha_0 + p lambda / (P_x pitch_x), beta_pq = beta_0 + q lambda / (P_y pitch_y); q > 0 toward +Y "
              "(rows run along -Y).",
    "maps": "row-major: rows along v (beta) ascending, columns along u (alpha) ascending; complex values as {re, im}",
    "phase": "time dependence exp(-i w t), a wave exp(+i k d.r); a pixel multiplies the reflected field by amplitude exp(+i phase)",
    "power": "relative: fraction of the power incident on the pixel array (the obliquity-weighted scalar density, each "
             "field's total over the propagating directions equal to its power on the active apertures: the hemisphere "
             "holds the delivered fraction). absolute (W): relative x incident power on the array x reflectance, KNOWN when "
             "both are stated, else BOUNDED above by taking the reflectance as 1 (REFLECTANCE_NOT_STATED) or a beam's power "
             "bound (INCIDENT_POWER_UNKNOWN).",
}


def _sig(value: float) -> float:
    return float(f"{value:.{SIGNIFICANT_DIGITS}g}") + 0.0


def _json(value: Any) -> Any:
    """``value`` with its floats to ``SIGNIFICANT_DIGITS`` and its arrays as lists (maps rounded to ``MAP_ROUNDING`` of their
    largest value; complex arrays as ``{"re", "im"}``)."""

    if isinstance(value, np.ndarray):
        if value.dtype.kind in "biu":
            return value.tolist()
        if value.dtype.kind == "c":
            largest = float(np.max(np.abs(value))) if value.size else 0.0
            return {"re": _rounded(value.real, largest), "im": _rounded(value.imag, largest)}
        largest = float(np.max(np.abs(value))) if value.size else 0.0
        return _rounded(value, largest)
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _sig(float(value)) if math.isfinite(float(value)) else None
    return value


def _rounded(values: np.ndarray, largest: float) -> list[Any]:
    if largest <= 0.0 or not math.isfinite(largest):
        return np.asarray(values, dtype=np.float64).tolist()
    step = largest * MAP_ROUNDING
    return (np.round(np.asarray(values, dtype=np.float64) / step) * step + 0.0).tolist()


# ------------------------------------------------------------------------------------------------ the run's device and light


class _DeviceHits(Tracer):
    """The run's trace, recording the beams on one surface also where their power is only bounded (the ordinary trace
    records a ``SurfaceHit`` for a beam whose power it knows): ``bounds`` maps the index of such a hit in
    ``out.surface_hits`` to the bound."""

    def __init__(self, *args: Any, target: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._target = target
        self.bounds: dict[int, float] = {}

    def _interact(self, pk: Any, surf: SurfaceG, h: Any) -> str | None:
        if surf.surface_id == self._target and pk.power_bound_W is not None:
            self._record_hit(pk, surf, h, pk.chief_power())
            self.bounds[len(self.out.surface_hits) - 1] = float(pk.power_bound_W)
        return super()._interact(pk, surf, h)


def _frame(surf: SurfaceG) -> np.ndarray:
    """Rows: the device's +X, +Y, +Z in the design frame."""

    return np.array([surf.u_axis, surf.v_axis, surf.normal], dtype=np.float64)


def _device_surface(scene: Scene, device_id: str, component_ids: set[str]) -> SurfaceG:
    from .model import ELEMENT_NOT_FOUND, ResultsError

    owned = [s for s in scene.surfaces if s.owner_id == device_id and s.interaction.kind != "observe"]
    if not owned and device_id not in component_ids:
        known = sorted({s.owner_id for s in scene.surfaces if s.interaction.kind != "observe"})
        raise ResultsError(ELEMENT_NOT_FOUND, f"no optical element {device_id!r} in this run; elements: {known}")
    faces = [s for s in owned if s.interaction.kind == "modulator"]
    if len(faces) != 1:
        raise ModulatorFieldError(NOT_A_MODULATOR, f"component {device_id!r} is not a spatial light modulator (no modulator face): "
                                                   "a modulator analysis reads a component whose model is a MODULATOR")
    return faces[0]


def _beams(tracer: _DeviceHits, surf: SurfaceG) -> list[IncidentBeam]:
    """The run's beams on the device's face in the device frame (module docstring)."""

    frame = _frame(surf)
    origin = np.asarray(surf.origin, dtype=np.float64)
    beams = []
    for index, hit in enumerate(tracer.out.surface_hits):
        if hit.surface_id != surf.surface_id:
            continue
        d = frame @ np.asarray(hit.direction, dtype=np.float64)
        if d[2] >= 0.0:  # (light from behind: blocked by the back of the device)
            continue
        g = hit.gstate
        if not g.valid or hit.chief_obstructed:
            raise ModulatorFieldError(kernel.BEAM_INVALID, f"beam {hit.path_id} reaches modulator {surf.owner_id!r} without a valid "
                                                           f"Gaussian beam state ({g.reason_text or 'its chief ray is obstructed'}): "
                                                           "the field model needs a TEM00 beam")
        if g.m2x > 1.0 + M2_TOLERANCE or g.m2y > 1.0 + M2_TOLERANCE:
            raise ModulatorFieldError(kernel.BEAM_INVALID, f"beam {hit.path_id} reaches modulator {surf.owner_id!r} with M^2 "
                                                           f"{g.m2x:g} x {g.m2y:g}: the field model needs a TEM00 beam (M^2 = 1)")
        position = frame @ (np.asarray(hit.position, dtype=np.float64) - origin)
        field = complex(hit.jones[0]) * np.asarray(hit.e1, dtype=np.complex128) + complex(hit.jones[1]) * np.asarray(hit.e2, dtype=np.complex128)
        local = frame.astype(np.complex128) @ field
        jones = (complex(local[0]), complex(local[1])) if abs(local[0]) ** 2 + abs(local[1]) ** 2 > 0.0 else None
        power, upper = float(hit.power_W), None
        if hit.power_scope:  # (the power is the chief ray's, not the light's: not known)
            power = None
        elif hit.power_taken_at:  # (part of it was taken where the run does not know: the power is an upper value)
            power, upper = None, float(hit.power_W)
        elif index in tracer.bounds:
            power, upper = None, tracer.bounds[index]
        axis = frame @ np.asarray(g.bx, dtype=np.float64)
        beams.append(IncidentBeam(position_mm=(float(position[0]), float(position[1])), direction=(float(d[0]), float(d[1]), float(d[2])),
                                  radius_mm=(g.radius("x"), g.radius("y")), axis_x=(float(axis[0]), float(axis[1]), float(axis[2])),
                                  wavelength_nm=float(hit.wavelength_nm),
                                  curvature_radius_mm=(g.curvature_radius("x"), g.curvature_radius("y")), jones=jones,
                                  power_w=power, power_upper_w=upper, label=hit.path_id))
    return beams


def _obstruction(scene: Scene, plane: SurfaceG, device: SurfaceG, points: list[np.ndarray]) -> str | None:
    """The first surface of the scene between a lit point of the device and the plane's active area, else ``None``. A
    conservative check: each surface's bounding balls (``decisions._surface_balls``) against the cone from each point
    through a grid over the active area's bounding box, widened by the grid's angular spacing."""

    ap = plane.interaction.active_aperture
    assert ap is not None
    u_lo, u_hi, v_lo, v_hi = apertures.bounds(ap)
    t = np.linspace(0.0, 1.0, OBSTRUCTION_GRID)
    uu, vv = np.meshgrid(u_lo + (u_hi - u_lo) * t, v_lo + (v_hi - v_lo) * t)
    targets = plane.origin[None, :] + uu.reshape(-1, 1) * plane.u_axis[None, :] + vv.reshape(-1, 1) * plane.v_axis[None, :]
    step = math.hypot(u_hi - u_lo, v_hi - v_lo) / (OBSTRUCTION_GRID - 1)
    others = [s for s in scene.surfaces if s.surface_id != plane.surface_id and s.owner_id != device.owner_id
              and (s.interaction.kind != "observe" or s.interaction.absorbing)]
    for point in points:
        height = float(np.dot(point - plane.origin, plane.normal))
        rays = targets - point[None, :]
        lengths = np.sqrt(np.sum(rays * rays, axis=1))
        rays = rays / lengths[:, None]
        spacing = step / float(np.min(lengths))
        for surf in others:
            for centre, radius in _surface_balls(surf):
                level = float(np.dot(centre - plane.origin, plane.normal))
                if not (min(0.0, height) < level + radius and level - radius < max(0.0, height)):
                    continue  # (wholly beyond the plane or behind the device's spot)
                towards = centre - point
                distance = float(np.linalg.norm(towards))
                if distance <= radius:
                    return surf.surface_id
                angle = np.arccos(np.clip(rays @ (towards / distance), -1.0, 1.0))
                if float(np.min(angle)) <= math.asin(radius / distance) + spacing:
                    return surf.surface_id
    return None


def _collection(results: Any, scene: Scene, surf: SurfaceG, output: CollectionOutputV1, beams: list[IncidentBeam]) -> CollectionPlane:
    plane = next((s for s in scene.surfaces if s.interaction.kind == "observe" and s.surface_id == f"observation/{output.observation_id}"), None)
    if plane is None:
        known = [s.surface_id.removeprefix("observation/") for s in scene.surfaces if s.interaction.kind == "observe"]
        raise ModulatorFieldError(OBSERVATION_NOT_FOUND, f"no observation plane {output.observation_id!r} in this run; planes: {known}")
    ap = plane.interaction.active_aperture
    if ap is None or not apertures.bounded(ap):
        raise ModulatorFieldError(kernel.COLLECTION_INVALID, f"observation plane {output.observation_id!r} has no bounded active area to collect through")
    frame = _frame(surf)
    origin = np.asarray(surf.origin, dtype=np.float64)
    points = [origin + frame.T @ np.array([b.position_mm[0], b.position_mm[1], 0.0]) for b in beams]
    blocker = _obstruction(scene, plane, surf, points)
    if blocker is not None:
        raise ModulatorFieldError(COLLECTION_OBSTRUCTED, f"surface {blocker} lies between modulator {surf.owner_id!r} and observation plane "
                                                         f"{output.observation_id!r}: the collection projects each direction straight to the plane")
    local = frame @ (np.asarray(plane.origin, dtype=np.float64) - origin)
    normal, u_axis = frame @ np.asarray(plane.normal, dtype=np.float64), frame @ np.asarray(plane.u_axis, dtype=np.float64)
    return CollectionPlane(origin_mm=tuple(float(v) for v in local), normal=tuple(float(v) for v in normal),  # type: ignore[arg-type]
                           u_axis=tuple(float(v) for v in u_axis), aperture=ap)  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------ the document


def _absolute(quantity_id: str, name: str, relative: float, normalization: dict[str, Any], scope: QuantityScope) -> Quantity:
    """The absolute power (W) of a relative one: known, bounded above, or unknown (``kernel._normalization``)."""

    state = normalization["absolute_state"]
    reasons = normalization["absolute_reasons"]
    if state == KNOWN:
        return Quantity(quantity_id=quantity_id, name=name, unit="W", scope=scope, state=QuantityState.KNOWN,
                        value=_sig(relative * normalization["absolute_scale_W"]), basis=MODEL_ID)
    why = {kernel.REFLECTANCE_NOT_STATED: "the device states no reflectance (taken as 1)",
           kernel.INCIDENT_POWER_UNKNOWN: "the power of a beam on the device is not known (its bound is used)"}
    message = "; ".join(why[r] for r in reasons)
    if state == BOUNDED:
        return Quantity(quantity_id=quantity_id, name=name, unit="W", scope=scope, state=QuantityState.BOUNDED,
                        interval=Interval(lower=0.0, upper=_sig(relative * normalization["absolute_upper_scale_W"]), kind=IntervalKind.PROVEN),
                        reason=reasons[0], message=f"an upper bound: {message}", basis=MODEL_ID)
    return Quantity(quantity_id=quantity_id, name=name, unit="W", scope=scope, state=QuantityState.UNKNOWN, reason=kernel.INCIDENT_POWER_UNKNOWN,
                    message="the power of a beam on the device is not known and no bound of it is", basis=MODEL_ID)


def _analysis(results: Any, device_id: str, surf: SurfaceG, request: Any, out: kernel.ModulatorFieldResult, medium_index: float | None,
              pattern_sha256: str | None) -> AnalysisResultV1:
    scalars, arrays = out.scalars, out.arrays
    wavelength = scalars["wavelength_nm"]
    normalization = scalars["normalization"]
    output = request.output
    identity = results.identity()
    settings: dict[str, Any] = {
        "device_id": device_id, "surface_id": surf.surface_id, "method": METHOD,
        "pattern": {"content": scalars["pattern"]["content"], "sha256": pattern_sha256, "uniform_value": scalars["pattern"]["uniform_value"]},
        "response_digest": scalars["response_digest"], "wavelength_nm": wavelength,
        "power_normalization": {"relative": normalization["relative"], "density": normalization["density"],
                                "absolute": normalization["absolute_state"], "absolute_reasons": list(normalization["absolute_reasons"])},
        "request": request.model_dump(mode="json"),
    }
    if identity.get("configuration_id") is not None:
        settings["configuration_id"] = identity["configuration_id"]
    validity = scalars["validity"]
    checks = [ValidityCheck(parameter="pitch_over_wavelength_x", minimum=1.0, observed=_sig(validity["pitch_over_wavelength"][0]),
                            within=validity["pitch_over_wavelength"][0] >= 1.0),
              ValidityCheck(parameter="pitch_over_wavelength_y", minimum=1.0, observed=_sig(validity["pitch_over_wavelength"][1]),
                            within=validity["pitch_over_wavelength"][1] >= 1.0)]
    if medium_index is not None:
        checks.append(ValidityCheck(parameter="medium_index", observed=_sig(medium_index), within=True))
    domain_check = None
    if "marginal_ray_sine" in validity:
        domain_check = ValidityCheck(parameter="marginal_ray_sine", maximum=validity["limit"], observed=_sig(validity["marginal_ray_sine"]),
                                     within=bool(validity["in_domain"]), code=validity["reason"] if not validity["in_domain"] else None)
        checks.append(domain_check)
    models = [ModelBasis(model_id=MODEL_ID, name=MODEL_NAME, version=MODULATOR_FIELD_ANALYSIS_VERSION, assumptions=kernel.ASSUMPTIONS,
                         validity=tuple(checks))]
    scope = QuantityScope(surface_id=surf.surface_id, wavelength_nm=wavelength)
    quantities: list[Quantity] = []

    def relative(quantity_id: str, name: str, value: float) -> None:
        quantities.append(Quantity(quantity_id=quantity_id, name=name, scope=scope, state=QuantityState.KNOWN, value=_sig(value),
                                   basis=MODEL_ID))

    incident = normalization["incident_power_on_array_W"]
    upper = normalization["incident_power_on_array_upper_W"]
    if incident is not None:
        quantities.append(Quantity(quantity_id="incident_power_on_array_W", name="power of the beams on the pixel array", unit="W", scope=scope,
                                   state=QuantityState.KNOWN, value=_sig(incident), basis=MODEL_ID))
    elif upper is not None:
        quantities.append(Quantity(quantity_id="incident_power_on_array_W", name="power of the beams on the pixel array", unit="W", scope=scope,
                                   state=QuantityState.BOUNDED, interval=Interval(lower=0.0, upper=_sig(upper), kind=IntervalKind.PROVEN),
                                   reason=kernel.INCIDENT_POWER_UNKNOWN, message="a beam's power is known only as a bound", basis=MODEL_ID))
    else:
        quantities.append(Quantity(quantity_id="incident_power_on_array_W", name="power of the beams on the pixel array", unit="W", scope=scope,
                                   state=QuantityState.UNKNOWN, reason=kernel.INCIDENT_POWER_UNKNOWN,
                                   message="the power of a beam on the device is not known", basis=MODEL_ID))
    relative("delivered_relative_power", "fraction of the incident power on the array the device sends into the propagating directions",
             scalars["delivered_relative_power"])
    quantities.append(_absolute("delivered_power_W", "power the device sends into the propagating directions", scalars["delivered_relative_power"],
                                normalization, scope))

    doc_arrays: dict[str, Any] = {"conventions": CONVENTIONS, "summary": _json({k: v for k, v in scalars.items() if k not in ("assumptions",)})}
    if isinstance(output, FourierLensOutputV1):
        doc_arrays["focal_plane"] = _json(arrays)
        grid_rel = scalars["grid_relative_power"]
        if domain_check is not None and not domain_check.within:
            estimate = ValueBasis(kind=ValueKind.ESTIMATE, validity=(domain_check,))
            message = (f"the marginal sine {domain_check.observed} exceeds the scalar model's {domain_check.maximum}: the map and its "
                       "power are the scalar model's estimates (use a longer focal length or a smaller extent)")
            for quantity_id, name, value, ref in (("focal_plane_relative_irradiance", "relative irradiance on the back focal plane (1/mm^2)", None, "focal_plane"),
                                                  ("grid_relative_power", "fraction of the incident power on the array within the focal-plane grid", grid_rel, None)):
                quantities.append(Quantity(quantity_id=quantity_id, name=name, scope=scope, state=QuantityState.OUT_OF_MODEL_SCOPE,
                                           value=None if value is None else _sig(value), values_ref=ref, reason=domain_check.code or "NA_ABOVE_SCALAR_LIMIT",
                                           message=message, basis=MODEL_ID, value_basis=estimate))
        else:
            quantities.append(Quantity(quantity_id="focal_plane_relative_irradiance", name="relative irradiance on the back focal plane (1/mm^2)",
                                       scope=scope, state=QuantityState.KNOWN, values_ref="focal_plane", basis=MODEL_ID))
            relative("grid_relative_power", "fraction of the incident power on the array within the focal-plane grid", grid_rel)
            quantities.append(_absolute("grid_power_W", "power within the focal-plane grid", grid_rel, normalization, scope))
    elif output.kind == "DIRECTIONS":
        doc_arrays["directions"] = _json(arrays)
        quantities.append(Quantity(quantity_id="directions_relative_density", name="relative power per unit direction cosine squared",
                                   scope=scope, state=QuantityState.KNOWN, values_ref="directions", basis=MODEL_ID))
        relative("grid_relative_power", "fraction of the incident power on the array within the direction grid", scalars["grid_relative_power"])
        quantities.append(_absolute("grid_power_W", "power within the direction grid", scalars["grid_relative_power"], normalization, scope))
    elif output.kind == "ORDERS":
        doc_arrays["orders"] = _json({"rows": scalars["orders"], **scalars["order_grid"]})
        quantities.append(Quantity(quantity_id="order_relative_powers", name="fraction of the incident power on the array in each order",
                                   scope=scope, state=QuantityState.KNOWN, values_ref="orders", basis=MODEL_ID))
        relative("table_relative_power", "fraction of the incident power on the array in the listed orders", scalars["table_relative_power"])
        quantities.append(_absolute("table_power_W", "power in the listed orders", scalars["table_relative_power"], normalization, scope))
    elif isinstance(output, CollectionOutputV1):
        collected = scalars["collection"]
        doc_arrays["collection"] = _json(collected)
        plane_scope = scope.model_copy(update={"observation_id": output.observation_id})
        relative("collected_relative_power", f"fraction of the incident power on the array through the active area of {output.observation_id}",
                 collected["relative_power"])
        quantities[-1] = quantities[-1].model_copy(update={"scope": plane_scope})
        quantities.append(_absolute("collected_power_W", f"power through the active area of {output.observation_id}", collected["relative_power"],
                                    normalization, plane_scope))
    elif isinstance(output, DevicePlaneOutputV1):
        doc_arrays["device_plane"] = _json(arrays)
        quantities.append(Quantity(quantity_id="device_plane_field", name="reflected relative field at the illuminated pixel centres (sqrt(1/mm^2))",
                                   scope=scope, state=QuantityState.KNOWN, values_ref="device_plane", basis=MODEL_ID))
    return document(MODULATOR_FIELD_ANALYSIS, MODULATOR_FIELD_ANALYSIS_VERSION, settings, completed(),
                    engine_input_hash=identity.get("engine_input_hash"), run_result_hash=identity.get("result_hash"), models=models,
                    quantities=quantities, arrays=doc_arrays, engine_build_id=results.engine_build_id)


def modulator_field_of_run(results: Any, device_id: str, request: Any = None) -> AnalysisResultV1:
    """The ``MODULATOR_FIELD`` analysis of component ``device_id`` of the run ``results`` (``RunResults``) for ``request``
    (``ModulatorFieldRequestV1``; ``None``: ``DEFAULT_REQUEST``). Raises ``ResultsError`` (``RUN_NOT_READABLE``: no Engine
    request in the run; ``ELEMENT_NOT_FOUND``) and ``ModulatorFieldError`` (a refused request, a component that is no
    modulator, beams no field can be built from, an obstructed collection)."""

    from .model import RUN_NOT_READABLE, ResultsError

    if not isinstance(device_id, str) or not device_id:
        raise ModulatorFieldError(kernel.MODULATOR_FIELD_INVALID, f"device is a component instance id, not {device_id!r}")
    parsed = kernel.parse_request(DEFAULT_REQUEST if request is None else request)
    if results.request is None:
        raise ResultsError(RUN_NOT_READABLE, "this run carries no Engine request (engine_request.json): a modulator analysis traces "
                                             "the run's light again")
    engine_request = ValidationRequest.model_validate(results.request)
    cfg = engine_request.configuration.numerical
    library = MaterialLibrary(engine_request.project.materials, cfg)
    store = results.patterns
    try:
        scene, _poses = lower_scene(engine_request.project, cfg, library, patterns={k: np.asarray(v) for k, v in store.items()})
    except EngineInputError as exc:
        raise ModulatorFieldError(PATTERN_NOT_IN_RUN, f"the run's Engine input cannot be lowered with its pattern files: {exc.message}") from None
    surf = _device_surface(scene, device_id, {c.instance_id for c in engine_request.project.components})
    m = surf.interaction.modulator
    assert m is not None
    tracer = _DeviceHits(scene, library, cfg, include_pupil=True, hold_coating_data=True, target=surf.surface_id)
    tracer.run()
    beams = _beams(tracer, surf)
    pattern = store[m.pattern.sha256] if m.pattern.sha256 is not None else m.pattern.uniform_value
    collection = _collection(results, scene, surf, parsed.output, beams) if isinstance(parsed.output, CollectionOutputV1) else None
    out = kernel.modulator_field(m, pattern, m.pattern.content, beams, parsed, collection=collection)
    medium = library.evaluator(surf.medium_pos).index(out.scalars["wavelength_nm"])[0]
    return _analysis(results, device_id, surf, parsed, out, None if medium is None else float(medium), m.pattern.sha256)


__all__ = ["COLLECTION_OBSTRUCTED", "DEFAULT_REQUEST", "NOT_A_MODULATOR", "OBSERVATION_NOT_FOUND", "PATTERN_NOT_IN_RUN", "modulator_field_of_run"]
