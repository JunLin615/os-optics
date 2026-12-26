"""The ``MODULATOR_FIELD`` analysis of a run: a placed modulator resolved by its instance id, the run's light on it, and the
analysis document (``RunResults.modulator_field``, ``os-optics results modulator``, ``json_api.run_results`` kind
``modulator``).

The kernel (``results/modulator_field.py``) computes; this module wires it to a run:

* **The device** is the compiled element of the run: the run's Engine request (``engine_request.json``) is lowered again
  (``scene.lower.lower_scene``) with the run's pattern store (the ``.npy`` files beside it, by SHA-256), and the
  component's ``modulator`` surface gives the device (``ModulatorG``: grid, pitch, fill factor, response or tilts, whichever
  the Project declared or its catalog product carried -- they lower to the same element), its pose (the surface's origin
  and axes: device +X, +Y, +Z) and its pattern (the uniform value, or the array of the store with its own dtype) with its
  sub-pixel fields (``SubpixelFieldG``, their arrays from the store: the kernel takes the one at the light's wavelength;
  the document's settings then name it, ``subpixel_field``, and its conventions and assumptions are the sampled field's).
* **The light on it** comes from tracing the run's request again in-process (as ``results imaging`` does; the run's
  files, result and hashes are untouched): every ``SurfaceHit`` of the trace on the device's face, the beam state there
  before its clear aperture acts, is one TEM00 beam, taken into the device frame (position, direction, Gaussian radii and
  curvatures along the beam's own axes, the field's x / y in the device frame, power). A beam whose power the run does
  not know is a bound (``power_taken_at``, a branch whose power is bounded) or unknown (``power_scope``). A beam the trace
  follows with its power bounded carries no field, and one behind a TE / TM response an open relative phase: its
  polarization is not known (``IncidentBeam.polarization_known`` false), never taken as unpolarized. A hit without a valid
  Gaussian state, or with ``M^2`` above 1, is refused (``MODULATOR_FIELD_BEAM_INVALID``). Light that meets the back of the
  device delivers nothing and is left out.
* **A COLLECTION output** collects through the active area of an observation plane of the run, in the device frame; an
  element of the run (any physical surface, or another absorbing plane) between the device's lit spots and that area is
  refused (``MODULATOR_FIELD_COLLECTION_OBSTRUCTED``): the analysis projects each direction straight to the plane. That
  projection holds in the far field only: a plane in a beam's near field (``kernel._far_field``: the projection's error bound
  above ``COLLECTION_FAR_FIELD_MAX_ERROR`` of the delivered light) states the collected values ``OUT_OF_MODEL_SCOPE``
  (``COLLECTION_NOT_FAR_FIELD``), an estimate, never ``KNOWN``.

The document (``analysis.document``): identity = Engine build, the run's Engine input hash and result hash, the settings
hash; ``models`` the ``scalar_fraunhofer_pixelated_modulator`` basis; ``settings`` the device id, the configuration of a
configuration run, the method, the pattern (content and SHA-256 or uniform value), the content digest of the phase
response used, the wavelength, the power normalization and the request. Its quantities state relative values (fractions
of the power incident on the pixel array) as ``KNOWN`` and absolute ones as ``KNOWN``, ``BOUNDED`` (the reason in the
quantity: ``REFLECTANCE_NOT_STATED``, ``INCIDENT_POWER_UNKNOWN``) or ``UNKNOWN``. On an LCOS lit by a beam of unknown
polarization the summed relative powers and their absolute ones are ``BOUNDED`` (``POLARIZATION_UNKNOWN``: between the beam
all modulated and all orthogonal) and the maps and the order table ``UNKNOWN`` with an estimate's value basis (an equal
split; each order row states its bounds). A beam narrower than four pitches puts every quantity but the incident power
``OUT_OF_MODEL_SCOPE`` (``BEAM_BELOW_PIXEL_SCALE``), as a focal-plane map past the scalar model's sine limit puts it and its
grid power, each with its estimate's value basis.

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
#: focal-field document: a value at the level of the arithmetic's rounding reads the same in every runtime). A map's axes, which
#: carry no summed rounding, keep ``AXIS_ROUNDING`` of their largest value: pixel centres within 0.01 pm.
SIGNIFICANT_DIGITS = 12
MAP_ROUNDING = 1e-9
AXIS_ROUNDING = 1e-12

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
    "polarization": "LCOS: the field across each beam splits along a_t, its direction nearest the modulated axis, and b_t = d x a_t "
                    "(field_a, field_b); a beam's polarization the run does not know bounds every summed relative power between "
                    "the beam all along a_t and all along b_t (*_bounds, POLARIZATION_UNKNOWN); the maps then take an equal split.",
}

#: The convention a device whose response states its reflection matrix adds (``CONVENTIONS`` holds for the rest).
JONES_CONVENTION = ("each pixel maps the incident (a_t, b_t) field by its level's stated matrix M = [[aa, ab], [ba, bb]] relative to "
                    "an ideal mirror (jones_* in DEVICE_PLANE): field_a / field_b are the a_t / b_t outputs; of a beam without a "
                    "stated polarization, field_ab / field_ba are the incoherent halves the coupling sends from the incident b_t into "
                    "a_t and from a_t into b_t, and a beam of unknown polarization bounds every summed power by the extremes of its "
                    "2 x 2 form over every polarization.")


#: The convention a pattern that states its field finer than one pixel adds (``CONVENTIONS`` holds for the rest).
SUBPIXEL_CONVENTION = ("the pattern's sub-pixel field at the light's wavelength (summary subpixel_field) states the reflected field at "
                       "s_x x s_y samples per pixel, in place of each pixel's value: sample (i, j) of pixel (r, c) is entry [r s_y + i][c s_x + j], "
                       "centred in the (i, j)-th equal part of the pixel's active aperture (x = x_c + ((j + 1/2) / s_x - 1/2) a_x, y = y_r + "
                       "(1/2 - (i + 1/2) / s_y) a_y, a = pitch sqrt(fill_factor)); the incident beam is taken at the samples, each radiates its "
                       "part's envelope, and DEVICE_PLANE maps are [sample rows][sample columns] at x_mm / y_mm (subpixel_* the samples' elements).")


def _sig(value: float) -> float:
    return float(f"{value:.{SIGNIFICANT_DIGITS}g}") + 0.0


def _side(value: float | None, scale: float = 1.0) -> float | None:
    """One side of a quantity's interval: ``None`` (open) where the kernel states none or it is not finite (a last resort; the
    kernel's bounds are finite by construction), else its value to ``SIGNIFICANT_DIGITS``."""

    if value is None or not math.isfinite(value * scale):
        return None
    return _sig(value * scale)


def _json(value: Any) -> Any:
    """``value`` with its floats to ``SIGNIFICANT_DIGITS`` and its arrays as lists (maps rounded to ``MAP_ROUNDING`` of their
    largest value, one-dimensional axes to ``AXIS_ROUNDING``; complex arrays as ``{"re", "im"}``)."""

    if isinstance(value, np.ndarray):
        if value.dtype.kind in "biu":
            return value.tolist()
        if value.dtype.kind == "c":
            largest = float(np.max(np.abs(value))) if value.size else 0.0
            return {"re": _rounded(value.real, largest), "im": _rounded(value.imag, largest)}
        largest = float(np.max(np.abs(value))) if value.size else 0.0
        return _rounded(value, largest, AXIS_ROUNDING if value.ndim == 1 else MAP_ROUNDING)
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


def _rounded(values: np.ndarray, largest: float, share: float = MAP_ROUNDING) -> list[Any]:
    if largest <= 0.0 or not math.isfinite(largest):
        return np.asarray(values, dtype=np.float64).tolist()
    step = largest * share
    return (np.round(np.asarray(values, dtype=np.float64) / step) * step + 0.0).tolist()


# ------------------------------------------------------------------------------------------------ the run's device and light


class _DeviceHits(Tracer):
    """The run's trace, recording the beams on one surface also where their power is only bounded (the ordinary trace
    records a ``SurfaceHit`` for a beam whose power it knows): ``bounds`` maps the index of such a hit in
    ``out.surface_hits`` to the bound. ``open_polarization`` holds the indices of the hits whose polarization the trace does
    not know: a beam of bounded power (the trace follows it with no field) or one whose Jones vector holds the right
    magnitudes with an arbitrary relative phase (``polarization_open``, behind a TE / TM grating response)."""

    def __init__(self, *args: Any, target: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._target = target
        self.bounds: dict[int, float] = {}
        self.open_polarization: set[int] = set()

    def _interact(self, pk: Any, surf: SurfaceG, h: Any) -> str | None:
        if surf.surface_id != self._target:
            return super()._interact(pk, surf, h)
        if pk.power_bound_W is not None:
            self._record_hit(pk, surf, h, pk.chief_power())
            self.bounds[len(self.out.surface_hits) - 1] = float(pk.power_bound_W)
            self.open_polarization.add(len(self.out.surface_hits) - 1)
        first, open_split = len(self.out.surface_hits), bool(pk.polarization_open)
        outcome = super()._interact(pk, surf, h)
        if open_split:
            self.open_polarization.update(i for i in range(first, len(self.out.surface_hits)) if self.out.surface_hits[i].surface_id == self._target)
        return outcome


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
        # (the field's x / y in the device frame: its z follows, the field being transverse; a beam whose field the trace
        # cleared or left with an open relative phase has a polarization that is not known, not an unpolarized one)
        known = index not in tracer.open_polarization and abs(local[0]) ** 2 + abs(local[1]) ** 2 > 0.0
        jones = (complex(local[0]), complex(local[1])) if known else None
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
                                  power_w=power, power_upper_w=upper, label=hit.path_id, polarization_known=known))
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


def _absolute(quantity_id: str, name: str, relative: float, normalization: dict[str, Any], scope: QuantityScope,
              bounds: list[float] | None = None, estimate: ValueBasis | None = None) -> Quantity:
    """The absolute power (W) of a relative one: known, bounded above, or unknown (``kernel._normalization``); bounded over
    the polarization when the relative one is (``bounds``); out of the model's domain with ``estimate``."""

    state = normalization["absolute_state"]
    reasons = normalization["absolute_reasons"]
    if estimate is not None:
        check = estimate.validity[0]
        value = _sig(relative * normalization["absolute_scale_W"]) if state == KNOWN else None
        return Quantity(quantity_id=quantity_id, name=name, unit="W", scope=scope, state=QuantityState.OUT_OF_MODEL_SCOPE, value=value,
                        reason=check.code, message=_scope_message(check), basis=MODEL_ID, value_basis=estimate if value is not None else None)
    if state == KNOWN and bounds is not None:
        scale = normalization["absolute_scale_W"]
        return Quantity(quantity_id=quantity_id, name=name, unit="W", scope=scope, state=QuantityState.BOUNDED,
                        interval=Interval(lower=_side(bounds[0], scale), upper=_side(bounds[1], scale), kind=IntervalKind.PROVEN),
                        reason=kernel.POLARIZATION_UNKNOWN, message=POLARIZATION_MESSAGE, basis=MODEL_ID)
    if state == KNOWN:
        return Quantity(quantity_id=quantity_id, name=name, unit="W", scope=scope, state=QuantityState.KNOWN,
                        value=_sig(relative * normalization["absolute_scale_W"]), basis=MODEL_ID)
    why = {kernel.REFLECTANCE_NOT_STATED: "the device states no reflectance (taken as 1)",
           kernel.INCIDENT_POWER_UNKNOWN: "the power of a beam on the device is not known (its bound is used)"}
    message = "; ".join(why[r] for r in reasons)
    if state == BOUNDED:
        upper = relative if bounds is None else bounds[1]
        return Quantity(quantity_id=quantity_id, name=name, unit="W", scope=scope, state=QuantityState.BOUNDED,
                        interval=Interval(lower=0.0, upper=_side(upper, normalization["absolute_upper_scale_W"]), kind=IntervalKind.PROVEN),
                        reason=reasons[0], message=f"an upper bound: {message}", basis=MODEL_ID)
    return Quantity(quantity_id=quantity_id, name=name, unit="W", scope=scope, state=QuantityState.UNKNOWN, reason=kernel.INCIDENT_POWER_UNKNOWN,
                    message="the power of a beam on the device is not known and no bound of it is", basis=MODEL_ID)


POLARIZATION_MESSAGE = ("the polarization of a beam on the LCOS is not known (the run follows it with its power only bounded, or with an "
                        "open relative phase): the value lies between that beam all modulated and all orthogonal")


def _scope_message(check: ValidityCheck) -> str:
    if check.code == kernel.COLLECTION_NOT_FAR_FIELD:
        return (f"the observation plane lies in the near field of a beam on the device: projecting each direction straight to it may be off "
                f"by {check.observed} of the delivered light, above the model's {check.maximum} (move the plane farther, beyond about "
                f"{kernel.COLLECTION_FAR_FIELD_RAYLEIGH_RANGES:g} Rayleigh ranges of the beam on the device, or use a FOURIER_LENS output)")
    if check.code == kernel.NORMALIZATION_UNRESOLVED:
        return ("The propagating integral is unresolved or the integrated output violates the device power budget. "
                "Treat the reported value as an estimate. See arrays.summary.validity.normalization_unresolved.")
    if check.code == kernel.APERTURE_MOMENTS_UNRESOLVED:
        return (f"a beam's wavefront is too strongly curved for the aperture moments: they omit {check.observed} of its power on the "
                f"pixel apertures, above the model's {check.maximum}, and a relative power may move by more than "
                f"{kernel.APERTURE_MOMENT_MAX_ERROR:g} through it; the value is the scalar model's estimate (see "
                "arrays.summary.validity.aperture_moments_unresolved)")
    if check.code == kernel.BEAM_BELOW_PIXEL_SCALE:
        return (f"a beam's radius along a pixel axis is {check.observed} pitches, below the model's {check.minimum}: the field varies "
                "within a pixel and the value is the scalar model's estimate (widen the beam on the device)")
    return (f"the marginal sine {check.observed} exceeds the scalar model's {check.maximum}: the map and its power are the scalar "
            "model's estimates (use a longer focal length or a smaller extent)")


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
    if "subpixel_field" in scalars:  # (only then: an analysis of a pattern without one keeps its settings and their hash)
        finer = scalars["subpixel_field"]
        settings["subpixel_field"] = {name: finer[name] for name in ("wavelength_nm", "oversampling", "form", "sha256", "data_kind")}
    validity = scalars["validity"]
    checks = [ValidityCheck(parameter="pitch_over_wavelength_x", minimum=1.0, observed=_sig(validity["pitch_over_wavelength"][0]),
                            within=validity["pitch_over_wavelength"][0] >= 1.0),
              ValidityCheck(parameter="pitch_over_wavelength_y", minimum=1.0, observed=_sig(validity["pitch_over_wavelength"][1]),
                            within=validity["pitch_over_wavelength"][1] >= 1.0)]
    beam_check = ValidityCheck(parameter="beam_radius_pitches", minimum=validity["beam_radius_min_pitches"],
                               observed=_sig(validity["beam_radius_pitches"]), within=bool(validity["beam_resolved"]), code=validity["beam_reason"])
    checks.append(beam_check)
    moment_check = None
    if validity.get("aperture_moments_resolved") is False:  # (only then: an analysis whose moments meet their tolerance keeps its checks)
        moment_check = ValidityCheck(parameter="aperture_moment_omitted_share", maximum=validity["aperture_moment_rtol"],
                                     observed=_sig(validity["aperture_moment_omitted_share"]), within=False, code=validity["aperture_moments_reason"])
        checks.append(moment_check)
    unknown = validity.get("polarization_unknown_beams")
    polarization_check = None
    if unknown is not None:
        polarization_check = ValidityCheck(parameter="polarization_unknown_beams", maximum=0.0, observed=float(len(unknown)),
                                           within=not unknown, code=kernel.POLARIZATION_UNKNOWN if unknown else None)
        checks.append(polarization_check)
    normalization_check = None
    if validity.get("normalization_resolved") is False:  # (only then: a resolved analysis keeps its checks and hash)
        normalization_check = ValidityCheck(parameter="normalization_unresolved_outputs", maximum=0.0,
                                            observed=float(len(validity["normalization_unresolved"])), within=False,
                                            code=validity["normalization_reason"])
        checks.append(normalization_check)
    if medium_index is not None:
        checks.append(ValidityCheck(parameter="medium_index", observed=_sig(medium_index), within=True))
    domain_check = None
    far_field_check = None
    if "collection_far_field_error" in validity:
        far_field_check = ValidityCheck(parameter="collection_far_field_error", maximum=validity["collection_far_field_limit"],
                                        observed=_sig(validity["collection_far_field_error"]), within=bool(validity["collection_far_field"]),
                                        code=validity["collection_reason"])
        checks.append(far_field_check)
    if "marginal_ray_sine" in validity:
        domain_check = ValidityCheck(parameter="marginal_ray_sine", maximum=validity["limit"], observed=_sig(validity["marginal_ray_sine"]),
                                     within=bool(validity["in_domain"]), code=validity["reason"] if not validity["in_domain"] else None)
        checks.append(domain_check)
    models = [ModelBasis(model_id=MODEL_ID, name=MODEL_NAME, version=MODULATOR_FIELD_ANALYSIS_VERSION, assumptions=tuple(scalars["assumptions"]),
                         validity=tuple(checks))]
    scope = QuantityScope(surface_id=surf.surface_id, wavelength_nm=wavelength)
    quantities: list[Quantity] = []
    # every value but the incident power rests on the pixel sampling of the beams; a beam of unknown polarization on an LCOS
    # bounds the relative values (their bounds) and leaves the maps estimates
    # (or a beam's aperture moments omit so much of its power that a relative power may move by more than the model's size)
    outside = (ValueBasis(kind=ValueKind.ESTIMATE, validity=(beam_check,)) if not beam_check.within
               else ValueBasis(kind=ValueKind.ESTIMATE, validity=(moment_check,))
               if moment_check is not None and not validity["aperture_moments_in_domain"] else None)
    # a normalization the quadrature does not resolve: every value it scales is the stated arithmetic's estimate, and so is an
    # interval that adds one (the intervals of a beam of unknown polarization through a coupling matrix hold whatever it is)
    unresolved = (ValueBasis(kind=ValueKind.ESTIMATE, validity=(normalization_check,))
                  if normalization_check is not None and not validity["normalization_intervals_hold"] else None)
    scaled = outside if outside is not None else unresolved
    open_maps = (ValueBasis(kind=ValueKind.ESTIMATE, validity=(polarization_check,))
                 if polarization_check is not None and not polarization_check.within else None)

    def relative(quantity_id: str, name: str, value: float, bounds: list[float] | None = None, at: QuantityScope = scope,
                 estimate: ValueBasis | None = outside) -> None:
        if estimate is not None:
            quantities.append(Quantity(quantity_id=quantity_id, name=name, scope=at, state=QuantityState.OUT_OF_MODEL_SCOPE, value=_sig(value),
                                       reason=estimate.validity[0].code, message=_scope_message(estimate.validity[0]), basis=MODEL_ID,
                                       value_basis=estimate))
        elif bounds is not None:
            quantities.append(Quantity(quantity_id=quantity_id, name=name, scope=at, state=QuantityState.BOUNDED,
                                       interval=Interval(lower=_side(bounds[0]), upper=_side(bounds[1]), kind=IntervalKind.PROVEN),
                                       reason=kernel.POLARIZATION_UNKNOWN, message=POLARIZATION_MESSAGE, basis=MODEL_ID))
        else:
            quantities.append(Quantity(quantity_id=quantity_id, name=name, scope=at, state=QuantityState.KNOWN, value=_sig(value), basis=MODEL_ID))

    def mapped(quantity_id: str, name: str, ref: str, estimate: ValueBasis | None = scaled) -> None:
        if estimate is not None:
            quantities.append(Quantity(quantity_id=quantity_id, name=name, scope=scope, state=QuantityState.OUT_OF_MODEL_SCOPE, values_ref=ref,
                                       reason=estimate.validity[0].code, message=_scope_message(estimate.validity[0]), basis=MODEL_ID,
                                       value_basis=estimate))
        elif open_maps is not None:
            quantities.append(Quantity(quantity_id=quantity_id, name=name, scope=scope, state=QuantityState.UNKNOWN, values_ref=ref,
                                       reason=kernel.POLARIZATION_UNKNOWN, basis=MODEL_ID, value_basis=open_maps,
                                       message=f"{POLARIZATION_MESSAGE}; the values take each such beam as an equal split (an estimate)"))
        else:
            quantities.append(Quantity(quantity_id=quantity_id, name=name, scope=scope, state=QuantityState.KNOWN, values_ref=ref, basis=MODEL_ID))

    def absolute(quantity_id: str, name: str, value: float, bounds: list[float] | None = None, at: QuantityScope = scope,
                 estimate: ValueBasis | None = scaled) -> None:
        quantities.append(_absolute(quantity_id, name, value, normalization, at, bounds, estimate))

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
    delivered_bounds = scalars.get("delivered_relative_power_bounds")
    relative("delivered_relative_power", "fraction of the incident power on the array the device sends into the propagating directions",
             scalars["delivered_relative_power"], delivered_bounds)
    absolute("delivered_power_W", "power the device sends into the propagating directions", scalars["delivered_relative_power"], delivered_bounds,
             estimate=outside)

    conventions = CONVENTIONS if "reflection_matrix" not in scalars else {**CONVENTIONS, "reflection_matrix": JONES_CONVENTION}
    if "subpixel_field" in scalars:
        conventions = {**conventions, "subpixel_field": SUBPIXEL_CONVENTION}
    doc_arrays: dict[str, Any] = {"conventions": conventions, "summary": _json({k: v for k, v in scalars.items() if k not in ("assumptions",)})}
    if isinstance(output, FourierLensOutputV1):
        doc_arrays["focal_plane"] = _json(arrays)
        grid_rel = scalars["grid_relative_power"]
        grid_bounds = scalars.get("grid_relative_power_bounds")
        if domain_check is not None and not domain_check.within and outside is None:
            estimate = ValueBasis(kind=ValueKind.ESTIMATE, validity=(domain_check,))
            mapped("focal_plane_relative_irradiance", "relative irradiance on the back focal plane (1/mm^2)", "focal_plane", estimate)
            relative("grid_relative_power", "fraction of the incident power on the array within the focal-plane grid", grid_rel, estimate=estimate)
        else:
            mapped("focal_plane_relative_irradiance", "relative irradiance on the back focal plane (1/mm^2)", "focal_plane")
            relative("grid_relative_power", "fraction of the incident power on the array within the focal-plane grid", grid_rel, grid_bounds,
                     estimate=scaled)
            absolute("grid_power_W", "power within the focal-plane grid", grid_rel, grid_bounds)
    elif output.kind == "DIRECTIONS":
        doc_arrays["directions"] = _json(arrays)
        grid_bounds = scalars.get("grid_relative_power_bounds")
        mapped("directions_relative_density", "relative power per unit direction cosine squared", "directions")
        relative("grid_relative_power", "fraction of the incident power on the array within the direction grid", scalars["grid_relative_power"], grid_bounds,
                 estimate=scaled)
        absolute("grid_power_W", "power within the direction grid", scalars["grid_relative_power"], grid_bounds)
    elif output.kind == "ORDERS":
        doc_arrays["orders"] = _json({"rows": scalars["orders"], **scalars["order_grid"]})
        table_bounds = scalars.get("table_relative_power_bounds")
        mapped("order_relative_powers", "fraction of the incident power on the array in each order", "orders")
        relative("table_relative_power", "fraction of the incident power on the array in the listed orders", scalars["table_relative_power"], table_bounds,
                 estimate=scaled)
        absolute("table_power_W", "power in the listed orders", scalars["table_relative_power"], table_bounds)
    elif isinstance(output, CollectionOutputV1):
        collected = scalars["collection"]
        doc_arrays["collection"] = _json(collected)
        plane_scope = scope.model_copy(update={"observation_id": output.observation_id})
        collected_bounds = collected.get("relative_power_bounds")
        near = (ValueBasis(kind=ValueKind.ESTIMATE, validity=(far_field_check,))
                if outside is None and far_field_check is not None and not far_field_check.within else scaled)
        relative("collected_relative_power", f"fraction of the incident power on the array through the active area of {output.observation_id}",
                 collected["relative_power"], collected_bounds, plane_scope, estimate=near)
        quantities.append(_absolute("collected_power_W", f"power through the active area of {output.observation_id}", collected["relative_power"],
                                    normalization, plane_scope, collected_bounds, near))
    elif isinstance(output, DevicePlaneOutputV1):
        doc_arrays["device_plane"] = _json(arrays)
        where = "pixel centres" if "subpixel_field" not in scalars else "samples of the pattern's sub-pixel field"
        mapped("device_plane_field", f"reflected relative field at the illuminated {where} (sqrt(1/mm^2))", "device_plane", outside)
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
    out = kernel.modulator_field(m, pattern, m.pattern.content, beams, parsed, collection=collection, subpixel_fields=m.pattern.subpixel_fields)
    medium = library.evaluator(surf.medium_pos).index(out.scalars["wavelength_nm"])[0]
    return _analysis(results, device_id, surf, parsed, out, None if medium is None else float(medium), m.pattern.sha256)


__all__ = ["COLLECTION_OBSTRUCTED", "DEFAULT_REQUEST", "NOT_A_MODULATOR", "OBSERVATION_NOT_FOUND", "PATTERN_NOT_IN_RUN", "modulator_field_of_run"]
