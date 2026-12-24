"""Image quality of an assembled lens at stated sensor points, without assuming rotational symmetry.

``sensor_imaging`` takes an Engine request and a ``SensorImagingRequestV1``. Every (field, colour) pair is traced on its own through
the as-built surfaces (``results.sequential``). ``results.pupil_transfer`` turns those rays into a complex transfer and a projected
irradiance. This module combines colours, refines the pupil, and reports.

Rules that the report keeps:

* The combined transfer is ``sum(w D H) / sum(w D)`` over colours, in one image frame, before its modulus is taken. ``D`` is the area a
  colour transmits, so losses are counted once and there is no pixel response.
* Relative illumination sums the colours' irradiances at a sensor point before it divides by the same sum at this assembly's own
  axial image point.
* A number is stated only when two successive pupil densities agree within the caller's tolerances, on the same side of all of the
  caller's crossing levels. Otherwise it is ``UNAVAILABLE``, with the densities' values under ``numerical``. Without a tolerance those values
  are the measurement, and the report says that convergence was not checked.
* ``cause`` separates ``PHYSICAL`` (light is proven blocked), ``MODEL`` (missing data or physics) and ``NUMERICAL`` (not resolved). An
  unusable request or train raises ``SequentialError`` instead.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from ..contracts.request import ValidationRequest
from ..contracts.sensor_imaging import SENSOR_IMAGING_VERSION, SensorFieldV1, SensorImagingRequestV1
from ..manifest import hash_exact
from ..math.vectors import dot
from ..optics import apertures
from . import sensor_sfr as sfr
from .imaging_otf import combine_transfer
from .pupil_transfer import (
    Box,
    Chief,
    Found,
    Issues,
    LineTransfer,
    Losses,
    Tally,
    arriving,
    blocked_by,
    chief_ray,
    direction_box,
    entrance_pupil,
    focal_length,
    irradiance,
    launch_box,
    launch_frame,
    line_transfer,
)
from .quantity import modeled, unavailable
from .radiometry import _model_limits, _RunRequest
from .sequential import FieldFrame, Medium, SequentialError, SequentialTrain, azimuth_axes, field_frame, sequential_train
from .train_geometry import train_geometry

Array = NDArray[np.float64]

SENSOR_IMAGING_SCHEMA = "os-optics.sensor-imaging"
PHYSICAL, MODEL, NUMERICAL = "PHYSICAL", "MODEL", "NUMERICAL"
FIELD_BLOCKED = "FIELD_BLOCKED"
PUPIL_NOT_FOUND = "PUPIL_NOT_FOUND"
NOT_CONVERGED = "NOT_CONVERGED"
NOT_CHECKED = "CONVERGENCE_NOT_CHECKED"
CHIEF_RAY_UNDEFINED = "CHIEF_RAY_UNDEFINED"
PHASE_UNDERSAMPLED = "PHASE_UNDERSAMPLED"
NO_AXIS_REFERENCE = "NO_AXIS_REFERENCE"
STOP_NOT_LIMITING = "STOP_NOT_LIMITING"
ENTRANCE_PUPIL_UNDEFINED = "ENTRANCE_PUPIL_UNDEFINED"
MTF_AXES = ("meridional", "sagittal")
_UNDERSAMPLED = "the path difference changes by more than half a wave between samples"
#: Reasons that leave a colour without a transfer while the light it transmits is still known.
_TRANSFER_ONLY = frozenset({"PUPIL_MAP_NOT_RESOLVED", "PUPIL_FOLDED", "ZERO_FLUX"})

Clock = Callable[[], float]


@dataclass(frozen=True)
class _Ready:
    """What stays fixed during a calculation."""

    ask: SensorImagingRequestV1
    train: SequentialTrain
    axes: tuple[Array, Array]
    media: tuple[Medium, ...]
    reference: Medium
    losses: Losses
    weights: Array
    traces: tuple[tuple[int, ...], ...]  # sensor shifts by index. Those of one group share their rays
    moved: tuple[SequentialTrain, ...]
    outside: tuple[str, str] | None  # a wavelength no model of the train covers: nothing is traced


@dataclass
class _Level:
    """One field at one pupil density. Lists run over the sensor shifts."""

    samples: int
    transfer: NDArray[np.complex128]  # (shift, axis, frequency), all colours
    known: NDArray[np.bool_]  # shifts with a transfer
    coarse: NDArray[np.bool_]  # like ``transfer``: the phase of some colour changes too fast between samples
    transfer_issues: list[Issues]
    colours: NDArray[np.complex128]  # (colour, shift, axis, frequency), each over its own DC
    colours_known: NDArray[np.bool_]  # like ``colours``: a usable number
    colour_issues: dict[tuple[int, int], Issues] = field(default_factory=dict)  # (colour, shift), of its transfer
    lines: dict[tuple[int, int], LineTransfer] = field(default_factory=dict)  # (trace, colour)
    irradiance: list[float | None] = field(default_factory=list)
    irradiance_issues: list[Issues] = field(default_factory=list)
    colour_light: list[list[tuple[float | None, Issues]]] = field(default_factory=list)  # per shift and colour: projected sr
    traced: int = 0
    seconds: float | None = None

    def value(self, shift: int, axis: int, frequency: int) -> float | None:
        if not self.known[shift] or self.coarse[shift, axis, frequency] or not self.transfer_issues[shift].clean:
            return None
        return float(abs(self.transfer[shift, axis, frequency]))

    def issues(self, shift: int, axis: int, frequency: int) -> Issues:
        found = self.transfer_issues[shift]
        if found.clean and self.coarse[shift, axis, frequency]:
            return Issues(numerical={PHASE_UNDERSAMPLED: _UNDERSAMPLED})
        return found


@dataclass
class _Pupil:
    """Where the light of a field enters, per colour, for the sensor shifts that share a trace."""

    boxes: list[Box | None]
    searches: list[Tally]
    blocked: list[dict[str, float] | None]
    arriving: list[Box | None]  # directions on the sensor

    @property
    def dark(self) -> bool:
        """Every colour is proven blocked."""

        return all(b is not None for b in self.blocked)

    @property
    def lost(self) -> bool:
        """Some colour finds no light, and nothing proves why."""

        return any(box is None and why is None for box, why in zip(self.boxes, self.blocked, strict=True))


@dataclass
class _Field:
    spec: SensorFieldV1
    frame: FieldFrame
    chief: list[Chief | None]  # per shift
    directions: Array  # (axis, uv): unit frequency vectors on the sensor
    frequencies: tuple[float, ...]  # the requested ones, then with a detector the Nyquist frequency of each axis
    pupils: list[_Pupil] = field(default_factory=list)  # per trace
    reverse: dict[tuple[int, int], Found] = field(default_factory=dict)  # directions of the light at the reference point, per (colour, shift)
    levels: list[_Level] = field(default_factory=list)

    def pupil(self, ready: _Ready, shift: int) -> _Pupil | None:
        """The pupil that serves a sensor shift, when it was searched."""

        return next((p for p, members in zip(self.pupils, ready.traces, strict=False) if shift in members), None)


def _prepare(request: ValidationRequest, ask: SensorImagingRequestV1, run: _RunRequest | None) -> _Ready:
    train = sequential_train(request, ask.observation_id, optical_axis=ask.optical_axis, stop_surface_id=ask.stop_surface_id)
    if train.stop is None:
        raise SequentialError("STOP_REQUIRED", "name stop_surface_id: the chief ray needs exactly one aperture stop")
    shared = ask.reuse_rays and train.before_sensor(ask.sensor_shifts_mm)
    colours = [(s.wavelength_nm, s.weight) for s in ask.spectrum]
    limits = _model_limits(run, train, [*colours, (ask.reference_wavelength_nm, 1.0)]) if run is not None else {}
    each = tuple(range(len(ask.sensor_shifts_mm)))
    return _Ready(ask, train, azimuth_axes(train, ask.azimuth_axis), tuple(train.medium(s.wavelength_nm) for s in ask.spectrum),
                  train.medium(ask.reference_wavelength_nm), Losses(ask.interface_loss, ask.bulk_loss),
                  np.array([s.weight for s in ask.spectrum]), (each,) if shared else tuple((i,) for i in each), tuple(train.moved(s) for s in ask.sensor_shifts_mm),
                  next(iter(limits.values()), None))


def _on_sensor(ready: _Ready, spec: SensorFieldV1) -> Array:
    """Unit vectors along and across the field's azimuth in the sensor's ``(u, v)`` coordinates."""

    frame = field_frame(ready.train, ready.axes, 0.0, spec.azimuth_deg)
    image = ready.train.image
    along = np.array([float(frame.ex @ image.u_axis), float(frame.ex @ image.v_axis)])
    along /= np.linalg.norm(along)
    across = np.array([-along[1], along[0]])
    if float(across @ [frame.ey @ image.u_axis, frame.ey @ image.v_axis]) < 0:
        across = -across
    return np.array([along, across])


def _field(ready: _Ready, spec: SensorFieldV1) -> _Field:
    frame = field_frame(ready.train, ready.axes, spec.angle_deg, spec.azimuth_deg)
    chief = [chief_ray(t, ready.reference, ready.axes, spec.angle_deg, spec.azimuth_deg) for t in ready.moved]
    directions, frequencies = _on_sensor(ready, spec), ready.ask.frequencies_cyc_per_mm
    if ready.ask.detector is not None:
        frequencies += tuple(sfr.nyquist(ready.ask.detector, along) for along in directions)
    return _Field(spec, frame, chief, directions, frequencies)


def _find(ready: _Ready, item: _Field, level: _Level) -> None:
    """Locate the lit pupil of every colour once per trace, or prove that there is none. A body between two sensor positions can
    block one of them only, so positions that do not share their rays are searched on their own."""

    if item.pupils:
        return
    for members in ready.traces:
        train, pupil = ready.moved[members[0]], _Pupil([], [], [], [])
        for medium in ready.media:
            found = launch_box(train, medium, item.frame)
            level.traced += found.traced
            pupil.boxes.append(found.box)
            pupil.searches.append(found.tally)
            pupil.blocked.append(blocked_by(train, medium, item.frame) if found.box is None else None)
            pupil.arriving.append(arriving(train, found))
        item.pupils.append(pupil)


def _merge(into: Issues, other: Issues, prefix: str) -> None:
    for own, more in ((into.model, other.model), (into.numerical, other.numerical)):
        for code, message in more.items():
            own.setdefault(code, f"{prefix}: {message}")


def _transfer(ready: _Ready, item: _Field, level: _Level) -> None:
    """Fill the level's polychromatic transfer for every sensor shift."""

    for trace, (members, pupil) in enumerate(zip(ready.traces, item.pupils, strict=True)):
        if pupil.dark:
            continue
        usable = []
        for shift in members:
            if pupil.lost:
                level.transfer_issues[shift].numerical[PUPIL_NOT_FOUND] = (
                    "no launched ray reaches the sensor, and no single body is shown to block them")
            elif item.chief[shift] is None:
                level.transfer_issues[shift].numerical[CHIEF_RAY_UNDEFINED] = "no ray through the stop centre reaches the sensor"
            else:
                usable.append(shift)
        if usable:
            _trace_transfer(ready, item, level, trace, pupil, usable)


def _trace_transfer(ready: _Ready, item: _Field, level: _Level, trace: int, pupil: _Pupil, shifts: list[int]) -> None:
    """The transfer at sensor shifts that share their rays."""

    ask, issues = ready.ask, Issues()
    references = np.array([item.chief[s].uv for s in shifts])  # type: ignore[union-attr]
    values = np.zeros((len(ready.media), len(shifts), len(MTF_AXES), len(item.frequencies)), dtype=np.complex128)
    flux, failed = np.zeros(len(ready.media)), False
    for k, (medium, box) in enumerate(zip(ready.media, pupil.boxes, strict=True)):
        if box is None:  # proven dark: this colour adds no light
            continue
        line = line_transfer(ready.moved[shifts[0]], medium, item.frame, box, level.samples, references,
                             [ask.sensor_shifts_mm[s] for s in shifts], item.directions, item.frequencies, ready.losses,
                             transfer=ask.mtf)
        level.lines[trace, k] = line
        level.traced += line.traced
        dark = set(line.issues.model) == {"ZERO_FLUX"} and not line.issues.numerical
        if not dark:
            _merge(issues, line.issues, f"{medium.wavelength_nm:g} nm")
        flux[k] = line.flux_mm2
        if line.values is None:
            failed |= not dark
        else:
            values[k] = line.values
            coarse = line.phase_steps > math.pi
            level.coarse[shifts] |= coarse
            level.colours[k, shifts] = line.values
            level.colours_known[k, shifts] = ~coarse & line.issues.clean
        for shift in shifts:
            level.colour_issues[k, shift] = line.issues
    if not failed and issues.clean and ask.mtf:
        if flux.max() > 0.0:
            level.transfer[shifts], level.known[shifts] = combine_transfer(ready.weights, flux, values), True
        else:
            issues.model["ZERO_FLUX"] = "the lens transmits no light of any colour, so its transfer is undefined"
    for shift in shifts:
        level.transfer_issues[shift] = issues


def _light(ready: _Ready, item: _Field, level: _Level, colour: int, shift: int) -> Found | None:
    """The directions from which one colour reaches the reference point of a sensor position. ``None`` for a field proven blocked.

    Each position is searched from the directions of the field's light, which positions without a body between them share."""

    if (colour, shift) in item.reverse:
        return item.reverse[colour, shift]
    members = next(m for m in ready.traces if shift in m)
    pupil = item.pupils[ready.traces.index(members)]
    if pupil.blocked[colour] is not None:
        return None
    found = direction_box(ready.moved[shift], ready.media[colour], item.chief[shift].uv, pupil.arriving[colour])  # type: ignore[union-attr]
    level.traced += found.traced
    item.reverse[colour, shift] = found
    return found


def _irradiance(ready: _Ready, item: _Field, level: _Level) -> None:
    """Fill the level's projected irradiance at the reference chief-ray point of every sensor shift."""

    for i, train in enumerate(ready.moved):
        issues, light, chief = Issues(), [], item.chief[i]
        colours: list[tuple[float | None, Issues]] = []
        level.irradiance_issues.append(issues)
        level.colour_light.append(colours)
        if chief is None:
            issues.numerical[CHIEF_RAY_UNDEFINED] = "no ray through the stop centre reaches the sensor"
            level.irradiance.append(None)
            continue
        for k, medium in enumerate(ready.media):
            found = _light(ready, item, level, k, i)
            if found is None or found.box is None:
                nothing = Issues(numerical={PUPIL_NOT_FOUND: "no sampled direction reaches this sensor point" if found is not None else
                                            "clear apertures or absorbers stop all of the field's light"})
                _merge(issues, nothing, f"{medium.wavelength_nm:g} nm")
                colours.append((None, nothing))
                continue
            row = irradiance(train, medium, chief.uv, found.box, level.samples, ready.losses, found.lit)
            if row.lit is not None:  # the next density needs rays only beside this one's light
                item.reverse[k, i] = found._replace(lit=row.lit)
            light.append(row)
            colours.append((row.projected_sr if row.issues.clean else None, row.issues))
            level.traced += row.traced
            _merge(issues, row.issues, f"{medium.wavelength_nm:g} nm")
        complete = issues.clean and len(light) == len(ready.media)
        level.irradiance.append(math.fsum(w * row.projected_sr for w, row in zip(ready.weights, light, strict=True)) if complete else None)


def _compute(ready: _Ready, item: _Field, samples: int, clock: Clock | None, *, transfer: bool) -> _Level:
    shape = len(ready.moved), len(MTF_AXES), len(item.frequencies)
    each = len(ready.media), *shape
    level = _Level(samples, np.zeros(shape, dtype=np.complex128), np.zeros(len(ready.moved), dtype=bool), np.zeros(shape, dtype=bool),
                   [Issues() for _ in ready.moved], np.zeros(each, dtype=np.complex128), np.zeros(each, dtype=bool))
    start = clock() if clock is not None else 0.0
    item.levels.append(level)
    if ready.outside is not None:
        code, message = ready.outside
        level.transfer_issues = [Issues(model={code: message}) for _ in ready.moved]
        level.irradiance_issues = [Issues(model={code: message}) for _ in ready.moved]
        level.irradiance = [None for _ in ready.moved]
        return level
    _find(ready, item, level)
    if transfer:
        _transfer(ready, item, level)
    if ready.ask.relative_illumination:
        _irradiance(ready, item, level)
    level.seconds = clock() - start if clock is not None else None
    return level


# ----------------------------------------------------------------------------------------------- refinement


@dataclass(frozen=True)
class _Series:
    """One number at successive densities. ``None`` where a density has no usable value."""

    samples: tuple[int, ...]
    values: tuple[float | None, ...]
    tolerance: float | None  # ``None``: the caller compares nothing
    crossing: tuple[float, ...] = ()
    relative: bool = False  # differences are fractions of the finer value

    @property
    def differences(self) -> list[float | None]:
        def change(a: float | None, b: float | None) -> float | None:
            if a is None or b is None or (self.relative and b == 0.0):
                return None
            return abs(b - a) / abs(b) if self.relative else abs(b - a)

        return [change(a, b) for a, b in zip(self.values, self.values[1:], strict=False)]

    @property
    def crossed(self) -> list[float]:
        """Crossing levels between the last two values."""

        if len(self.values) < 2 or self.values[-1] is None or self.values[-2] is None:
            return []
        a, b = self.values[-2:]
        return [c for c in self.crossing if (a >= c) != (b >= c)]  # type: ignore[operator]

    @property
    def settled(self) -> bool:
        change = self.differences[-1] if len(self.values) > 1 else None
        return self.tolerance is not None and change is not None and change <= self.tolerance and not self.crossed

    def numerical(self) -> dict[str, Any]:
        return {"pupil_samples": list(self.samples), "values": list(self.values),
                "relative_differences" if self.relative else "differences": self.differences,
                "tolerance": self.tolerance, "levels_crossed": self.crossed, "converged": None if self.tolerance is None else self.settled}


def _mtf_series(ready: _Ready, item: _Field, shift: int, axis: int, frequency: int) -> _Series:
    return _Series(tuple(v.samples for v in item.levels), tuple(v.value(shift, axis, frequency) for v in item.levels),
                   ready.ask.convergence.mtf_absolute, ready.ask.crossing_levels.mtf)


def _irradiance_series(ready: _Ready, item: _Field, shift: int) -> _Series:
    """The irradiance itself. Its ratio to the axis can settle earlier, and on the axis that ratio is always one."""

    return _Series(tuple(v.samples for v in item.levels), tuple(v.irradiance[shift] for v in item.levels),
                   ready.ask.convergence.relative_illumination_absolute, relative=True)


def _illumination_series(ready: _Ready, item: _Field, axis: _Field, shift: int) -> _Series:
    base = {v.samples: v.irradiance[shift] for v in axis.levels}
    values = []
    for v in item.levels:
        top, bottom = v.irradiance[shift], base.get(v.samples)
        values.append(None if top is None or not bottom else top / bottom)
    return _Series(tuple(v.samples for v in item.levels), tuple(values), ready.ask.convergence.relative_illumination_absolute,
                   ready.ask.crossing_levels.relative_illumination)


def _settled(ready: _Ready, item: _Field, axis: _Field) -> bool:
    """Whether another density could not change what the report states. Missing data or a proven block cannot improve. A quantity without
    a tolerance never settles, so every requested density is measured."""

    ask = ready.ask
    for s in range(len(ask.sensor_shifts_mm)):
        pupil = item.pupil(ready, s)
        if ask.mtf and not (pupil is not None and pupil.dark) and not item.levels[-1].transfer_issues[s].model:
            wanted = [(a, f) for a in range(len(MTF_AXES)) for f in range(len(ask.frequencies_cyc_per_mm))]
            if ask.detector is not None:
                wanted += [(a, len(ask.frequencies_cyc_per_mm) + a) for a in range(len(MTF_AXES))]
            if not all(_mtf_series(ready, item, s, a, f).settled for a, f in wanted):
                return False
        if ask.relative_illumination and not item.levels[-1].irradiance_issues[s].model:
            if not (_illumination_series(ready, item, axis, s).settled and _irradiance_series(ready, item, s).settled):
                return False
    return True


# ------------------------------------------------------------------------------------------------- reporting


def _missing(unit: str, cause: str, code: str, message: str, **more: Any) -> dict[str, Any]:
    return {**unavailable(unit, code, message), "cause": cause, **more}


_Why = tuple[str, str, str]  # cause, reason, message


def _why(issues: Issues) -> _Why | None:
    return next(((cause, *item) for cause, found in ((MODEL, issues.model), (NUMERICAL, issues.numerical)) for item in found.items()), None)


def _stated(series: _Series, whys: list[_Why | None], basis: str, unit: str = "1") -> dict[str, Any]:
    """A number with its density series. ``whys`` holds what each density lacks. A comparison needs the last densities only. Without a
    tolerance each density is a reading of its own, so any missing one gives the reason."""

    lacking = [(n, why) for n, value, why in zip(series.samples, series.values, whys, strict=True) if value is None and why is not None]
    more = {"numerical": {**series.numerical(), "missing": [
        {"pupil_samples": n, "cause": cause, "reason": reason, "message": message} for n, (cause, reason, message) in lacking]}}
    if series.settled:
        return {**modeled(unit, basis, value=series.values[-1]), **more}
    problem = lacking[0][1] if series.tolerance is None and lacking else whys[-1]
    if problem is not None:
        return _missing(unit, *problem, **more)
    if series.tolerance is None:
        return _missing(unit, NUMERICAL, NOT_CHECKED, "no tolerance is stated, so the pupil densities are not compared", **more)
    if len(series.samples) < 2:
        return _missing(unit, NUMERICAL, NOT_CHECKED, "one pupil density cannot show convergence", **more)
    if series.differences[-1] is None:
        return _missing(unit, NUMERICAL, NOT_CONVERGED, "only the last pupil density gives a value, so nothing confirms it", **more)
    reason = "lie on different sides of a crossing level" if series.crossed else "differ by more than the tolerance"
    return _missing(unit, NUMERICAL, NOT_CONVERGED, f"the last two pupil densities {reason}", **more)


def _blocked(pupil: _Pupil) -> dict[str, Any]:
    names = sorted({name for why in pupil.blocked if why for name in why})
    return _missing("1", PHYSICAL, FIELD_BLOCKED, "clear apertures or absorbers stop all of the field's light: " + ", ".join(names))


def _names(train: SequentialTrain, tally: Tally) -> dict[str, Any]:
    faces = [s.surface_id for s in train.faces]
    where = {len(faces): "sensor leg", -1: "object leg"}
    return {"launched": tally.launched, "passed": tally.passed,
            "lost": [{"reason": reason, "at": where.get(at) or faces[at], "rays": n} for reason, at, n in tally.lost]}


def _outside(ready: _Ready, unit: str) -> dict[str, Any] | None:
    return None if ready.outside is None else _missing(unit, MODEL, *ready.outside)


def _distortion(chief: Chief | None, axis: Chief | None, along: Array, angle_deg: float, focal_mm: float | None,
                missing: str) -> dict[str, Any]:
    """Chief-ray displacement from the axial image against ``f tan(angle)`` along the field's azimuth."""

    if chief is None or axis is None:
        return _missing("1", NUMERICAL, CHIEF_RAY_UNDEFINED, "no ray through the stop centre reaches the sensor")
    if angle_deg == 0.0:
        return _missing("1", MODEL, "ON_AXIS", "distortion is relative to a non-zero ideal image height")
    if focal_mm is None:
        return _missing("1", MODEL, missing, "no focal length to compare with")
    moved = chief.uv - axis.uv
    ideal = focal_mm * math.tan(math.radians(angle_deg)) * along[0]
    height = float(np.linalg.norm(ideal))
    error = moved - ideal
    return {**modeled("1", "(displacement - ideal) / |ideal|, split along and across the ideal image vector",
                      value=float(error @ ideal) / height**2), "across": float(error @ along[1]) / height,
            "magnitude": float(np.linalg.norm(error)) / height, "ideal_mm": ideal.tolist(), "displacement_mm": moved.tolist()}


def _chief_doc(ready: _Ready, chief: Chief | None) -> dict[str, Any]:
    if chief is None:
        return _missing("mm", NUMERICAL, CHIEF_RAY_UNDEFINED, "no ray through the stop centre reaches the sensor")
    image = ready.train.image
    area = image.interaction.active_aperture or image.aperture
    inside = bool(apertures.inside(area, chief.uv[0:1], chief.uv[1:2], ready.train.cfg.aperture_edge_tol_mm)[0])
    cosine = abs(float(dot(chief.direction, image.normal)))
    return {**modeled("mm", "geometric ray through the stop centre at the reference wavelength", value=chief.uv.tolist()),
            "direction": chief.direction.tolist(), "incidence_deg": math.degrees(math.acos(min(1.0, cosine))), "inside_sensor": inside}


def _modulus(ready: _Ready, item: _Field, pupil: _Pupil | None, shift: int, axis: int, frequency: int) -> dict[str, Any]:
    if pupil is not None and pupil.dark:
        return _blocked(pupil)
    doc = _stated(_mtf_series(ready, item, shift, axis, frequency), [_why(v.issues(shift, axis, frequency)) for v in item.levels],
                  "modulus of the flux-weighted complex transfer over all colours")
    if doc["status"] == "MODELED":
        value = item.levels[-1].transfer[shift, axis, frequency]
        doc["transfer"] = [float(value.real), float(value.imag)]
    return doc


def _position(ready: _Ready, items: list[_Field], axis: _Field, shift: int, efl: dict[str, float] | None) -> dict[str, Any]:
    ask, rows = ready.ask, []
    for item in items:
        pupil = item.pupil(ready, shift)
        row: dict[str, Any] = {"field_id": item.spec.field_id,
                               "chief_ray": _outside(ready, "mm") or _chief_doc(ready, item.chief[shift])}
        row["distortion"] = {
            "measured_focal_length": _outside(ready, "1") or _distortion(item.chief[shift], axis.chief[shift], item.directions, item.spec.angle_deg,
                                                 efl["efl_mm"] if efl else None, "FOCAL_LENGTH_UNDEFINED")}
        if ask.prescribed_focal_length_mm is not None:
            row["distortion"]["prescribed_focal_length"] = _outside(ready, "1") or _distortion(
                item.chief[shift], axis.chief[shift], item.directions, item.spec.angle_deg, ask.prescribed_focal_length_mm, "NOT_STATED")
        if ask.mtf:
            row["mtf"] = [{"frequency_cyc_per_mm": frequency, **{name: _modulus(ready, item, pupil, shift, a, f) for a, name in enumerate(MTF_AXES)}}
                          for f, frequency in enumerate(ask.frequencies_cyc_per_mm)]
            if ask.detector is not None:
                count = len(ask.frequencies_cyc_per_mm)
                row["sfr"] = {name: sfr.response(ask.detector, item.directions[a], [(m["frequency_cyc_per_mm"], m[name]) for m in row["mtf"]],
                                                 (item.frequencies[count + a], _modulus(ready, item, pupil, shift, a, count + a)))
                              for a, name in enumerate(MTF_AXES)}
        if ask.relative_illumination:
            row["relative_illumination"] = _illumination(ready, item, axis, shift)
        if ask.colour_evidence:
            row["levels"] = _evidence(ready, item, shift)
        rows.append(row)
    return {"sensor_shift_mm": ask.sensor_shifts_mm[shift], "fields": rows, "extremes": _extremes(ask, rows)}


def _illumination(ready: _Ready, item: _Field, axis: _Field, shift: int) -> dict[str, Any]:
    base = {v.samples: v for v in axis.levels}
    own = [_why(v.irradiance_issues[shift]) for v in item.levels]

    def without_axis(level: _Level) -> _Why | None:
        reference = base[level.samples]
        if reference.irradiance[shift]:
            return None
        cause, _, message = _why(reference.irradiance_issues[shift]) or (MODEL, "", "the axial point is dark")
        return cause, NO_AXIS_REFERENCE, "the axial image point has no usable irradiance: " + message

    doc = _stated(_illumination_series(ready, item, axis, shift), [why or without_axis(v) for why, v in zip(own, item.levels, strict=True)],
                  "colour-summed projected irradiance over the same sum at the axial image point")
    doc["projected_irradiance"] = _stated(_irradiance_series(ready, item, shift), own, "weighted sum over colours of the integral of T du dv", "sr")
    return doc


def _evidence(ready: _Ready, item: _Field, shift: int) -> list[dict[str, Any]]:
    """The terms of the sums over colours at every density, converged or not. ``None`` where a term is unusable, with the reason."""

    trace = next(i for i, members in enumerate(ready.traces) if shift in members)
    return [{"pupil_samples": level.samples, "colours": [_colour(ready, item, level, trace, shift, k) for k in range(len(ready.media))]}
            for level in item.levels]


def _colour(ready: _Ready, item: _Field, level: _Level, trace: int, shift: int, colour: int) -> dict[str, Any]:
    ask, missing = ready.ask, []

    def note(quantity: str, issues: Issues, **where: Any) -> None:
        for cause, found in ((MODEL, issues.model), (NUMERICAL, issues.numerical)):
            missing.extend({"quantity": quantity, **where, "cause": cause, "reason": code, "message": message} for code, message in found.items())

    line, issues = level.lines.get((trace, colour)), level.colour_issues.get((colour, shift), level.transfer_issues[shift])
    dark = bool(item.pupils) and item.pupils[trace].blocked[colour] is not None
    if dark:  # proven: the colour adds nothing to the sums, so its transfer is not missing from them
        flux: float | None = 0.0
    elif line is None or not {*issues.model, *issues.numerical} <= _TRANSFER_ONLY:
        flux = None
        note("transmitted_dc", issues)
    else:
        flux = line.flux_mm2
    row: dict[str, Any] = {
        "wavelength_nm": ready.media[colour].wavelength_nm, "weight": float(ready.weights[colour]), "transmitted_dc_mm2": flux,
        "transmitted_dc": None if flux is None else flux / _incident_area(ready.train),
        "clear_area_mm2": 0.0 if dark else None if line is None else line.clear_area_mm2,
        "rays": _names(ready.moved[shift], item.pupils[trace].searches[colour] if line is None else line.tally) if item.pupils else None}
    if ask.mtf:
        row["transfer"] = []
        if not dark:
            note("transfer", issues)
        for f, frequency in enumerate(ask.frequencies_cyc_per_mm):
            entry: dict[str, Any] = {"frequency_cyc_per_mm": frequency}
            for a, name in enumerate(MTF_AXES):
                value, usable = level.colours[colour, shift, a, f], bool(level.colours_known[colour, shift, a, f])
                entry[name] = [float(value.real), float(value.imag)] if usable else None
                if not usable and not dark and issues.clean:
                    note("transfer", Issues(numerical={PHASE_UNDERSAMPLED: _UNDERSAMPLED}), axis=name, frequency_cyc_per_mm=frequency)
            row["transfer"].append(entry)
    if ask.relative_illumination:
        row["projected_sr"], light = level.colour_light[shift][colour] if level.colour_light and level.colour_light[shift] else (
            None, level.irradiance_issues[shift])
        note("projected_sr", light)
    row["unavailable"] = missing
    return row


def _extremes(ask: SensorImagingRequestV1, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The lowest (or largest) stated value and the field it comes from. Fields without a value are listed, never skipped silently."""

    def pick(entries: list[tuple[str, dict[str, Any]]], largest: bool = False) -> dict[str, Any]:
        known = [(name, q["value"]) for name, q in entries if q["status"] == "MODELED"]
        open_ = [name for name, q in entries if q["status"] != "MODELED" and q.get("reason") != "ON_AXIS"]
        found = (max(known, key=lambda e: abs(e[1])) if largest else min(known, key=lambda e: e[1])) if known else (None, None)
        return {"field_id": found[0], "value": found[1], "fields_without_value": open_}

    doc: dict[str, Any] = {"distortion": pick([(r["field_id"], r["distortion"]["measured_focal_length"]) for r in rows], largest=True)}
    if ask.mtf:
        doc["mtf"] = [{"frequency_cyc_per_mm": frequency, **{name: pick([(r["field_id"], r["mtf"][f][name]) for r in rows])
                                                          for name in MTF_AXES}}
                      for f, frequency in enumerate(ask.frequencies_cyc_per_mm)]
    if ask.detector is not None:
        doc["sfr_at_nyquist"] = {name: pick([(r["field_id"], r["sfr"][name]["sfr_at_nyquist"]) for r in rows]) for name in MTF_AXES}
    if ask.relative_illumination:
        doc["relative_illumination"] = pick([(r["field_id"], r["relative_illumination"]) for r in rows])
    return doc


def _trace_doc(ready: _Ready, item: _Field, trace: int, pupil: _Pupil) -> dict[str, Any]:
    """Ray evidence of the sensor shifts that share a trace."""

    train, last, colours = ready.moved[ready.traces[trace][0]], item.levels[-1], []
    for k, medium in enumerate(ready.media):
        line = last.lines.get((trace, k))
        if line is None:
            colours.append({"wavelength_nm": medium.wavelength_nm, "search": _names(train, pupil.searches[k]), "blocked_by": pupil.blocked[k]})
        else:
            colours.append({"wavelength_nm": medium.wavelength_nm, "transmitted_dc_mm2": line.flux_mm2, "clear_area_mm2": line.clear_area_mm2,
                            "rays": _names(train, line.tally), **line.diagnostics})
    return {"sensor_shifts_mm": [ready.ask.sensor_shifts_mm[s] for s in ready.traces[trace]],
            "status": "BLOCKED" if pupil.dark else PUPIL_NOT_FOUND if pupil.lost else "LIT", "colours": colours}


def _field_doc(ready: _Ready, item: _Field) -> dict[str, Any]:
    """Direction, ray evidence and ray budget of a field."""

    return {"field_id": item.spec.field_id, "angle_deg": item.spec.angle_deg, "azimuth_deg": item.spec.azimuth_deg,
            "direction": item.frame.direction.tolist(), "meridional_axis_uv": item.directions[0].tolist(),
            "sagittal_axis_uv": item.directions[1].tolist(),
            "traces": [_trace_doc(ready, item, i, pupil) for i, pupil in enumerate(item.pupils)],
            "levels": [{"pupil_samples": v.samples, "rays_traced": v.traced, "seconds": v.seconds} for v in item.levels]}


def _incident_area(train: SequentialTrain) -> float:
    """The part of the launch plane that holds every ray that can meet the lens (mm^2). The same for all fields, colours and densities."""

    frame = launch_frame(train)
    return float(np.prod(frame.hi - frame.lo))


def _f_number(ready: _Ready, efl: dict[str, float] | None) -> dict[str, Any]:
    """Measured focal length over the diameter of the axial entrance pupil, both at the reference wavelength."""

    if ready.outside is not None:
        return _missing("1", MODEL, *ready.outside)
    if efl is None:
        return _missing("1", MODEL, "FOCAL_LENGTH_UNDEFINED", "no finite first-order focal length about the axial chief ray")
    pupil = entrance_pupil(ready.train, ready.reference, ready.axes)
    if pupil is None:
        return _missing("1", MODEL, ENTRANCE_PUPIL_UNDEFINED, "no axial bundle outlines a circular stop")
    if not pupil.limiting:
        return _missing("1", MODEL, STOP_NOT_LIMITING, "another aperture or body takes axial light that would pass the stop",
                        stop_entrance_pupil_diameter_mm=pupil.diameter_mm)
    return {**modeled("1", "|measured focal length| / diameter of the circle with the area of the axial entrance pupil",
                      value=abs(efl["efl_mm"]) / pupil.diameter_mm), "entrance_pupil_diameter_mm": pupil.diameter_mm}


def _sensor_doc(train: SequentialTrain) -> dict[str, Any]:
    image = train.image
    return {"origin_mm": image.origin.tolist(), "u_axis": image.u_axis.tolist(), "v_axis": image.v_axis.tolist(),
            "normal": image.normal.tolist()}


def sensor_imaging(request: ValidationRequest | Mapping[str, Any] | _RunRequest, sensor_request: SensorImagingRequestV1 | Mapping[str, Any], *,
                   clock: Clock | None = None) -> dict[str, Any]:
    """Transfer, relative illumination and distortion at stated fields of an as-built direct refracting train.

    ``request`` is the Engine request of a lowered Project. ``clock`` (such as ``time.perf_counter``) adds timings, which are the only
    part of the report that varies between identical calls. Raises ``SequentialError`` for an invalid request or a train outside
    the model. All other limits are stated in the report."""

    run = request if isinstance(request, _RunRequest) else None
    request = run.engine if run is not None else request
    try:
        if not isinstance(request, ValidationRequest):
            request = ValidationRequest.model_validate(request)
        ask = (sensor_request if isinstance(sensor_request, SensorImagingRequestV1)
               else SensorImagingRequestV1.model_validate(sensor_request))
    except ValidationError as exc:
        raise SequentialError("SENSOR_IMAGING_INVALID", str(exc)) from None
    ready = _prepare(request, ask, run)
    items = [_field(ready, spec) for spec in ask.fields]
    axis = _field(ready, SensorFieldV1(field_id="axis", angle_deg=0.0))
    open_ = list(range(len(items)))
    for samples in ask.pupil_samples:
        if ask.relative_illumination:
            _compute(ready, axis, samples, clock, transfer=False)
        for i in list(open_):
            _compute(ready, items[i], samples, clock, transfer=True)
            if _settled(ready, items[i], axis):
                open_.remove(i)
        if not open_:
            break
    efl = focal_length(ready.train, ready.reference, ready.axes) if ready.outside is None else None
    train = ready.train
    diffractive = any(s.interaction.diffractive is not None for s in train.faces)
    return {
        "schema": SENSOR_IMAGING_SCHEMA, "schema_version": SENSOR_IMAGING_VERSION, "request_hash": hash_exact(request.model_dump(mode="json")),
        "sensor_request": ask.model_dump(mode="json"),
        "model": {
            "propagation": "direct sequential rays, geometric pupil field, scalar path and 3-D polarization overlap",
            "throughput": {"interfaces": ask.interface_loss, "bulk": ask.bulk_loss, "clipping": True},
            "not_included": ["ghost and scattered light", "pixel response", "diffraction at stops before the last pupil", "polarized object light",
                             *(["light in untraced diffraction orders"] if diffractive else [])],
            "transfer_kernel": "exp(-2 pi i f . r), r from each field's reference chief-ray point",
            "positive_sensor_shift": "away from the lens",
            **({} if ask.detector is None else {"sfr": sfr.model(ask.detector)})},
        "train": {"surfaces": [s.surface_id for s in train.faces], "media": list(train.media), "obstacles": [s.surface_id for s in train.obstacles],
                  "stop_surface_id": train.faces[train.stop].surface_id,  # type: ignore[index]
                  "optical_axis": train.axis.tolist(), "azimuth_axes": [a.tolist() for a in ready.axes]},
        "sensor": _sensor_doc(train), "geometry": train_geometry(train),
        "focal_length": _outside(ready, "mm") or ({**modeled("mm", "parabasal, about the axial chief ray at the reference wavelength", value=efl["efl_mm"]),
                          "principal_mm": [efl["shortest_mm"], efl["longest_mm"]]} if efl else
                         _missing("mm", MODEL, "FOCAL_LENGTH_UNDEFINED", "no finite first-order focal length about the axial chief ray")),
        "f_number": _f_number(ready, efl),
        "incident_area_mm2": _incident_area(train),
        "fields": [_field_doc(ready, item) for item in items],
        "positions": [_position(ready, items, axis, i, efl) for i in range(len(ask.sensor_shifts_mm))],
    }


def unavailable_quantities(doc: Mapping[str, Any]) -> list[tuple[float, str, str]]:
    """``(sensor shift, field, reason)`` of every requested image-quality number a report could not state. An axial field has no
    distortion by definition and is not listed for it. Nor is a quantity without a tolerance that has a reading at each density: the
    request asked for those measurements and for no comparison."""

    def given(quantity: Mapping[str, Any]) -> bool:
        numerical = quantity.get("numerical")
        return quantity["status"] == "MODELED" or quantity["reason"] == "ON_AXIS" or (
            quantity["reason"] == NOT_CHECKED and numerical["tolerance"] is None and None not in numerical["values"])

    found = []
    for position in doc["positions"]:
        for row in position["fields"]:
            numbers = [*row["distortion"].values(), *(m[a] for m in row.get("mtf", ()) for a in MTF_AXES),
                       *(row["sfr"][a]["sfr_at_nyquist"]["optical_mtf"] for a in MTF_AXES if "sfr" in row)]
            if "relative_illumination" in row:
                light = row["relative_illumination"]
                numbers.append(light if not given(light) else light["projected_irradiance"])
            found += [(position["sensor_shift_mm"], row["field_id"], q["reason"]) for q in numbers if not given(q)]
    return found


__all__ = ["MTF_AXES", "SENSOR_IMAGING_SCHEMA", "SequentialError", "sensor_imaging", "unavailable_quantities"]
