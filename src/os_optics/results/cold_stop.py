"""The exit pupil of an infrared lens at the cold stop of a cooled detector (``cold_stop``, ``ColdStopRequestV1``), as an analysis
document (``AnalysisResultV1``, analysis ``COLD_STOP``).

A detector point sees three kinds of direction. *Open* ones lead through the cold stop and the whole lens to the scene. *Warm*
ones lead through the cold stop and then to a mount, a rim or a stop at ambient temperature. *Blocked* ones end on the cold
shield, which is neither signal nor background. Two fractions describe the match, and they fail in opposite directions:

* ``cold_stop_efficiency`` is ``open / (open + warm)``. It falls when the cold stop is larger than the beam, so that the detector
  sees warm parts around the pupil. Blocked directions are left out, because counting them would hide the leak.
* ``cold_stop_fill_ratio`` is ``open / beam``, where the beam is what would reach the point from the scene without the cold
  stop and its shield. It falls when the cold stop cuts the beam. A lens whose cold stop is its aperture stop is cut on purpose.

Directions are weighed by projected solid angle, as the irradiance of a uniform scene is. They are sampled on a regular grid of
direction cosines, traced backwards through the assembled lens, and refined beside every edge.

The exit pupil is the image of the lens's own aperture stop seen from the detector. First order comes from finite differences of
real rays about the chief ray of the detector origin. Each detector point also gets its own real chief ray and marginal rays.
Distances are measured from the detector plane along the optical axis, positive towards the lens. A layer between the cold stop
and the detector shifts what is seen through it, so the pupil is compared with the cold stop *as seen* and not as built.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from ..analysis import completed, document
from ..contracts.analysis import (
    AnalysisResultV1,
    Completeness,
    Convergence,
    ConvergenceMethod,
    ModelBasis,
    NotFollowed,
    Quantity,
    QuantityScope,
)
from ..contracts.cold_stop import ColdStopRequestV1, HeightDatum
from ..contracts.request import ValidationRequest
from ..errors.status import QuantityState
from ..manifest import hash_exact
from ..math.vectors import dot
from ..optics import apertures
from ..scene.model import SurfaceG
from .direct_pupil import _vertex
from .pupil_transfer import (
    _AFOCAL,
    _CHIEF_TOL,
    _DIFFERENCE,
    _SEARCH_PASSES,
    Box,
    _length,
    _reverse,
    _ring,
    _search,
    _widen,
    aim,
    aim_rim,
    outline_diameter,
    rim_points,
)
from .sequential import APERTURE, MISSED, OCCULTED, PASSED, UNDETERMINED, SequentialError, SequentialTrain, out_of_scope, sequential_train

Array = NDArray[np.float64]
Codes = NDArray[np.int8]

COLD_STOP_ANALYSIS = "COLD_STOP"
COLD_STOP_ANALYSIS_VERSION = "1.0"
COLD_STOP_INVALID = "COLD_STOP_INVALID"
#: Two faces that limit the axial beam within this fraction of each other leave the aperture stop undecided.
STOP_TIE = 1e-3
#: A stated opening diameter equals the modelled one within this many mm.
DIAMETER_MATCH_MM = 1e-6
#: A sensor point this near the axis, relative to the train's length, lies on it.
_ON_AXIS_REL = 1e-9
#: What a direction leads to. ``_BEAM`` is added where it reaches the scene without the cold stop.
_BLOCKED, _WARM, _OPEN, _UNSOLVED = range(4)
_BEAM = 4
_KIND = 3

FIRST_ORDER = "exit_pupil_first_order"
DIRECTIONS = "reverse_directions"
GEOMETRY = "interface_geometry"

STATED, ONLY_STOP, LIMITS_AXIAL_BEAM, NOT_UNIQUE = "STATED", "ONLY_APERTURE_STOP", "LIMITS_AXIAL_BEAM", "NOT_UNIQUE"


@dataclass(frozen=True)
class ColdStopCase:
    """One state of a design: its Engine request, and the ids that name it in the document."""

    request: ValidationRequest
    engine_input_hash: str | None = None
    configuration_id: str | None = None


@dataclass(frozen=True)
class _Missing:
    """Why a number is not given."""

    reason: str
    message: str
    state: QuantityState = QuantityState.UNKNOWN


@dataclass(frozen=True)
class _FirstOrder:
    """Real rays beside one ray from the detector: at face ``i`` they meet ``hit[i] + place[i] @ x + turn[i] @ angle``."""

    hit: Array
    place: Array
    turn: Array

    def seen_at(self, face: int) -> float | None:
        """Distance along the ray at which the centre of a face is seen, or ``None`` for infinity."""

        inverse = 0.5 * float(np.trace(np.linalg.solve(self.turn[face], self.place[face])))
        return None if abs(inverse) <= _AFOCAL else 1.0 / inverse

    def spread(self, face: int) -> float:
        """Radius on a face per radian of a round cone at the detector (geometric mean)."""

        return math.sqrt(abs(float(np.linalg.det(self.turn[face]))))


@dataclass
class _Level:
    samples: int
    open: float
    warm: float
    beam: float
    unsolved: int

    @property
    def efficiency(self) -> float | None:
        seen = self.open + self.warm
        return self.open / seen if seen else None

    @property
    def fill(self) -> float | None:
        return self.open / self.beam if self.beam else None


@dataclass
class _Point:
    uv: Array
    row: dict[str, Any]
    levels: list[_Level] = field(default_factory=list)
    converged: bool | None = None
    corners: list[_Level] = field(default_factory=list)


class _Lens:
    """One assembled state, with the cold stop identified."""

    def __init__(self, request: ValidationRequest, ask: ColdStopRequestV1) -> None:
        self.ask = ask
        train = sequential_train(request, ask.interface.observation_id, optical_axis=ask.optical_axis, stop_surface_id=ask.stop_surface_id)
        self.names = [s.surface_id for s in train.faces]
        self.cold = self._index(ask.interface.cold_stop.surface_id)
        self.train = train
        self.medium = train.medium(ask.wavelength_nm)
        self._check_cold_stop()
        self.filters = {self._index(name) for layer in ask.interface.layers for name in layer.surface_ids if layer.role == "COLD_FILTER"}
        for layer in ask.interface.layers:
            for name in layer.surface_ids:
                if train.faces[self._index(name)].interaction.kind != "refract":
                    raise _invalid(f"{name}: a {layer.role} face must refract")
        if self.cold == 0:
            raise out_of_scope("no optical surface lies in front of the cold stop")
        self.back = -train.axis
        u = train.image.u_axis - float(dot(train.image.u_axis, self.back)) * self.back
        self.ex = u / np.linalg.norm(u)
        self.ey = np.cross(self.back, self.ex)
        self.open_train = self._without_cold_stop()

    def _index(self, name: str) -> int:
        if name not in self.names:
            raise _invalid(f"{name!r} is not a face of the train: {self.names}")
        return self.names.index(name)

    def _check_cold_stop(self) -> None:
        stated, face = self.ask.interface.cold_stop, self.train.faces[self.cold]
        if face.interaction.kind != "aperture_stop":
            raise _invalid(f"{face.surface_id}: the cold stop must be an aperture_stop surface")
        if face.aperture.shape != apertures.CIRCLE and (stated.opening_diameter_mm is not None or stated.opening_tolerance_mm is not None):
            raise _invalid(f"{face.surface_id}: a stated opening diameter needs a circular opening")
        if stated.opening_diameter_mm is not None and abs(stated.opening_diameter_mm - 2.0 * face.aperture.p1) > DIAMETER_MATCH_MM:
            raise _invalid(f"{face.surface_id}: the stated opening diameter {stated.opening_diameter_mm:g} mm differs from the surface's "
                           f"{2.0 * face.aperture.p1:g} mm")

    def _without_cold_stop(self) -> SequentialTrain:
        """The same lens without the cold stop and without every absorber wholly between it and the detector."""

        train, k = self.train, self.cold
        plane = train._extents[k].low
        kept = tuple(s for s, extent in zip(train.obstacles, train._extents[len(train.faces):], strict=True) if extent.low < plane)
        return replace(train, faces=train.faces[:k] + train.faces[k + 1:], media=train.media[:k] + train.media[k + 1:], obstacles=kept, stop=None)

    # ------------------------------------------------------------------------------------------------ first order

    def direction(self, q: Array) -> Array:
        """Unit vectors towards the lens from their two components across the axis."""

        along = np.sqrt(np.maximum(0.0, 1.0 - np.sum(q * q, axis=1)))
        return q[:, 0:1] * self.ex + q[:, 1:2] * self.ey + along[:, None] * self.back

    def point(self, uv: Array) -> Array:
        image = self.train.image
        return image.origin + uv[0] * image.u_axis + uv[1] * image.v_axis

    def first_order(self, direction: Array) -> _FirstOrder | None:
        ex = self.ex - float(self.ex @ direction) * direction
        ex = ex / np.linalg.norm(ex)
        ey = np.cross(direction, ex)
        step, turn = _DIFFERENCE * _length(self.train), _DIFFERENCE
        shifts = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float) @ np.array([ex, ey])
        still = np.zeros((4, 3))
        points = self.train.image.origin + step * np.vstack((np.zeros((1, 3)), shifts, still))
        directions = direction + turn * np.vstack((np.zeros((1, 3)), still, shifts))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        ok, hits = self.train.continue_back(self.medium, points, directions)
        if not ok.all():
            return None
        h = np.array(hits)  # (face, ray, uv)
        place = np.stack((h[:, 1] - h[:, 2], h[:, 3] - h[:, 4]), axis=2) / (2.0 * step)
        angle = np.stack((h[:, 5] - h[:, 6], h[:, 7] - h[:, 8]), axis=2) / (2.0 * turn)
        return _FirstOrder(h[:, 0], place, angle)

    def limits(self, view: _FirstOrder) -> list[tuple[float, int]]:
        """``(half angle in rad, face)`` at which each face but the cold stop ends the axial beam, smallest first."""

        found = []
        for i, face in enumerate(self.train.faces):
            reach = float(np.linalg.norm(view.turn[i], 2))
            if i != self.cold and reach > 0.0:
                found.append((max(0.0, apertures.room(face.aperture, *view.hit[i])) / reach, i))
        return sorted(found)

    def stop(self) -> tuple[int | None, str, list[tuple[float, int]]]:
        """The lens's aperture stop, how it was found, and the limits of the axial beam."""

        view = self.first_order(self.back)
        limits = self.limits(view) if view is not None else []
        if self.ask.stop_surface_id is not None:
            return self._index(self.ask.stop_surface_id), STATED, limits
        stops = [i for i, s in enumerate(self.train.faces) if s.interaction.kind == "aperture_stop" and i != self.cold]
        if len(stops) == 1:
            return stops[0], ONLY_STOP, limits
        if not limits or (len(limits) > 1 and limits[1][0] <= limits[0][0] * (1.0 + STOP_TIE)):
            return None, NOT_UNIQUE, limits
        return limits[0][1], LIMITS_AXIAL_BEAM, limits

    def aimed(self, uv: Array, stop: int, start: Array) -> tuple[Array, Array | None] | None:
        """Direction components of the real chief ray of a detector point, and of its rays to the rim of a circular stop."""

        opening, origin = self.train.faces[stop].aperture, self.point(uv)

        def hits(q: Array) -> Array | None:
            if not (np.sum(q * q, axis=1) < 1.0).all():
                return None
            ok, found = self.train.continue_back(self.medium, np.broadcast_to(origin, (len(q), 3)), self.direction(q), stop)
            return found[0] if ok.all() else None

        centre, tolerance = np.array([opening.offset_u, opening.offset_v]), _CHIEF_TOL * _length(self.train)
        chief = aim(hits, start[None, :], centre[None, :], _DIFFERENCE, tolerance)
        if chief is None:
            return None
        if opening.shape != apertures.CIRCLE:
            return chief[0], None
        return chief[0], aim_rim(hits, chief[0], centre, rim_points(centre, opening.p1), _DIFFERENCE, tolerance)

    # ------------------------------------------------------------------------------------------------ directions

    def classify(self, uv: Array, c: Array) -> Codes:
        rays = _reverse(self.train, self.medium, uv, c, False)
        real = np.sum(c * c, axis=1) < 1.0
        lost = ~rays.passed
        cold = ~real | (lost & (rays.lost_at >= self.cold))
        for i in self.filters:
            cold |= lost & (rays.lost_at == i) & np.isin(rays.loss, (APERTURE, MISSED, OCCULTED))
        code = np.where(rays.passed, _OPEN, np.where(cold, _BLOCKED, _WARM))
        beam = _reverse(self.open_train, self.medium, uv, c, False)
        code = np.where(real & ((rays.loss == UNDETERMINED) | (beam.loss == UNDETERMINED)), _UNSOLVED, code)
        return (code + np.where(beam.passed, _BEAM, 0)).astype(np.int8)

    def seen(self, uv: Array) -> Box | None:
        """A box around every direction that passes the cold stop or carries the beam."""

        def through(c: Array) -> Any:
            rays = _reverse(self.train.openings, self.medium, uv, c, False)
            passes = (np.sum(c * c, axis=1) < 1.0) & (rays.passed | (rays.lost_at < self.cold))
            return replace(rays, loss=np.where(passes, PASSED, np.where(rays.passed, MISSED, rays.loss)).astype(np.int8))

        whole = Box(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
        beam = self.open_train.openings  # an absorber can split what is seen, so the box is drawn around the openings alone
        boxes = [_search(through, whole).box, _search(lambda c: _reverse(beam, self.medium, uv, c, False), whole).box]
        found = [b for b in boxes if b is not None]
        if not found:
            return None
        return Box(np.min([b.lo for b in found], axis=0), np.max([b.hi for b in found], axis=0))

    def levels(self, uv: Array, box: Box, samples: int, refinements: int, tolerance: float | None) -> tuple[list[_Level], bool | None]:
        """The two fractions at successive spacings, in ``box`` or a wider one. Only cells beside a cell of another kind are divided."""

        for _ in range(_SEARCH_PASSES):
            codes = self.classify(uv, box.grid(samples)).reshape(samples, samples)
            sides = _ring(codes.ravel() != _BLOCKED, samples)
            if not sides.any():
                break
            box = _widen(box, sides)
        else:
            raise SequentialError("DIRECTION_FRAME_OPEN", "the directions through the cold stop do not end within the sampled frame")
        found = [_count(codes, box)]
        converged = None if tolerance is None else False
        for _ in range(refinements):
            edge = np.repeat(np.repeat(_beside_another(codes), 2, axis=0), 2, axis=1)
            codes = np.repeat(np.repeat(codes, 2, axis=0), 2, axis=1)
            count = len(codes)
            rows, columns = np.nonzero(edge)
            c = box.lo + (np.column_stack((rows, columns)) + 0.5) * box.pitch(count)
            codes[rows, columns] = self.classify(uv, c)
            found.append(_count(codes, box))
            changes = [_last_change(found, name) for name in ("efficiency", "fill")]
            if tolerance is not None and len(found) > 2 and all(x is not None and x <= tolerance for x in changes):
                converged = True
                break
        return found, converged


def _last_change(levels: Sequence[_Level], name: str) -> float | None:
    """The larger of the last two changes. Counted areas can agree once by chance."""

    values = [getattr(x, name) for x in levels[-3:]]
    if None in values:
        return 0.0 if set(values) == {None} else None
    return max(abs(b - a) for a, b in itertools.pairwise(values))


def _beside_another(codes: Codes) -> NDArray[np.bool_]:
    """Cells with a neighbour of another kind, corners included."""

    around = np.pad(codes, 1, mode="edge")
    n = len(codes)
    differs = np.zeros_like(codes, dtype=bool)
    for i, j in itertools.product((0, 1, 2), repeat=2):
        differs |= around[i:i + n, j:j + n] != codes
    return differs


def _count(codes: Codes, box: Box) -> _Level:
    cell = float(np.prod(box.pitch(len(codes))))
    counts = np.bincount(codes.ravel(), minlength=2 * _BEAM)
    kinds = counts[:_BEAM] + counts[_BEAM:]
    return _Level(len(codes), float(kinds[_OPEN]) * cell, float(kinds[_WARM]) * cell, float(counts[_BEAM:].sum()) * cell, int(kinds[_UNSOLVED]))


def _invalid(message: str) -> SequentialError:
    return SequentialError(COLD_STOP_INVALID, message)


# --------------------------------------------------------------------------------------------- tolerances and points


def _with_cold_stop(lens: _Lens, wider: float, shift: float) -> _Lens:
    """The lens with its cold stop's opening diameter and axial position changed."""

    train, k = lens.train, lens.cold
    face = train.faces[k]
    radius = face.aperture.p1 + 0.5 * wider if wider else face.aperture.p1
    if radius <= 0.0:
        raise _invalid("the opening tolerance leaves no opening")
    moved = replace(face, origin=face.origin + shift * train.axis, aperture=replace(face.aperture, p1=radius))
    order = [float(dot(_vertex(s) - train.image.origin, train.axis)) for s in (*train.faces[:k], moved, *train.faces[k + 1:])]
    if order != sorted(order) or order[-1] >= 0.0:
        raise _invalid("the axial tolerance moves the cold stop past its neighbour")
    other = object.__new__(_Lens)
    other.__dict__.update(lens.__dict__)
    other.train = replace(train, faces=(*train.faces[:k], moved, *train.faces[k + 1:]))
    return other


def _corners(ask: ColdStopRequestV1) -> list[tuple[float, float]]:
    stated = ask.interface.cold_stop
    wider = sorted(set(stated.opening_tolerance_mm or (0.0,)))
    shift = (0.0,) if stated.axial_tolerance_mm is None else (-stated.axial_tolerance_mm, stated.axial_tolerance_mm)
    found = list(itertools.product(wider, shift))
    return [] if found == [(0.0, 0.0)] else found


def _points(ask: ColdStopRequestV1) -> list[Array]:
    if ask.points_uv_mm is not None:
        return [np.array(p, dtype=np.float64) for p in ask.points_uv_mm]
    detector = ask.interface.detector
    if detector is None:
        return [np.zeros(2)]
    axes = []
    for pitch, count, centre, wanted in zip(detector.pixel_pitch_mm, detector.pixel_count, detector.center_uv_mm or (0.0, 0.0),  # type: ignore[arg-type]
                                            ask.point_grid, strict=True):
        index = [0.5 * (count - 1)] if wanted == 1 else sorted(set(np.round(np.linspace(0, count - 1, wanted)).tolist()))
        axes.append([centre + (i - 0.5 * (count - 1)) * pitch for i in index])
    return [np.array(p) for p in itertools.product(*axes)]


# ------------------------------------------------------------------------------------------------------- one state


@dataclass
class _Reading:
    """What one state gives: numbers or the reasons they are missing, the points and the interface check."""

    values: dict[str, tuple[str | None, str, float | _Missing]] = field(default_factory=dict)  # id -> (unit, model, value)
    evidence: dict[str, Convergence] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)

    def put(self, name: str, unit: str | None, model: str, value: float | _Missing) -> None:
        self.values[name] = (unit, model, value)


def _pupil(lens: _Lens, out: _Reading) -> tuple[int | None, float | None, Array]:
    """The first-order exit pupil. Returns the stop, the pupil's distance and the components of the axial chief ray."""

    stop, how, limits = lens.stop()
    train = lens.train
    out.facts["aperture_stop"] = {
        "surface_id": None if stop is None else train.faces[stop].surface_id, "identified_by": how,
        "candidates": [train.faces[i].surface_id for a, i in limits if limits and a <= limits[0][0] * (1.0 + STOP_TIE)] if stop is None else [],
        "axial_half_angle_limits_rad": [{"surface_id": train.faces[i].surface_id, "half_angle_rad": a} for a, i in limits]}
    names = (("exit_pupil_distance", "mm"), ("exit_pupil_diameter", "mm"), ("exit_pupil_beyond_cold_stop", "mm"), ("image_f_number", "1"),
             ("beam_over_opening_area", "1"))

    def none(reason: str, message: str) -> tuple[int | None, float | None, Array]:
        for name, unit in names:
            out.put(name, unit, FIRST_ORDER, _Missing(reason, message))
        return stop, None, np.zeros(2)

    if stop is None:
        return none("APERTURE_STOP_NOT_UNIQUE", "several faces limit the axial beam equally, or no axial ray was found: name stop_surface_id")
    chief = lens.aimed(np.zeros(2), stop, np.zeros(2))
    if chief is None:
        return none("CHIEF_RAY_UNDEFINED", "no ray from the detector origin was found through the centre of the aperture stop")
    direction = lens.direction(chief[0][None, :])[0]
    view = lens.first_order(direction)
    if view is None or not (view.spread(stop) > 0.0 and view.spread(lens.cold) > 0.0):
        return none("EXIT_PUPIL_UNDEFINED", "the aperture stop has no first-order image towards the detector")
    along = float(direction @ lens.back)
    opening = train.faces[stop].aperture
    diameter = 2.0 * math.sqrt(apertures.area(opening) / math.pi)
    f_number = view.spread(stop) / diameter
    out.put("image_f_number", "1", FIRST_ORDER, f_number)
    beam = apertures.area(opening) * (view.spread(lens.cold) / view.spread(stop)) ** 2
    out.put("beam_over_opening_area", "1", FIRST_ORDER, beam / apertures.area(train.faces[lens.cold].aperture))
    seen, cold = view.seen_at(stop), view.seen_at(lens.cold)
    out.facts["cold_stop"]["seen_at_mm"] = None if cold is None else cold * along
    if seen is None:
        far = _Missing("EXIT_PUPIL_AT_INFINITY", "the lens is telecentric towards the detector", QuantityState.NOT_APPLICABLE)
        for name in ("exit_pupil_distance", "exit_pupil_diameter", "exit_pupil_beyond_cold_stop"):
            out.put(name, "mm", FIRST_ORDER, far)
        return stop, None, chief[0]
    out.put("exit_pupil_distance", "mm", FIRST_ORDER, seen * along)
    out.put("exit_pupil_diameter", "mm", FIRST_ORDER, abs(seen) / f_number)
    out.put("exit_pupil_beyond_cold_stop", "mm", FIRST_ORDER,
            _Missing("COLD_STOP_AT_INFINITY", "the cold stop is seen at infinity") if cold is None else (seen - cold) * along)
    return stop, seen * along, chief[0]


def _pupil_of_point(lens: _Lens, uv: Array, stop: int | None, distance: float | None, axial: Array) -> dict[str, Any]:
    """The real chief ray of one detector point, where it crosses the axis, and the pupil its marginal rays outline there."""

    row: dict[str, Any] = {"chief_ray_angle_deg": None, "exit_pupil_distance_mm": None, "exit_pupil_diameter_mm": None}
    if stop is None:
        return row
    train, rel = lens.train, lens.point(uv) - lens.train.image.origin
    start = axial
    if distance is not None:
        towards = distance * lens.back - rel
        towards = towards * math.copysign(1.0, float(towards @ lens.back)) / np.linalg.norm(towards)
        start = np.array([towards @ lens.ex, towards @ lens.ey])
    found = lens.aimed(uv, stop, start)
    if found is None:
        return row
    chief, rim = found
    direction = lens.direction(chief[None, :])[0]
    across = direction - float(direction @ lens.back) * lens.back
    off = rel - float(rel @ lens.back) * lens.back
    row["chief_ray_angle_deg"] = math.degrees(math.asin(min(1.0, float(np.linalg.norm(across)))))
    if float(np.linalg.norm(off)) <= _ON_AXIS_REL * _length(train):
        place = distance
    elif float(np.linalg.norm(across)) <= _AFOCAL:
        place = None
    else:  # the point of the chief ray closest to the axis
        travel = -float(off @ across) / float(across @ across)
        place = float(rel @ lens.back) + travel * float(direction @ lens.back)
    row["exit_pupil_distance_mm"] = place
    if place is not None and rim is not None:
        d = lens.direction(rim)
        travel = (place - float(rel @ lens.back)) / (d @ lens.back)
        outline = rel + travel[:, None] * d
        row["exit_pupil_diameter_mm"] = outline_diameter(np.column_stack((outline @ lens.ex, outline @ lens.ey)))
    return row


def _measure(lens: _Lens, uv: Array, row: dict[str, Any]) -> _Point:
    ask = lens.ask
    box = lens.seen(uv)
    levels, converged = ([], None) if box is None else lens.levels(uv, box, ask.direction_samples, ask.refinements, ask.convergence_absolute)
    point = _Point(uv, row, levels, converged)
    last = levels[-1] if levels else None
    row.update(uv_mm=uv.tolist(), cold_stop_efficiency=last and last.efficiency, cold_stop_fill_ratio=last and last.fill,
               open_projected_solid_angle_sr=last.open if last else 0.0, warm_projected_solid_angle_sr=last.warm if last else 0.0,
               converged=converged,
               levels=[{"samples_across": x.samples, "cold_stop_efficiency": x.efficiency, "cold_stop_fill_ratio": x.fill} for x in levels])
    if last is not None and last.unsolved:
        row["unsolved_directions"] = last.unsolved
    corners = _corners(ask)
    if corners and box is not None:
        cases = []
        for wider, shift in corners:
            other = _with_cold_stop(lens, wider, shift).levels(uv, box, ask.direction_samples, len(levels) - 1, None)[0][-1]
            point.corners.append(other)
            cases.append({"opening_change_mm": wider, "axial_shift_mm": shift, "cold_stop_efficiency": other.efficiency,
                          "cold_stop_fill_ratio": other.fill})
        row["tolerance_cases"] = cases
    return point


def _worst(points: Sequence[_Point], name: str) -> tuple[float | _Missing, Convergence | None, int | None]:
    """The smallest value over the points, its evidence and the point. Every point must have one."""

    if any(p.levels and p.levels[-1].unsolved for p in points):
        return _Missing("INTERSECTION_NOT_CONVERGED", "some directions could not be followed, so the fraction is not known"), None, None
    values = [getattr(p.levels[-1], name) if p.levels else None for p in points]
    if None in values:
        return (_Missing("NOTHING_SEEN", "no direction from a detector point passes the cold stop" if name == "efficiency"
                         else "no light of the scene would reach a detector point without the cold stop", QuantityState.NOT_APPLICABLE), None, None)
    k = int(np.argmin(values))
    fine, coarse = values[k], getattr(points[k].levels[-2], name)
    change = _last_change(points[k].levels, name)
    return fine, Convergence(method=ConvergenceMethod.REFINEMENT, parameter="direction_samples", coarse=coarse, fine=fine, difference=change,
                             resolution=change, converged=None if points[k].converged is None else all(p.converged for p in points)), k


def _interface(lens: _Lens, out: _Reading) -> None:
    """The stated drawing facts against the assembled geometry."""

    train, stated = lens.train, lens.ask.interface
    image = train.image

    def height(face: SurfaceG) -> float:
        return float(dot(image.origin - _vertex(face), train.axis))

    cold = train.faces[lens.cold]
    out.facts["cold_stop"] = {"surface_id": cold.surface_id, "distance_mm": height(cold), "opening": apertures.describe(cold.aperture)}
    out.put("cold_stop_distance", "mm", GEOMETRY, height(cold))
    out.facts["layers"] = [{"role": layer.role, "faces": [{"surface_id": name, "distance_mm": height(train.faces[lens._index(name)])}
                                                          for name in layer.surface_ids],
                            "media": list(dict.fromkeys(train.media[lens._index(name) + 1] for name in layer.surface_ids[:-1]))}
                           for layer in stated.layers]
    asked = stated.cold_shield_height
    if asked is None:
        return
    name = asked.datum_surface_id or (cold.surface_id if asked.datum is HeightDatum.COLD_STOP else None)
    if asked.datum is HeightDatum.COLD_STOP and name != cold.surface_id:
        raise _invalid("the COLD_STOP datum is the cold stop's own surface")
    if name is None:
        value: float | _Missing = _Missing("DATUM_NOT_MODELLED", f"no surface stands for the {asked.datum.value} datum: give datum_surface_id")
    else:
        value = height(train.faces[lens._index(name)]) - asked.value_mm
    out.put("cold_shield_height_difference", "mm", GEOMETRY, value)
    out.facts["cold_shield_height"] = {
        "datum": asked.datum.value, "datum_surface_id": name, "stated_mm": asked.value_mm, "tolerance_mm": asked.tolerance_mm,
        "measured_mm": None if isinstance(value, _Missing) else value + asked.value_mm,
        "within_tolerance": None if isinstance(value, _Missing) or asked.tolerance_mm is None else bool(abs(value) <= asked.tolerance_mm)}


def _read(request: ValidationRequest, ask: ColdStopRequestV1) -> _Reading:
    lens, out = _Lens(request, ask), _Reading()
    _interface(lens, out)
    stop, distance, axial = _pupil(lens, out)
    points = [_measure(lens, uv, _pupil_of_point(lens, uv, stop, distance, axial)) for uv in _points(ask)]
    out.facts["points"] = [p.row for p in points]
    out.facts["worst_points"] = {}
    for name, attribute in (("cold_stop_efficiency", "efficiency"), ("cold_stop_fill_ratio", "fill")):
        value, evidence, k = _worst(points, attribute)
        out.put(name, "1", DIRECTIONS, value)
        if evidence is not None and k is not None:
            out.evidence[name] = evidence
            out.facts["worst_points"][name] = points[k].uv.tolist()
        corners = [getattr(x, attribute) for p in points for x in p.corners]
        if any(p.corners for p in points) and not isinstance(value, _Missing):
            unsolved = any(x.unsolved for p in points for x in p.corners)
            low = _Missing("TOLERANCE_CASE_NOT_KNOWN", "a tolerance case has no value") if unsolved or None in corners else min(value, *corners)
            out.put(f"{name}_within_tolerance", "1", DIRECTIONS, low)
    return out


# ------------------------------------------------------------------------------------------------------- the document


_NAMES = {
    "exit_pupil_distance": "Exit pupil from the detector plane along the axis, positive towards the lens",
    "exit_pupil_diameter": "Diameter of the exit pupil (of the circle of equal area)",
    "exit_pupil_beyond_cold_stop": "Exit pupil further from the detector than the cold stop, both as seen from the detector",
    "image_f_number": "Focal ratio of the axial beam at the detector, set by the aperture stop alone",
    "beam_over_opening_area": "First-order area of the axial beam at the cold stop over the area of its opening",
    "cold_stop_distance": "Cold stop from the detector plane along the axis, as built",
    "cold_shield_height_difference": "Measured less stated cold-shield height, from the stated datum",
    "cold_stop_efficiency": "Smallest share of scene directions in what a detector point sees through the cold stop",
    "cold_stop_fill_ratio": "Smallest share of a detector point's beam that passes the cold stop",
    "cold_stop_efficiency_within_tolerance": "Smallest cold_stop_efficiency over the nominal and all extreme cold stops",
    "cold_stop_fill_ratio_within_tolerance": "Smallest cold_stop_fill_ratio over the nominal and all extreme cold stops",
}
_NOT_COUNTED = (
    ("warm_emission_of_optics", "the lens, its coatings and the windows also emit. Their light is not counted"),
    ("reflections_of_the_cold_detector", "light the detector sees by reflection, narcissus included, is not followed"),
    ("scattered_light", "scatter from mounts, shield and surfaces is not followed"),
)
_OTHER_ORDERS = ("other_diffraction_orders", "light a diffractive face sends outside its traced order is not followed")


def _models() -> tuple[ModelBasis, ...]:
    return (
        ModelBasis(model_id=FIRST_ORDER, name="First-order image of the aperture stop towards the detector", version="1",
                   assumptions=("finite differences of real rays about the axial chief ray", "the detector is in the ambient medium")),
        ModelBasis(model_id=DIRECTIONS, name="Directions from a detector point traced backwards through the lens", version="1",
                   assumptions=("direct refracted light only", "directions weighed by projected solid angle, without surface or bulk loss",
                                "everything in front of the cold stop except the scene is warm", "the cold shield and cold-filter mounts are cold")),
        ModelBasis(model_id=GEOMETRY, name="Vertex positions of the assembled train", version="1"),
    )


def _quantity(prefix: str, name: str, unit: str | None, model: str, value: float | _Missing, scope: QuantityScope,
              evidence: Convergence | None, label: str | None = None) -> Quantity:
    common: dict[str, Any] = {"quantity_id": prefix + name, "name": label or _NAMES[name], "unit": unit, "scope": scope, "basis": model}
    if isinstance(value, _Missing):
        return Quantity(**common, state=value.state, reason=value.reason, message=value.message)
    method = ConvergenceMethod.NONE if model == DIRECTIONS else ConvergenceMethod.ANALYTIC
    return Quantity(**common, state=QuantityState.KNOWN, value=value, convergence=evidence or Convergence(method=method))


def _across(readings: Sequence[tuple[str, _Reading]]) -> tuple[list[Quantity], dict[str, Any]]:
    """The drift of the exit pupil over all configurations and the worst one by each measure."""

    def known(name: str) -> dict[str, float]:
        return {cid: v for cid, r in readings if name in r.values and not isinstance(v := r.values[name][2], _Missing)}

    quantities, facts = [], {}
    pupil = known("exit_pupil_distance")
    complete = len(pupil) == len(readings)
    span: float | _Missing = (max(pupil.values()) - min(pupil.values()) if complete else
                              _Missing("EXIT_PUPIL_NOT_KNOWN", "a configuration has no finite exit-pupil distance"))
    quantities.append(_quantity("", "exit_pupil_drift", "mm", FIRST_ORDER, span, QuantityScope(), None,
                                "Largest less smallest exit-pupil distance over the configurations"))
    if pupil:
        facts["exit_pupil_distance_range_mm"] = [min(pupil.values()), max(pupil.values())]
    offsets = known("exit_pupil_beyond_cold_stop")
    worst = {"cold_stop_efficiency": min, "cold_stop_fill_ratio": min}
    facts["worst_configuration"] = {name: pick(values, key=values.__getitem__) for name, pick in worst.items() if (values := known(name))}
    if offsets:
        facts["worst_configuration"]["exit_pupil_beyond_cold_stop"] = max(offsets, key=lambda cid: abs(offsets[cid]))
    facts["configurations_without_every_value"] = [
        cid for cid, r in readings if not r.values or any(isinstance(v, _Missing) for _, _, v in r.values.values())]
    return quantities, facts


def cold_stop(cases: ValidationRequest | Mapping[str, Any] | Iterable[ColdStopCase], request: ColdStopRequestV1 | Mapping[str, Any], *,
              run_result_hash: str | None = None, engine_build_id: str | None = None) -> AnalysisResultV1:
    """Exit pupil, cold-stop efficiency and fill of one Engine request, or of several configurations of a design.

    ``arrays["configurations"]`` holds the geometry, the aperture stop and every detector point of each state. Several configurations
    prefix their quantities with ``<configuration id>:`` and add the drift of the exit pupil and the worst configurations. Raises
    ``SequentialError`` for an invalid request or, when no configuration can be analysed, a lens outside the model."""

    try:
        ask = request if isinstance(request, ColdStopRequestV1) else ColdStopRequestV1.model_validate(request)
        if isinstance(cases, (ValidationRequest, Mapping)):
            engine = cases if isinstance(cases, ValidationRequest) else ValidationRequest.model_validate(cases)
            cases = [ColdStopCase(engine, hash_exact(engine.model_dump(mode="json")))]
    except ValidationError as exc:
        raise _invalid(str(exc)) from None
    states = list(cases)
    several = len(states) > 1
    quantities: list[Quantity] = []
    rows, readings, problems = [], [], []
    for case in states:
        cid = case.configuration_id
        row: dict[str, Any] = {"configuration_id": cid, "engine_input_hash": case.engine_input_hash}
        try:
            reading = _read(case.request, ask)
        except SequentialError as exc:
            if not several:
                raise
            problems.append(exc)
            reading = _Reading(facts={"error": exc.as_dict()})
            for name in ("exit_pupil_distance", "cold_stop_efficiency", "cold_stop_fill_ratio"):
                model = FIRST_ORDER if name.startswith("exit") else DIRECTIONS
                reading.put(name, "mm" if model == FIRST_ORDER else "1", model, _Missing(exc.code, exc.message))
        scope = QuantityScope(configuration_id=cid, observation_id=ask.interface.observation_id, wavelength_nm=ask.wavelength_nm)
        prefix = f"{cid}:" if several else ""
        quantities += [_quantity(prefix, name, unit, model, value, scope, reading.evidence.get(name))
                       for name, (unit, model, value) in reading.values.items()]
        rows.append({**row, **reading.facts})
        readings.append((str(cid), reading))
    if len(problems) == len(states):
        raise problems[0]
    arrays: dict[str, Any] = {"configurations": rows}
    if several:
        more, arrays["across_configurations"] = _across(readings)
        quantities = more + quantities
    points = sum(len(r.facts.get("points", ())) for _, r in readings)
    diffractive = any(getattr(s.interaction, "diffractive", None) is not None
                      for case in states for c in case.request.project.components for s in c.surfaces)
    left_out = (*_NOT_COUNTED, _OTHER_ORDERS) if diffractive else _NOT_COUNTED
    digest = (states[0].engine_input_hash if not several else
              hash_exact({"configurations": [[c.configuration_id, c.engine_input_hash] for c in states]}))
    return document(
        COLD_STOP_ANALYSIS, COLD_STOP_ANALYSIS_VERSION, ask.model_dump(mode="json"), completed(), engine_input_hash=digest,
        run_result_hash=run_result_hash, models=_models(), quantities=quantities, arrays=arrays, engine_build_id=engine_build_id,
        configuration_id=None if several else states[0].configuration_id,
        completeness=Completeness(
            statement="Each value covers the listed detector points and the direct light of one wavelength. The items below also reach a "
                      "detector and are neither counted nor bounded.",
            enumerated=points, not_followed=tuple(NotFollowed(item_id=i, reason=r) for i, r in left_out)))


def unavailable_quantities(doc: AnalysisResultV1) -> list[tuple[str, str]]:
    """``(quantity id, reason)`` of every number the document could not give or did not resolve to the request's tolerance."""

    found = []
    for q in doc.quantities:
        if q.state is QuantityState.UNKNOWN:
            found.append((q.quantity_id, q.reason or ""))
        elif q.convergence is not None and q.convergence.converged is False:
            found.append((q.quantity_id, "NOT_CONVERGED"))
    return found


__all__ = ["COLD_STOP_ANALYSIS", "COLD_STOP_INVALID", "ColdStopCase", "cold_stop", "unavailable_quantities"]
