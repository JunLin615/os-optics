"""Optical transfer and irradiance of one collimated field on a sensor, by quadrature over its real clipped pupil.

One launch coordinate ``q`` (mm, on a plane perpendicular to the incoming light) labels each ray. Its sensor-side
coordinate is ``p = n (d.u, d.v)``, the direction cosines on the sensor times the ambient index. The field on the sensor is a
superposition of plane waves of amplitude ``a(p)`` and path ``W(p)``, so its intensity spectrum is the autocorrelation ::

    F(f) = integral a(p) . a*(p - lambda f) exp(i k0 [W(p) - W(p - lambda f)]) d2p,   kernel exp(-2 pi i f . r)
    W(p) = OPL - p . (X - r_ref),   |a(p)|^2 d2p = T dq

``T dq`` is the power a launch cell delivers, so ``F(0)`` is the transmitted area in mm^2 and needs no focus or
normalization convention. Both factors of the product come from actual clipped traces. A polynomial map only aims the
partner ray. The path is corrected to first order for the remaining aiming error, which is limited to a small part of the
sample pitch. ``a`` is the 3-D electric vector of either of two incoherent inputs.

Displacing the sensor by ``delta`` along the axis ``z`` changes the path by exactly ``delta n (d . z)``, so all focus
positions share one trace as long as no body lies in between.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..math.vectors import dot
from ..optics.apertures import CIRCLE
from ..optics.surfaces import sag as sg
from ..scene.model import ApertureG
from . import dark_cells
from .sequential import (
    LOSS_NAMES,
    REVERSED,
    UNDETERMINED,
    FieldFrame,
    Medium,
    Rays,
    SequentialError,
    SequentialTrain,
    _joined,
    field_frame,
)

Array = NDArray[np.float64]

_MM_PER_NM = 1e-6
#: Search grids for the lit part of the launch plane, and how often its frame may be tightened or widened.
_SEARCH = 65
_FINE_SEARCH = 257
#: The first grid where light is expected all over the searched box.
_NEAR_SEARCH = 33
_SEARCH_PASSES = 8
_MARGIN_CELLS = 1.5
#: A lit box above this fraction of the searched box is tight enough.
_TIGHT = 0.85
#: Aiming polynomials: total degrees tried, samples used, rows evaluated at once, and the error allowed in sample pitches.
_DEGREES = (3, 5, 7, 9, 11, 13)
_FIT_SAMPLES = 6000
_CHUNK = 32768
_AIM_PITCH = 0.1
#: Chief rays: Newton steps, the field steps tried, and the finite-difference step and aim tolerance per track length.
_CHIEF_STEPS = 30
_FIELD_STEPS = (1, 8, 32)
_DIFFERENCE = 1e-5
_CHIEF_TOL = 1e-12
#: An optical power below this many reciprocal track lengths counts as afocal.
_AFOCAL = 1e-9
#: Points on the stop's rim that outline the entrance pupil, and how far inside them the light must pass (fraction of the radius).
_RIM_POINTS = 64
_RIM_INSIDE = 1e-6
#: Shares of the way from the chief ray to the rim that are aimed at in turn, so that a strongly aberrated pupil is followed.
_RIM_STAGES = (0.0, 0.25, 0.5, 0.75, 1.0)
#: Launch cells that a proof of blockage leaves open are quartered this often at most.
_PROOF_SPLITS = 4
#: Reverse direction boxes grow by this fraction before they are checked at their border.
_GROW = 0.04
#: Least half width (direction cosines) of the box a reverse search starts from, and how much a box that light fills to its corners grows.
_LEAST_START = 1e-4
_FILLED_GROWTH = 8.0
#: The survey for light from elsewhere: squares across the hemisphere at first. It quarters those that are not dark until light the size of
#: ``_UNSEEN_SQUARES`` of them, which its rays could still miss, is below the share ``_UNSEEN_SHARE`` of the light. It also stops once it has
#: taken ``_SURVEY_RAYS`` rays, at squares of ``_LEAST_SIDE``, and at the depth ``_BLIND_SPLITS`` where no light is known.
_SURVEY = 33
_UNSEEN_SHARE = 1e-3
_UNSEEN_SQUARES = 4.0
_SURVEY_RAYS = 200_000
_LEAST_SIDE = 1e-8
_BLIND_SPLITS = 5
#: The irradiance is withheld when light above this share of it can have escaped. The survey only estimates the light, so it aims lower.
_UNSEEN_LIMIT = 5e-3
#: Where in its square a survey ray runs (fractions of the side). Off the centre, so that a round lens does not repeat it at eight places.
_SURVEY_PLACE = np.array([0.4142, 0.2679])
#: Directions beyond the unit circle are followed from just inside it.
_GRAZING = 1e-12
#: Rows of square indices are this far apart in the key of a square.
_ROW = 1 << 32
#: Least depth of the grid on which the squares with separate light are kept, and how many of them the light must span at least. Then the
#: most samples across the finer grid that integrates them.
_PARTS_SPLITS = 4
_PARTS_CELLS = 32
_PARTS_SAMPLES = 2049


@dataclass
class Issues:
    """Reasons a number may not be used. ``model`` lacks physics or data. ``numerical`` lacks resolution."""

    model: dict[str, str] = field(default_factory=dict)
    numerical: dict[str, str] = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return not self.model and not self.numerical


@dataclass(frozen=True)
class Box:
    """A rectangle of launch or direction coordinates sampled at cell centres."""

    lo: Array
    hi: Array

    def grid(self, count: int) -> Array:
        step = (np.arange(count) + 0.5) / count
        a, b = np.meshgrid(step, step, indexing="ij")
        return self.lo + np.column_stack((a.ravel(), b.ravel())) * (self.hi - self.lo)

    def pitch(self, count: int | NDArray[np.int64]) -> Array:
        return (self.hi - self.lo) / count

    def around(self, q: Array, margin: Array) -> Box:
        return Box(q.min(axis=0) - margin, q.max(axis=0) + margin)

    def holds(self, q: Array) -> NDArray[np.bool_]:
        return ((q >= self.lo) & (q <= self.hi)).all(axis=1)


@dataclass(frozen=True)
class Tally:
    """Where a set of rays stopped."""

    launched: int
    passed: int
    lost: tuple[tuple[str, int, int], ...]  # (reason, face index, rays)

    @classmethod
    def of(cls, rays: Rays) -> Tally:
        gone = ~rays.passed
        pairs, counts = np.unique(np.column_stack((rays.loss[gone], rays.lost_at[gone])), axis=0, return_counts=True)
        lost = tuple((LOSS_NAMES[int(code)], int(at), int(n)) for (code, at), n in zip(pairs, counts, strict=True))
        return cls(len(rays.loss), int(rays.passed.sum()), lost)


def _ring(passed: NDArray[np.bool_], count: int) -> NDArray[np.bool_]:
    """Does light reach the first or last row or column? Returned per side: ``[lo0, lo1, hi0, hi1]``."""

    g = passed.reshape(count, count)
    return np.array([g[0].any(), g[:, 0].any(), g[-1].any(), g[:, -1].any()])


def _widen(box: Box, sides: NDArray[np.bool_]) -> Box:
    step = 0.25 * (box.hi - box.lo)
    return Box(box.lo - step * sides[:2], box.hi + step * sides[2:])


def _spread(cells: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """The marked cells of a grid and all cells next to them."""

    out = np.pad(cells, 1)
    out[1:-1] |= out[:-2] | out[2:]
    out[:, 1:-1] |= out[:, :-2] | out[:, 2:]
    return out[1:-1, 1:-1]


@dataclass(frozen=True)
class Lit:
    """The cells of a searched box whose centre ray passes the lens openings or stays undetermined, and the cells next to them."""

    box: Box
    cells: NDArray[np.bool_]

    def near(self, x: Array) -> NDArray[np.bool_]:
        count = len(self.cells)
        at = np.clip(np.floor((x - self.box.lo) / self.box.pitch(count)).astype(np.intp), 0, count - 1)
        return self.cells[at[:, 0], at[:, 1]]

    @property
    def one_part(self) -> bool:
        """Do all cells hang together?"""

        reached = np.zeros_like(self.cells)
        reached.flat[np.argmax(self.cells)] = True
        while True:
            more = _spread(reached) & self.cells
            if (more == reached).all():
                return bool((reached == self.cells).all())
            reached = more


@dataclass(frozen=True)
class Parts:
    """Light in separate parts. ``cells`` marks the squares of a grid over ``box`` that can hold it. ``known`` holds other light, which is
    integrated on its own."""

    box: Box
    cells: NDArray[np.bool_]
    known: Box | None

    def shape(self, count: int) -> tuple[int, int]:
        """Samples along each side of ``box``, for ``count`` along the longer one.

        The marked cells are often a small part of the box. The grid is then finer by a whole factor, as long as the marked cells take no
        more than ``count ** 2`` samples."""

        finer = max(1, min(math.floor(1.0 / math.sqrt(float(self.cells.mean()))), _PARTS_SAMPLES // count))
        rows, columns = (math.ceil(count * n / max(self.cells.shape)) * finer for n in self.cells.shape)
        return rows, columns


class Found(NamedTuple):
    """The outcome of a search. ``box`` is ``None`` when no sample passes."""

    box: Box | None
    tally: Tally
    traced: int
    rays: Rays | None = None  # through the openings, on the last grid
    lit: Lit | None = None
    closed: bool = True  # no light reaches the border of ``box``
    parts: Parts | None = None  # light elsewhere
    unseen_sr: float = 0.0  # light of this size can have escaped the search

    @property
    def dark(self) -> bool:
        return self.box is None and self.parts is None


def _search(trace: Callable[[Array], Rays], whole: Box, start: Box | None = None) -> Found:
    """Tighten a box around the coordinates whose rays pass, from ``start`` or from the ``whole`` frame. Without light one finer grid is tried."""

    box, grids = (whole, (_SEARCH, _FINE_SEARCH)) if start is None else (start, (_NEAR_SEARCH, _SEARCH))
    count, tally, traced = grids[0], Tally(0, 0, ()), 0
    rays = lit = None
    for _ in range(_SEARCH_PASSES):
        c = box.grid(count)
        rays = trace(c)
        traced += len(c)
        tally = Tally.of(rays)
        if not tally.passed:
            if count == grids[1]:
                return Found(None, tally, traced)
            count = grids[1]
            continue
        cells = (rays.passed | (rays.loss == UNDETERMINED)).reshape(count, count)
        lit = Lit(box, _spread(cells))
        sides = _ring(rays.passed, count)
        if sides.any() and box is not whole:
            filled = bool(cells[[0, 0, -1, -1], [0, -1, 0, -1]].all())
            box = box.around(np.array([box.lo, box.hi]), 0.5 * (_FILLED_GROWTH - 1.0) * (box.hi - box.lo)) if filled else _widen(box, sides)
            continue
        tight = box.around(c[rays.passed], _MARGIN_CELLS * box.pitch(count))
        if ((tight.hi - tight.lo) >= _TIGHT * (box.hi - box.lo)).all():
            return Found(tight, tally, traced, rays, lit)
        box, count = tight, _SEARCH
    return Found(box, tally, traced, rays, lit, closed=False)


def _confirm(train: SequentialTrain, trace: Callable[[SequentialTrain, Array], Rays], found: Found) -> Found:
    """A box found through the openings alone, kept when the real lens passes some light inside it.

    Absorbers and central obstructions can split the light into separate parts, and a grid that finds one of them says nothing
    about the others. The openings alone leave one connected part that contains them all, so that part is what gets boxed."""

    if found.box is None or train.openings is train:
        return found
    tally, traced = _first_light(lambda count: Tally.of(trace(train, found.box.grid(count))))  # type: ignore[union-attr]
    return found._replace(box=found.box if tally.passed else None, tally=tally, traced=found.traced + traced)


def _first_light(look: Callable[[int], Tally]) -> tuple[Tally, int]:
    """Look with more and more samples until some pass. Returns the last tally and the rays of all."""

    traced = 0
    for count in (_NEAR_SEARCH, _SEARCH, _FINE_SEARCH):
        tally = look(count)
        traced += tally.launched
        if tally.passed:
            break
    return tally, traced


def launch_frame(train: SequentialTrain) -> Box:
    """All launch coordinates that can meet the front element."""

    size = train.launch_reach
    return Box(np.array([-size, -size]), np.array([size, size]))


def launch_box(train: SequentialTrain, medium: Medium, frame: FieldFrame) -> Found:
    """The part of a field's launch plane whose light reaches the sensor."""

    def trace(t: SequentialTrain, q: Array) -> Rays:
        return t.trace(medium, frame.points(q), frame.directions(len(q)), power=False)

    openings = train.openings
    return _confirm(train, trace, _search(lambda q: trace(openings, q), launch_frame(train)))


# ------------------------------------------------------------------------------------------------ geometric optics


def chief_ray(train: SequentialTrain, medium: Medium, axes: tuple[Array, Array], angle_deg: float, azimuth_deg: float) -> Chief | None:
    """The ray through the centre of the stop, clipped or not. Wide fields are approached from the axis when needed."""

    if train.stop is None:
        raise SequentialError("STOP_REQUIRED", "name stop_surface_id: the chief ray needs exactly one aperture stop")
    for steps in _FIELD_STEPS:
        q = np.zeros(2)
        for k in range(1, steps + 1):
            frame = field_frame(train, axes, angle_deg * k / steps, azimuth_deg)
            if k == 1:
                q = _straight(train, frame)
            found = _centre(train, medium, frame, q)
            if found is None:
                break
            q = found.launch
        else:
            return found
    return None


@dataclass(frozen=True)
class Chief:
    """``uv`` on the sensor (mm), ``launch`` coordinates and the arriving direction."""

    launch: Array
    uv: Array
    direction: Array


def _straight(train: SequentialTrain, frame: FieldFrame) -> Array:
    """Where a straight line to the stop centre crosses the launch plane."""

    stop = train.faces[train.stop]  # type: ignore[index]
    rel = stop.origin + stop.aperture.offset_u * stop.u_axis + stop.aperture.offset_v * stop.v_axis - frame.origin
    return np.array([float(rel @ frame.ex), float(rel @ frame.ey)])


def _centre(train: SequentialTrain, medium: Medium, frame: FieldFrame, q: Array) -> Chief | None:
    step = _DIFFERENCE * _length(train)
    offsets = np.array([[0.0, 0.0], [step, 0.0], [-step, 0.0], [0.0, step], [0.0, -step]])
    opening = train.faces[train.stop].aperture  # type: ignore[index]
    for _ in range(_CHIEF_STEPS):
        rays = train.continue_rays(medium, frame.points(q + offsets), frame.directions(len(offsets)))
        h = rays.hits[train.stop] - np.array([opening.offset_u, opening.offset_v])  # type: ignore[index]
        if not rays.ok.all():
            return None
        if float(np.abs(h[0]).max()) <= _CHIEF_TOL * _length(train):
            return Chief(q, rays.uv[0], rays.direction[0])
        slope = np.column_stack((h[1] - h[2], h[3] - h[4])) / (2.0 * step)
        if abs(np.linalg.det(slope)) <= np.finfo(float).eps:
            return None
        q = q - np.linalg.solve(slope, h[0])
    return None


def _length(train: SequentialTrain) -> float:
    return max(abs(train.front), 1.0)


def focal_length(train: SequentialTrain, medium: Medium, axes: tuple[Array, Array]) -> dict[str, float] | None:
    """Measured effective focal length about the axial chief ray, from the output direction per unit of launch height.

    A tilted or decentred assembly has two principal values. Their geometric mean is ``efl_mm``. The sign is positive for a
    converging lens. ``None`` for an afocal or undefined first-order system."""

    chief = chief_ray(train, medium, axes, 0.0, 0.0)
    if chief is None:
        return None
    frame = field_frame(train, axes, 0.0, 0.0)
    step = _DIFFERENCE * _length(train)
    offsets = np.array([[step, 0.0], [-step, 0.0], [0.0, step], [0.0, -step]])
    rays = train.continue_rays(medium, frame.points(chief.launch + offsets), frame.directions(len(offsets)))
    if not rays.ok.all():
        return None
    out = np.column_stack((rays.direction @ frame.ex, rays.direction @ frame.ey))
    power = np.column_stack((out[0] - out[1], out[2] - out[3])) / (2.0 * step)
    singular = np.linalg.svd(power, compute_uv=False)
    if not singular[-1] > _AFOCAL / _length(train):
        return None
    sign = -math.copysign(1.0, float(np.trace(power)))
    return {"efl_mm": sign / math.sqrt(float(singular[0] * singular[1])), "shortest_mm": sign / float(singular[0]),
            "longest_mm": sign / float(singular[1])}


def aim(hits: Callable[[Array], Array | None], q: Array, goal: Array, step: float, tolerance: float) -> Array | None:
    """Newton's method for the coordinates whose rays meet a face at ``goal``, one row per ray. ``hits`` maps coordinates to
    points of the face, or to ``None`` when a ray has no route. ``None`` when a row does not get within ``tolerance``."""

    offsets = np.array([[0.0, 0.0], [step, 0.0], [-step, 0.0], [0.0, step], [0.0, -step]])
    for _ in range(_CHIEF_STEPS):
        found = hits((q[:, None] + offsets).reshape(-1, 2))
        if found is None:
            return None
        h = found.reshape(len(q), 5, 2)
        slope = np.stack((h[:, 1] - h[:, 2], h[:, 3] - h[:, 4]), axis=2) / (2.0 * step)
        if not (np.abs(np.linalg.det(slope)) > np.finfo(float).eps).all():
            return None
        miss = h[:, 0] - goal
        if float(np.abs(miss).max()) <= tolerance:
            return q
        q = q - np.linalg.solve(slope, miss[:, :, None])[:, :, 0]
    return None


def aim_rim(hits: Callable[[Array], Array | None], start: Array, centre: Array, rim: Array, step: float, tolerance: float) -> Array | None:
    """Coordinates of the rays that meet the points of a rim, reached in stages from ``start``, the ray through its centre."""

    q: Array | None = start[None, :]
    for share in _RIM_STAGES:
        goal = centre + share * (rim - centre)
        q = aim(hits, np.broadcast_to(q, goal.shape).copy(), goal, step, tolerance)  # type: ignore[arg-type]
        if q is None:
            return None
    return q


def rim_points(centre: Array, radius: float) -> Array:
    """Points of a circle at equal angles, as ``outline_diameter`` expects."""

    turn = 2.0 * math.pi * np.arange(_RIM_POINTS) / _RIM_POINTS
    return centre + radius * np.column_stack((np.cos(turn), np.sin(turn)))


def outline_diameter(q: Array) -> float:
    """Diameter of the circle with the area of a smooth closed curve sampled at equal parameter steps. The area is
    ``pi sum(n |c_n|^2)`` of the curve's Fourier coefficients."""

    outline = np.fft.fft(q[:, 0] + 1j * q[:, 1]) / len(q)
    order = np.fft.fftfreq(len(q), 1.0 / len(q))
    return 2.0 * math.sqrt(abs(float(np.sum(order * np.abs(outline) ** 2))))


@dataclass(frozen=True)
class EntrancePupil:
    """The axial light that fills the stop, measured across the incoming light."""

    diameter_mm: float  # of the circle of equal area
    limiting: bool  # all of it passes the rest of the lens


def entrance_pupil(train: SequentialTrain, medium: Medium, axes: tuple[Array, Array]) -> EntrancePupil | None:
    """The axial bundle bounded by the rim of a circular stop. ``None`` where the stop is not circular or its rim is not reached.

    Rays are aimed at points of the rim. Their launch coordinates outline the pupil, whose area
    (``outline_diameter``) does not depend on a sampling grid."""

    chief = chief_ray(train, medium, axes, 0.0, 0.0)
    if chief is None or train.stop is None:
        return None
    opening = train.faces[train.stop].aperture
    if opening.shape != CIRCLE:
        return None
    frame = field_frame(train, axes, 0.0, 0.0)
    centre = np.array([opening.offset_u, opening.offset_v])
    rim = rim_points(centre, opening.p1)

    def hits(q: Array) -> Array | None:
        rays = train.continue_rays(medium, frame.points(q), frame.directions(len(q)))
        return rays.hits[train.stop] if rays.ok.all() else None  # type: ignore[index]

    q = aim_rim(hits, chief.launch, centre, rim, _DIFFERENCE * _length(train), _CHIEF_TOL * _length(train))
    if q is None:
        return None
    inside = chief.launch + (1.0 - _RIM_INSIDE) * (q - chief.launch)
    rays = train.trace(medium, frame.points(inside), frame.directions(len(inside)), power=False)
    return EntrancePupil(outline_diameter(q), bool(rays.passed.all()))


# ----------------------------------------------------------------------------------------------- polynomial aiming


@dataclass(frozen=True)
class _Map:
    """A total-degree polynomial from one plane to another, in coordinates scaled to the unit square."""

    centre: Array
    half: Array
    powers: tuple[tuple[int, int], ...]
    coefficients: Array

    @staticmethod
    def _basis(powers: tuple[tuple[int, int], ...], x: Array) -> Array:
        top = max(i + j for i, j in powers) + 1
        a, b = (np.vander(x[:, k], top, increasing=True) for k in (0, 1))
        return a[:, [i for i, _ in powers]] * b[:, [j for _, j in powers]]

    @classmethod
    def fit(cls, x: Array, y: Array, degree: int) -> _Map:
        lo, hi = x.min(axis=0), x.max(axis=0)
        centre, half = 0.5 * (lo + hi), np.maximum(0.5 * (hi - lo), np.finfo(float).tiny)
        powers = tuple((i, j) for i in range(degree + 1) for j in range(degree + 1 - i))
        coefficients = np.linalg.lstsq(cls._basis(powers, (x - centre) / half), y, rcond=None)[0]
        return cls(centre, half, powers, coefficients)

    def __call__(self, x: Array) -> Array:
        out = np.empty((len(x), self.coefficients.shape[1]))
        for i in range(0, len(x), _CHUNK):
            out[i:i + _CHUNK] = self._basis(self.powers, (x[i:i + _CHUNK] - self.centre) / self.half) @ self.coefficients
        return out

    def determinant(self, x: Array) -> Array:
        """Jacobian determinant of a two-component map."""

        columns = []
        for axis in (0, 1):
            terms = {}
            for (i, j), c in zip(self.powers, self.coefficients, strict=True):
                n = (i, j)[axis]
                if n:
                    terms[(i - 1, j) if axis == 0 else (i, j - 1)] = n * c / self.half[axis]
            columns.append(_Map(self.centre, self.half, tuple(terms), np.array(list(terms.values())))(x))
        return columns[0][:, 0] * columns[1][:, 1] - columns[0][:, 1] * columns[1][:, 0]


def _aim(q: Array, p: Array, pitch: float) -> tuple[_Map, _Map, float] | None:
    """Fit ``p(q)`` and ``q(p)`` on half of a subsample and test on the other half. ``None`` when no degree is adequate."""

    step = max(1, len(q) // _FIT_SAMPLES)
    a, b = slice(0, None, 2 * step), slice(step, None, 2 * step)
    scale = np.ptp(p, axis=0) / np.maximum(np.ptp(q, axis=0), np.finfo(float).tiny)
    if len(q[b]) == 0 or not scale.min() > 0.0:
        return None
    best = None
    for degree in _DEGREES:
        if len(q[a]) < 2 * (degree + 1) * (degree + 2) // 2:
            break
        there, back = _Map.fit(q[a], p[a], degree), _Map.fit(p[a], q[a], degree)
        error = max(float(np.abs(there(q[b]) - p[b]).max()), float((np.abs(back(p[b]) - q[b]) * scale).max()))
        if best is None or error < best[2]:
            best = there, back, error
        if error <= _AIM_PITCH * _AIM_PITCH * pitch:
            break
    return best if best is not None and best[2] <= _AIM_PITCH * pitch else None


# --------------------------------------------------------------------------------------------- forward transfer


@dataclass(frozen=True)
class LineTransfer:
    """One field and colour. ``values[shift, axis, frequency]`` is the transfer over its DC, about ``r_ref`` of that shift."""

    flux_mm2: float
    clear_area_mm2: float
    values: NDArray[np.complex128] | None
    tally: Tally
    traced: int
    issues: Issues
    directions: Box | None
    diagnostics: dict[str, float]
    phase_steps: Array | None = None  # like ``values``: largest phase change between neighbouring samples (rad)


@dataclass(frozen=True)
class Losses:
    """Which transmission factors weight the light. Clipping always applies."""

    interfaces: bool = True
    bulk: bool = True


def _power(rays: Rays, losses: Losses) -> Array:
    power = np.where(rays.passed, 1.0, 0.0)
    if losses.interfaces:
        power = power * rays.interface_power()
    return power * rays.bulk if losses.bulk else power


def _model_issues(train: SequentialTrain, medium: Medium, rays: Rays, losses: Losses, issues: Issues) -> None:
    if losses.bulk and medium.unknown_loss:
        issues.model["BULK_LOSS_NOT_ESTABLISHED"] = "no internal transmission for " + ", ".join(medium.unknown_loss)
    if losses.interfaces and bool((rays.unknown_response & rays.passed).any()):
        issues.model["INTERFACE_RESPONSE_NOT_ESTABLISHED"] = "a coating or grazing incidence is outside the interface data, or a diffractive face states no efficiency"


def _undetermined(tally: Tally, issues: Issues) -> None:
    count = int(np.sum([n for name, _, n in tally.lost if name == LOSS_NAMES[UNDETERMINED]], dtype=int))
    if count:
        issues.numerical["INTERSECTION_NOT_CONVERGED"] = f"{count} rays have no converged surface intersection"


def line_transfer(train: SequentialTrain, medium: Medium, frame: FieldFrame, box: Box, count: int, references: Array,
                  shifts_mm: Sequence[float], axes: Array, frequencies: Sequence[float], losses: Losses,
                  *, transfer: bool = True) -> LineTransfer:
    """Trace ``count`` x ``count`` launch cells and their partners for each axis and frequency.

    ``references[shift]`` are sensor coordinates (mm) shared by all colours of a field. ``axes`` are unit vectors in the
    sensor's ``(u, v)`` plane, and frequencies are in cycles per mm along them."""

    issues = Issues()
    traced = 0
    for _ in range(_SEARCH_PASSES):
        q = box.grid(count)
        rays = train.trace(medium, frame.points(q), frame.directions(len(q)), power=losses.interfaces)
        traced += len(q)
        sides = _ring(rays.passed, count)
        if not sides.any():
            break
        box = _widen(box, sides)
    else:
        issues.numerical["PUPIL_FRAME_OPEN"] = "light reaches the border of the sampled launch frame"
    tally = Tally.of(rays)
    _undetermined(tally, issues)
    _model_issues(train, medium, rays, losses, issues)
    pitch = box.pitch(count)
    cell = float(pitch[0] * pitch[1])
    power = _power(rays, losses)
    flux = float(power.sum()) * cell
    lit = np.flatnonzero(rays.passed)
    diagnostics: dict[str, float] = {"lit_samples": float(lit.size)}
    base = {"flux_mm2": flux, "clear_area_mm2": lit.size * cell, "tally": tally, "issues": issues, "diagnostics": diagnostics}
    if not lit.size:
        issues.numerical["PUPIL_NOT_SAMPLED"] = "no launch cell reaches the sensor at this density"
        return LineTransfer(values=None, traced=traced, directions=None, **base)  # type: ignore[arg-type]
    n = medium.ambient
    image = train.image
    p = n * np.column_stack((dot(rays.direction[lit], image.u_axis), dot(rays.direction[lit], image.v_axis)))
    margin = _GROW * np.ptp(p, axis=0) + np.finfo(float).eps
    directions = Box((p.min(axis=0) - margin) / n, (p.max(axis=0) + margin) / n)
    base["directions"] = directions
    if not transfer:
        return LineTransfer(values=None, traced=traced, **base)  # type: ignore[arg-type]
    if not flux > 0.0:
        issues.model["ZERO_FLUX"] = "the passing pupil transmits no power, so its transfer is undefined"
        return LineTransfer(values=None, traced=traced, **base)  # type: ignore[arg-type]
    q = q[lit]
    pitch_p = float(np.ptp(p, axis=0).min()) / count
    maps = _aim(q, p, pitch_p)
    if maps is None:
        issues.numerical["PUPIL_MAP_NOT_RESOLVED"] = "no smooth map follows the pupil at this density"
        return LineTransfer(values=None, traced=traced, **base)  # type: ignore[arg-type]
    there, back, diagnostics["aim_error_pitch"] = maps[0], maps[1], maps[2] / pitch_p
    jacobian = there.determinant(q)
    if jacobian.min() * jacobian.max() <= 0.0:
        issues.numerical["PUPIL_FOLDED"] = "the pupil map folds, so directions on the sensor repeat"
        return LineTransfer(values=None, traced=traced, **base)  # type: ignore[arg-type]
    k0 = 2.0 * math.pi / (medium.wavelength_nm * _MM_PER_NM)
    wavelength = medium.wavelength_nm * _MM_PER_NM
    origin = references[0]
    offsets = rays.uv[lit] - origin
    path = rays.opl[lit] - np.einsum("ij,ij->i", p, offsets)
    fields = _fields(rays, lit, losses)
    low, high = p.min(axis=0) - pitch_p, p.max(axis=0) + pitch_p
    along = _along(train, p, n)
    values = np.zeros((len(shifts_mm), len(axes), len(frequencies)), dtype=np.complex128)
    order = np.full(count * count, -1)
    order[lit] = np.arange(lit.size)
    order = order.reshape(count, count)
    steps = np.zeros(values.shape)
    worst = 0.0
    for a, unit in enumerate(axes):
        for b, frequency in enumerate(frequencies):
            if frequency == 0.0:
                values[:, a, b] = 1.0
                continue
            target = p - wavelength * frequency * unit
            rows = np.flatnonzero(((target >= low) & (target <= high)).all(axis=1))
            if not rows.size:
                continue
            aim = back(target[rows])
            partner = train.trace(medium, frame.points(aim), frame.directions(len(rows)), power=losses.interfaces)
            traced += len(rows)
            _undetermined(Tally.of(partner), issues)
            ends = n * np.column_stack((dot(partner.direction, image.u_axis), dot(partner.direction, image.v_axis)))
            miss = np.abs(ends - target[rows]).max(axis=1)
            # The map is accurate wherever base rays pass. A partner aimed worse lies beyond the pupil's edge.
            good = np.flatnonzero(partner.passed & (miss <= _AIM_PITCH * pitch_p))
            if not good.size:
                continue
            worst = max(worst, float(miss[good].max()))
            mine, goal = rows[good], target[rows[good]]
            other = partner.opl[good] - np.einsum("ij,ij->i", goal, partner.uv[good] - origin)
            overlap = np.zeros(good.size, dtype=np.complex128)
            for e, f in zip(fields, _fields(partner, good, losses), strict=True):
                overlap += 0.5 * np.sum(e[mine] * np.conj(f), axis=1)
            overlap *= np.sqrt(np.abs(jacobian[mine] / there.determinant(aim[good])))
            difference = path[mine] - other
            lever = along[mine] - _along(train, goal, n)
            for s, shift in enumerate(shifts_mm):
                phase = k0 * (difference + (shift - shifts_mm[0]) * lever)
                total = complex(np.sum(overlap * np.exp(1j * phase))) * cell / flux
                move = references[s] - origin
                values[s, a, b] = total * np.exp(2j * math.pi * frequency * float(unit @ move))
                steps[s, a, b] = _phase_step(order, mine, phase)
    diagnostics["partner_error_pitch"] = worst / pitch_p
    diagnostics["largest_phase_step_rad"] = float(steps.max(initial=0.0))
    return LineTransfer(values=values, traced=traced, phase_steps=steps, **base)  # type: ignore[arg-type]


def _fields(rays: Rays, rows: NDArray[np.intp], losses: Losses) -> list[NDArray[np.complex128]]:
    """Amplitudes of the two inputs. Without interface losses the light is scalar with unit amplitude."""

    bulk = np.sqrt(rays.bulk[rows]) if losses.bulk else np.ones(len(rows))
    if rays.fields is None:
        return [bulk[:, None].astype(np.complex128)] * 2
    return [bulk[:, None] * e[rows] for e in rays.fields]


def _along(train: SequentialTrain, p: Array, n: float) -> Array:
    """Optical direction cosine along the axis, from sensor-plane coordinates alone."""

    image, axis = train.image, train.axis
    facing = float(dot(image.normal, axis))
    normal = math.copysign(1.0, facing) * np.sqrt(np.maximum(0.0, n * n - np.sum(p * p, axis=1)))
    return p[:, 0] * float(image.u_axis @ axis) + p[:, 1] * float(image.v_axis @ axis) + normal * facing


def _phase_step(order: NDArray[np.intp], rows: NDArray[np.intp], phase: Array) -> float:
    """Largest phase change between neighbouring launch cells that both contribute."""

    full = np.full(int(order.max()) + 2, np.nan)
    full[rows] = phase
    grid = full[order]  # cells without light index the last, empty entry
    steps = [np.abs(np.diff(grid, axis=k)) for k in (0, 1)]
    return max((float(np.nanmax(s)) for s in steps if np.isfinite(s).any()), default=0.0)


# ------------------------------------------------------------------------------------------- projected irradiance


@dataclass(frozen=True)
class LineIrradiance:
    """``integral T du dv`` over sensor direction cosines at one point (sr), and the same with ``T`` = 1."""

    projected_sr: float
    clear_sr: float
    tally: Tally
    traced: int
    issues: Issues
    lit: Lit | None = None  # where a finer grid over the same box needs rays


def _against(train: SequentialTrain, uv: Array, c: Array) -> tuple[Array, Array, NDArray[np.bool_]]:
    """A sensor point, the directions from it against light of direction cosines ``c``, and which cosines lie in the unit circle."""

    image = train.image
    toward = -math.copysign(1.0, float(dot(image.normal, train.axis))) * image.normal
    point = image.origin + uv[0] * image.u_axis + uv[1] * image.v_axis
    squared = np.sum(c * c, axis=1)
    real = squared < 1.0
    c = np.where(real[:, None], c, 0.0)
    d = -c[:, 0:1] * image.u_axis - c[:, 1:2] * image.v_axis + np.sqrt(np.where(real, 1.0 - squared, 1.0))[:, None] * toward
    return point, d, real


def _reverse(train: SequentialTrain, medium: Medium, uv: Array, c: Array, power: bool) -> Rays:
    """Rays that leave a sensor point against light of direction cosines ``c``. Cosines beyond the unit circle never pass."""

    point, d, real = _against(train, uv, c)
    rays = train.trace(medium, np.broadcast_to(point, d.shape).copy(), d, reverse=True, power=power)
    return replace(rays, loss=np.where(real, rays.loss, REVERSED).astype(rays.loss.dtype))


def arriving(train: SequentialTrain, found: Found) -> Box | None:
    """A box around the direction cosines on the sensor of a field's light, all parts of a divided pupil included. ``None`` without light.

    The light that a lens sends to one image point arrives from nearly the same directions."""

    if found.box is None or found.rays is None:
        return None
    d = found.rays.direction[found.rays.passed]
    c = np.column_stack((dot(d, train.image.u_axis), dot(d, train.image.v_axis)))
    return Box(c[0], c[0]).around(c, _GROW * np.ptp(c, axis=0) + _LEAST_START)


def _open_squares(train: SequentialTrain, medium: Medium, uv: Array, heights: tuple[tuple[float, float], ...], squares: NDArray[np.int64],
                  side: float) -> tuple[NDArray[np.bool_], int]:
    """Which squares of directions are not certainly dark, and the rays that took. Square ``(i, j)`` starts at ``(i, j) * side - 1``.

    Squares whose rays leave beside the last face are set aside first and need none."""

    def rays(rows: NDArray[np.intp]) -> tuple[Array, Array, Array, NDArray[np.intp]]:
        nodes = (2 * squares[rows, None, :] + 1 + dark_cells.NODES).reshape(-1, 2)
        _, first, at = np.unique(nodes[:, 0] * _ROW + nodes[:, 1], return_index=True, return_inverse=True)
        c = nodes[first] * (0.5 * side) - 1.0
        squared = np.sum(c * c, axis=1)
        point, d, _ = _against(train, uv, np.where(squared < 1.0, 1.0, (1.0 - _GRAZING) / np.sqrt(np.maximum(squared, 1.0)))[:, None] * c)
        return squared, np.broadcast_to(point, d.shape), d, at.reshape(-1, len(dark_cells.NODES))

    last = len(train.faces) - 1
    squared, p, d, at = rays(np.arange(len(squares)))
    unclear = ~dark_cells.dark([dark_cells.Limit(squared - 1.0), dark_cells.beside(train, last, heights[last], p, d)], at)
    rows = np.flatnonzero(unclear)
    _, p, d, at = rays(rows)
    unclear[rows] = ~dark_cells.dark(dark_cells.limits(train, medium, heights, p, d), at)
    return unclear, len(d)


def _quartered(squares: NDArray[np.int64]) -> NDArray[np.int64]:
    return (2 * squares[:, None, :] + np.array([[0, 0], [0, 1], [1, 0], [1, 1]])).reshape(-1, 2)


def _touching(squares: NDArray[np.int64], lit: NDArray[np.int64]) -> NDArray[np.bool_]:
    """Which squares are among ``lit`` or next to one of them."""

    steps = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    around = (lit[:, None, :] + steps).reshape(-1, 2)
    return np.isin(squares[:, 0] * _ROW + squares[:, 1], around[:, 0] * _ROW + around[:, 1])


def _survey(train: SequentialTrain, medium: Medium, uv: Array, known: Box | None, light: float) -> tuple[Parts | None, float, int]:
    """Look for light at a sensor point outside ``known``. Returns it, the size of light that can have escaped, and the rays traced.

    ``light`` is the size (sr) of the light that the caller has seen. It lies in ``known``, or is found again here where that is ``None``.

    Squares of directions that are not certainly dark get a ray through the lens. Those beside light are kept, and the others are quartered
    until light that all rays missed would be too small to matter: light the size of a few squares rarely lies between their rays."""

    heights, side, level, traced, found = dark_cells.spans(train), 2.0 / _SURVEY, 0, 0, 0.0
    squares = np.stack(np.meshgrid(*[np.arange(_SURVEY, dtype=np.int64)] * 2, indexing="ij"), axis=-1).reshape(-1, 2)
    kept: list[tuple[int, NDArray[np.int64]]] = []  # with their level
    while True:
        if known is not None:
            corner = squares * side - 1.0
            squares = squares[~(known.holds(corner) & known.holds(corner + side))]
        if len(squares):
            unclear, rays = _open_squares(train, medium, uv, heights, squares, side)
            squares = squares[unclear]
            traced += rays + len(squares)
        c = (squares + _SURVEY_PLACE) * side - 1.0
        passed = _reverse(train, medium, uv, c, False).passed
        if known is not None:
            passed &= ~known.holds(c)
        found += float(passed.sum()) * side**2
        beside = _touching(squares, squares[passed])
        kept.append((level, squares[beside]))
        squares = squares[~beside]
        unseen = _UNSEEN_SQUARES * side**2
        seen = max(light, found) if known is None else light + found
        if seen > 0.0:
            enough = unseen <= _UNSEEN_SHARE * seen
        else:
            enough = level >= _BLIND_SPLITS
        if enough or not len(squares) or traced > _SURVEY_RAYS or side < _LEAST_SIDE:
            break
        squares, side, level = _quartered(squares), 0.5 * side, level + 1
    unseen = unseen if len(squares) else 0.0
    if not found:
        return None, unseen, traced
    kept.append((level, squares))
    marked, side, level = np.concatenate([some for at, some in kept if at == 0]), 2.0 / _SURVEY, 0
    while True:  # the dark squares beside light would only take samples of the integral
        everything = np.concatenate((marked, *[some >> (at - level) for at, some in kept if at > level]))
        first, last = everything.min(axis=0) - 1, everything.max(axis=0) + 2
        if level >= _PARTS_SPLITS and ((last - first).max() >= _PARTS_CELLS or side < _LEAST_SIDE):
            break
        marked, side, level = _quartered(marked), 0.5 * side, level + 1
        if len(marked):
            unclear, rays = _open_squares(train, medium, uv, heights, marked, side)
            # Some of them hold light. If the estimate calls all of them dark, it is wrong.
            marked, traced = marked[unclear] if unclear.any() else marked, traced + rays
        marked = np.concatenate((marked, *[some for at, some in kept if at == level]))
    cells = np.zeros(last - first, dtype=bool)
    cells[tuple((everything - first).T)] = True
    return Parts(Box(first * side - 1.0, last * side - 1.0), _spread(cells), known), unseen, traced


def direction_box(train: SequentialTrain, medium: Medium, uv: Array, start: Box | None = None) -> Found:
    """The direction cosines from which light reaches a sensor point.

    The search begins in ``start``, where a slow cone cannot fall between two samples. A survey of all other directions then looks for light
    from elsewhere. Without light in one part in ``start``, the survey finds all of it and ``box`` is ``None``."""

    def trace(t: SequentialTrain, c: Array) -> Rays:
        return _reverse(t, medium, uv, c, False)

    openings, whole = train.openings, Box(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    found = _search(lambda c: trace(openings, c), whole, start) if start is not None else Found(None, Tally(0, 0, ()), 0)
    known, light = None, 0.0
    if found.lit is not None:
        light = found.tally.passed * float(np.prod(found.lit.box.pitch(len(found.lit.cells))))
        known = found.lit.box if found.closed and found.lit.one_part else None
    parts, unseen, traced = _survey(openings, medium, uv, known, light)
    found = found._replace(box=None if known is None else found.box, traced=found.traced + traced, unseen_sr=unseen)
    found = _confirm(train, trace, found)
    if parts is not None and openings is not train:
        tally, traced = _first_light(lambda count: _elsewhere(train, medium, uv, parts, count, Losses(False, False)).tally)
        found = found._replace(traced=found.traced + traced)
        parts = parts if tally.passed else None
    return found._replace(parts=parts)


def _follow(trace: Callable[[NDArray[np.intp]], Rays], rows: NDArray[np.intp], shape: tuple[int, int], losses: Losses,
            skip: NDArray[np.bool_] | None = None) -> tuple[NDArray[np.bool_], Array, Rays]:
    """Trace the samples ``rows`` of a grid, then the neighbours of those that pass, until the light has a dark border. Samples in ``skip``
    are left out. Returns which samples pass, their power and all traced rays."""

    size = shape[0] * shape[1]
    passed, power, seen, parts = np.zeros(size, dtype=bool), np.zeros(size), np.zeros(size, dtype=bool) if skip is None else skip.copy(), []
    while rows.size:
        parts.append(trace(rows))
        seen[rows] = True
        passed[rows], power[rows] = parts[-1].passed, _power(parts[-1], losses)
        rows = np.flatnonzero(_spread(passed.reshape(shape)).ravel() & ~seen)
    return passed, power, _joined(parts)


def _summed(train: SequentialTrain, medium: Medium, power: Array, rays: Rays, pitch: Array, traced: int, losses: Losses, issues: Issues) -> LineIrradiance:
    tally, cell = Tally.of(rays), float(pitch[0] * pitch[1])
    _undetermined(tally, issues)
    _model_issues(train, medium, rays, losses, issues)
    if not tally.passed:
        issues.numerical["PUPIL_NOT_SAMPLED"] = "no sampled direction reaches this sensor point"
    return LineIrradiance(float(power.sum()) * cell, tally.passed * cell, tally, traced, issues)


def irradiance(train: SequentialTrain, medium: Medium, uv: Array, box: Box, count: int, losses: Losses, lit: Lit | None = None,
               within: Box | None = None) -> LineIrradiance:
    """Reverse trace from one sensor point. ``du dv`` already carries the obliquity on the sensor.

    With ``lit`` of another grid over ``box``, for light in one part, only the cells it marks are traced, and then their neighbours until
    the light has a dark border. All other cells are dark. Light outside ``within`` does not count, for a caller that integrates it elsewhere."""

    def trace(c: Array) -> Rays:
        rays = _reverse(train, medium, uv, c, losses.interfaces)
        return rays if within is None else replace(rays, loss=np.where(within.holds(c), rays.loss, REVERSED).astype(rays.loss.dtype))

    issues = Issues()
    traced, searched, one_part = 0, box, lit is not None
    for _ in range(_SEARCH_PASSES):
        c = box.grid(count)
        rows = np.flatnonzero(lit.near(c)) if lit is not None else np.arange(len(c))
        rows = rows if rows.size else np.arange(len(c))
        passed, power, rays = _follow(lambda at, c=c: trace(c[at]), rows, (count, count), losses)  # type: ignore[misc]
        traced += len(rays.loss)
        sides = _ring(passed, count)
        if not sides.any():
            break
        box, lit = _widen(box, sides), None
    else:
        issues.numerical["PUPIL_FRAME_OPEN"] = "light reaches the border of the sampled direction frame"
    out = _summed(train, medium, power, rays, box.pitch(count), traced, losses, issues)
    if one_part and box is searched and train.openings is train and not issues.numerical:  # an absorber would hide light that the openings pass
        return replace(out, lit=Lit(box, _spread(passed.reshape(count, count))))
    return out


def _elsewhere(train: SequentialTrain, medium: Medium, uv: Array, parts: Parts, count: int, losses: Losses) -> LineIrradiance:
    """The integral over light in separate parts, outside ``parts.known``."""

    shape = parts.shape(count)
    pitch, issues = parts.box.pitch(np.array(shape)), Issues()
    sides = [lo + (np.arange(n) + 0.5) * step for lo, n, step in zip(parts.box.lo, shape, pitch, strict=True)]
    marked = parts.cells[np.ix_(*[(np.arange(n) * m // n) for n, m in zip(shape, parts.cells.shape, strict=True)])]
    skip = np.zeros(shape, dtype=bool)
    if parts.known is not None:
        inside = [(x >= lo) & (x <= hi) for x, lo, hi in zip(sides, parts.known.lo, parts.known.hi, strict=True)]
        skip = inside[0][:, None] & inside[1]

    def trace(rows: NDArray[np.intp]) -> Rays:
        i, j = np.unravel_index(rows, shape)
        return _reverse(train, medium, uv, np.column_stack((sides[0][i], sides[1][j])), losses.interfaces)

    rows = np.flatnonzero(marked & ~skip)
    if not rows.size:
        nothing = Issues(numerical={"PUPIL_NOT_SAMPLED": "no sample falls into a separate part of the light"})
        return LineIrradiance(0.0, 0.0, Tally(0, 0, ()), 0, nothing)
    _, power, rays = _follow(trace, rows, shape, losses, skip.ravel())
    return _summed(train, medium, power, rays, pitch, len(rays.loss), losses, issues)


def total_irradiance(train: SequentialTrain, medium: Medium, uv: Array, found: Found, count: int, losses: Losses) -> LineIrradiance:
    """The integral over all light that ``direction_box`` found (not ``found.dark``). The light of ``found.box`` and the light elsewhere have a
    grid each."""

    known = found.parts.known if found.parts is not None else None
    rows = [irradiance(train, medium, uv, found.box, count, losses, found.lit, known)] if found.box is not None else []
    if found.parts is not None:
        rows.append(_elsewhere(train, medium, uv, found.parts, count, losses))
    out = rows[0]
    if len(rows) > 1:
        a, b = rows
        tally = Tally(a.tally.launched + b.tally.launched, a.tally.passed + b.tally.passed, a.tally.lost + b.tally.lost)
        issues = Issues(a.issues.model | b.issues.model, a.issues.numerical | b.issues.numerical)
        out = LineIrradiance(a.projected_sr + b.projected_sr, a.clear_sr + b.clear_sr, tally, a.traced + b.traced, issues, a.lit)
    if found.unseen_sr > _UNSEEN_LIMIT * out.clear_sr:
        out.issues.numerical["PUPIL_SEARCH_OPEN"] = (
            f"light of up to {found.unseen_sr:.2g} sr from other directions cannot be excluded, beside {out.clear_sr:.3g} sr that were found")
    return out


# ------------------------------------------------------------------------------------------------ total blockage


def _outside(ap: ApertureG, uv: Array, slack: float) -> NDArray[np.bool_] | None:
    """Are all samples of each cell on the same dark side of a circular edge, by more than the cell's own spread?

    ``uv[cell, sample, 2]``. ``None`` for shapes this test does not cover."""

    if ap.shape != CIRCLE:
        return None
    r = np.hypot(uv[..., 0] - ap.offset_u, uv[..., 1] - ap.offset_v)
    spread = np.ptp(uv, axis=1).max(axis=1) + slack
    dark = r.min(axis=1) > ap.p1 + spread
    if ap.obstruction > 0.0:
        dark |= r.max(axis=1) < ap.obstruction - spread
    return dark


def blocked_by(train: SequentialTrain, medium: Medium, frame: FieldFrame) -> dict[str, float] | None:
    """Prove that no light of a field passes, or return ``None``.

    Each launch cell is followed without clipping by its centre and corners. It is dark once one clear aperture, or one flat
    absorber, stops all of them by a margin above the cell's whole footprint there. A cell that straddles two edges is quartered and
    judged again. The result gives the share of the launch frame each body stops. A cell that is still open leaves the question open."""

    whole = launch_frame(train)
    pitch, centres = whole.pitch(_SEARCH), whole.grid(_SEARCH)
    cells = len(centres)
    shares: dict[str, float] = {}
    for depth in range(_PROOF_SPLITS + 1):
        dark = _dark_cells(train, medium, frame, centres, pitch, 1.0 / (cells * 4**depth), shares)
        centres = centres[~dark]
        if not len(centres):
            return shares
        if 4 * len(centres) > cells:
            return None
        pitch = 0.5 * pitch
        centres = (centres[:, None, :] + 0.5 * pitch * np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])).reshape(-1, 2)
    return None


def _dark_cells(train: SequentialTrain, medium: Medium, frame: FieldFrame, centres: Array, pitch: Array, share: float,
                shares: dict[str, float]) -> NDArray[np.bool_]:
    """Which launch cells one body stops as a whole. Adds ``share`` per cell to the body's entry in ``shares``."""

    corners = np.array([[0, 0], [-1, -1], [-1, 1], [1, -1], [1, 1]]) * 0.5
    q = (centres[:, None, :] + corners * pitch).reshape(-1, 2)
    start = frame.points(q)
    route = train.continue_rays(medium, start, frame.directions(len(q)))
    shape = (len(centres), len(corners))
    slack = train.cfg.aperture_edge_tol_mm
    dark = np.zeros(shape[0], dtype=bool)

    def stop(cells: NDArray[np.bool_], name: str) -> None:
        fresh = cells & ~dark
        dark[fresh] = True
        if fresh.any():
            shares[name] = shares.get(name, 0.0) + float(fresh.sum()) * share

    points = [start]
    for face, hit in zip(train._smooth, route.hits, strict=True):
        height = sg.sag(face, np.sum(hit * hit, axis=1))[0]
        points.append(face.origin + hit[:, 0:1] * face.u_axis + hit[:, 1:2] * face.v_axis + height[:, None] * face.normal)
    points.append(np.where(route.ok[:, None], route.point, np.nan))
    flat = [s for s in train.obstacles if s.geometry == "plane" and s.aperture.shape == CIRCLE and not s.aperture.holes]
    with np.errstate(invalid="ignore", divide="ignore"):
        for i in range(len(points) - 1):
            a, b = points[i], points[i + 1]
            for s in flat:
                da, db = dot(a - s.origin, s.normal), dot(b - s.origin, s.normal)
                at = a + (da / (da - db))[:, None] * (b - a) - s.origin
                uv = np.column_stack((dot(at, s.u_axis), dot(at, s.v_axis))).reshape(*shape, 2)
                r = np.hypot(uv[..., 0] - s.aperture.offset_u, uv[..., 1] - s.aperture.offset_v)
                spread = np.ptp(uv, axis=1).max(axis=1) + slack
                crossed = (da * db < 0).reshape(shape).all(axis=1)
                hit_all = r.max(axis=1) < s.aperture.p1 - spread
                if s.aperture.obstruction > 0.0:
                    hit_all &= r.min(axis=1) > s.aperture.obstruction + spread
                stop(crossed & hit_all, s.surface_id)
            if i < len(train.faces):
                cells = _outside(train.faces[i].aperture, route.hits[i].reshape(*shape, 2), slack)
                if cells is not None:
                    stop(cells, train.faces[i].surface_id)
    return dark


__all__ = ["Box", "Chief", "EntrancePupil", "Found", "Issues", "LineIrradiance", "LineTransfer", "Lit", "Losses", "Parts", "Tally",
           "arriving", "blocked_by", "chief_ray", "direction_box", "entrance_pupil", "focal_length", "irradiance", "launch_box", "line_transfer",
           "total_irradiance"]
