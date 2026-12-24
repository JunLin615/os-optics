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

import numpy as np
from numpy.typing import NDArray

from ..math.vectors import dot
from ..optics.apertures import CIRCLE
from ..optics.surfaces import sag as sg
from ..scene.model import ApertureG
from .sequential import (
    LOSS_NAMES,
    REVERSED,
    UNDETERMINED,
    FieldFrame,
    Medium,
    Rays,
    SequentialError,
    SequentialTrain,
    field_frame,
)

Array = NDArray[np.float64]

_MM_PER_NM = 1e-6
#: Search grids for the lit part of the launch plane, and how often its frame may be tightened or widened.
_SEARCH = 65
_FINE_SEARCH = 257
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

    def pitch(self, count: int) -> Array:
        return (self.hi - self.lo) / count

    def around(self, q: Array, margin: Array) -> Box:
        return Box(q.min(axis=0) - margin, q.max(axis=0) + margin)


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


def _search(trace: Callable[[Array], Rays], whole: Box) -> tuple[Box | None, Tally]:
    """Tighten a box around the coordinates whose rays pass. ``None`` when even the fine grid finds none."""

    box, count, tally = whole, _SEARCH, Tally(0, 0, ())
    for _ in range(_SEARCH_PASSES):
        c = box.grid(count)
        rays = trace(c)
        tally = Tally.of(rays)
        if not tally.passed:
            if count == _FINE_SEARCH:
                return None, tally
            count = _FINE_SEARCH
            continue
        sides = _ring(rays.passed, count)
        if sides.any() and box is not whole:
            box = _widen(box, sides)
            continue
        tight = box.around(c[rays.passed], _MARGIN_CELLS * box.pitch(count))
        if ((tight.hi - tight.lo) >= _TIGHT * (box.hi - box.lo)).all():
            return tight, tally
        box, count = tight, _SEARCH
    return box, tally


def _locate(train: SequentialTrain, trace: Callable[[SequentialTrain, Array], Rays], whole: Box) -> tuple[Box | None, Tally]:
    """A box around all light that passes, or ``None`` when no sample does.

    Absorbers and central obstructions can split the light into separate parts, and a grid that finds one of them says nothing
    about the others. The openings alone leave one connected part that contains them all, so that part is what gets boxed."""

    openings = train.openings
    box, tally = _search(lambda c: trace(openings, c), whole)
    if box is None or openings is train:
        return box, tally
    for count in (_SEARCH, _FINE_SEARCH):
        tally = Tally.of(trace(train, box.grid(count)))
        if tally.passed:
            return box, tally
    return None, tally


def launch_frame(train: SequentialTrain) -> Box:
    """All launch coordinates that can meet the front element."""

    size = train.launch_reach
    return Box(np.array([-size, -size]), np.array([size, size]))


def launch_box(train: SequentialTrain, medium: Medium, frame: FieldFrame) -> tuple[Box | None, Tally]:
    """The part of a field's launch plane whose light reaches the sensor, and the last search tally."""

    return _locate(train, lambda t, q: t.trace(medium, frame.points(q), frame.directions(len(q)), power=False), launch_frame(train))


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
        issues.model["INTERFACE_RESPONSE_NOT_ESTABLISHED"] = "a coating or grazing incidence is outside the interface data"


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


def _reverse(train: SequentialTrain, medium: Medium, uv: Array, c: Array, power: bool) -> Rays:
    """Rays that leave a sensor point against light of direction cosines ``c``. Cosines beyond the unit circle never pass."""

    image = train.image
    toward = -math.copysign(1.0, float(dot(image.normal, train.axis))) * image.normal
    point = image.origin + uv[0] * image.u_axis + uv[1] * image.v_axis
    squared = np.sum(c * c, axis=1)
    real = squared < 1.0
    c = np.where(real[:, None], c, 0.0)
    d = -c[:, 0:1] * image.u_axis - c[:, 1:2] * image.v_axis + np.sqrt(np.where(real, 1.0 - squared, 1.0))[:, None] * toward
    rays = train.trace(medium, np.broadcast_to(point, d.shape).copy(), d, reverse=True, power=power)
    return replace(rays, loss=np.where(real, rays.loss, REVERSED).astype(rays.loss.dtype))


def direction_box(train: SequentialTrain, medium: Medium, uv: Array) -> tuple[Box | None, Tally]:
    """The direction cosines from which light reaches a sensor point, searched over the whole hemisphere."""

    return _locate(train, lambda t, c: _reverse(t, medium, uv, c, False), Box(np.array([-1.0, -1.0]), np.array([1.0, 1.0])))


def irradiance(train: SequentialTrain, medium: Medium, uv: Array, box: Box, count: int, losses: Losses) -> LineIrradiance:
    """Reverse trace from one sensor point. ``du dv`` already carries the obliquity on the sensor."""

    issues = Issues()
    traced = 0
    for _ in range(_SEARCH_PASSES):
        c = box.grid(count)
        rays = _reverse(train, medium, uv, c, losses.interfaces)
        traced += len(c)
        sides = _ring(rays.passed, count)
        if not sides.any():
            break
        box = _widen(box, sides)
    else:
        issues.numerical["PUPIL_FRAME_OPEN"] = "light reaches the border of the sampled direction frame"
    tally = Tally.of(rays)
    _undetermined(tally, issues)
    _model_issues(train, medium, rays, losses, issues)
    pitch = box.pitch(count)
    cell = float(pitch[0] * pitch[1])
    if not tally.passed:
        issues.numerical["PUPIL_NOT_SAMPLED"] = "no sampled direction reaches this sensor point"
    return LineIrradiance(float(_power(rays, losses).sum()) * cell, tally.passed * cell, tally, traced, issues)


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


__all__ = ["Box", "Chief", "EntrancePupil", "Issues", "LineIrradiance", "LineTransfer", "Losses", "Tally", "blocked_by", "chief_ray",
           "direction_box", "entrance_pupil", "focal_length", "irradiance", "launch_box", "line_transfer"]
