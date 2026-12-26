"""Local, nominal lens-tube geometry in millimetres from end.minus."""
from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from math import isclose, isfinite
from typing import Literal, Protocol

from ..mechanical.model import SM1_PITCH_MM, SM1_PITCH_TOLERANCE_MM
from .lens_seat import LensProfile

_TOL = 1e-6
Interval = tuple[float, float]
Mode = Literal["CAD", "DUAL_RING"]
ContactStatus = Literal["TWO_SIDED", "GAP", "SINGLE_RING"]


class _Bore(Protocol):
    thread: str
    gender: str
    pitch_mm: float
    nominal_length_mm: float
    front_depth_mm: float | None
    rear_depth_mm: float | None


class _Tube(Protocol):
    length_mm: float
    outer_diameter_mm: float
    bore: _Bore
    ring_thread: str
    cad_bore_mm: float
    ring_opening_mm: float
    ring_thickness_mm: float
    ring_starts_mm: tuple[float, ...]


class LensTubeError(ValueError):
    """A known contradiction in the requested local configuration."""

    def __init__(self, code: str, *, end: str | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.end = end


@dataclass(frozen=True)
class ThreadInsert:
    """An end component advancing inward from the corresponding face.

    The envelope shares the SM1 thread band. An optional inner diameter
    describes a coaxial cylindrical opening throughout the insertion depth.
    """

    thread: str
    gender: str
    pitch_mm: float
    depth_mm: float | None = None
    _: KW_ONLY
    # These facts describe the interface pairing in the requested placement.
    coaxial: bool | None = None
    opposed: bool | None = None
    inner_diameter_mm: float | None = None


@dataclass(frozen=True)
class LensTubeFit:
    mode: Mode
    flipped: bool
    a_mm: float
    b_mm: float | None
    origin_s_mm: float
    lens_interval_mm: Interval
    ring_intervals_mm: tuple[Interval, ...]
    minus_insert_interval_mm: Interval | None
    plus_insert_interval_mm: Interval | None
    feasible_a_mm: Interval | None
    contact_status: ContactStatus
    required_spacing_mm: float
    gap_mm: float | None
    minus_contact_radius_mm: float
    plus_contact_radius_mm: float
    cad_bore_mm: float
    cad_clear_aperture_reference_mm: float
    trial_clear_aperture_mm: float | None
    required_ring_count: int
    assumed_added_ring_count: int
    assumptions: tuple[str, ...]
    unverified: tuple[str, ...]
    signals: tuple[str, ...]


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _positive(value: float) -> bool:
    return _finite(value) and value > 0


def _insert_depth(
    insert: ThreadInsert | None, tube: _Tube, end: str, effective: float | None,
    unverified: list[str],
) -> float:
    if insert is None:
        return 0.0
    bore = tube.bore
    if insert.gender != "EXTERNAL":
        raise LensTubeError("THREAD_GENDER_MISMATCH", end=end)
    if insert.thread != bore.thread:
        raise LensTubeError("THREAD_STANDARD_MISMATCH", end=end)
    if not _positive(insert.pitch_mm) or not isclose(insert.pitch_mm, bore.pitch_mm, rel_tol=0, abs_tol=_TOL):
        raise LensTubeError("THREAD_PITCH_MISMATCH", end=end)
    if any(flag is not None and flag is not True for flag in (insert.coaxial, insert.opposed)):
        raise LensTubeError("THREAD_ALIGNMENT_MISMATCH", end=end)
    if insert.coaxial is None or insert.opposed is None:
        unverified.append(f"{end}_THREAD_ALIGNMENT")
    inner = insert.inner_diameter_mm
    if inner is not None and (
        not _finite(inner) or not 0 <= inner < tube.cad_bore_mm
    ):
        raise LensTubeError("INVALID_INSERT_OPENING", end=end)
    depth = insert.depth_mm
    if depth is None:
        unverified.append(f"{end}_INSERT_DEPTH")
        return 0.0
    if not _finite(depth) or not 0 <= depth <= tube.length_mm:
        raise LensTubeError("INVALID_INSERT_DEPTH", end=end)
    if depth > 0:
        if effective is None:
            unverified.append(f"{end}_EFFECTIVE_THREAD_DEPTH")
        elif depth > effective + _TOL:
            raise LensTubeError("INSERT_EXCEEDS_THREAD_DEPTH", end=end)
    return depth


def _radial_extent(profile: LensProfile, inner_radius: float) -> Interval:
    edge = profile.diameter_mm / 2
    return (
        min(profile.front.z_at(inner_radius), profile.front.z_at(edge)),
        max(profile.rear.z_at(inner_radius), profile.rear.z_at(edge)),
    )


def solve_lens_tube(
    tube: _Tube, profile: LensProfile, *, mode: Mode = "CAD", a_mm: float | None = None,
    flipped: bool = False, minus: ThreadInsert | None = None, plus: ThreadInsert | None = None,
) -> LensTubeFit:
    """Fit one lens locally using fixed CAD rings or an explicit movable pair.

    CAD anchors the lens at the minus ring. DUAL_RING takes a specified minus
    contact plane or centers the pair and clamps to the feasible interval.
    """
    if mode not in ("CAD", "DUAL_RING"):
        raise LensTubeError("INVALID_LENS_TUBE_MODE")
    if not isinstance(flipped, bool):
        raise LensTubeError("INVALID_LENS_TUBE_FLIPPED")
    if a_mm is not None and (mode == "CAD" or not _finite(a_mm)):
        raise LensTubeError("INVALID_LENS_TUBE_POSITION")

    length, thickness = tube.length_mm, tube.ring_thickness_mm
    bore = tube.bore
    starts = tube.ring_starts_mm
    effective_depths = (getattr(bore, "front_depth_mm", None), getattr(bore, "rear_depth_mm", None))
    if (
        not all(map(_positive, (length, tube.outer_diameter_mm, bore.nominal_length_mm, bore.pitch_mm,
                                tube.cad_bore_mm, tube.ring_opening_mm, thickness)))
        or not isclose(bore.pitch_mm, SM1_PITCH_MM, rel_tol=0, abs_tol=SM1_PITCH_TOLERANCE_MM)
        or not isclose(length, bore.nominal_length_mm, rel_tol=0, abs_tol=_TOL)
        or bore.gender != "INTERNAL" or bore.thread != "SM1" or tube.ring_thread != bore.thread
        or not tube.ring_opening_mm < tube.cad_bore_mm < tube.outer_diameter_mm
        or any(depth is not None and (not _positive(depth) or depth > length) for depth in effective_depths)
        or not 1 <= len(starts) <= 2
        or any(not _finite(start) or start < 0 or start + thickness > length + _TOL for start in starts)
        or (len(starts) == 2 and starts[0] + thickness > starts[1] + _TOL)
    ):
        raise LensTubeError("INVALID_LENS_TUBE_GEOMETRY")
    if profile.diameter_mm > tube.cad_bore_mm + _TOL:
        raise LensTubeError("LENS_EXCEEDS_CAD_BORE")
    if flipped:
        profile = profile.flipped()
    rim = tube.ring_opening_mm / 2
    edge = profile.diameter_mm / 2
    if edge <= rim:
        raise LensTubeError("LENS_TUBE_NO_RADIAL_OVERLAP")
    # Spherical and planar surfaces are monotone on each coaxial annulus.
    front, front_r = min((profile.front.z_at(r), r) for r in (rim, edge))
    rear, rear_r = max((profile.rear.z_at(r), r) for r in (rim, edge))
    spacing = rear - front
    if not _positive(spacing):
        raise LensTubeError("LENS_PROFILE_INVALID")
    lens_front, lens_rear = _radial_extent(profile, 0.0)

    assumptions = [
        "CAD_RING_AND_BORE_DIMENSIONS", "IDEAL_COAXIAL_CONTACT_ANNULI",
        "NO_WASHERS", "PASSAGE_THROUGH_THREAD_ASSUMED",
    ]
    unverified = [
        "LENS_ENTRANCE", "RING_CONTACT_SURFACES", "RING_THREAD_ENGAGEMENT",
        "LOCKING_AND_ACCESS", "OPTICAL_CLEARANCE", "RING_SUPPLY",
    ]
    signals = []
    dm = _insert_depth(minus, tube, "end.minus", effective_depths[0], unverified)
    dp = _insert_depth(plus, tube, "end.plus", effective_depths[1], unverified)
    if dm + dp > length + _TOL:
        raise LensTubeError("END_INSERTS_OVERLAP")
    # Bound a using lens extent at radii actually occupied by each insert.
    insert_bounds = []
    for insert, depth in ((minus, dm), (plus, dp)):
        if insert is None or depth == 0 or insert.inner_diameter_mm is None or insert.inner_diameter_mm / 2 > edge:
            insert_bounds.append(None)
        else:
            insert_bounds.append(_radial_extent(profile, insert.inner_diameter_mm / 2))
    minus_extent, plus_extent = insert_bounds

    feasible = None
    if mode == "CAD":
        rings = tuple((start, start + thickness) for start in starts)
        a = rings[0][1]
        b = rings[1][0] if len(rings) == 2 else None
    else:
        assumptions.append("MOVABLE_DUAL_RING")
        if len(starts) == 1:
            assumptions.append("SECOND_RING_ADDED_FOR_TRIAL")
        lower = max(dm + thickness, front - lens_front)
        upper = min(length - dp - thickness - spacing, length + front - lens_rear)
        if minus_extent is not None:
            lower = max(lower, dm + front - minus_extent[0])
        if plus_extent is not None:
            upper = min(upper, length - dp + front - plus_extent[1])
        if lower > upper + _TOL:
            raise LensTubeError("NO_FEASIBLE_LENS_TUBE_POSITION")
        if lower > upper:
            upper = lower
        feasible = (lower, upper)
        if a_mm is None:
            centered = (dm + length - dp - spacing) / 2
            a = min(max(centered, lower), upper)
        elif lower - _TOL <= a_mm <= upper + _TOL:
            a = a_mm
        else:
            raise LensTubeError("LENS_TUBE_POSITION_OUT_OF_RANGE")
        b = a + spacing
        rings = ((a - thickness, a), (b, b + thickness))

    gap = None if b is None else b - a - spacing
    if gap is not None and gap < -_TOL:
        raise LensTubeError("LENS_RING_INTERFERENCE")
    if gap is not None and abs(gap) <= _TOL:
        gap = 0.0
    contact: ContactStatus = "SINGLE_RING" if gap is None else "TWO_SIDED" if gap == 0 else "GAP"
    origin = a - front
    lens_interval = (origin + lens_front, origin + lens_rear)
    if lens_interval[0] < -_TOL or lens_interval[1] > length + _TOL:
        raise LensTubeError("LENS_PROTRUDES")
    for end, insert, depth, ring_margin, lens_margin, extent in (
        ("end.minus", minus, dm, rings[0][0] - dm, lens_interval[0] - dm, minus_extent),
        ("end.plus", plus, dp, length - dp - rings[-1][1], length - dp - lens_interval[1], plus_extent),
    ):
        if ring_margin < -_TOL:
            raise LensTubeError("INSERT_RING_INTERFERENCE", end=end)
        if abs(ring_margin) <= _TOL:
            signals.append(f"{end}_ZERO_RING_MARGIN")
        if abs(lens_margin + depth) <= _TOL:
            signals.append(f"{end}_ZERO_LENS_TO_FACE_MARGIN")
        if insert is None or depth == 0:
            continue
        if lens_margin <= _TOL and insert.inner_diameter_mm is None:
            unverified.append(f"{end}_INSERT_LENS_CLEARANCE")
        if extent is not None:
            margin = origin + extent[0] - dm if end == "end.minus" else length - dp - origin - extent[1]
            if margin < -_TOL:
                raise LensTubeError("INSERT_LENS_INTERFERENCE", end=end)
            if abs(margin) <= _TOL:
                signals.append(f"{end}_ZERO_INSERT_LENS_MARGIN")

    # A clear contact fit says nothing about an end cap blocking the beam.
    opening = min(tube.ring_opening_mm, profile.clear_aperture_mm)
    unknown_opening = False
    for end, insert in (("end.minus", minus), ("end.plus", plus)):
        if insert is None:
            continue
        if insert.inner_diameter_mm is None:
            unverified.append(f"{end}_INSERT_OPENING")
            unknown_opening = True
        else:
            opening = min(opening, insert.inner_diameter_mm)
    if opening == 0:
        signals.append("OPTICAL_PATH_BLOCKED")
    return LensTubeFit(
        mode=mode, flipped=flipped, a_mm=a, b_mm=b, origin_s_mm=origin,
        lens_interval_mm=lens_interval, ring_intervals_mm=rings,
        minus_insert_interval_mm=(0.0, dm) if minus is not None and minus.depth_mm is not None else None,
        plus_insert_interval_mm=(length - dp, length) if plus is not None and plus.depth_mm is not None else None,
        feasible_a_mm=feasible, contact_status=contact, required_spacing_mm=spacing, gap_mm=gap,
        minus_contact_radius_mm=front_r, plus_contact_radius_mm=rear_r,
        cad_bore_mm=tube.cad_bore_mm, cad_clear_aperture_reference_mm=tube.ring_opening_mm,
        trial_clear_aperture_mm=None if unknown_opening and opening else opening,
        required_ring_count=len(rings), assumed_added_ring_count=len(rings) - len(starts),
        assumptions=tuple(assumptions), unverified=tuple(unverified), signals=tuple(signals),
    )
