"""Finite radial edges for *inspection* of a round singlet. Lengths are millimetres.

The nominal surface edge fixes both the sharp corner and the level of its platform.
A shoulder replaces that corner with a tangent arc. A bevel removes material at
the outside diameter. Neither changes a clear aperture or a traced surface.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

from ..optical_view.surface_mesh import Circle

if TYPE_CHECKING:
    from .bodies import CoaxialSurface, OpticalBody
    from .checks import PlacedBody


#: Bisections to locate a shoulder tangency, stopping earlier at adjacent representable radii.
_SHOULDER_BISECTIONS = 64
#: Maximum axial mismatch between the tangent arc and the platform at the solved radius (mm).
_TANGENCY_TOL_MM = 1e-10
#: Below this absolute direction cosine the lens axis is effectively parallel to the design-Z planes.
_MIN_AXIS_Z = 1e-12


def _finite(value: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class RimSpec:
    """Outer radius, optional tangent fillet radius and radial bevel width.

    A positive bevel slope magnitude means material removed per unit of radius.
    Its sign in the element frame follows from which face bounds the glass.
    """

    outer_radius_mm: float
    shoulder_radius_mm: float = 0.0
    bevel_width_mm: float = 0.0
    bevel_slope: float = 1.0

    def __post_init__(self) -> None:
        if not all(_finite(x) for x in (self.outer_radius_mm, self.shoulder_radius_mm, self.bevel_width_mm, self.bevel_slope)):
            raise ValueError("rim dimensions and slope must be finite numbers")
        if self.outer_radius_mm <= 0 or self.shoulder_radius_mm < 0 or self.bevel_width_mm < 0 or self.bevel_slope <= 0:
            raise ValueError("positive outer radius and bevel slope, nonnegative shoulder radius and bevel width required")
        if self.bevel_width_mm >= self.outer_radius_mm or not math.isfinite(self.bevel_width_mm * self.bevel_slope):
            raise ValueError("the bevel must fit within the outer radius and have a finite depth")


#: (component instance id, optional compound member id) -> local surface id -> finish.
RimSelections = Mapping[tuple[str, str | None], Mapping[str, RimSpec]]


@dataclass(frozen=True)
class Shoulder:
    """Arc from the polished surface to the platform, on the indicated half of the circle."""

    start_radius_mm: float
    end_radius_mm: float
    radius_mm: float
    center_z_mm: float
    sign: int

    @property
    def center_r_mm(self) -> float:
        return self.end_radius_mm


@dataclass(frozen=True)
class RadialRim:
    """Resolved edge in element coordinates. The bevel slope here is signed."""

    profile_end_mm: float
    outer_radius_mm: float
    platform_z_mm: float
    shoulder: Shoulder | None
    bevel_width_mm: float
    bevel_slope: float

    @property
    def profile_stop_mm(self) -> float:
        return self.profile_end_mm if self.shoulder is None else self.shoulder.start_radius_mm

    @property
    def platform_start_mm(self) -> float:
        return self.profile_end_mm if self.shoulder is None else self.shoulder.end_radius_mm

    @property
    def bevel_start_mm(self) -> float:
        return self.outer_radius_mm - self.bevel_width_mm

    @property
    def knots_mm(self) -> tuple[float, ...]:
        return tuple(sorted({self.profile_stop_mm, self.platform_start_mm, self.bevel_start_mm, self.outer_radius_mm}))

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out.update(profile_stop_mm=self.profile_stop_mm, platform_start_mm=self.platform_start_mm, bevel_start_mm=self.bevel_start_mm)
        if self.shoulder is not None:
            out["shoulder"]["center_r_mm"] = self.shoulder.center_r_mm
        return out

    def height_and_cosine(self, r: float) -> tuple[float, float]:
        """Local z and the +Z component of the unit normal on the part outside the polished surface."""

        if not self.profile_stop_mm <= r <= self.outer_radius_mm:
            raise ValueError("radius outside the rim")
        arc = self.shoulder
        if arc is not None and r < self.platform_start_mm:
            d = arc.center_r_mm - r
            height = math.sqrt(max(0.0, (arc.radius_mm - d) * (arc.radius_mm + d)))
            return arc.center_z_mm + arc.sign * height, height / arc.radius_mm
        if r > self.bevel_start_mm:
            return self.platform_z_mm + (r - self.bevel_start_mm) * self.bevel_slope, 1 / math.hypot(1, self.bevel_slope)
        return self.platform_z_mm, 1.0


def _tangent(surface: CoaxialSurface, end: float, platform: float, radius: float) -> Shoulder:
    """Solve z(r) + sign * R * (1 - n_z(r)) = platform on the outside branch.

    The arc is tangent to the profile at r and horizontal at r + R * |n_x(r)|.
    Its radial span cannot exceed R. A root that would cut into the clear
    aperture or miss the nominal corner cannot describe this shoulder.
    """

    normal = surface.profile.normal(end, 0.0)
    if normal is None or normal[0] == 0 or normal[2] <= 0:
        raise ValueError(f"{surface.surface_id}: shoulder needs a finite nonzero profile slope at the edge")
    sign = 1 if normal[0] < 0 else -1

    def residual(r: float) -> tuple[float, float]:
        n = surface.profile.normal(r, 0.0)
        z = surface.profile_z(r, 0.0)
        if n is None or z is None or n[2] <= 0 or not math.isfinite(z):
            raise ValueError(f"{surface.surface_id}: undefined shoulder tangency")
        return sign * (z - platform) + radius * (1 - n[2]), -sign * n[0]

    left = max(surface.aperture.r, end - radius)
    right = end
    if left >= right or residual(left)[0] > 0:
        raise ValueError(f"{surface.surface_id}: shoulder does not fit outside the clear aperture")
    for _ in range(_SHOULDER_BISECTIONS):
        mid = (left + right) / 2
        if mid == left or mid == right:
            break
        if residual(mid)[0] > 0:
            right = mid
        else:
            left = mid
    error, sine = residual(left)
    finish = left + radius * sine
    if not (left < end < finish and sine < 1) or abs(error) > _TANGENCY_TOL_MM:
        raise ValueError(f"{surface.surface_id}: no tangent shoulder straddles the profile edge")
    return Shoulder(left, finish, radius, platform - sign * radius, sign)


def _singlet(body: OpticalBody) -> float:
    from .bodies import Slab

    if (body.model_kind != "SURFACE_SEQUENCE" or len(body.surfaces) != 2 or len(body.pieces) != 1
            or not isinstance(body.pieces[0], Slab) or not body.pieces[0].rotational or not isinstance(body.outline, Circle)):
        raise ValueError("rim inspection requires a round rotational two-surface singlet")
    return body.outline.r


def with_rims(body: OpticalBody, rims: Mapping[str, RimSpec]) -> OpticalBody:
    """Return a new singlet with the named surfaces finished to their stated outer radius.

    Each profile end is fixed by the original surface edge, or the original
    outline where the surface has no smaller edge. Enlarging the outline
    requires both surfaces. No prior inspection result or pose is reused.
    """

    from .bodies import Slab, _radius_bound

    old = _singlet(body)
    ids = {s.surface_id for s in body.surfaces}
    if any(s.rim is not None and (s.rim.shoulder or s.rim.bevel_width_mm or s.rim.outer_radius_mm != old)
           for s in body.surfaces):
        raise ValueError("define rims on the original body")
    if not rims or not set(rims) <= ids or not all(isinstance(spec, RimSpec) for spec in rims.values()):
        raise ValueError("provide a RimSpec for each selected surface id of the singlet")
    radii = {spec.outer_radius_mm for spec in rims.values()}
    if len(radii) != 1:
        raise ValueError("both faces must share one outer radius")
    outer = next(iter(radii))
    if outer < old or (outer > old and set(rims) != ids):
        raise ValueError("the outer radius cannot shrink the lens and enlarging it needs both faces")

    def finish(surface: CoaxialSurface, direction: int) -> CoaxialSurface:
        aperture = surface.aperture
        if (not isinstance(aperture, Circle) or aperture.cx or aperture.cy or surface.region is not None
                or not surface.round_edge):
            raise ValueError("explicit rims require centred round clear apertures without holes")
        spec = rims.get(surface.surface_id)
        if spec is None:
            return surface
        end = old if surface.edge is None else surface.edge[0]
        z = surface.profile_z(end, 0.0)
        if z is None or not math.isfinite(z) or end < aperture.r:
            raise ValueError(f"{surface.surface_id}: profile must reach its edge and contain the clear aperture")
        shoulder = None if not spec.shoulder_radius_mm else _tangent(surface, end, z, spec.shoulder_radius_mm)
        rim = RadialRim(end, outer, z, shoulder, spec.bevel_width_mm, direction * spec.bevel_slope if spec.bevel_width_mm else 0.0)
        if rim.platform_start_mm > rim.bevel_start_mm or not math.isfinite(rim.height_and_cosine(outer)[0]):
            raise ValueError(f"{surface.surface_id}: no room for platform and bevel inside the outer radius")
        return replace(surface, edge=(end, end), rim=rim)

    faces = (finish(body.surfaces[0], 1), finish(body.surfaces[1], -1))
    outline = Circle(0.0, 0.0, outer)
    pieces = (Slab(body.media[0], *faces, outline),)
    radius, box = _radius_bound(pieces)
    return replace(body, surfaces=faces, pieces=pieces, outline=outline, gap_outlines=(outline,), radius=radius, box=box)


def rim_section(placed: PlacedBody, *, radius_mm: float | None = None,
                axial_band_mm: tuple[float, float] | None = None) -> dict[str, Any]:
    """Two exact design-frame face circles at a local radius and optional radial bound over a design-Z band.

    For a tilted axis, bound the *whole lens* in the band by the intersection
    of its infinite circumscribed cylinder with the band. At a fixed world z
    this is an ellipse of semi-major axis outer_radius / |axis_z|. The axis
    centre is affine in z, so the maximum centre offset occurs at an endpoint.
    A loose bound cannot establish interference or that the band is occupied.
    """

    outer = _singlet(placed.body)
    radius = outer if radius_mm is None else radius_mm
    if not _finite(radius) or not 0 <= radius <= outer:
        raise ValueError("section radius must be finite and lie inside the lens")
    if (not all(_finite(v) for v in (*placed.position_mm, *placed.quaternion_wxyz))
            or not any(placed.quaternion_wxyz)):
        raise ValueError("a finite pose with nonzero quaternion is required")
    axis = placed.axis
    data: dict[str, Any] = {
        "instance_id": placed.body.instance_id, "member_id": placed.body.member_id,
        "radius_mm": radius, "outer_radius_mm": outer, "axis": list(axis),
    }
    span = math.hypot(*axis[:2]) * radius
    for name, surface in zip(("front", "back"), placed.body.surfaces, strict=True):
        z = surface.z(radius, 0.0)
        if z is None or not math.isfinite(z):
            raise ValueError(f"{surface.surface_id}: undefined height at section radius")
        center = placed.to_world((0.0, 0.0, z))
        data[f"{name}_surface_id"] = surface.surface_id
        data[f"{name}_center_mm"] = list(center)
        data[f"{name}_z_mm"] = [center[2] - span, center[2] + span]
    if axial_band_mm is not None:
        if len(axial_band_mm) != 2 or not all(_finite(x) for x in axial_band_mm) or axial_band_mm[0] > axial_band_mm[1]:
            raise ValueError("the design-Z band requires two finite ordered limits")
        if abs(axis[2]) < _MIN_AXIS_Z:
            raise ValueError("a radial bound requires the lens axis to cross the design-Z planes")
        x, y, z0 = placed.position_mm
        offsets = ((z - z0) / axis[2] for z in axial_band_mm)
        reach = max(math.hypot(x + axis[0] * t, y + axis[1] * t) for t in offsets)
        data["axial_band_mm"] = list(axial_band_mm)
        data["radial_upper_mm"] = reach + outer / abs(axis[2])
        data["radial_exact"] = False
        if axis[0] == axis[1] == 0:
            front, back = (s.z(outer, 0.0) for s in placed.body.surfaces)
            if front is not None and back is not None and front <= back:
                lo, hi = sorted((z0 + axis[2] * front, z0 + axis[2] * back))
                data["radial_exact"] = max(lo, axial_band_mm[0]) <= min(hi, axial_band_mm[1])
    return data
