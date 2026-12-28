"""Nominal coaxial contact of a round lens with an unpadded shoulder and retaining ring."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..mechanical.model import LensSeatV1
    from .catalog import OpticMechanicsV1

WARNING_CODE = "LENS_SEAT_PREVIEW_ASSUMPTION"
WARNING_MESSAGE = "Nominal lens seating assumes ideal contact. Entrance, engagement and locking are unverified."
TOLERANCE_MM = 1e-6
LENS_SEAT_RULES = ("LENS_SEAT_PROFILE_REQUIRED", "SIZE_MISMATCH", "LENS_SEAT_FLAT_TRIAL_ONLY",
                   "LENS_SEAT_NO_RADIAL_OVERLAP", "OPTIC_TOO_THICK", "LENS_PROFILE_INVALID",
                   "LENS_SEAT_ORIENTATION", "LENS_SEAT_CONTACT")


@dataclass(frozen=True)
class LensSurface:
    vertex_z_mm: float
    radius_mm: float | None

    def z_at(self, radial_mm: float) -> float:
        if self.radius_mm is None:
            return self.vertex_z_mm
        u = radial_mm / abs(self.radius_mm)
        if u > 1.0:
            raise ValueError("lens profile surface is undefined at this radius")
        return self.vertex_z_mm + math.copysign(radial_mm * u / (1 + math.sqrt(1 - u * u)), self.radius_mm)

    def flipped(self) -> LensSurface:
        return LensSurface(-self.vertex_z_mm, None if self.radius_mm is None else -self.radius_mm)


@dataclass(frozen=True)
class LensProfile:
    diameter_mm: float
    front: LensSurface
    rear: LensSurface
    clear_aperture_mm: float

    def __post_init__(self) -> None:
        edge = self.diameter_mm / 2
        if not math.isfinite(edge) or not 0 < self.clear_aperture_mm <= self.diameter_mm:
            raise ValueError("invalid lens profile diameter or clear aperture")
        for surface in (self.front, self.rear):
            if not math.isfinite(surface.vertex_z_mm) or (surface.radius_mm is not None
                    and (not math.isfinite(surface.radius_mm) or abs(surface.radius_mm) < edge)):
                raise ValueError("lens profile surface is undefined at the edge")
        _check_gap(self.front, self.rear, edge)

    def flipped(self) -> LensProfile:
        """Express the reversed optic about the same prescription origin."""
        return LensProfile(self.diameter_mm, self.rear.flipped(), self.front.flipped(), self.clear_aperture_mm)

    @classmethod
    def flat(cls, diameter_mm: float, thickness_mm: float) -> LensProfile:
        """An explicit, ideal flat trial block with local origin at its entrance face."""
        return cls(diameter_mm, LensSurface(0.0, None), LensSurface(thickness_mm, None), diameter_mm)


def _check_gap(front: LensSurface, rear: LensSurface, edge: float) -> None:
    # For coaxial spheres the sag derivative is ordered by signed curvature at every radius.
    if not all(rear.z_at(r) > front.z_at(r) for r in (0.0, edge)):
        raise ValueError("lens surfaces touch or cross")


def _number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("expected a finite lens dimension")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("expected a finite lens dimension")
    return number


def lens_profile_of(product: Any) -> LensProfile | None:
    """Derive the outer cross-section from an unambiguous round spherical/planar prescription."""

    if hasattr(product, "model_dump"):
        product = product.model_dump(mode="json", exclude_none=True)
    if not isinstance(product, Mapping) or product.get("category") != "LENS":
        return None
    try:
        geometry = product["design_geometry"]
        if geometry["kind"] != "CYLINDER":
            return None
        diameter = _number(geometry["diameter_mm"])
        edge = diameter / 2
        models = product.get("simulation_models")
        if models is None:
            models = [product["simulation_model"]]
        if not isinstance(models, (list, tuple)):
            return None
        sequences = [m for m in models if isinstance(m, Mapping) and m.get("model_kind") == "SURFACE_SEQUENCE"]
        if len(sequences) != 1:
            return None
        model = sequences[0]
        if (abs(_number(model["edge_radius_mm"]) - edge) > TOLERANCE_MM
                or model.get("edge_half_widths_mm") is not None):
            return None
        surfaces = []
        apertures = []
        for face in model["surfaces"]:
            if (any(face.get(key) is not None for key in ("aspheric_coefficients", "odd_aspheric_coefficients", "linear_sag_coefficient", "cylinder_axis",
                    "sag", "clear_half_widths_mm", "clear_shape", "edge_half_widths_mm", "holes", "aperture_center_mm"))
                    or _number(face["conic"] if face.get("conic") is not None else 0) != 0
                    or (face.get("edge_radius_mm") is not None and abs(_number(face["edge_radius_mm"]) - edge) > TOLERANCE_MM)
                    or face["traced"] != "TRANSMITTED"):
                return None
            radius = face.get("radius_mm")
            surface = LensSurface(_number(face["vertex_z_mm"]), None if radius is None else _number(radius))
            aperture = _number(face["clear_radius_mm"])
            # Validate even internal surfaces before relying on the outer shell.
            if (not math.isfinite(surface.vertex_z_mm) or not 0 < aperture <= edge
                    or (surface.radius_mm is not None and not edge <= abs(surface.radius_mm) < math.inf)):
                return None
            if surfaces:
                _check_gap(surfaces[-1], surface, edge)
            surfaces.append(surface)
            apertures.append(aperture)
        if len(surfaces) < 2:
            return None
        return LensProfile(diameter, surfaces[0], surfaces[-1], 2 * min(apertures))
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None


def lens_seat_details(seat: LensSeatV1, optic: OpticMechanicsV1, profile: LensProfile | None, *,
                      flipped: bool = False) -> tuple[str | None, dict[str, Any]]:
    """Use the extrema on the two distinct contact annuli, in the mount's axial direction."""

    if seat.flat_only:
        return "LENS_SEAT_FLAT_TRIAL_ONLY", {}
    if not optic.transmissive or optic.category != "LENS" or profile is None:
        return "LENS_SEAT_PROFILE_REQUIRED", {}
    if (optic.shape.value != "ROUND" or abs(profile.diameter_mm - optic.size_mm) > TOLERANCE_MM
            or abs(profile.diameter_mm - seat.trial_diameter_mm) > TOLERANCE_MM):
        return "SIZE_MISMATCH", {}
    return _contact_details(seat, profile, flipped=flipped)


def flat_lens_fit(seat: LensSeatV1, diameter_mm: float, thickness_mm: float, *,
                  washer_mm: float = 0.0) -> tuple[str | None, dict[str, Any]]:
    """Check an explicit flat trial block, with the optional washer on the ring side."""

    if not math.isfinite(diameter_mm) or abs(diameter_mm - seat.trial_diameter_mm) > TOLERANCE_MM:
        return "SIZE_MISMATCH", {}
    if not math.isfinite(thickness_mm) or thickness_mm <= 0:
        return "INVALID_LENS_TRIAL_THICKNESS", {}
    if not math.isfinite(washer_mm) or washer_mm < 0:
        return "INVALID_LENS_SEAT_WASHER", {}
    if seat.unshimmed_only and washer_mm != 0.0:
        return "LENS_SEAT_UNSHIMMED_ONLY", {}
    return _contact_details(seat, LensProfile.flat(diameter_mm, thickness_mm), washer_mm=washer_mm)


def _contact_details(seat: LensSeatV1, profile: LensProfile, *, flipped: bool = False,
                     washer_mm: float = 0.0) -> tuple[str | None, dict[str, Any]]:
    edge = profile.diameter_mm / 2
    shoulder_radius, ring_radius = seat.shoulder_bore_mm / 2, seat.ring_bore_mm / 2
    if max(shoulder_radius, ring_radius) >= edge:
        return "LENS_SEAT_NO_RADIAL_OVERLAP", {}

    if flipped:
        profile = profile.flipped()
    shoulder, shoulder_r = max((profile.rear.z_at(r), r) for r in (shoulder_radius, edge))
    ring, ring_r = min((profile.front.z_at(r), r) for r in (ring_radius, edge))
    gap = shoulder - ring
    if not math.isfinite(gap) or gap <= 0:
        return "LENS_PROFILE_INVALID", {}
    required = gap + washer_mm
    limit = seat.span_mm - seat.ring_thickness_mm
    origin = seat.shoulder_x_mm - shoulder
    ring_face = origin + ring - washer_mm
    details = {
        "required_mm": required, "remaining_mm": limit - required, "limit_mm": limit, "origin_x_mm": origin,
        "shoulder_x_mm": seat.shoulder_x_mm, "entrance_x_mm": seat.shoulder_x_mm - seat.span_mm,
        "ring_contact_x_mm": ring_face, "ring_face_x_mm": ring_face, "ring_outer_x_mm": ring_face - seat.ring_thickness_mm,
        "front_contact_z_mm": ring, "rear_contact_z_mm": shoulder, "ring_contact_radius_mm": ring_r,
        "shoulder_contact_radius_mm": shoulder_r, "shoulder_contact_z_mm": -shoulder if flipped else shoulder,
        "clear_aperture_mm": min(seat.shoulder_bore_mm, seat.ring_bore_mm, profile.clear_aperture_mm),
        "flipped": flipped, "washer_mm": washer_mm, "shoulder_washer_mm": 0.,
        "locking": "NOT_RUN", "entrance": "NOT_RUN",
    }
    return ("OPTIC_TOO_THICK" if required > limit + TOLERANCE_MM else None), details
