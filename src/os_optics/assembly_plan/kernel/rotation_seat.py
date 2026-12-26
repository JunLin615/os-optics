"""Nominal contact of a bare round plate with an estimated stop on a rotation mount."""

from __future__ import annotations

import math

from ..mechanical.model import MountIdentityV1, MountKindV1, OpticShapeV1, PublicBasisV1
from .beam import PLATE_CATEGORIES
from .catalog import KMount, OpticMechanicsV1
from .models import OpticRequest

WARNING_CODE = "ROTATION_SEAT_PREVIEW_ASSUMPTION"
WARNING_MESSAGE = ("The plate's rear face rests against an estimated stop. Retainer travel, thread engagement "
                   "and locking are unverified.")
PLATE_REQUIRED = "ROTATION_SEAT_BARE_PLATE_REQUIRED"
RULES = (PLATE_REQUIRED, "ROTATION_SEAT_ORIENTATION", "ROTATION_SEAT_CONTACT")
_CATEGORIES = PLATE_CATEGORIES | {"BEAMSPLITTER_PLATE"}
_TOLERANCE_MM = 1e-6


def assumed_stop(mount: KMount | MountIdentityV1) -> bool:
    return (mount.mount_kind is MountKindV1.ROTATION and mount.seat_stop_x_mm is not None
            and mount.basis_of("seat_stop_x_mm") is PublicBasisV1.PREVIEW_ASSUMPTION)


def eligible(request: OpticRequest) -> bool:
    optic = request.mechanics
    if (request.optical_sku != optic.optical_sku or not optic.bare_parallel_plate
            or optic.category not in _CATEGORIES or optic.shape is not OpticShapeV1.ROUND
            or not optic.transmissive or optic.curved or request.ports or request.lens_profile is not None
            or len(optic.visual) != 1):
        return False
    body = optic.visual[0]
    return (body.kind == "CYLINDER" and body.finish == "GLASS" and body.axis == "z" and body.inner_radius_mm == 0
            and body.base_mm is not None and math.dist(body.base_mm, (0., 0., optic.axial_min_mm)) <= _TOLERANCE_MM
            and body.length_mm is not None and abs(body.length_mm - optic.thickness_mm) <= _TOLERANCE_MM
            and body.radius_mm is not None and abs(2 * body.radius_mm - optic.size_mm) <= _TOLERANCE_MM
            and abs(optic.axial_max_mm - optic.axial_min_mm - optic.thickness_mm) <= _TOLERANCE_MM)


def details(mount: KMount, optic: OpticMechanicsV1) -> dict[str, float]:
    assert mount.seat_stop_x_mm is not None
    return {"seat_stop_x_mm": mount.seat_stop_x_mm, "origin_x_mm": mount.seat_stop_x_mm - optic.axial_max_mm,
            "plate_front_x_mm": mount.seat_stop_x_mm - optic.thickness_mm, "centre_height_mm": mount.centre_height_mm}
