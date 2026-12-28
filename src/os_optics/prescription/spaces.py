"""Object and image spaces that are not air.

A sequential file may state a medium before the first surface or after the last one: an object under water or oil, a sensor
cemented to its cover glass. The native model has no such space, only elements in the Project's environment, so the medium becomes
part of the first or last element: a body of it from that surface past the object or image plane, closed by a plane face
(``enclosed``). The source and the image plane stand inside the body and state its medium. The closing face is behind the source, and
behind the image plane, which absorbs, so it adds nothing to the light the design sends to its image.
"""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

from ..composition.rotation import QUARTER_TURN_DEG, cos_sin_deg
from .errors import PrescriptionErrorCode as E, ProblemList
from .ir import IrSurface, Prescription

#: The labels of the closing faces in the import report (no file's surface: a label the readers do not produce).
OBJECT_SPACE_END = "(object space)"
IMAGE_SPACE_END = "(image space)"
SPACE_ENDS = frozenset({OBJECT_SPACE_END, IMAGE_SPACE_END})
_MIN_MARGIN_MM = Decimal(1)


def _margin(surface: IrSurface) -> Decimal:
    """How far the body goes on past the object or image plane (mm): beyond the rim of a hemispherical face."""

    return max(_MIN_MARGIN_MM, surface.clear_reach_mm)


def launch_distance_mm(rx: Prescription) -> Decimal:
    """How far before the first vertex the light of an object at infinity in a medium starts: before the rim of that face."""

    return 2 * _margin(rx.surfaces[0])


def _object_reach(rx: Prescription, distance: Decimal) -> Decimal:
    """The half width the object space needs at the plane the light starts on: the object heights, or the width of the light
    that meets the first face inside its clear aperture at the largest field angle."""

    clear = rx.surfaces[0].clear_reach_mm  # (an aperture beside the vertex: out to its farthest point)
    size = max(((x * x + y * y).sqrt() for x, y in rx.fields), default=Decimal(0))
    if rx.field_type == "height":
        return max(clear, size)
    steep = max((abs(value) for field in rx.fields for value in field), default=Decimal(0))
    if not steep or steep >= QUARTER_TURN_DEG:
        return clear
    c, s = cos_sin_deg(float(steep))
    return clear + 2 * distance * Decimal(s / c) if c else clear  # (2: both field angles at once)


def _plane(label: str, like: IrSurface, clear: Decimal, thickness: Decimal, material) -> IrSurface:
    return IrSurface(label=label, location=replace(like.location, row=None, surface=label), clear_semi_diameter_mm=clear, thickness_mm=thickness, material=material)


def enclosed(rx: Prescription, problems: ProblemList) -> Prescription:
    """``rx`` with its object and image media closed into bodies (module docstring); ``rx`` itself when both are air."""

    if rx.object_medium is not None and rx.object_medium.is_vacuum:
        problems.add(E.UNSUPPORTED_FEATURE, "an evacuated object space is not read beside a design in air: state zero pressure for the "
                     "whole design, or give the window that closes the vacuum", rx.object_medium.location)
        return rx
    first, last = rx.surfaces[0], rx.surfaces[-1]
    if rx.object_medium is not None:
        finite = rx.object is not None and rx.object.distance_mm is not None and not rx.object.infinite
        distance = rx.object.distance_mm if finite else launch_distance_mm(rx)  # type: ignore[union-attr]
        if distance <= 0:
            problems.add(E.UNSUPPORTED_FEATURE, "an object on or behind the first surface is read in air only", rx.object_medium.location)
            return rx
        lead = distance + _margin(first)
        if first.is_mirror and first.thickness_mm is not None:
            lead = max(lead, -first.thickness_mm + _margin(first))
        rx = replace(rx, surfaces=(_plane(OBJECT_SPACE_END, first, _object_reach(rx, distance), lead, rx.object_medium), *rx.surfaces),
                     lead_mm=lead, object=None)
    if last.material is not None and not last.is_mirror and not last.material.is_vacuum:
        where = last.location.at("material")
        if rx.image is None:
            problems.add(E.UNSUPPORTED_FEATURE, "the design ends in glass: give the surface where this glass ends, or an image row for an image "
                         "inside it", where)
            return rx
        if last.thickness_mm is None:
            problems.add(E.UNSUPPORTED_FEATURE, "the image space is not air and the file states no finite distance to the image: give the "
                         "distance, or end the design with a face to air", where)
            return rx
        if rx.breaks_before_image:
            problems.add(E.UNSUPPORTED_FEATURE, "an image decentred or tilted in a medium other than air is not read: give the image surface "
                         "on the axis of the last surface", where)
            return rx
        way = -1 if sum(s.is_mirror for s in rx.surfaces) % 2 else 1  # (against +Z after an odd number of mirrors)
        margin = way * _margin(last)
        inside = last.thickness_mm if last.thickness_mm * way > 0 else Decimal(0)  # (a virtual image is not in the body)
        end = _plane(IMAGE_SPACE_END, last, max(last.clear_reach_mm, rx.image_semi_diameter_mm or Decimal(0)),
                     last.thickness_mm - inside - margin, None)
        rx = replace(rx, surfaces=(*rx.surfaces[:-1], replace(last, thickness_mm=inside + margin), end))
    return rx


__all__ = ["IMAGE_SPACE_END", "OBJECT_SPACE_END", "SPACE_ENDS", "enclosed", "launch_distance_mm"]
