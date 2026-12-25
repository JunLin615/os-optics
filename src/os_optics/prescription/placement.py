"""Where the rows of a prescription with coordinate breaks stand in the unit frame.

A sequential file places each surface in the frame its rows have built up so far. A surface's spacing moves that frame along
its own Z axis. A coordinate break (``ir.IrBreak``) decentres it and turns it, then moves it along the new Z axis:

* order 0: the decentres (X and Y of the old frame), then the tilts about X, about the new Y and about the newest Z:
  ``p = d + Rx Ry Rz q`` for a point ``q`` of the new frame;
* any other order: the tilts about Z, about the new Y and about the newest X, then the decentres along the turned axes:
  ``p = Rz Ry Rx (d + q)``. A break with the opposite signs in this order undoes one of order 0.

Every tilt is right-handed (a positive tilt about X turns Y towards Z). Without a break every surface stands in the unit frame
itself and its ``z`` is the exact sum of the spacings before it.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Context, Decimal

from ..composition.rotation import Quaternion, Vector, add, axis_angle_quaternion, multiply, normalize_quaternion, rotate
from .ir import IrBreak, Prescription

#: Exact arithmetic on prescription values (sums of spacings): wide enough that no realistic input rounds.
EXACT = Context(prec=200)
_IDENTITY: Quaternion = (1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Frame:
    """The frame a run of surfaces shares: its origin (mm) and orientation in the unit frame, and the row that made it."""

    origin_mm: Vector = (0.0, 0.0, 0.0)
    quaternion: Quaternion = _IDENTITY
    source: IrBreak | None = None

    @property
    def is_unit(self) -> bool:
        return self.source is None

    def point(self, x: float, y: float, z: float | Decimal) -> Vector:
        """A point of this frame in the unit frame."""

        if self.is_unit:
            return (x, y, float(z))
        return add(self.origin_mm, rotate(self.quaternion, (x, y, float(z))))

    @property
    def axis(self) -> Vector:
        """This frame's +Z direction in the unit frame."""

        return rotate(self.quaternion, (0.0, 0.0, 1.0))

    def turned(self, local: Quaternion) -> Quaternion:
        return local if self.is_unit else normalize_quaternion(multiply(self.quaternion, local))

    def after(self, item: IrBreak, z: Decimal) -> Frame:
        """The frame a coordinate break at this frame's ``z`` makes, before the break's own spacing."""

        about_x, about_y, about_z = (axis_angle_quaternion(axis, float(angle)) for axis, angle in (
            ((1.0, 0.0, 0.0), item.tilt_x_deg), ((0.0, 1.0, 0.0), item.tilt_y_deg), ((0.0, 0.0, 1.0), item.tilt_z_deg)))
        decentre = (float(item.decenter_x_mm), float(item.decenter_y_mm), 0.0)
        if item.tilts_first:
            turn = multiply(multiply(about_z, about_y), about_x)
            decentre = rotate(turn, decentre)
        else:
            turn = multiply(multiply(about_x, about_y), about_z)
        return Frame(self.point(decentre[0], decentre[1], float(z) + decentre[2]), normalize_quaternion(multiply(self.quaternion, turn)), item)


@dataclass(frozen=True)
class Place:
    """A row's vertex: ``z_mm`` along the Z axis of ``frame``."""

    frame: Frame
    z_mm: Decimal

    @property
    def vertex_mm(self) -> Vector:
        return self.frame.point(0.0, 0.0, self.z_mm)


def places(rx: Prescription) -> tuple[list[Place], Place | None]:
    """The vertex of each real surface, and of the image surface (``None``: the last surface states no finite spacing)."""

    frame, z = Frame(), -rx.lead_mm

    def through(breaks: tuple[IrBreak, ...]) -> None:
        nonlocal frame, z
        for item in breaks:
            frame, z = frame.after(item, z), item.thickness_mm

    found = []
    for index, surface in enumerate(rx.surfaces):
        if index:
            z = EXACT.add(z, rx.surfaces[index - 1].thickness_mm)  # type: ignore[arg-type]
        through(surface.breaks_before)
        found.append(Place(frame, z))
    last = rx.surfaces[-1].thickness_mm
    if last is None:
        return found, None
    z = EXACT.add(z, last)
    through(rx.breaks_before_image)
    return found, Place(frame, z)


__all__ = ["EXACT", "Frame", "Place", "places"]
