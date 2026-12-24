"""Rows of a file whose surfaces carry their own decentres and tilts, as surfaces with coordinate breaks.

``.zmx`` moves the frame with rows of their own. ``.seq`` and ``.len`` write the decentre and tilt on the surface, with a rule
for the frame of the rows after it: keep the surface's frame, return to an earlier one, or turn along with the reflected axis.
``RowFrames`` takes the rows in file order and writes the same thing as breaks before the next row (``ir.IrBreak``). A return is
the opposite move, step by step.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal

from .errors import SourceLocation
from .ir import IrBreak, IrSurface

_NONE = (Decimal(0), Decimal(0), Decimal(0))


def _sum(before: Decimal | None, more: Decimal) -> Decimal:
    return before + more if before else more  # (a spacing nothing is added to stays as the file wrote it)


def _opposite(values: tuple[Decimal, Decimal, Decimal]) -> tuple[Decimal, Decimal, Decimal]:
    x, y, z = values
    return -x, -y, -z


@dataclass(frozen=True)
class Move:
    """A decentre (mm) and right-handed tilts (degrees) about X, Y and Z, in the two orders of ``ir.IrBreak``."""

    label: str
    location: SourceLocation
    decenter_mm: tuple[Decimal, Decimal, Decimal] = _NONE
    tilt_deg: tuple[Decimal, Decimal, Decimal] = _NONE
    tilts_first: bool = False

    @property
    def opposite(self) -> Move:
        return replace(self, decenter_mm=_opposite(self.decenter_mm), tilt_deg=_opposite(self.tilt_deg), tilts_first=not self.tilts_first)

    @property
    def tilts_only(self) -> Move:
        return replace(self, decenter_mm=_NONE)


class RowFrames:
    """Collects the rows: ``move`` and ``advance`` shift the frame, ``place`` puts a surface at its origin."""

    def __init__(self) -> None:
        self.surfaces: list[IrSurface] = []
        self.breaks: list[IrBreak] = []  # since the last surface
        self.lead_mm = Decimal(0)  # along Z before the first surface or break: a part of the object distance
        self._steps: list[Move | Decimal] = []

    @property
    def here(self) -> int:
        """A mark for ``back_to``."""

        return len(self._steps)

    def place(self, surface: IrSurface) -> None:
        """A surface at the present frame's origin. ``advance`` gives the spacing after it."""

        self.surfaces.append(replace(surface, thickness_mm=Decimal(0), breaks_before=tuple(self.breaks)))
        self.breaks = []

    def advance(self, spacing_mm: Decimal) -> None:
        if not spacing_mm:
            return
        self._steps.append(spacing_mm)
        if self.breaks:
            self.breaks[-1] = replace(self.breaks[-1], thickness_mm=_sum(self.breaks[-1].thickness_mm, spacing_mm))
        elif self.surfaces:
            last = self.surfaces[-1]
            self.surfaces[-1] = replace(last, thickness_mm=_sum(last.thickness_mm, spacing_mm))
        else:
            self.lead_mm = _sum(self.lead_mm, spacing_mm)

    def move(self, move: Move) -> None:
        x, y, z = move.decenter_mm
        turned = x or y or any(move.tilt_deg)
        if not move.tilts_first:
            self.advance(z)
        if turned:
            flat = replace(move, decenter_mm=(x, y, Decimal(0)))
            self._steps.append(flat)
            self.breaks.append(IrBreak(move.label, move.location, x, y, *move.tilt_deg, tilts_first=move.tilts_first))
        if move.tilts_first:
            self.advance(z)

    def back_to(self, mark: int) -> None:
        """Return to the frame a mark was taken in, by undoing the steps since."""

        for step in reversed(self._steps[mark:]):
            if isinstance(step, Move):
                self.move(step.opposite)
            else:
                self.advance(-step)


__all__ = ["Move", "RowFrames"]
