"""Which media an element encloses: whether light in a medium is inside the element or in the space around it.

A source or an observation plane may lie in a medium that is not air. That medium is the element's own body (an emitter in a
cover glass, a detector in immersion oil) or the space around the element (every surface of a scene in water has water on its
outer sides). Light that leaves the first past a face's support meets the element's edge, light in the second goes on beside it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from ..math.vectors import Array, dot
from .model import SurfaceG

#: How far (mm) another surface's vertex may lie on the wrong side of a surface and still count as on it.
VERTEX_TOLERANCE_MM = 1e-9


def vertex_of(surf: SurfaceG) -> Array:
    """A face's point on its own axis: a plane's point, a sag surface's vertex, a sphere's cap vertex."""

    return surf.center + surf.radius * surf.cap_axis if surf.geometry == "sphere" else surf.origin


def _bounding(surfaces: Iterable[SurfaceG], medium: str) -> list[tuple[Array, Array]]:
    """``(vertex, normal toward the medium)`` of each surface that has ``medium`` on exactly one side."""

    faces = []
    for surface in surfaces:
        if (surface.medium_pos == medium) == (surface.medium_neg == medium):
            continue
        normal = surface.cap_axis if surface.geometry == "sphere" else surface.normal
        faces.append((vertex_of(surface), normal if surface.medium_pos == medium else -normal))
    return faces


def _inside(faces: list[tuple[Array, Array]], point: Array) -> bool:
    return all(float(dot(point - vertex, inward)) >= -VERTEX_TOLERANCE_MM for vertex, inward in faces)


def encloses(surfaces: Iterable[SurfaceG], medium: str) -> bool:
    """Whether the ``surfaces`` of one element hold ``medium`` between them: two or more have it on exactly one side, and the
    vertex of each lies on that side of every other. A single surface, or the outer sides of a lens, do not enclose it. A body
    whose faces do not all see each other is not recognized (``False``)."""

    faces = _bounding(surfaces, medium)
    return len(faces) >= 2 and all(_inside(faces[:k] + faces[k + 1:], vertex) for k, (vertex, _) in enumerate(faces))


def element_around(elements: Mapping[str, Iterable[SurfaceG]], medium: str, point: Array) -> str | None:
    """The owner id of the element that encloses ``medium`` with ``point`` between its surfaces (at their vertices), or the only
    one that encloses the medium; ``None`` when no single element does."""

    around = [owner for owner, surfaces in elements.items() if encloses(surfaces, medium)]
    if len(around) > 1:
        around = [owner for owner in around if _inside(_bounding(elements[owner], medium), point)]
    return around[0] if len(around) == 1 else None
