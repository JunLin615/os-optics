"""Triangle meshes of polyhedral parts for the facet-tracing tests: convex solids from their corners and faces, oriented
outward by construction (each face is fanned from its first corner and turned so its normal points away from the solid's
centroid), and their analytic references."""

from __future__ import annotations

import math

import numpy as np

from os_optics import EngineConfiguration, ValidationRequest
from os_optics.contracts import (EngineeringComponentSnapshot, FacetApproximation, MeshFacetGroup, MeshSurface, ProjectSnapshot)
from os_optics.contracts.materials import ConstantIndexMaterial
from os_optics.contracts.optics import MirrorInteraction, RefractInteraction

EXACT = FacetApproximation(kind="FACETED_EXACT", source="polyhedral part")
GLASS = "GLASS15"
N_GLASS = 1.5


def glass(index: float = N_GLASS, material_id: str = GLASS, *, lossless: bool = False) -> ConstantIndexMaterial:
    """A constant-index glass; ``lossless`` states an absorption of 0 (without it the glass states no bulk loss and the
    power through it is withheld, BULK_LOSS_NOT_ESTABLISHED)."""
    loss = {"absorption_coefficient_per_mm": 0.0} if lossless else {}
    return ConstantIndexMaterial(material_id=material_id, refractive_index=index, valid_wavelength_nm=(400.0, 1100.0), **loss)


def convex_solid(vertices, faces) -> tuple[tuple[tuple[float, float, float], ...], tuple[tuple[int, int, int], ...], list[list[int]]]:
    """``(vertices, triangles, face_triangles)`` of a convex solid: every face (a loop of vertex indices, either sense) fanned
    into triangles, counter-clockwise seen from outside; ``face_triangles[f]``: the triangle indices of face ``f``."""
    pts = np.array(vertices, dtype=float)
    centroid = pts.mean(axis=0)
    triangles: list[tuple[int, int, int]] = []
    face_triangles: list[list[int]] = []
    for face in faces:
        loop = list(face)
        normal = np.cross(pts[loop[1]] - pts[loop[0]], pts[loop[2]] - pts[loop[0]])
        if float(np.dot(normal, pts[loop].mean(axis=0) - centroid)) < 0.0:
            loop.reverse()
        mine = []
        for k in range(1, len(loop) - 1):
            mine.append(len(triangles))
            triangles.append((loop[0], loop[k], loop[k + 1]))
        face_triangles.append(mine)
    return tuple(tuple(float(x) for x in v) for v in vertices), tuple(triangles), face_triangles


def extruded(polygon_xz, half_length_y: float):
    """A prism: the polygon (x, z) corners extruded along y over ``[-half_length_y, half_length_y]``; faces: the two caps, then
    one side face per polygon edge (edge ``i`` from corner ``i`` to ``i + 1``)."""
    n = len(polygon_xz)
    vertices = [(x, -half_length_y, z) for x, z in polygon_xz] + [(x, half_length_y, z) for x, z in polygon_xz]
    faces = [list(range(n)), list(range(n, 2 * n))] + [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    return convex_solid(vertices, faces)


def ring(sides: int, inner: float, outer: float, z0: float, z1: float, *, decimals: int | None = None):
    """``(vertices, triangles)`` of a ring (a round plate with a round bore along z, from ``z0`` to ``z1``): ``sides``
    corners on each circle, the first on +x (rounded to ``decimals`` when given); facets counter-clockwise seen from
    outside: the outer wall, the bore's wall (facing the axis) and the two annular faces."""

    def corner(r: float, k: int, z: float) -> tuple[float, float, float]:
        point = (r * math.cos(2 * math.pi * k / sides), r * math.sin(2 * math.pi * k / sides), z)
        return tuple(round(x, decimals) + 0.0 for x in point) if decimals is not None else point  # type: ignore[return-value]

    vertices = [corner(r, k, z) for r, z in ((outer, z0), (outer, z1), (inner, z0), (inner, z1)) for k in range(sides)]
    ob, ot, ib, it = ((lambda i, s=s: s * sides + i % sides) for s in range(4))
    triangles = []
    for i in range(sides):
        j = i + 1
        triangles += [(ob(i), ob(j), ot(j)), (ob(i), ot(j), ot(i)), (ib(i), it(j), ib(j)), (ib(i), it(i), it(j)),
                      (it(i), ot(i), ot(j)), (it(i), ot(j), it(j)), (ib(i), ob(j), ob(i)), (ib(i), ib(j), ob(j))]
    return tuple(vertices), tuple(triangles)


def solid(surface_id: str, vertices, triangles, *, medium: str = GLASS, groups=None, approximation=EXACT) -> MeshSurface:
    return MeshSurface(surface_id=surface_id, vertices_mm=vertices, triangles=triangles, approximation=approximation, closed=True,
                       medium_positive="air", medium_negative=medium, interaction=RefractInteraction(), facet_groups=groups)


def silvered(triangles) -> MeshFacetGroup:
    """Facets mirrored on the inside (light in the solid, the negative side, reflects)."""
    return MeshFacetGroup(triangles=tuple(triangles), interaction=MirrorInteraction(reflective_side="negative"))


def part(instance_id: str, *surfaces) -> EngineeringComponentSnapshot:
    return EngineeringComponentSnapshot(instance_id=instance_id, role="prism", surfaces=tuple(surfaces))


def request(*components, observations=(), materials=None) -> ValidationRequest:
    return ValidationRequest(project=ProjectSnapshot(name="facets", components=tuple(components), observations=tuple(observations),
                                                     materials=tuple(materials if materials is not None else (glass(),))),
                             configuration=EngineConfiguration(run_layout=False, run_control=False))


def unit(v) -> np.ndarray:
    a = np.array(v, dtype=float)
    return a / np.linalg.norm(a)


def snell(d, n, n1: float, n2: float) -> np.ndarray:
    """Vector Snell refraction of the unit direction ``d`` at a plane of unit normal ``n`` (either orientation)."""
    d, n = unit(d), unit(n)
    if np.dot(d, n) > 0:
        n = -n
    cos_i = -float(np.dot(d, n))
    eta = n1 / n2
    k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
    return eta * d + (eta * cos_i - math.sqrt(k)) * n


def fresnel_t(cos_i: float, n1: float, n2: float) -> tuple[float, float]:
    """Power transmittances (s, p) of a bare interface."""
    sin_t = n1 / n2 * math.sqrt(max(0.0, 1.0 - cos_i * cos_i))
    cos_t = math.sqrt(1.0 - sin_t * sin_t)
    rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)
    rp = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t)
    return 1.0 - rs * rs, 1.0 - rp * rp
