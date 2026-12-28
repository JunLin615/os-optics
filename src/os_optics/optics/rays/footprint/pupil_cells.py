"""Pupil rings and boundary cells used to bound geometric power through an opening."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ....config import NumericalConfig
from ....math.exact_linalg import Array
from ....math.vectors import correctly_rounded_sum, dot, matmul
from ....scene.model import ApertureG, SurfaceG
from ... import apertures
from ...surfaces import Hits
from ..packet import _Packet, _Passed
from ..pupil import point_pupil, pupil_offsets
from ..records import TRANSFER_AXICON, TRANSFER_FACETS, TRANSFER_LOST, TRANSFER_NOT_SAMPLED, TRANSFER_PROMOTED

# States of a pupil sample's cell at a cut (``pupil_cells.cell_grid``): retired earlier, passing, cut; no neighbour there.
_GONE, _PASSED, _TAKEN, _NONE = 0, 1, 2, 3

#: The bounded openings a packet keeps (``_Packet.openings``, the most recent ones): the light beyond their edges left it.
OPENINGS_KEPT = 4

#: The power of the extrapolation of the samples' affine map from their farthest sample to an opening's edge
#: (``pupil_cells.edge_held``): its residual there is taken to grow at most as the cube of the distance (third-order aberration).
EDGE_MAP_GROWTH = 3

#: An affine fit of pupil samples whose position covariance has ``det <= this x the product of its diagonal`` (samples near a
#: line) is not formed (``_affine_map``).
AFFINE_FIT_MIN_SPREAD = 1e-12


def _affine_map(x: Array, y: Array, u: Array, v: Array
                ) -> tuple[tuple[float, float, float, float], tuple[float, float], float, tuple[float, float], float] | None:
    """The least-squares affine map ``(x, y) -> (u, v)`` of the points (``M`` row-major, ``b``), its largest residual, the
    centroid of ``(x, y)`` and their farthest distance from it; ``None`` when the points lie on a line. Ordered sums only
    (``correctly_rounded_sum``): the same bits in every runtime."""
    n = float(x.size)
    mx, my = correctly_rounded_sum(x.tolist()) / n, correctly_rounded_sum(y.tolist()) / n
    mu, mv = correctly_rounded_sum(u.tolist()) / n, correctly_rounded_sum(v.tolist()) / n
    dx, dy, du, dv = x - mx, y - my, u - mu, v - mv
    sxx, syy, sxy = (correctly_rounded_sum((a * b).tolist()) for a, b in ((dx, dx), (dy, dy), (dx, dy)))
    sxu, syu, sxv, syv = (correctly_rounded_sum((a * b).tolist()) for a, b in ((dx, du), (dy, du), (dx, dv), (dy, dv)))
    det = sxx * syy - sxy * sxy
    if not det > AFFINE_FIT_MIN_SPREAD * (sxx * syy):
        return None
    m00, m01 = (syy * sxu - sxy * syu) / det, (sxx * syu - sxy * sxu) / det
    m10, m11 = (syy * sxv - sxy * syv) / det, (sxx * syv - sxy * sxv) / det
    ru, rv = du - (m00 * dx + m01 * dy), dv - (m10 * dx + m11 * dy)
    residual = float(np.sqrt(np.max(ru * ru + rv * rv)))
    far = float(np.sqrt(np.max(dx * dx + dy * dy)))
    return (m00, m01, m10, m11), (mu - (m00 * mx + m01 * my), mv - (m10 * mx + m11 * my)), residual, (mx, my), far


def _neighbours(grid: NDArray[Any], none: int) -> list[NDArray[Any]]:
    """For each cell of a pupil sampling's ring layout (``grid``: rings x points per ring, ``pupil.py``), its six neighbours'
    entries: the two beside it on its ring and the two nearest on the rings inside and outside it (ring ``k``'s point ``m``
    lies between the points ``m - 1`` and ``m`` of ring ``k + 1`` when ``k`` is even, ``m`` and ``m + 1`` when it is odd);
    ``none`` inside the innermost and outside the outermost ring."""
    rings = grid.shape[0]
    out = [np.roll(grid, 1, axis=1), np.roll(grid, -1, axis=1), *(np.full_like(grid, none) for _ in range(4))]
    for k in range(rings - 1):
        step = -1 if k % 2 == 0 else 1
        out[2][k], out[3][k] = grid[k + 1], np.roll(grid[k + 1], -step)
        out[4][k + 1], out[5][k + 1] = grid[k], np.roll(grid[k], step)
    return out


def add_sampling(pk: _Packet, added: float) -> None:
    """Compound the packet's relative sampling resolution with a step's ``added`` (``r + r' + r r'``)."""
    before = 0.0 if pk.sampling is None else pk.sampling
    pk.sampling = before + added + before * added


def cell_grid(pk: _Packet, live: NDArray[np.bool_], cut: NDArray[np.bool_]) -> tuple[NDArray[np.int8], list[NDArray[np.int8]]]:
    """The source's ring layout of pupil samples (``pupil.py``: ``rings x per_ring``): each cell's state (``_GONE``: not
    among ``live``; ``_PASSED``; ``_TAKEN``: among ``cut``) and the states of its six neighbours: the two beside it on
    its ring and the two nearest on the rings inside and outside it (ring ``k``'s point ``m`` lies between the points
    ``m - 1`` and ``m`` of ring ``k + 1`` when ``k`` is even, ``m`` and ``m + 1`` when it is odd; ``_NONE`` inside the
    innermost and outside the outermost ring)."""
    rings, per_ring = pk.src.ring_count, pk.src.points_per_ring
    rows = np.flatnonzero(live)
    samples = rows - 1 if pk.launch_rows is None else pk.launch_rows[rows - 1]
    state = np.full(rings * per_ring, _GONE, dtype=np.int8)
    state[samples] = np.where(cut[rows], _TAKEN, _PASSED)
    grid = state.reshape(rings, per_ring)
    return grid, _neighbours(grid, _NONE)


def boundary_cells(pk: _Packet, live: NDArray[np.bool_], cut: NDArray[np.bool_], *,
                    outer: bool = True) -> NDArray[np.bool_]:
    """The cells (``cell_grid``) of the live pupil samples ``live`` that may straddle the cut of a clear aperture
    (``cut``), in samples' shares: one of whose live neighbours met the other fate there (passed / cut), and (``outer``)
    a passing sample of the outermost ring (its cell reaches out to the Gaussian's tail, which a finite aperture cuts):
    up to its whole share may be on the other side. Samples retired earlier do not count as neighbours: the live
    samples share the power that reaches the aperture equally."""
    grid, others = cell_grid(pk, live, cut)
    straddles = np.zeros(grid.shape, dtype=bool)
    for other in others:
        straddles |= (other != _GONE) & (other != _NONE) & (other != grid)
    if outer:
        straddles[-1] |= grid[-1] == _PASSED
    return straddles & (grid != _GONE)


def sampling_boundary(pk: _Packet, live: NDArray[np.bool_], cut: NDArray[np.bool_]) -> int:
    """How many live pupil samples ``live`` may have a cell that straddles the cut of a clear aperture (``cut``):
    ``boundary_cells`` counted."""
    return int(boundary_cells(pk, live, cut).sum())


def mark_edge_cells(pk: _Packet, cells: NDArray[np.bool_]) -> None:
    """Record the frontier cells an edge may have cut (``_Packet.edge_cells``)."""
    if bool(cells.any()):
        pk.edge_cells = cells.ravel().copy() if pk.edge_cells is None else pk.edge_cells | cells.ravel()


def frontier_cells(cfg: NumericalConfig, pk: _Packet, passing: NDArray[np.bool_], h: Hits, region: ApertureG) -> NDArray[np.bool_]:
    """The cells (``cell_grid``) of the passing live pupil samples ``passing`` at the frontier of the live samples --
    on the outermost ring (the cell reaches out to the Gaussian's tail), or beside a sample retired earlier or cut here
    (it reaches out to that cut's edge) -- that the edge of the region ``region`` may cut although the sample lies inside
    it: the region holds no disc about the sample as wide as the sample's spacing to its nearest passing neighbour at
    the surface (a cell's size; ``apertures.room``). An edge farther out is taken to cut nothing of the cell. A cell an edge may already have
    cut (``_Packet.edge_cells``) is not counted again: its share can be lost once. None where the region holds the image
    of an opening the beam passed earlier (``edge_held``): all light that passed that opening is inside the region."""
    grid, others = cell_grid(pk, passing, np.zeros_like(passing))
    frontier = np.zeros(grid.shape, dtype=bool)
    for other in others:
        frontier |= other == _GONE
    frontier[-1] = True
    frontier &= grid == _PASSED
    if pk.edge_cells is not None:
        frontier &= ~pk.edge_cells.reshape(grid.shape)
    if not bool(frontier.any()):
        return frontier
    if edge_held(cfg, pk, passing, h, region):
        return np.zeros(grid.shape, dtype=bool)
    rings, per_ring = grid.shape
    rows = np.flatnonzero(passing)
    samples = rows - 1 if pk.launch_rows is None else pk.launch_rows[rows - 1]
    row_of = np.full(rings * per_ring, -1, dtype=np.intp)
    row_of[samples] = rows
    cells = row_of.reshape(rings, per_ring)
    near = _neighbours(cells, -1)
    out = np.zeros(grid.shape, dtype=bool)
    for k, m in zip(*np.nonzero(frontier)):
        row = int(cells[k, m])
        u, v = float(h.u[row]), float(h.v[row])
        spacing = math.inf
        for nb in near:
            other = int(nb[k, m])
            if other >= 0 and other != row:
                du, dv = float(h.u[other]) - u, float(h.v[other]) - v
                spacing = min(spacing, math.sqrt(du * du + dv * dv))
        out[k, m] = apertures.room(region, u, v) < spacing
    return out


def note_opening(bounding: bool, pk: _Packet, surface_id: str, region: ApertureG, h: Hits) -> None:
    """Keep the bounded opening ``region`` the packet's chief ray passed here, with where its live pupil samples cross it
    (``_Packet.openings``)."""
    if bounding or not pk.pupil_total:
        return
    rows = np.flatnonzero(pk.alive & pk.pupil_mask())
    if rows.size == 0:
        return
    samples = rows - 1 if pk.launch_rows is None else pk.launch_rows[rows - 1]
    uv = np.full((pk.src.ring_count * pk.src.points_per_ring, 2), np.nan)
    uv[samples, 0], uv[samples, 1] = h.u[rows], h.v[rows]
    pk.openings = (*pk.openings[-(OPENINGS_KEPT - 1):], _Passed(surface_id, region, uv))


def edge_held(cfg: NumericalConfig, pk: _Packet, passing: NDArray[np.bool_], h: Hits, region: ApertureG) -> bool:
    """Does the region ``region`` hold all light that passed an opening the beam passed earlier (``_Packet.openings``,
    the most recent first)? The live samples ``passing`` map that opening's ``(u, v)`` to this surface's: their
    least-squares affine map ``p -> M p + b`` (``_affine_map``), with its largest residual over them grown to the
    opening's edge as the cube of the ratio of the edge's distance to the farthest sample's from their centroid
    (``EDGE_MAP_GROWTH``: the map's departure from affine is taken to grow no faster than third-order aberration). The
    region must hold the image of the opening grown by that margin, within ``aperture_edge_tol_mm``
    (``apertures.holds_affine_image``): then no light that passed the opening reaches the region's edge -- the same
    opening met again, or one that contains it, in a frame where the beam keeps its size or shrinks. At least three
    samples that crossed the opening, not on a line, are needed."""
    rows = np.flatnonzero(passing)
    if rows.size < 3 or not pk.openings:
        return False
    samples = rows - 1 if pk.launch_rows is None else pk.launch_rows[rows - 1]
    for opening in reversed(pk.openings):
        before = opening.uv[samples]
        known = np.isfinite(before[:, 0])
        if int(known.sum()) < 3:
            continue
        fit = _affine_map(before[known, 0], before[known, 1], h.u[rows][known], h.v[rows][known])
        if fit is None:
            continue
        matrix, offset, residual, centroid, far = fit
        reach = apertures.farthest(opening.aperture, opening.aperture.offset_u - centroid[0],
                                   opening.aperture.offset_v - centroid[1])
        margin = residual * max(1.0, reach / far) ** EDGE_MAP_GROWTH if far > 0.0 else math.inf
        if apertures.holds_affine_image(region, opening.aperture, matrix, offset, margin, cfg.aperture_edge_tol_mm):
            return True
    return False


def first_order(cfg: NumericalConfig, axicon_ids: frozenset[str], tessellated_ids: frozenset[str], pk: _Packet, surf: SurfaceG, h: Hits, *, promoted: bool = False) -> tuple[Array | None, str | None]:
    """Central-difference ray-transfer matrix ``d(u, v, l_u, l_v) / d(x0, y0, a0, b0)`` from the source plane to this
    plane (``l``: direction cosines on the plane's u / v axes), from the packet's differential rays.

    Behind a promoted reference ray (``ApertureClipping.promote_reference``) the differential rays were relaunched about it, and the
    matrix composes their transfer from the promotion with the chief ray's up to it (``_Packet.transfer_base``): it
    is about two different rays, an approximation within the aberration between them. It is used only where
    ``promoted`` is asked for (the samples' diffraction spread, ``PupilCells.sample_picture``); an arrival reports none
    (``TRANSFER_PROMOTED``)."""
    if pk.reference_promoted and not promoted:
        return None, TRANSFER_PROMOTED
    if pk.differential == 0:
        return None, TRANSFER_NOT_SAMPLED
    if axicon_ids and any(step.rsplit(":", 1)[0] in axicon_ids for step in pk.lineage):
        return None, TRANSFER_AXICON
    if tessellated_ids and any(step.rsplit(":", 1)[0] in tessellated_ids for step in pk.lineage):
        return None, TRANSFER_FACETS
    first = pk.o.shape[0] - pk.differential
    rays = np.arange(first, first + pk.differential)
    if not bool(pk.alive[rays].all()) or not bool(np.isfinite(h.t[rays]).all()):
        return None, TRANSFER_LOST
    state = np.column_stack([h.u[rays], h.v[rays], dot(pk.d[rays], surf.u_axis), dot(pk.d[rays], surf.v_axis)])  # (8, 4)
    if pk.transfer_base is not None:
        matrix = matmul(np.column_stack([state[2 * j] - state[2 * j + 1] for j in range(4)]), pk.transfer_base)
    else:
        steps = (cfg.first_order_position_step_mm, cfg.first_order_position_step_mm,
                 cfg.first_order_angle_step_rad, cfg.first_order_angle_step_rad)
        matrix = np.column_stack([(state[2 * j] - state[2 * j + 1]) / (2.0 * steps[j]) for j in range(4)])
    # report each block at its resolution: the finite-difference roundoff stays far below it, so every runtime agrees

    unitless, b_res, c_res = cfg.first_order_unitless_resolution, cfg.first_order_b_resolution_mm, cfg.first_order_c_resolution_per_mm
    resolution = np.array([[unitless, unitless, b_res, b_res], [unitless, unitless, b_res, b_res],
                           [c_res, c_res, unitless, unitless], [c_res, c_res, unitless, unitless]])
    return np.round(matrix / resolution) * resolution, None


@dataclass(eq=False)
class PupilCells:
    """Pupil rings and boundary cells used to bound geometric power through an opening."""

    cfg: NumericalConfig
    axicon_ids: frozenset[str]
    tessellated_ids: frozenset[str]
    unit_offsets: dict[tuple[int, int], Array] = field(default_factory=dict)

    def pupil_launch(self, pk: _Packet, rays: NDArray[np.intp]) -> Array:
        """Launch offsets (units of the source radii) of the packet's pupil rays ``rays``."""
        unit = getattr(pk.src, "pupil_layout", None)  # an emitter's packet (sampled.py) has none
        if unit is None and getattr(pk.src, "point_pupil_sine", None) is not None:
            unit = point_pupil(pk.src.ring_count, pk.src.points_per_ring)
        if unit is None:
            layout = (pk.src.ring_count, pk.src.points_per_ring)
            if layout not in self.unit_offsets:
                self.unit_offsets[layout] = pupil_offsets(1.0, 1.0, *layout)
            unit = self.unit_offsets[layout]
        if not rays.size:
            return np.zeros((0, 2))
        samples = rays - 1 if pk.launch_rows is None else pk.launch_rows[rays - 1]
        return unit[samples]

    def sample_picture(self, pk: _Packet, surf: SurfaceG, h: Hits, live: NDArray[np.bool_]) -> tuple[float | None, float, float]:
        """How the live pupil samples ``live`` picture the beam at the surface: the diffraction spread they do not follow
        (``None``: not known), and their rms and farthest radius about the chief ray (mm, in the surface's ``(u, v)``).

        The pupil rays leave the source as the energy-flow tangents of its Gaussian beam (``_root_packet``: offsets at the
        beam's radius, slopes of its wavefront), so through a paraxial system of ray-transfer matrix ``[[A, B], [C, D]]``
        from the source plane they land at ``(A + B / R) x0`` while the beam's radius is ``|A + B / q| w``: the rays'
        picture and ``B theta`` added in quadrature (``theta = lambda M^2 / (pi n w)``, ``_Packet.launch_spread``). ``B`` is
        the differential rays' (``first_order``); the spread is the largest semi-axis of the image of the launch angles'
        ellipse, ``B diag(theta_x, theta_y)``. A beam truncated on its way spreads at least as fast as that Gaussian."""
        rows = np.flatnonzero(live)
        du, dv = h.u[rows] - h.u[0], h.v[rows] - h.v[0]
        r2 = du * du + dv * dv
        rms = math.sqrt(correctly_rounded_sum(float(x) for x in r2) / rows.size)
        far = math.sqrt(float(r2.max()))
        if pk.launch_spread is None:
            return None, rms, far
        matrix, _why = first_order(self.cfg, self.axicon_ids, self.tessellated_ids, pk, surf, h, promoted=True)
        if matrix is None:
            return None, rms, far
        tx, ty = pk.launch_spread
        p, q, r, t = float(matrix[0, 2]) * tx, float(matrix[0, 3]) * ty, float(matrix[1, 2]) * tx, float(matrix[1, 3]) * ty
        trace = p * p + q * q + r * r + t * t
        det = p * t - q * r
        return math.sqrt(0.5 * (trace + math.sqrt(max(trace * trace - 4.0 * det * det, 0.0)))), rms, far
