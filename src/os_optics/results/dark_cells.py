"""Which small squares of directions at a sensor point are certainly dark, judged by where their rays run in the lens.

A grid of rays shows light only where a sample passes, and a part of the light can be thinner than the grid. Here the centre and the
corners of each square are followed against the light without clipping. Every opening, critical angle and tangent contact gives a
quantity that is positive where it stops the ray and that changes smoothly from ray to ray. A square is dark when one of them stays
positive on all five rays by more than it can bend in between. A square whose rays land on both sides of an opening, or on a fold of
the map, stays open, however thin the light in it is. The bend is estimated from the same five rays, so this is not a strict proof."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..math.vectors import dot
from ..optics import apertures
from ..optics.surfaces import sag as sg
from ..optics.surfaces.diffractive import diffract, transverse
from ..optics.surfaces.interaction import refract
from ..scene.model import SurfaceG
from .sequential import Medium, SequentialTrain, _continue_to, _polynomial, _profile_table, _reach

Array = NDArray[np.float64]

#: The rays of a square in half sides from its centre: the centre, then the corners.
NODES = np.array([[0, 0], [-1, -1], [-1, 1], [1, -1], [1, 1]])
#: Between its five rays a quantity can fall below their least value by twice the bend they show and a quarter of their range.
_BEND = 2.0
_RANGE = 0.25


@dataclass(frozen=True)
class Limit:
    """What can stop a ray, one row per ray. It does where ``value`` plus the length of the vector ``across`` is positive."""

    value: Array
    across: Array | None = None


def spans(train: SequentialTrain) -> tuple[tuple[float, float], ...]:
    """The heights of each face over its clear aperture, along its own normal."""

    tol = train.cfg.aperture_edge_tol_mm
    return tuple((0.0, 0.0) if f.geometry == "plane" else _profile_table(s, _reach(f.aperture) + tol)[2]
                 for f, s in zip(train.faces, train._smooth, strict=True))


def beside(train: SequentialTrain, i: int, span: tuple[float, float], p: Array, d: Array) -> Limit:
    """Do rays pass beside the cylinder that holds the clear part of face ``i``? This also answers for a ray that has no contact with the
    face. Distances are scaled so that they stay below one far away."""

    face, radius = train._smooth[i], _reach(train.faces[i].aperture) + train.cfg.aperture_edge_tol_mm
    rel = p - face.origin
    start, height = np.column_stack((dot(rel, face.u_axis), dot(rel, face.v_axis))), dot(rel, face.normal)
    across, along = np.column_stack((dot(d, face.u_axis), dot(d, face.v_axis))), dot(d, face.normal)
    with np.errstate(all="ignore"):
        ends = np.sort(np.column_stack(((span[0] - height) / along, (span[1] - height) / along)), axis=1)
        slope = np.sum(across * across, axis=1)
        nearest = np.clip(-np.sum(start * across, axis=1) / slope, np.maximum(ends[:, 0], 0.0), ends[:, 1])
        place = start + nearest[:, None] * across
        scale = 1.0 / (np.hypot(place[:, 0], place[:, 1]) + radius)
        # A ray that leaves the face behind it continues one that meets the face's height ever farther away.
        away = ends[:, 1] < 0.0
        return Limit(np.where(away, 0.0, -radius * scale), np.where(away[:, None], across / np.sqrt(slope)[:, None], place * scale[:, None]))


def _touch(face: SurfaceG, p: Array, d: Array) -> tuple[Array, Array, Array, Array]:
    """For lines that miss a conic: how clearly they miss it, and the distance and local coordinates of the point nearest to contact."""

    rel = p - face.origin
    shift = -dot(rel, d)
    near = rel + shift[:, None] * d
    a0, b0, z0 = dot(near, face.u_axis), dot(near, face.v_axis), dot(near, face.normal)
    da, db, dz = dot(d, face.u_axis), dot(d, face.v_axis), dot(d, face.normal)
    c, k = face.curvature, 1.0 + face.conic
    square = c * (da * da + db * db + k * dz * dz)
    half = c * (a0 * da + b0 * db + k * z0 * dz) - dz
    rest = c * (a0 * a0 + b0 * b0 + k * z0 * z0) - 2.0 * z0
    t = -half / square
    return square * rest - half * half, shift + t, a0 + t * da, b0 + t * db


def limits(train: SequentialTrain, medium: Medium, heights: tuple[tuple[float, float], ...], p: Array, d: Array) -> list[Limit]:
    """Follow rays from the sensor through every face and list what can stop them.

    A ray beyond a critical angle goes on along the surface, and one that misses a face goes on from the point nearest to contact. The
    route is therefore continuous where light ends, and the quantities behind that edge can be compared from ray to ray."""

    found, alive, tol = [], np.ones(len(p), dtype=bool), train.cfg.aperture_edge_tol_mm
    with np.errstate(all="ignore"):  # a route that ends goes on as NaN, and a NaN never shows darkness
        for i in range(len(train.faces) - 1, -1, -1):
            face, opening = train._smooth[i], train.faces[i].aperture
            speed = -dot(d, train.axis)
            t, a, b, ok = _continue_to(face, p, d)
            if train.faces[i].geometry != "plane":  # else its opening tells the same
                found.append(beside(train, i, heights[i], p, d))
            if face.curvature != 0.0 and not _polynomial(face):  # further terms can keep a contact that the bare conic lacks
                missed, *contact = _touch(face, p, d)
                found.append(Limit(np.where(alive, missed, np.nan)))
                t, a, b = (np.where(missed > 0.0, x, y) for x, y in zip(contact, (t, a, b), strict=True))
                ok = ok | (missed > 0.0)
            alive &= ok
            t, a, b = (np.where(alive, x, np.nan) for x in (t, a, b))
            # The place on the plane times the ray's speed along the axis stays finite and smooth where the ray turns parallel to it.
            found.append(Limit(-(apertures.reach(opening) + tol) * speed,
                               np.column_stack((a - opening.offset_u, b - opening.offset_v)) * speed[:, None]))
            alive &= speed > 0.0
            p = p + t[:, None] * d
            if face.interaction.kind == "aperture_stop":
                continue
            normal = sg.local_normals(face, a, b)
            if face.interaction.diffractive is not None:
                d, _, propagates = diffract(face.interaction.diffractive, medium.wavelength_nm, transverse(face, p), d, normal,
                                            medium.indices[i + 1], train.cfg.zero_vector_tol)
                alive &= propagates
            res = refract(d, normal, medium.indices[i + 1], medium.indices[i], train.cfg.zero_vector_tol)
            found.append(Limit(np.where(alive, -res.critical_margin, np.nan)))
            along = d + res.cos_i[:, None] * res.n_oriented
            along = along / np.sqrt(np.sum(along * along, axis=1))[:, None]
            d = np.where(alive[:, None], np.where(res.tir[:, None], along, res.d_out), np.nan)
            found.append(Limit(dot(d, train.axis)))
    return found


def dark(limits_: list[Limit], at: NDArray[np.intp]) -> NDArray[np.bool_]:
    """Which squares lose all their light. ``at[square, node]`` are the rows of their rays, in the order of ``NODES``."""

    out = np.zeros(len(at), dtype=bool)
    with np.errstate(all="ignore"):
        for limit in limits_:
            g = limit.value[at]
            if limit.across is not None:  # the part along one direction is at most the length
                x = limit.across[at]
                n = x.mean(axis=1)
                g = g + np.sum(x * (n / np.sqrt(np.sum(n * n, axis=1))[:, None])[:, None, :], axis=2)
            bend = np.abs(g[:, 0] - g[:, 1:].mean(axis=1)) + np.abs(g[:, 1] - g[:, 2] - g[:, 3] + g[:, 4])
            out |= g.min(axis=1) > _BEND * bend + _RANGE * np.ptp(g, axis=1)
    return out
