"""Maxwell's boundary conditions at a bare plane face with a uniaxial crystal on either side: the power-normalized amplitudes
of the up to two transmitted and two reflected plane waves one incident plane wave feeds, for any direction of the optic axes
(``optics/polarization/uniaxial.py`` gives each wave's wave vector, ray and field axis, and the units).

With ``H = K x E`` (``Z0 H`` of a plane wave, non-magnetic media, fields ``exp[i(k.r - wt)]``) the two tangential components of
``E`` and of ``H`` are continuous across the face:

    E_in + sum_r a_r E_r = sum_t a_t E_t,    H_in + sum_r a_r H_r = sum_t a_t H_t    (both tangential components)

four equations for the four amplitudes: two transmitted waves of the medium beyond the face, two reflected waves of the medium
before it (the ordinary and the extraordinary wave of a crystal; the ``s`` and ``p`` waves of an isotropic medium or of light
along a crystal's optic axis). A wave without a real normal component is evanescent and is solved with its complex wave
vector, decaying away from the face (``K_n = +i|K_n|`` beyond it); it carries no power but shapes the others. Its field is
``c x K`` (ordinary) or ``n_o^2 c - K (K . c)`` (extraordinary, from ``K (K . E) - K^2 E + eps E = 0``).

A plane wave of field ``a f`` (``f`` a real unit vector) carries the power ``|a|^2 |K . N - (f . N)(f . K)|`` through the
face (the normal part of ``Re(E x conj(H))``). The amplitudes are returned times the square root of that weight over the
incident wave's, so their squared sizes are shares of the incident power; for lossless media the shares of the propagating
waves add to one, which the caller checks (``Solved.balance``).

Every operation is ``+ - * /`` and ``sqrt`` with separately rounded complex products (``math/exact_linalg.py``): the same bits in
every runtime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ...math.exact_linalg import abs2, cmul
from ...math.exact_trig import cos_sin
from ...math.vectors import cross, dot
from .uniaxial import AXIAL, EXTRAORDINARY, ORDINARY, Crystal, Waves, axial, axial_wave, outgoing

Array = NDArray[np.float64]
CArray = NDArray[np.complex128]

#: A share of the incident power at or below this (an amplitude of 1e-12 of the incident one) is taken as the rounding of the wave
#: vectors, of the optic axes and of the solve, not light: it is set to zero, so a wave that symmetry leaves dark stays dark.
ROUNDING_SHARE = 1e-24

#: Round-trip phases of a thin layer at which ``layer_range`` reads its interference: steps of 1 degree, and beside each resonance
#: of the layer steps of 5 % of the distance from it, from 0.1 rad down to 3e-7 rad (an extreme to about 2e-3 of itself, however
#: sharp the fringe).
LAYER_PHASES = 360
RESONANCE_OFFSETS = np.cumprod(np.concatenate([[0.1], np.full(249, 0.95)]))


@dataclass(frozen=True)
class Side:
    """The two waves leaving the face on one side: wave vectors ``k``, unit-scale fields ``e`` (rows x 2 waves x 3, complex) and
    power weights through the face (0: evanescent)."""

    k: CArray
    e: CArray
    weight: Array


@dataclass(frozen=True)
class Solved:
    """The power-normalized amplitudes (rows x 2) of the transmitted and the reflected waves, in the order of their ``Side``, and
    ``balance``: their shares' sum less one (0: the face conserves the incident power)."""

    transmitted: CArray
    reflected: CArray
    balance: Array


def _ccross(a: CArray, b: CArray) -> CArray:
    """``a x b`` of complex rows (last axis 3), each product separately rounded."""

    ax, ay, az, bx, by, bz = a[..., 0], a[..., 1], a[..., 2], b[..., 0], b[..., 1], b[..., 2]
    return np.stack([cmul(ay, bz) - cmul(az, by), cmul(az, bx) - cmul(ax, bz), cmul(ax, by) - cmul(ay, bx)], axis=-1)


def _along(v: CArray, axis: Array) -> CArray:
    """``v . axis`` (complex rows, real axis)."""

    return v[..., 0] * axis[..., 0] + v[..., 1] * axis[..., 1] + v[..., 2] * axis[..., 2]


def wave_weight(k: Array, field: Array, normal: Array) -> Array:
    """The power through the face (its size) of a propagating plane wave of real unit field ``field`` and wave vector ``k``."""

    return np.abs(dot(k, normal) - dot(field, normal) * dot(field, k))


def _evanescent(kt: Array, normal: Array, s: Array, crystal: Crystal | None, n_iso: float, mode: str | None,
                forward: bool) -> tuple[CArray, list[CArray]]:
    """The wave vector (rows, complex) of the evanescent wave of tangential wave vector ``kt`` and its field(s), scaled to unit
    size: rows that propagate hold finite values the caller does not use."""

    sign = 1.0 if forward else -1.0
    kt2 = dot(kt, kt)
    if mode == EXTRAORDINARY:
        assert crystal is not None
        diff = crystal.a - crystal.b
        a_c, b_c = dot(kt, crystal.axis), dot(normal, crystal.axis)
        qa = diff * b_c * b_c + crystal.b
        qb = 2.0 * diff * a_c * b_c
        disc = qb * qb - 4.0 * qa * (diff * a_c * a_c + crystal.b * kt2 - 1.0)
        real, imag = -qb / (2.0 * qa), np.sqrt(np.where(disc < 0.0, -disc, 0.0)) / (2.0 * qa)
    else:
        q2 = n_iso * n_iso - kt2
        real, imag = np.zeros_like(kt2), np.sqrt(np.where(q2 < 0.0, -q2, 0.0))
    k = np.empty(kt.shape, dtype=np.complex128)
    k.real = kt + real[:, None] * normal
    k.imag = (sign * imag)[:, None] * normal
    if mode in (ORDINARY, EXTRAORDINARY):
        assert crystal is not None
        axis = np.broadcast_to(crystal.axis, kt.shape).astype(np.complex128)
        fields = [_ccross(axis, k) if mode == ORDINARY
                  else (n_iso * n_iso) * axis - cmul(k, _along(k, crystal.axis)[:, None])]
    else:
        fields = [s.astype(np.complex128), _ccross(k, s.astype(np.complex128))]
    out = []
    for field in fields:
        parts = abs2(field)
        size = np.sqrt(parts[:, 0] + parts[:, 1] + parts[:, 2])
        out.append(field / np.where(size > 0.0, size, 1.0)[:, None])
    return k, out


def leaving(kt: Array, normal: Array, s: Array, crystal: Crystal | None, n_iso: float | None, forward: bool, zero_tol: float) -> list[Waves]:
    """The waves leaving a face on one side (``uniaxial.outgoing``): the one wave of an isotropic medium of index ``n_iso`` or of
    light along the crystal's optic axis, else the ordinary and the extraordinary wave of ``crystal``."""

    if crystal is None:
        return [outgoing(kt, normal, None, n_iso, None, forward, s, zero_tol)]
    ordinary = outgoing(kt, normal, crystal, None, ORDINARY, forward, s, zero_tol)
    if axial(crystal, ordinary):
        return [axial_wave(kt, normal, crystal, forward, s, zero_tol)]
    return [ordinary, outgoing(kt, normal, crystal, None, EXTRAORDINARY, forward, s, zero_tol)]


def side(waves: list[Waves], kt: Array, normal: Array, s: Array, crystal: Crystal | None, n_iso: float | None, forward: bool) -> Side:
    """The two waves leaving on one side: ``waves`` the ordinary and extraordinary wave of ``crystal``, or the one wave of an
    isotropic medium of index ``n_iso`` or of light along the axis (its two transverse fields ``e1`` and ``e2``)."""

    index = float(n_iso) if crystal is None else crystal.n_o  # type: ignore[arg-type]
    k_all, e_all, w_all = [], [], []
    for wave in waves:
        k_ev, e_ev = _evanescent(kt, normal, s, crystal, index, None if wave.mode == AXIAL else wave.mode, forward)
        axes = [wave.field_axis()] if wave.mode in (ORDINARY, EXTRAORDINARY) else [wave.e1, wave.e2]
        k = np.where(wave.ok[:, None], wave.K.astype(np.complex128), k_ev)
        for axis, field in zip(axes, e_ev):
            k_all.append(k)
            e_all.append(np.where(wave.ok[:, None], axis.astype(np.complex128), field))
            w_all.append(np.where(wave.ok, wave_weight(wave.K, axis, normal), 0.0))
    return Side(np.stack(k_all, axis=1), np.stack(e_all, axis=1), np.stack(w_all, axis=1))


def _solve4(m: CArray, b: CArray) -> CArray:
    """``m^-1 b`` per row (``m`` rows x 4 x 4, ``b`` rows x 4): Gaussian elimination with partial pivoting. A singular row gives values that
    are not finite."""

    m, b = m.copy(), b.copy()
    rows = np.arange(m.shape[0])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for col in range(4):
            pivot = col + np.argmax(abs2(m[:, col:, col]), axis=1)
            held, held_b = m[rows, pivot].copy(), b[rows, pivot].copy()
            m[rows, pivot], b[rows, pivot] = m[:, col], b[:, col]
            size = abs2(held[:, col])
            inverse = np.empty_like(held_b)
            inverse.real, inverse.imag = held[:, col].real / size, -held[:, col].imag / size
            held, held_b = cmul(held, inverse[:, None]), cmul(held_b, inverse)
            m[:, col], b[:, col] = held, held_b
            for row in range(4):
                if row != col:
                    factor = m[:, row, col].copy()
                    m[:, row] = m[:, row] - cmul(factor[:, None], held)
                    b[:, row] = b[:, row] - cmul(factor, held_b)
    return b


def solve(field: CArray, k_in: Array, weight_in: Array, normal: Array, s: Array, beyond: Side, before: Side) -> Solved:
    """The amplitudes of the waves leaving a face (module docstring): the incident field ``field`` (rows, 3D) of wave vector
    ``k_in``, whose unit field carries ``weight_in`` through the face; ``normal`` toward the medium beyond, ``s`` a transverse axis
    of the incident ray (its part in the face's plane is used)."""

    s = s - dot(s, normal)[:, None] * normal
    t = cross(normal, s)

    def tangential(k: CArray, e: CArray) -> CArray:
        h = _ccross(k, e)
        return np.stack([_along(e, s), _along(e, t), _along(h, s), _along(h, t)], axis=-1)

    columns = [tangential(beyond.k[:, 0], beyond.e[:, 0]), tangential(beyond.k[:, 1], beyond.e[:, 1]),
               -tangential(before.k[:, 0], before.e[:, 0]), -tangential(before.k[:, 1], before.e[:, 1])]
    amplitudes = _solve4(np.stack(columns, axis=-1), tangential(k_in.astype(np.complex128), field))
    weights = np.concatenate([beyond.weight, before.weight], axis=1)
    parts = abs2(field)
    incident = parts[:, 0] + parts[:, 1] + parts[:, 2]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = amplitudes * np.sqrt(weights / weight_in[:, None])
        shares = abs2(out)
        out = np.where(np.isfinite(shares) & (shares > ROUNDING_SHARE * incident[:, None]), out, 0.0)
        balance = (((shares[:, 0] + shares[:, 1]) + shares[:, 2]) + shares[:, 3]) / np.where(incident > 0.0, incident, 1.0) - 1.0
    return Solved(out[:, :2], out[:, 2:], np.where(incident > 0.0, balance, 0.0))


def _phase(angle: Array) -> CArray:
    out = np.empty(angle.shape, dtype=np.complex128)
    out.real, out.imag = cos_sin(angle)
    return out


def _root(z: complex) -> complex:
    """A square root of ``z`` from real operations."""

    size = math.sqrt(z.real * z.real + z.imag * z.imag)
    if size == 0.0:
        return 0j
    major = math.sqrt(0.5 * (size + abs(z.real)))
    minor = 0.5 * z.imag / major
    return complex(major, minor) if z.real >= 0.0 else complex(minor, major)


def _resonances(trace: complex, det: complex) -> list[CArray]:
    """Round-trip phase factors ``z`` close to the resonances of a layer whose round trip has this trace and determinant: around the
    phase of ``1 / m`` for each of its two eigenvalues ``m``, where ``1 - z m`` is least."""

    trace, det = complex(trace), complex(det)
    root = _root(complex(cmul(trace, trace) - 4.0 * det))
    out = []
    for eigenvalue in (0.5 * (trace + root), 0.5 * (trace - root)):
        size = math.sqrt(eigenvalue.real * eigenvalue.real + eigenvalue.imag * eigenvalue.imag)
        if size > 0.0:
            near = _phase(np.concatenate([[0.0], RESONANCE_OFFSETS, -RESONANCE_OFFSETS]))
            out.append(cmul(near, complex(eigenvalue.real / size, -eigenvalue.imag / size)))
    return out


def layer_range(jones: CArray, kt: Array, normal: Array, s: Array, n_layer: float, behind: Crystal, beyond: Crystal,
                zero_tol: float) -> tuple[float, float] | None:
    """Interference in a thin isotropic layer (index ``n_layer``) between two crystals with parallel bare faces: by what factors the
    power of the strongest wave entering ``beyond`` lies between, over every phase of the layer's round trip, relative to the
    light that crosses the layer once. ``jones``: the once-crossing light's Jones vector (2,) on the forward wave's basis
    (``leaving``); ``kt``, ``normal`` (toward ``beyond``) and ``s``: one row. ``None``: no wave crosses.

    The light reflected at the far face returns from the near face, so the field at the far face is ``(1 - z M)^-1 v`` with ``v``
    the once-crossing field, ``M`` the round trip's 2 x 2 reflection product (it may turn s into p) and ``z`` the round trip's
    phase factor. With one polarization this is the Airy factor ``1 / |1 - z r_1 r_2|^2``."""

    two = [np.repeat(row, 2, axis=0) for row in (kt, normal, s)]
    kt2, n2, s2 = two[0], two[1], two[2]
    forth, back = leaving(kt2, n2, s2, None, n_layer, True, zero_tol)[0], leaving(kt2, n2, s2, None, n_layer, False, zero_tol)[0]
    if not (bool(forth.ok[0]) and bool(back.ok[0])):
        return None

    def reflect(light: Waves, toward: Array, crystal: Crystal) -> Solved:
        # (row 0: the wave's e1 field, row 1: its e2 field)
        field = np.stack([light.e1[0], light.e2[0]]).astype(np.complex128)
        far = leaving(kt2, toward, s2, crystal, None, True, zero_tol)
        near = leaving(kt2, toward, s2, None, n_layer, False, zero_tol)
        return solve(field, light.K, np.abs(dot(light.K, toward)), toward, s2, side(far, kt2, toward, s2, crystal, None, True),
                     side(near, kt2, toward, s2, None, n_layer, False))

    front, rear = reflect(forth, n2, beyond), reflect(back, -n2, behind)
    v = np.asarray(jones, dtype=np.complex128)

    def times(m: CArray, x: CArray) -> CArray:  # (m[k, j]: the amplitude of wave j from the unit field k)
        return cmul(m[0], x[..., 0:1]) + cmul(m[1], x[..., 1:2])

    once = times(front.transmitted, v)
    loop = times(rear.reflected, front.reflected)  # (row k: the round trip of the unit field k)
    trace = loop[0, 0] + loop[1, 1]
    det = cmul(loop[0, 0], loop[1, 1]) - cmul(loop[0, 1], loop[1, 0])
    z = np.concatenate([_phase(np.arange(LAYER_PHASES) * (2.0 * np.pi / LAYER_PHASES)), *_resonances(trace, det)])
    # (1 - z M)^-1 = ((1 - z tr M) 1 + z M) / (1 - z tr M + z^2 det M)
    free = 1.0 - cmul(z, trace)
    field = cmul(free[:, None], v) + cmul(z[:, None], times(loop, v))
    size = abs2(free + cmul(cmul(z, z), det))
    power = abs2(times(front.transmitted, field)) / size[:, None]
    single = abs2(once)
    lead = 0 if float(single[0]) >= float(single[1]) else 1
    if not float(single[lead]) > 0.0:
        return None
    factors = power[:, lead] / single[lead]
    return float(np.min(factors)), float(np.max(factors))


__all__ = ["LAYER_PHASES", "ROUNDING_SHARE", "Side", "Solved", "layer_range", "leaving", "side", "solve", "wave_weight"]
