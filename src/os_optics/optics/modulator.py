"""Spatial light modulator device arithmetic: the single source of the pixel, response, tilt and footprint conventions.

The conventions are the Project contract's (``_vendor/shared_contracts/design_catalog/modulator.py``, module docstring), in
the lowered plane frame: ``u`` (the surface's ``u_axis``) is the device's +X, ``v = normal x u`` its +Y and the surface
normal its +Z, the outward normal of the active face. Coordinates ``(u, v)`` are in mm from the centre of the pixel array.

* Pixels: arrays are ``[row][column]``; column ``c`` (``0 .. Nx - 1``) is centred at ``u = (c - (Nx - 1) / 2) pitch_u``
  and row ``r`` (``0 .. Ny - 1``) at ``v = ((Ny - 1) / 2 - r) pitch_v``: column 0 lies at -u, row 0 at +v (the top row seen
  from +Z with +v up). A point belongs to the pixel whose centre is nearest (``footprint_pixels``).
* Response: a drive level ``g`` of a ``linear`` response is the phase ``stroke_rad g / levels`` with unit amplitude; of a
  ``table`` response the table's entry ``g`` (``level_phases``). A ``phase_rad`` pattern is its own phase (amplitude 1). A
  response holds at its own wavelength only (``response_at``: equal within ``RESPONSE_WAVELENGTH_REL_TOL``).
* Tilt: a mirror tilt ``t`` turns the normal ``n`` about the in-plane unit axis ``a`` right-handedly,
  ``n' = n cos t + (a x n) sin t`` (``a . n = 0``): a positive tilt about +v (+Y) turns the normal toward +u (+X)
  (``tilted_normal``; ``dmd_normals`` gives the on and off mirror normals).
* In-plane directions (the modulated polarization axis, the tilt axis) are at an angle from +u toward +v
  (``in_plane_axis``).
* Footprint shares: the weight of a beam's footprint nodes (``optics/complex_transmission.footprint``) in each pixel state,
  every node taken by its nearest pixel (``binary_shares``, ``weighted_share``).
* Region of interest: the pixels whose centres lie within a reach of given points, as offsets into the full array
  (``illuminated_roi``; ``crop`` keeps the original indices as the region's offsets).
* Reflection matrix (``ModulatorResponseG.states_jones``, ``level_jones``, ``pattern_jones``): a ``table`` response may
  state each level's whole matrix in the ``(a, b)`` frame of ``modulated_basis``, ``M = [[A cis(phi + psi), C_ab], [C_ba, B
  cis(psi)]]`` relative to an ideal mirror (``contracts.optics.ModulatorTableResponse``); without it ``M = diag(A cis(phi),
  1)``, the ideal thin element. ``field_gains`` gives each matrix's largest and smallest power gain (its squared singular
  values).
* Sub-pixel field (``SubpixelFieldG``, ``subpixel_at``): a pattern may state the field it produces at ``(s_x, s_y)``
  samples per pixel (``contracts.optics.ModulatorSubpixelField``). The samples tile each pixel's active aperture (``a =
  pitch sqrt(fill_factor)``) in equal parts, centred at ``subpixel_offsets`` from the pixel's centre (sample columns along
  +u, sample rows along -v); ``subpixel_problem`` checks an array, ``subpixel_jones`` gives each sample's matrix (the a-a
  form: ``diag(aa, 1)``) and ``subpixel_trace`` the per-pixel mean field and the row bounds the ray trace reads.
* A beam's spot (``Spot``, ``beam_spot``): the Gaussian irradiance a beam lays on the device plane, read out to
  ``SPOT_EXTENT_RADII`` beam radii. Its power is shared among pixel states on a grid of cells that tile the pixels (each a
  block of whole pixels, a pixel or an equal part of one, at most ``1 / CELLS_PER_RADIUS`` of a beam radius across along each
  axis), every cell taking the irradiance at its centre (the midpoint rule): ``state_shares`` (a DMD's on / off / outside
  shares, exact for the pixel boundaries since no cell straddles one) and ``spot_value`` (the one value every pixel of the
  spot shows).
* Phase ramp (``phase_ramp``): the spot-weighted mean of the pixel-to-pixel phase steps (each wrapped into ``[-pi, pi]``,
  so a blazed sawtooth is one ramp) is the ramp ``(g_u, g_v)`` (rad / mm) a phase pattern adds to the reflected light's
  tangential wavevector; the phase less that ramp, wrapped about its weighted mean, has the weighted RMS ``residual``: 0 for
  a pattern that is one ramp across the spot (a uniform phase included), large for any other structure.
* LCOS polarization basis (``modulated_basis``): across each ray, the unit field direction nearest the modulated axis
  ``a`` (``a - (a.d) d``, normalized: the extraordinary field of a uniaxial layer whose axis is ``a``) and ``d x`` it (the
  ordinary field, perpendicular to ``a``: not modulated); a right-handed transverse basis about ``d``.

Every step is ``+ - x /`` and ``sqrt``, and the angles go through ``math.exact_trig.cis``: the same bits in every runtime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..config import DEFAULT_NUMERICAL_CONFIG, NumericalConfig
from ..math.exact_trig import atan2, cis, cos_sin
from ..math.exact_trig import exp as exact_exp
from ..math.vectors import correctly_rounded_sum, cross, dot, normalize

Array = NDArray[np.float64]
CArray = NDArray[np.complex128]
IntArray = NDArray[np.intp]

#: Radians per degree (pi / 180, the nearest double).
DEG_TO_RAD = 0.017453292519943295
#: A phase response holds at a line whose vacuum wavelength equals its own within this relative difference (the two are
#: the same decimal value converted to binary64: they differ at most in the last bits).
RESPONSE_WAVELENGTH_REL_TOL = 1e-12
#: A beam's spot on the device is read out to this many beam radii (1/e^2 irradiance) from its centre: the Gaussian beyond
#: carries exp(-2 x 4^2), about 1.3e-14, of its power.
SPOT_EXTENT_RADII = 4.0
#: Cells per beam radius, along each device axis, of the grid on which a spot's power is shared among pixel states.
CELLS_PER_RADIUS = 16
#: 2 pi (the nearest double).
TWO_PI = 6.283185307179586
#: The optional per-level fields of a table response that state the rest of its reflection matrix.
JONES_FIELDS = ("orthogonal_amplitude", "orthogonal_phase_rad", "coupling_ab_amplitude", "coupling_ab_phase_rad",
                "coupling_ba_amplitude", "coupling_ba_phase_rad")


@dataclass(frozen=True)
class ModulatorResponseG:
    """A phase response at one vacuum wavelength (``contracts.optics.ModulatorLinearResponse`` / ``ModulatorTableResponse``):
    ``kind`` ``linear`` (``levels``, ``stroke_rad``) or ``table`` (``phase_rad`` and ``amplitude`` per level; ``amplitude``
    ``None``: 1)."""

    kind: str
    wavelength_nm: float
    levels: int
    data_kind: str
    stroke_rad: float = 0.0
    phase_rad: tuple[float, ...] = ()
    amplitude: tuple[float, ...] | None = None
    # the rest of a table's reflection matrix per level (``None``: the ideal element's: B = 1, psi = 0, C = 0)
    orthogonal_amplitude: tuple[float, ...] | None = None
    orthogonal_phase_rad: tuple[float, ...] | None = None
    coupling_ab_amplitude: tuple[float, ...] | None = None
    coupling_ab_phase_rad: tuple[float, ...] | None = None
    coupling_ba_amplitude: tuple[float, ...] | None = None
    coupling_ba_phase_rad: tuple[float, ...] | None = None

    @property
    def states_jones(self) -> bool:
        """Whether the response states its reflection matrix beyond the a-a element (``JONES_FIELDS``)."""

        return any(getattr(self, name) is not None for name in JONES_FIELDS)

    def jones_fields(self) -> dict[str, tuple[float, ...]]:
        """The stated matrix fields by name (``JONES_FIELDS``; the absent ones left out)."""

        return {name: getattr(self, name) for name in JONES_FIELDS if getattr(self, name) is not None}


@dataclass(frozen=True)
class PixelRoi:
    """A rectangle of pixels: ``columns`` x ``rows`` pixels from column ``column0`` and row ``row0`` of the full array (the
    original indices of its first pixel)."""

    column0: int
    row0: int
    columns: int
    rows: int


def pixel_centers(columns: IntArray, rows: IntArray, pixel_count: tuple[int, int], pitch_mm: tuple[float, float]) -> tuple[Array, Array]:
    """``(u, v)`` (mm) of the centres of the pixels at ``columns`` and ``rows`` (arrays of the same shape, or broadcastable):
    ``u = (c - (Nx - 1) / 2) pitch_u``, ``v = ((Ny - 1) / 2 - r) pitch_v``."""

    nx, ny = pixel_count
    u = (np.asarray(columns, dtype=np.float64) - (nx - 1) * 0.5) * pitch_mm[0]
    v = ((ny - 1) * 0.5 - np.asarray(rows, dtype=np.float64)) * pitch_mm[1]
    return u, v


def footprint_pixels(u: Array, v: Array, pixel_count: tuple[int, int], pitch_mm: tuple[float, float]) -> tuple[IntArray, IntArray, NDArray[np.bool_]]:
    """The nearest pixel of each point ``(u, v)``: its column and row (clipped into the array) and whether the point lies on
    the pixel array (within half a pitch of an edge pixel's centre)."""

    nx, ny = pixel_count
    column = np.rint(np.asarray(u, dtype=np.float64) / pitch_mm[0] + (nx - 1) * 0.5)
    row = np.rint((ny - 1) * 0.5 - np.asarray(v, dtype=np.float64) / pitch_mm[1])
    inside = (column >= 0.0) & (column <= nx - 1) & (row >= 0.0) & (row <= ny - 1)
    return (np.clip(column, 0, nx - 1).astype(np.intp), np.clip(row, 0, ny - 1).astype(np.intp), inside)


def pixel_values(pattern: float | NDArray, columns: IntArray, rows: IntArray) -> Array:
    """The pattern's values at ``(rows, columns)``: a uniform pattern's value everywhere, else ``pattern[row, column]``."""

    if isinstance(pattern, np.ndarray):
        return np.asarray(pattern[rows, columns], dtype=np.float64)
    return np.full(np.shape(columns), float(pattern))


def weighted_share(weight: Array, mask: NDArray[np.bool_]) -> float:
    """The share of the total ``weight`` that the ``mask`` nodes carry (an ordered sum: the same bits in every runtime)."""

    part = 0.0
    total = 0.0
    for w, m in zip(np.asarray(weight, dtype=np.float64).tolist(), np.asarray(mask).tolist()):
        total += w
        if m:
            part += w
    return part / total if total > 0.0 else 0.0


def binary_shares(u: Array, v: Array, weight: Array, pattern: float | NDArray, pixel_count: tuple[int, int],
                  pitch_mm: tuple[float, float]) -> tuple[float, float, float]:
    """``(on, off, outside)``: the shares of a footprint's weight (nodes ``(u, v)``, ``weight``) on pixels showing 1, on
    pixels showing 0 and off the pixel array (each node taken by its nearest pixel); they sum to 1."""

    columns, rows, inside = footprint_pixels(u, v, pixel_count, pitch_mm)
    on = inside & (pixel_values(pattern, columns, rows) != 0.0)
    on_share = weighted_share(weight, on)
    in_share = weighted_share(weight, inside)
    return on_share, in_share - on_share, 1.0 - in_share


def shown_value(pattern) -> float | None:
    """The one value every pixel of ``pattern`` shows (``scene.model.ModulatorPatternG``): a uniform pattern's value, or an
    array's when all its pixels are equal; ``None`` when its pixels differ or its array was not read."""

    if pattern.uniform_value is not None:
        return float(pattern.uniform_value)
    values = pattern.values
    if values is None or values.size == 0:
        return None
    first = float(values.flat[0])
    return first if bool(np.all(values == first)) else None


def response_at(responses: tuple[ModulatorResponseG, ...], wavelength_nm: float) -> ModulatorResponseG | None:
    """The response stated at the vacuum wavelength ``wavelength_nm`` (``None``: none holds there)."""

    for response in responses:
        if abs(response.wavelength_nm - wavelength_nm) <= RESPONSE_WAVELENGTH_REL_TOL * response.wavelength_nm:
            return response
    return None


def levels_problem(levels: Array, response: ModulatorResponseG) -> str | None:
    """Why ``levels`` are no drive levels of ``response`` (``None``: they all are): each is an integer in ``0 .. levels - 1``."""

    values = np.asarray(levels, dtype=np.float64)
    if values.size == 0:
        return None
    if not bool(np.all(np.isfinite(values))) or bool(np.any(values != np.floor(values))):
        return "drive levels are integers"
    low, high = float(values.min()), float(values.max())
    if low < 0.0 or high > response.levels - 1:
        return f"drive levels lie in 0 .. {response.levels - 1} (the response at {response.wavelength_nm:g} nm), found {low:g} .. {high:g}"
    return None


def level_phases(levels: Array, response: ModulatorResponseG) -> tuple[Array, Array]:
    """``(phase_rad, amplitude)`` of drive ``levels`` (valid levels: ``levels_problem`` is ``None``) through ``response``."""

    g = np.asarray(levels, dtype=np.float64)
    if response.kind == "linear":
        return response.stroke_rad * g / response.levels, np.ones_like(g)
    index = g.astype(np.intp)
    phase = np.asarray(response.phase_rad, dtype=np.float64)[index]
    amplitude = np.ones_like(g) if response.amplitude is None else np.asarray(response.amplitude, dtype=np.float64)[index]
    return phase, amplitude


def pattern_phases(content: str, values: Array, response: ModulatorResponseG | None) -> tuple[Array, Array]:
    """``(phase_rad, amplitude)`` of pattern ``values`` of ``content``: a ``phase_rad`` pattern is its own phase (amplitude
    1); a ``levels`` pattern goes through ``response`` (it must hold at the light's wavelength and take the levels:
    ``response_at``, ``levels_problem``)."""

    if content == "phase_rad":
        phase = np.asarray(values, dtype=np.float64)
        return phase, np.ones_like(phase)
    if content != "levels" or response is None:
        raise ValueError(f"a {content} pattern has no phase without a response at the light's wavelength")
    return level_phases(values, response)


@dataclass(frozen=True)
class JonesLevels:
    """Reflection matrices ``M = [[aa, ab], [ba, bb]]`` (complex arrays of one shape: per value of a pattern, or per level of
    a response) in the ``(a, b)`` frame of ``modulated_basis``, relative to an ideal mirror (module docstring)."""

    aa: CArray
    ab: CArray
    ba: CArray
    bb: CArray

    def take(self, index: IntArray) -> JonesLevels:
        """The matrices at ``index`` (an array of indices into these)."""
        return JonesLevels(self.aa[index], self.ab[index], self.ba[index], self.bb[index])

    @property
    def coupled(self) -> bool:
        """Whether any matrix couples the two polarizations (an off-diagonal element other than 0)."""
        return bool(np.any(self.ab != 0.0) or np.any(self.ba != 0.0))


def _cis_array(phase: Array) -> CArray:
    c, s = cos_sin(phase)
    return c + 1j * s


def level_jones(levels: Array, response: ModulatorResponseG) -> JonesLevels:
    """The reflection matrices of drive ``levels`` (valid levels: ``levels_problem`` is ``None``) through a ``table``
    ``response`` that states them (``states_jones``): ``aa = A cis(phi + psi)``, ``ab = C_ab cis(chi_ab)``, ``ba = C_ba
    cis(chi_ba)``, ``bb = B cis(psi)``, each absent part taking its ideal value (``A = B = 1``, ``psi = 0``, ``C = 0``). A
    level whose largest singular value exceeds 1 (the contract allows ``JONES_PASSIVITY_TOL`` for rounding) is scaled to 1,
    so no level reflects more power than it receives."""

    index = np.asarray(levels, dtype=np.float64).astype(np.intp)
    n = response.levels

    def column(values: tuple[float, ...] | None, default: float) -> Array:
        return np.full(n, default) if values is None else np.asarray(values, dtype=np.float64)

    phi, psi = column(response.phase_rad, 0.0), column(response.orthogonal_phase_rad, 0.0)
    a, b = column(response.amplitude, 1.0), column(response.orthogonal_amplitude, 1.0)
    zero = np.zeros(n, dtype=np.complex128)
    ab = zero if response.coupling_ab_amplitude is None else column(response.coupling_ab_amplitude, 0.0) * _cis_array(column(response.coupling_ab_phase_rad, 0.0))
    ba = zero if response.coupling_ba_amplitude is None else column(response.coupling_ba_amplitude, 0.0) * _cis_array(column(response.coupling_ba_phase_rad, 0.0))
    bb = b * _cis_array(psi) if response.orthogonal_phase_rad is not None else b.astype(np.complex128)
    table = JonesLevels(a * _cis_array(phi + psi), ab, ba, bb)
    largest, _ = field_gains(table)
    if bool(np.any(largest > 1.0)):  # (within the contract's passivity tolerance: rounding, scaled back so no level adds power)
        scale = np.where(largest > 1.0, 1.0 / np.sqrt(np.maximum(largest, 1.0)), 1.0)
        table = JonesLevels(table.aa * scale, table.ab * scale, table.ba * scale, table.bb * scale)
    return table.take(index)


def pattern_jones(content: str, values: Array, response: ModulatorResponseG | None) -> JonesLevels | None:
    """The reflection matrices of pattern ``values`` when the device states them (a ``levels`` pattern through a response
    that ``states_jones``), else ``None``: the ideal element (``pattern_phases`` gives its a-a element; a ``phase_rad``
    pattern has no response and is always ideal)."""

    if content != "levels" or response is None or not response.states_jones:
        return None
    return level_jones(values, response)


@dataclass(frozen=True)
class SubpixelTrace:
    """What the ray trace reads of a sub-pixel field (``subpixel_trace``): each pixel's mean a-a element's phase
    (``mean_phase``, ``[row][column]``, rad: the phase the pixel's zero-order field has), the largest a-a modulus
    (``aa_max``) and coupling modulus (``ab_max``) over the samples, the largest squared norm of a sample's ``b`` output row
    (``b_row_max2``) and, when every sample's ``b`` row is the same, that row (``b_row``; ``None``: the rows differ)."""

    mean_phase: Array
    aa_max: float
    ab_max: float
    b_row_max2: float
    b_row: tuple[complex, complex] | None


@dataclass(frozen=True)
class SubpixelFieldG:
    """A pattern's field stated finer than one pixel at one vacuum wavelength (``contracts.optics.ModulatorSubpixelField``):
    ``oversampling`` ``(s_x, s_y)`` samples per pixel and the array of the pattern store with the SHA-256 ``sha256``:
    ``values``, a read-only ``complex128`` array ``(rows s_y, columns s_x)`` of a-a elements or ``(rows s_y, columns s_x, 2,
    2)`` of whole matrices (``None``: a scene lowered without the pattern store); ``trace`` what the ray trace reads of it."""

    wavelength_nm: float
    oversampling: tuple[int, int]
    sha256: str
    data_kind: str
    values: CArray | None = field(default=None, compare=False, repr=False)
    trace: SubpixelTrace | None = field(default=None, compare=False, repr=False)

    @property
    def whole_matrix(self) -> bool:
        """Whether the field states each sample's whole matrix (else its a-a element, the b axis reflected unmodulated)."""
        return self.values is not None and self.values.ndim == 4


def subpixel_at(fields: tuple[SubpixelFieldG, ...], wavelength_nm: float) -> SubpixelFieldG | None:
    """The sub-pixel field stated at the vacuum wavelength ``wavelength_nm`` (``None``: none holds there; the tolerance of
    ``response_at``)."""

    for stated in fields:
        if abs(stated.wavelength_nm - wavelength_nm) <= RESPONSE_WAVELENGTH_REL_TOL * stated.wavelength_nm:
            return stated
    return None


def subpixel_offsets(samples: int, aperture_mm: float) -> Array:
    """The centres of ``samples`` equal parts of an aperture ``aperture_mm`` wide, from its centre, ascending:
    ``((j + 1/2) / samples - 1/2) aperture``."""

    return ((np.arange(samples) + 0.5) / samples - 0.5) * aperture_mm


def subpixel_problem(values: NDArray, oversampling: tuple[int, int], pixel_count: tuple[int, int], tolerance: float) -> str | None:
    """Why ``values`` is no sub-pixel field of a device of ``pixel_count`` (``None``: it is): its shape is ``(rows s_y,
    columns s_x)`` or that and ``(2, 2)``, it holds finite complex or real numbers, and every sample is passive: an a-a
    modulus, or a matrix's largest singular value, at most ``1 + tolerance``."""

    sx, sy = oversampling
    columns, rows = pixel_count
    grid = (rows * sy, columns * sx)
    shape = tuple(np.shape(values))
    if shape not in (grid, (*grid, 2, 2)):
        return (f"its shape is {list(shape)}; a field of {sx} x {sy} samples per pixel on {rows} x {columns} pixels is {list(grid)} "
                f"(a-a elements) or {[*grid, 2, 2]} (whole matrices)")
    if np.asarray(values).dtype.kind not in "fc":
        return f"it holds complex (or real) numbers, not {np.asarray(values).dtype}"
    with np.errstate(over="ignore", invalid="ignore"):
        field_values = np.asarray(values, dtype=np.complex128)
        if not bool(np.all(np.isfinite(field_values.real)) and np.all(np.isfinite(field_values.imag))):
            return "its values are not all finite"
    # Each component is bounded by the largest singular value. Reject extreme inputs before squaring.
    if any(np.any(np.abs(part) > 1.0 + tolerance) for part in (field_values.real, field_values.imag)):
        return "it is not passive: a sample has a field component above unit magnitude"
    if field_values.ndim == 2:
        largest = float(np.max(field_values.real ** 2 + field_values.imag ** 2)) if field_values.size else 0.0
    else:
        gains, _ = field_gains(JonesLevels(field_values[..., 0, 0], field_values[..., 0, 1], field_values[..., 1, 0], field_values[..., 1, 1]))
        largest = float(np.max(gains)) if gains.size else 0.0
    if not math.isfinite(largest) or math.sqrt(largest) > 1.0 + tolerance:
        return f"it is not passive: a sample reflects up to {math.sqrt(largest):.12g} of the field (above 1)"
    return None


def subpixel_jones(values: CArray) -> JonesLevels:
    """Each sample's reflection matrix (``values`` a sub-pixel field's array, or a part of it of the same form): the a-a form
    is ``diag(aa, 1)``. A sample above passivity (within the contract's tolerance) is scaled back to it: an a-a element to
    modulus 1, a whole matrix to a largest singular value of 1 (as ``level_jones``)."""

    values = np.asarray(values, dtype=np.complex128)
    if values.ndim == 2:
        modulus2 = values.real * values.real + values.imag * values.imag
        aa = np.where(modulus2 > 1.0, values / np.sqrt(np.maximum(modulus2, 1.0)), values)
        zero = np.zeros(values.shape, dtype=np.complex128)
        return JonesLevels(aa, zero, zero, np.ones(values.shape, dtype=np.complex128))
    matrices = JonesLevels(values[..., 0, 0], values[..., 0, 1], values[..., 1, 0], values[..., 1, 1])
    largest, _ = field_gains(matrices)
    if bool(np.any(largest > 1.0)):
        scale = np.where(largest > 1.0, 1.0 / np.sqrt(np.maximum(largest, 1.0)), 1.0)
        matrices = JonesLevels(matrices.aa * scale, matrices.ab * scale, matrices.ba * scale, matrices.bb * scale)
    return matrices


def subpixel_trace(values: CArray, oversampling: tuple[int, int]) -> SubpixelTrace:
    """What the ray trace reads of a sub-pixel field (``SubpixelTrace``): the mean of each pixel's ``s_x s_y`` a-a samples
    (summed in a fixed order: the same bits in every runtime) gives its phase (``atan2``), and the samples' moduli the
    bounds."""

    sx, sy = oversampling
    m = subpixel_jones(values)
    total = np.zeros((m.aa.shape[0] // sy, m.aa.shape[1] // sx), dtype=np.complex128)
    for i in range(sy):
        for j in range(sx):
            total = total + m.aa[i::sy, j::sx]
    mean = total / (sx * sy)

    def most(z: CArray) -> float:
        return float(np.max(z.real * z.real + z.imag * z.imag)) if z.size else 0.0

    b_row2 = m.ba.real * m.ba.real + m.ba.imag * m.ba.imag + m.bb.real * m.bb.real + m.bb.imag * m.bb.imag
    first = (complex(m.ba.flat[0]), complex(m.bb.flat[0]))
    uniform = bool(np.all(m.ba == first[0]) and np.all(m.bb == first[1]))
    return SubpixelTrace(atan2(mean.imag, mean.real), math.sqrt(most(m.aa)), math.sqrt(most(m.ab)), float(np.max(b_row2)),
                         first if uniform else None)


def field_gains(m: JonesLevels) -> tuple[Array, Array]:
    """Power gains from the row Gram matrix. Its diagonal difference and off-diagonal entry give the eigenvalue gap
    even near a lossless rotation. Use the determinant for the smaller gain to retain precision near rank one."""

    def norm2(z: CArray) -> Array:
        return z.real * z.real + z.imag * z.imag

    p, q = norm2(m.aa) + norm2(m.ab), norm2(m.ba) + norm2(m.bb)
    cross = m.aa * np.conj(m.ba) + m.ab * np.conj(m.bb)
    largest = 0.5 * (p + q + np.sqrt((p - q) ** 2 + 4.0 * norm2(cross)))
    det2 = norm2(m.aa * m.bb - m.ab * m.ba)
    smallest = np.where(largest > 0.0, det2 / np.where(largest > 0.0, largest, 1.0), 0.0)
    return largest, np.minimum(smallest, largest)


def in_plane_axis(u_axis: Array, v_axis: Array, angle_deg: float) -> Array:
    """The unit in-plane direction at ``angle_deg`` from ``u_axis`` toward ``v_axis``."""

    c = cis(angle_deg * DEG_TO_RAD)
    return c.real * np.asarray(u_axis, dtype=np.float64) + c.imag * np.asarray(v_axis, dtype=np.float64)


def tilted_normal(normal: Array, axis: Array, tilt_deg: float) -> Array:
    """``normal`` turned by ``tilt_deg`` about the in-plane unit ``axis`` (right-handed): ``n cos t + (a x n) sin t``; a
    positive tilt about +v turns +normal toward +u."""

    c = cis(tilt_deg * DEG_TO_RAD)
    n = np.asarray(normal, dtype=np.float64)
    turned = c.real * n + c.imag * cross(np.asarray(axis, dtype=np.float64), n)
    return turned / math.sqrt(float(dot(turned, turned)))


def dmd_normals(normal: Array, u_axis: Array, v_axis: Array, tilt_axis_angle_deg: float, on_tilt_deg: float,
                off_tilt_deg: float) -> tuple[Array, Array, Array]:
    """``(on_normal, off_normal, tilt_axis)`` of a micromirror array whose face has ``normal`` and in-plane axes ``u_axis``,
    ``v_axis``: the mirror normals of the on (pattern 1) and off (pattern 0) states and the tilt axis."""

    axis = in_plane_axis(u_axis, v_axis, tilt_axis_angle_deg)
    return tilted_normal(normal, axis, on_tilt_deg), tilted_normal(normal, axis, off_tilt_deg), axis


def illuminated_roi(u: Array, v: Array, reach_mm: Array, pixel_count: tuple[int, int], pitch_mm: tuple[float, float]) -> PixelRoi | None:
    """The smallest rectangle of pixels holding every pixel whose centre lies within ``reach_mm`` (per point, along u and v)
    of a point ``(u, v)``, in original indices (``None``: no pixel centre lies within reach)."""

    nx, ny = pixel_count
    u, v, reach = (np.atleast_1d(np.asarray(a, dtype=np.float64)) for a in (u, v, reach_mm))
    u_low, u_high = float(np.min(u - reach)), float(np.max(u + reach))
    v_low, v_high = float(np.min(v - reach)), float(np.max(v + reach))
    column0 = max(0, math.ceil(u_low / pitch_mm[0] + (nx - 1) * 0.5))
    column1 = min(nx - 1, math.floor(u_high / pitch_mm[0] + (nx - 1) * 0.5))
    row0 = max(0, math.ceil((ny - 1) * 0.5 - v_high / pitch_mm[1]))
    row1 = min(ny - 1, math.floor((ny - 1) * 0.5 - v_low / pitch_mm[1]))
    if column1 < column0 or row1 < row0:
        return None
    return PixelRoi(column0, row0, column1 - column0 + 1, row1 - row0 + 1)


def crop(pattern: float | NDArray, roi: PixelRoi) -> NDArray:
    """The ``roi``'s part of a pattern array (``[row][column]``; a uniform value: a filled array of the region's shape);
    its element ``[i, j]`` is pixel ``(row0 + i, column0 + j)`` of the full array."""

    if isinstance(pattern, np.ndarray):
        return pattern[roi.row0:roi.row0 + roi.rows, roi.column0:roi.column0 + roi.columns]
    return np.full((roi.rows, roi.columns), float(pattern))


@dataclass(frozen=True)
class Spot:
    """A beam's irradiance on the device plane: ``exp(-2 (a du^2 + 2 b du dv + c dv^2))`` at the offset ``(du, dv)`` (mm) from
    its centre ``(u0, v0)``, read within ``half_u`` x ``half_v`` (mm) of the centre; ``step_u``, ``step_v`` (mm) the most a cell
    of its grid spans along u and v. ``a = b = c = 0``: an even irradiance over that box (``box_spot``)."""

    u0: float
    v0: float
    a: float
    b: float
    c: float
    half_u: float
    half_v: float
    step_u: float
    step_v: float


def beam_spot(u0: float, v0: float, u_axis: Array, v_axis: Array, bx: Array, by: Array, wx: float, wy: float) -> Spot:
    """The spot of a Gaussian beam whose chief ray meets the plane at ``(u0, v0)``, its transverse axes ``bx``, ``by`` and
    1/e^2 radii ``wx``, ``wy`` there. The plane point at offset ``du u + dv v`` from the hit lies at the beam coordinates
    ``xi = (du u.bx + dv v.bx) / wx``, ``eta = (du u.by + dv v.by) / wy`` (the beam's axes lie across its direction, so the
    offset's part along the beam drops out), where the irradiance is ``exp(-2 (xi^2 + eta^2))``. The box holds the ellipse
    ``xi^2 + eta^2 = SPOT_EXTENT_RADII^2``; a cell spans at most ``1 / CELLS_PER_RADIUS`` of the 1/e^2 half width of the spot's
    profile along each axis."""

    ux, vx = float(dot(u_axis, bx)) / wx, float(dot(v_axis, bx)) / wx
    uy, vy = float(dot(u_axis, by)) / wy, float(dot(v_axis, by)) / wy
    a, b, c = ux * ux + uy * uy, ux * vx + uy * vy, vx * vx + vy * vy
    det = a * c - b * b
    reach = SPOT_EXTENT_RADII
    return Spot(u0, v0, a, b, c, reach * math.sqrt(c / det), reach * math.sqrt(a / det), 1.0 / (CELLS_PER_RADIUS * math.sqrt(a)),
                1.0 / (CELLS_PER_RADIUS * math.sqrt(c)))


def box_spot(u: Array, v: Array) -> Spot:
    """An even irradiance over the box that holds the points ``(u, v)`` (a beam without a Gaussian state: its rays' hits)."""

    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    u_low, u_high, v_low, v_high = float(np.min(u)), float(np.max(u)), float(np.min(v)), float(np.max(v))
    half_u, half_v = 0.5 * (u_high - u_low), 0.5 * (v_high - v_low)
    cells = SPOT_EXTENT_RADII * CELLS_PER_RADIUS
    return Spot(0.5 * (u_low + u_high), 0.5 * (v_low + v_high), 0.0, 0.0, 0.0, half_u, half_v, half_u / cells, half_v / cells)


def spot_irradiance(spot: Spot, du: Array, dv: Array, *, normalize_samples: bool = False) -> Array:
    """The spot's relative irradiance at the offsets ``(du, dv)`` (mm) from its centre."""

    q = spot.a * (du * du) + 2.0 * spot.b * (du * dv) + spot.c * (dv * dv)
    if normalize_samples:
        # A sparse grid on a rotated spot can miss the bright axis entirely. A common factor cancels in the weighted means.
        q -= np.min(q)
    return exact_exp(-2.0 * q)


@dataclass(frozen=True)
class _Cells:
    """Cells along one axis of the pixel array, in pixel indices: ``count`` blocks of ``block`` pixels from pixel ``first``
    (a virtual index: the block may reach beyond the array), each cut into ``parts`` equal cells."""

    first: int
    block: int
    count: int
    parts: int

    def centres(self) -> Array:
        """The cells' centres in pixel-index coordinates (a pixel's centre at its index)."""
        j = np.repeat(np.arange(self.count, dtype=np.float64), self.parts)
        i = np.tile(np.arange(self.parts, dtype=np.float64), self.count)
        return self.first + j * self.block + (self.block - 1) * 0.5 + ((i + 0.5) / self.parts - 0.5)

    def inside(self, pixels: int) -> Array:
        """Per cell: the share of its pixels on the array (``0 .. pixels - 1``)."""
        start = self.first + np.arange(self.count) * self.block
        held = np.clip(np.minimum(start + self.block, pixels) - np.maximum(start, 0), 0, self.block)
        return np.repeat(held.astype(np.float64) / self.block, self.parts)


def _axis_cells(centre: float, half: float, step: float) -> _Cells:
    """The cells over ``centre +- half`` (pixel-index units) at most ``step`` across (a block of whole pixels, or a pixel cut
    into equal parts)."""

    first, last = int(np.rint(centre - half)), int(np.rint(centre + half))
    if not step > 0.0:
        block, parts = 1, 1
    elif step >= 1.0:
        block, parts = min(int(step), last - first + 1), 1
    else:
        block, parts = 1, math.ceil(1.0 / step)
    return _Cells(first, block, -(-(last - first + 1) // block), parts)


def _spot_cells(spot: Spot, pixel_count: tuple[int, int], pitch_mm: tuple[float, float]) -> tuple[_Cells, _Cells, Array]:
    """The spot's cells along the columns and the rows and the irradiance at their centres (``[row cell][column cell]``)."""

    nx, ny = pixel_count
    columns = _axis_cells(spot.u0 / pitch_mm[0] + (nx - 1) * 0.5, spot.half_u / pitch_mm[0], spot.step_u / pitch_mm[0])
    rows = _axis_cells((ny - 1) * 0.5 - spot.v0 / pitch_mm[1], spot.half_v / pitch_mm[1], spot.step_v / pitch_mm[1])
    du = (columns.centres() - (nx - 1) * 0.5) * pitch_mm[0] - spot.u0
    dv = ((ny - 1) * 0.5 - rows.centres()) * pitch_mm[1] - spot.v0
    return columns, rows, spot_irradiance(spot, du[None, :], dv[:, None])


def _cell_counts(mask: NDArray[np.bool_], columns: _Cells, rows: _Cells) -> Array:
    """Per cell (``[row cell][column cell]``): the share of its pixels on which ``mask`` (``[row][column]`` over the whole
    array) holds; pixels beyond the array count as not holding it."""

    ny, nx = mask.shape
    window = np.zeros((rows.count * rows.block, columns.count * columns.block), dtype=np.int64)
    r0, r1 = max(rows.first, 0), min(rows.first + rows.count * rows.block, ny)
    c0, c1 = max(columns.first, 0), min(columns.first + columns.count * columns.block, nx)
    if r1 > r0 and c1 > c0:
        window[r0 - rows.first:r1 - rows.first, c0 - columns.first:c1 - columns.first] = mask[r0:r1, c0:c1]
    counts = window.reshape(rows.count, rows.block, columns.count, columns.block).sum(axis=(1, 3))
    counts = np.repeat(np.repeat(counts, rows.parts, axis=0), columns.parts, axis=1)
    return counts.astype(np.float64) / (rows.block * columns.block)


def _weighted_total(values: Array) -> float:
    return correctly_rounded_sum(np.asarray(values, dtype=np.float64).ravel().tolist())


def state_shares(spot: Spot, on: NDArray[np.bool_] | bool, pixel_count: tuple[int, int],
                 pitch_mm: tuple[float, float]) -> tuple[float, float, float]:
    """``(on, off, outside)``: the shares of the spot's power on pixels where ``on`` holds (a ``[row][column]`` mask over the
    whole array, or one value for every pixel), on the other pixels and off the pixel array; they sum to 1. Every cell
    takes the irradiance at its centre (the midpoint rule on cells that never straddle a pixel boundary)."""

    nx, ny = pixel_count
    columns, rows, irradiance = _spot_cells(spot, pixel_count, pitch_mm)
    inside = rows.inside(ny)[:, None] * columns.inside(nx)[None, :]
    if isinstance(on, np.ndarray):
        held = _cell_counts(on, columns, rows)
    else:
        held = inside if on else np.zeros_like(inside)
    total = _weighted_total(irradiance)
    on_share = _weighted_total(irradiance * held) / total
    in_share = _weighted_total(irradiance * inside) / total
    return on_share, in_share - on_share, 1.0 - in_share


def _spot_box(spot: Spot, pixel_count: tuple[int, int], pitch_mm: tuple[float, float]) -> tuple[int, int, int, int] | None:
    """``(column0, column1, row0, row1)``: the pixels (inclusive, clipped to the array) whose centres lie nearest the spot's
    box; ``None``: the box lies off the array."""

    nx, ny = pixel_count
    c0 = max(0, int(np.rint((spot.u0 - spot.half_u) / pitch_mm[0] + (nx - 1) * 0.5)))
    c1 = min(nx - 1, int(np.rint((spot.u0 + spot.half_u) / pitch_mm[0] + (nx - 1) * 0.5)))
    r0 = max(0, int(np.rint((ny - 1) * 0.5 - (spot.v0 + spot.half_v) / pitch_mm[1])))
    r1 = min(ny - 1, int(np.rint((ny - 1) * 0.5 - (spot.v0 - spot.half_v) / pitch_mm[1])))
    return None if c1 < c0 or r1 < r0 else (c0, c1, r0, r1)


def spot_value(spot: Spot, pattern: NDArray, pixel_count: tuple[int, int], pitch_mm: tuple[float, float]) -> float | None:
    """The one value every pixel within the spot's box shows (``None``: they differ, or the box lies off the array)."""

    box = _spot_box(spot, pixel_count, pitch_mm)
    if box is None:
        return None
    c0, c1, r0, r1 = box
    values = pattern[r0:r1 + 1, c0:c1 + 1]
    first = float(values[0, 0])
    return first if bool(np.all(values == first)) else None


def wrap_phase(phase: Array) -> Array:
    """``phase`` wrapped into ``[-pi, pi]`` (``phase - 2 pi round(phase / 2 pi)``)."""

    return phase - TWO_PI * np.rint(phase / TWO_PI)


@dataclass(frozen=True)
class PhaseRamp:
    """The phase ramp a pattern shows across a spot: ``phase(u, v) = phase0 + g_u u + g_v v`` (rad; ``(u, v)`` in mm on the
    plane) up to whole turns, and the weighted RMS ``residual`` (rad) of the pattern's wrapped phase about it."""

    g_u: float
    g_v: float
    phase0: float
    residual: float
    spot_pixels: int = 0
    samples: int = 0
    stride: int = 1

    def at(self, u: Array, v: Array) -> Array:
        """The ramp's phase at the plane points ``(u, v)``."""
        return self.phase0 + self.g_u * np.asarray(u, dtype=np.float64) + self.g_v * np.asarray(v, dtype=np.float64)


def _spot_stride(width: int, height: int, limit: int) -> int:
    """Smallest common stride with at most ``limit`` sites, including partial rows and columns."""

    if width * height <= limit:
        return 1
    low, high = 2, max(width, height)
    while low < high:
        stride = (low + high) // 2
        if (1 + (width - 1) // stride) * (1 + (height - 1) // stride) <= limit:
            high = stride
        else:
            low = stride + 1
    return low


def phase_ramp(spot: Spot, phase: Array, pixel_count: tuple[int, int], pitch_mm: tuple[float, float], *,
               cfg: NumericalConfig = DEFAULT_NUMERICAL_CONFIG) -> PhaseRamp | None:
    """The ramp a phase pattern (``[row][column]``, rad, over the whole array) shows across the spot (``None``: the spot lies
    off the array). Each pixel of the spot's box (every s-th row and column beyond ``cfg.max_spot_pixels``) is weighted by the
    irradiance at its centre. Its steps to the next pixel along +u (column + 1) and along +v (row - 1; the edge pixels: the
    step from the previous one), wrapped into ``[-pi, pi]``, average to the ramp's ``(g_u, g_v)``; the pattern less the ramp,
    wrapped about its weighted mean (taken about the pixel nearest the spot's centre, so it wraps once), gives ``phase0`` and
    the ``residual``. A pattern one pixel wide along an axis shows no ramp along it."""

    box = _spot_box(spot, pixel_count, pitch_mm)
    if box is None:
        return None
    nx, ny = pixel_count
    c0, c1, r0, r1 = box
    width, height = c1 - c0 + 1, r1 - r0 + 1
    stride = _spot_stride(width, height, cfg.max_spot_pixels)
    # Centre the sampled grid in the box. A single sample should not be taken at the far corner of a Gaussian.
    columns = np.arange(c0 + (width - 1) % stride // 2, c1 + 1, stride)
    rows = np.arange(r0 + (height - 1) % stride // 2, r1 + 1, stride)
    u, v = pixel_centers(columns[None, :], rows[:, None], pixel_count, pitch_mm)
    u, v = np.broadcast_to(u, (rows.size, columns.size)), np.broadcast_to(v, (rows.size, columns.size))
    weight = spot_irradiance(spot, u - spot.u0, v - spot.v0, normalize_samples=stride > 1)
    total = _weighted_total(weight)
    phi = phase[np.ix_(rows, columns)]
    if nx > 1:
        ahead = columns < nx - 1
        step_u = wrap_phase(phase[np.ix_(rows, np.where(ahead, columns + 1, columns - 1))] - phi) * np.where(ahead, 1.0, -1.0)[None, :]
        g_u = _weighted_total(weight * step_u) / (total * pitch_mm[0])
    else:
        g_u = 0.0
    if ny > 1:
        above = rows > 0
        step_v = wrap_phase(phase[np.ix_(np.where(above, rows - 1, rows + 1), columns)] - phi) * np.where(above, 1.0, -1.0)[:, None]
        g_v = _weighted_total(weight * step_v) / (total * pitch_mm[1])
    else:
        g_v = 0.0
    rest = phi - g_u * u - g_v * v
    centre = np.unravel_index(int(np.argmax(weight)), weight.shape)
    reference = float(rest[centre])
    phase0 = reference + _weighted_total(weight * wrap_phase(rest - reference)) / total
    deviation = wrap_phase(rest - phase0)
    residual = math.sqrt(max(_weighted_total(weight * (deviation * deviation)) / total, 0.0))
    return PhaseRamp(g_u, g_v, float(wrap_phase(np.array(phase0))), residual, width * height, weight.size, stride)


def modulated_basis(d: Array, axis: Array, zero_tol: float) -> tuple[Array, Array, NDArray[np.bool_]]:
    """Per ray (rows of ``d``): ``(a_t, b_t, ok)``, the unit field direction across the ray nearest the in-plane modulated
    ``axis`` (``axis - (axis . d) d``, normalized: the field a uniaxial layer of that axis retards) and ``d x a_t`` (the field
    perpendicular to the axis: not modulated), a right-handed transverse basis about ``d``; ``ok`` false where the ray runs
    along the axis (no such direction: grazing incidence)."""

    d = np.asarray(d, dtype=np.float64)
    along = dot(d, np.asarray(axis, dtype=np.float64)[None, :])
    a_t, ok = normalize(np.asarray(axis, dtype=np.float64)[None, :] - along[:, None] * d, zero_tol)
    return a_t, cross(d, a_t), ok


__all__ = ["CELLS_PER_RADIUS", "DEG_TO_RAD", "JONES_FIELDS", "JonesLevels", "ModulatorResponseG", "PhaseRamp", "PixelRoi", "RESPONSE_WAVELENGTH_REL_TOL",
           "SPOT_EXTENT_RADII", "Spot", "SubpixelFieldG", "SubpixelTrace", "beam_spot", "binary_shares", "box_spot", "crop", "dmd_normals", "field_gains", "footprint_pixels", "illuminated_roi",
           "in_plane_axis", "level_jones", "level_phases", "levels_problem", "modulated_basis", "pattern_jones", "pattern_phases", "phase_ramp", "pixel_centers",
           "pixel_values", "response_at", "spot_irradiance", "spot_value", "state_shares", "subpixel_at", "subpixel_jones", "subpixel_offsets", "subpixel_problem",
           "subpixel_trace", "tilted_normal", "weighted_share", "wrap_phase"]
