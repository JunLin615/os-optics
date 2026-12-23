"""Spatial light modulators: the ``MODULATOR`` optical model kind and the drive pattern a placed device shows.

One model kind describes a pixelated programmable plane for a declared device (a Project ``custom_part``) and for a
catalog product alike: the physics never depends on where the model came from, only its ``status`` and the provenance
of its response tables do. The device definition (``ModulatorModelV1``) carries the pixel grid, the active-face frame,
the mechanical datum and the response; the placed component carries its pose and the pattern it shows
(``ModulatorPatternV1`` on ``OpticalComponentInstanceV1.modulator_pattern``).

Mechanisms (``mechanism``):

* ``LCOS_PHASE``: a reflective liquid-crystal-on-silicon phase modulator. The component of the incident field along the
  modulated polarization axis is reflected with the pixel's phase (and relative amplitude, when the response states one);
  the orthogonal component is reflected without modulation, unless a ``TABLE`` response states each level's whole
  reflection matrix (below).
* ``DMD_BINARY_TILT``: a digital micromirror array. Every mirror is tilted to its ``on_tilt_deg`` (pattern value 1) or
  ``off_tilt_deg`` (pattern value 0) about the in-plane tilt axis.

Frame and pixel conventions (the element frame of the model is the active-face frame):

* The origin is the centre of the pixel array; +Z is the outward normal of the active face, so light arrives from the
  +Z side (light from the -Z side meets the back of the device and is blocked).
* Pixel arrays are ``[row][column]``. Column ``c`` (``0 .. Nx-1``) is centred at ``x = (c - (Nx - 1) / 2) * pitch_x``
  and row ``r`` (``0 .. Ny-1``) at ``y = ((Ny - 1) / 2 - r) * pitch_y``: seen from +Z with +Y up, pixel ``(0, 0)`` is the
  top-left pixel and rows run downward (the usual image layout). Which physical corner of a product is pixel ``(0, 0)``
  follows from the component pose; a device-side flip of the displayed image is part of the pattern a user loads.
* Phase: the reflected field of a pixel is multiplied by ``amplitude * exp(+i phase)`` (time dependence ``exp(-i w t)``,
  so a positive phase is a longer optical path). A phase that increases along +X adds ``d(phase)/dx`` to the reflected
  field's tangential wave vector along +X: a blazed ramp rising along +X steers its first order toward +X.
* Tilt: a mirror tilt ``t`` turns the mirror normal from +Z by ``t`` about the tilt axis (the unit vector in the plane at
  ``tilt_axis_angle_deg`` from +X toward +Y), right-handed: a positive tilt about +Y turns the normal toward +X.
* Polarization: ``modulated_polarization_angle_deg`` is the in-plane direction of the modulated linear polarization,
  from +X toward +Y.
* Reflection matrix (``TabulatedPhaseResponseV1``): across the incident ray, ``a`` is the unit field direction nearest
  the modulated axis and ``b = d x a`` (``d`` the incident direction; at normal incidence ``a`` is the modulated axis). A
  pixel at drive level ``g`` maps the incident field ``(E_a, E_b)`` to ``sqrt(reflectance) * M_g (E_a, E_b)``, components
  along the directions an ideal metal mirror reflects ``a`` and ``b`` into, so every element is relative to an ideal mirror
  scaled by ``sqrt(reflectance)``. ``M_g = [[A_g exp(i (phi_g + psi_g)), C^ab_g], [C^ba_g, B_g exp(i psi_g)]]``:
  ``A_g`` / ``phi_g`` are ``amplitude`` / ``phase_rad`` (the a-a element, its phase relative to the b-b element's),
  ``B_g`` / ``psi_g`` ``orthogonal_amplitude`` / ``orthogonal_phase_rad`` and ``C^ab_g`` / ``C^ba_g`` the coupling
  elements ``coupling_ab_amplitude exp(i coupling_ab_phase_rad)`` (the ``a`` field reflected from the incident ``b``) and
  ``coupling_ba_...`` (the ``b`` field from the incident ``a``); ``psi_g`` and the coupling phases are relative to the
  ideal mirror. Absent, ``A = B = 1``, ``psi = 0`` and ``C = 0``: the ideal thin element (the orthogonal axis reflected
  unmodulated). Each ``M_g`` is passive: its largest singular value (the most power it reflects of any unit incident
  polarization, in field units) is at most ``1 + JONES_PASSIVITY_TOL``.

Sub-pixel field (``SubpixelFieldV1``, the ``subpixel_fields`` of an ``LCOS_PHASE`` pattern): the reflected field a
pattern produces, stated finer than one pixel at one wavelength by a model that resolves the cell (fringing fields and
lateral director elasticity smooth the phase across a pixel boundary). ``oversampling`` ``(s_x, s_y)`` samples per pixel
tile each pixel's active aperture (below: ``a = pitch sqrt(fill_factor)`` per axis) in ``s_x x s_y`` equal sub-apertures.
Sample ``(i, j)`` of pixel ``(r, c)`` is entry ``[r s_y + i][c s_x + j]`` of a NumPy ``.npy`` array beside the Project,
bound by the SHA-256 of its bytes, centred at ``x = x_c + ((j + 1/2) / s_x - 1/2) a_x`` and ``y = y_r + (1/2 - (i + 1/2) /
s_y) a_y`` (``x_c``, ``y_r`` the pixel's centre): sample columns run along +X and sample rows along -Y, as the pixels do. At
fill factor 1 the sub-apertures are those of the pitch cell; the gaps of a smaller fill factor stay dark. The array is
complex (or real), of shape ``(rows s_y, columns s_x)``: each sample's a-a element, its modulus at most ``1 +
JONES_PASSIVITY_TOL``, the b axis reflected unmodulated; or of shape ``(rows s_y, columns s_x, 2, 2)``: each sample's whole
matrix ``[[aa, ab], [ba, bb]]``, passive as ``M_g`` is. Elements are relative to an ideal mirror scaled by
``sqrt(reflectance)``, as ``M_g``'s are. Where a field is stated at the light's wavelength it replaces the pattern's
per-pixel matrices: the pattern still states what the device shows, and the field must be the one it produces there. The
a-a form needs a response at that wavelength that states no reflection matrix (with one, state each sample's whole
matrix).

Pixel fill: ``fill_factor`` is the area fraction of a pixel that modulates (an LCOS pixel electrode, a DMD mirror); its
active aperture is a rectangle of the pixel's aspect ratio centred on the pixel. Light on the gaps is not delivered by
the model.

Power: ``reflectance`` (``mirror_reflectance`` for a DMD) is the power fraction the active apertures reflect into the
modelled field. Without it, powers behind the device are relative (to the light the model delivers) and absolute
powers carry an upper bound instead of a value.

Hash evolution: every field added here later is optional with a ``None`` default.
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from collections.abc import Sequence
from typing import Annotated, ClassVar, Literal

from pydantic import Field, StringConstraints, model_validator

from ..base import OmitAbsentFields, StrictContractModel
from ..common.decimal_string import OpticalDecimal
from ..common.geometry import PoseV1
from .enums import FactStatus


#: The decimal context of every comparison here (the catalog's own ``DECIMAL_CONTEXT``).
DECIMAL_CONTEXT = Context(prec=28, rounding=ROUND_HALF_EVEN)
#: The most pixels a modulator has along either axis.
MAX_MODULATOR_PIXELS_PER_AXIS = 8192
#: The most drive levels a modulator distinguishes (16-bit drive).
MAX_MODULATOR_LEVELS = 65536
#: The most wavelengths one LCOS model states a phase response for.
MAX_MODULATOR_RESPONSES = 64
#: A stated reflection matrix of a level may exceed passivity by this much in its largest singular value (a field gain):
#: elements given on a 1e-9 decimal grid (``os-optics-lc``'s tables) round a passive matrix to within a few 1e-9 of it.
JONES_PASSIVITY_TOL = 1e-8
#: The most samples per pixel a sub-pixel field states along either axis (``SubpixelFieldV1.oversampling``).
MAX_SUBPIXEL_OVERSAMPLING = 16
#: The optional per-level fields of a ``TABLE`` response that state the rest of its reflection matrix (module docstring).
JONES_RESPONSE_FIELDS = ("orthogonal_amplitude", "orthogonal_phase_rad", "coupling_ab_amplitude", "coupling_ab_phase_rad",
                         "coupling_ba_amplitude", "coupling_ba_phase_rad")

ModulatorSha256 = Annotated[str, StringConstraints(strict=True, pattern=r"^[0-9a-f]{64}$")]
ModulatorFileName = Annotated[
    str,
    StringConstraints(strict=True, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}\.npy$"),
    Field(description="Bare file name of a NumPy .npy array beside the Project (letters, digits, '.', '_', '-')."),
]
ModulatorSourceText = Annotated[
    str,
    StringConstraints(strict=True, min_length=1, max_length=500, pattern=r"^[ -~]*[!-~][ -~]*$"),
    Field(description="Where a response comes from (printable ASCII, at most 500 characters)."),
]
#: How a response table is established.
ResponseDataKind = Literal["MEASURED", "DATASHEET", "INDEPENDENTLY_COMPUTED", "ASSUMED"]


def _decimal(value: str) -> Decimal:
    with localcontext(DECIMAL_CONTEXT):
        return Decimal(value)


class LinearPhaseResponseV1(StrictContractModel):
    """An ideal LCOS response at one wavelength: drive level ``g`` (``0 .. levels - 1``) gives
    ``phase = stroke_rad * g / levels`` with unit amplitude. ``stroke_rad`` may be negative (phase falling with level);
    a 2 pi calibration over 256 levels is ``levels = 256``, ``stroke_rad = 6.283185307179586``."""

    kind: Literal["LINEAR"] = "LINEAR"
    wavelength_nm: OpticalDecimal
    levels: int = Field(ge=2, le=MAX_MODULATOR_LEVELS)
    stroke_rad: OpticalDecimal
    data_kind: ResponseDataKind
    source: ModulatorSourceText | None = None

    @model_validator(mode="after")
    def _check(self) -> LinearPhaseResponseV1:
        if _decimal(self.wavelength_nm) <= 0:
            raise ValueError("a phase response's wavelength_nm must be positive")
        if _decimal(self.stroke_rad) == 0:
            raise ValueError("a LINEAR phase response's stroke_rad must not be zero")
        return self


class TabulatedPhaseResponseV1(OmitAbsentFields, StrictContractModel):
    """A tabulated LCOS response at one wavelength (a measured or computed look-up table): entry ``g`` of ``phase_rad``
    is the phase of drive level ``g`` (``levels = len(phase_rad)``); ``amplitude`` (same length, each in ``[0, 1]``) is
    the relative field amplitude of the modulated component, unit when absent.

    The rest of each level's reflection matrix ``M_g`` (module docstring) may be stated too, one entry per level each:
    ``orthogonal_amplitude`` (in ``[0, 1]``; absent: 1) and ``orthogonal_phase_rad`` (absent: 0) the b-b element,
    ``coupling_ab_amplitude`` with ``coupling_ab_phase_rad`` and ``coupling_ba_amplitude`` with ``coupling_ba_phase_rad``
    (amplitudes in ``[0, 1]``, each pair stated together; absent: 0) the coupling elements. ``phase_rad`` stays the a-a
    phase relative to the b-b element. Every stated level's matrix is passive (``JONES_PASSIVITY_TOL``). A response without
    them is the ideal thin element and keeps its exact earlier payload and hash."""

    _omit_when_none: ClassVar[tuple[str, ...]] = JONES_RESPONSE_FIELDS

    kind: Literal["TABLE"] = "TABLE"
    wavelength_nm: OpticalDecimal
    phase_rad: tuple[OpticalDecimal, ...] = Field(min_length=2, max_length=MAX_MODULATOR_LEVELS)
    amplitude: tuple[OpticalDecimal, ...] | None = Field(None, min_length=2, max_length=MAX_MODULATOR_LEVELS)
    data_kind: ResponseDataKind
    source: ModulatorSourceText | None = None
    orthogonal_amplitude: tuple[OpticalDecimal, ...] | None = Field(None, min_length=2, max_length=MAX_MODULATOR_LEVELS)
    orthogonal_phase_rad: tuple[OpticalDecimal, ...] | None = Field(None, min_length=2, max_length=MAX_MODULATOR_LEVELS)
    coupling_ab_amplitude: tuple[OpticalDecimal, ...] | None = Field(None, min_length=2, max_length=MAX_MODULATOR_LEVELS)
    coupling_ab_phase_rad: tuple[OpticalDecimal, ...] | None = Field(None, min_length=2, max_length=MAX_MODULATOR_LEVELS)
    coupling_ba_amplitude: tuple[OpticalDecimal, ...] | None = Field(None, min_length=2, max_length=MAX_MODULATOR_LEVELS)
    coupling_ba_phase_rad: tuple[OpticalDecimal, ...] | None = Field(None, min_length=2, max_length=MAX_MODULATOR_LEVELS)

    @model_validator(mode="after")
    def _check(self) -> TabulatedPhaseResponseV1:
        if _decimal(self.wavelength_nm) <= 0:
            raise ValueError("a phase response's wavelength_nm must be positive")
        if self.amplitude is not None:
            if len(self.amplitude) != len(self.phase_rad):
                raise ValueError("a TABLE phase response has one amplitude per phase entry")
            if any(not 0 <= _decimal(a) <= 1 for a in self.amplitude):
                raise ValueError("a TABLE phase response's amplitudes lie in [0, 1]")
        for name in JONES_RESPONSE_FIELDS:
            values = getattr(self, name)
            if values is None:
                continue
            if len(values) != len(self.phase_rad):
                raise ValueError(f"a TABLE phase response has one {name} per phase entry")
            if name.endswith("_amplitude") and any(not 0 <= _decimal(a) <= 1 for a in values):
                raise ValueError(f"a TABLE phase response's {name} entries lie in [0, 1]")
        for pair in ("coupling_ab", "coupling_ba"):
            if (getattr(self, f"{pair}_amplitude") is None) != (getattr(self, f"{pair}_phase_rad") is None):
                raise ValueError(f"a TABLE phase response states {pair}_amplitude and {pair}_phase_rad together")
        if self.states_jones:
            for level, gain in enumerate(self.largest_field_gains()):
                if gain > 1.0 + JONES_PASSIVITY_TOL:
                    raise ValueError(f"a TABLE phase response's reflection matrix is passive: level {level} reflects up to "
                                     f"{gain:.12g} of the field (its largest singular value), above 1")
        return self

    @property
    def levels(self) -> int:
        return len(self.phase_rad)

    @property
    def states_jones(self) -> bool:
        """Whether the response states any element of the reflection matrix beyond the a-a one."""

        return any(getattr(self, name) is not None for name in JONES_RESPONSE_FIELDS)

    def largest_field_gains(self) -> tuple[float, ...]:
        """Per level, the largest singular value of ``M_g`` (``jones_largest_field_gains``)."""

        def floats(values: tuple[str, ...] | None) -> tuple[float, ...] | None:
            return None if values is None else tuple(float(v) for v in values)

        return jones_largest_field_gains(floats(self.phase_rad), floats(self.amplitude), floats(self.orthogonal_amplitude),  # type: ignore[arg-type]
                                         floats(self.orthogonal_phase_rad), floats(self.coupling_ab_amplitude),
                                         floats(self.coupling_ab_phase_rad), floats(self.coupling_ba_amplitude),
                                         floats(self.coupling_ba_phase_rad))


def jones_largest_field_gains(phase_rad: Sequence[float], amplitude: Sequence[float] | None, orthogonal_amplitude: Sequence[float] | None,
                              orthogonal_phase_rad: Sequence[float] | None, coupling_ab_amplitude: Sequence[float] | None,
                              coupling_ab_phase_rad: Sequence[float] | None, coupling_ba_amplitude: Sequence[float] | None,
                              coupling_ba_phase_rad: Sequence[float] | None) -> tuple[float, ...]:
    """Per level, the largest singular value of the reflection matrix ``M_g`` (module docstring; an absent sequence takes
    its default). For nearly equal singular values compute the gap between their squares from the row Gram matrix. Its diagonal
    entries are the row powers p and q. Only the magnitude of the off-diagonal entry matters, so omit its common phase."""

    n = len(phase_rad)

    def given(values: Sequence[float] | None, default: float) -> Sequence[float]:
        return [default] * n if values is None else values

    a, b = given(amplitude, 1.0), given(orthogonal_amplitude, 1.0)
    psi = given(orthogonal_phase_rad, 0.0)
    cab, xab = given(coupling_ab_amplitude, 0.0), given(coupling_ab_phase_rad, 0.0)
    cba, xba = given(coupling_ba_amplitude, 0.0), given(coupling_ba_phase_rad, 0.0)
    gains = []
    for g in range(n):
        p = a[g] * a[g] + cab[g] * cab[g]
        q = cba[g] * cba[g] + b[g] * b[g]
        angle = phase_rad[g] + 2.0 * psi[g] - xab[g] - xba[g]
        real = a[g] * cba[g] * math.cos(angle) + cab[g] * b[g]
        imag = a[g] * cba[g] * math.sin(angle)
        gap = math.hypot(p - q, 2.0 * real, 2.0 * imag)
        gains.append(math.sqrt(0.5 * (p + q + gap)))
    return tuple(gains)


PhaseResponseV1 = Annotated[LinearPhaseResponseV1 | TabulatedPhaseResponseV1, Field(discriminator="kind")]


class ModulatorModelV1(StrictContractModel):
    """A pixelated programmable reflecting plane in ``z = 0`` of its element frame (the active-face frame; see the module
    docstring for the frame, pixel, phase, tilt and polarization conventions). The component's pose places it.

    Grid: ``pixel_count`` is ``[columns, rows]`` (along X, along Y), ``pitch_mm`` ``[x, y]``, ``fill_factor`` the active
    area fraction of a pixel. The pixel array is the clear aperture; ``edge_half_widths_mm`` (the device face, at least
    the array) blocks light between the array and the edge, and light beyond the edge passes by. Absent, the edge is the
    array. ``mechanical_datum``: the pose of the device's mechanical reference frame (the housing datum its drawings and
    CAD use) in the active-face frame, when stated.

    ``LCOS_PHASE`` states ``modulated_polarization_angle_deg`` and may state ``phase_responses`` (one per wavelength;
    a pattern of drive levels needs the response at the light's wavelength, a pattern of phases needs none) and
    ``reflectance``. ``DMD_BINARY_TILT`` states ``on_tilt_deg``, ``off_tilt_deg``, ``tilt_axis_angle_deg`` and may
    state ``mirror_reflectance``. Fields of the other mechanism stay unset.
    """

    model_kind: Literal["MODULATOR"] = "MODULATOR"
    model_version: Literal["1"] = "1"
    mechanism: Literal["LCOS_PHASE", "DMD_BINARY_TILT"]
    pixel_count: tuple[int, int]
    pitch_mm: tuple[OpticalDecimal, OpticalDecimal]
    fill_factor: OpticalDecimal
    edge_half_widths_mm: tuple[OpticalDecimal, OpticalDecimal] | None = None
    mechanical_datum: PoseV1 | None = None
    modulated_polarization_angle_deg: OpticalDecimal | None = None
    phase_responses: tuple[PhaseResponseV1, ...] | None = Field(None, min_length=1, max_length=MAX_MODULATOR_RESPONSES)
    reflectance: OpticalDecimal | None = None
    on_tilt_deg: OpticalDecimal | None = None
    off_tilt_deg: OpticalDecimal | None = None
    tilt_axis_angle_deg: OpticalDecimal | None = None
    mirror_reflectance: OpticalDecimal | None = None
    plane_z_mm: OpticalDecimal = "0"
    status: FactStatus

    @model_validator(mode="after")
    def _consistent(self) -> ModulatorModelV1:
        if _decimal(self.plane_z_mm) != 0:
            raise ValueError("a modulator lies in its frame's z = 0 plane: plane_z_mm is 0 (place the component at the plane)")
        if not all(1 <= n <= MAX_MODULATOR_PIXELS_PER_AXIS for n in self.pixel_count):
            raise ValueError(f"a modulator has 1 to {MAX_MODULATOR_PIXELS_PER_AXIS} pixels along each axis")
        if any(_decimal(p) <= 0 for p in self.pitch_mm):
            raise ValueError("a modulator's pitch_mm is positive along both axes")
        if not 0 < _decimal(self.fill_factor) <= 1:
            raise ValueError("a modulator's fill_factor lies in (0, 1]")
        if self.edge_half_widths_mm is not None:
            for edge, pitch, count in zip(self.edge_half_widths_mm, self.pitch_mm, self.pixel_count):
                if _decimal(edge) * 2 < _decimal(pitch) * count:
                    raise ValueError("a modulator's edge_half_widths_mm hold the whole pixel array")
        lcos = ("modulated_polarization_angle_deg", "phase_responses", "reflectance")
        dmd = ("on_tilt_deg", "off_tilt_deg", "tilt_axis_angle_deg", "mirror_reflectance")
        own, other = (lcos, dmd) if self.mechanism == "LCOS_PHASE" else (dmd, lcos)
        stray = [name for name in other if getattr(self, name) is not None]
        if stray:
            raise ValueError(f"a {self.mechanism} modulator leaves {', '.join(stray)} unset")
        if self.mechanism == "LCOS_PHASE":
            if self.modulated_polarization_angle_deg is None:
                raise ValueError("an LCOS_PHASE modulator states modulated_polarization_angle_deg")
            waves = [_decimal(r.wavelength_nm) for r in self.phase_responses or ()]
            if len(set(waves)) != len(waves):
                raise ValueError("an LCOS_PHASE modulator states one phase response per wavelength")
        else:
            missing = [name for name in own[:3] if getattr(self, name) is None]
            if missing:
                raise ValueError(f"a DMD_BINARY_TILT modulator states {', '.join(missing)}")
            if _decimal(self.on_tilt_deg) == _decimal(self.off_tilt_deg):  # type: ignore[arg-type]
                raise ValueError("a DMD_BINARY_TILT modulator's on and off tilts differ")
        for name in ("reflectance", "mirror_reflectance"):
            value = getattr(self, name)
            if value is not None and not 0 < _decimal(value) <= 1:
                raise ValueError(f"a modulator's {name} lies in (0, 1]")
        return self

    @property
    def is_rotationally_symmetric(self) -> bool:
        """A pixel array is never rotationally symmetric about local Z (its rows and columns are in-plane axes)."""

        return False

    def response_at(self, wavelength_nm: Decimal) -> LinearPhaseResponseV1 | TabulatedPhaseResponseV1 | None:
        """The phase response stated for exactly this wavelength (``None``: none)."""

        return next((r for r in self.phase_responses or () if _decimal(r.wavelength_nm) == wavelength_nm), None)

    def material_ids(self) -> tuple[str, ...]:
        return ()

    def coating_ids(self) -> tuple[str, ...]:
        return ()


class SubpixelFieldV1(StrictContractModel):
    """The reflected field of an ``LCOS_PHASE`` pattern at ``wavelength_nm``, ``oversampling`` ``(s_x, s_y)`` samples per
    pixel (each 1 to ``MAX_SUBPIXEL_OVERSAMPLING``), in a NumPy ``.npy`` file beside the Project (``file_name``) bound by
    the SHA-256 of its bytes (module docstring, sub-pixel field: the sample positions, the two array shapes and their
    passivity). ``data_kind`` / ``source``: how the field is established and where it comes from (a liquid-crystal cell
    calculation such as os-optics-lc's)."""

    wavelength_nm: OpticalDecimal
    oversampling: tuple[int, int]
    file_name: ModulatorFileName
    sha256: ModulatorSha256
    data_kind: ResponseDataKind
    source: ModulatorSourceText | None = None

    @model_validator(mode="after")
    def _check(self) -> SubpixelFieldV1:
        if _decimal(self.wavelength_nm) <= 0:
            raise ValueError("a sub-pixel field's wavelength_nm must be positive")
        if not all(1 <= s <= MAX_SUBPIXEL_OVERSAMPLING for s in self.oversampling):
            raise ValueError(f"a sub-pixel field states 1 to {MAX_SUBPIXEL_OVERSAMPLING} samples per pixel along each axis")
        return self


def _check_subpixel_fields(content: str, fields: tuple[SubpixelFieldV1, ...] | None) -> None:
    if fields is None:
        return
    if content == "BINARY":
        raise ValueError("a BINARY pattern (a micromirror array) states no subpixel_fields: they are an LCOS_PHASE pattern's")
    waves = [_decimal(f.wavelength_nm) for f in fields]
    if len(set(waves)) != len(waves):
        raise ValueError("a pattern states one sub-pixel field per wavelength")


class UniformPatternV1(OmitAbsentFields, StrictContractModel):
    """Every pixel shows ``value``: a phase in rad (``PHASE_RAD``), a drive level (``LEVELS``, an integer) or a mirror
    state (``BINARY``, 0 or 1). ``subpixel_fields``: the field it produces finer than one pixel, one per wavelength
    (``SubpixelFieldV1``; absent: the per-pixel model, and the pattern keeps its exact earlier payload and hash)."""

    _omit_when_none: ClassVar[tuple[str, ...]] = ("subpixel_fields",)

    kind: Literal["UNIFORM"] = "UNIFORM"
    content: Literal["PHASE_RAD", "LEVELS", "BINARY"]
    value: OpticalDecimal
    subpixel_fields: tuple[SubpixelFieldV1, ...] | None = Field(None, min_length=1, max_length=MAX_MODULATOR_RESPONSES)

    @model_validator(mode="after")
    def _check(self) -> UniformPatternV1:
        value = _decimal(self.value)
        if self.content == "LEVELS" and (value != value.to_integral_value() or value < 0):
            raise ValueError("a uniform LEVELS pattern shows a non-negative integer level")
        if self.content == "BINARY" and value not in (0, 1):
            raise ValueError("a uniform BINARY pattern shows 0 or 1")
        _check_subpixel_fields(self.content, self.subpixel_fields)
        return self


class FilePatternV1(OmitAbsentFields, StrictContractModel):
    """A pattern array in a NumPy ``.npy`` file beside the Project (``file_name``), bound by the SHA-256 of its bytes:
    shape ``[rows][columns]`` of the device's ``pixel_count``; floating point phases in rad (``PHASE_RAD``), integer
    drive levels (``LEVELS``) or 0/1 mirror states (``BINARY``). A file with another hash or shape is refused.
    ``subpixel_fields`` as for ``UniformPatternV1``."""

    _omit_when_none: ClassVar[tuple[str, ...]] = ("subpixel_fields",)

    kind: Literal["FILE"] = "FILE"
    content: Literal["PHASE_RAD", "LEVELS", "BINARY"]
    file_name: ModulatorFileName
    sha256: ModulatorSha256
    subpixel_fields: tuple[SubpixelFieldV1, ...] | None = Field(None, min_length=1, max_length=MAX_MODULATOR_RESPONSES)

    @model_validator(mode="after")
    def _check(self) -> FilePatternV1:
        _check_subpixel_fields(self.content, self.subpixel_fields)
        return self


ModulatorPatternV1 = Annotated[UniformPatternV1 | FilePatternV1, Field(discriminator="kind")]

#: The pattern contents each mechanism shows.
PATTERN_CONTENTS_BY_MECHANISM: dict[str, frozenset[str]] = {
    "LCOS_PHASE": frozenset({"PHASE_RAD", "LEVELS"}),
    "DMD_BINARY_TILT": frozenset({"BINARY"}),
}



def pattern_problem(model: ModulatorModelV1, pattern: UniformPatternV1 | FilePatternV1) -> str | None:
    """Why ``model`` cannot show ``pattern`` without looking at the light (``None``: it can): the pattern's content must be
    one the mechanism shows (``PATTERN_CONTENTS_BY_MECHANISM``), and a pattern of drive levels needs a model that states a
    phase response (the response at the light's wavelength, and a file's values, are checked when the design is lowered)."""

    allowed = PATTERN_CONTENTS_BY_MECHANISM[model.mechanism]
    if pattern.content not in allowed:
        return f"a {model.mechanism} modulator shows {' or '.join(sorted(allowed))} patterns, not {pattern.content}"
    if pattern.content == "LEVELS" and not model.phase_responses:
        return "a LEVELS pattern needs a modulator that states phase_responses (the phase of each drive level)"
    return None


__all__ = [
    "FilePatternV1",
    "JONES_PASSIVITY_TOL",
    "JONES_RESPONSE_FIELDS",
    "LinearPhaseResponseV1",
    "MAX_MODULATOR_LEVELS",
    "MAX_MODULATOR_PIXELS_PER_AXIS",
    "MAX_MODULATOR_RESPONSES",
    "MAX_SUBPIXEL_OVERSAMPLING",
    "ModulatorModelV1",
    "ModulatorPatternV1",
    "PATTERN_CONTENTS_BY_MECHANISM",
    "PhaseResponseV1",
    "ResponseDataKind",
    "SubpixelFieldV1",
    "TabulatedPhaseResponseV1",
    "UniformPatternV1",
    "jones_largest_field_gains",
    "pattern_problem",
]
