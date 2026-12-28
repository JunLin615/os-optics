"""Read a sequential .seq prescription with explicit circular apertures: lenses, mirrors, decentres and tilts.

``ADE`` and ``BDE`` are left-handed about X and Y, ``CDE`` is right-handed about Z; the decentres come before them. The type of
the decentre says what the rows after the surface see (``_Surface.stand``)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation

from .._vendor.shared_contracts.design_catalog.material_physics import AIR_MODEL_BAND_NM, STANDARD_PRESSURE_PA, STANDARD_TEMPERATURE_C
from . import ir
from .csv_table import MATERIAL_ID_MAX, MATERIAL_ID_PATTERN, NUMBER_MAX, NUMBER_MIN, NUMBER_PATTERN
from .errors import ImportWarning, PrescriptionErrorCode as E, SourceLocation, refuse
from .moves import Move, RowFrames
from .radial_phase import radial_phase

FORMAT_ID = ".seq"
# SO uses a large positive spacing in lens units as an alternative to the INF spelling.
_INFINITE_OBJECT_SPACING = Decimal('1e10')
_UNITS = {"M": "mm", "MM": "mm", "C": "cm", "CM": "cm", "I": "in", "IN": "in"}
_TOKEN = re.compile(r'''"[^"\n]*"|'[^'\n]*'|![^\n]*|[^\s"'!;&]+|[;&]|["']''')
_GLOBALS = {"LEN", "TITLE", "DIM", "RDM", "EPD", "NAO", "FNO", "WL", "REF", "WTW", "TEM", "INI",
            "XAN", "YAN", "XOB", "YOB", "WTF", "VUX", "VLX", "VUY", "VLY"}
_ASPHERES = tuple("ABCDEFGH")  # A is r^4, H is r^18
_DECENTRES = ("XDE", "YDE", "ZDE")
_TILTS = ("ADE", "BDE", "CDE")
#: Decentre and return; bend; reverse decentre. Without one the rows after the surface keep its frame.
_DECENTRE_TYPES = ("DAR", "BEN", "REV")
#: A rectangular aperture by its half widths, and the decentre of the clear aperture on the surface.
_SECTION = ("REX", "REY", "ADX", "ADY")
_PHASE = {"DIF", "HCT", "HOR", "HWL", "HCO"}
_FLAGS = {"STO", "SPH", "CON", "ASP", *_DECENTRE_TYPES}


@dataclass(frozen=True)
class _Command:
    key: str
    args: tuple[str, ...]
    location: SourceLocation

    def expect(self, *counts: int) -> None:
        if len(self.args) not in counts:
            raise refuse(E.ROW_INVALID, f"{self.key} expects {' or '.join(map(str, counts))} arguments", self.location)

    def number(self, token: str) -> Decimal:
        if NUMBER_PATTERN.fullmatch(token):
            try:
                value = Decimal(token)
                if value == 0 or NUMBER_MIN <= value.copy_abs() <= NUMBER_MAX:
                    return value
            except InvalidOperation:
                pass
        raise refuse(E.VALUE_INVALID, f"{self.key} requires a finite decimal, got {token!r}", self.location)

    def numbers(self) -> tuple[Decimal, ...]:
        if not self.args:
            raise refuse(E.FIELD_MISSING, f"{self.key} needs at least one value", self.location)
        return tuple(self.number(t) for t in self.args)

    def scalar(self) -> Decimal:
        self.expect(1)
        return self.number(self.args[0])

    def unsupported(self, reason: str):
        return refuse(E.UNSUPPORTED_FEATURE, f"{self.key}: {reason}", self.location)


def _commands(text: str) -> Iterator[_Command]:
    tokens: list[str] = []
    start = 0
    continued = False
    for line, raw in enumerate(text.removeprefix('\ufeff').splitlines(), 1):
        parts = [m.group() for m in _TOKEN.finditer(raw)]
        if parts and parts[-1].startswith('!'):
            parts.pop()
        if not parts:
            continue
        continued = parts[-1] == '&'
        if continued:
            parts.pop()
        else:
            parts.append(';')
        for part in parts:
            if part == ';':
                if tokens:
                    yield _Command(tokens[0].upper(), tuple(tokens[1:]), SourceLocation(row=start, column=tokens[0]))
                    tokens.clear()
            elif part in ('"', "'", '&'):
                raise refuse(E.TEXT_INVALID, 'Unterminated quotation or misplaced continuation', SourceLocation(row=line))
            else:
                if not tokens:
                    start = line
                tokens.append(part[1:-1] if part.startswith(('"', "'")) else part)
    if continued:
        raise refuse(E.TEXT_INVALID, 'Missing continuation at end of file', SourceLocation(row=start))


def _add(table: dict[str, _Command], cmd: _Command, key: str | None = None) -> None:
    key = key or cmd.key
    if key in table:
        raise refuse(E.ROW_INVALID, f"Repeated {key} (first at row {table[key].location.row})", cmd.location)
    table[key] = cmd


def _medium(row: _Command, token: str, location: SourceLocation, private_names: set[str]) -> ir.MaterialRef:
    """The glass a row names as the medium after it."""

    if token == 'MIRROR' or NUMBER_PATTERN.fullmatch(token) or not MATERIAL_ID_PATTERN.fullmatch(token):
        raise row.unsupported(f'expected a named transmissive glass, got {token!r}')
    designation, separator, maker = token.rpartition('_') if token not in private_names else ('', '', token)
    if separator and (not designation or not maker):
        raise row.unsupported('a qualified glass needs both a designation and a catalog tag')
    return ir.MaterialRef(designation if separator else token, location.at('glass'), manufacturer=maker if separator else None)


@dataclass
class _Surface:
    start: _Command
    modifiers: dict[str, _Command] = field(default_factory=dict)
    phase_records: dict[str, _Command] = field(default_factory=dict)

    def phase_modifier(self, cmd: _Command) -> None:
        key = cmd.key
        if key == "HCO":
            cmd.expect(2)
            key = cmd.args[0].upper()
            if key not in {"C1", "C2", "C3", "C4"}:
                raise cmd.unsupported("expected a radial coefficient C1 through C4")
            cmd = replace(cmd, args=cmd.args[1:])
        else:
            cmd.expect(1)
            if (key == "DIF" and cmd.args[0].upper() != "DOE") or (key == "HCT" and cmd.args[0].upper() != "R"):
                raise cmd.unsupported("only DIF DOE with HCT R is supported")
        _add(self.phase_records, cmd, key)

    def phase(self, unit: str, refracting: bool) -> ir.IrDiffractive | None:
        records = self.phase_records
        if not records:
            return None
        location = next(iter(records.values())).location
        highest = max((int(k[1]) for k in records if k.startswith("C")), default=1)
        keys = tuple(f"C{i}" for i in range(1, highest + 1))
        for key in ("DIF", "HCT", "HOR", "HWL", *keys):
            if key not in records:
                raise refuse(E.FIELD_MISSING, f"radial phase needs explicit {key}", location)
        order, wave = records["HOR"], records["HWL"]
        return radial_phase(records["DIF"].location, unit, refracting, order.scalar(), order.location,
                            wave.scalar(), wave.location, 1, tuple(records[k].scalar() for k in keys))

    def modifier(self, cmd: _Command) -> None:
        key = cmd.key
        if key == 'CIR' and len(cmd.args) == 2 and cmd.args[0].upper() in {'EDG', 'HOL'}:
            key = {'EDG': 'EDGE', 'HOL': 'HOLE'}[cmd.args[0].upper()]
            cmd = _Command(key, cmd.args[1:], cmd.location)
        if key not in {'CIR', 'EDGE', 'HOLE', 'SLB', 'K', 'CUF', *_FLAGS, *_SECTION, *_ASPHERES, *_DECENTRES, *_TILTS}:
            raise cmd.unsupported('unrecognized surface instruction')
        if key in _FLAGS:
            cmd.expect(0)
        else:
            cmd.expect(1)
        _add(self.modifiers, cmd, key)

    def stand(self, frames: RowFrames, surface: ir.IrSurface | None, label: str, unit: str) -> None:
        """Put the surface (``None``: the image) where its decentre says, and leave the frame of the rows after it."""

        mods = self.modifiers
        here = [k for k in mods if k in {*_DECENTRES, *_TILTS}]
        kinds = [k for k in mods if k in _DECENTRE_TYPES]
        if len(kinds) > 1:
            raise refuse(E.ROW_INVALID, 'Give one of DAR, BEN and REV', mods[kinds[-1]].location)
        kind = kinds[0] if kinds else None
        x, y, z = (ir.to_mm(mods[k].scalar(), unit) if k in mods else Decimal(0) for k in _DECENTRES)
        a, b, c = (mods[k].scalar() if k in mods else Decimal(0) for k in _TILTS)
        move = Move(label, mods[here[0]].location if here else self.start.location, (x, y, z), (-a or a, -b or b, c))
        if kind == 'BEN' and (c or (a and b)):
            raise mods['BEN'].unsupported('a bend about one axis is read (ADE or BDE). For a compound fold write the frame of '
                                          'the next surface with its own tilts')
        if kind == 'BEN' and (surface is None or not surface.is_mirror):
            raise mods['BEN'].unsupported('only a mirror (REFL) bends the axis')
        start = frames.here
        if kind != 'REV':
            frames.move(move)
        if surface is None:
            return
        frames.place(surface)
        if kind == 'DAR':
            frames.back_to(start)
        elif kind == 'BEN':
            frames.move(move.tilts_only)
        elif kind == 'REV':
            frames.move(move.opposite)
        frames.advance(surface.thickness_mm)  # type: ignore[arg-type]

    def build(self, label: str, unit: str, radius_mode: bool, private_names: set[str], in_glass: bool,
              warnings: list[ImportWarning]) -> ir.IrSurface:
        """``in_glass``: the light arrives through glass, so this row is one of its faces."""

        row, mods = self.start, self.modifiers
        row.expect(2, 3)
        location = SourceLocation(row=row.location.row, column='S', surface=label, section='surfaces')
        token = row.args[2].upper() if len(row.args) == 3 else 'AIR'
        mirror = token == 'REFL'
        inert = token == 'AIR' and not in_glass
        phase = self.phase(unit, not mirror and not inert)
        section: dict = {}
        if 'REX' in mods or 'REY' in mods:
            if 'CIR' in mods or not ('REX' in mods and 'REY' in mods):
                raise refuse(E.ROW_INVALID, 'Give CIR, or both REX and REY', (mods.get('REX') or mods['REY']).location)
            half = tuple(ir.to_mm(mods[k].scalar(), unit) for k in ('REX', 'REY'))
            if min(half) <= 0:
                raise refuse(E.VALUE_INVALID, 'REX and REY are positive half widths', mods['REX'].location)
            section['clear_half_widths_mm'] = half
        centre = tuple(ir.to_mm(mods[k].scalar(), unit) if k in mods else Decimal(0) for k in ('ADX', 'ADY'))
        if any(centre):
            section['aperture_center_mm'] = centre
        bounded = 'CIR' in mods or 'clear_half_widths_mm' in section
        if any(centre) and not bounded:
            raise refuse(E.FIELD_MISSING, 'ADX and ADY move an aperture: give it with CIR or REX and REY', location)
        if 'clear_half_widths_mm' in section:
            clear = (half[0] ** 2 + half[1] ** 2).sqrt()
        elif 'CIR' in mods:
            clear = ir.to_mm(mods['CIR'].scalar(), unit)
            if clear <= 0:
                raise refuse(E.VALUE_INVALID, 'CIR clear radius must be positive', mods['CIR'].location)
        elif inert and 'STO' not in mods:
            clear = Decimal(0)  # a reference surface in air: it only carries a spacing or a decentre
        else:
            raise refuse(E.FIELD_MISSING, 'Give the physical clear radius with CIR (a mirror: or REX and REY) on each lens face, mirror and stop', location)
        edge = ir.to_mm(mods['EDGE'].scalar(), unit) if 'EDGE' in mods else None
        if edge is not None and edge < clear:
            raise refuse(E.EDGE_INVALID, 'CIR EDG is smaller than the clear radius', mods['EDGE'].location)
        if edge is not None and section and not mirror and not inert and edge < ir.IrSurface('', location, clear, **section).clear_reach_mm:
            raise refuse(E.EDGE_INVALID, 'CIR EDG does not reach the edge of the decentred or rectangular clear aperture', mods['EDGE'].location)
        profile = [k for k in mods if k in {'SPH', 'CON', 'ASP'}]
        if len(profile) > 1:
            raise refuse(E.ROW_INVALID, 'Conflicting surface profiles', mods[profile[-1]].location)
        value = row.number(row.args[0])
        if value and not radius_mode:
            value, exact = ir.reciprocal(value)
            if not exact:
                warnings.append(ImportWarning('CONVERSION_ROUNDED', 'Reciprocal curvature rounded to 28 digits', location))
        radius = ir.to_mm(value, unit) if value else None
        thickness = ir.to_mm(row.number(row.args[1]), unit)
        k = mods['K'].scalar() if 'K' in mods else None
        if k and (profile == ['SPH'] or radius is None):
            raise mods['K'].unsupported('nonzero conic constant needs a curved conic or asphere')
        if 'CUF' in mods and mods['CUF'].scalar() != 0:
            raise mods['CUF'].unsupported('nonzero asphere curvature offset')
        coefficients = []
        for i, key in enumerate(_ASPHERES):
            if key not in mods:
                continue
            if profile != ['ASP']:
                raise mods[key].unsupported('polynomial coefficients require ASP')
            value, exact = ir.power_to_mm(mods[key].scalar(), unit, -(3 + 2 * i))
            if not exact:
                warnings.append(ImportWarning('CONVERSION_ROUNDED', 'Asphere coefficient rounded to 28 digits', mods[key].location))
            coefficients.extend([Decimal(0)] * (i - len(coefficients)))
            coefficients.append(value)
        hole = ir.to_mm(mods['HOLE'].scalar(), unit) if 'HOLE' in mods else None
        if hole is not None and not mirror:
            raise mods['HOLE'].unsupported('only a mirror (REFL) can have a central hole')
        if hole is not None and not 0 < hole < clear:
            raise refuse(E.VALUE_INVALID, 'CIR HOL is a positive radius inside the clear radius', mods['HOLE'].location)
        if inert and bounded and 'STO' not in mods and (radius or coefficients):
            raise (mods.get('CIR') or mods['REX']).unsupported('a clear aperture on a curved surface in air. Give a plane aperture')
        material = None if mirror or token == 'AIR' else _medium(row, token, location, private_names)
        return ir.IrSurface(label, location, clear, radius_mm=radius, thickness_mm=thickness, material=material,
                            conic=k, diffractive=phase, aspheric_mm=tuple(coefficients), mechanical_semi_diameter_mm=edge,
                            is_stop='STO' in mods, is_mirror=mirror, hole_radius_mm=hole,
                            has_clear_aperture=inert and bounded, **section, comment=mods['SLB'].args[0] if 'SLB' in mods else None)


def _private_materials(commands: list[_Command]) -> tuple[ir.MaterialDefinition, ...]:
    if not commands or commands[0].key != 'PWL':
        raise refuse(E.FIELD_MISSING, 'PRV needs PWL followed by named index rows', commands[0].location if commands else None)
    wavelengths = commands[0].numbers()
    if len(wavelengths) < 2 or min(wavelengths) < AIR_MODEL_BAND_NM[0] or max(wavelengths) > AIR_MODEL_BAND_NM[1] or len(set(wavelengths)) != len(wavelengths):
        raise refuse(E.MATERIAL_INVALID, 'PWL needs distinct wavelengths in the air model range 180..100000 nm', commands[0].location)
    materials = {}
    for row in commands[1:]:
        if not MATERIAL_ID_PATTERN.fullmatch(row.key) or len(row.key) > MATERIAL_ID_MAX or row.key in materials or row.key == 'PWL':
            raise refuse(E.MATERIAL_INVALID, 'Private glass needs a unique material name of up to 64 characters', row.location)
        if not row.args or not NUMBER_PATTERN.fullmatch(row.args[0]):
            raise row.unsupported('only tabulated index rows are supported in PRV')
        indices = row.numbers()
        if len(indices) != len(wavelengths) or min(indices) < 1:
            raise refuse(E.MATERIAL_INVALID, 'Give one refractive index of at least one per PWL wavelength', row.location)
        ordered = sorted(zip(wavelengths, indices, strict=True))
        waves, values = zip(*ordered, strict=True)
        materials[row.key] = ir.MaterialDefinition(row.key, ir.TabulatedIndexDefinition(waves, values), waves[0], waves[-1],
                                                   row.location, index_reference=ir.LAW_AIR, basis='Index samples from the prescription PRV table.')
    if not materials:
        raise refuse(E.FIELD_MISSING, 'PRV needs a named refractive-index table', commands[0].location)
    return tuple(materials.values())


def read_seq(text: str, *, default_unit: str = 'mm', requested_unit: str | None = None, ignore_columns=()) -> ir.Prescription:
    """Read the supported .seq commands. Source rows count physical lines from one."""
    if not isinstance(text, str) or not text.strip():
        raise refuse(E.TEXT_INVALID, 'Give a nonempty text prescription')
    if ignore_columns:
        raise refuse(E.OPTIONS_INVALID, 'ignore_columns applies only to surface tables')
    settings: dict[str, _Command] = {}
    private: list[_Command] | None = None
    materials: tuple[ir.MaterialDefinition, ...] = ()
    obj: _Command | None = None
    image: _Surface | None = None
    rows: list[_Surface] = []
    end = False
    for cmd in _commands(text):
        key = cmd.key
        if end:
            raise cmd.unsupported('commands after GO are outside the prescription')
        if private is not None:
            if key == 'END':
                cmd.expect(0)
                materials = _private_materials(private)
                private = None
            else:
                private.append(cmd)
        elif key == 'PRV':
            cmd.expect(0)
            if materials or obj:
                raise cmd.unsupported('give one private catalog before SO')
            private = []
        elif key in _GLOBALS or key == 'TIT':
            if key in {'RDM', 'LEN'} and obj:  # (DIM names the unit of the whole lens, wherever it stands)
                raise cmd.unsupported('geometry mode must precede SO')
            _add(settings, cmd, 'TITLE' if key == 'TIT' else key)
        elif key == 'SO' and not obj:
            cmd.expect(2, 3)
            obj = cmd
        elif key == 'S' and obj and not image:
            rows.append(_Surface(replace(cmd, location=replace(cmd.location, surface=str(len(rows) + 1), section='surfaces'))))
        elif key == 'SI' and rows and not image:
            cmd.expect(2)
            if any(cmd.numbers()):
                raise cmd.unsupported('curved image surfaces and image defocus are outside this subset')
            image = _Surface(cmd)
        elif key == 'GO' and image:
            cmd.expect(0)
            end = True
        elif key in {'SO', 'S', 'SI', 'GO'}:
            raise refuse(E.SURFACE_ORDER_INVALID, 'Expected SO, one or more S rows, then SI', cmd.location)
        elif key in _PHASE and rows:
            number = len(rows)
            if cmd.args and re.fullmatch(r"S[1-9][0-9]*", cmd.args[0].upper()):
                target = cmd.args[0][1:]
                if len(target) > len(str(number)) or int(target) > number:
                    raise cmd.unsupported("expected an existing optical surface")
                number = int(target)
                cmd = replace(cmd, args=cmd.args[1:])
            elif image:
                raise cmd.unsupported("phase cannot be attached to the image")
            rows[number - 1].phase_modifier(replace(cmd, location=replace(cmd.location, surface=str(number), section="surfaces")))
        elif rows and not image:
            rows[-1].modifier(replace(cmd, location=replace(cmd.location, surface=str(len(rows)), section='surfaces')))
        elif image and key in {*_DECENTRES, *_TILTS} or image and key == 'CIR' and len(cmd.args) == 1:
            image.modifier(cmd)
        else:
            raise cmd.unsupported('unrecognized instruction or misplaced surface modifier')
    if private is not None:
        raise refuse(E.TEXT_INVALID, 'Unterminated private catalog (missing END)')
    if not obj or not image or not rows:
        raise refuse(E.SURFACE_ORDER_INVALID, 'Expected SO, one or more S rows, then SI')

    for key in ('TITLE', 'DIM', 'INI'):
        if key in settings:
            settings[key].expect(1)
    for key in ('LEN', 'RDM'):
        if key in settings:
            settings[key].expect(0, 1)
    if 'LEN' in settings and settings['LEN'].args and not settings['LEN'].args[0].upper().startswith('VERSION:'):
        raise settings['LEN'].unsupported('only a lens header and its optional version comment are accepted')
    unit = requested_unit or default_unit
    if 'DIM' in settings:
        cmd = settings['DIM']
        unit = _UNITS.get(cmd.args[0].upper())
        if not unit:
            raise refuse(E.UNITS_INVALID, 'DIM expects M, C or I', cmd.location)
        if requested_unit and requested_unit != unit:
            raise refuse(E.UNITS_CONFLICT, f'DIM declares {unit}, requested {requested_unit}', cmd.location)
    if unit not in ir.MM_PER_UNIT:
        raise refuse(E.UNITS_INVALID, f'Unknown length unit {unit!r}')
    radius_mode = False
    if 'RDM' in settings:
        cmd = settings['RDM']
        if cmd.args and cmd.args[0].upper() not in {'Y', 'N'}:
            raise cmd.unsupported('RDM accepts Y or N')
        radius_mode = not cmd.args or cmd.args[0].upper() == 'Y'
    if obj.number(obj.args[0]) != 0:
        raise obj.unsupported('curved object surface')
    object_spacing = None if obj.args[1].upper() in {'INF', 'INFINITY'} else obj.number(obj.args[1])
    infinite = object_spacing is None or object_spacing >= _INFINITE_OBJECT_SPACING
    distance = None if infinite else ir.to_mm(object_spacing, unit)
    if distance is not None and distance <= 0:
        raise obj.unsupported('only positive real-object distances and objects at infinity are supported')
    warnings: list[ImportWarning] = []
    private_names = {m.name for m in materials}
    frames = RowFrames()
    medium = obj.args[2].upper() if len(obj.args) == 3 else 'AIR'
    if medium == 'REFL':
        raise obj.unsupported('the object names the medium of its space, not a mirror')
    object_medium = None if medium == 'AIR' else _medium(obj, medium, obj.location, private_names)
    in_glass = object_medium is not None
    built = []
    for i, row in enumerate(rows, 1):
        surface = row.build(str(i), unit, radius_mode, private_names, in_glass, warnings)
        built.append(surface)
        row.stand(frames, surface, str(i), unit)
        # A mirror stays in its medium; glass before one is refused with its place by the lowering.
        in_glass = in_glass if surface.is_mirror else surface.material is not None
    image.stand(frames, None, 'SI', unit)
    surfaces = tuple(frames.surfaces)
    if distance is not None:
        distance += frames.lead_mm
    if not any(s.is_mirror for s in surfaces) and not frames.breaks and not any(s.breaks_before for s in surfaces):
        # (after a mirror or a tilt, spacings are signed; the lowering checks the order of the faces)
        for surface in built[:-1]:
            if surface.thickness_mm <= 0:
                raise refuse(E.THICKNESS_INVALID, 'Expected positive spacing between surfaces', surface.location)
    image_radius = image.modifiers['CIR'].scalar() if 'CIR' in image.modifiers else None
    if image_radius is not None and image_radius <= 0:
        raise refuse(E.VALUE_INVALID, 'CIR clear radius must be positive', image.modifiers['CIR'].location)
    if sum(s.is_stop for s in surfaces) > 1:
        raise refuse(E.SURFACE_ORDER_INVALID, 'The prescription declares multiple stops', next(s.location for s in reversed(surfaces) if s.is_stop))

    axis_commands = [settings[k] for k in ('XAN', 'YAN', 'XOB', 'YOB') if k in settings]
    axes = {cmd.key[0]: cmd.numbers() for cmd in axis_commands}
    if len({cmd.key[1:] for cmd in axis_commands}) > 1 or len({len(v) for v in axes.values()}) > 1:
        raise refuse(E.VALUE_INVALID, 'Use one field type and equally sized X and Y lists', axis_commands[-1].location)
    field_type = 'height' if axis_commands and axis_commands[0].key.endswith('OB') else 'angle'
    count = len(next(iter(axes.values()))) if axes else 0
    zeros = (Decimal(0),) * count
    fields = tuple(zip(axes.get('X', zeros), axes.get('Y', zeros), strict=True))
    if field_type == 'height':
        fields = tuple((ir.to_mm(x, unit), ir.to_mm(y, unit)) for x, y in fields)
    field_weights = settings['WTF'].numbers() if 'WTF' in settings else ()
    if 'WTF' in settings and (len(field_weights) != (count or 1) or any(w < 0 for w in field_weights)):
        raise refuse(E.VALUE_INVALID, 'Expected one nonnegative merit weight per field', settings['WTF'].location)
    for key in ('VUX', 'VLX', 'VUY', 'VLY'):
        if key in settings:
            cmd = settings[key]
            if cmd.numbers() != (0,) * (count or 1):
                raise cmd.unsupported('only zero vignetting is supported, one value per field')
    pupils = [settings[k] for k in ('EPD', 'NAO', 'FNO') if k in settings]
    if len(pupils) > 1:
        raise refuse(E.ROW_INVALID, 'Give one pupil specification', pupils[-1].location)
    if pupils and (pupils[0].scalar() <= 0 or (pupils[0].key == 'NAO' and pupils[0].scalar() >= 1 and object_medium is None)):
        raise refuse(E.VALUE_INVALID, 'Expected positive pupil size or an object NA between zero and one (in air)', pupils[0].location)
    temperature = settings['TEM'].scalar() if 'TEM' in settings else STANDARD_TEMPERATURE_C
    if temperature != STANDARD_TEMPERATURE_C:
        raise settings['TEM'].unsupported('only the standard 20 C material reference is supported')
    wavelengths = settings['WL'].numbers() if 'WL' in settings else ()
    if wavelengths and (min(wavelengths) < AIR_MODEL_BAND_NM[0] or max(wavelengths) > AIR_MODEL_BAND_NM[1] or len(set(wavelengths)) != len(wavelengths)):
        raise refuse(E.VALUE_INVALID, 'WL wavelengths must be distinct and within 180..100000 nm', settings['WL'].location)
    vacuum = tuple(ir.air_to_vacuum_nm(w, temperature, STANDARD_PRESSURE_PA).quantize(ir.VACUUM_WAVELENGTH_QUANTUM_NM) for w in wavelengths)
    weights = settings['WTW'].numbers() if 'WTW' in settings else (Decimal(1),) * len(vacuum)
    if 'WTW' in settings and (len(weights) != len(vacuum) or min(weights) < 0 or max(weights) == 0):
        raise refuse(E.VALUE_INVALID, 'WTW needs one nonnegative weight per wavelength and a positive total', settings['WTW'].location)
    primary = 0
    if 'REF' in settings:
        ref = settings['REF'].scalar()
        if not (1 <= ref <= len(vacuum)) or ref != ref.to_integral_value():
            raise refuse(E.VALUE_INVALID, 'REF must be a one-based index into WL', settings['REF'].location)
        primary = int(ref) - 1

    return ir.Prescription(
        FORMAT_ID, hashlib.sha256(text.encode('utf-8')).hexdigest(), unit, surfaces,
        name=settings['TITLE'].args[0] if 'TITLE' in settings else None, object=ir.ObjectSpace(obj.location, distance, infinite),
        image=image.start.location, breaks_before_image=tuple(frames.breaks), object_medium=object_medium,
        image_semi_diameter_mm=ir.to_mm(image_radius, unit) if image_radius is not None else None, materials=materials, wavelengths_nm=vacuum, wavelength_weights=weights, primary_wavelength_index=primary,
        # a design of mirrors has no glass whose data would bound its band
        band_nm=None if not vacuum or any(s.material for s in surfaces) else (min(vacuum), max(vacuum)),
        wavelengths_in=ir.WAVELENGTHS_AIR, wavelengths_air_nm=wavelengths,
        environment=ir.ReferenceEnvironment(temperature, STANDARD_PRESSURE_PA, ('temperature_c',) if 'TEM' in settings else ()),
        field_weights=field_weights, fields=fields, field_type=field_type, field_location=axis_commands[-1].location if axis_commands else None,
        wavelength_location=settings['WL'].location if wavelengths else None, warnings=tuple(warnings),
        aperture_location=pupils[0].location if pupils else None,
        object_na=settings['NAO'].scalar() if 'NAO' in settings else None,
        image_f_number=settings['FNO'].scalar() if 'FNO' in settings else None,
        entrance_pupil_diameter_mm=ir.to_mm(settings['EPD'].scalar(), unit) if 'EPD' in settings else None,
    )
