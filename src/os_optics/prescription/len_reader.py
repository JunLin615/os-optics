"""Read a sequential text .len file into native prescription data: lenses, mirrors, decentres and tilts.

``TLA`` and ``TLB`` are left-handed about X and Y, ``TLC`` is right-handed about Z. ``DT 1`` decentres first and then tilts about
X, Y, Z; ``DT -1`` tilts about Z, Y, X and then decentres (OSLO Optics Reference, "Tilted and decentered surfaces"). ``BEN``
repeats the tilt after a mirror; ``RCO`` measures the thickness in an earlier surface's frame, ``GC`` the decentre itself
(OSLO Program Reference, "Coordinates")."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from .._vendor.shared_contracts.design_catalog.material_physics import STANDARD_PRESSURE_PA, STANDARD_TEMPERATURE_C
from ..composition.rotation import QUARTER_TURN_DEG
from .csv_table import NUMBER_MAX, NUMBER_MIN
from .errors import ImportWarning, PrescriptionErrorCode as E, SourceLocation, refuse
from .ir import (
    MM_PER_UNIT, NM_PER_UM, VACUUM_WAVELENGTH_QUANTUM_NM, WAVELENGTHS_AIR,
    IrSurface, MaterialRef, ObjectSpace, Prescription, ReferenceEnvironment,
    air_to_vacuum_nm, power_to_mm, to_mm,
)
from .moves import Move, RowFrames
from .radial_phase import radial_phase

FORMAT_ID = ".len"
_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_TOKEN = re.compile(r'\s+|//.*|"[^"\n]*"|;|(?:[^\s;"/]|/(?!/))+')
_SYSTEM = {"UNI", "WV", "WW", "EBR", "NAO", "ANG", "OBH"}
# TH is in lens units. Object distances of this magnitude represent an object at infinity.
_INFINITE_OBJECT_DISTANCE = Decimal('1e8')
# Optical surface gaps must stay below the large spacing used to denote infinity.
_INFINITE_SURFACE_SPACING = Decimal('9.9e9')
# Without WV the primary d line is followed by the F and C lines, all in micrometres of air wavelength.
_DEFAULT_AIR_WAVELENGTHS_UM = (Decimal('0.58756'), Decimal('0.48613'), Decimal('0.65627'))
_SUPPORTED_AIR_BAND_UM = (Decimal('0.2'), Decimal('99'))
_ASPHERE_POWERS = {"AD": 4, "AE": 6, "AF": 8, "AG": 10}
_DECENTRES = ("DCX", "DCY", "DCZ")
_TILTS = ("TLA", "TLB", "TLC")
#: One special aperture: its bounds in Y and X, its shape (1 an ellipse, 2 a rectangle) and what it does (1: light passes
#: undeviated, a hole; 4: light outside is blocked).
_SPECIAL_APERTURE = ("APN", "AY1", "AY2", "AX1", "AX2", "ATP", "AAC")
_ELLIPSE, _RECTANGLE, _HOLE, _TRANSMIT = 1, 2, 1, 4
_COORDINATES = {*_DECENTRES, *_TILTS, "DT", "BEN", "RCO", "GC"}
#: RFH is a mirror drawn hatched.
_MIRRORS = ("RFL", "RFH")
_PHASE = ("DOE", "DOR", "DWV", "DF1")
_SURFACE = {*_PHASE, "AIR", "GLA", *_MIRRORS, "RD", "TH", "AP", "AST", "CC", *_ASPHERE_POWERS, *_COORDINATES, *_SPECIAL_APERTURE}
#: Drawing settings of a surface and of the lens (DL..), and the spot diagram's (SD..): no effect on the light.
_DRAWING = re.compile(r"DRW|LME|NOT|DL[A-Z]{2}|SD[A-Z]{2}")


@dataclass(frozen=True)
class _Record:
    args: tuple[str, ...]
    loc: SourceLocation

    def expect(self, count: int) -> None:
        if len(self.args) != count:
            raise refuse(E.ROW_INVALID, f"{self.loc.column} expects {count} arguments in this subset", self.loc)

    def number(self, index: int = 0) -> Decimal:
        raw = self.args[index]
        if _NUMBER.fullmatch(raw):
            try:
                value = Decimal(raw)
                if value == 0:
                    return Decimal(0)
                if NUMBER_MIN <= value.copy_abs() <= NUMBER_MAX:
                    return value
            except InvalidOperation:
                pass
        raise refuse(E.VALUE_INVALID, f"invalid decimal {raw!r}", self.loc)

    def scalar(self) -> Decimal:
        self.expect(1)
        return self.number()

    def integer(self, index: int) -> int:
        value = self.args[index]
        if not re.fullmatch(r"[0-9]{1,6}", value):
            raise refuse(E.VALUE_INVALID, "surface count must be a nonnegative integer", self.loc)
        return int(value)


def _commands(text: str):
    for row, line in enumerate(text.removeprefix("\ufeff").splitlines(), 1):
        words = []
        offset = 0
        while offset < len(line):
            token = _TOKEN.match(line, offset)
            if token is None:
                raise refuse(E.TEXT_INVALID, "unterminated quoted argument", SourceLocation(row=row))
            word = token.group()
            offset = token.end()
            if word.startswith("//"):
                break
            if word == ";":
                if words:
                    yield row, words
                words = []
            elif not word.isspace():
                words.append(word.strip('"'))
        if words:
            yield row, words


def _records(text: str):
    header = end = None
    system = {}
    blocks = []
    for row, words in _commands(text):
        key = words[0].upper()
        loc = SourceLocation(row=row, column=key, surface=str(len(blocks) - 1) if blocks else None)
        record = _Record(tuple(words[1:]), loc)
        if end is not None and not _DRAWING.fullmatch(key):
            raise refuse(E.SURFACE_ORDER_INVALID, "unexpected record after END", loc)
        if header is None:
            if key != "LEN" or len(record.args) not in {2, 4} or record.args[0].upper() != "NEW":
                raise refuse(E.FORMAT_UNSUPPORTED, 'expected LEN NEW "title" [focal-length surface-count]', loc)
            if len(record.args) == 4:
                record.number(2)
                record.integer(3)
            header = record
            blocks.append((loc, {}))
        elif key == "NXT":
            record.expect(0)
            blocks.append((SourceLocation(row=row, surface=str(len(blocks))), {}))
        elif key == "END":
            record.expect(1)
            actual = len(blocks) - 1
            if record.integer(0) != actual or len(header.args) == 4 and header.integer(3) != actual:
                raise refuse(E.SURFACE_ORDER_INVALID, f"surface count disagrees with the {actual} NXT records", loc)
            end = record
        elif _DRAWING.fullmatch(key) or key == "LMO" and record.args and record.args[0].upper() in {"ELE", "EGR"}:
            continue  # (LMO ELE / EGR name an element or a group; LMO NSS makes its rows non-sequential)
        elif key == "DES" or re.fullmatch(r"SNO[0-9]+", key):
            record.expect(1)  # Designer and system-note text.
        elif key in _SYSTEM or key in _SURFACE:
            target = system if key in _SYSTEM else blocks[-1][1]
            if key in target:
                raise refuse(E.UNSUPPORTED_FEATURE, f"repeated {key} assignment in one scope", loc)
            target[key] = record
        else:
            raise refuse(E.UNSUPPORTED_FEATURE, f"unsupported .len command {key!r}", loc)
    if end is None or len(blocks) < 3:
        raise refuse(E.SURFACE_ORDER_INVALID, "expected object, optical surfaces, image and END", SourceLocation(row=1))
    return header, system, blocks


def _aperture(record: _Record, unit: str) -> Decimal:
    if len(record.args) == 2 and record.args[0].upper() == "CHK":
        value = record.number(1)
    elif len(record.args) == 1:
        value = record.scalar()
    else:
        raise refuse(E.UNSUPPORTED_FEATURE, "expected a circular aperture (AP CHK radius or AP radius)", record.loc)
    if value <= 0:
        raise refuse(E.VALUE_INVALID, "aperture radius must be positive", record.loc)
    return to_mm(value, unit)


def _special_aperture(data: dict[str, _Record], unit: str) -> dict:
    """The one special aperture of a surface as ``IrSurface`` fields: a mirror's central round hole, or the circle or rectangle
    that bounds the light on a mirror, a lens face or a plane in air."""

    found = [data[key] for key in _SPECIAL_APERTURE if key in data]
    if not found:
        return {}
    problem = refuse(E.UNSUPPORTED_FEATURE, "of the special apertures one is read: a circle or rectangle that passes the light inside it "
                     "(AAC A 4), or a mirror's centred round hole (ATP A 1, AAC A 1)", found[0].loc)
    if len(found) != len(_SPECIAL_APERTURE) or data["APN"].scalar() != 1:
        raise problem
    if any(len(record.args) != 2 or record.args[0].upper() != "A" for record in found[1:]):
        raise problem
    low_y, high_y, low_x, high_x, shape, action = (record.number(1) for record in found[1:])
    if not (low_y < high_y and low_x < high_x):
        raise refuse(E.VALUE_INVALID, "a special aperture needs AY1 < AY2 and AX1 < AX2", found[1].loc)
    half = to_mm((high_x - low_x) / 2, unit), to_mm((high_y - low_y) / 2, unit)
    centre = to_mm((high_x + low_x) / 2, unit), to_mm((high_y + low_y) / 2, unit)
    if action == _HOLE and shape == _ELLIPSE and half[0] == half[1] and not any(centre) and any(key in data for key in _MIRRORS):
        return {"hole_radius_mm": half[0]}
    if action != _TRANSMIT or shape not in (_ELLIPSE, _RECTANGLE):
        raise problem
    fields: dict = {"aperture_center_mm": centre} if any(centre) else {}
    if half[0] != half[1] and shape == _ELLIPSE:
        if any(key in data for key in _MIRRORS):
            raise problem
        fields["elliptical"] = True
    if shape == _RECTANGLE or fields.get("elliptical"):
        return {**fields, "clear_half_widths_mm": half, "clear_semi_diameter_mm": (half[0] ** 2 + half[1] ** 2).sqrt()}
    return {**fields, "clear_semi_diameter_mm": half[0]}


def _glass(gla) -> MaterialRef:
    if len(gla.args) != 1 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", gla.args[0]):
        raise refuse(E.UNSUPPORTED_FEATURE, "GLA must name a single catalog glass", gla.loc)
    return MaterialRef(gla.args[0], gla.loc)


def _surface(block, unit: str, is_stop: bool, in_glass: bool, warnings: list[ImportWarning]) -> IrSurface:
    """``in_glass``: the light arrives through glass, so this row is one of its faces."""

    loc, data = block
    media = [data[key] for key in ("AIR", "GLA", *_MIRRORS) if key in data]
    if len(media) > 1:
        raise refuse(E.ROW_INVALID, "give one of AIR, GLA, RFL and RFH", media[1].loc)
    mirror = any(key in data for key in _MIRRORS)
    inert = not mirror and "GLA" not in data and not in_glass
    phase = None
    first = next((data[key] for key in data if key in _PHASE), None)
    if first:
        if "DOE" in data and tuple(arg.upper() for arg in data["DOE"].args) != ("DFR", "2"):
            raise refuse(E.UNSUPPORTED_FEATURE, "only DOE DFR 2 is supported", data["DOE"].loc)
        for key in _PHASE:
            if key not in data:
                raise refuse(E.FIELD_MISSING, f"radial phase needs explicit {key}", first.loc)
        order, wave = data["DOR"], data["DWV"]
        phase = radial_phase(data["DOE"].loc, unit, not mirror and not inert, order.scalar(), order.loc,
                             wave.scalar(), wave.loc, NM_PER_UM, (data["DF1"].scalar(),))
    radius = data["RD"].scalar() if "RD" in data else 0
    conic = data["CC"].scalar() if "CC" in data else 0
    if conic and not radius:
        raise refuse(E.SURFACE_INVALID, "a conic surface requires a finite nonzero radius", data["CC"].loc)
    for key in ("AST", "AIR", "BEN", *_MIRRORS):
        if key in data:
            data[key].expect(0)
    material = None
    if "GLA" in data:
        material = _glass(data["GLA"])
    thickness = data["TH"].scalar() if "TH" in data else Decimal(0)
    if abs(thickness) >= _INFINITE_SURFACE_SPACING:
        raise refuse(E.THICKNESS_INVALID, "expected finite axial spacing", data["TH"].loc)
    coeffs = []
    for key, power in _ASPHERE_POWERS.items():
        if key in data:
            while len(coeffs) < (power - 4) // 2:
                coeffs.append(Decimal(0))
            coeffs.append(power_to_mm(data[key].scalar(), unit, 1 - power)[0])
    checked = "AP" in data and len(data["AP"].args) == 2
    special = _special_aperture(data, unit)
    bounded = "clear_semi_diameter_mm" in special
    if bounded:  # (a checked AP would cut the special aperture once more)
        clear = special.pop("clear_semi_diameter_mm")
        x, y = special.get("aperture_center_mm", (Decimal(0), Decimal(0)))
        reach = [abs(c) + w for c, w in zip((x, y), special["clear_half_widths_mm"])] if "clear_half_widths_mm" in special else None
        farthest = (reach[0] ** 2 + reach[1] ** 2).sqrt() if reach else (x * x + y * y).sqrt() + clear
        if checked and _aperture(data["AP"], unit) < farthest:
            raise refuse(E.UNSUPPORTED_FEATURE, "a checked aperture that cuts the special aperture is not read; remove one of them", data["AP"].loc)
        if not mirror and not inert and "AP" in data:
            # On a lens face the radius is the round face, and the special aperture the part of it that passes light.
            edge = _aperture(data["AP"], unit)
            if edge < farthest:
                raise refuse(E.EDGE_INVALID, "the aperture radius ends the lens face inside its special aperture; give AP the radius of "
                             "the whole face", data["AP"].loc)
            special["mechanical_semi_diameter_mm"] = edge
        if inert and not is_stop and (radius or coeffs):
            raise refuse(E.UNSUPPORTED_FEATURE, "an aperture on a curved surface in air. Give a plane aperture", data["APN"].loc)
    elif inert and not is_stop and not checked:
        clear = Decimal(0)  # a reference surface in air: it only carries a spacing or a decentre
    elif "AP" not in data:
        raise refuse(E.FIELD_MISSING, "give each lens face, mirror and stop a circular aperture (AP CHK radius)", loc.at("AP"))
    else:
        clear = _aperture(data["AP"], unit)
        if inert and not is_stop and (radius or coeffs):
            raise refuse(E.UNSUPPORTED_FEATURE, "a checked aperture on a curved surface in air. Give a plane aperture", data["AP"].loc)
        if not checked and not is_stop:
            warnings.append(ImportWarning("APERTURE_NOT_CHECKED", f"surface {loc.surface} states its aperture radius without CHK: the file "
                                          "lets light pass outside it. The element ends at that radius, and light outside it misses it.",
                                          data["AP"].loc))
    return IrSurface(label=loc.surface, location=loc, radius_mm=to_mm(radius, unit) if radius else None,
                     thickness_mm=to_mm(thickness, unit), clear_semi_diameter_mm=clear, conic=conic or None, aspheric_mm=tuple(coeffs),
                     material=material, diffractive=phase, is_stop=is_stop, is_mirror=mirror, has_clear_aperture=inert and (checked or bounded), **special)


class _Rows:
    """Places the rows by their coordinate data. ``local[n]`` marks the frame of surface ``n``, ``base[n]`` the one before its
    own decentre and tilt."""

    def __init__(self, unit: str) -> None:
        self.unit = unit
        self.frames = RowFrames()
        self.base: dict[int, int] = {}
        self.local: dict[int, int] = {}

    def _earlier(self, record: _Record, number: int) -> int:
        """The surface an ``RCO`` or ``GC`` names: a positive number counts from the object, a negative one from this surface."""

        value = record.scalar() if record.args else Decimal(0)
        if value != value.to_integral_value():
            raise refuse(E.VALUE_INVALID, "expected a surface number", record.loc)
        named = int(value) if value > 0 else number + int(value)
        if not 1 <= named <= number:
            raise refuse(E.SURFACE_ORDER_INVALID, "expected this or an earlier surface after the object", record.loc)
        return named

    def stand(self, number: int, block, surface: IrSurface | None) -> None:
        """Place surface ``number`` (``None``: the image) and move on by its thickness."""

        loc, data = block
        frames, unit = self.frames, self.unit
        order = data["DT"].scalar() if "DT" in data else Decimal(1)
        if abs(order) != 1:
            raise refuse(E.VALUE_INVALID, "DT is 1 (decentre, then tilt) or -1 (tilt, then decentre)", data["DT"].loc)
        x, y, z = (to_mm(data[k].scalar(), unit) if k in data else Decimal(0) for k in _DECENTRES)
        a, b, c = (data[k].scalar() if k in data else Decimal(0) for k in _TILTS)
        stated = [data[k] for k in (*_DECENTRES, *_TILTS) if k in data]
        move = Move(loc.surface, stated[0].loc if stated else loc, (x, y, z), (-a or a, -b or b, c), tilts_first=order < 0)
        bend, back = data.get("BEN"), data.get("RCO")
        if bend and (back or "GC" in data):
            raise refuse(E.ROW_INVALID, "BEN cannot be combined with RCO or GC", bend.loc)
        if bend and (surface is None or not surface.is_mirror):
            raise refuse(E.UNSUPPORTED_FEATURE, "only a mirror (RFL, RFH) bends the axis", bend.loc)
        if bend and (c or a and b):
            raise refuse(E.UNSUPPORTED_FEATURE, "a bend about one axis is read (TLA or TLB). For a compound fold write the frame of "
                         "the next surface with its own tilts", bend.loc)
        if "GC" in data:
            named = self._earlier(data["GC"], number)
            if named == number:
                raise refuse(E.SURFACE_ORDER_INVALID, "GC refers to an earlier surface", data["GC"].loc)
            frames.back_to(self.local[named])
        self.base[number] = frames.here
        frames.move(move)
        self.local[number] = frames.here
        if surface is None:
            return
        frames.place(surface)
        if bend:
            frames.move(move.tilts_only)
        elif back:
            named = self._earlier(back, number)
            frames.back_to(self.base[number] if named == number else self.local[named])
        frames.advance(surface.thickness_mm)  # type: ignore[arg-type]


def _end_plane(block, *, image: bool):
    loc, data = block
    for key, record in data.items():
        if key == "AIR":
            record.expect(0)
        elif key == "GLA" and not image and "AIR" not in data:
            continue  # (the medium of the object space)
        elif key in {"TH", "AP"} or key == "RD" and record.scalar() == 0 or image and key in _COORDINATES:
            continue
        else:
            raise refuse(E.UNSUPPORTED_FEATURE, "the image must be a plane that names no medium" if image else "the object must be a plane", record.loc)
    if image and "TH" in data and data["TH"].scalar() != 0:
        raise refuse(E.UNSUPPORTED_FEATURE, "nonzero thickness after the image", data["TH"].loc)
    return loc, data


def _spectrum(system, header, environment):
    wave = system.get("WV")
    if wave:
        values = tuple(wave.number(i) for i in range(len(wave.args)))
    else:
        values = _DEFAULT_AIR_WAVELENGTHS_UM
    low, high = _SUPPORTED_AIR_BAND_UM
    if not values or any(not low <= v <= high for v in values):
        raise refuse(E.VALUE_INVALID, f"expected air wavelengths between {low} and {high} micrometres", (wave or header).loc)
    weight = system.get("WW")
    if weight:
        weight.expect(len(values))
    weights = tuple(weight.number(i) if weight else Decimal(1) for i in range(len(values)))
    if weights[0] <= 0 or any(w < 0 for w in weights):
        raise refuse(E.VALUE_INVALID, "weights must be nonnegative and the primary weight positive", (weight or header).loc)
    wavelengths = tuple(
        air_to_vacuum_nm(v * NM_PER_UM, environment.temperature_c, environment.pressure_pa).quantize(VACUUM_WAVELENGTH_QUANTUM_NM)
        for v in values
    )
    return wavelengths, weights, (wave or header).loc


def _fields(system, header, unit, infinite):
    axis = (Decimal(0), Decimal(0))
    if "OBH" in system:
        record = system["OBH"]
        if infinite or "ANG" in system:
            raise refuse(E.UNSUPPORTED_FEATURE, "OBH requires a finite object and a single field specification", record.loc)
        value = to_mm(record.scalar(), unit)
        kind = "height"
    else:
        record = system.get("ANG")
        value = record.scalar() if record else Decimal(0)
        if value and (not infinite or abs(value) >= QUARTER_TURN_DEG):
            raise refuse(E.UNSUPPORTED_FEATURE, "use angles below 90 degrees for an object at infinity", record.loc)
        kind = "angle"
    return kind, (axis, (Decimal(0), value)) if value else (axis,), (record or header).loc


def read_len(text: str, *, default_unit: str = "mm", requested_unit: str | None = None, ignore_columns=()) -> Prescription:
    """Read sequential LEN NEW / NXT / END records. Unknown optical commands fail at their source row."""
    if ignore_columns:
        raise refuse(E.OPTIONS_INVALID, "ignore_columns applies only to tables")
    header, system, blocks = _records(text)
    unit = requested_unit or default_unit
    if "UNI" in system:
        scale_mm = system["UNI"].scalar()
        unit = next((key for key, scale in MM_PER_UNIT.items() if scale == scale_mm), None)
        if requested_unit and unit and requested_unit != unit:
            raise refuse(E.UNITS_CONFLICT, "requested units conflict with UNI", system["UNI"].loc)
    if unit not in MM_PER_UNIT:
        raise refuse(E.UNITS_INVALID, "supported unit scales in mm are 1, 10, 1000 and 25.4", system.get("UNI", header).loc)
    obj_loc, obj = _end_plane(blocks[0], image=False)
    image_loc, image = _end_plane(blocks[-1], image=True)
    if "TH" not in obj:
        raise refuse(E.FIELD_MISSING, "object thickness must be explicit", obj_loc.at("TH"))
    distance = obj["TH"].scalar()
    infinite = abs(distance) >= _INFINITE_OBJECT_DISTANCE
    if not infinite and distance <= 0:
        raise refuse(E.UNSUPPORTED_FEATURE, "the finite object must precede the first vertex", obj["TH"].loc)
    if "AP" in obj:
        if len(obj["AP"].args) != 1:
            raise refuse(E.UNSUPPORTED_FEATURE, "aperture clipping at the object is unsupported", obj["AP"].loc)
        _aperture(obj["AP"], unit)
    physical = blocks[1:-1]
    stops = [i for i, (_, data) in enumerate(physical) if "AST" in data]
    if len(stops) > 1:
        raise refuse(E.UNSUPPORTED_FEATURE, "only one aperture stop is supported", physical[stops[1]][1]["AST"].loc)
    stop = stops[0] if stops else 0
    warnings: list[ImportWarning] = []
    rows = _Rows(unit)
    object_medium = _glass(obj["GLA"]) if "GLA" in obj else None
    in_glass = object_medium is not None
    gaps = []
    for i, block in enumerate(physical):
        surface = _surface(block, unit, i == stop, in_glass, warnings)
        rows.stand(i + 1, block, surface)
        gaps.append(surface.thickness_mm)
        in_glass = in_glass if surface.is_mirror else surface.material is not None
    rows.stand(len(blocks) - 1, blocks[-1], None)
    frames = rows.frames
    surfaces = tuple(frames.surfaces)
    if not any(s.is_mirror for s in surfaces) and not frames.breaks and not any(s.breaks_before for s in surfaces):
        # (after a mirror or a tilt, spacings are signed; the lowering checks the order of the faces)
        for gap, (loc, data) in zip(gaps[:-1], physical):
            if gap <= 0:
                raise refuse(E.THICKNESS_INVALID, "expected positive axial spacing between physical surfaces",
                             data["TH"].loc if "TH" in data else loc.at("TH"))
    environment = ReferenceEnvironment(STANDARD_TEMPERATURE_C, STANDARD_PRESSURE_PA)
    wavelengths, weights, wave_loc = _spectrum(system, header, environment)
    field_type, fields, field_loc = _fields(system, header, unit, infinite)
    pupil = to_mm(system["EBR"].scalar(), unit) * 2 if "EBR" in system else None
    na = system["NAO"].scalar() if "NAO" in system else None
    if pupil is not None and na is not None:
        raise refuse(E.ROW_INVALID, "Give one system aperture, EBR or NAO.", system["NAO"].loc)
    if pupil is not None and (not infinite or pupil <= 0):
        raise refuse(E.UNSUPPORTED_FEATURE, "EBR requires a positive radius and an object at infinity", system["EBR"].loc)
    if na is not None and (infinite or not 0 < na or na >= 1 and object_medium is None):
        raise refuse(E.UNSUPPORTED_FEATURE, "NAO requires a finite object and 0 < NA < 1 (in air)", system["NAO"].loc)
    return Prescription(
        source_format=FORMAT_ID, source_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        input_unit=unit, name=header.args[1], surfaces=surfaces,
        object=ObjectSpace(obj_loc, None if infinite else to_mm(distance, unit) + frames.lead_mm, infinite), image=image_loc,
        breaks_before_image=tuple(frames.breaks), warnings=tuple(warnings), object_medium=object_medium,
        image_semi_diameter_mm=_aperture(image["AP"], unit) if "AP" in image and len(image["AP"].args) == 2 else None,
        field_location=field_loc, wavelength_location=wave_loc, environment=environment,
        # a design of mirrors has no glass whose data would bound its band
        band_nm=None if any(s.material for s in surfaces) else (min(wavelengths), max(wavelengths)),
        wavelengths_in=WAVELENGTHS_AIR, wavelengths_nm=wavelengths, wavelength_weights=weights,
        object_na=na, entrance_pupil_diameter_mm=pupil, field_type=field_type, fields=fields,
        aperture_location=system["EBR"].loc if pupil is not None else system["NAO"].loc if na is not None else None,
    )
