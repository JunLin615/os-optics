"""Expand a .zmx configuration table into prescriptions in configuration-number order."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from .csv_table import NUMBER_MAX, NUMBER_MIN, NUMBER_PATTERN
from .errors import PrescriptionErrorCode as E, SourceLocation, refuse


_SURFACE_RECORD = {"THIC": "DISZ", "SDIA": "DIAM", "CRVT": "CURV"}
_FIELD_RECORD = {"XFIE": "XFLN", "YFIE": "YFLN"}
_APERTURE_RECORDS = ("FNUM", "ENPD", "OBNA")
_SURFACE_SOLVES = {"PZUP", "PKUP", "MAZH"}
# Field vignetting factors per configuration (decenter and compression in X and Y): they set the pupil sampling of each
# field, which the sequential model does not trace. They are dropped and reported, as the header's records are.
_VIGNETTING_RECORD = {"FVDX", "FVDY", "FVCX", "FVCY"}
# Includes the operand name, target, configuration, value and ten solve fields.
_FIXED_CELL_WORDS = 14
_REFERENCE_CONFIG = 7
_SOLVE_SCALE = 9


#: A configuration cell the saved prescription has no place for: the state keeps the value the file saved, and the
#: reader is told (``CONFIG_OPERAND_NOT_MODELLED`` / ``CONFIG_CELL_NOT_APPLIED``).
Note = list[tuple[str, str, SourceLocation]]


def _note(notes: Note | None, code: str, message: str, location: SourceLocation) -> None:
    if notes is not None:
        notes.append((code, message, location))


def _index(token: str, location: SourceLocation) -> int:
    if token.isascii() and token.isdecimal():
        try:
            return int(token)
        except ValueError:
            pass
    raise refuse(E.VALUE_INVALID, f"Expected a nonnegative integer index, found {token!r}.", location)


def _number(token: str, location: SourceLocation) -> Decimal:
    if NUMBER_PATTERN.fullmatch(token):
        try:
            value = Decimal(token)
            if not value or NUMBER_MIN <= value.copy_abs() <= NUMBER_MAX:
                return value
        except InvalidOperation:
            pass
    raise refuse(E.VALUE_INVALID, f"Expected a finite configuration value in range, found {token!r}.", location)


@dataclass(frozen=True)
class _Cell:
    operand: str
    index: int
    value: str
    location: SourceLocation


def _cell(words: list[str], row: int, count: int, notes: Note | None = None) -> _Cell | None:
    operand = words[0].upper()
    location = SourceLocation(row=row, column=operand, section="configurations")
    if len(words) < 3:
        raise refuse(E.ROW_INVALID, f"{operand} requires a target and a configuration number.", location)
    index = _index(words[1], location)
    config = _index(words[2], location)
    location = SourceLocation(row=row, column=operand, section="configurations", configuration=config,
                              surface=str(index) if operand in _SURFACE_RECORD else None)
    if not 1 <= config <= count:
        raise refuse(E.VALUE_INVALID, f"Configuration {config} is outside 1 through {count}.", location)
    if operand not in (*_SURFACE_RECORD, *_FIELD_RECORD, "APER", "MOFF"):
        _note(notes, "CONFIG_OPERAND_NOT_MODELLED", f"configuration operand {operand!r} is not carried; the prescription keeps "
              "the value the file saved beside it", location)
        return None
    if operand != "MOFF" and 4 < len(words) < _FIXED_CELL_WORDS:
        # Zemax 6 cells state the value and two ignore-everything flags; there are no solve or reference fields.
        if any(token not in {"0", "0.0", "0.000000", "0.00000000"} for token in words[4:]):
            if notes is not None:
                notes.append(("SOLVE_NOT_MODELLED", f"{operand} on target {index} carries solve or parameter fields in configuration "
                              f"{config}; the value the file saved for that state is used, not a resolved solve", location))
        value = _number(words[3], location)
        if operand in {"APER", "SDIA"} and value <= 0:
            raise refuse(E.VALUE_INVALID, f"{operand} requires a positive aperture.", location)
        return _Cell(operand, index, words[3], location)
    value_and_solve = words[3:_REFERENCE_CONFIG]
    references = words[_REFERENCE_CONFIG:_SOLVE_SCALE]
    modifiers = words[_SOLVE_SCALE:]
    if operand == "MOFF":
        # The disabled operand has two encodings, with or without a trailing zero.
        if (index or value_and_solve != ['""', '0', '0', '0'] or modifiers[:2] != ['0', '0.0'] or
                modifiers[2:] not in (['""'], ['""', '0'])):
            raise refuse(E.UNSUPPORTED_FEATURE, "Only an empty disabled configuration operand is supported.", location)
    else:
        if len(words) != _FIXED_CELL_WORDS:
            raise refuse(E.ROW_INVALID, f"{operand} requires its value and complete solve fields.", location)
        scale, offset, *solve_data = modifiers
        if (value_and_solve[1:] != ['0', '0', '0'] or solve_data != ['0', '""', '0'] or
                _number(scale, location) != 1 or _number(offset, location) != 0):
            if notes is not None:
                notes.append(("SOLVE_NOT_MODELLED", f"{operand} on target {index} carries a pick-up, scale or offset in configuration "
                              f"{config}; the value the file saved for that state is used, not the reference it picks up from", location))
        value = _number(words[3], location)
        if operand in {"APER", "SDIA"} and value <= 0:
            raise refuse(E.VALUE_INVALID, f"{operand} requires a positive aperture.", location)
    for token in references:
        if _index(token, location) < 1:
            raise refuse(E.VALUE_INVALID, "Expected positive reference indices in the configuration cell.", location)
    return _Cell(operand, index, words[3], location)


def _destination(cell: _Cell, records: dict, lines: list[str], notes: Note | None = None) -> tuple[int, int] | None:
    """Return zero-based line and token indices into the saved prescription."""
    operand, index, location = cell.operand, cell.index, cell.location
    slot = 1
    if operand == "APER":
        if index:
            raise refuse(E.VALUE_INVALID, "APER must address the system aperture (index 0).", location)
        matches = [row for key in _APERTURE_RECORDS for row in records.get((None, key), [])]
    elif operand in _FIELD_RECORD:
        matches = records.get((None, _FIELD_RECORD[operand]), [])
        field_types = records.get((None, "FTYP"), [])
        if len(field_types) == 1:
            definition = lines[field_types[0]].split()
            if len(definition) > 3 and index > _index(definition[3], location):
                raise refuse(E.VALUE_INVALID, f"{operand} addresses undeclared field {index}.", location)
        slot = index
    else:
        matches = records.get((index, _SURFACE_RECORD[operand]), [])
    if len(matches) != 1:
        _note(notes, "CONFIG_CELL_NOT_APPLIED", f"{operand} for target {index} has no single prescription record to address "
              f"(found {len(matches)}); each state keeps the value the file saved", location)
        return None
    words = lines[matches[0]].split()
    if not 1 <= slot < len(words):
        raise refuse(E.VALUE_INVALID, f"The prescription has no value for {operand} target {index}.", location)
    if operand == "SDIA" and len(words) > 2 and words[2] not in {'0', '1', '3'}:
        raise refuse(E.UNSUPPORTED_FEATURE, f"SDIA conflicts with the DIAM solve on row {matches[0] + 1}. "
                     "Supply a fixed surface aperture.", location)
    return matches[0], slot


def _fixed_edges(records: dict, surfaces: list[int], lines: list[str], controlled: set) -> dict[int, Decimal]:
    """Automatic mechanical edges take the largest clear radius in a contiguous glass element."""
    edges: dict[int, Decimal] = {}
    element = []
    radii = []
    for surface in surfaces:
        element.append(surface)
        rows = records.get((surface, "DIAM"), [])
        if len(rows) == 1 and ("SDIA", surface) not in controlled:
            words = lines[rows[0]].split()
            if words[2:3] in (['1'], ['3']):
                location = SourceLocation(row=rows[0] + 1, column="DIAM", surface=str(surface), section="surfaces")
                radii.append(_number(words[1], location))
        if (surface, "GLAS") not in records:
            if len(radii) == len(element):
                edges.update(dict.fromkeys(element, max(radii)))
            element = []
            radii = []
    return edges


def _check_dependencies(records: dict, surfaces: list[int], lines: list[str], controlled: set, config: int,
                        notes: list[tuple[str, str, SourceLocation]] | None = None) -> None:
    """Saved results of surface solves may apply only to the selected configuration: every state is imported at the
    value the file saved beside the solve, and a solve the table does not re-state is reported
    (``SOLVE_NOT_MODELLED`` / ``APERTURE_SOLVE_NOT_MODELLED``)."""
    physical = set(surfaces[1:-1])
    fixed_edges = _fixed_edges(records, surfaces[1:-1], lines, controlled)
    reported: set[tuple[str, int]] = set()
    for (surface, key), rows in records.items():
        if surface is None or key not in _SURFACE_SOLVES | {"CURV", "GLAS", "DIAM", "MEMA"}:
            continue
        for line in rows:
            words = lines[line].split()
            location = SourceLocation(row=line + 1, column=key, surface=str(surface), section="surfaces",
                                      configuration=config)
            if key in _SURFACE_SOLVES or (key == "CURV" and len(words) > 2 and words[2] != '0') or (
                    key == "GLAS" and len(words) > 2 and words[2] == '2'):
                if notes is not None and (key, surface) not in reported:
                    reported.add((key, surface))
                    notes.append(("SOLVE_NOT_MODELLED", f"surface {surface} {key} is a solve in the file: every state is imported "
                                  "at the value the file saved beside it, not a re-resolved solve", location))
                continue
            if surface in physical and key in {"DIAM", "MEMA"} and len(words) > 2:
                if key == "DIAM" and ("SDIA", surface) in controlled and words[2] in {'0', '1', '3'}:
                    continue
                if key == "MEMA" and words[2] == '0' and _number(words[1], location) == fixed_edges.get(surface):
                    continue
                if words[2] not in {'1', '3'}:
                    if notes is not None and (key, surface) not in reported:
                        reported.add((key, surface))
                        notes.append(("APERTURE_SOLVE_NOT_MODELLED",
                                      f"surface {surface} {key} carries the aperture solve {words[2]}: every state is imported at "
                                      "the radius the file saved beside it", location))


def configuration_texts(text: str) -> list[str]:
    """Return ordinary .zmx records for each state, retaining the source rows of the base prescription.

    Configuration cell errors use the original operand line, target and configuration. A file without a
    table is returned verbatim. Every cell of a controlled quantity must have an explicit fixed value.
    """
    return configuration_states(text)[1]


def _settled_cell(words: list[str], row: int, count: int, lines: list[str], records: dict,
                  notes: list[tuple[str, str, SourceLocation]] | None, noted: set[str]) -> int:
    """The configuration a cell belongs to, for the cells that leave the saved prescription as it stands; a cell that
    would change it is refused."""
    operand = words[0].upper()
    location = SourceLocation(row=row, column=operand, section="configurations")
    if len(words) < 3:
        raise refuse(E.ROW_INVALID, f"{operand} requires a target and a configuration number.", location)
    index = _index(words[1], location)
    config = _index(words[2], location)
    location = SourceLocation(row=row, column=operand, section="configurations", configuration=config, surface=str(index))
    if not 1 <= config <= count:
        raise refuse(E.VALUE_INVALID, f"Configuration {config} is outside 1 through {count}.", location)
    if operand in _VIGNETTING_RECORD:
        if operand not in noted and notes is not None:
            noted.add(operand)
            notes.append(("VIGNETTING_NOT_MODELLED", f"{operand} samples each field through a vignetted pupil; the "
                          "sequential model traces the full pupil, so each configuration is exact and the vignetting "
                          "factors are not carried", location))
        return config
    value = words[3] if len(words) > 3 else ""
    if operand == "FLTP":
        stated = records.get((None, "FTYP"), [])
        saved = lines[stated[-1]].split()[1:] if stated else []
        if saved and value != saved[0] and "FIELD_TYPE_NOT_MODELLED" not in noted and notes is not None:
            noted.add("FIELD_TYPE_NOT_MODELLED")
            notes.append(("FIELD_TYPE_NOT_MODELLED", f"FLTP gives configuration {config} the field type {value!r} where the file "
                          f"saved {saved[0]!r}: the field definition is stated in one convention and is not carried, so every state "
                          "imports the same field coordinates", location))
    else:  # GLSS: a per-configuration glass substitution
        stated = records.get((index, "GLAS"), [])
        saved = lines[stated[-1]].split()[1:] if stated else []
        if value and (not saved or value.upper() != saved[0].upper()):
            if notes is not None and f"GLSS-{index}" not in noted:
                noted.add(f"GLSS-{index}")
                notes.append(("GLASS_SUBSTITUTION_NOT_MODELLED", f"GLSS substitutes {value!r} for surface {index}'s saved glass in "
                              f"configuration {config}; the substitution is not applied, so the element keeps the material its "
                              "row states", location))
    return config


def configuration_states(text: str, *, aperture_locations: dict[int, SourceLocation] | None = None,
                         notes: list[tuple[str, str, SourceLocation]] | None = None) -> tuple[int, list[str]]:
    """Expand the saved states, optionally recording the original APER cell for each state.

    ``notes``: ``(code, message, location)`` for the cells a state drops because they do not change the geometry (the
    field vignetting factors and the substitutions that repeat the saved value)."""
    lines = text.splitlines()
    records: dict[tuple[int | None, str], list[int]] = defaultdict(list)
    surfaces: list[int] = []
    surface = None
    selectors = []
    for line, raw in enumerate(lines):
        words = raw.lstrip('\ufeff').split()
        if not words:
            continue
        key = words[0].upper()
        if key == "MNUM":
            break
        # Some merit operands share names with configuration operands. The fixed-cell
        # layout (including quoted solve data) identifies an out-of-table record.
        if key == "MOFF" or (len(words) == _FIXED_CELL_WORDS and words[-2] == '""' and
                             key in (*_SURFACE_RECORD, *_FIELD_RECORD, "APER", "APMN", "APMX", "PRAM", "WAVE")):
            raise refuse(E.ROW_INVALID, f"Configuration operand {key} precedes its MNUM record.",
                         SourceLocation(row=line + 1, column=key, section="configurations"))
        if key == "CONF":
            selectors.append(line)
        if key == "SURF" and len(words) == 2:
            surface = _index(words[1], SourceLocation(row=line + 1, column="SURF", section="surfaces"))
            surfaces.append(surface)
        records[surface, key].append(line)
    else:
        return 1, [text]

    location = SourceLocation(row=line + 1, column="MNUM", section="configurations")
    if len(words) not in (2, 3):
        raise refuse(E.ROW_INVALID, "MNUM requires the configuration count and active configuration.", location)
    count = _index(words[1], location)
    # Zemax 6 wrote the count alone; the file opened the first configuration.
    active = _index(words[2], location) if len(words) == 3 else 1
    if not 1 <= active <= count:
        raise refuse(E.VALUE_INVALID, "MNUM requires an active configuration between one and the count.", location)
    table_start = line
    base = lines[:table_start]
    for selector in selectors:
        base[selector] = ''

    groups: dict[tuple[str, int], dict[int, _Cell]] = defaultdict(dict)
    present: set[int] = set()
    noted: set[str] = set()
    for line in range(table_start + 1, len(lines)):
        words = lines[line].split()
        if not words:
            continue
        if words[0].upper() in {"CSUM", "BLNK"}:
            # The file checksum and the record separator follow the table.
            continue
        if words[0].upper() in _VIGNETTING_RECORD or words[0].upper() in {"FLTP", "GLSS"}:
            present.add(_settled_cell(words, line + 1, count, lines, records, notes, noted))
            continue
        cell = _cell(words, line + 1, count, notes)
        if cell is None:
            # The operand is not carried; the row still counts as this configuration being stated.
            present.add(_index(words[2], SourceLocation(row=line + 1, column=words[0].upper(), section="configurations")))
            continue
        config = cell.location.configuration
        assert config is not None
        present.add(config)
        if cell.operand == "MOFF":
            continue
        group = groups[cell.operand, cell.index]
        if config in group:
            raise refuse(E.ROW_INVALID, f"Duplicate {cell.operand} target {cell.index} in configuration {config}.", cell.location)
        group[config] = cell

    if count > 1 and len(present) != count:
        missing = next(n for n in range(1, count + 1) if n not in present)
        raise refuse(E.ROW_INVALID, f"Missing configuration {missing} from the table.",
                     SourceLocation(row=table_start + 1, column="MNUM", section="configurations", configuration=missing))
    edits: dict[tuple[int, int], dict[int, _Cell]] = {}
    changed = set()
    for group in groups.values():
        first = next(iter(group.values()))
        if len(group) != count:
            missing = next(n for n in range(1, count + 1) if n not in group)
            raise refuse(E.ROW_INVALID, f"Missing value for {first.operand} target {first.index} in configuration {missing}.",
                         SourceLocation(row=first.location.row, column=first.operand, surface=first.location.surface,
                                        configuration=missing, section="configurations"))
        target = _destination(first, records, base, notes)
        if target is None:
            continue
        edits[target] = group
        for config, cell in group.items():
            if Decimal(cell.value) != Decimal(group[active].value):
                if cell.operand == "SDIA" and any((cell.index, k) in records for k in ("CLAP", "FLAP")):
                    raise refuse(E.UNSUPPORTED_FEATURE, "SDIA varies a surface with a separate aperture record. "
                                 "Supply one explicit clear aperture per state.", cell.location)
                changed.add(config)
    if changed:
        _check_dependencies(records, surfaces, base, set(groups), min(changed), notes)

    result = []
    for config in range(1, count + 1):
        state = base.copy()
        for (line, slot), group in edits.items():
            raw = state[line]
            words = raw.split()
            words[slot] = group[config].value
            if group[config].operand == "APER" and aperture_locations is not None:
                aperture_locations[config] = group[config].location
            if group[config].operand == "SDIA" and len(words) > 2:
                words[2] = '1'  # The operand explicitly sets the clear semi-diameter in this state.
            state[line] = raw[:len(raw) - len(raw.lstrip())] + ' '.join(words)
        result.append('\n'.join(state) + '\n')
    return active, result
