"""A local, explicitly selected set of AGF records for the prescription catalog interface.

Only the requested designations become contract materials. The directory, release label, file digests and any
substitutions belong to the caller. This reader neither searches a filesystem nor changes the active public catalog.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from types import MappingProxyType
from typing import Any

from pydantic import TypeAdapter, ValidationError

from .._vendor.shared_contracts.common.decimal_string import MAX_DECIMAL_INPUT_LENGTH, decimal_to_string, read_decimal
from .._vendor.shared_contracts.design_catalog import FactStatus, WavelengthBandV1
from .._vendor.shared_contracts.design_catalog.material_physics import (
    STANDARD_REFERENCE_AIR,
    CatalogueTag,
    HerzbergerDispersionV1,
    IndexReferenceV1,
    InternalTransmittanceLossV1,
    MaterialIdentityV1,
    PowerSeriesDispersionV1,
    SchottThermoOpticV1,
)
from .._vendor.shared_contracts.design_catalog.optical_catalog import (
    CatalogVersion,
    PublicMaterialV1,
    SellmeierDispersionV1,
)
from ..units import NM_PER_UM
from .air_band import private_vacuum_band
from .errors import PrescriptionErrorCode as E, SourceLocation, refuse
from .surface_table import C_LINE_AIR_NM, D_LINE_AIR_NM, F_LINE_AIR_NM

#: Limit the absolute base-10 exponent of a nonzero AGF number before converting units or evaluating a law.
_MAX_AGF_EXPONENT = 300
# Allow the rounding of nominal d-line data in a glass catalogue. Check only lines in the stated law band.
ND_TOLERANCE = Decimal("0.00005")
VD_TOLERANCE = Decimal("0.01")
# Project copies carry the source edition in the same field as a public-catalog copy. Its prefix distinguishes
# a local selection when a saved Project is exported on a machine with an unrelated active public release.
AGF_EDITION_PREFIX = "Local AGF "


@dataclass(frozen=True)
class AgfSource:
    """One original file and its separately trusted SHA-256. Give an encoding for a legacy code page."""

    data: bytes = field(repr=False)
    sha256: str
    manufacturer: str | None = None
    encoding: str | None = None

    def _lines(self, tag: str) -> list[str]:
        if not isinstance(self.data, bytes) or not self.data:
            raise refuse(E.TEXT_INVALID, f"{tag}: supply the nonempty AGF file as bytes")
        actual = hashlib.sha256(self.data).hexdigest()
        if not isinstance(self.sha256, str) or self.sha256.lower() != actual:
            raise refuse(E.MATERIAL_INVALID, f"{tag}: AGF SHA-256 mismatch (expected {self.sha256!r}, read {actual})")
        encoding = self.encoding
        if encoding is None:
            encoding = "utf-16" if self.data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        try:
            return self.data.decode(encoding).lstrip("\ufeff").splitlines()
        except (UnicodeError, LookupError, TypeError) as exc:
            raise refuse(E.TEXT_INVALID, f"{tag}: cannot decode AGF as {encoding!r} ({exc})") from None


@dataclass(frozen=True)
class _Record:
    material: PublicMaterialV1
    source_sha256: str
    record_sha256: str
    formula: int
    row: int
    nd: Decimal | None

    def report(self) -> dict[str, Any]:
        material = self.material
        thermo = material.thermo_optic
        return {
            "catalogue_tag": material.identity.catalogue_tags[0],
            "source_sha256": self.source_sha256,
            "record_sha256": self.record_sha256,
            "source_row": self.row,
            "formula": self.formula,
            "dispersion_kind": material.dispersion.kind,
            "reference_temperature_c": None if thermo is None else thermo.reference_temperature_c,
            "valid_temperature_c": None if thermo is None else thermo.valid_temperature_c,
            "source_band_air_nm": list(material.index_reference.source_band_nm),
            "nd": None if self.nd is None else decimal_to_string(self.nd),
        }


@dataclass(frozen=True)
class AgfCatalog:
    """In-memory catalog for ``catalog=`` and material queries. Build with ``read_agf_catalog``."""

    catalog_version: str
    _records: Mapping[str, _Record]
    substitutions: Mapping[str, str]

    @property
    def materials(self) -> tuple[PublicMaterialV1, ...]:
        return tuple(record.material for record in self._records.values())

    def material(self, material_id: str) -> PublicMaterialV1 | None:
        record = self._records.get(material_id)
        return record.material if record is not None else None

    def coating(self, coating_id: str) -> None:
        # AGF supplies no coating records. Never fall through to a different catalog.
        return None

    def _selected(self, material_id: str) -> _Record:
        if not isinstance(material_id, str) or material_id not in self._records:
            raise refuse(E.GLASS_UNKNOWN, f"{material_id!r} is not selected in AGF catalog {self.catalog_version}")
        return self._records[material_id]

    def record(self, material_id: str) -> dict[str, Any]:
        """Source identity and dispersion metadata for one selected material."""
        return self._selected(material_id).report()

    def indices(self, material_id: str, wavelengths_air_nm: Sequence[Any]) -> tuple[Decimal, ...]:
        """Relative indices at the AGF law's air wavelengths in nm, at its reference temperature."""
        from ..native_library.materials import dispersion_index

        material = self._selected(material_id).material
        low, high = map(Decimal, material.index_reference.source_band_nm)
        if (not isinstance(wavelengths_air_nm, Sequence) or isinstance(wavelengths_air_nm, (str, bytes))
                or not wavelengths_air_nm):
            raise refuse(E.OPTIONS_INVALID, "give a nonempty sequence of AGF air wavelengths in nm")
        values = []
        for number in wavelengths_air_nm:
            wave = read_decimal(number)
            if wave is None or not low <= wave <= high:
                raise refuse(E.MATERIAL_OUTSIDE_BAND, f"{material_id}: expected an air wavelength in {low}-{high} nm, got {number!r}")
            values.append(dispersion_index(material.dispersion, wave))
        return tuple(values)


def _number(text: str) -> Decimal:
    value = read_decimal(text)
    if value is None or (value and abs(value.adjusted()) > _MAX_AGF_EXPONENT):
        raise ValueError(f"invalid AGF number {text!r}")
    return value


def _law(formula: int, cd: list[Decimal]):
    if len(cd) < 6 or any(cd[6:]):
        raise ValueError("expected six CD coefficients with optional zero padding")
    values = tuple(decimal_to_string(x) for x in cd[:6])
    if formula == 1:
        return PowerSeriesDispersionV1(coefficients=values, exponents=(0, 2, -2, -4, -6, -8))
    if formula == 2:
        return SellmeierDispersionV1(b=values[::2], c_um2=values[1::2])
    if formula == 3:
        return HerzbergerDispersionV1(coefficients=values)
    raise ValueError(f"unsupported AGF formula {formula}, supported formulas are 1, 2 and 3")


def _check_nominal(material: PublicMaterialV1, nd: Decimal, vd: Decimal) -> Decimal | None:
    from ..native_library.materials import dispersion_index

    low, high = map(Decimal, material.index_reference.source_band_nm)
    if not low <= D_LINE_AIR_NM <= high:
        return None
    law = material.dispersion
    calculated = dispersion_index(law, D_LINE_AIR_NM)
    if abs(calculated - nd) > ND_TOLERANCE:
        raise ValueError(f"NM n_d {nd} disagrees with CD n_d {calculated} by more than {ND_TOLERANCE}")
    if low <= F_LINE_AIR_NM and C_LINE_AIR_NM <= high:
        difference = dispersion_index(law, F_LINE_AIR_NM) - dispersion_index(law, C_LINE_AIR_NM)
        if not difference or abs((calculated - 1) / difference - vd) > VD_TOLERANCE:
            raise ValueError(f"NM V_d {vd} disagrees with CD dispersion (tolerance {VD_TOLERANCE})")
    return calculated


def _record(source: AgfSource, tag: str, material_id: str, row: int, lines: list[str]) -> _Record:
    nm = lines[0].split()[1:]
    if len(nm) < 5:
        raise ValueError("NM needs a designation, formula number, glass code, n_d and V_d")
    designation, formula = nm[0], int(nm[1])
    fields: dict[str, list[Decimal]] = {}
    transmission = []
    for line in lines[1:]:
        words = line.split()
        if not words:
            continue
        key = words[0].upper()
        if key == "IT":
            if len(words) != 4:
                raise ValueError("IT needs wavelength in um, internal transmittance and sample thickness in mm")
            wave, fraction, depth = map(_number, words[1:])
            transmission.append((wave * NM_PER_UM, fraction, depth))
        elif key in {"CD", "LD", "TD"}:
            if key in fields:
                raise ValueError(f"duplicate {key} line")
            fields[key] = list(map(_number, words[1:]))
    if len(fields.get("LD", ())) != 2:
        raise ValueError("expected an LD wavelength interval in um")
    law = _law(formula, fields.get("CD", []))
    band = tuple(decimal_to_string(x * NM_PER_UM) for x in fields["LD"])
    reference = IndexReferenceV1(
        wavelength="AIR", index="RELATIVE_TO_AIR", reference_air=STANDARD_REFERENCE_AIR,
        source_band_nm=band, stated_by="CATALOGUE_FORMAT", basis="AGF CD and LD use air wavelengths and relative indices.")
    low, high = private_vacuum_band(reference)
    thermo = None
    if "TD" in fields:
        if len(fields["TD"]) != 7:
            raise ValueError("TD needs six coefficients and a reference temperature in C")
        keys = ("d0", "d1", "d2", "e0", "e1", "lambda_tk_um", "reference_temperature_c")
        thermo = SchottThermoOpticV1(**dict(zip(keys, map(decimal_to_string, fields["TD"]), strict=True)),
                                     basis="AGF TD. No temperature interval stated.")
    loss = None
    if transmission:
        waves, fractions, depths = zip(*sorted(transmission), strict=True)
        loss = InternalTransmittanceLossV1(
            wavelength_nm=tuple(map(decimal_to_string, waves)), internal_transmittance=tuple(map(decimal_to_string, fractions)),
            thickness_mm=tuple(map(decimal_to_string, depths)), basis="AGF IT at the stated sample thicknesses.")
    digest = source.sha256.lower()
    maker = f" ({source.manufacturer})" if source.manufacturer else ""
    identity = MaterialIdentityV1(
        manufacturer=source.manufacturer, designation=designation, catalogue_tags=(tag,),
        source_edition=f"{AGF_EDITION_PREFIX}{tag}:{designation}{maker} SHA-256 {digest}")
    material = PublicMaterialV1(
        material_id=material_id, display_name=designation, status=FactStatus.SPECIFIED, identity=identity, dispersion=law,
        basis=f"User-supplied AGF {tag}:{designation}, formula {formula}.",
        valid_band_nm=WavelengthBandV1(min_nm=decimal_to_string(low), max_nm=decimal_to_string(high), status=FactStatus.SPECIFIED),
        index_reference=reference, thermo_optic=thermo, bulk_loss=loss)
    nd = _check_nominal(material, _number(nm[3]), _number(nm[4]))
    record_hash = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return _Record(material, digest, record_hash, formula, row, nd)


def read_agf_catalog(sources: Mapping[str, AgfSource], *, catalog_version: str, materials: Mapping[str, str],
                     substitutions: Mapping[str, str] | None = None) -> AgfCatalog:
    """Build a pinned, strictly named catalog for prescription import and export.

    Keys of ``sources`` are catalogue tags, e.g. those of the file's GCAT. ``materials`` maps a stable Project
    material id to ``TAG:DESIGNATION``. ``substitutions`` explicitly replaces a name as written by one of these ids.
    ``catalog_version`` is the caller's release label (YYYY-MM-DD.N). Any failed selection refuses the entire catalog.
    """
    if not isinstance(sources, Mapping) or not sources or not isinstance(materials, Mapping) or not materials:
        raise refuse(E.OPTIONS_INVALID, "AGF sources and materials must be nonempty mappings")
    if substitutions is not None and not isinstance(substitutions, Mapping):
        raise refuse(E.OPTIONS_INVALID, "AGF substitutions must map original names to selected material ids")
    selections: dict[tuple[str, str], tuple[AgfSource, int, list[str]]] = {}
    tags: set[str] = set()
    duplicates: set[tuple[str, str]] = set()
    try:
        TypeAdapter(CatalogVersion).validate_python(catalog_version)
        for name, source in sources.items():
            tag = TypeAdapter(CatalogueTag).validate_python(name.upper() if isinstance(name, str) else name)
            if tag in tags or not isinstance(source, AgfSource):
                raise refuse(E.OPTIONS_INVALID, f"AGF tag {tag} needs exactly one AgfSource")
            tags.add(tag)
            lines = source._lines(tag)
            starts = [i for i, line in enumerate(lines) if (parts := line.split(maxsplit=1)) and parts[0].upper() == "NM"]
            for start, end in zip(starts, [*starts[1:], len(lines)]):
                nm = lines[start].split()
                if len(nm) < 2:
                    raise refuse(E.MATERIAL_INVALID, f"{tag}: NM without a designation", SourceLocation(row=start + 1))
                key = tag, nm[1].upper()
                if key in selections:
                    duplicates.add(key)
                selections[key] = source, start + 1, lines[start:end]
    except ValidationError as exc:
        raise refuse(E.OPTIONS_INVALID, f"invalid AGF catalog version or tag: {exc.errors()[0]['msg']}") from None
    records: dict[str, _Record] = {}
    selected: set[tuple[str, str]] = set()
    for material_id, name in materials.items():
        if not isinstance(material_id, str) or not isinstance(name, str) or name.count(":") != 1:
            raise refuse(E.OPTIONS_INVALID, "AGF materials maps a stable material id to TAG:DESIGNATION")
        tag, designation = name.upper().split(":")
        key = tag, designation
        if key in duplicates or key in selected:
            raise refuse(E.GLASS_AMBIGUOUS, f"{name}: use exactly one AGF record and one material id per designation and tag")
        if key not in selections:
            raise refuse(E.GLASS_UNKNOWN, f"{name}: no such AGF record in the selected sources ({', '.join(sorted(tags))})")
        selected.add(key)
        source, row, lines = selections[key]
        try:
            with localcontext() as context:
                context.prec = MAX_DECIMAL_INPUT_LENGTH + 4  # preserve all digits when converting um to nm
                records[material_id] = _record(source, tag, material_id, row, lines)
        except (ValueError, ArithmeticError) as exc:
            detail = exc.errors()[0]["msg"] if isinstance(exc, ValidationError) else str(exc)
            raise refuse(E.MATERIAL_INVALID, f"{name}: {detail}", SourceLocation(row=row, section="materials")) from None
    replacements: dict[str, str] = {}
    for name, target in (substitutions or {}).items():
        if (not isinstance(name, str) or not name.strip() or name.upper().startswith("ID:") or name.upper() in replacements
                or not isinstance(target, str) or target not in records):
            raise refuse(E.OPTIONS_INVALID, f"invalid AGF substitution {name!r} -> {target!r}, give a unique name and a selected material id")
        replacements[name.upper()] = target
    return AgfCatalog(catalog_version, MappingProxyType(dict(sorted(records.items()))), MappingProxyType(replacements))


def compare_agf_materials(before: AgfCatalog, after: AgfCatalog, *, wavelengths_air_nm: Sequence[Any]) -> list[dict[str, Any]]:
    """Compare stable ids across two editions using their own reference temperatures and the same air lines in nm."""
    rows = []
    for material_id in sorted(set(before._records) | set(after._records)):
        row: dict[str, Any] = {"material_id": material_id}
        spectra = []
        for key, catalog in (("before", before), ("after", after)):
            material = catalog.material(material_id)
            row[key] = None
            if material is not None:
                values = catalog.indices(material_id, wavelengths_air_nm)
                spectra.append(values)
                row[key] = {**catalog.record(material_id), "catalog_version": catalog.catalog_version,
                            "designation": material.identity.designation, "manufacturer": material.identity.manufacturer,
                            "relative_indices": list(map(decimal_to_string, values))}
        row["wavelengths_air_nm"] = list(map(str, wavelengths_air_nm))
        row["record_equal"] = row["max_abs_delta_n"] = None
        if len(spectra) == 2:
            row["record_equal"] = row["before"]["record_sha256"] == row["after"]["record_sha256"]
            row["max_abs_delta_n"] = decimal_to_string(max(abs(a - b) for a, b in zip(*spectra, strict=True)))
        rows.append(row)
    return rows


__all__ = ["AgfCatalog", "AgfSource", "compare_agf_materials", "read_agf_catalog"]
