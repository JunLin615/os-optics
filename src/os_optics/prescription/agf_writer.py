"""Write the Project glasses used by a surface table as an independent AGF catalogue."""

from __future__ import annotations

import hashlib
from decimal import Context, Decimal, localcontext

from .._vendor.shared_contracts.common.decimal_string import MAX_DECIMAL_INPUT_LENGTH, decimal_to_string
from .._vendor.shared_contracts.design_catalog.material_physics import STANDARD_REFERENCE_AIR
from ..native_library.materials import design_index, dispersion_index
from ..units import NM_PER_UM
from .agf import AgfSource, read_agf_catalog
from .errors import PrescriptionImportError
from .export_report import EXACT, REFUSED, ExportCode as C, ExportEntry
from .surface_table import C_LINE_AIR_NM, D_LINE_AIR_NM, F_LINE_AIR_NM

_DEFAULT_TEMPERATURE_C = 20

_TOLERANCE = Decimal("1e-9")


def _cd(law):
    if law.kind == "POWER_SERIES":
        powers = (0, 2, -2, -4, -6, -8)
        if set(law.exponents) <= set(powers):
            values = [sum((Decimal(a) for a, e in zip(law.coefficients, law.exponents) if e == p), Decimal(0)) for p in powers]
            return 1, list(map(decimal_to_string, values))
    if law.kind == "SELLMEIER" and len(law.b) == 3:
        return 2, [a for pair in zip(law.b, law.c_um2) for a in pair]
    if law.kind == "HERZBERGER":
        return 3, list(law.coefficients)
    raise ValueError(f"{law.kind} does not fit AGF formulas 1, 2 or 3")


def _um(nm):
    return decimal_to_string(Decimal(nm) / NM_PER_UM)


def _lines(material, losses):
    formula, cd = _cd(material.dispersion)
    reference = material.index_reference
    if not (reference and reference.air_wavelength and reference.relative_to_air and reference.reference_air == STANDARD_REFERENCE_AIR):
        raise ValueError("AGF requires air wavelengths and relative indices at 20 C and 101325 Pa")
    low, high = reference.source_band_nm
    if Decimal(low) > F_LINE_AIR_NM or Decimal(high) < C_LINE_AIR_NM:
        raise ValueError("Cannot state n_d and V_d outside the source band")
    d, f, c = (dispersion_index(material.dispersion, wave) for wave in (D_LINE_AIR_NM, F_LINE_AIR_NM, C_LINE_AIR_NM))
    if f == c:
        raise ValueError("V_d is undefined for equal F and C indices")
    if set(losses) - {"bulk_loss", "thermo_optic"}:
        raise ValueError(f"AGF cannot state all declared loss fields {losses}")
    lines = [f"NM {material.material_id} {formula} 0 {d:.18g} {(d - 1) / (f - c):.18g}", "CD " + " ".join(cd), f"LD {_um(low)} {_um(high)}"]
    td = material.thermo_optic
    if td:
        if Decimal(td.reference_temperature_c) != _DEFAULT_TEMPERATURE_C or td.valid_temperature_c:
            raise ValueError("This writer supports TD at 20 C without a stated temperature interval")
        lines.append(f"TD {td.d0} {td.d1} {td.d2} {td.e0} {td.e1} {td.lambda_tk_um} {td.reference_temperature_c}")
    loss = material.bulk_loss
    if loss:
        if loss.kind != "INTERNAL_TRANSMITTANCE":
            raise ValueError(f"AGF IT cannot encode {loss.kind}")
        lines.extend(f"IT {_um(w)} {v} {t}" for w, v, t in zip(loss.wavelength_nm, loss.internal_transmittance, loss.thickness_mm))
    return lines


def write_agf(table, glass, catalog, document):
    entries = []
    lines = []
    materials = {m.material_id: m for m in document.model_materials or ()}
    names = set()
    if not table.materials:
        return None, [ExportEntry(C.MATERIAL_UNREPRESENTABLE, REFUSED, "No glass used by this table.", "model_materials")]
    for item in table.materials:
        key = item.material_id
        try:
            if key.upper() in names or ":" in key or not key.isascii() or len(key.split()) != 1:
                raise ValueError("An AGF designation must be a unique case-insensitive ASCII token without a colon")
            names.add(key.upper())
            with localcontext(Context(prec=MAX_DECIMAL_INPUT_LENGTH + 4)):
                lines.extend(_lines(materials[key], item.loss_fields))
            entries.append(ExportEntry(C.MATERIAL_DEFINED_IN_FILE, EXACT, f"AGF designation {key} uses the Project index law.", key))
        except (ValueError, ArithmeticError) as exc:
            entries.append(ExportEntry(C.MATERIAL_UNREPRESENTABLE, REFUSED, str(exc), key, "model_materials"))
    if any(entry.status == REFUSED for entry in entries):
        return None, entries
    return "\n".join(lines) + "\n", entries


def check_agf(text, table, document, entries):
    """Read exactly the output bytes. The catalogue label exists only inside this in-memory comparison."""
    data = text.encode("ascii")
    source = AgfSource(data, hashlib.sha256(data).hexdigest())
    selection = {m.material_id: "EXPORT:" + m.material_id for m in table.materials}
    models = {m.material_id: m for m in document.model_materials or ()}
    summary = {"reader": "read_agf_catalog", "independent": False, "opened": False}
    key = "model_materials"
    try:
        catalog = read_agf_catalog({"EXPORT": source}, catalog_version="2000-01-01.1", materials=selection)
        summary["opened"] = True
        worst = Decimal(0)
        for key in selection:
            old, new = models[key], catalog.material(key)
            d = old.index_reference.vacuum_wavelength_exact(D_LINE_AIR_NM)
            for wave in (d, *table.wavelengths_vacuum_nm):
                for model in (old, new):
                    if not Decimal(model.valid_band_nm.min_nm) <= wave <= Decimal(model.valid_band_nm.max_nm):
                        raise ValueError(f"{wave} nm is outside the material band")
                delta = abs(design_index(old, old.dispersion, wave) - design_index(new, new.dispersion, wave))
                worst = max(worst, delta)
                if delta > _TOLERANCE:
                    raise ValueError(f"Index differs by {delta} at {wave} nm")
        summary["max_index_difference"] = float(worst)
    except (PrescriptionImportError, ArithmeticError, ValueError) as exc:
        entries.append(ExportEntry(C.READBACK_FAILED, REFUSED, str(exc), key, "model_materials"))
    return summary
