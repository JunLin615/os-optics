"""Discover source-qualified, optional throughput budgets by material and wavelength."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from importlib.resources import files
from typing import Any

# Catalogue identities with an established composition. Avoid matching arbitrary customer glass names by prefix.
_FAMILIES = {
    "Si": {"SI", "SILICON", "SI_FREY2006", "SI_CHANDLER2005"},
    "Ge": {"GE", "GERMANIUM", "CRYSTRAN_GE", "GE_BURNETT2016", "GE_FREY2006"},
    "ZnSe": {"ZNSE", "ZINC SELENIDE", "MOLTECH_CVD-ZNSE", "ZNSE_HOWE2026_FAIRFIELD"},
}


def material_family(material_id: str) -> str | None:
    key = material_id.strip().upper().removeprefix("ID:")
    return next((family for family, ids in _FAMILIES.items() if key in ids), None)


@lru_cache(maxsize=1)
def _options() -> dict[str, dict]:
    data = json.loads(files("os_optics").joinpath("material_budget_options.v1.json").read_bytes())
    if (data["schema"], data["schema_version"]) != ("opensci.material_budget_options", "1"):
        raise ValueError("unsupported material budget evidence edition")
    rows = {o["option_id"]: o for o in data["options"]}
    if len(rows) != len(data["options"]):
        raise ValueError("duplicate material budget option ID")
    return rows


def budget_option(option_id: str) -> dict:
    try:
        return deepcopy(_options()[option_id])
    except KeyError:
        raise ValueError(f"unknown material budget option: {option_id}") from None


def option_content_sha256(option: dict) -> str:
    encoded = json.dumps(option, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _band_um(band_nm) -> tuple[Decimal, Decimal]:
    try:
        lo, hi = (Decimal(str(value)) / 1000 for value in band_nm)
        if lo.is_finite() and hi.is_finite() and 0 < lo <= hi:
            return lo, hi
    except (InvalidOperation, TypeError, ValueError):
        pass
    raise ValueError("band_nm needs two positive finite vacuum wavelengths in increasing order (equal for one line)")


def coverage(option: dict, band_nm) -> str:
    """Relationship of the requested vacuum wavelength band to the published statistic."""
    lo, hi = _band_um(band_nm)
    if option["spectral_scope"] == "listed_wavelengths":
        return "listed_points" if any(lo <= Decimal(w) <= hi for w, _ in option["points_um"]) else "none"
    first, last = map(Decimal, option["band_um"])
    if option["spectral_scope"] == "band_average":
        return "manufacturer_average" if (lo, hi) == (first, last) else "none"
    if first <= lo and hi <= last:
        return "full_band"
    return "partial_band" if max(lo, first) <= min(hi, last) else "none"


def discover(material_id: str, band_nm) -> dict[str, Any]:
    _band_um(band_nm)
    family = material_family(material_id)
    matching = []
    for option in _options().values():
        if option["material"] == family:
            scope = coverage(option, band_nm)
            if scope != "none":
                matching.append({**deepcopy(option), "coverage": scope})
    return {"material": material_id, "family": family, "band_nm": list(band_nm), "skip_available": True,
            "matching_basis": "Composition and wavelength. A selected budget assumes its stated grade, specimen or finished window.",
            "options": matching}
