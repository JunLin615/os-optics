"""Preserve in-band design lines on the vacuum wavelength grid used by imported probes."""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

from .._vendor.shared_contracts.design_catalog.material_physics import IndexReferenceV1
from .._vendor.shared_contracts.optical_design.optical_model import ProjectModelMaterialV1
from .errors import ImportWarning, PrescriptionErrorCode as E, ProblemList
from .ir import VACUUM_WAVELENGTH_QUANTUM_NM, Prescription, air_to_vacuum_nm


def _exact_band(reference: IndexReferenceV1) -> tuple[Decimal, Decimal]:
    low, high = map(Decimal, reference.source_band_nm)
    return reference.vacuum_wavelength_exact(low), reference.vacuum_wavelength_exact(high)


def private_vacuum_band(reference: IndexReferenceV1) -> tuple[Decimal, Decimal]:
    """Round inward at probe resolution. The contract also verifies containment on the law's wavelength."""
    low, high = _exact_band(reference)
    step = VACUUM_WAVELENGTH_QUANTUM_NM
    return low.quantize(step, rounding=ROUND_CEILING), high.quantize(step, rounding=ROUND_FLOOR)


def round_private_lines(rx: Prescription, materials: list[ProjectModelMaterialV1], warnings: list[ImportWarning],
                        problems: ProblemList) -> tuple[Decimal, ...]:
    """Round a probe inward only when the *unrounded* line lies within every private air law.

    A rounded wavelength alone is insufficient evidence of an in-band endpoint. Keep the source air lines
    so that a nearby but truly unsupported wavelength never gains coverage through rounding.
    """
    env = rx.environment
    if not materials or not rx.wavelengths_air_nm or env is None:
        return rx.wavelengths_nm
    if len(rx.wavelengths_air_nm) != len(rx.wavelengths_nm):
        problems.add(E.VALUE_INVALID, "the original air and converted vacuum line counts differ", rx.wavelength_location)
        return rx.wavelengths_nm
    bands = [_exact_band(m.index_reference) for m in materials]
    low, high = max(a for a, _ in bands), min(b for _, b in bands)
    lower = max(Decimal(m.valid_band_nm.min_nm) for m in materials)
    upper = min(Decimal(m.valid_band_nm.max_nm) for m in materials)
    result = list(rx.wavelengths_nm)
    for i, air in enumerate(rx.wavelengths_air_nm):
        if i != rx.primary_wavelength_index and i < len(rx.wavelength_weights) and not rx.wavelength_weights[i]:
            continue
        exact = air_to_vacuum_nm(air, env.temperature_c, env.pressure_pa)
        rounded = result[i]
        if exact.quantize(VACUUM_WAVELENGTH_QUANTUM_NM) != rounded:
            problems.add(E.VALUE_INVALID, f"air line {air} nm does not convert to {rounded} nm in vacuum", rx.wavelength_location)
        elif not low <= exact <= high:
            problems.add(E.MATERIAL_OUTSIDE_BAND, f"air line {air} nm is outside the supported material interval "
                         f"({low}-{high} nm in vacuum) before rounding", rx.wavelength_location)
        elif not lower <= rounded <= upper and lower <= upper:
            result[i] = lower if rounded < lower else upper
            warnings.append(ImportWarning("CONVERSION_ROUNDED", f"air line {air} nm converts to {exact} nm in vacuum, "
                                          f"rounded inward to {result[i]} nm to stay within the material data",
                                          rx.wavelength_location))
    return tuple(result)
