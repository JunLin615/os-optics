"""Spectral reads for tracing. Keep the light's actual wavelength and qualify only the descendants of this read."""

from __future__ import annotations

from typing import Callable

from ...errors import ErrorCode, Status, ValidationIssue, make_issue
from ...errors.issues import ContextValue
from ..materials.index import MaterialEvaluator
from ..polarization.faraday import FaradayResponse, RetardanceTable
from .hits import HeldData
from .packet import _Packet


def mark(pk: _Packet, at: str, code: ErrorCode, read: float, low: float, high: float,
         report: Callable[[ValidationIssue], None], description: str, *, source: bool = False, material: str | None = None,
         **facts: ContextValue) -> None:
    held = HeldData(at, code.value, (("wavelength_nm", "nm", pk.wavelength_nm, read, low, high),))
    if held in pk.held:
        return
    pk.held = (*pk.held, held)
    if at not in pk.power_scope:
        pk.power_scope = (*pk.power_scope, at)
    report(make_issue(code, Status.OUT_OF_MODEL_SCOPE,
                      f"{description} does not cover the incident wavelength, so the trace uses the nearest stated value as an estimate.",
                      location=f"source:{at}" if source else f"surface:{at}", path_id=pk.path_id,
                      wavelength_nm=pk.wavelength_nm, held_wavelength_nm=read, valid_min_nm=low, valid_max_nm=high,
                      **({"material": material} if material else {}), **facts,
                      suggested_action="Supply optical data covering the operating wavelength."))


def index_point(pk: _Packet, evaluator: MaterialEvaluator, at: str, report: Callable[[ValidationIssue], None],
                *, source: bool = False) -> float:
    wave = evaluator.trace_wavelength(pk.wavelength_nm)
    if wave != pk.wavelength_nm:
        mark(pk, at, ErrorCode.MATERIAL_OUT_OF_RANGE, wave, *evaluator.band_nm, report,
             f"The index of {evaluator.material_id}", source=source, material=evaluator.material_id.rsplit(":", 1)[-1])
    return wave


def response_point(pk: _Packet, surface_id: str, table: FaradayResponse | RetardanceTable,
                   report: Callable[[ValidationIssue], None]) -> float:
    """A points-only gap uses the nearest row, the shorter wavelength in a tie."""
    rows = table.wavelength_nm
    wave = min(rows, key=lambda w: abs(w - pk.wavelength_nm))
    low, high = (rows[0], rows[-1]) if table.interpolation == "linear" else (wave, wave)
    mark(pk, surface_id, ErrorCode.MODEL_WAVELENGTH_OUTSIDE_BAND, wave, low, high, report,
         "The response table", table_wavelengths_nm=list(rows), point_tolerance_rel=0.0,
         points_only=len(rows) == 1 or table.interpolation == "points_only",
         nearest_row_quantities=["retardance"] if isinstance(table, RetardanceTable) else ["rotation", "transmittance"])
    return wave
