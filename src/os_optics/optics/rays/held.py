"""Spectral reads for tracing. Keep the light's actual wavelength and qualify only the descendants of this read."""

from __future__ import annotations

from typing import Callable

from ...errors import ErrorCode, Status, ValidationIssue, make_issue
from ..materials.index import MaterialEvaluator
from .hits import HeldData
from .packet import _Packet


def mark(pk: _Packet, at: str, code: ErrorCode, read: float, low: float, high: float,
         report: Callable[[ValidationIssue], None], description: str, *, source: bool = False, material: str | None = None) -> None:
    held = HeldData(at, code.value, (("wavelength_nm", "nm", pk.wavelength_nm, read, low, high),))
    if held in pk.held:
        return
    pk.held = (*pk.held, held)
    if at not in pk.power_scope:
        pk.power_scope = (*pk.power_scope, at)
    report(make_issue(code, Status.OUT_OF_MODEL_SCOPE,
                      f"{description} does not cover {pk.wavelength_nm!r} nm. The trace uses the value at {read!r} nm "
                      "as an estimate. Affected targets remain indeterminate.",
                      location=f"source:{at}" if source else f"surface:{at}", path_id=pk.path_id,
                      wavelength_nm=pk.wavelength_nm, held_wavelength_nm=read, valid_min_nm=low, valid_max_nm=high,
                      **({"material": material} if material else {}),
                      suggested_action="Supply optical data covering the operating wavelength."))


def index_point(pk: _Packet, evaluator: MaterialEvaluator, at: str, report: Callable[[ValidationIssue], None],
                *, source: bool = False) -> float:
    wave = evaluator.trace_wavelength(pk.wavelength_nm)
    if wave != pk.wavelength_nm:
        mark(pk, at, ErrorCode.MATERIAL_OUT_OF_RANGE, wave, *evaluator.band_nm, report,
             f"The index of {evaluator.material_id}", source=source, material=evaluator.material_id.rsplit(":", 1)[-1])
    return wave


def response_point(pk: _Packet, surface_id: str, table, report: Callable[[ValidationIssue], None]) -> float:
    """A points-only gap uses the nearest row, the shorter wavelength in a tie."""
    rows = table.wavelength_nm
    wave = min(rows, key=lambda w: abs(w - pk.wavelength_nm))
    low, high = (rows[0], rows[-1]) if table.interpolation == "linear" else (wave, wave)
    mark(pk, surface_id, ErrorCode.MODEL_WAVELENGTH_OUTSIDE_BAND, wave, low, high, report,
         f"The response at {surface_id} ({table.domain_text()})")
    return wave
