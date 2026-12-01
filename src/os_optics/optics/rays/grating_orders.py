"""Diffraction-order power shared by traced branches and the reported grating table."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from ...contracts.optics import POLARIZATION_MATCH_FRACTION
from ...errors import QuantityState
from ...math.vectors import correctly_rounded_sum
from ..surfaces.grating import AOI_MATCH_DEG, GratingG, GratingReading


class _OrderResultFields(TypedDict):
    power_state: QuantityState
    power_W: float | None
    power_upper_bound_W: float | None
    power_out_of_scope_at: tuple[str, ...]
    efficiency: float | None
    relative_response: float | None
    polarization_state: QuantityState
    phase_state: QuantityState


@dataclass(frozen=True)
class OrderShare:
    """One order's fraction of incident power and its TE and TM efficiencies.

    When the fraction is unknown, ``bound`` limits it. An unpolarized table's mean is kept in ``stated``.
    """

    fraction: float | None = None
    bound: float = 1.0
    te: float = 0.0
    tm: float = 0.0
    polarization_open: bool = False
    stated: float | None = None

    def upper_bound_W(self, incident_W: float) -> float:
        return incident_W * self.bound


@dataclass(frozen=True)
class GratingShares:
    """A response for one pass, shared by the outgoing branches and the reported order table.

    An absolute TE/TM reading weights each order by the beam's ``f_s`` and ``f_p``. Other readings
    can supply per-order bounds, stated means or relative values. ``absorbed`` is the absorbed fraction.
    """

    reading: GratingReading | None = None
    f_s: float = 1.0
    f_p: float = 0.0
    polarization_open: bool = False
    absorbed: float = 0.0
    bounds: dict[int, float] = field(default_factory=dict)
    stated: dict[int, float] = field(default_factory=dict)
    relative: dict[int, float] = field(default_factory=dict)

    def of(self, m: int) -> OrderShare:
        if self.reading is None:
            return OrderShare(bound=self.bounds.get(m, 1.0), stated=self.stated.get(m))
        if m not in self.reading.efficiency_te:  # an order the table does not represent: at most what it leaves
            listed = correctly_rounded_sum(
                self.f_s * self.reading.efficiency_te[k] + self.f_p * self.reading.efficiency_tm[k]
                for k in self.reading.efficiency_te
            )
            return OrderShare(bound=max(1.0 - listed - self.absorbed, 0.0))
        te, tm = self.reading.efficiency_te[m], self.reading.efficiency_tm[m]
        return OrderShare(fraction=self.f_s * te + self.f_p * tm, te=te, tm=tm, polarization_open=self.polarization_open)

    def result_fields(self, order: int, incident_W: float, *, propagates: bool, known_power: bool,
                      power_scope: tuple[str, ...], polarization_open: bool) -> _OrderResultFields:
        """Power and polarization of a reported order, using the same share as its outgoing branch."""
        share = self.of(order)
        watts = None
        if not propagates:
            power_state = QuantityState.NOT_APPLICABLE
        elif power_scope and known_power:
            power_state = QuantityState.OUT_OF_MODEL_SCOPE
        elif share.fraction is not None and known_power:
            power_state = QuantityState.KNOWN
            watts = incident_W * share.fraction
        else:
            power_state = QuantityState.BOUNDED

        known = share.fraction is not None and known_power
        if not propagates:
            polarization_state = QuantityState.NOT_APPLICABLE
        elif known and not (share.polarization_open or polarization_open):
            polarization_state = QuantityState.KNOWN
        else:
            polarization_state = QuantityState.UNKNOWN
        efficiency = share.fraction if known else share.stated
        return {
            "power_state": power_state,
            "power_W": watts,
            "power_upper_bound_W": share.upper_bound_W(incident_W) if power_state is QuantityState.BOUNDED else None,
            "power_out_of_scope_at": power_scope if propagates and known_power else (),
            "efficiency": efficiency if propagates else None,
            "relative_response": self.relative.get(order) if propagates else None,
            "polarization_state": polarization_state,
            "phase_state": QuantityState.UNKNOWN if propagates else QuantityState.NOT_APPLICABLE,
        }


def response_shares(g: GratingG, wavelength_nm: float, *, from_pos: bool, incidence: float, conical: float,
                    j_s: NDArray[np.complex128], j_p: NDArray[np.complex128], known_power: bool,
                    report_unavailable: Callable[[str, str, str], None]) -> GratingShares:
    """Interpret the response at the wavelength, incidence and polarization of this pass.

    Inside its stated domain, an absolute TE/TM table gives the two incoherent contributions to
    each order's power. Polarization stays known for a pure TE or TM beam or a polarization-independent
    reading. An unpolarized mean gives an upper bound of twice the mean, capped at the incident power.
    """
    r = g.response
    if r is None:
        if known_power:
            report_unavailable("NO_RESPONSE", "it states no order response", "state the grating's response per wavelength, "
                               "angle of incidence and order to obtain the order powers")
        return GratingShares()
    if not g.reflection and from_pos:
        if known_power:
            report_unavailable("OTHER_SIDE", "its response holds for light travelling along its local +Z, and this light travels "
                               "against it", "turn the grating, or state the response of this side in another model")
        return GratingShares()
    if not conical <= r.max_conical_angle_deg + AOI_MATCH_DEG:
        if known_power:
            report_unavailable("CONICAL", f"the chief ray arrives {conical:.6g} deg from the plane perpendicular to the grooves, and "
                               f"its response holds up to {r.max_conical_angle_deg:g} deg",
                               "state the conical angle the response holds for (max_conical_angle_deg), or align the grooves")
        return GratingShares()
    reading = r.at(wavelength_nm, incidence)
    if reading is None:
        if known_power:
            report_unavailable("OUT_OF_DOMAIN", f"at {incidence:.6g} deg it lies outside the response, stated for {r.domain_text()}",
                               "state the response at this wavelength and angle, or use a source and pose inside its domain")
        return GratingShares()
    if r.normalization == "relative":
        if known_power:
            report_unavailable("RELATIVE", "its response is relative, not a fraction of the incident power",
                               "state an absolute response to obtain the order powers")
        return GratingShares(relative=dict(reading.efficiency_te))
    if r.polarization_basis == "unpolarized":
        if known_power:
            report_unavailable("UNPOLARIZED", "its response states the mean of TE and TM, and the traced beam is fully polarized",
                               "state the TE and TM response (equal, where the response does not depend on the polarization)")
        return GratingShares(
            bounds={m: min(1.0, 2.0 * v) for m, v in reading.efficiency_te.items()},
            stated=dict(reading.efficiency_te),
        )
    if not known_power:
        return GratingShares(bounds={m: max(reading.efficiency_te[m], reading.efficiency_tm[m]) for m in reading.efficiency_te})
    p_s, p_p = float(np.abs(j_s[0]) ** 2), float(np.abs(j_p[0]) ** 2)
    total = p_s + p_p
    f_s, f_p = (p_s / total, p_p / total) if total > 0.0 else (1.0, 0.0)
    independent = all(reading.efficiency_te[m] == reading.efficiency_tm[m] for m in reading.efficiency_te)
    return GratingShares(
        reading=reading, f_s=f_s, f_p=f_p,
        polarization_open=min(f_s, f_p) > POLARIZATION_MATCH_FRACTION and not independent,
        absorbed=f_s * reading.absorption_te + f_p * reading.absorption_tm,
    )
