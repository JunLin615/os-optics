"""Diffraction orders, their response shares, child packets and measured power bounds."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

from ....config import NumericalConfig
from ....contracts.optics import POLARIZATION_MATCH_FRACTION
from ....contracts.results import GratingOrderResult
from ....errors import ErrorCode, QuantityState, Status, make_issue
from ....math.exact_linalg import Array, CArray
from ....math.exact_trig import atan2_deg, incidence_deg
from ....math.vectors import correctly_rounded_sum, dot, normalize
from ....scene.model import InteractionG, SurfaceG
from ...gaussian import apply_grating
from ...materials.library import MaterialLibrary
from ...surfaces import Hits
from ...surfaces.grating import AOI_MATCH_DEG, GratingG, GratingReading, diffracted, propagating_orders
from ..held import index_point
from ..operations import PacketOperations, TraceAccounting
from ..packet import _Packet
from ..records import (
    BLOCKED_BACK,
    GRATING_ORDERS,
    MATERIAL_RANGE,
    MEDIUM_MISMATCH,
    SINK_ELEMENT_TRANSMISSION_LOSS,
    ZERO_POWER,
    TraceOutput,
)
from . import crystal as crystal_optics
from . import interfaces

# Termination reasons (strings appear in OpticalPath.termination)
#: A grating with more propagating orders than this (a coarse period: an acousto-optic deflector's) lists only the orders it follows in ``grating_orders``.
MAX_LISTED_PROPAGATING_ORDERS = 129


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


def groove_path(point: Array, origin: Array, k_axis: Array, m: int, ratio: float) -> float:
    """The groove phase ``m K . (r - r0)`` order ``m`` adds at ``point`` (``r``), ``r0`` the grating's ``origin``, ``K`` its
    grating vector (``2 pi / L`` along the unit ``k_axis``), as a path (mm): ``m (lambda / L) k_axis . (r - r0)``, ``ratio``
    being ``lambda / L`` (the phase over ``k0``). The phase of the order's field across the plane that the grating equation's
    tangential shift ``m (lambda / L) K`` stands for. Plain ``+ - x`` on the components: identical bits in every runtime."""
    along = ((float(point[0]) - float(origin[0])) * float(k_axis[0]) + (float(point[1]) - float(origin[1])) * float(k_axis[1])
             + (float(point[2]) - float(origin[2])) * float(k_axis[2]))
    return (m * ratio) * along


def order_state(cfg: NumericalConfig, accounting: TraceAccounting, child: _Packet, pk: _Packet, surf: SurfaceG, inter: InteractionG, d_in: Array, d_out: Array, ok: NDArray[np.bool_], s_in: Array,
                 ok_s: NDArray[np.bool_], p_in: Array, j_s: CArray, j_p: CArray, share: OrderShare, m: int, power: float, n1: float, n2: float, exit_medium: str,
                 aoi: float, from_pos: bool, h: Hits) -> None:
    """The branch of order ``m``: its rays' directions, basis ``(s, d x s)`` and field, Gaussian beam and record of the pass."""
    cfg, g = cfg, inter.grating
    assert g is not None
    child.alive = pk.alive & ok & ok_s
    child.d = np.where(child.alive[:, None], d_out, d_in)
    s_out, ok_out = normalize(g.groove_axis - dot(child.d, g.groove_axis)[:, None] * child.d, cfg.zero_vector_tol)
    # (a retired ray keeps an orthonormal basis; a ray along the grooves has no groove axis across it: it retires)
    child.alive = child.alive & ok_out
    s_out = np.where(ok_out[:, None], s_out, pk.e1)
    child.e1, child.e2 = s_out, np.cross(child.d, s_out)
    if share.fraction is None:
        child.jones = np.zeros_like(pk.jones)
        child.power_bound_W = share.upper_bound_W(power)
        child.bulk_loss_unknown = False
    else:
        child.jones = np.stack([math.sqrt(share.te) * j_s, math.sqrt(share.tm) * j_p], axis=1)
        child.polarization_open = pk.polarization_open or share.polarization_open
    child.medium, child.n = exit_medium, n2
    child.gstate = apply_grating(pk.gstate, d_in[0], d_out[0], surf.normal, n1, n2, cfg)
    child.opl_undefined = True
    child.grating_steps = (*pk.grating_steps, (surf.surface_id, m))
    child.groove_path = (*pk.groove_path, groove_path(h.point[0], surf.origin, g.k_axis, m, pk.wavelength_nm / g.period_nm))
    child.lineage.append(f"{surf.surface_id}:{'grating_reflect' if g.reflection else 'grating_transmit'}")
    state = None if share.fraction is None else interfaces.sp_state(pk, s_in, aoi)
    child.delays = (*pk.delays, interfaces.delay(pk, surf, f"grating_order_{m:+d}", aoi, from_pos, (float(h.u[0]), float(h.v[0])), state=state))
    accounting.report_gaussian_state(child, surf)


def exit_index(library: MaterialLibrary, pk: _Packet, surf: SurfaceG, g: GratingG) -> float:
    """The index of the medium an order leaves in (an order was already evaluated in it: no new data is needed)."""
    if g.reflection:
        return pk.n
    from_pos = float(dot(pk.d[0], surf.normal)) < 0.0
    evaluator = library.evaluator(surf.medium_neg if from_pos else surf.medium_pos)
    found, _issue = evaluator.index(evaluator.trace_wavelength(pk.wavelength_nm), location=f"surface:{surf.surface_id}")
    return float(found)  # type: ignore[arg-type]


@dataclass(eq=False)
class GratingInteractions:
    """Diffraction orders, their response shares, child packets and measured power bounds."""

    library: MaterialLibrary
    cfg: NumericalConfig
    bounding: bool
    out: TraceOutput
    paths: PacketOperations
    accounting: TraceAccounting
    grating_reported: set[tuple[str, float, str]]

    def diffract(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        """A diffraction grating (``contracts.optics.DiffractionGratingInteraction``): the packet ends here and each order it
        follows starts a branch, with every ray's direction from the vector grating equation, an order that does not
        propagate for a ray retiring it (for the chief ray: no branch). The branch's basis is ``(s, d x s)`` with ``s`` the
        groove axis across the ray: in a planar mount it is the TE axis, in a conical one the basis rule stays orthonormal
        about the leaving direction. The shares come from ``response_shares``; the part of the incident power no followed
        order carries and no stated absorption takes goes to ``UNMODELLED_RESPONSE``. The element states no optical path."""
        cfg = self.cfg
        g = inter.grating
        assert g is not None
        # (its orders' shares may depend on the polarization: taken as mixing two crystal twins, whatever its response)
        crystal_optics.twins_polarized(self.bounding, self.accounting, pk, surf, 1.0, "a diffraction grating")
        from_pos, same_side = interfaces.side(pk, surf, h)
        if g.reflection and not from_pos:
            self.accounting.issue(make_issue(ErrorCode.BLOCKED_BY_BACK_SIDE, Status.WARNING, "the beam hits the back of a reflection grating and is blocked",
                                   location=f"surface:{surf.surface_id}", suggested_action="turn the grating's ruled face (local +Z) toward the beam"))
            self.paths.end_event(pk, "blocked_back_side")
            pk.alive[:] = False
            return BLOCKED_BACK
        pk.alive = pk.alive & same_side
        med_from, med_to = (surf.medium_pos, surf.medium_neg) if from_pos else (surf.medium_neg, surf.medium_pos)
        if pk.medium != med_from:
            self.accounting.issue(make_issue(ErrorCode.MEDIUM_MISMATCH, Status.FAIL,
                                   f"ray is in medium {pk.medium!r} but the grating expects {med_from!r} on this side",
                                   location=f"surface:{surf.surface_id}", tracked_medium=pk.medium, expected_medium=med_from,
                                   suggested_action="state the grating's media as the media on its two sides"))
            self.paths.end_event(pk, "medium_mismatch")
            pk.alive[:] = False
            return MEDIUM_MISMATCH
        n1, n2, exit_medium = pk.n, pk.n, pk.medium
        if not g.reflection:
            evaluator = self.library.evaluator(med_to)
            wave = index_point(pk, evaluator, surf.surface_id, self.accounting.issue)
            found, issue = evaluator.index(wave, location=f"surface:{surf.surface_id}")
            if issue is not None or found is None:
                if issue is not None:
                    self.accounting.issue(issue)
                pk.alive[:] = False
                return MATERIAL_RANGE
            n2, exit_medium = found, med_to
        cos_i = np.abs(dot(pk.d, surf.normal))
        term = interfaces.aoi_guard(self.cfg, self.paths, self.accounting, pk, surf, incidence_deg(cos_i, pk.d, surf.normal))
        if term:
            return term
        aoi = float(incidence_deg(float(cos_i[0]), pk.d[0], surf.normal))
        d_in = pk.d.copy()
        along_k, across_k = float(dot(d_in[0], g.k_axis)), float(dot(d_in[0], g.groove_axis))
        incidence = float(atan2_deg(np.array([along_k]), cos_i[:1])[0])
        conical = float(atan2_deg(np.array([abs(across_k)]), np.array([math.sqrt(along_k * along_k + float(cos_i[0]) * float(cos_i[0]))]))[0])
        # the TE (groove) and TM axes about the arriving rays, the field along them
        s_in, ok_s = normalize(g.groove_axis - dot(d_in, g.groove_axis)[:, None] * d_in, cfg.zero_vector_tol)
        p_in = np.cross(d_in, s_in)
        j_s = pk.jones[:, 0] * dot(pk.e1, s_in) + pk.jones[:, 1] * dot(pk.e2, s_in)
        j_p = pk.jones[:, 0] * dot(pk.e1, p_in) + pk.jones[:, 1] * dot(pk.e2, p_in)
        known = pk.power_bound_W is None
        power = pk.chief_power() if known else float(pk.power_bound_W)  # type: ignore[arg-type]
        ratio = pk.wavelength_nm / g.period_nm
        propagating = propagating_orders(along_k, across_k, ratio, n1, n2)
        followed = tuple(m for m in g.orders if m in propagating) if g.all_propagating else g.orders
        shares = response_shares(
            g, pk.wavelength_nm, from_pos=from_pos, incidence=incidence, conical=conical, j_s=j_s, j_p=j_p,
            known_power=known, report_unavailable=partial(self.grating_issue, pk, surf, power),
        )
        basis = "NONE" if g.response is None else g.response.data_kind.upper()
        rows: dict[int, dict[str, Any]] = {}
        for m in followed:
            d_out, ok = diffracted(d_in, surf.normal, g.k_axis, m, ratio, n1, n2, g.reflection)
            share = shares.of(m)
            if not bool(ok[0]):
                rows[m] = {"followed": False}
                if not g.all_propagating:
                    key = (surf.surface_id, pk.wavelength_nm, f"order{m}")
                    if key not in self.grating_reported:
                        self.grating_reported.add(key)
                        self.accounting.issue(make_issue(ErrorCode.GRATING_ORDER_NONPROPAGATING, Status.WARNING,
                                               f"order {m:+d} of the grating {surf.surface_id} does not propagate at {pk.wavelength_nm!r} nm and "
                                               f"{incidence:.6g} deg: its tangential wavevector exceeds the exit medium's, so it is not traced",
                                               location=f"surface:{surf.surface_id}", path_id=pk.path_id, wavelength_nm=pk.wavelength_nm, order=m,
                                               incidence_deg=incidence))
                continue
            order_power = power * share.fraction if share.fraction is not None else 0.0
            self.accounting.children_W += order_power if known else 0.0
            if share.fraction is None and not self.paths.geometry_orders():
                continue
            child = self.paths.spawn(pk, surf, f"grating_order_{m:+d}", order_power if known else 0.0)
            if child is None:
                self.accounting.unknown_left += known and share.fraction is None  # (a branch of unknown power born of known power: nothing of it reached _flow)
                rows[m] = {"followed": False, "direction": d_out[0]}
                continue
            order_state(self.cfg, self.accounting, child, pk, surf, inter, d_in, d_out, ok, s_in, ok_s, p_in, j_s, j_p, share, m, power, n1, n2, exit_medium, aoi, from_pos, h)
            rows[m] = {"followed": True, "direction": d_out[0], "path": child.path_id}
            if self.paths.recorder is not None:
                self.paths.recorder.branch_spawned(pk, child)
            if self.accounting.spent(child) or (child.power_bound_W is not None and child.power_bound_W <= 0.0):
                child.power_bound_W = None
                self.paths.finish(child, ZERO_POWER, surf.surface_id)
            else:
                self.paths.enqueue(child)
        if known:
            if shares.absorbed > 0.0:
                self.accounting.losses[SINK_ELEMENT_TRANSMISSION_LOSS] = power * shares.absorbed
            self.accounting.detail = "grating"
        self.record_orders(pk, surf, g, rows, propagating, followed, shares, power, incidence, conical, basis)
        self.paths.end_event(pk, "grating", aoi)
        pk.jones = np.zeros_like(pk.jones)
        pk.alive[:] = False
        return GRATING_ORDERS

    def grating_issue(self, pk: _Packet, surf: SurfaceG, power: float, what: str, message: str, action: str) -> None:
        """Why a grating's order powers are not known at this wavelength, once per surface, wavelength and reason."""
        key = (surf.surface_id, pk.wavelength_nm, what)
        if key in self.grating_reported:
            return
        self.grating_reported.add(key)
        self.accounting.issue(make_issue(ErrorCode.GRATING_RESPONSE_UNAVAILABLE, Status.UNKNOWN,
                               f"{pk.wavelength_nm!r} nm light meets the grating {surf.surface_id}: {message}; the orders' directions are traced, "
                               f"their powers are not known and together at most {power:.6g} W",
                               location=f"surface:{surf.surface_id}", path_id=pk.path_id, wavelength_nm=pk.wavelength_nm, incident_power_W=power,
                               reason=what, suggested_action=action))

    def record_orders(self, pk: _Packet, surf: SurfaceG, g: GratingG, rows: dict[int, dict[str, Any]], propagating: tuple[int, ...], followed: tuple[int, ...],
                       shares: GratingShares, power: float, incidence: float, conical: float, basis: str) -> None:
        """One ``GratingOrderResult`` per order of this pass (``_geometry_orders``)."""
        if not self.paths.geometry_orders():
            return
        known_power = pk.power_bound_W is None
        # (the beam's power is out of model scope behind these surfaces: it is its chief ray's, not the light's, so no order's
        # power -- nor a bound from it -- is stated; the response's share, direction and polarization stay)
        scoped = pk.scope_behind()
        n1 = pk.n
        listed = {*followed, *propagating} if len(propagating) <= MAX_LISTED_PROPAGATING_ORDERS else set(followed)
        for m in sorted(listed):
            row = rows.get(m, {"followed": False})
            direction = row.get("direction")
            propagates = m in propagating
            if direction is None and propagates:
                direction, _ok = diffracted(pk.d[:1], surf.normal, g.k_axis, m, pk.wavelength_nm / g.period_nm, n1, exit_index(self.library, pk, surf, g), g.reflection)
                direction = direction[0]
            exit_angle = None
            if direction is not None:
                exit_angle = float(atan2_deg(np.array([float(dot(direction, g.k_axis))]), np.array([abs(float(dot(direction, surf.normal)))]))[0])
            self.out.grating_orders.append(GratingOrderResult(
                surface_id=surf.surface_id, element_id=surf.owner_id, path_id=pk.path_id, source_id=pk.src.source_id, spectral_index=pk.spectral_index,
                wavelength_nm=pk.wavelength_nm, incidence_deg=incidence, conical_angle_deg=conical, order=m,
                propagation="PROPAGATING" if propagates else "NONPROPAGATING", followed=bool(row.get("followed")), order_path_id=row.get("path"),
                direction=None if direction is None else (float(direction[0]), float(direction[1]), float(direction[2])), exit_angle_deg=exit_angle,
                response_basis=basis,  # type: ignore[arg-type]
                **shares.result_fields(m, power, propagates=propagates, known_power=known_power,
                                       power_scope=scoped, polarization_open=pk.polarization_open),
            ))
