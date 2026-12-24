"""The followed order of a refracting face that carries a diffractive structure (``optics/surfaces/diffractive.py``)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from ....errors import ErrorCode, Status, make_issue, notice
from ....math.exact_linalg import Array
from ....math.vectors import parallel_transport_basis
from ....scene.model import SurfaceG
from ....units import NM_TO_MM, UM_TO_MM
from ...gaussian import apply_surface_phase
from ...surfaces import Hits
from ...surfaces.diffractive import SCALAR_PERIOD_WAVES, DiffractiveG, diffract, phase_form, stated_efficiency, transverse
from ..packet import _Packet
from ..records import DIFFRACTIVE_ORDER_NOT_FOLLOWED, SINK_COATING_ABSORPTION, SINK_UNTRACED_DIFFRACTION_ORDERS

if TYPE_CHECKING:
    from .interfaces import Interfaces

DETAIL = "diffraction orders and reflection not followed"


def not_propagating(model: Interfaces, pk: _Packet, surf: SurfaceG, spec: DiffractiveG, aoi_deg: float, why: str) -> str:
    """The followed order has no direction at the chief ray: the path ends and its light has an unknown fate."""
    model.accounting.issue(make_issue(
        ErrorCode.DIFFRACTIVE_ORDER_NONPROPAGATING, Status.OUT_OF_MODEL_SCOPE,
        f"order {spec.order} of the diffractive face {surf.surface_id} {why} at {pk.wavelength_nm:g} nm: the beam's light behind it is not traced",
        location=f"surface:{surf.surface_id}", path_id=pk.path_id, wavelength_nm=pk.wavelength_nm, order=spec.order, aoi_deg=aoi_deg))
    model.paths.end_event(pk, "refract", aoi_deg)
    pk.alive[:] = False
    return DIFFRACTIVE_ORDER_NOT_FOLLOWED


def follow_order(model: Interfaces, pk: _Packet, surf: SurfaceG, h: Hits, spec: DiffractiveG, *, incident_W: float, reflected_W: float,
                 media: tuple[str, str], aoi_deg: float) -> str | None:
    """Turn the refracted packet ``pk`` (its direction, field and Gaussian state behind the interface) into the followed order.

    Each ray takes the order's direction and optical path at its own point. The order's share of the transmitted light is
    ``order_efficiency`` of the relief at this wavelength, the same for every ray; the rest, and the light the face reflects
    (which the structure diffracts too), goes to ``UNTRACED_DIFFRACTION_ORDERS``. Without a stated relief the share is not
    known: all of that light is booked there once and the packet's field is an upper envelope from here on, as behind a
    medium of unknown bulk loss."""
    cfg, accounting = model.cfg, model.accounting
    r = np.where(pk.alive[:, None], transverse(surf, h.point), 0.0)
    d_in = pk.d
    d_out, path, ok = diffract(spec, pk.wavelength_nm, r, d_in, h.normal, pk.n, cfg.zero_vector_tol)
    if not bool(ok[0]):
        accounting.losses[SINK_UNTRACED_DIFFRACTION_ORDERS], accounting.detail = reflected_W, DETAIL
        return not_propagating(model, pk, surf, spec, aoi_deg, "does not propagate")
    lost = pk.alive & ~ok
    pk.gstate = apply_surface_phase(pk.gstate, d_in[0], d_out[0], h.normal[0], pk.n,
                                    phase_form(spec, surf, pk.wavelength_nm, h.point[0], h.normal[0], d_in[0], d_out[0], pk.n), cfg)
    accounting.report_gaussian_state(pk, surf)
    pk.e1, pk.e2 = parallel_transport_basis(pk.e1, pk.e2, d_in, d_out, cfg.antiparallel_tol)
    pk.alive = pk.alive & ok
    pk.d = np.where(pk.alive[:, None], d_out, pk.d)
    pk.opl = np.where(pk.alive, pk.opl + path, pk.opl)
    share = _share(model, pk, surf, spec, media, r)
    if share is not None and not bool(lost.any()):
        transmitted_W = pk.chief_power()
        pk.jones = pk.jones * math.sqrt(share)
        accounting.losses[SINK_UNTRACED_DIFFRACTION_ORDERS] = reflected_W + max(0.0, transmitted_W - pk.chief_power())
        accounting.detail = DETAIL
        return None
    if share is not None:
        accounting.issue(make_issue(
            ErrorCode.DIFFRACTIVE_ORDER_NONPROPAGATING, Status.OUT_OF_MODEL_SCOPE,
            f"order {spec.order} of the diffractive face {surf.surface_id} does not propagate where {int(lost.sum())} of the beam's rays meet it: "
            "the power that goes on is only bounded", location=f"surface:{surf.surface_id}", path_id=pk.path_id,
            wavelength_nm=pk.wavelength_nm, order=spec.order, rays_lost=int(lost.sum())))
    accounting.diffractive_open.add((surf.surface_id, pk.wavelength_nm))
    if pk.power_bound_W is None:
        bound_W = pk.chief_power()
        absorbed_W = incident_W - reflected_W - bound_W
        if absorbed_W > cfg.energy_conservation_tol * incident_W:
            accounting.flow(pk, SINK_COATING_ABSORPTION, absorbed_W, surf, "refract")
        accounting.flow(pk, SINK_UNTRACED_DIFFRACTION_ORDERS, reflected_W + bound_W, surf, DETAIL)
        accounting.losses.clear()
        pk.power_bound_W, pk.bulk_loss_unknown = bound_W, True
    return None


def _share(model: Interfaces, pk: _Packet, surf: SurfaceG, spec: DiffractiveG, media: tuple[str, str], r: Array) -> float | None:
    """The followed order's share of the transmitted light (``None``: not known), reported once per face and wavelength."""
    share = stated_efficiency(spec, model.library, media, pk.wavelength_nm)
    if spec.ideal:
        return share
    reported = model.accounting.diffractive_reported
    context = {"location": f"surface:{surf.surface_id}", "path_id": pk.path_id, "wavelength_nm": pk.wavelength_nm, "order": spec.order}
    key = (surf.surface_id, pk.wavelength_nm)
    if share is None:
        if key not in reported:
            why = "states no relief" if spec.relief is None else "has no index step (or no index data) at its relief's design wavelength"
            model.accounting.issue(make_issue(
                ErrorCode.DIFFRACTIVE_EFFICIENCY_NOT_STATED, Status.WARNING,
                f"the diffractive face {surf.surface_id} {why}, so the share of the light in order {spec.order} is not known: the order's "
                "rays and wavefront are traced and its power is an upper bound",
                suggested_action="state the relief's depth or design wavelength, or declare the efficiency ideal", **context))
            reported.add(key)
        return None
    if key not in reported and share < 1.0:
        model.accounting.issue(notice(
            ErrorCode.DIFFRACTIVE_ORDERS_NOT_TRACED,
            f"order {spec.order} of the diffractive face {surf.surface_id} carries {share:.6g} of the transmitted light at {pk.wavelength_nm:g} nm; "
            "the rest is in orders that are not traced and may reach any plane", efficiency=share, **context))
    reported.add(key)
    period = spec.zone_period_mm(np.array([float(np.max(np.sum(r * r, axis=1)[pk.alive]))]))
    if (*key, "period") not in reported and period < SCALAR_PERIOD_WAVES * pk.wavelength_nm * NM_TO_MM:
        reported.add((*key, "period"))
        model.accounting.issue(make_issue(
            ErrorCode.DIFFRACTIVE_EFFICIENCY_APPROXIMATE, Status.WARNING,
            f"the zones of the diffractive face {surf.surface_id} are {period / UM_TO_MM:.3g} um wide at the edge of the beam, less than "
            f"{SCALAR_PERIOD_WAVES:g} wavelengths: its scalar efficiency {share:.4g} overstates the light in order {spec.order} there",
            zone_period_mm=period, efficiency=share, **context))
    return share
