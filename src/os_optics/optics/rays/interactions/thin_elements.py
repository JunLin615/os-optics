"""Thin lens, polarizer, retarder and Faraday interactions on a ray bundle."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ....config import NumericalConfig
from ....contracts.optics import POLARIZATION_MATCH_FRACTION
from ....errors import ErrorCode, Status, make_issue
from ....math.exact_linalg import Array
from ....math.exact_trig import incidence_deg
from ....math.vectors import dot, parallel_transport_basis
from ....scene.model import InteractionG, SurfaceG
from ...gaussian import apply_flat, apply_thin_lens
from ...polarization import faraday_rotation, polarizer, project_axis, retarder
from ...surfaces import Hits, thin_lens_dir
from ...surfaces.tabulated_lens import (
    DOMAIN_LIMIT_ABS_TOLERANCE_DEG,
    DOMAIN_LIMIT_ABS_TOLERANCE_MM,
    ThinLensTable,
    beyond_limit,
    nearest_row_quantities,
    orthogonal_fractions,
    response_at,
)
from ..operations import PacketOperations, TraceAccounting
from ..packet import _Packet
from ..records import (
    DEGENERATE,
    FARADAY_UNAVAILABLE,
    GRAZING,
    RETARDANCE_UNAVAILABLE,
    SINK_ELEMENT_TRANSMISSION_LOSS,
    SINK_POLARIZER_REJECTION,
    SINK_UNMODELLED_RESPONSE,
    ZERO_POWER,
)
from . import crystal as crystal_optics
from . import interfaces

if TYPE_CHECKING:
    from .interfaces import Interfaces

def oblique_warn(cfg: NumericalConfig, accounting: TraceAccounting, pk: _Packet, surf: SurfaceG, aoi: float, what: str) -> None:
    if aoi > cfg.retarder_warn_aoi_deg:
        accounting.issue(make_issue(ErrorCode.RETARDER_OBLIQUE_INCIDENCE, Status.WARNING,
                               f"{what} at {aoi:.3g} deg incidence: thin-element polarization model loses accuracy",
                               location=f"surface:{surf.surface_id}", aoi_deg=aoi, warn_deg=cfg.retarder_warn_aoi_deg))


def axis_components(cfg: NumericalConfig, accounting: TraceAccounting, pk: _Packet, surf: SurfaceG, inter: InteractionG) -> tuple[Array, Array] | None:
    assert inter.axis is not None
    a1, a2, ok = project_axis(inter.axis, pk.d, pk.e1, pk.e2, cfg.zero_vector_tol)
    if not bool(ok[0]):
        accounting.issue(make_issue(ErrorCode.DEGENERATE_SURFACE, Status.FAIL, "element axis is parallel to the ray direction",
                               location=f"surface:{surf.surface_id}"))
        return None
    pk.alive = pk.alive & ok
    return a1, a2


def thin_lens_path(point: Array, center: Array, axis: Array, focal_length_mm: float, n: float) -> float:
    """The paraxial optical path ``-n h^2 / 2f`` (mm) an ideal thin lens of focal length ``focal_length_mm`` in a medium of
    index ``n`` adds at ``point``, ``h`` its distance from the lens axis through ``center`` (``AssumedInput.THIN_ELEMENT_PATH``;
    0 for an infinite focal length). Plain ``+ - x /`` on the components: identical bits in every runtime."""
    if not math.isfinite(focal_length_mm) or focal_length_mm == 0.0:
        return 0.0
    rel = [float(point[i]) - float(center[i]) for i in range(3)]
    along = rel[0] * float(axis[0]) + rel[1] * float(axis[1]) + rel[2] * float(axis[2])
    lateral = [rel[i] - along * float(axis[i]) for i in range(3)]
    h2 = lateral[0] * lateral[0] + lateral[1] * lateral[1] + lateral[2] * lateral[2]
    return -n * h2 / (2.0 * focal_length_mm)


@dataclass(eq=False)
class ThinElements:
    """Thin lens, polarizer, retarder and Faraday interactions on a ray bundle."""

    cfg: NumericalConfig
    bounding: bool
    paths: PacketOperations
    accounting: TraceAccounting
    interfaces: Interfaces
    table_reported: set[tuple[str, str, str]] = field(default_factory=set)

    def thin_lens(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        cfg = self.cfg
        axis = surf.normal
        focal_length, transmittance = inter.focal_length, inter.transmittance
        if inter.table is not None:  # a tabulated thin lens: this line's focal length and transmittance
            focal_length, transmittance, in_domain = response_at(inter.table, pk.wavelength_nm)
            if not in_domain:
                taken = " and ".join(nearest_row_quantities(inter.table, pk.wavelength_nm))
                self.table_issue(pk, surf, ErrorCode.MODEL_WAVELENGTH_OUTSIDE_BAND,
                                  f"{pk.wavelength_nm!r} nm light meets the tabulated thin lens {surf.surface_id}, whose response is "
                                  f"characterized for {inter.table.domain_text()}; the nearest row's {taken} "
                                  f"{'were' if ' and ' in taken else 'was'} used. Use a source wavelength inside that domain, or a "
                                  "response model that covers it.",
                                  wavelength_nm=pk.wavelength_nm)
        d_in0 = pk.d[0].copy()
        d_out, ok = thin_lens_dir(h.point, surf.origin, axis, pk.d, focal_length, cfg.parallel_dot_tol)
        cos_i = np.abs(dot(pk.d, axis))
        term = interfaces.aoi_guard(self.cfg, self.paths, self.accounting, pk, surf, incidence_deg(cos_i, pk.d, axis))
        if term:
            return term
        if not bool(ok[0]):
            self.accounting.issue(make_issue(ErrorCode.PARALLEL_RAY, Status.OUT_OF_MODEL_SCOPE,
                                   f"beam {pk.path_id} travels parallel to the thin-lens plane {surf.surface_id}: its light there is not traced",
                                   location=f"surface:{surf.surface_id}", path_id=pk.path_id))
            pk.alive[:] = False
            return GRAZING
        pk.alive = pk.alive & ok
        aoi0 = float(incidence_deg(float(cos_i[0]), pk.d[0], axis))
        if inter.table is not None:
            self.check_table_domain(pk, surf, inter.table, aoi0)
        e1n, e2n = parallel_transport_basis(pk.e1, pk.e2, pk.d, d_out, cfg.antiparallel_tol)
        pk.gstate = apply_thin_lens(pk.gstate, pk.d[0], d_out[0], float(cos_i[0]), focal_length, cfg, normal=axis)
        self.accounting.report_gaussian_state(pk, surf)
        if inter.table is not None and transmittance < 1.0:
            self.accounting.losses[SINK_UNMODELLED_RESPONSE] = pk.chief_power() * (1.0 - transmittance)
            self.accounting.detail = "tabulated thin lens: response not delivered into the focused beam (1 - transmittance)"
        pk.jones = pk.jones * math.sqrt(transmittance)
        pk.e1, pk.e2, pk.d = e1n, e2n, np.where(pk.alive[:, None], d_out, pk.d)
        pk.opl_undefined = True
        pk.thin_path += thin_lens_path(h.point[0], surf.origin, axis, focal_length, pk.n)
        self.paths.end_event(pk, "thin_lens", aoi0)
        pk.lineage.append(f"{surf.surface_id}:thin_lens")
        pk.delays = (*pk.delays, interfaces.delay(pk, surf, "thin_lens", aoi0, float(dot(d_in0, axis)) < 0.0,
                                             (float(h.u[0]), float(h.v[0]))))
        return ZERO_POWER if self.accounting.spent(pk) else None

    def table_issue(self, pk: _Packet, surf: SurfaceG, code: ErrorCode, message: str, **context: Any) -> None:
        """One validity-domain issue of a tabulated thin lens (``OUT_OF_MODEL_SCOPE``), once per path, surface and code."""
        key = (pk.path_id, surf.surface_id, code.value)
        if key in self.table_reported:
            return
        self.table_reported.add(key)
        self.accounting.issue(make_issue(code, Status.OUT_OF_MODEL_SCOPE, message, location=f"surface:{surf.surface_id}", path_id=pk.path_id,
                               suggested_action="keep the light inside the response model's validated domain, or use a response "
                                                "model validated for these conditions", **context))

    def check_table_domain(self, pk: _Packet, surf: SurfaceG, table: ThinLensTable, field_angle_deg: float) -> None:
        """The validity domain of a tabulated thin lens at the chief ray's arrival: field angle, beam size, polarization."""
        if table.max_field_angle_deg is not None and beyond_limit(field_angle_deg, table.max_field_angle_deg, DOMAIN_LIMIT_ABS_TOLERANCE_DEG):
            self.table_issue(pk, surf, ErrorCode.MODEL_FIELD_ANGLE_EXCEEDED,
                              f"the chief ray meets the tabulated thin lens {surf.surface_id} at {field_angle_deg:.6g} deg from its "
                              f"axis; its response is validated up to {table.max_field_angle_deg:.6g} deg. Keep the field angle "
                              "within that limit, or use a response model validated for it.",
                              field_angle_deg=field_angle_deg, max_field_angle_deg=table.max_field_angle_deg)
        if table.max_beam_radius_mm is not None:
            radius = max(pk.gstate.radius("x"), pk.gstate.radius("y")) if pk.gstate.valid else None
            if radius is None:
                self.table_issue(pk, surf, ErrorCode.MODEL_BEAM_SIZE_EXCEEDED,
                                  f"the beam arriving at the tabulated thin lens {surf.surface_id} has no valid Gaussian state "
                                  f"({pk.gstate.reason_text or 'unknown'}), so its size cannot be checked against the validated "
                                  f"{table.max_beam_radius_mm:.6g} mm", max_beam_radius_mm=table.max_beam_radius_mm)
            elif beyond_limit(radius, table.max_beam_radius_mm, DOMAIN_LIMIT_ABS_TOLERANCE_MM):
                self.table_issue(pk, surf, ErrorCode.MODEL_BEAM_SIZE_EXCEEDED,
                                  f"the beam arriving at the tabulated thin lens {surf.surface_id} has a 1/e^2 radius of {radius:.6g} mm; "
                                  f"its response is validated up to {table.max_beam_radius_mm:.6g} mm. Use a smaller beam at the lens, "
                                  "or a response model validated for that beam size.",
                                  beam_radius_mm=radius, max_beam_radius_mm=table.max_beam_radius_mm)
        if table.validated_polarizations is not None and table.u_axis is not None and table.v_axis is not None:
            fractions = orthogonal_fractions(pk.jones[0], pk.e1[0], pk.e2[0], pk.d[0], table.u_axis, table.v_axis)
            if not any(fractions[name] <= POLARIZATION_MATCH_FRACTION for name in table.validated_polarizations):
                names = {"linear_u": "linear along the element's local X", "linear_v": "linear along the element's local Y"}
                wanted = " or ".join(names[n] for n in table.validated_polarizations)
                self.table_issue(pk, surf, ErrorCode.MODEL_POLARIZATION_NOT_VALIDATED,
                                  f"the light arriving at the tabulated thin lens {surf.surface_id} is not polarized {wanted}, the "
                                  "polarization its response was validated for. Use light polarized that way, or a response model "
                                  "validated for the arriving polarization.",
                                  orthogonal_power_fraction=min(fractions[n] for n in table.validated_polarizations))

    def polarizer(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        aoi = float(incidence_deg(abs(float(dot(pk.d[0], surf.normal))), pk.d[0], surf.normal))
        oblique_warn(self.cfg, self.accounting, pk, surf, aoi, "polarizer")
        comps = axis_components(self.cfg, self.accounting, pk, surf, inter)
        if comps is None:
            pk.alive[:] = False
            return DEGENERATE
        a1, a2 = comps
        t_par, t_perp = inter.transmittances(pk.wavelength_nm)
        crystal_optics.twins_polarized(self.bounding, self.accounting, pk, surf, abs(t_par - t_perp), "a polarizer")
        # (light it passes along its blocking axis too may be delayed differently from that along its axis)
        state = interfaces.axis_state(pk, a1, a2) if t_perp > 0.0 else None
        field_along = complex(a1[0]) * complex(pk.jones[0, 0]) + complex(a2[0]) * complex(pk.jones[0, 1])  # (plain Python: no FMA)
        along = pk.power0_W * (field_along.real * field_along.real + field_along.imag * field_along.imag)
        chief = pk.chief_power()
        # (light along the axis, or across it, leaves the other share as a small difference of two powers: rounding of a few
        # 1e-19 W of a 1 mW beam that follows the poses' last bits. Resolved to the ledger's resolution of such a difference,
        # power_ledger_fraction_resolution of the beam's power, it is 0, not a loss)
        resolution = self.cfg.power_ledger_fraction_resolution * chief
        if chief - along <= resolution:
            along, across = chief, 0.0
        elif along <= resolution:
            along, across = 0.0, chief
        else:
            across = chief - along
        self.accounting.losses[SINK_POLARIZER_REJECTION] = across * (1.0 - t_perp)
        self.accounting.losses[SINK_ELEMENT_TRANSMISSION_LOSS] = along * (1.0 - t_par)
        pk.jones = polarizer(pk.jones, comps[0], comps[1], t_par, t_perp)
        pk.gstate = apply_flat(pk.gstate, pk.d[0], pk.d[0], self.cfg)
        self.paths.end_event(pk, "polarizer", aoi)
        pk.lineage.append(f"{surf.surface_id}:polarizer")
        pk.delays = (*pk.delays, interfaces.delay(pk, surf, "polarizer", aoi, float(dot(pk.d[0], surf.normal)) < 0.0,
                                             state=state))
        return ZERO_POWER if self.accounting.spent(pk) else None

    def retarder(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        aoi = float(incidence_deg(abs(float(dot(pk.d[0], surf.normal))), pk.d[0], surf.normal))
        oblique_warn(self.cfg, self.accounting, pk, surf, aoi, "retarder")
        comps = axis_components(self.cfg, self.accounting, pk, surf, inter)
        if comps is None:
            pk.alive[:] = False
            return DEGENERATE
        if inter.retardance_table is not None:
            stated = inter.retardance_table.at(pk.wavelength_nm)
            if stated is None:
                bound = pk.chief_power() if pk.power_bound_W is None else pk.power_bound_W
                self.accounting.issue(make_issue(ErrorCode.MODEL_WAVELENGTH_OUTSIDE_BAND, Status.OUT_OF_MODEL_SCOPE,
                                       f"{pk.wavelength_nm!r} nm light meets the retarder {surf.surface_id}, whose retardance is stated for "
                                       f"{inter.retardance_table.domain_text()}: its power and polarization behind the element are not "
                                       f"computed, at most {bound:.4g} W",
                                       location=f"surface:{surf.surface_id}", path_id=pk.path_id, wavelength_nm=pk.wavelength_nm,
                                       power_upper_bound_W=bound,
                                       suggested_action="use a source wavelength inside that domain, or state the retardance at this wavelength"))
                if self.bounding:
                    self.paths.end_event(pk, "retarder", aoi)
                    pk.alive[:] = False
                    return RETARDANCE_UNAVAILABLE
                return self.interfaces.pass_not_computed(pk, surf, "retarder", aoi, RETARDANCE_UNAVAILABLE)
            delta = stated
        else:
            delta = inter.retardance if inter.achromatic else inter.retardance * inter.design_wavelength_nm / pk.wavelength_nm
        state = interfaces.axis_state(pk, comps[0], comps[1])  # (its fast and slow axes' delays differ by an unstated amount)
        pk.jones = retarder(pk.jones, comps[0], comps[1], delta) * math.sqrt(inter.transmittances(pk.wavelength_nm)[0])
        pk.gstate = apply_flat(pk.gstate, pk.d[0], pk.d[0], self.cfg)
        self.paths.end_event(pk, "retarder", aoi)
        pk.lineage.append(f"{surf.surface_id}:retarder")
        pk.delays = (*pk.delays, interfaces.delay(pk, surf, "retarder", aoi, float(dot(pk.d[0], surf.normal)) < 0.0,
                                             state=state))
        return ZERO_POWER if self.accounting.spent(pk) else None

    def faraday_rotator(self, pk: _Packet, surf: SurfaceG, h: Hits, inter: InteractionG) -> str | None:
        """A Faraday rotator (``contracts.optics.FaradayRotatorInteraction``): each ray's field turns about the surface
        normal, the same way in the laboratory whichever way the ray travels (``optics/polarization/jones.py``). Light of a
        wavelength outside its stated response passes on with a power that is not computed (``Interfaces.pass_not_computed``; a probe
        stops here); the element states no optical path, so per-ray
        optical path lengths are undefined from here on and the pass's group delay is recorded as not stated, with the
        beam's polarization state (its two circular components may be delayed differently)."""
        assert inter.faraday is not None
        along = dot(pk.d, surf.normal)
        aoi = float(incidence_deg(abs(float(along[0])), pk.d[0], surf.normal))
        response = inter.faraday.at(pk.wavelength_nm)
        if response is None:
            bound = pk.chief_power() if pk.power_bound_W is None else pk.power_bound_W
            self.accounting.issue(make_issue(ErrorCode.MODEL_WAVELENGTH_OUTSIDE_BAND, Status.OUT_OF_MODEL_SCOPE,
                                   f"{pk.wavelength_nm!r} nm light meets the Faraday rotator {surf.surface_id}, whose response is stated for "
                                   f"{inter.faraday.domain_text()}: its power and polarization behind the element are not computed, at "
                                   f"most {bound:.4g} W",
                                   location=f"surface:{surf.surface_id}", path_id=pk.path_id, wavelength_nm=pk.wavelength_nm,
                                   power_upper_bound_W=bound,
                                   suggested_action="use a source wavelength inside that domain, or state the response at this wavelength"))
            if self.bounding:
                self.paths.end_event(pk, "faraday_rotator", aoi)
                pk.alive[:] = False
                return FARADAY_UNAVAILABLE
            pk.opl_undefined = True  # (the element states no optical path)
            return self.interfaces.pass_not_computed(pk, surf, "faraday_rotator", aoi, FARADAY_UNAVAILABLE)
        rotation, transmittance = response
        u1, u2, ok = project_axis(surf.u_axis, pk.d, pk.e1, pk.e2, self.cfg.zero_vector_tol)
        state = interfaces.axis_state(pk, u1, u2) if bool(ok[0]) else None  # (read along an axis of the element, so it does not depend on the ray's basis)
        pk.jones = faraday_rotation(pk.jones, along, rotation) * math.sqrt(transmittance)
        pk.gstate = apply_flat(pk.gstate, pk.d[0], pk.d[0], self.cfg)
        pk.opl_undefined = True
        self.paths.end_event(pk, "faraday_rotator", aoi)
        pk.lineage.append(f"{surf.surface_id}:faraday_rotator")
        pk.delays = (*pk.delays, interfaces.delay(pk, surf, "faraday_rotator", aoi, float(along[0]) < 0.0, state=state))
        return ZERO_POWER if self.accounting.spent(pk) else None
