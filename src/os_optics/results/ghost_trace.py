"""A ghost-scoped trace of a run's request (``results.ghosts``): every transmitting interface's reflection followed up to a
declared bounce order, with a ledger of everything that was not followed.

The run's own Engine request (``engine_request.json``) is lowered again. At every refracting interface the design does not
already split (``trace_reflection`` off: an ordinary lens or window face), the reflected part -- the bare Fresnel reflection, or
the coating's stated reflectance -- becomes a traced branch (a ghost bounce) while the branch that meets it has made fewer than
``max_bounce_order`` such bounces. A reflection the design itself follows (a splitter coating, a mirror, total internal
reflection) is the design's light, not a ghost bounce. Nothing else changes: the primary light is traced exactly as in the run,
the untraced-light probes and the interference analysis are not run, and the run's files, result and hashes are untouched.

Every part of a line's light that leaves the traced beams without a known fate is entered in ``GhostTracer.unfollowed`` with
its power and an upper bound on it:

* ``BOUNCE_LIMIT``: a ghost reflection of a branch that already made ``max_bounce_order`` bounces;
* ``BELOW_FLOOR``: a ghost reflection at or below the listing floor (``relative_power_floor`` x the line's input), not traced;
* ``PATH_BUDGET``: light the trace budget (``max_paths``, ``max_trace_steps``, ``max_interactions_per_path``) left untraced,
  a whole source line included;
* ``OUT_OF_MODEL``: a path that ended outside the model (a grazing ray, a coating or material outside its data, a beam whose
  every pupil sample an aperture cut, evanescent light behind a complex-transmission element), or a source line the trace
  could not launch;
* ``SCATTERED``: light a rough surface or a scattering medium scatters (``SURFACE_SCATTER``, ``BULK_SCATTER``): the ghost
  trace does not follow scattered light;
* ``UNMODELLED_RESPONSE``: light an element's response model does not deliver into a traced beam (a tabulated lens's
  ``1 - T``, a grating's orders not followed, a diffractive face's other orders, a beam whose polarization the response leaves open);
* ``UNTRACED_<kind>``: other light the trace does not follow (light passing beside an element, a coating's transmission, a
  reflection of an element the design does not split).

* ``OFF_PATH``: light of a beam that may not take the path its chief ray takes: it may pass beside the surface the path meets,
  meet another surface first, or go on at angles the bound below does not follow.

A passive system never raises a beam's power, so a piece's power where it leaves the traced beams bounds what it, and every
ghost it makes in turn, brings anywhere. The trace gives a whole beam its chief ray's reflectance and transmittance at every
interface, and on the geometric pupil-sample basis the share of the samples that pass an aperture. The bound on a piece
(``Unfollowed.power_upper_W``) takes neither: it follows the beam's light in cells (``results.ghost_cells``), each with proven
bounds on where its rays go and on the power they may carry. At an interface every cell takes its own largest reflectance and
transmittance over its angles of incidence, and an aperture takes away only the cells that miss it whole. So a piece's bound is
the sum over the cells of a product along the path, whatever the beam's state: a fast beam without a valid Gaussian state, an
annular beam and a sag surface take the same steps as a paraxial beam on a plane. A cell the bounds lose (at the critical angle,
at grazing incidence, on a two-variable or axicon surface) is entered whole, ``OFF_PATH``. Behind an element whose effect on the
cells is not bounded (a grating, a diffractive face, a modulator, a gradient-index medium, a crystal, a tabulated thin lens) the
cells are cut anew from the beam's Gaussian state, and without a valid one its light is entered whole.

The faces of a crystal and of a gradient-index medium keep their chief ray's coefficients: there the bound is not proven, nor is
that of any piece on the path behind (``Unfollowed.unproven`` says why).

Every other interaction acts on the whole beam with its chief ray's coefficients, as in the run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..config import NumericalConfig
from ..math.exact_trig import exp
from ..math.vectors import correctly_rounded_sum, dot
from ..optics.materials.library import MaterialLibrary
from ..optics.rays.interactions.crystal import crystal_face
from ..optics.rays.path_ids import root_path_id
from ..optics.rays.propagation.straight import stops_light
from ..optics.rays.tracer import (
    CLIPPED,
    ESCAPED,
    SINK_APERTURE_TRUNCATION,
    SINK_BULK_ABSORPTION,
    SINK_BULK_SCATTER,
    SINK_CLIPPED,
    SINK_INTERACTION_LIMIT,
    SINK_PATH_LIMIT,
    SINK_SOURCE_NOT_TRACED,
    SINK_SURFACE_SCATTER,
    SINK_TERMINATED_OUT_OF_MODEL,
    SINK_UNMODELLED_RESPONSE,
    SINK_UNTRACED_DIFFRACTION_ORDERS,
    SINK_UNTRACED_REFLECTION,
    UNKNOWN_FATE_SINKS,
    ZERO_POWER,
    Tracer,
    _Packet,
)
from ..scene.model import Scene, SurfaceG
from ..optics.surfaces.geometry import intersect
from ..validation.resonance import NEGATIVE, POSITIVE, _coefficients
from .ghost_cells import (
    TAIL_SHARE,
    LightCells,
    coefficients,
    focused,
    may_cross_before,
    may_meet,
    may_return,
    meet,
    reflected,
    refracted,
    seed,
    straight,
    whole,
)

#: The lineage events of a transmitting interface's reflection.
GHOST_EVENTS = frozenset({"fresnel_reflection", "coating_reflection"})
#: Reasons a piece of light was not followed (module docstring).
BOUNCE_LIMIT = "BOUNCE_LIMIT"
BELOW_FLOOR = "BELOW_FLOOR"
PATH_BUDGET = "PATH_BUDGET"
OUT_OF_MODEL = "OUT_OF_MODEL"
SCATTERED = "SCATTERED"
UNMODELLED_RESPONSE = "UNMODELLED_RESPONSE"
OFF_PATH = "OFF_PATH"
UNTRACED_PREFIX = "UNTRACED_"
#: Why a bound is not proven: the chief ray's coefficients stand at the face of a crystal or of a gradient-index medium.
UNPROVEN_CRYSTAL = "CRYSTAL_FACE"
UNPROVEN_GRADIENT = "GRADIENT_INDEX_FACE"
#: The elements that pass light on without turning it.
UNDEVIATING = frozenset({"beam_splitter", "polarizer", "retarder", "faraday_rotator", "absorber", "aperture_stop", "neutral_density"})
#: The reason each sink of unknown fate (``UNKNOWN_FATE_SINKS``) is entered with.
SINK_REASONS = {
    SINK_PATH_LIMIT: PATH_BUDGET, SINK_INTERACTION_LIMIT: PATH_BUDGET, SINK_SOURCE_NOT_TRACED: OUT_OF_MODEL,
    SINK_TERMINATED_OUT_OF_MODEL: OUT_OF_MODEL, SINK_UNMODELLED_RESPONSE: UNMODELLED_RESPONSE, SINK_SURFACE_SCATTER: SCATTERED,
    SINK_BULK_SCATTER: SCATTERED, SINK_UNTRACED_DIFFRACTION_ORDERS: UNMODELLED_RESPONSE,
}
_HALF_PI = 0.5 * math.pi


def ghost_surfaces(scene: Scene) -> frozenset[str]:
    """The surfaces whose reflection is a ghost bounce: refracting interfaces whose reflection the design does not follow (not a
    diffractive face, whose reflected light is diffracted and stays in ``UNTRACED_DIFFRACTION_ORDERS``)."""

    return frozenset(s.surface_id for s in scene.surfaces if s.interaction.kind == "refract" and not s.interaction.trace_reflection
                     and s.interaction.diffractive is None)


def ghost_bounces(lineage: tuple[str, ...] | list[str], surfaces: frozenset[str]) -> tuple[str, ...]:
    """The ghost-bounce surfaces of a lineage, in order."""

    out = []
    for entry in lineage:
        surface_id, _, event = entry.rpartition(":")
        if event in GHOST_EVENTS and surface_id in surfaces:
            out.append(surface_id)
    return tuple(out)


@dataclass(frozen=True)
class Unfollowed:
    """One piece of a line's light that left the traced beams without a known fate (module docstring)."""

    source_id: str
    spectral_index: int
    path_id: str
    bounce_order: int
    reason: str
    surface_id: str | None
    power_W: float
    power_upper_W: float
    detail: str
    #: why ``power_upper_W`` is not a proven bound (``None``: it is)
    unproven: str | None = None
    # The part needed in the combined bound after other pieces have covered some of these cells.
    additional_upper_W: float | None = None


@dataclass(frozen=True)
class FaceBound:
    """A ghost surface met by a packet of known power: whether the bounds on its reflectance and transmittance there are proven,
    and why not (``UNPROVEN_CRYSTAL``, ``UNPROVEN_GRADIENT``)."""

    surface_id: str
    path_id: str
    unproven: str | None


@dataclass(frozen=True)
class _Interface:
    """The interface a packet is meeting (``GhostTracer._do_refract``): its indices and the bounds on the power reflectance and
    transmittance of each of the packet's cells there."""

    surface_id: str
    path_id: str
    n1: float
    n2: float
    reflectance: np.ndarray
    transmittance: np.ndarray


class GhostTracer(Tracer):
    """The run's tracer with every transmitting interface's reflection followed up to ``max_order`` bounces (module docstring).

    ``floor_W``: per source line ``(source id, spectral index)``, the power at or below which a ghost reflection is not traced;
    ``bounded`` False: the light is not followed in cells, so nothing bounds the pieces. After ``run()``: ``birth_W`` /
    ``birth_upper_W`` (path id -> its power where it was born, and a bound on it), ``unfollowed``, ``tail_W`` (path id -> the
    bound on its light beyond its cells and on pieces at or below the floor that may leave it), ``unknown_power`` (source id,
    spectral index and path id of the paths whose power is not known, so no bound covers their light), ``faces`` (every ghost
    surface a packet of known power met), ``unproven`` (path id -> why the bounds on its light and its branches' are not proven),
    ``birth_sampling`` / ``end_sampling`` (path id -> the sampling resolution of its power where it was born / ended, on the
    geometric basis) and ``power_scope`` (path id -> the surfaces behind which its power is out of model scope)."""

    _follows_beside = False

    def __init__(self, scene: Scene, library: MaterialLibrary, cfg: NumericalConfig, *, max_order: int, floor_W: dict[tuple[str, int], float],
                 bounded: bool = True) -> None:
        super().__init__(scene, library, cfg, include_pupil=True, keep_faint=True)
        self.surfaces = ghost_surfaces(scene)
        self._opaque = frozenset(s.surface_id for s in scene.surfaces if stops_light(scene, s.surface_id))
        self.max_order = max_order
        self.floor_W = dict(floor_W)
        self.bounded = bounded
        self.birth_W: dict[str, float] = {}
        self.birth_upper_W: dict[str, float] = {}
        self.unfollowed: list[Unfollowed] = []
        self.tail_W: dict[str, float] = {}
        # branch path id -> the path it left, in the order they were born
        self.parent: dict[str, str] = {}
        self.unknown_power: list[tuple[str, int, str]] = []
        # path id -> its light in cells, and its chief ray's power when their powers were last brought up to date
        self._cells: dict[str, LightCells] = {}
        self._base_W: dict[str, float] = {}
        # the light of the packet at hand that may leave its path on the present leg (``OFF_PATH``), not entered yet
        self._leaving_W = self._additional_W = 0.0
        self._ending = False
        self._before_W = 0.0
        self._face: _Interface | None = None
        self.faces: list[FaceBound] = []
        # path id -> the sampling resolution (a fraction) of its power where it was born / where it ended, when that power
        # rests on the geometric pupil-sample basis (``_Packet.sampling``)
        self.birth_sampling: dict[str, float] = {}
        self.end_sampling: dict[str, float] = {}
        self.unproven: dict[str, str] = {}
        # path id -> the surfaces behind which its power is out of model scope (``_Packet.power_scope``), where it ended or left
        # a piece not followed
        self.power_scope: dict[str, set[str]] = {}

    def order(self, pk: _Packet) -> int:
        return len(ghost_bounces(pk.lineage, self.surfaces))

    def _note(self, pk: _Packet, reason: str, surface_id: str | None, power_W: float, upper_W: float, detail: str,
              reflected: bool = False, additional: float | None = None) -> None:
        """Enter a piece of ``pk``'s light that is not followed; ``reflected``: a ghost reflection of it (one bounce more)."""
        if power_W <= 0.0 and upper_W <= 0.0:
            return
        if pk.power_scope:
            self.power_scope.setdefault(pk.path_id, set()).update(pk.power_scope)
        self.unfollowed.append(Unfollowed(pk.src.source_id, pk.spectral_index, pk.path_id, self.order(pk) + int(reflected), reason,
                                          surface_id, float(power_W), float(max(power_W, upper_W)), detail, self.unproven.get(pk.path_id),
                                          None if additional is None else max(power_W, additional)))

    def rest(self, source_id: str, spectral_index: int, unlisted: set[str]) -> tuple[float, float]:
        """The power of a line's light that is on no listed path, and the bound on it: every path's own pieces and what its
        branches add. A branch adds at most what it was born with, and exactly that where it is ``unlisted``."""
        own: dict[str, tuple[list[float], list[float]]] = {}
        for piece in self.unfollowed:
            if (piece.source_id, piece.spectral_index) == (source_id, spectral_index):
                values, uppers = own.setdefault(piece.path_id, ([], []))
                values.append(piece.power_W)
                uppers.append(piece.power_upper_W if piece.additional_upper_W is None else piece.additional_upper_W)
        roots = {root_path_id(source_id, spectral_index, component) for component in (None, 1)}
        lines = set(roots)
        for path_id, parent in self.parent.items():
            if parent in lines:
                lines.add(path_id)
        for path_id in lines & self.tail_W.keys():
            own.setdefault(path_id, ([], []))[1].append(self.tail_W[path_id])
        for path_id in reversed(self.parent):
            if path_id not in lines:
                continue
            values, uppers = own.pop(path_id, ([], []))
            value, upper = correctly_rounded_sum(values), min(correctly_rounded_sum(uppers), self.birth_upper_W[path_id])
            if path_id in unlisted:
                value, upper = self.birth_W[path_id], self.birth_upper_W[path_id]
            into = own.setdefault(self.parent[path_id], ([], []))
            into[0].append(min(value, upper))
            into[1].append(upper)
        return (correctly_rounded_sum(v for values, _ in own.values() for v in values),
                correctly_rounded_sum(u for _, uppers in own.values() for u in uppers))

    # ------------------------------------------------------------------------------------------------ the light in cells
    def _upper(self, pk: _Packet, power_W: float) -> float:
        """A bound on a part of ``pk``'s light the trace takes ``power_W`` for by its chief ray's share: that share of all the
        light its cells may carry (all of it where the path ends)."""
        cells = self._cells.get(pk.path_id)
        if cells is None:
            return power_W
        total, chief = cells.total_W, pk.chief_power()
        whole_W = min(self._base_W.get(pk.path_id, chief), chief + power_W)
        if self._ending or power_W >= whole_W:
            return max(total, power_W)
        return max(total * (power_W / whole_W), power_W)

    def _reflected_upper(self, pk: _Packet, surf: SurfaceG, power_W: float) -> float:
        """A bound on the power an interface reflects off ``pk``'s beam where the trace takes ``power_W``."""
        face = self._face
        if face is None or face.path_id != pk.path_id or face.surface_id != surf.surface_id:
            return self._upper(pk, power_W)
        return max(power_W, correctly_rounded_sum((self._cells[pk.path_id].power_W * face.reflectance).tolist()))

    def _extinguished_upper(self, pk: _Packet, surf: SurfaceG | None) -> float:
        """A bound on the power the medium takes from ``pk``'s light on its way to ``surf``: every cell's over the longest way of
        its rays, and all of a cell whose way is not known."""
        cells = self._cells.get(pk.path_id)
        if cells is None:
            return 0.0
        if surf is None or not cells.located:
            return cells.total_W
        met = meet(cells, surf, self.cfg)
        extinction = self.library.evaluator(pk.medium).extinction_at(pk.wavelength_nm) or 0.0
        longest = np.where(met.placed, met.t + met.e + met.delta, 0.0)
        return correctly_rounded_sum((cells.power_W * np.where(met.placed, 1.0 - exp(-extinction * longest), 1.0)).tolist())

    def _off_path(self, pk: _Packet, surface_id: str | None, detail: str) -> None:
        """Enter the light that may have left ``pk``'s path on the present leg, or at its end."""
        leaving, self._leaving_W = self._leaving_W, 0.0
        additional, self._additional_W = self._additional_W, 0.0
        if leaving <= self.floor_W.get((pk.src.source_id, pk.spectral_index), 0.0):
            self._add_tail(pk, leaving)
        else:
            self._note(pk, OFF_PATH, surface_id, 0.0, leaving, detail, additional=additional)

    def _add_tail(self, pk: _Packet, power_W: float) -> None:
        self.tail_W[pk.path_id] = self.tail_W.get(pk.path_id, 0.0) + power_W

    def _leave(self, cells: LightCells, rows: np.ndarray | None = None, *, share: np.ndarray | None = None) -> None:
        """Each individual piece keeps its full bound. In the joint bound, a passive cell already entered
        whole at an earlier surface covers all of its descendants together."""
        power = cells.power_W if share is None else cells.power_W * share
        selected = power if rows is None else power[rows]
        new = selected
        if cells.counted is not None:
            new = power[~cells.counted if rows is None else rows & ~cells.counted]
        self._leaving_W = correctly_rounded_sum([self._leaving_W, *selected.tolist()])
        self._additional_W = correctly_rounded_sum([self._additional_W, *new.tolist()])

    def _locate(self, pk: _Packet) -> None:
        """Cut ``pk``'s light into cells where it is not (at a source, behind an element whose effect on the cells is not
        bounded): from its Gaussian state, or, without a valid one, enter it whole."""
        cells = self._cells[pk.path_id]
        if cells.located or pk.crystal is not None or pk.medium in self.scene.gradients:
            return
        start = self._surface_by_id.get(pk.branch_surface_id if not pk.segments else pk.segments[-1].end_surface_id or "")
        if not pk.gstate.valid:
            self._leave(cells)
            cells.keep(np.zeros(cells.power_W.shape, dtype=bool))
            cells.located = True
            self._off_path(pk, None if start is None else start.surface_id, "its angles are not bounded")
            return
        o, d = pk.o[:1], pk.d[:1]
        # (the cells are cut for the optic the chief ray meets next, or the first plane where it meets none)
        times = [(s.interaction.kind == "observe", float(intersect(s, o, d, self.cfg).t[0])) for s in self.scene.surfaces]
        _, ahead = min(((plane, t) for plane, t in times if math.isfinite(t)), default=(True, 0.0))
        fresh = seed(cells, pk.o[0], pk.d[0], pk.gstate, ahead, start)
        self._add_tail(pk, TAIL_SHARE * float(np.max(cells.power_W / cells.share, initial=0.0)))
        self._cells[pk.path_id] = fresh

    def _elsewhere(self, pk: _Packet, cells: LightCells, length: np.ndarray, lead: SurfaceG | None, inside: bool = False,
                   ending: np.ndarray | None = None) -> np.ndarray:
        """The cells some ray of which may meet another surface than ``lead`` first, within ``length`` (inf: none ahead;
        ``inside``: only a face of the medium the light is in; ``ending``: the rows each ray of which goes straight on to the
        support of ``lead``). A surface that lets no light go on -- an absorber, the back of a mirror -- only takes light away."""
        out = may_return(cells)
        if not cells.a.size:
            return out
        # (the whole beam as one wide cell leaves out the surfaces none of the cells comes near)
        beam = cells.hull()
        longest = np.max(length, keepdims=True)
        whole_end = None if ending is None else np.array([bool(ending.all())])
        for surf in self.scene.surfaces:
            if surf is lead or surf is cells.start or surf.interaction.kind == "observe" or surf.surface_id in self._opaque:
                continue
            if inside and pk.medium not in (surf.medium_pos, surf.medium_neg):
                continue
            if surf.interaction.kind == "mirror" and surf.geometry == "plane":
                along = dot(cells.d, surf.normal)
                side = np.where(np.abs(along) > cells.b, np.sign(along), 0.0)  # (0: its rays may meet it from either side)
                if abs(float(side[0])) == 1.0 and bool((side == side[0]).all()) and _coefficients(
                        surf, POSITIVE if side[0] < 0.0 else NEGATIVE, 0.0, _HALF_PI, self.library, pk.wavelength_nm)[0] == 0.0:
                    continue
            if bool(may_meet(beam, surf, longest, self.cfg, lead, whole_end)[0]):
                out |= may_meet(cells, surf, length, self.cfg, lead, ending)
        return out

    def _arrive(self, pk: _Packet, surf: SurfaceG) -> None:
        """Bring ``pk``'s cells to the surface ``surf`` its chief ray meets: the medium's extinction over the shortest way of
        each, the cells that cannot pass its clear aperture taken out, and the light that may leave the path on the way."""
        cells = self._cells[pk.path_id]
        met = meet(cells, surf, self.cfg)
        length = np.where(met.placed, met.t + met.advance, np.inf)
        # light beyond the support passes beside the element (inside the element's own body it meets its edge: a known loss,
        # as in the trace)
        beside = pk.medium not in self.clipping.interior.get(surf.owner_id, ())
        e = np.where(met.placed, met.e, 0.0)
        leaving = met.placed & (beside & (met.support_room < e))
        passing = met.placed & (met.aperture_room > -e)
        missed = ~met.placed
        if bool(missed.any()):  # (the centre ray misses it, or the cell is lost there)
            missed &= beside | may_meet(cells, surf, np.full(cells.a.shape, np.inf), self.cfg)
        # (where every hit lies inside the support, every ray goes straight on to it)
        ending = met.placed & (met.support_room >= e)
        leaving |= missed | (passing & (self._elsewhere(pk, cells, length, surf, ending=ending) | may_cross_before(cells, met, surf)))
        # a cell that does not pass here is stopped at the surface's mount or at the edge of the element it is in, unless it meets
        # another surface first (inside an element: another of its faces)
        stopped = ~(passing | leaving)
        if bool(stopped.any()):
            leaving[stopped] = self._elsewhere(pk, cells.rows(stopped), length[stopped], surf, inside=not beside, ending=ending[stopped])
        self._leave(cells, leaving)
        cells.counted = leaving if cells.counted is None else cells.counted | leaving
        # A ray leaving before this surface need not travel even the shortest way to it.
        extinction = self.library.evaluator(pk.medium).extinction_at(pk.wavelength_nm) or 0.0
        if extinction > 0.0:
            t, e, delta = (np.where(met.placed, v, 0.0) for v in (met.t, met.e, met.delta))
            shortest = np.maximum(t - e - delta, 0.0)
            cells.power_W = cells.power_W * exp(-extinction * shortest)
        cells.met = met
        cells.keep(passing)

    def _depart(self, pk: _Packet, surf: SurfaceG, turned: bool, face: _Interface | None) -> None:
        """Take ``pk``'s cells through the interaction it has just had at ``surf`` (``turned``: its chief ray changed its direction
        there; ``face``: the interface it met)."""
        cells = self._cells[pk.path_id]
        met, cells.met = cells.met, None
        inter = surf.interaction
        event = pk.lineage[-1].rpartition(":")[2] if pk.lineage else ""
        after = pk.chief_power()
        holds = None
        if met is None:
            cells.power_W = cells.power_W * (after / self._before_W if self._before_W > 0.0 else 1.0)
            return
        if face is not None and event in ("refract", "tir"):
            if event == "tir":  # (what its light below the critical angle sends through is not on the path)
                self._leave(cells, share=face.transmittance)
                cells.power_W = cells.power_W * face.reflectance
                out = reflected(cells, met, surf, self.cfg)
            else:
                cells.power_W = cells.power_W * face.transmittance
                out, holds = refracted(cells, met, surf, face.n1, face.n2, self.cfg)
        else:
            cells.power_W = cells.power_W * (after / self._before_W if self._before_W > 0.0 else 1.0)
            if inter.kind == "mirror" and event == "reflect":
                out = reflected(cells, met, surf, self.cfg)
            elif inter.kind == "thin_lens" and inter.table is None:
                out, holds = focused(cells, met, surf, inter.focal_length, self.cfg)
            elif not turned and inter.kind in UNDEVIATING:
                out = straight(cells, met, surf)
            else:
                cells.located = False
                return
        if holds is not None and not bool(holds.all()):
            self._leave(out, ~holds)
            out.keep(holds)
        self._cells[pk.path_id] = out

    # ------------------------------------------------------------------------------------------------ the tracer's hooks
    def run(self):  # type: ignore[no-untyped-def]
        out = super().run()
        # (a source line the path budget did not launch, or the trace could not launch, is booked whole, outside ``_flow``)
        for flow in out.power_flows:
            if flow.path_id is None and flow.kind in UNKNOWN_FATE_SINKS:
                self.unfollowed.append(Unfollowed(flow.source_id, flow.spectral_index, flow.source_id, 0,
                                                  SINK_REASONS.get(flow.kind, OUT_OF_MODEL), None, float(flow.power_W),
                                                  float(flow.power_W), flow.detail))
        return out

    def _trace(self, pk):  # type: ignore[no-untyped-def]
        if self.bounded and pk.power_bound_W is None:
            self._cells.setdefault(pk.path_id, whole(pk.chief_power()))
            self._base_W[pk.path_id] = pk.chief_power()
            self._locate(pk)
        super()._trace(pk)
        self._cells.pop(pk.path_id, None)

    def _interact(self, pk, surf, h):  # type: ignore[no-untyped-def]
        cells = self._cells.get(pk.path_id)
        if cells is None or pk.power_bound_W is not None:
            return super()._interact(pk, surf, h)
        if surf.interaction.kind == "observe":
            term = super()._interact(pk, surf, h)
            if term is not None and cells.located:  # (the light beside its active area, or that meets a surface before it, goes on)
                self._arrive(pk, replace(surf, aperture=surf.interaction.active_aperture or surf.aperture))
                self._off_path(pk, surf.surface_id, "beside the active area")
            return term
        if cells.located:
            self._arrive(pk, surf)
        self._base_W[pk.path_id] = self._before_W = pk.chief_power()
        direction = pk.d[0].copy()
        term = super()._interact(pk, surf, h)
        face, self._face = self._face, None
        if term in (None, ZERO_POWER) and pk.power_bound_W is None:
            self._depart(pk, surf, bool((pk.d[0] != direction).any()), face)
            self._base_W[pk.path_id] = pk.chief_power()
        if term in (CLIPPED, ZERO_POWER) and pk.power_bound_W is None:  # (its chief ray's path ends: the light of the cells goes on)
            self._leave(self._cells[pk.path_id])
        self._off_path(pk, surf.surface_id, "beside the surface, onto another one, or beyond the angles its path follows")
        if term is None and pk.power_bound_W is None:
            self._locate(pk)
        return term

    def _record_interaction_loss(self, pk, surf, kind, p_before):  # type: ignore[no-untyped-def]
        self._before_W = p_before
        super()._record_interaction_loss(pk, surf, kind, p_before)

    def _do_refract(self, pk, surf, h, inter):  # type: ignore[no-untyped-def]
        ghost = surf.surface_id in self.surfaces
        if ghost and self.order(pk) < self.max_order:
            inter = replace(inter, trace_reflection=True)
        self._face = self._interface(pk, surf, h, inter, ghost)
        return super()._do_refract(pk, surf, h, inter)

    def _interface(self, pk: _Packet, surf: SurfaceG, h, inter, ghost: bool) -> _Interface | None:  # type: ignore[no-untyped-def]
        """The bounds of the interface ``surf`` for the cells of ``pk``; ``None`` where the packet's power is not known, the trace
        ends its path at the face (no index on the far side), or the chief ray's coefficients stand (not proven): the face of a
        crystal, whose light splits into waves, or of a gradient-index medium, whose index differs from ray to ray."""
        cells = self._cells.get(pk.path_id)
        if cells is None or pk.power_bound_W is not None or inter.diffractive is not None:
            return None
        from_pos = float(dot(pk.d[0], h.normal[0])) < 0.0
        med_to = surf.medium_neg if from_pos else surf.medium_pos
        why = None
        if pk.crystal is not None or crystal_face(self.scene, surf):
            why = UNPROVEN_CRYSTAL
        elif pk.medium in self.scene.gradients or med_to in self.scene.gradients:
            why = UNPROVEN_GRADIENT
        if why is not None:
            if ghost:
                self.unproven.setdefault(pk.path_id, why)
                self.faces.append(FaceBound(surf.surface_id, pk.path_id, why))
            cells.located, cells.met = False, None
            return None
        n2, issue = self.library.evaluator(med_to).index(pk.wavelength_nm, location=f"surface:{surf.surface_id}")
        if issue is not None or n2 is None:
            # The trace may continue with a held index. These cells cannot certify a bound from that estimate.
            cells.located, cells.met = False, None
            return None
        if cells.met is None:
            return None
        other = (dot(cells.d, cells.met.normal) < 0.0) != from_pos
        if bool(other.any()):  # (met from its other side: not this path's light)
            self._leave(cells, other)
            cells.keep(~other)
        r, t = coefficients(cells.met, cells.b, surf, POSITIVE if from_pos else NEGATIVE, pk.n, float(n2), inter.coating, self.library, pk.wavelength_nm)
        if ghost:
            self.faces.append(FaceBound(surf.surface_id, pk.path_id, None))
        return _Interface(surf.surface_id, pk.path_id, pk.n, float(n2), r, t)

    def _spawn(self, pk, surf, kind, power_W):  # type: ignore[no-untyped-def]
        reflection = kind in GHOST_EVENTS
        reflected_ghost = reflection and surf.surface_id in self.surfaces
        upper = self._reflected_upper(pk, surf, power_W) if reflection else self._upper(pk, power_W)
        if reflected_ghost and pk.power_bound_W is None:
            floor = self.floor_W.get((pk.src.source_id, pk.spectral_index), 0.0)
            if power_W <= floor:
                self._note(pk, BELOW_FLOOR, surf.surface_id, power_W, upper, kind, reflected=True)
                return None
        child = super()._spawn(pk, surf, kind, power_W)
        if child is not None:
            self.parent[child.path_id] = pk.path_id
            self.birth_W[child.path_id] = float(power_W)
            self.birth_upper_W[child.path_id] = float(upper)
            if pk.sampling is not None:
                self.birth_sampling[child.path_id] = pk.sampling
            if pk.path_id in self.unproven:
                self.unproven[child.path_id] = self.unproven[pk.path_id]
            cells = self._cells.get(pk.path_id)
            if cells is not None and pk.power_bound_W is None:
                face = self._face
                if reflection and face is not None and cells.met is not None:
                    self._cells[child.path_id] = born = reflected(cells, cells.met, surf, self.cfg)
                    born.power_W = cells.power_W * face.reflectance
                elif kind == "beam_splitter_reflection" and cells.met is not None:
                    self._cells[child.path_id] = born = reflected(cells, cells.met, surf, self.cfg)
                    born.power_W = cells.power_W * (upper / max(cells.total_W, upper))
                else:
                    self._cells[child.path_id] = whole(upper)
        return child

    def _finish(self, pk, termination, surface_id):  # type: ignore[no-untyped-def]
        if pk.power_scope:
            self.power_scope.setdefault(pk.path_id, set()).update(pk.power_scope)
        if pk.sampling is not None:
            self.end_sampling[pk.path_id] = pk.sampling
        cells = self._cells.get(pk.path_id)
        if termination == ESCAPED and cells is not None and cells.located and pk.power_bound_W is None:
            self._leave(cells, self._elsewhere(pk, cells, np.full(cells.a.shape, np.inf), None))
            self._off_path(pk, None, "onto a surface beside the path")
        self._ending = True
        try:
            super()._finish(pk, termination, surface_id)
        finally:
            self._ending = False

    def _flow(self, pk, kind, power_W, surface, detail):  # type: ignore[no-untyped-def]
        # (a bulk extinction is booked as its absorbed and scattered parts: the scattered part is light of unknown fate)
        for part, part_W in self._bulk_split(pk, kind, power_W):
            if part not in UNKNOWN_FATE_SINKS:
                continue
            if pk.power_bound_W is not None:
                self.unknown_power.append((pk.src.source_id, pk.spectral_index, pk.path_id))
                continue
            reflected_light = detail in GHOST_EVENTS and surface is not None
            upper = self._reflected_upper(pk, surface, part_W) if reflected_light else self._upper(pk, part_W)
            if kind == SINK_BULK_ABSORPTION and part_W > 0.0:
                upper = max(part_W, self._extinguished_upper(pk, surface) * (part_W / power_W))
            self._note(pk, SINK_REASONS.get(part, OUT_OF_MODEL), None if surface is None else surface.surface_id, part_W, upper,
                       str(detail), reflected=reflected_light)
        super()._flow(pk, kind, power_W, surface, detail)

    def _branch(self, pk, kind, surf, direction, gstate, power_W, **kwargs):  # type: ignore[no-untyped-def]
        if pk.power_bound_W is not None:
            self.unknown_power.append((pk.src.source_id, pk.spectral_index, pk.path_id))
        else:
            ghost = kind == SINK_UNTRACED_REFLECTION and surf.surface_id in self.surfaces
            additional = None
            if kind == SINK_APERTURE_TRUNCATION:
                # (light beside an element: the cells that may leave the path there are its bound)
                upper, self._leaving_W = self._leaving_W, 0.0
                additional, self._additional_W = self._additional_W, 0.0
            elif kind == SINK_CLIPPED and pk.path_id in self._cells:
                # (its chief ray is stopped: every cell that may pass the opening goes on)
                upper = self._cells[pk.path_id].total_W
                self._cells[pk.path_id].keep(np.zeros(self._cells[pk.path_id].a.shape, dtype=bool))
            elif kind == SINK_UNTRACED_REFLECTION:
                upper = self._reflected_upper(pk, surf, power_W)
            else:
                upper = self._upper(pk, power_W)
            self._note(pk, BOUNCE_LIMIT if ghost else UNTRACED_PREFIX + kind, surf.surface_id, power_W, upper, kind,
                       reflected=kind == SINK_UNTRACED_REFLECTION, additional=additional)
        super()._branch(pk, kind, surf, direction, gstate, power_W, **kwargs)

    def _geometric_divergence(self, pk, surf, diverged):  # type: ignore[no-untyped-def]
        term = super()._geometric_divergence(pk, surf, diverged)
        self._base_W[pk.path_id] = min(self._base_W.get(pk.path_id, math.inf), pk.chief_power())
        return term


__all__ = ["BELOW_FLOOR", "BOUNCE_LIMIT", "GHOST_EVENTS", "FaceBound", "GhostTracer", "OFF_PATH", "OUT_OF_MODEL", "PATH_BUDGET", "SCATTERED",
           "SINK_REASONS", "UNMODELLED_RESPONSE", "UNPROVEN_CRYSTAL", "UNPROVEN_GRADIENT", "UNTRACED_PREFIX", "Unfollowed", "ghost_bounces",
           "ghost_surfaces"]
