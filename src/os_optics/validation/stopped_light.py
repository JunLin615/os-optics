"""The planes the light of a traced beam a budget stopped cannot reach: they are not charged with it.

A path the per-path interaction limit stops (``INTERACTION_LIMIT``), or the trace budget stops on its way or leaves queued
(``PATH_LIMIT``), books its power as light of unknown fate: where it goes is not traced, so every plane may receive it and
none is known (``validation/power.py``: ``line_fate``). The tracer records such a beam (``records.StoppedLight``) where it
has a valid Gaussian state; here it is followed by the reach of ``validation/turned_light.py`` over every surface it may
meet, and a plane that reach cannot lead to is not charged with its power. Every other plane still is, and so is every
stop not recorded (a branch the path budget refuses where the event that makes it acts, a line not launched, a beam
without a Gaussian state, behind a central obstruction, in a crystal or a gradient-index medium), every stop past the
``MOST_FOLLOWED`` strongest, and every stop of a scene with a medium that scatters (light scattered in the bulk may go
anywhere; the reach does not follow it).

Why a plane left alone cannot receive that light (the argument the exclusion rests on):

* *Where the light is.* The paraxial energy flow of a Gaussian beam runs along lines ``x = c w(z)`` across each axis (``c``
  fixed, ``w`` the 1/e^2 radius): the power between ``-K w`` and ``K w`` on both axes stays the same along the beam, and what
  lies outside is at most ``4 x 0.5 exp(-2 K^2)`` of it (``decisions.envelope_sigmas``). On such a line the slope is
  ``c w'(z)``, at most ``sqrt(2) K theta`` off the chief ray (``theta`` the far-field half angle, ``w' <= theta``), and
  ``w(z) <= w(z0) + theta |z - z0|``. So every point of that light beyond the plane across the chief ray at ``z0`` lies on a
  straight line from the ball of ``sqrt(2) K w(z0)`` about the chief ray's point there, in a direction within ``sqrt(2) K
  theta`` of the chief ray (the line from where its flow line crosses that plane: its mean slope). A beam stopped on its way
  from a surface also leaves that surface anywhere on its aperture: the ball then also holds the whole surface (its clear
  aperture and its sag). The interaction limit stops a beam as it arrives at a surface: that surface is met like any
  other, with every line of the beam through the ball, before or after it.
* *Where it can go.* From that ball and cone the reach takes every surface any direction of the cone leads to, and from
  there the light it reflects (the cone's mirror image, widened by the cone of the normals), passes (refracted over the cone,
  straight on through an element without a thickness) and sends into every direction (a grating, a diffractive phase, a
  modulator, a transmission map, a scattering surface), each piece followed while its bound is above zero; only a surface
  that catches the whole cone hides what lies wholly behind it, and an absorber or a stop's plate ends it. A plane no leg
  of it may cross is left alone; past ``turned_light.MOST_LEGS`` legs the light may reach any plane. Pieces are merged into
  wider patches and cones, never narrower ones. A surface the light meets other than wholly inside its clear aperture also
  diffracts it at its edge into every direction on either side (``turned_light``'s ``edges``, the trace's severe-truncation
  rule): that light is followed at its whole power and never dropped.
* *Loops.* Light that surfaces send round a loop and that a light already followed holds (``turned_light._holds``: from the
  same surface by the same event) is merged into it, so a way on from it dropped at the floor is not weighed again, though what
  is merged may in the end carry more than the floor that way. That is closed by the widening and the edge rule: round a
  loop the light's patch widens along every leg of non-zero length in a cone of non-zero width, and its cone at every curved
  surface, so light that comes back is held only by a light widened at least as far; past ``OWN_PATCHES`` patches and
  ``OWN_CONES`` cones on a surface the lights kept there are widened to its whole clear aperture and to every direction on
  that side, and light that comes back from such a light no longer lies wholly inside an aperture, so the edge rule sends it
  from there into every direction on either side: every plane a dropped way on could lead to is reached.
* *Crystals.* A crystal's face bounds its reflectance and transmittance by 1 and reflects into every direction (and passes
  into every direction where it is curved), which holds every index and wave the crystal may turn the light into. Light the
  reach takes into a crystal that generates a second harmonic (``Scene.nonlinear``) may reach any plane
  (``TurnedLight.beam_reach``): the harmonic meets every later surface with the reflectances and transmittances of its own
  wavelength, which the bounds at the stop's wavelength do not hold.
* *What is left out.* The light outside the ``K`` envelope: ``K`` is chosen per stop so that the stops of one source line
  the reach follows leave out together at most an eighth of the line's negligible level (``negligible_power_fraction`` x
  its input), less than the trace leaves out beside a single beam's envelope, and the pieces at or below the floor
  (``MOST_DROPPED`` of them at most). The diffraction of a hard edge the light meets after the stop is followed as above,
  not left out.

Arithmetic: that of ``turned_light`` (``+ - x /``, ``sqrt``, the libm-free trigonometry of ``resonance``); ``K`` from
``decisions.envelope_sigmas``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from ..config import NumericalConfig
from ..math.vectors import correctly_rounded_sum
from ..optics.materials.library import MaterialLibrary
from ..optics.rays.decisions import envelope_sigmas
from ..optics.rays.records import SINK_INTERACTION_LIMIT, SINK_PATH_LIMIT, StoppedLight, TraceOutput
from ..scene.model import Scene
from .turned_light import TurnedLight

LineKey = tuple[str, int]
#: The ledger kinds of the stops followed.
STOPPED_KINDS = (SINK_PATH_LIMIT, SINK_INTERACTION_LIMIT)
#: The most stops one run follows, strongest first; the others stay of unknown fate on every plane.
MOST_FOLLOWED = 32
#: The most pieces of one stop's light left at the floor; past it the stop may reach any plane.
MOST_DROPPED = 4096
#: The pieces the stops of one source line leave at the floor together leave out at most the line's negligible level
#: over this (an eighth; the floor of one stop's piece is that share over its line's stops and ``MOST_DROPPED``).
DROPPED_LEVEL_DIVISOR = 8.0


def scattering_possible(scene: Scene, library: MaterialLibrary, media: Iterable[str]) -> bool:
    """Whether a medium of the scene (or one of ``media``) scatters, or its scattering is not known."""
    names = {name for s in scene.surfaces for name in (s.medium_pos, s.medium_neg)} | set(media)
    for name in sorted(names):
        try:
            scattering = library.evaluator(name).scattering_per_mm
        except Exception:  # (a medium the library does not know: nothing says it does not scatter)
            return True
        if not scattering == 0.0:
            return True
    return False


def _union(a: tuple[tuple[float, float, float], float], b: tuple[tuple[float, float, float], float]) -> tuple[tuple[float, float, float], float]:
    """A ball that holds two balls."""
    (ca, ra), (cb, rb) = a, b
    w = (cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2])
    d = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    if d + rb <= ra:
        return a
    if d + ra <= rb:
        return b
    radius = 0.5 * (d + ra + rb)
    t = (radius - ra) / d
    return (ca[0] + t * w[0], ca[1] + t * w[1], ca[2] + t * w[2]), radius


def _leaving(reach: TurnedLight, stop: StoppedLight, radius: float, cone: float) -> tuple[tuple[float, float, float], float]:
    """The ball that holds every point where the stopped beam's light leaves the surface ``stop.leaves`` (``radius``: its lines'
    reach across the chief ray at its point on the surface, ``cone``: their directions' half angle about it; radius ``inf``: not
    bounded). A plane through the chief ray's point at incidence ``i``: a line ``rho`` off the chief ray across it, in a
    direction ``t`` off it (``|t| <= tan(cone)``), meets the plane ``|z| <= rho sin i / (cos i - sin i tan(cone))`` along the ray
    and at most ``rho + |z| (1 + tan(cone))`` from the point. Any other surface: its whole clear aperture and sag as well."""
    face = reach.faces[reach.index[stop.leaves]] if stop.leaves in reach.index else None
    if face is None:
        return stop.start, math.inf
    if face.plane:
        cos_i = min(abs(face.axis[0] * stop.direction[0] + face.axis[1] * stop.direction[1] + face.axis[2] * stop.direction[2]), 1.0)
        sin_i = math.sqrt((1.0 - cos_i) * (1.0 + cos_i))
        tan_cone = cone / (1.0 - 0.5 * cone * cone) if cone < 1.0 else math.inf  # (tan c <= c / cos c, cos c >= 1 - c^2 / 2)
        room = cos_i - sin_i * tan_cone
        if not room > 0.0:
            return stop.start, math.inf
        return stop.start, radius * (1.0 + (1.0 + tan_cone) * sin_i / room)
    held = face.radius + max(abs(face.low), abs(face.high))
    return _union((stop.start, radius), (face.centre, held)) if math.isfinite(held) else (stop.start, math.inf)


def _valid(trace: TraceOutput, stop: StoppedLight) -> bool:
    """Whether the stop's ledger entry is the one it names."""
    if not 0 <= stop.flow < len(trace.power_flows):
        return False
    flow = trace.power_flows[stop.flow]
    return (flow.kind, flow.power_W, flow.source_id, flow.spectral_index, flow.path_id) == (
        stop.kind, stop.power_W, stop.source_id, stop.spectral_index, stop.path_id)


def stop_charges(trace: TraceOutput, scene: Scene, library: MaterialLibrary, cfg: NumericalConfig, observation_ids: Iterable[str],
                 turned_light: TurnedLight | None = None) -> dict[str, dict[LineKey, dict[str, float]]]:
    """Per observation plane and source line, where some stop of that line cannot reach the plane: per stopped kind
    (``STOPPED_KINDS``) the power of the line's ledger entries of that kind that may still reach it (0.0: none). A plane and
    line not listed keep the ledger's whole power of those kinds (module docstring)."""
    observation_ids = list(observation_ids)
    stops = [stop for stop in trace.stopped_light if _valid(trace, stop)]
    inputs = {(i.source_id, i.spectral_index): i.power_W for i in trace.inputs}
    stops = [stop for stop in stops if (stop.source_id, stop.spectral_index) in inputs]
    if not stops or not observation_ids or scattering_possible(scene, library, {stop.medium for stop in stops}):
        return {}
    order = sorted(range(len(stops)), key=lambda k: (-stops[k].power_W, k))[:MOST_FOLLOWED]
    followed = [stops[k] for k in sorted(order)]
    counts: dict[LineKey, int] = {}
    for stop in followed:
        key = (stop.source_id, stop.spectral_index)
        counts[key] = counts.get(key, 0) + 1
    reach = turned_light or TurnedLight(scene, library, cfg)
    # (per followed stop: the planes it may reach; ``None``: any)
    reached: list[tuple[StoppedLight, frozenset[str] | None]] = []
    for stop in followed:
        key = (stop.source_id, stop.spectral_index)
        level = cfg.negligible_power_fraction * inputs[key]
        k_sigma = envelope_sigmas(level / (4.0 * counts[key]), stop.power_W, False, 1.0)
        planes: frozenset[str] | None = None
        if k_sigma is not None:
            extent = math.sqrt(2.0) * k_sigma
            ball = (stop.start, extent * stop.radius_mm)
            if stop.leaves is not None:
                ball = _leaving(reach, stop, ball[1], extent * stop.far_field_rad)
            if math.isfinite(ball[1]):
                floor = level / (DROPPED_LEVEL_DIVISOR * counts[key] * MOST_DROPPED * stop.power_W)
                planes = reach.beam_reach(stop.wavelength_nm, ball[0], ball[1], stop.direction, extent * stop.far_field_rad, stop.medium,
                                          floor, MOST_DROPPED)
        reached.append((stop, planes))
    out: dict[str, dict[LineKey, dict[str, float]]] = {}
    for oid in observation_ids:
        excluded: dict[tuple[LineKey, str], set[int]] = {}
        for stop, planes in reached:
            if planes is not None and oid not in planes:
                excluded.setdefault(((stop.source_id, stop.spectral_index), stop.kind), set()).add(stop.flow)
        for (key, kind), flows in excluded.items():
            charged = correctly_rounded_sum(f.power_W for i, f in enumerate(trace.power_flows)
                                            if f.kind == kind and (f.source_id, f.spectral_index) == key and i not in flows)
            out.setdefault(oid, {}).setdefault(key, {})[kind] = charged
    return out
