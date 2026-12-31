"""Where the light goes that a surface beside a beam's chief ray turns out of the beam.

The trace follows a beam's chief ray. A mirror, a lens or plate face, a splitter or another element beside the chief ray may
meet part of the beam and turn it; the tracer records the most power that part carries (``records.TurnedShare``, ``S``)
and does not follow it. This module bounds how much of it may cross each observation plane, so such a plane is no known
zero (``untraced.plane_reach``), and leaves alone the planes that light cannot reach. In a run with power ratings it bounds the
field the light may bring to each rated surface the same way (``untraced.turned_arrivals``).

The light is held by a patch it leaves a surface from and a cone of directions, starting from the beam's envelope at the
surface that turns it. From each patch and cone it may meet every surface whose aperture some direction of the cone leads
to, and there it is
* reflected: the cone's mirror image, widened by twice the cone of the normals (of a sphere: over the cap the light may meet);
* passed: refracted (``resonance._snell``, ``_snell_curved``), turned by at most a thin lens's largest deflection, or
  straight on through an element without a thickness. A coated mirror passes what its coating transmits;
* stopped by an absorber, a stop's plate or an uncoated mirror's back;
* sent into every direction by a grating, a face with a diffractive phase, a modulator, a transmission mask or a scattering
  surface.
A surface whose clear aperture certainly catches the whole cone hides what lies wholly behind it. Which surface light
meets first is otherwise not asked: a hidden plane may count as reached, never the other way round. An interface takes
only light in its own medium (the rule of ``validation/resonance.py``, whose cones, faces and reflectance bounds this
module uses).

Light that passes beside the active area of an absorbing plane that ends its beam is followed the same way: it leaves the
plane on the far side, within the beam's envelope there, in the beam's own directions.

Each step passes at most its surface's reflectance or transmittance bound of the light, and all that leaves a patch shares
the light there: no watt is made. So the light crosses a plane at most ``V`` times ``S``: ``V`` counts, over the best split of
the light among the ways on, 1 for each straight leg that may cross the plane (``_Graph.power``). Light that surfaces send round again without a loss the bounds can state has no finite ``V``: a transparent
plane it crosses has no upper bound. An absorbing plane takes each watt once: ``V`` is at most 1. The amplitudes of the
pieces add (``_Graph.field``: the coherent sums and irradiances read it).

Left out, as elsewhere: pieces at or below the line's negligible level, and the diffraction at the edge of the surface that
cuts the piece out of the beam (the cone holds the beam's own divergence only). Arithmetic: ``+ - x /`` and ``sqrt``, and the
libm-free trigonometry of ``resonance``: identical bits in every runtime.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, replace

from ..config import NumericalConfig
from ..math.vectors import correctly_rounded_sum
from ..optics import apertures
from ..optics.materials.library import MaterialLibrary
from ..optics.rays.records import TurnedShare
from ..optics.rays.sampled import SampledBranch
from ..scene.model import Scene
from .resonance import (EITHER, NEGATIVE, OVERLAP_COS_RESOLUTION, POSITIVE, _angle, _asin, _cone, _cos_sin, _critical, _dot, _extent, _Face,
                        _face, _HALF_PI, _incidence, _kind, _Leg, _leg, _other, _overlap, _PI, _point, _reflected, _Scene, _side_from,
                        _side_resolution, _snell_curved, _unit)

#: The lights kept apart per surface, side and event before a further one is taken from the surface's whole aperture, and before it
#: is taken in every direction as well: the search always ends.
OWN_PATCHES = 8
OWN_CONES = 24
#: The most patches one turned share is followed over; past it the share may reach every plane.
MOST_LEGS = 600
#: The most rounds a sum over returning light takes, and the relative step at which it is settled.
MOST_ROUNDS = 400
SETTLED = 1e-9
#: A sum whose step has not halved over this many rounds, once twice as many have run, would not settle within ``MOST_ROUNDS``:
#: it is given up.
SLOW_ROUNDS = 32

#: Elements without a thickness that pass light straight on.
_STRAIGHT_ON = frozenset({"polarizer", "retarder", "faraday_rotator", "neutral_density", "aperture_stop", "beam_splitter", "mirror"})
#: Elements that may send light they meet into any direction.
_ANYWHERE = frozenset({"diffraction_grating", "modulator", "complex_transmission"})


@dataclass(frozen=True)
class Crossing:
    """What one turned share may bring to one plane, as multiples of the share: its power and its summed field amplitude
    (``inf``: not bounded)."""

    power: float
    field: float
    may_convert: bool


@dataclass(frozen=True)
class Arrival:
    """What one turned share may bring to one rated surface, as multiples of the share's amplitude (``inf``: not bounded): its pieces'
    summed amplitude (``field``), and the same with each piece's amplitude times the square root of its ``_focus`` (``spot``: the
    most its field at one point may be, as a multiple of the diffraction limit's)."""

    field: float
    spot: float


@dataclass(frozen=True)
class _Light:
    """Light leaving ``patch`` within ``cone`` (``cone.side``: the side of a plane patch it leaves to) in a medium of index
    ``index`` (``None``: not known)."""

    patch: _Face
    cone: _Leg
    index: float | None


def _any(face: _Face, side: int) -> _Leg:
    return _Leg(face.axis, _HALF_PI, 0.0, 1.0, side)


def _common(a, r_a: float, b, r_b: float) -> tuple[tuple[float, float, float], float] | None:
    """A ball that holds what two balls share (``None``: nothing)."""
    w = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    d = math.sqrt(_dot(w, w))
    if not math.isfinite(r_a):
        return b, r_b
    if d > r_a + r_b + _side_resolution(d, r_a, r_b):
        return None
    if d + r_a <= r_b:
        return a, r_a
    if d + r_b <= r_a or d <= 0.0:
        return b, r_b
    if not math.isfinite(r_b):
        return a, r_a
    x = 0.5 * (d + (r_a - r_b) * (r_a + r_b) / d)
    if x <= 0.0 or x >= d:
        return (a, r_a) if r_a <= r_b else (b, r_b)
    t = x / d
    return (a[0] + t * w[0], a[1] + t * w[1], a[2] + t * w[2]), math.sqrt(max((r_a - x) * (r_a + x), 0.0))


def _focus(start: _Face, end: _Face) -> float:
    """The most irradiance light of any phase leaving ``start`` in a uniform medium brings to a point of ``end``, as a fraction of its
    diffraction limit ``2 pi n^2 P / lambda^2``: with ``Omega`` the solid angle ``start`` fills seen from there, at most ``n^2 P Omega /
    lambda^2`` (Cauchy's inequality in the diffraction integral over ``start``), and ``Omega / 2 pi <= 1 - sqrt(1 - (r / D)^2)`` for a patch
    within a ball of radius ``r`` whose centre is ``D`` away."""
    w = tuple(end.centre[k] - start.centre[k] for k in range(3))
    away = math.sqrt(_dot(w, w)) - end.radius
    if not math.isfinite(start.radius) or not away > start.radius:
        return 1.0
    ratio = start.radius / away
    return ratio * ratio / (1.0 + math.sqrt((1.0 - ratio) * (1.0 + ratio)))


def _along(cone: _Leg, axis) -> tuple[float, float]:
    """The range of ``u . axis`` over the cone's directions ``u``."""
    if cone.wide:
        return -1.0, 1.0
    c = _dot(cone.u, axis)
    s = math.sqrt(max(0.0, (1.0 - c) * (1.0 + c)))
    return (-1.0 if c <= -cone.cos else c * cone.cos - s * cone.sin), (1.0 if c >= cone.cos else c * cone.cos + s * cone.sin)


def _footprint(light: _Light, axis, depth: float) -> tuple[tuple[float, float, float], float] | None:
    """Where the light crosses the plane ``p . axis = depth``: a centre on it and a radius that holds every crossing
    (``None``: some of it runs along the plane, or its patch is not bounded)."""
    least, most = _along(light.cone, axis)
    low, high = _extent(light.patch, axis)
    if least * most <= 0.0 or not math.isfinite(low + high) or not math.isfinite(light.patch.radius):
        return None
    u, c = light.cone.u, _dot(light.cone.u, axis)
    t = (depth - _dot(light.patch.centre, axis)) / c
    foot = tuple(light.patch.centre[k] + t * u[k] for k in range(3))
    longest = max(abs(depth - low), abs(depth - high)) / min(abs(least), abs(most))
    # (a crossing lies off the axis ray's by the start's offset and the directions' spread, projected along the axis ray)
    return foot, (light.patch.radius + longest * light.cone.reach) / abs(c)  # type: ignore[return-value]


class TurnedLight:
    """The reach of a scene's turned shares (module docstring), one scene for every line."""

    def __init__(self, scene: Scene, library: MaterialLibrary, cfg: NumericalConfig, rated: frozenset[str] = frozenset()) -> None:
        """``rated``: the physical surfaces (ids) whose light ``arrivals`` bounds."""
        self.scene, self.library, self.cfg = scene, library, cfg
        self.rated = frozenset(i for i, s in enumerate(scene.surfaces) if s.surface_id in rated and s.interaction.kind != "observe")
        # (per share, by identity: the share, held so that its identity stays its own, the floor and what it brings to each rated surface)
        self._arrivals: dict[int, tuple[TurnedShare, float, dict[str, Arrival]]] = {}
        self.faces = [_face(i, s) for i, s in enumerate(scene.surfaces)]
        self.index = {s.surface_id: i for i, s in enumerate(scene.surfaces)}
        self.planes = [i for i, s in enumerate(scene.surfaces) if s.interaction.kind == "observe"]
        self.physical = [i for i, s in enumerate(scene.surfaces) if s.interaction.kind != "observe"]
        self.catching = [i for i, s in enumerate(scene.surfaces) if s.interaction.kind != "observe" or s.interaction.absorbing]
        self._scenes: dict[float, _Scene] = {}
        self._inside: dict[tuple[int, int], bool] = {}
        self._spans: dict[tuple[int, int], tuple[float, float]] = {}
        self._hidden_behind: dict[tuple[int, int, int], bool] = {}

    def exit_planes(self) -> set[str]:
        """Parallel monitors beyond a train of coaxial apertures in a non-scattering exterior.

        All launches and all possible turns must lie strictly on one side. Even
        an unbounded transverse footprint then crosses at most once. Keep the
        usual return analysis for folds, tilted faces and nonuniform media.
        """
        from .stopped_light import scattering_possible

        scene = self.scene
        if (not self.physical or scene.gradients or scene.nonlinear or scene.emitters
                or scattering_possible(scene, self.library, {s.medium for s in scene.sources})):
            return set()
        exits: set[str] = set()
        axes = [self.faces[k].axis for k in self.physical] + [source.direction for source in scene.sources]
        for i in self.planes:
            plane = self.faces[i]
            # An unbounded transverse plane at each rim also has to lie on that side.
            sides = {_side_from(plane, *self._span(k, i)) for k in self.physical}
            for source in scene.sources:
                depth = _dot(source.position, plane.axis)
                sides.add(_side_from(plane, depth, depth))
            if len(sides) != 1 or EITHER in sides:
                continue
            if all(abs(_dot(axis, plane.axis)) >= 1.0 for axis in axes):
                exits.add(scene.surfaces[i].interaction.observation_id or "")
        return exits

    def crossings(self, share: TurnedShare, floor: float, counted: frozenset[str] = frozenset()) -> dict[str, Crossing]:
        """Per observation plane (id) the share may reach: what it may bring there, as a multiple of the share. ``floor``: the
        fraction of the share at or below which a piece is left out. ``counted``: the planes (ids) whose crossing by light that
        passes beside an absorbing plane, on its first leg, is counted elsewhere."""
        graph = self._followed(share, floor, frozenset(i for i in self.planes if self.scene.surfaces[i].interaction.observation_id in counted))
        may_convert = graph.may_convert if graph is not None else bool(self.scene.nonlinear)
        found: dict[str, Crossing] = {}
        for i in self.planes:
            inter = self.scene.surfaces[i].interaction
            if graph is None or may_convert:  # (unfinished reach: it may be anywhere, any number of times)
                power = field = math.inf
            else:
                if not any(i in reached for reached in graph.reached):
                    continue
                power, field = graph.power(i), graph.field(i)
            found[inter.observation_id or ""] = Crossing(min(power, 1.0) if inter.absorbing else power, field, may_convert)
        return found

    def arrivals(self, share: TurnedShare, floor: float) -> dict[str, Arrival]:
        """Per rated surface (id) the share may reach: what it may bring there. ``floor`` as in ``crossings``. The surface that turns the share out of the beam is counted
        only where the light comes back to it: what of the beam itself meets it is a hit beside the chief ray."""
        found = self._arrivals.get(id(share))
        if found is None or found[0] is not share or found[1] != floor:
            self._followed(share, floor, frozenset())
            found = self._arrivals[id(share)]
        return found[2]

    def _followed(self, share: TurnedShare, floor: float, counted: frozenset[int]) -> _Graph | None:
        """``_follow`` in the scene of the share's wavelength; what it brings to the rated surfaces is kept for ``arrivals``."""
        if share.wavelength_nm not in self._scenes:
            self._scenes[share.wavelength_nm] = _Scene(self.scene, self.library, share.wavelength_nm, self.faces)
        graph = self._follow(self._scenes[share.wavelength_nm], share, floor, counted)
        if self.rated:
            rated = {i: self.scene.surfaces[i].surface_id for i in sorted(self.rated)}
            if graph is None or graph.may_convert:
                arrivals = dict.fromkeys(rated.values(), Arrival(math.inf, math.inf))
            else:
                arrivals = {name: Arrival(graph.field(i), graph.field(i, spot=True)) for i, name in rated.items()
                            if any(i in met for met in graph.met)}
            self._arrivals[id(share)] = (share, floor, arrivals)
        return graph

    def sampled_reach(self, wavelength_nm: float, surface_id: str, medium: str, branch: SampledBranch) -> frozenset[str] | None:
        """Reach of reflected or transmitted sample rays from one surface. A sample is a geometric ray, so its cone
        contains only the spread of the recorded directions. Count all nonzero continuations and every possible
        crossing. An unfinished search, conversion or curved path in a gradient medium leaves every plane possible."""
        if medium in self.scene.gradients or medium in self.scene.nonlinear:
            return None
        if wavelength_nm not in self._scenes:
            self._scenes[wavelength_nm] = _Scene(self.scene, self.library, wavelength_nm, self.faces)
        sc = self._scenes[wavelength_nm]
        i = self.index[surface_id]
        d = _unit(branch.direction)
        # Chord length on the unit sphere is 2 sin(angle / 2). Include roundoff of the unit directions.
        spread = 2.0 * _asin(min(1.0, branch.chord / 2.0 + OVERLAP_COS_RESOLUTION))
        patch = replace(_point(branch.position, branch.radius_mm, d), index=i, plane=self.faces[i].plane)
        light = _Light(patch, _cone(d, spread, EITHER), sc.index(medium))
        graph = self._spread(sc, _Graph(), [(-1.0, 0, 0, (i, EITHER, "sample"), light, 1.0, frozenset())],
                             0.0, False, frozenset())
        if graph is None or graph.may_convert or graph.dropped:
            return None
        return frozenset(self.scene.surfaces[j].interaction.observation_id or "" for j in self.planes
                         if any(j in reached for reached in graph.reached))

    def beam_reach(self, wavelength_nm: float, centre, radius_mm: float, direction, reach_rad: float, medium: str, floor: float,
                   most_dropped: int) -> frozenset[str] | None:
        """The observation planes (ids) light may reach that leaves anywhere in the ball of ``radius_mm`` about ``centre`` in
        ``medium``, in directions within ``reach_rad`` of ``direction`` (``validation/stopped_light.py``), over every surface it may
        meet, with what an edge it meets may diffract (``_spread``'s ``edges``). ``floor``: the fraction of its power at or below
        which a piece is not followed; ``None`` (any plane) where more than ``most_dropped`` pieces are not followed so, or more legs
        than are followed. Unlike a turned share it meets no surface first: every surface its cone leads to, the one it is at
        included, may take it. ``None`` also where the light may enter a crystal that generates a second harmonic: the harmonic
        meets the surfaces after it with the reflectances and transmittances of its own wavelength, which the bounds at
        ``wavelength_nm`` do not hold."""
        if wavelength_nm not in self._scenes:
            self._scenes[wavelength_nm] = _Scene(self.scene, self.library, wavelength_nm, self.faces)
        sc = self._scenes[wavelength_nm]
        d = _unit(direction)
        free = _Light(_point(tuple(float(x) for x in centre), radius_mm, d), _cone(d, reach_rad, EITHER), sc.index(medium))
        graph = self._follow(sc, None, floor, frozenset(), free)
        if graph is None or graph.may_convert or graph.dropped > most_dropped:
            return None
        return frozenset(self.scene.surfaces[i].interaction.observation_id or "" for i in self.planes
                         if any(i in reached for reached in graph.reached))

    def _follow(self, sc: _Scene, share: TurnedShare | None, floor: float, counted: frozenset[int],
                free: _Light | None = None) -> _Graph | None:
        """Every patch and cone the share (or the ``free`` light, ``beam_reach``) may leave a surface from, strongest first,
        with what follows from each."""
        if share is None:
            assert free is not None
            return self._spread(sc, _Graph(), [(-1.0, 0, 0, (-1, EITHER, "free"), free, 1.0, frozenset())], floor, False, counted,
                                edges=True)
        first = self.index[share.surface_id]
        face, d = self.faces[first], _unit(share.direction)
        start = tuple(float(x) for x in share.start)
        # (the beam's envelope is ``radius`` wide all along the leg: start where the surface begins, not at the leg's start)
        ahead = max(0.0, _dot(tuple(face.centre[k] - start[k] for k in range(3)), d) - face.radius - share.radius_mm)
        ahead = ahead if math.isfinite(ahead) else 0.0
        curved = share.medium in self.scene.gradients  # (light does not travel straight there)
        beam = _Light(_point(tuple(start[k] + ahead * d[k] for k in range(3)), share.radius_mm, d),
                      _cone(d, _HALF_PI if curved else share.reach_rad, EITHER), None if curved else sc.index(share.medium))
        # Light beyond a finite body or an active area misses the interaction.
        straight_on = share.bypass or self.scene.surfaces[first].interaction.kind == "observe"
        lit = None if straight_on else self._lit(beam, first)
        graph = _Graph()
        if lit is None and not straight_on:  # (only the opaque mount ring around its aperture, or nothing of it)
            return graph
        waiting: list[tuple[float, int, int, tuple[int, int, str], _Light, float, frozenset[int]]] = []
        order = 0

        def leave(parent: int, power: float, i: int, light: _Light, patch: _Face, crossed: frozenset[int]) -> None:
            nonlocal order
            for how, out, weight in self._exits(sc, light, i, patch):
                if power * weight > floor:
                    heapq.heappush(waiting, (-power * weight, order, parent, (i, out.cone.side, how), out, weight, crossed))
                    order += 1

        if lit is not None:
            leave(0, 1.0, first, beam, lit, frozenset())
        else:
            along = _dot(d, face.axis)
            patch = replace(face, centre=start, radius=share.radius_mm / abs(along) if along != 0.0 else math.inf, rectangle=None)
            side = POSITIVE if along > 0.0 else NEGATIVE
            if share.bypass:
                # The exterior starts on the aperture plane. No spherical cap
                # hides other surfaces from a ray that missed the cap.
                patch = replace(patch, plane=True, low=0.0, high=0.0)
                if not face.plane or abs(along) < 1.0:
                    side = EITHER
            passed = replace(beam, patch=patch, cone=replace(beam.cone, side=side))
            waiting.append((-1.0, order, 0, (first, passed.cone.side, "passed"), passed, 1.0, frozenset()))
            order += 1
        return self._spread(sc, graph, waiting, floor, straight_on, counted, order)

    def _spread(self, sc: _Scene, graph: _Graph, waiting: list, floor: float, straight_on: bool, counted: frozenset[int],
                order: int = 1, *, edges: bool = False) -> _Graph | None:
        """``_follow`` from the lights ``waiting`` (heap entries: minus the power, order, parent node, (surface, side, event), the light,
        the share of the parent's power, the planes crossed on the way). ``edges``: light a surface meets other than wholly inside its
        clear aperture (``_within``) may also be diffracted by the aperture's edge, into every direction on either side (a hard edge
        that truncates a beam severely sends its light to any plane ahead, ``decisions.leg_partial_crossings``)."""

        def leave(parent: int, power: float, i: int, light: _Light, patch: _Face, crossed: frozenset[int]) -> None:
            nonlocal order
            for how, out, weight in self._exits(sc, light, i, patch):
                if power * weight > floor:
                    heapq.heappush(waiting, (-power * weight, order, parent, (i, out.cone.side, how), out, weight, crossed))
                    order += 1
                elif weight > 0.0:
                    graph.dropped += 1

        kept: dict[tuple[int, int, str], list[int]] = {}
        while waiting:
            negative, _, parent, key, light, weight, crossed = heapq.heappop(waiting)
            if key[0] >= 0 and self._converts(key[0]):
                # The pump's wavelength no longer bounds the coatings or the directions beyond this face.
                graph.may_convert = True
                return graph
            same = kept.setdefault(key, [])
            node = next((k for k in same if _holds(graph.lights[k], light, self.faces[key[0]])), None)
            if node is None:
                if len(same) >= OWN_PATCHES:
                    light = replace(light, patch=self.faces[key[0]])
                if len(same) >= OWN_CONES:
                    light = replace(light, cone=_any(self.faces[key[0]], key[1]))
                node = next((k for k in same if _holds(graph.lights[k], light, self.faces[key[0]])), None)
            if node is None:
                if len(graph.lights) > MOST_LEGS:
                    return None
                hidden = self._catches(light)
                reached = frozenset(i for i in self.planes if self._meets(light, i, hidden) is not None)
                if straight_on and parent == 0:
                    reached -= counted
                node = graph.add(light, reached)
                same.append(node)
                for i in self.physical:
                    patch = self._meets(light, i, hidden)
                    if patch is not None:
                        if i in self.rated and self._arrives(sc, light, i, patch):
                            graph.met[node][i] = math.sqrt(_focus(light.patch, patch))
                        crossing = frozenset(k for k in reached if self._between(light.patch, k, patch))
                        leave(node, -negative, i, light, patch, crossing)
                        if edges and not self._within(light, i):
                            for side in (POSITIVE, NEGATIVE):
                                heapq.heappush(waiting, (negative, order, node, (i, side, "edge"), _Light(patch, _any(patch, side), None), 1.0,
                                                         crossing))
                                order += 1
            graph.follows[parent].append((node, weight, crossed))
        return graph

    def _within(self, light: _Light, i: int) -> bool:
        """Whether every line of the light that meets surface ``i`` does so inside its clear aperture (an observation plane's active
        area), away from every edge: it crosses both planes across the surface's axis that its profile lies between within the
        aperture (as ``_catches``)."""
        face, s = self.faces[i], self.scene.surfaces[i]
        if light.cone.wide or not math.isfinite(light.patch.radius) or not math.isfinite(face.high - face.low):
            return False
        base = _dot(face.centre, face.axis)
        region = s.interaction.active_aperture if s.interaction.kind == "observe" else s.aperture
        for level in dict.fromkeys((base + face.low, base + face.high)):
            crossing = _footprint(light, face.axis, level)
            if crossing is None:
                return False
            foot, radius = crossing
            if s.geometry == "sphere":
                w = tuple(foot[k] - face.centre[k] for k in range(3))
                across = _dot(w, face.axis)
                room = s.aperture_radius - math.sqrt(max(_dot(w, w) - across * across, 0.0))
            elif region is None or region.shape == "none":
                room = math.inf
            else:
                w = tuple(foot[k] - float(s.origin[k]) for k in range(3))
                room = apertures.room(region, _dot(w, s.u_axis), _dot(w, s.v_axis))
            if room < radius:
                return False
        return True

    def _span(self, i: int, k: int) -> tuple[float, float]:
        """``_extent`` of the whole surface ``i`` along the axis of surface ``k``, kept (every leg asks for it)."""
        found = self._spans.get((i, k))
        if found is None:
            found = self._spans[(i, k)] = _extent(self.faces[i], self.faces[k].axis)
        return found

    def _between(self, start: _Face, plane: int, end: _Face) -> bool:
        """Whether a straight leg from ``start`` to ``end`` may cross the observation plane ``plane``: the two do not lie wholly on
        one side of it."""
        face = self.faces[plane]
        depth = _dot(face.centre, face.axis)
        ends = (*_extent(start, face.axis), *_extent(end, face.axis))
        resolution = _side_resolution(depth, *ends)
        return min(ends) <= depth + resolution and max(ends) >= depth - resolution

    def _meets(self, light: _Light, i: int, hidden: list[tuple[int, float, float]]) -> _Face | None:
        """``_lit`` of surface ``i``, unless a surface that catches all of the light lies wholly before it."""
        if light.patch.index == i and (light.patch.plane or not self._turns_back(light, i)):
            return None
        for k, sense, end in hidden:
            if k != i:
                low, high = self._span(i, k)
                near = low if sense > 0.0 else -high
                if near > sense * end + _side_resolution(low, high, end):
                    return None
        return self._lit(light, i)

    def _turns_back(self, light: _Light, i: int) -> bool:
        """Whether light leaving the curved surface ``i`` may meet it again on a straight leg: a chord of the surface runs along a
        tangent of it, so at most the cone of its normals off the plane across its axis."""
        face = self.faces[i]
        least, most = _along(light.cone, face.axis)
        return face.cone >= _HALF_PI or (least <= 0.0 <= most) or min(abs(least), abs(most)) <= _cos_sin(face.cone)[1] + OVERLAP_COS_RESOLUTION

    def _lit(self, light: _Light, i: int) -> _Face | None:
        """The part of surface ``i`` the light may meet (``None``: it meets none of it)."""
        face, patch, cone = self.faces[i], light.patch, light.cone
        if self._behind(patch, cone, i) or not _overlap(cone, _leg(patch, face)):
            return None
        # (toward the surface, fast enough to be there within the farthest it may lie: a plane without an active area counts
        # light within the laboratory's reach, ``SceneIndex.reach_along``)
        if not math.isfinite(face.radius) and self.scene.surfaces[i].interaction.kind == "observe":
            farthest = self._laboratory(patch)
        else:
            w = tuple(face.centre[k] - patch.centre[k] for k in range(3))
            farthest = math.sqrt(_dot(w, w)) + patch.radius + face.radius
        for axis in (face.axis, patch.axis):
            bottom, top = self._span(i, i) if axis is face.axis else _extent(face, axis)
            (low, high), (least, most) = _extent(patch, axis), _along(cone, axis)
            gap, toward = (low - top, -least) if low > top else (bottom - high, most)
            if gap > _side_resolution(bottom, top, low, high) and (toward <= 0.0 or gap > toward * farthest):
                return None
        if not face.plane:
            return self._cap(light, i)
        depth = _dot(face.centre, face.axis)
        found = None if cone.wide else _footprint(light, face.axis, depth)
        if found is None:
            return face
        part = _common(*found, face.centre, face.radius)
        return None if part is None else replace(face, centre=part[0], radius=part[1], rectangle=None)

    def _cap(self, light: _Light, i: int) -> _Face:
        """The part of a curved surface the light may meet: on a sphere, the cap about the middle of the light's crossings of the
        two planes its aperture lies between; the whole surface of any other shape."""
        face, s = self.faces[i], self.scene.surfaces[i]
        if s.geometry != "sphere" or face.cone >= _HALF_PI or light.cone.wide:
            return face
        base = _dot(face.centre, face.axis)
        ends = [_footprint(light, face.axis, base + level) for level in (face.low, face.high)]
        if ends[0] is None or ends[1] is None:
            return face
        off = [tuple(end[0][k] - face.centre[k] - level * face.axis[k] for k in range(3)) for end, level in zip(ends, (face.low, face.high))]
        middle = tuple(0.5 * (off[0][k] + off[1][k]) for k in range(3))
        half = tuple(0.5 * (off[1][k] - off[0][k]) for k in range(3))
        # (a crossing lies on the straight line between the two planes: within the larger radius of the line of centres)
        across, height = math.sqrt(_dot(half, half)) + max(ends[0][1], ends[1][1]), math.sqrt(_dot(middle, middle))
        if height > s.aperture_radius:  # (its centre moved to the rim: no point of the aperture lies farther from it for that)
            middle = tuple(x * s.aperture_radius / height for x in middle)
            height = s.aperture_radius
        # (two normals whose points lie ``across`` apart across the axis differ by at most ``across / (R cos cone)``)
        chord = across / (s.radius * _cos_sin(face.cone)[0])
        if not chord < 2.0 * _cos_sin(0.5 * face.cone)[1]:
            return face
        rise = math.sqrt((s.radius - height) * (s.radius + height))
        axis = _unit(tuple(middle[k] + rise * face.axis[k] for k in range(3)))
        turned = 2.0 * _asin(0.5 * chord)
        return _Face(i, tuple(float(s.center[k]) + s.radius * axis[k] for k in range(3)), chord * s.radius, axis, turned, False,  # type: ignore[arg-type]
                     -s.radius * (1.0 - _cos_sin(turned)[0]), 0.0)

    def _behind(self, patch: _Face, cone: _Leg, i: int) -> bool:
        """Whether surface ``i`` certainly lies where no straight leg from ``patch`` to ``cone.side`` goes: beyond a plane; beyond a
        sphere's cap seen from inside the sphere (a leg from there crosses the plane of the cap's rim, or meets the cap
        again); inside the sphere, for a leg leaving its outside."""
        if patch.index < 0 or cone.side == EITHER:
            return False
        key = (patch.index, cone.side, i)
        found = self._hidden_behind.get(key)
        if found is None:
            found = self._hidden_behind[key] = self._behind_whole(*key)
        return found

    def _behind_whole(self, start: int, side: int, i: int) -> bool:
        """``_behind`` for light leaving the surface ``start``, wherever on it, to ``side``."""
        s, whole = self.scene.surfaces[start], self.faces[start]
        if whole.plane or (s.geometry == "sphere" and side == NEGATIVE and whole.cone < _HALF_PI):
            return start != i and _side_from(whole, *self._span(i, start)) == _other(side)
        return s.geometry == "sphere" and side == POSITIVE and self._in_ball(start, i)

    def _in_ball(self, sphere: int, i: int) -> bool:
        """Whether surface ``i`` lies wholly in the ball of the spherical surface ``sphere``."""
        if sphere == i:
            return True
        found = self._inside.get((sphere, i))
        if found is None:
            ball, face, s = self.scene.surfaces[sphere], self.faces[i], self.scene.surfaces[i]
            if s.geometry == "sphere":  # (its farthest point: the cap's normal the most turned away from the ball's centre)
                w = tuple(float(ball.center[k] - s.center[k]) for k in range(3))
                between = math.sqrt(_dot(w, w))
                turned = 0.0 if between <= 0.0 else min(_angle(_unit(w), face.axis) + face.cone, _PI)
                far = between * between + s.radius * s.radius - 2.0 * between * s.radius * _cos_sin(turned)[0]
            elif face.plane:
                w = tuple(face.centre[k] - float(ball.center[k]) for k in range(3))
                along = _dot(w, face.axis)
                across = math.sqrt(max(_dot(w, w) - along * along, 0.0)) + face.radius
                far = along * along + across * across
            else:
                far = math.inf
            far = math.sqrt(max(far, 0.0))
            found = self._inside[(sphere, i)] = far <= ball.radius + _side_resolution(far, ball.radius)
        return found

    def _laboratory(self, patch: _Face) -> float:
        """How far from ``patch`` a plane without an active area counts light: the declared reach, or the scene's own extent."""
        farthest = self.cfg.laboratory_reach_mm
        if not math.isfinite(patch.radius):
            return math.inf
        for face in self.faces:
            if math.isfinite(face.radius):
                w = tuple(face.centre[k] - patch.centre[k] for k in range(3))
                farthest = max(farthest, math.sqrt(_dot(w, w)) + face.radius + patch.radius)
        return farthest

    def _catches(self, light: _Light) -> list[tuple[int, float, float]]:
        """The surfaces that certainly meet all of the light on its straight leg: (surface, the sense the light crosses it
        along its axis, how far along that axis it ends). A surface's profile spans its clear aperture between two planes
        across its axis; light whose crossings of both lie inside the aperture passes from one to the other through it."""
        if light.cone.wide or not math.isfinite(light.patch.radius):
            return []
        found = []
        for i in self.catching:
            face, s = self.faces[i], self.scene.surfaces[i]
            if (light.patch.index == i) or not math.isfinite(face.high - face.low) or _kind(s) == "diffraction_grating":
                continue
            least, _most = _along(light.cone, face.axis)
            sense = 1.0 if least > 0.0 else -1.0
            base = _dot(face.centre, face.axis)
            levels = (base + face.low, base + face.high) if sense > 0.0 else (base + face.high, base + face.low)
            low, high = _extent(light.patch, face.axis)
            if (high if sense > 0.0 else -low) > sense * levels[0]:
                continue  # (it does not start wholly before the surface)
            region = s.interaction.active_aperture if s.interaction.kind == "observe" else s.aperture
            for level in dict.fromkeys(levels):
                crossing = _footprint(light, face.axis, level)
                if crossing is None:
                    break
                foot, radius = crossing
                if s.geometry == "sphere":
                    w = tuple(foot[k] - face.centre[k] for k in range(3))
                    across = _dot(w, face.axis)
                    room = s.aperture_radius - math.sqrt(max(_dot(w, w) - across * across, 0.0))
                elif region is None or region.shape == "none":
                    room = math.inf
                else:
                    w = tuple(foot[k] - float(s.origin[k]) for k in range(3))
                    room = apertures.room(region, _dot(w, s.u_axis), _dot(w, s.v_axis))
                if room < radius:
                    break
            else:
                found.append((i, sense, levels[1]))
        return found

    def _sides(self, light: _Light, patch: _Face) -> tuple[int, ...]:
        """The sides of ``patch`` the light may arrive from."""
        cone = light.cone
        sides: tuple[int, ...] = (POSITIVE, NEGATIVE)
        if not cone.wide and patch.cone < _HALF_PI:
            turn, width = _angle(cone.u, patch.axis), cone.reach + patch.cone
            sides = (POSITIVE,) if turn - width >= _HALF_PI else (NEGATIVE,) if turn + width <= _HALF_PI else sides
        if patch.plane:
            beside = _side_from(patch, *_extent(light.patch, patch.axis))
            sides = sides if beside == EITHER else (beside,)
        return sides

    def _arrives(self, sc: _Scene, light: _Light, i: int, patch: _Face) -> bool:
        """Whether light meeting surface ``i`` on ``patch`` may do so in the medium there (``_exits``)."""
        return self.scene.surfaces[i].interaction.kind != "refract" or any(
            sc.arrival_index(light.index, i, side) is not False for side in self._sides(light, patch))

    def _exits(self, sc: _Scene, light: _Light, i: int, patch: _Face) -> list[tuple[str, _Light, float]]:
        """What becomes of light meeting surface ``i`` on ``patch``: (event, the light that goes on, the most of the power that
        goes on so)."""
        s, cone = self.scene.surfaces[i], light.cone
        inter, kind = s.interaction, s.interaction.kind
        sides = self._sides(light, patch)
        low, high = _incidence(cone, patch)
        out: list[tuple[str, _Light, float]] = []
        for side in sides:
            away = _other(side)
            index = light.index
            if kind == "refract":
                met = sc.arrival_index(light.index, i, side)
                if met is False:
                    continue  # (light of another medium: it met that medium's own interface first)
                index = sc.side_index(i, side)
            if inter.scatter is not None or _kind(s) in _ANYWHERE:
                if kind == "modulator" and side == NEGATIVE and inter.scatter is None:
                    continue  # (its back stops the light)
                out.append(("anywhere", _Light(patch, _any(patch, side), index), 1.0))
                if kind not in ("modulator", "absorber", "mirror") and not (inter.grating is not None and inter.grating.reflection):
                    out.append(("anywhere", _Light(patch, _any(patch, away), None if kind == "refract" else index), 1.0))
                continue
            if kind in ("absorber", "thin_lens"):
                if kind == "thin_lens":
                    out.append(("passed", _Light(patch, _cone(cone.u, cone.reach + sc.bends[i], away), index), 1.0))
                continue
            r, t = sc.coefficients(i, side, low, high)
            back = kind == "mirror" and inter.reflective_side != "both" and (inter.reflective_side == "positive") != (side == POSITIVE)
            if back:  # (its coating's reflectance and transmittance are stated for its reflective side)
                r = t = 0.0 if inter.coating is None else 1.0
            onward = cone if cone.wide else _Leg(cone.u, cone.reach, cone.cos, cone.sin, away)
            passed_index = index
            if kind == "refract":
                passed_index = None if self._bends_inside(s, away) else sc.side_index(i, away)
                critical = None if index is None or sc.side_index(i, away) is None else _critical(index, sc.side_index(i, away))  # type: ignore[arg-type]
                if index is None or sc.side_index(i, away) is None or sc.crystal_face(i):
                    r = t = 1.0
                elif critical is not None and high >= critical:  # (total reflection, which ``coefficients`` leaves out)
                    r, t = 1.0, 0.0 if low >= critical else 1.0
                if index is None or passed_index is None or (sc.crystal_face(i) and not patch.plane):
                    onward = _any(patch, away)
                elif patch.plane:
                    onward = sc.refracted(cone, i, patch.axis, side, away)
                else:
                    onward = _snell_curved(cone, patch, index, passed_index, away)
            elif kind in _STRAIGHT_ON and kind not in ("beam_splitter", "mirror"):
                t = 1.0
            if onward.wide:
                onward = _any(patch, away)
            if t > 0.0:
                out.append(("passed", _Light(patch, onward, passed_index), min(t * t, 1.0)))
            if r > 0.0:
                # (a crystal's face may turn one wave into the other, which leaves in another direction)
                spread = cone.wide or patch.cone >= _HALF_PI or self._bends_inside(s, side) or (kind == "refract" and sc.crystal_face(i))
                image = _any(patch, side) if spread else _cone(
                    _reflected(cone.u, patch.axis), cone.reach + 2.0 * patch.cone, side)
                out.append(("reflected", _Light(patch, image, None if self._bends_inside(s, side) else index), min(r * r, 1.0)))
        return out

    def _converts(self, i: int) -> bool:
        """Whether a crystal that generates a second harmonic (``Scene.nonlinear``) lies on either side of surface ``i``."""
        s = self.scene.surfaces[i]
        return s.medium_pos in self.scene.nonlinear or s.medium_neg in self.scene.nonlinear

    def _bends_inside(self, s, side: int) -> bool:
        """Whether light does not travel straight in the medium on ``side`` of a surface (a gradient-index rod)."""
        return (s.medium_pos if side == POSITIVE else s.medium_neg) in self.scene.gradients


def _holds(held: _Light, light: _Light, whole: _Face) -> bool:
    """Whether ``held`` covers ``light``, both leaving the surface ``whole`` by the same event: its patch and its directions."""
    if held.index != light.index:
        return False
    if held.patch != whole:
        w = tuple(held.patch.centre[k] - light.patch.centre[k] for k in range(3))
        if math.sqrt(_dot(w, w)) + light.patch.radius > held.patch.radius + _side_resolution(held.patch.radius):
            return False
    if held.cone.wide:
        return True
    return not light.cone.wide and _angle(held.cone.u, light.cone.u) + light.cone.reach <= held.cone.reach + OVERLAP_COS_RESOLUTION


def _stalled(changes: list[float]) -> bool:
    """Whether the steps of a sum over returning light shrink too slowly to settle (``SLOW_ROUNDS``)."""
    return len(changes) > 2 * SLOW_ROUNDS and changes[-1] > 0.5 * changes[-1 - SLOW_ROUNDS]


class _Graph:
    """Where one share goes: per node (0: the share as it arrives at the surface that turns it; else light leaving a patch
    within a cone) the planes its leg may cross and the rated surfaces it may meet (each with the square root of its ``_focus`` there), and the nodes that may follow, each with the most of the node's power that
    goes on so and the planes the leg may cross on the way there."""

    def __init__(self) -> None:
        self.lights: list[_Light | None] = [None]
        self.reached: list[frozenset[int]] = [frozenset()]
        self.met: list[dict[int, float]] = [{}]
        self.follows: list[list[tuple[int, float, frozenset[int]]]] = [[]]
        self._legs: dict[bool, float] = {}
        self.dropped = 0  # (the pieces not followed: at or below the floor)
        self.may_convert = False  # (stopped at a face of a crystal that can generate a second harmonic)
        self._amplitudes: list[list[tuple[int, float]]] | None = None

    def add(self, light: _Light, reached: frozenset[int]) -> int:
        self.lights.append(light)
        self.reached.append(reached)
        self.met.append({})
        self.follows.append([])
        return len(self.lights) - 1

    def power(self, plane: int | None) -> float:
        """The most power that crosses ``plane``, as a multiple of the share: ``V = max (f_0 [reached] + sum f ([crossed] + V'))``
        over the nodes that follow and the light that meets no further surface (``f_0``), the parts ``f`` within their
        bounds and together at most 1. ``None``: every leg counts as a crossing."""
        return self._total(plane, False)

    def field(self, plane: int | None, *, spot: bool = False) -> float:
        """The most summed amplitude of the pieces crossing ``plane`` (a plane or a rated surface), as a multiple of the share's:
        ``A = [reached] + sum sqrt(f) A'`` (a leg's light crosses it at once). ``spot``: each leg's amplitude at one point of the
        rated surface (``Arrival.spot``)."""
        return self._total(plane, True, spot)

    def _step(self, node: int, value: list[float], plane: int | None, field: bool, spot: bool) -> float:
        there = 1.0 if plane is None or plane in self.reached[node] else self.met[node].get(plane, 0.0)
        there = 1.0 if there > 0.0 and not spot else there
        if field:
            return correctly_rounded_sum([there, *[root * value[k] for k, root in self._roots()[node]]])
        follows = self.follows[node]
        total, left = 0.0, 1.0
        ways = [(value[k] + (1.0 if plane is None or plane in crossed else 0.0), weight) for k, weight, crossed in follows]
        for best, weight in sorted((*ways, (there, 1.0)), reverse=True):
            part = min(weight, left)
            total, left = total + part * best, left - part
            if left <= 0.0:
                break
        return total

    def _roots(self) -> list[list[tuple[int, float]]]:
        """Per node the nodes that may follow, each with the most of the node's amplitude that goes on so (once the graph is whole)."""
        if self._amplitudes is None:
            self._amplitudes = [[(k, math.sqrt(weight)) for k, weight, _ in follows] for follows in self.follows]
        return self._amplitudes

    def _round(self, value: list[float], moved: list[bool] | None, plane: int | None, field: bool,
               spot: bool = False) -> tuple[list[float], list[bool]]:
        """The next round's values and which of them changed (``moved``: the last round's; ``None``: the first round). A node whose
        followers kept their values keeps its own."""
        after = [self._step(k, value, plane, field, spot) if moved is None or any(moved[n] for n, _, _ in self.follows[k]) else value[k]
                 for k in range(len(value))]
        return after, [a != b for a, b in zip(after, value)]

    def _total(self, plane: int | None, field: bool, spot: bool = False) -> float:
        """The value of the share's node, summed round by round from below. Without a closed path the rounds end exact; with
        one, a last step of ``change`` leaves at most ``change`` times the legs of the longest way (``_most_legs``) to come."""
        value, changes, moved = [0.0] * len(self.lights), [], None
        for _ in range(MOST_ROUNDS):
            after, moved = self._round(value, moved, plane, field, spot)
            change = max(a - b for a, b in zip(after, value))
            value = after
            changes.append(change)
            if change <= 0.0:
                return value[0]
            if change <= SETTLED:
                return value[0] + change * self._most_legs(field)
            if _stalled(changes):
                break  # (a closed path without a loss, or with one too small to bound its returns)
        return math.inf

    def _most_legs(self, field: bool) -> float:
        """``_total`` with a crossing on every leg (``inf``: not settled). With ``W`` a round's values and ``change`` its step,
        ``(1 + e) W`` bounds the sum once ``change <= e / (1 + e)``."""
        if field not in self._legs:
            value, found, changes, moved = [0.0] * len(self.lights), math.inf, [], None
            for _ in range(MOST_ROUNDS):
                after, moved = self._round(value, moved, None, field)
                change = max(a - b for a, b in zip(after, value))
                value = after
                changes.append(change)
                if change <= SETTLED:
                    found = (1.0 + 2.0 * SETTLED) * value[0]
                    break
                if _stalled(changes):
                    break
            self._legs[field] = found
        return self._legs[field]
