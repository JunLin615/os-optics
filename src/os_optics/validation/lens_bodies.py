"""Left-out light a lens body may hold: total internal reflection at its faces, or a face met twice between two reflections.

The exposure bound counts a face of a lens once between two reflections and lets every reflection inside the lens take the
face's partial reflectance (``validation/resonance.py``). Light that meets a face from the glass at or beyond the critical
angle keeps all of its power there and may run from face to face many times before a partial reflection lets it go: each
face then takes the full field of the light at every bounce, and a partial-reflection series alone misses them (rays started in random
directions inside a biconvex singlet meet its faces beyond the critical angle thousands of times in a row). The same count
fails where refraction turns light back onto a refracting face it already passed. This module finds the lens bodies where the
left-out light does either. The exposure upper bound of their faces is withheld and the run names the body
(``EXPOSURE_BOUND_WITHHELD``, cause ``LIGHT_HELD_IN_LENS``, ``validation/exposures.py``).

Which bodies. An element with a curved refracting surface, with all its refracting surfaces, plane or curved. Plane-faced
solids are ``validation/solid_folds.py``'s.

Which light. The branches the trace or a probe trace leaves out of a followed hit (``coating_use.left_out``: the reflection or
the transmission whose power is at most the line's own level) and a grating's unfollowed orders, each on its way through
refractions, plates and lenses, and the part of a followed beam that is totally reflected at a face its chief ray leaves. At
each lens face a branch meets it also goes on as that face's reflection, ``REFLECTIONS`` times in all, or once at a face of at
most ``WEAK_REFLECTION`` (an antireflection coating's). Mirrors, splitters and the other plane faces it meets turn it as well,
regardless of the fraction turned, and a prism's face turns all of it beyond the critical angle: a
lens behind a fold is reached as one in the open beam is. A branch is followed as real rays over the edge of its beam and
halfway to it. ``K`` beam radii from its axis the beam carries at most an eighth of the level past a line (``decisions.envelope_sigmas``):

* a hit its Gaussian state describes: rays of the ellipsoid the beam fills in the phase space of position and slope at ``K``:
  with the 1/e^2 radius ``w``, the wavefront radius ``R_c`` and the far-field half angle ``theta`` of each axis, ``x = K w cos t``,
  ``x' = K (w / R_c cos t + (w_0 theta / w) sin t)``, shared between the axes by ``cos phi`` and ``sin phi``;
* any other hit (an aberration-dominated ghost inside a lens): its own pupil rays, their offsets and directions from the chief
  ray scaled from the largest launch offset among them to ``K``.

The rays can witness total reflection or a repeated crossing. Absence of a witness does not bound the field.
Use ``lens_enclosure`` for a separate all-orders bound on each lens face over the continuous launch envelopes,
or withhold that face's bound with the reason a certificate is unavailable. A splitter tree can grow exponentially. Where its live rays exceed
``MAX_LIVE_RAYS`` or paths remain after the walk's step limit, the screen is incomplete. Withhold the lens bounds
at this wavelength, without claiming any particular lens holds the light. The other
surfaces of the scene keep their bounds: light a body holds leaves it only where it meets a face below the critical angle, and
the counts hold what those partial reflections send on.

Arithmetic: ``+ - x /`` and ``sqrt`` on elementwise NumPy, the libm-free trigonometry of ``math.exact_trig`` and the trace's own
intersections and refraction: the same bits in every runtime.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ..config import NumericalConfig
from ..math.exact_trig import cos_sin
from ..math.vectors import dot, normalize
from ..optics.materials.library import MaterialLibrary
from ..optics.rays.decisions import envelope_sigmas
from ..optics.rays.hits import SurfaceHit
from ..optics.surfaces.geometry import PlaneBatch, SphereBatch, intersect
from ..optics.surfaces.grating import diffracted, propagating_orders
from ..optics.surfaces.interaction import reflect_dir, refract, thin_lens_dir
from ..optics.surfaces.tabulated_lens import response_at
from ..scene.model import Scene
from .coating_use import STRAIGHT, LineKey, left_out
from .lens_enclosure import enclosure
from .observations import gaussian_ray_spread
from .resonance import _DEGREES, _HALF_PI, _coefficients, EITHER, INDEX_TOL, NEGATIVE, POSITIVE, RETURN_ANGLE_SIGMAS, _asin, _dot, _index

#: Rays of a beam's ellipsoid: the steps of ``t``, the shares ``phi`` between the two axes, and the parts of ``K``.
ELLIPSE_STEPS = 12
AXIS_SHARES = 4
SHELLS = (1.0, 0.5)
#: The smallest cosine of incidence by which a ray is set back from a tilted surface before it is brought onto it.
GRAZING_COS = 0.02
#: Partial reflections at lens faces a left-out branch is followed through, and the amplitude reflectance (1 % of the power) up
#: to which a face's reflection is the only one.
REFLECTIONS = 2
WEAK_REFLECTION = 0.1
#: Limit simultaneous rays before joining a branching walk's next layer. Every row stores the ray and one flag per surface.
MAX_LIVE_RAYS = 262144
#: Rays followed at once.
BATCH_RAYS = 16384
#: Rays whose distances to every surface are worked out at once (``_Walk.nearest``).
BLOCK_RAYS = 1024


#: The surfaces of no lens body, beside refracting ones, that turn a part of the light and may pass the rest.
TURNING = frozenset({"mirror", "beam_splitter", "neutral_density"})


@dataclass(frozen=True)
class LensHold:
    """A lens body that may hold left-out light at one vacuum wavelength: its refracting surfaces, the face the light is held
    at (``at``), and how: the widest angle of incidence found there with the critical angle (deg, in the glass), or, where
    refraction turns the light back onto the face without a reflection between, ``None`` for both.
    With no such face, the all-orders field bound, the reason no certificate was found, or neither
    if the sampled walk exhausted its budget."""

    element_id: str
    surfaces: tuple[str, ...]
    wavelength_nm: float
    at: str | None
    angle_deg: float | None = None
    critical_deg: float | None = None
    field_bound: float | None = None
    uncertified: str | None = None


#: Per vacuum wavelength: surface id -> the body that holds light at it.
LensHolds = dict[float, dict[str, LensHold]]


def lens_bodies(scene: Scene) -> dict[str, tuple[int, ...]]:
    """Per element with a curved refracting surface, its refracting surfaces (indices)."""
    faces: dict[str, list[int]] = {}
    for i, s in enumerate(scene.surfaces):
        if s.interaction.kind == "refract":
            faces.setdefault(s.owner_id, []).append(i)
    return {owner: tuple(found) for owner, found in faces.items() if any(scene.surfaces[i].geometry != "plane" for i in found)}


def _unit_ellipsoid() -> np.ndarray:
    """Rows ``(cos phi cos t, cos phi sin t, sin phi cos t, sin phi sin t)`` of the ellipsoid's rays, shell by shell."""
    t = np.tile(np.arange(ELLIPSE_STEPS, dtype=np.float64) * (2.0 * math.pi / ELLIPSE_STEPS), AXIS_SHARES)
    phi = np.repeat(np.arange(AXIS_SHARES, dtype=np.float64) * (math.pi / AXIS_SHARES), ELLIPSE_STEPS)
    (ct, st), (cp, sp) = cos_sin(t), cos_sin(phi)
    rows = np.stack([cp * ct, cp * st, sp * ct, sp * st], axis=1)
    return np.concatenate([part * rows for part in SHELLS])


@dataclass
class _Rays:
    """Rays of left-out branches: origins, directions, the index of each one's medium, the refracting surfaces it passed since its
    last reflection, the reflections at lens faces it is still followed through."""

    o: np.ndarray
    d: np.ndarray
    n: np.ndarray
    passed: np.ndarray
    left: np.ndarray


class _Walk:
    """One wavelength's scene as the branches' rays meet it, and what they show at the lens bodies' faces."""

    def __init__(self, scene: Scene, library: MaterialLibrary, cfg: NumericalConfig, wavelength_nm: float) -> None:
        self.surfaces, self.cfg, self.wavelength_nm = scene.surfaces, cfg, wavelength_nm
        self.bodies = lens_bodies(scene)
        self.faces = {i for found in self.bodies.values() for i in found}
        self.library = library
        indices = {medium: _index(library, medium, wavelength_nm) for s in scene.surfaces for medium in (s.medium_pos, s.medium_neg)}
        self.index = [(indices[s.medium_pos], indices[s.medium_neg]) for s in scene.surfaces]
        #: Per face that reflects at all, the part of ``REFLECTIONS`` one reflection there uses.
        self.uses: dict[int, int] = {}
        for i in self.faces:
            amplitude = _coefficients(scene.surfaces[i], EITHER, 0.0, _HALF_PI, library, wavelength_nm)[0]
            if amplitude > 0.0:
                self.uses[i] = 1 if amplitude > WEAK_REFLECTION else REFLECTIONS
        #: Per face the largest sine of incidence of light it reflects totally, and the faces some light passed twice.
        self.held: dict[int, float] = {}
        self.again: set[int] = set()
        self.incomplete = False
        self.ellipsoid = _unit_ellipsoid()
        #: The surfaces rays meet: the planes and the spheres crossed together, the others (``alone``) one by one (``nearest``).
        self.met = [i for i, s in enumerate(scene.surfaces) if s.interaction.kind != "observe"]
        kinds = {kind: [row for row, i in enumerate(self.met) if scene.surfaces[i].geometry == kind] for kind in ("plane", "sphere")}
        self.batches = [(np.array(rows), batch([scene.surfaces[self.met[row]] for row in rows]))
                        for rows, batch in ((kinds["plane"], PlaneBatch), (kinds["sphere"], SphereBatch)) if rows]
        self.alone = [row for row, i in enumerate(self.met) if scene.surfaces[i].geometry not in kinds]
        self.forward = self._forward_train()

    def _forward_train(self) -> dict[int, tuple[float, np.ndarray]]:
        """Entry cosine and faces ahead for singlets where a last transmitted leg cannot turn back or reach TIR.

        Only coaxial, separated biconvex singlets of one index pair. Between bodies the transverse
        displacement is at most two clear radii. Hence every incoming ray from another body lies in
        a cone of sine a. Every normal lies within sine b of its signed axis. For index ratio r < 1,
        Snell gives the inward direction r*d + (cos_t - r*cos_i)*normal. The transverse part has
        norm at most v = r*a + (1 - r*cos_i)*b. At an exit its sine of incidence is at most v+b.
        Require that to be subcritical with enough room that even the refracted ray points forward.
        Then the same argument applies at every later body. A missed face can only stop the walk
        (including a medium mismatch) or leave a larger gap.
        """
        if len(self.bodies) < 2 or len(self.faces) != len(self.met) or any(len(pair) != 2 for pair in self.bodies.values()):
            return {}
        first = self.met[0]
        outer, glass = self.index[first]
        if outer is None or glass is None or outer <= 0.0 or glass - outer <= INDEX_TOL:
            return {}
        axis = self.surfaces[first].cap_axis
        # Leave room for roundoff at the angular and axial comparisons. Extreme scales use the full walk.
        guard = 1e-6
        advance = self.cfg.ray_min_advance_mm
        spans = []
        width = b = scale = 0.0
        smallest = math.inf
        for i in self.met:
            face = self.surfaces[i]
            if (face.geometry != "sphere" or face.profile_edge is not None or face.walls
                    or self.index[i] != (outer, glass)):
                return {}
            sign = float(_dot(face.cap_axis, axis))
            axial = float(_dot(face.center, axis))
            if abs(sign) != 1.0 or not np.array_equal(face.cap_axis, sign * axis) or not np.array_equal(face.center, axial * axis):
                return {}
            radius = face.radius
            clear = face.aperture_radius + self.cfg.aperture_edge_tol_mm
            if not 0.0 < clear < radius:
                return {}
            scale = max(scale, abs(axial) + radius)
            smallest = min(smallest, radius)
            width = max(width, clear)
            b = max(b, clear / radius)
            vertex = axial + sign * radius
            rim = axial + sign * math.sqrt((radius - clear) * (radius + clear))
            spans.append((min(vertex, rim), max(vertex, rim), sign, face.owner_id, i))
        spans.sort()
        gap = math.inf
        for k, (lo, _, sign, owner, _) in enumerate(spans):
            if sign != (-1 if k % 2 == 0 else 1) or (k and lo <= spans[k - 1][1] + advance):
                return {}
            if k % 2 and owner != spans[k - 1][3]:
                return {}
            if k and k % 2 == 0:
                gap = min(gap, lo - spans[k - 1][1])
        # Large coordinates relative to the sphere radii magnify the roundoff of the
        # quadratic (squared distances divided by a radius). Fall back if that scale
        # competes with the minimum advance or the gap and normal angle margins.
        error = 4096.0 * np.finfo(float).eps * scale * (scale / smallest)
        if not error < min(advance, guard * gap, guard * smallest):
            return {}
        r = outer / glass
        slope = 2.0 * width / gap
        c = 1.0 / math.sqrt(1.0 + slope * slope)
        if not b + guard < c:
            return {}
        a = c * slope
        cos_b = math.sqrt((1.0 - b) * (1.0 + b))
        cos_i = c * cos_b - a * b
        v = r * a + (1.0 - r * cos_i) * b
        if not v + b + guard < r * cos_b:
            return {}
        return {i: (c, np.array([s[4] for s in (spans[:k + 1] if k % 2 else spans[k:])]))
                for k, (_, _, _, _, i) in enumerate(spans)}

    def total(self, i: int, sine: np.ndarray, n1: float, n2: float) -> np.ndarray:
        """Which rays meeting surface ``i`` from index ``n1`` are totally reflected there (noted at a lens body's face)."""
        beyond = n1 * sine >= n2
        if i in self.faces and bool(np.any(beyond)):
            self.held[i] = max(self.held.get(i, 0.0), float(np.max(sine[beyond])))
        return beyond

    def settled(self) -> bool:
        """Whether every body already holds light or the screen ran out of resources."""
        return self.incomplete or all(any(i in self.held for i in found) for found in self.bodies.values())

    def _packet(self, hit: SurfaceHit, level: float) -> tuple[float, bool]:
        """Radius of the launch envelope and whether to use the Gaussian ellipsoid."""
        g = hit.gstate
        k = envelope_sigmas(level, hit.power_W, False, 1.0)
        k = RETURN_ANGLE_SIGMAS if k is None else k
        valid = g.valid and not hit.chief_obstructed and hit.miss_distance_mm != math.inf
        if valid and hit.miss_distance_mm is None:
            spread = gaussian_ray_spread(hit, self.cfg)  # type: ignore[arg-type]  # SurfaceHit carries the ArrivalRecord fields it reads
            valid = spread is None or spread.ratio <= self.cfg.gaussian_max_ray_spread_ratio
        return k, valid

    def extent(self, hit: SurfaceHit, level: float) -> tuple[float, float]:
        """Bounds on position and slope offsets over the full launch envelope."""
        k, valid = self._packet(hit, level)
        if valid:
            g = hit.gstate
            # The two slope terms on each axis have norm equal to the far-field half angle.
            return k * max(g.radius("x"), g.radius("y")), k * max(g.far_field_half_angle("x"), g.far_field_half_angle("y"))
        launch = hit.pupil_launch
        widest = math.sqrt(float(np.max(launch[:, 0] * launch[:, 0] + launch[:, 1] * launch[:, 1]))) if len(launch) else 0.0
        if widest <= 0.0 or len(launch) != len(hit.pupil_points):
            return math.inf, math.inf

        def bound(offsets):
            return k / widest * math.sqrt(float(np.max(dot(offsets, offsets))))

        return bound(hit.pupil_points - hit.position), bound(hit.pupil_directions - hit.direction)

    def launched(self, hit: SurfaceHit, i: int, level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(points on surface ``i``, normals there, directions) of a followed hit's rays (module docstring)."""
        s, g = self.surfaces[i], hit.gstate
        chief, at = np.array(hit.direction, dtype=np.float64), np.array(hit.position, dtype=np.float64)
        k, valid = self._packet(hit, level)
        if valid:
            offsets, slopes = np.zeros((len(self.ellipsoid), 3)), np.zeros((len(self.ellipsoid), 3))
            for axis, column, frame in (("x", 0, g.bx), ("y", 2, g.by)):
                w, r = g.radius(axis), g.curvature_radius(axis)
                along, across = self.ellipsoid[:, column], self.ellipsoid[:, column + 1]
                slope = k * ((0.0 if r is None else w / r) * along + g.waist_radius(axis) * g.far_field_half_angle(axis) / w * across)
                offsets += (k * w * along)[:, None] * frame
                slopes += slope[:, None] * frame
        else:
            launch = hit.pupil_launch
            widest = math.sqrt(float(np.max(launch[:, 0] * launch[:, 0] + launch[:, 1] * launch[:, 1]))) if len(launch) else 0.0
            if widest <= 0.0 or len(launch) != len(hit.pupil_points):
                return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))
            offsets = np.concatenate([part * k / widest * (hit.pupil_points - at) for part in SHELLS])
            slopes = np.concatenate([part * k / widest * (hit.pupil_directions - chief) for part in SHELLS])
        directions, _ = normalize(chief + slopes, self.cfg.parallel_dot_tol)
        # (each ray from before the surface onto it: back by more than the surface departs from the plane across the chief ray)
        directions = np.concatenate([chief[None, :], directions])
        offsets = np.concatenate([np.zeros((1, 3)), offsets])
        back = 2.0 * (self.cfg.ray_min_advance_mm + np.sqrt(dot(offsets, offsets)) / max(hit.cos_aoi, GRAZING_COS))
        origins = at + offsets - back[:, None] * directions
        found = intersect(s, origins, directions, self.cfg)
        same = (dot(directions, found.normal) < 0.0) == bool(_dot(chief, hit.normal) < 0.0)
        rows = np.isfinite(found.t) & found.inside & same
        return found.point[rows], found.normal[rows], directions[rows]

    def branches(self, hit: SurfaceHit, i: int, level: float, every: bool) -> list[_Rays]:
        """The rays of a followed hit's left-out branches, as they leave surface ``i``."""
        s = self.surfaces[i]
        dn = float(_dot(hit.direction, hit.normal))
        side = POSITIVE if dn < 0.0 else NEGATIVE
        n1, n2 = self.index[i] if side == POSITIVE else self.index[i][::-1]
        if n1 is None:
            return []
        if s.interaction.kind == "diffraction_grating":
            return self.orders(hit, i, level, n1, n2)
        reflection, transmission = left_out(hit, s, side, n1, n2, level, every)
        lens_side = i in self.faces and n2 is not None and n1 > n2
        chief_sine = math.sqrt(max((1.0 - abs(dn)) * (1.0 + abs(dn)), 0.0))
        if not (reflection or transmission or (lens_side and n2 is not None and n1 * chief_sine < n2)):
            return []
        point, normal, d = self.launched(hit, i, level)
        if not len(d):
            return []
        out = []
        if lens_side and n2 is not None and n1 * chief_sine < n2:
            self.total(i, _sine(d, normal), n1, n2)
        if reflection:
            out.append(self.rays(point, reflect_dir(d, normal, self.cfg.parallel_dot_tol)[0], n1))
        if transmission:
            # (what the surface reflects here is the other branch, or followed by the trace)
            for passed in self.through(i, self.rays(point, d, n1, 0), normal):
                passed.left[:] = REFLECTIONS
                out.append(passed)
        return out

    def orders(self, hit: SurfaceHit, i: int, level: float, n1: float, n2: float | None) -> list[_Rays]:
        """A grating's branches: every order that propagates at the chief ray (not every efficiency is known)."""
        s = self.surfaces[i]
        grating = s.interaction.grating
        exit_n = n1 if grating.reflection else n2
        if exit_n is None:
            return []
        point, _, d = self.launched(hit, i, level)
        ratio = hit.wavelength_nm / grating.period_nm
        out = []
        for m in propagating_orders(float(_dot(hit.direction, grating.k_axis)), float(_dot(hit.direction, grating.groove_axis)), ratio, n1, exit_n):
            turned, ok = diffracted(d, s.normal, grating.k_axis, m, ratio, n1, exit_n, grating.reflection)
            out.append(self.rays(point[ok], turned[ok], exit_n))
        return out

    def rays(self, point: np.ndarray, d: np.ndarray, n: float, left: int = REFLECTIONS) -> _Rays:
        return _Rays(point, d, np.full(len(d), n), np.zeros((len(d), len(self.surfaces)), dtype=bool), np.full(len(d), left))

    def through(self, i: int, rays: _Rays, normal: np.ndarray) -> list[_Rays]:
        """The rays surface ``i``, on which they stand, passes on and a lens face reflects, those it reflects totally noted."""
        s = self.surfaces[i]
        inter, kind = s.interaction, s.interaction.kind
        if inter.diffractive is not None:
            return []  # (its light goes on in orders this walk does not follow)
        if kind == "refract":
            positive = dot(rays.d, normal) < 0.0
            parts = []
            for side, rows, (n1, n2) in ((POSITIVE, positive, self.index[i]), (NEGATIVE, ~positive, self.index[i][::-1])):
                if n1 is None or n2 is None:
                    continue
                part = np.flatnonzero(rows & (np.abs(rays.n - n1) <= INDEX_TOL))
                if not len(part):
                    continue
                beyond = self.total(i, _sine(rays.d[part], normal[part]), n1, n2)
                goes = part[~beyond]
                if i not in self.faces:
                    r, t = self.shares(i, side, rays.d[goes], normal[goes])
                    parts += self.turned(rays, part[beyond], normal, 1.0) + self.turned(rays, goes, normal, r)
                    if t <= 0.0:
                        continue
                if not len(goes):
                    continue
                turned = refract(rays.d[goes], normal[goes], n1, n2, self.cfg.parallel_dot_tol)
                passed = rays.passed[goes].copy()
                if i in self.faces and bool(np.any(passed[:, i])):
                    self.again.add(i)
                passed[:, i] = True
                parts.append(_Rays(rays.o[goes], turned.d_out, np.full(len(goes), n2), passed, rays.left[goes]))
                back = goes[rays.left[goes] >= self.uses[i]] if i in self.uses else goes[:0]
                if len(back):
                    mirrored = reflect_dir(rays.d[back], normal[back], self.cfg.parallel_dot_tol)[0]
                    parts.append(_Rays(rays.o[back], mirrored, rays.n[back], np.zeros_like(rays.passed[back]), rays.left[back] - self.uses[i]))
            return parts
        if kind == "thin_lens":
            focal = inter.focal_length if inter.table is None else response_at(inter.table, self.wavelength_nm)[0]
            if focal == 0.0 or not math.isfinite(focal):
                return []
            turned, ok = thin_lens_dir(rays.o, s.origin, s.normal, rays.d, focal, self.cfg.parallel_dot_tol)
            return [_Rays(rays.o[ok], turned[ok], rays.n[ok], rays.passed[ok], rays.left[ok])]
        if kind in TURNING:
            positive = dot(rays.d, normal) < 0.0
            parts = []
            for side, part in ((POSITIVE, np.flatnonzero(positive)), (NEGATIVE, np.flatnonzero(~positive))):
                r, t = self.shares(i, side, rays.d[part], normal[part])
                parts += self.turned(rays, part, normal, r)
                if len(part) and t > 0.0:
                    parts.append(_Rays(rays.o[part], rays.d[part], rays.n[part], rays.passed[part], rays.left[part]))
            return parts
        return [rays] if kind in STRAIGHT else []  # (an absorber, a grating: the rays' end, or orders not followed here)

    def shares(self, i: int, side: int, d: np.ndarray, normal: np.ndarray) -> tuple[float, float]:
        """The largest (reflectance, transmittance) of surface ``i``, met from ``side``, over these rays' angles."""
        if not len(d):
            return 0.0, 0.0
        sine = _sine(d, normal)
        r, t = _coefficients(self.surfaces[i], side, _asin(float(np.min(sine))), _asin(float(np.max(sine))), self.library, self.wavelength_nm)
        return min(r * r, 1.0), min(t * t, 1.0)

    def turned(self, rays: _Rays, rows: np.ndarray, normal: np.ndarray, reflectance: float) -> list[_Rays]:
        """The reflections of ``rows`` of ``rays`` at a surface of no lens body, even for a weak turn."""
        if not len(rows) or reflectance <= 0.0:
            return []
        mirrored = reflect_dir(rays.d[rows], normal[rows], self.cfg.parallel_dot_tol)[0]
        return [_Rays(rays.o[rows], mirrored, rays.n[rows], np.zeros_like(rays.passed[rows]), rays.left[rows])]

    def nearest(self, o: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The row of ``met`` each ray meets first (-1: it leaves the scene), from the distances alone: the points and normals of the
        crossings are worked out where a ray ends up. Block by block: the tables of all rays at once do not fit the processor's caches."""
        first = np.empty(len(d), dtype=np.int64)
        for start in range(0, len(d), BLOCK_RAYS):
            block = slice(start, start + BLOCK_RAYS)
            times = np.empty((len(self.met), len(d[block])))
            for rows, batch in self.batches:
                times[rows] = batch.times(o[block], d[block], self.cfg)
            for row in self.alone:
                times[row] = intersect(self.surfaces[self.met[row]], o[block], d[block], self.cfg).t
            first[block] = np.where(np.isfinite(np.min(times, axis=0)), np.argmin(times, axis=0), -1)
        return first

    def run(self, rays: _Rays) -> None:
        """The rays on until each has ended or left the scene."""
        for _ in range(2 * (REFLECTIONS + 1) * (len(self.met) + 1)):
            if not len(rays.d) or self.settled():
                return
            nearest = self.nearest(rays.o, rays.d)
            parts = []
            for row, i in enumerate(self.met):
                here = np.flatnonzero(nearest == row)
                if not len(here):
                    continue
                if i in self.forward:
                    # After the final reflection, discard an outside ray entering the
                    # forward cone only if none of the faces ahead was passed already.
                    cosine, ahead = self.forward[i]
                    entering = (rays.left[here] == 0) & (rays.n[here] == self.index[i][0])
                    entering &= dot(rays.d[here], self.surfaces[i].cap_axis) <= -cosine
                    if bool(entering.any()):
                        entering[entering] = ~rays.passed[np.ix_(here[entering], ahead)].any(axis=1)
                        here = here[~entering]
                        if not len(here):
                            continue
                h = intersect(self.surfaces[i], rays.o[here], rays.d[here], self.cfg)
                on = np.isfinite(h.t) & h.inside
                here = here[on]
                if not len(here):
                    continue
                parts += self.through(i, _Rays(h.point[on], rays.d[here], rays.n[here], rays.passed[here], rays.left[here]), h.normal[on])
            if sum(len(part.d) for part in parts) > MAX_LIVE_RAYS:
                self.incomplete = True
                return
            joined = _joined(parts)
            if joined is None:
                return
            rays = joined
        self.incomplete = True


def _sine(d: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """The sine of each ray's angle to the normal."""
    c = np.minimum(np.abs(dot(d, normal)), 1.0)
    return np.sqrt((1.0 - c) * (1.0 + c))


def _joined(parts: list[_Rays]) -> _Rays | None:
    if not parts:
        return None
    return _Rays(np.concatenate([p.o for p in parts]), np.concatenate([p.d for p in parts]), np.concatenate([p.n for p in parts]),
                 np.concatenate([p.passed for p in parts]), np.concatenate([p.left for p in parts]))


def held_light(scene: Scene, library: MaterialLibrary, cfg: NumericalConfig, hits: Iterable[SurfaceHit], inputs: dict[LineKey, float],
               open_lines: frozenset[LineKey] = frozenset(), faint: dict[LineKey, tuple[float, float]] | None = None) -> LensHolds:
    """Per vacuum wavelength the lens bodies that may hold left-out light (module docstring; the arguments of
    ``coating_use.coating_uses``)."""
    if not lens_bodies(scene):
        return {}
    index_of = {s.surface_id: i for i, s in enumerate(scene.surfaces)}
    ids = [s.surface_id for s in scene.surfaces]
    by_wavelength: dict[float, list[SurfaceHit]] = {}
    for hit in hits:
        by_wavelength.setdefault(hit.wavelength_nm, []).append(hit)
    levels: dict[float, dict[LineKey, float]] = {}
    for key, (wavelength, level) in (faint or {}).items():
        levels.setdefault(wavelength, {})[key] = level
        by_wavelength.setdefault(wavelength, [])
    out: LensHolds = {}
    for wavelength in sorted(by_wavelength):
        walk = _Walk(scene, library, cfg, wavelength)
        waiting: list[_Rays] = []
        for hit in by_wavelength[wavelength]:
            i = index_of.get(hit.surface_id)
            if i is not None:
                line = (hit.source_id, hit.spectral_index)
                waiting += walk.branches(hit, i, cfg.negligible_power_fraction * inputs.get(line, 0.0), line in open_lines)
            if sum(len(rays.d) for rays in waiting) >= BATCH_RAYS:
                walk.run(_joined(waiting))  # type: ignore[arg-type]
                waiting = []
            if walk.settled():
                break
        if waiting:
            walk.run(_joined(waiting))  # type: ignore[arg-type]
        field, reason = (None, "") if walk.settled() else enclosure(
            walk, by_wavelength[wavelength], inputs, open_lines, index_of, levels.get(wavelength, {}))
        found: dict[str, LensHold] = {}
        for owner, body in walk.bodies.items():
            total = [i for i in body if i in walk.held]
            at = total[0] if total else next((i for i in body if i in walk.again), None)
            surfaces = tuple(ids[i] for i in body)
            if at is None:
                hold = LensHold(owner, surfaces, wavelength, None, field_bound=field, uncertified=reason or None)
            elif total:
                n1, n2 = max(walk.index[at]), min(walk.index[at])  # type: ignore[type-var]
                hold = LensHold(owner, surfaces, wavelength, ids[at], _asin(walk.held[at]) * _DEGREES, _asin(n2 / n1) * _DEGREES)  # type: ignore[operator]
            else:
                hold = LensHold(owner, surfaces, wavelength, ids[at])
            found.update(dict.fromkeys(surfaces, hold))
        if found:
            out[wavelength] = found
    return out


__all__ = ["LensHold", "LensHolds", "held_light", "lens_bodies"]
