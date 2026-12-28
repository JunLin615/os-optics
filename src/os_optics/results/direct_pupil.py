"""Direct pupil samples of a centred refracting train, in either direction.

A quadrature node has its own point, direction and transmission. There is no reference ray to promote
when a stop blocks the centre. Use the Engine's lowered surfaces, intersections, Snell result and Jones
interfaces in vertex order. A bypass, a reflected branch or a missed face carries no *direct* light.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from ..config import NumericalConfig
from ..contracts.request import ValidationRequest
from ..math.exact_trig import incidence_deg
from ..math.vectors import dot, parallel_transport_basis, transverse_basis
from ..optics import apertures
from ..optics.materials.library import MaterialLibrary
from ..optics.polarization.interface import interface_amplitudes, interface_fresnel
from ..optics.polarization.jones import apply_interface, s_axis
from ..optics.surfaces.conic import bounded_root, sqrt_term
from ..optics.surfaces.freeform import radial_quadratic
from ..optics.surfaces.geometry import Hits, intersect, support_of
from ..optics.surfaces.interaction import RefractionResult, refract
from ..optics.surfaces.rim import RoundWalls
from ..optics.surfaces.sag import local_normals, sag, sag_bounds, sag_ds
from ..scene.lower import lower_scene
from ..scene.model import ApertureG, SolverStats, SurfaceG
from .imaging_trace import Array, _relative_irradiance
from .model import ResultsError
from .rays import OBSERVATION_PREFIX

Mask = NDArray[np.bool_]


class RadiometryError(ResultsError):
    """An invalid radiometry query or a scene outside the sequential model."""

    def __init__(self, message: str, *, code: str = "RADIOMETRY_INVALID") -> None:
        super().__init__(code, message)


def _scope(message: str) -> RadiometryError:
    return RadiometryError(message, code="RADIOMETRY_OUT_OF_SCOPE")


def _vertex(surface: SurfaceG) -> Array:
    if surface.geometry == "sphere":
        return surface.center + surface.radius * surface.cap_axis
    return surface.origin


@dataclass(frozen=True)
class Pupil:
    cfg: NumericalConfig
    library: MaterialLibrary
    image: SurfaceG
    axis: Array
    faces: tuple[SurfaceG, ...]
    media: tuple[str, ...]
    cos_limit: float
    hood: dict[str, float] | None
    _limits: tuple[tuple[float, float, float], ...] = field(init=False, repr=False, compare=False)
    _walls: RoundWalls | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Build both acceleration structures once from this trace's own surfaces.
        object.__setattr__(self, "_limits", self._profile_limits())
        object.__setattr__(self, "_walls", self._round_walls())

    @property
    def failures(self) -> int:
        failures = 0
        for face in self.faces:
            stats = face.freeform.stats if face.freeform is not None else face.sag_stats
            if stats is not None:
                failures += stats.non_converged_rays
        return failures

    def _profile_limits(self) -> tuple[tuple[float, float, float], ...]:
        """Axial extent of each profile and flange, and an upper bound on its absolute radial slope."""
        limits = []
        tol = self.cfg.aperture_edge_tol_mm
        for face in self.faces:
            support = support_of(face)
            r = (face.profile_edge or support).p1 + tol
            lo = hi = slope = 0.0
            if face.geometry == "sphere":
                height = bounded_root(face.radius**2 - r**2, face.radius**2)
                lo = height - face.radius
                slope = r / height if height else math.inf
            elif face.geometry == "sag":
                lo, hi = sag_bounds(face, r)
                # |c| r / S and every absolute polynomial slope term increase towards the edge.
                bound = replace(face, curvature=abs(face.curvature), coefficients=tuple(map(abs, face.coefficients)),
                                odd_coefficients=tuple(map(abs, face.odd_coefficients)), freeform=None)
                rr = np.array([r * r])
                slope = float(2 * r * (sag_ds(bound, rr, sqrt_term(bound, rr)[0])[0] + abs(radial_quadratic(face) or 0.0)))
            centre = float(dot(_vertex(face) - self.image.origin, self.axis))
            axial = float(dot(face.normal, self.axis))
            spread = tol + (support.p1 + tol) * float(np.linalg.norm(np.cross(face.normal, self.axis)))
            limits.append((centre + min(axial * lo, axial * hi) - spread,
                           centre + max(axial * lo, axial * hi) + spread, slope))
        return tuple(limits)

    def _round_walls(self) -> RoundWalls | None:
        # Walls can extend outside the owner's axial span. Test each finite cylinder independently.
        owners = [replace(s, walls=(w,)) for s in self.faces for w in s.walls]
        return RoundWalls(owners) if owners else None

    def unobstructed(self, p: Array, d: Array, live: Mask, source: SurfaceG, target: SurfaceG | None = None,
                     hit: Hits | None = None) -> Mask:
        """Keep a direct segment only if nothing else is reached before its end (or towards infinity)."""
        if not live.any():
            return live
        stop = hit.t if hit is not None else np.full(len(live), np.inf)
        if self._walls is not None:
            live &= (self._walls.times(p, d, self.cfg) >= stop).all(axis=0)
        start = dot(p - self.image.origin, self.axis)
        end = dot(hit.point - self.image.origin, self.axis) if hit is not None else -np.inf
        bottom, top = np.minimum(start, end), np.maximum(start, end)
        for face, (lo, hi, slope) in zip(self.faces, self._limits, strict=True):
            if face is target:
                continue  # intersect already selected the nearest contact on this face, including its rim
            if face is source:
                # A ray steeper than the whole graph cannot return to it, including its flat flange.
                if slope == 0:
                    continue
                possible = live
                if math.isfinite(slope):
                    transverse = np.hypot(dot(d, face.u_axis), dot(d, face.v_axis))
                    possible = live & (np.abs(dot(d, face.normal)) <= slope * transverse)
            else:
                possible = live & (bottom <= hi) & (top >= lo)
            rows = np.flatnonzero(possible)
            if rows.size:
                other = intersect(face, p[rows], d[rows], self.cfg)
                live[rows] &= other.t >= stop[rows]
        return live

    def visible(self, points: Array, inward: Array) -> Mask:
        """At the entrance, test the uniform object cone and the optional circular forestop."""
        cosine = dot(inward, self.axis)
        visible = cosine >= self.cos_limit
        front = self.faces[0]
        if self.hood is not None:
            from_hood = points - _vertex(front) + self.hood["setback_mm"] * self.axis
            distance = dot(from_hood, self.axis) / np.where(visible, cosine, 1.0)
            q = from_hood - distance[:, None] * inward
            stop = ApertureG("circle", self.hood["radius_mm"])
            visible &= (distance >= 0) & apertures.inside(stop, dot(q, front.u_axis), dot(q, front.v_axis),
                                                        self.cfg.aperture_edge_tol_mm)
        return self.unobstructed(points, -inward, visible, front)


def _centred_circle(aperture: ApertureG) -> bool:
    return aperture.shape == "circle" and not (aperture.offset_u or aperture.offset_v or aperture.holes)


def direct_pupil(request: ValidationRequest, observation_id: str, half_angle_deg: float,
                 hood: dict[str, float] | None) -> Pupil:
    """Resolve one rotationally symmetric route whose end media match."""
    cfg = request.configuration.numerical
    library = MaterialLibrary(request.project.materials, cfg)
    scene, _ = lower_scene(request.project, cfg, library)
    key = OBSERVATION_PREFIX + observation_id
    if key not in scene.surface_index:
        raise RadiometryError(f"no observation plane {observation_id!r} in the Engine request")
    image = scene.surfaces[scene.surface_index[key]]
    if scene.optic_axes or scene.gradients or scene.nonlinear:
        raise _scope("a direct pupil integral requires homogeneous, isotropic media")
    if any(s is not image and s.interaction.absorbing for s in scene.surfaces):
        raise _scope("another absorbing observation could intercept the direct path")
    faces = [s for s in scene.surfaces if s.interaction.kind != "observe"]
    if not faces or len(faces) > cfg.max_interactions_per_path:
        raise _scope("the train must have at least one surface and fit max_interactions_per_path")
    axis = image.normal
    if dot(image.origin - _vertex(faces[0]), axis) < 0:
        axis = -axis
    faces.sort(key=lambda s: float(dot(_vertex(s) - image.origin, axis)))
    media: list[str] = []
    for i, s in enumerate(faces):
        ap = s.aperture
        delta = _vertex(s) - image.origin
        after = _vertex(faces[i + 1]) if i + 1 < len(faces) else image.origin
        if (s.interaction.kind not in ("refract", "aperture_stop") or s.interaction.scatter is not None or s.interaction.diffractive is not None
                or s.cylindrical or s.facet is not None or radial_quadratic(s) is None or s.linear
                or not _centred_circle(ap) or (s.outline is not None and not _centred_circle(s.outline))
                or np.linalg.norm(delta - dot(delta, axis) * axis) > cfg.aperture_edge_tol_mm
                or np.linalg.norm(np.cross(s.normal, axis)) > cfg.unit_vector_tol
                or dot(after - _vertex(s), axis) <= cfg.ray_min_advance_mm):
            raise _scope(f"{s.surface_id}: expected ordered coaxial circular refractors (without a diffractive phase) and stops before the image")
        faces[i] = with_solver_stats(s)
        before_id, after_id = (s.medium_neg, s.medium_pos) if dot(s.normal, axis) > 0 else (s.medium_pos, s.medium_neg)
        if not media:
            media.append(before_id)
        if before_id != media[-1] or (s.interaction.kind == "aperture_stop" and before_id != after_id):
            raise _scope(f"{s.surface_id}: inconsistent sequence of propagation media")
        media.append(after_id)
    if media[0] != media[-1] or media[-1] != image.medium_pos:
        raise _scope("the object and image must be in the same ambient medium")
    return Pupil(cfg, library, image, axis, tuple(faces), tuple(media), math.cos(math.radians(half_angle_deg)), hood)


def with_solver_stats(face: SurfaceG) -> SurfaceG:
    """The face with its own fresh record of the intersections its solver leaves open."""

    if face.freeform is not None:
        return replace(face, freeform=replace(face.freeform, stats=SolverStats()))
    return replace(face, sag_stats=SolverStats()) if face.coefficients or face.odd_coefficients else face


@dataclass(frozen=True)
class PupilSamples:
    passed: Mask
    bulk: Array
    interfaces: Array
    unknown: Mask
    radius_mm: Array | None = None


class _Transmission:
    """Energy-normalized amplitudes for two incoherent, orthogonal unit inputs."""

    def __init__(self, directions: Array, cfg: NumericalConfig) -> None:
        count = len(directions)
        self.e1, self.e2 = transverse_basis(directions, cfg.zero_vector_tol)
        self.a = np.tile(np.array([1.0, 0.0], dtype=complex), (count, 1))
        self.b = np.tile(np.array([0.0, 1.0], dtype=complex), (count, 1))
        self.factor = np.ones(count)
        self.unknown = np.zeros(count, dtype=bool)

    def apply(self, rows: NDArray[np.intp], surface: SurfaceG, direction: Array, res: RefractionResult, n1: float,
              n2: float, wavelength_nm: float, reverse: bool, cfg: NumericalConfig) -> None:
        # Reciprocity transposes the Jones map. Its unpolarized mean power is unchanged.
        # Look up *forward* AOI on both traversals, including when the incident medium is glass.
        incident = -res.d_out if reverse else direction
        cosine = np.abs(dot(incident, res.n_oriented))
        aoi = incidence_deg(cosine, incident, res.n_oriented)
        self.unknown[rows] |= aoi >= cfg.grazing_fail_aoi_deg
        coating = surface.interaction.coating
        powers = phases = None
        if coating is not None:
            valid = coating.in_range(wavelength_nm, aoi)
            valid &= coating.in_declared_range(wavelength_nm, aoi, n2 if reverse else n1)
            self.unknown[rows] |= ~valid
            cc = coating.coefficients(wavelength_nm, aoi, location=surface.surface_id)
            if surface.interaction.phases is not None:
                phases, issue = surface.interaction.phases.at(wavelength_nm, location=surface.surface_id)
                if issue is not None:
                    self.unknown[rows] = True
            powers = cc.rs, cc.rp, cc.ts, cc.tp
        ts, tp, _, _ = interface_amplitudes(interface_fresnel(n1, n2, res), powers, phases)
        e1, e2 = self.e1[rows], self.e2[rows]
        s = s_axis(direction, res.n_oriented, e1, cfg.zero_vector_tol)
        self.a[rows], self.e1[rows], self.e2[rows] = apply_interface(self.a[rows], e1, e2, direction, s, ts, tp, res.d_out)
        self.b[rows], _, _ = apply_interface(self.b[rows], e1, e2, direction, s, ts, tp, res.d_out)

    def diffract(self, rows: NDArray[np.intp], before: Array, after: Array, efficiency: float | None, cfg: NumericalConfig) -> None:
        """A diffractive face turns the light of ``rows`` from ``before`` to ``after`` into an order of this efficiency."""
        self.e1[rows], self.e2[rows] = parallel_transport_basis(self.e1[rows], self.e2[rows], before, after, cfg.antiparallel_tol)
        if efficiency is None:
            self.unknown[rows] = True
        else:
            self.a[rows] *= math.sqrt(efficiency)
            self.b[rows] *= math.sqrt(efficiency)

    def power(self) -> Array:
        return self.factor * 0.5 * (_relative_irradiance(self.a, (1, 0)) + _relative_irradiance(self.b, (0, 1)))


class PupilLine:
    """One wavelength's material and surface data for repeated quadrature batches."""

    def __init__(self, pupil: Pupil, wavelength_nm: float) -> None:
        self.pupil, self.wavelength_nm = pupil, wavelength_nm
        self.indices: list[float] = []
        self.extinction: list[float] = []
        self.unknown_bulk: set[str] = set()
        for medium in pupil.media:
            law = pupil.library.evaluator(medium)
            n, issue = law.index(wavelength_nm)
            if n is None or issue is not None:
                raise RadiometryError(f"{medium}: no refractive index at {wavelength_nm:g} nm", code="MATERIAL_OUT_OF_RANGE")
            self.indices.append(n)
            if pupil.library.loss_unstated(medium) or not law.loss_established(wavelength_nm):
                self.unknown_bulk.add(medium)
            self.extinction.append(law.extinction_at(wavelength_nm))
        if self.extinction[0] != 0:
            raise _scope("uniform infinity illumination requires a non-attenuating ambient medium")

    def reverse(self, radius_mm: float, u: Array, v: Array, *, power: bool = False) -> PupilSamples:
        """Projected-solid-angle coordinates at a fixed image point. The unit circle itself has zero area."""
        image = self.pupil.image
        z = np.sqrt(np.maximum(0.0, 1.0 - u * u - v * v))
        directions = u[:, None] * image.u_axis + v[:, None] * image.v_axis - z[:, None] * self.pupil.axis
        points = np.broadcast_to(image.origin + radius_mm * image.v_axis, directions.shape)
        return self._sample(points, directions, z > 0, power=power)

    def forward(self, q: Array) -> tuple[PupilSamples, Array]:
        """Launch on the front face, sampled uniformly in r², azimuth and sin²(object angle)."""
        front = self.pupil.faces[0]
        r = front.aperture.p1 * np.sqrt(q[:, 0])
        phi = 2.0 * math.pi * q[:, 1]
        z = np.sqrt(1.0 - q[:, 2])
        d = np.sqrt(q[:, 2])[:, None] * (np.cos(phi)[:, None] * front.u_axis + np.sin(phi)[:, None] * front.v_axis)
        d += z[:, None] * self.pupil.axis
        p = _vertex(front) + r[:, None] * front.u_axis
        if front.geometry == "sphere":
            depth = np.sqrt(front.radius**2 - r * r)
            p += (depth - front.radius)[:, None] * front.cap_axis
            normals = (p - front.center) / front.radius
        elif front.geometry == "sag":
            p += sag(front, r * r)[0][:, None] * front.normal
            normals = local_normals(front, r, np.zeros_like(r))
        else:
            normals = np.broadcast_to(front.normal, p.shape)
        # From the transverse projection to the true incident projected area on a curved surface.
        jacobian = dot(d, normals) / (z * dot(normals, self.pupil.axis))
        live = (jacobian > 0) & apertures.inside(front.aperture, r, np.zeros_like(r), self.pupil.cfg.aperture_edge_tol_mm)
        live &= self.pupil.visible(p, d)
        return self._sample(p, d, live, power=True, front_normals=normals), jacobian

    def _sample(self, points: Array, directions: Array, live: Mask, *, power: bool,
                front_normals: Array | None = None) -> PupilSamples:
        pupil = self.pupil
        reverse = front_normals is None
        step = -1 if reverse else 1
        rows = np.flatnonzero(live)
        p, d = points[rows], directions[rows]
        transmission = _Transmission(directions, pupil.cfg) if power else None
        depth = np.zeros(len(live))
        previous = pupil.image
        for i in range(len(pupil.faces))[::step]:
            if not rows.size:
                break
            face = pupil.faces[i]
            src, dst = (i + 1, i) if reverse else (i, i + 1)
            if i == 0 and front_normals is not None:
                normal = front_normals[rows]
            else:
                hit: Hits = intersect(face, p, d, pupil.cfg)
                keep = pupil.unobstructed(p, d, np.isfinite(hit.t) & hit.inside, previous, face, hit)
                rows, p, d, normal = rows[keep], hit.point[keep], d[keep], hit.normal[keep]
                if power and self.extinction[src]:
                    depth[rows] += self.extinction[src] * hit.t[keep]
            if not rows.size:
                break
            previous = face
            if face.interaction.kind == "aperture_stop":
                if transmission is not None:
                    transmission.factor[rows] *= face.interaction.transmittance
                continue
            n1, n2 = self.indices[src], self.indices[dst]
            res = refract(d, normal, n1, n2, pupil.cfg.zero_vector_tol)
            if transmission is not None:
                transmission.apply(rows, face, d, res, n1, n2, self.wavelength_nm, reverse, pupil.cfg)
            keep = ((dot(d, normal) * dot(face.normal, pupil.axis) * step > 0) & ~res.tir
                    & (dot(res.d_out, pupil.axis) * step > 0))
            rows, p, d = rows[keep], p[keep], res.d_out[keep]
        radius = None
        if reverse:
            rows = rows[pupil.visible(p, -d)]
        else:
            radius = np.full(len(live), np.inf)
            hit = intersect(pupil.image, p, d, pupil.cfg)
            keep = pupil.unobstructed(p, d, np.isfinite(hit.t), previous, pupil.image, hit)
            rows = rows[keep]
            radius[rows] = np.hypot(hit.u[keep], hit.v[keep])
        passed = np.zeros(len(live), dtype=bool)
        passed[rows] = True
        if transmission is None:
            return PupilSamples(passed, depth, depth, np.zeros_like(passed))
        return PupilSamples(passed, np.exp(-depth), transmission.power(), transmission.unknown, radius)
