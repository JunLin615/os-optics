"""An independent numerical reference for sensor-plane imaging by a tilted and decentred refracting train.

Pure numpy: nothing here comes from ``os_optics``. The input is a ValidationRequest written as a plain dict plus two
tables, ``index[medium][wavelength_nm]`` and ``extinction[medium]`` (power absorption per mm), so no dispersion formula is
shared with the code under test. Lengths are mm, wavelengths nm, frequencies cycles/mm, directions unit vectors in the
global frame.

Ray model. Surfaces (plane, sphere, conic with even terms, circular apertures with an optional central obstruction) are
met in the order of their vertices along the sensor normal. A ray is lost where it lands outside a clear aperture, inside
an obstruction, or suffers total internal reflection. There are no walls, mounts, coatings, scatter or ghosts. Each
interface transmits by the Fresnel s / p coefficients. A 3-D field vector follows the ray for each of two orthogonal
incident polarizations, which add incoherently (unpolarized light), and the media absorb by Beer-Lambert.

Sensor frame. ``u`` and ``v`` are the observation plane's local x and y, its normal the local z. ``X, Y`` are positions along
them, ``(p, q)`` the direction cosines of a ray along them times the index in front of the sensor.

Sign convention. Fields vary as ``exp[i (k.r - w t)]`` and the transfer function is
``H(f) = integral I(r) exp(-2 pi i f.r) dr / integral I(r) dr`` with ``r`` measured from one stated sensor point, so an image
displaced by ``+a`` has the phase ``-2 pi f.a``. ``direction(theta, azimuth)`` is the propagation direction, whose transverse
part points along the azimuth: a lens of positive focal length images it at ``+f tan(theta)`` along the same azimuth.

Pupil domains are integrated in polar coordinates out to a rim found by bisection at each azimuth. Where the element that
limits the rim changes, the rim has a corner, so the azimuths are split there and each smooth part has its own Gauss-Legendre
rule. A central obstruction enters by inclusion and exclusion: the rays trace smoothly through the obstructed disc, and
its integral is subtracted.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

WAVELENGTHS_NM = (486.13, 587.56, 656.27)
WEIGHTS = (0.25, 0.5, 0.25)
NM = 1e-6  # mm per nm
OUTSIDE = 1.0  # any positive margin blocks


# ------------------------------------------------------------------------------------------------ the request


def rotation(quaternion_wxyz) -> np.ndarray:
    """The active rotation matrix of a Hamilton quaternion (any length)."""

    w, x, y, z = np.asarray(quaternion_wxyz, float) / np.linalg.norm(quaternion_wxyz)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@dataclass(frozen=True)
class Surface:
    """One surface in the global frame: ``axes`` has the local x, y, z axes as rows, z being the sag axis."""

    name: str
    origin: np.ndarray
    axes: np.ndarray
    curvature: float
    conic: float
    even: tuple[float, ...]  # A4, A6, ...
    radius: float | None  # clear aperture
    offset: tuple[float, float]
    obstruction: float
    behind: str  # medium on the -z side
    ahead: str  # medium on the +z side
    refracts: bool

    def sag(self, r2):
        """The height and its derivative by ``r^2``."""

        root = np.sqrt(1.0 - (1.0 + self.conic) * self.curvature**2 * r2)
        height = self.curvature * r2 / (1.0 + root)
        slope = self.curvature / (2.0 * root)
        for order, coefficient in enumerate(self.even, start=2):
            height = height + coefficient * r2**order
            slope = slope + order * coefficient * r2 ** (order - 1)
        return height, slope


def _surfaces(request: dict) -> list[Surface]:
    out = []
    for component in request["project"]["components"]:
        pose = component.get("pose", {})
        turn = rotation(pose.get("quaternion_wxyz", (1.0, 0.0, 0.0, 0.0)))
        shift = np.asarray(pose.get("position_mm", (0.0, 0.0, 0.0)), float)
        for s in component.get("surfaces", ()):
            kind = s["interaction"]["kind"]
            changed = s["interaction"].get("coating") or s["interaction"].get("transmittance", 1.0) != 1.0
            if kind not in ("refract", "aperture_stop") or changed:
                raise ValueError(f"surface {s['surface_id']}: only uncoated refraction and a clear stop are modelled")
            aperture = s.get("aperture")
            curvature, conic, even = 0.0, 0.0, ()
            if s["geometry"] == "sphere":
                axis = np.asarray(s["cap_axis"], float) / np.linalg.norm(s["cap_axis"])
                origin = np.asarray(s["center_mm"], float) + s["radius_mm"] * axis
                curvature = -1.0 / s["radius_mm"]  # the centre lies on the negative side of the outward axis
                aperture, x = {"shape": "circle", "radius_mm": s["aperture_radius_mm"]}, None
            else:
                axis = np.asarray(s["normal"], float) / np.linalg.norm(s["normal"])
                origin = np.asarray(s["origin_mm"], float)
                x = s.get("u_axis", s.get("aperture_u_axis"))
                if s["geometry"] == "sag":
                    curvature, conic, even = s["curvature_per_mm"], s.get("conic", 0.0), tuple(s.get("aspheric_coefficients", ()))
            if s.get("cylindrical") or s.get("sag_shape") or s.get("linear_sag_coefficient") or s.get("holes"):
                raise ValueError(f"surface {s['surface_id']}: only a rotationally symmetric even sag is modelled")
            if aperture is not None and aperture.get("shape", "circle") != "circle":
                raise ValueError(f"surface {s['surface_id']}: only circular apertures are modelled")
            aperture = aperture or {}
            offset = tuple(aperture.get("center_offset_mm", (0.0, 0.0)))
            if x is None:
                if offset != (0.0, 0.0):
                    raise ValueError(f"surface {s['surface_id']}: a decentred aperture needs a stated u axis")
                x = np.eye(3)[int(np.argmin(np.abs(axis)))]
            x = np.asarray(x, float) - np.dot(x, axis) * axis
            x = x / np.linalg.norm(x)
            axes = np.array([x, np.cross(axis, x), axis]) @ turn.T
            out.append(Surface(s["surface_id"], turn @ origin + shift, axes, curvature, conic, even, aperture.get("radius_mm"), offset,
                               aperture.get("obstruction_radius_mm", 0.0), s.get("medium_negative", "air"), s.get("medium_positive", "air"),
                               kind == "refract"))
    return out


def direction(theta_deg: float, azimuth_deg: float = 0.0) -> np.ndarray:
    """The propagation direction at ``theta`` from +z whose transverse part points along ``azimuth`` (from x toward y)."""

    theta, azimuth = math.radians(theta_deg), math.radians(azimuth_deg)
    return np.array([math.sin(theta) * math.cos(azimuth), math.sin(theta) * math.sin(azimuth), math.cos(theta)])


# ------------------------------------------------------------------------------------------------ star-shaped domains


def _gauss(n: int):
    """Gauss-Legendre nodes and weights on [0, 1]."""

    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1.0) / 2.0, w / 2.0


class Star:
    """The part of a plane where every column of ``margins(points)`` is <= 0, seen from an interior point ``centre``."""

    def __init__(self, margins, centre, scale: float, scan: int = 40):
        self.margins, self.centre, self.scan = margins, np.asarray(centre, float), scan
        if self._worst(self.centre[None])[0][0] > 0.0:
            raise ValueError("the centre of the domain is blocked")
        self.reach = scale
        probe = np.arange(16) * math.pi / 8
        for _ in range(60):
            if np.all(self._worst(self._at(probe, np.full(16, self.reach)))[0] > 0.0):
                break
            self.reach *= 1.3
        else:
            raise ValueError("the domain is unbounded")
        self.reach *= 1.3

    def _worst(self, points):
        m = self.margins(points)
        m = np.where(np.isfinite(m), m, OUTSIDE)
        return m.max(axis=1), m.argmax(axis=1)

    def _at(self, phi, rho):
        return self.centre + (rho[..., None] * np.stack([np.cos(phi), np.sin(phi)], axis=-1)).reshape(-1, 2)

    def rim(self, phi):
        """The distance to the rim at each azimuth and the column that limits it."""

        phi = np.asarray(phi, float)
        rows = np.arange(len(phi))
        steps = np.linspace(0.0, self.reach, self.scan + 1)
        grid = self._worst(self._at(phi[:, None], np.broadcast_to(steps, (len(phi), len(steps)))))[0].reshape(len(phi), -1)
        blocked = grid > 0.0
        if not blocked.any(axis=1).all():
            raise ValueError("the rim was not bracketed")
        if np.any(np.diff(blocked.astype(int), axis=1) < 0):
            raise ValueError("the domain is not star-shaped about its centre")
        first = blocked.argmax(axis=1)
        low, high = steps[first - 1], steps[first]
        f_low, f_high = grid[rows, first - 1], grid[rows, first]
        for turn in range(200):
            # a bracketed secant (Illinois), with a bisection every third time for a margin that jumps
            x = 0.5 * (low + high) if turn % 3 == 2 else high - f_high * (high - low) / (f_high - f_low)
            f, label = self._worst(self._at(phi, x))
            if np.all((np.abs(f) < 1e-14) | (high - low < 1e-15 * self.reach)):
                break
            out = f > 0.0
            low, f_low, high, f_high = (np.where(out, low, x), np.where(out, 0.5 * f_low, f), np.where(out, x, high),
                                        np.where(out, f, 0.5 * f_high))
        return x, label

    def corners(self, count: int = 144) -> np.ndarray:
        """Azimuths where the limiting column changes."""

        phi = np.arange(count + 1) * 2.0 * math.pi / count + 0.0123
        label = self.rim(phi)[1]
        change = np.flatnonzero(label[1:] != label[:-1])
        found = []
        a, left, end, right = phi[change], label[change], phi[change + 1], label[change + 1]
        while len(a):
            start, b, last = a, end, right
            for _ in range(30):
                middle = 0.5 * (start + b)
                seen = self.rim(middle)[1]
                same = seen == left
                start, b, last = np.where(same, middle, start), np.where(same, b, middle), np.where(same, last, seen)
            found.extend(0.5 * (start + b))
            more = (last != right) & (end - b > 1e-8)  # a third element limits a short arc in between
            a, left, end, right = b[more], last[more], end[more], right[more]
        return np.sort(found)

    def nodes(self, radial: int, azimuthal: int):
        """Points and area weights."""

        corners = self.corners()
        if len(corners):
            phi, weight = [], []
            for a, b in zip(corners, [*corners[1:], corners[0] + 2.0 * math.pi]):
                if b - a < 1e-9:
                    continue
                x, w = _gauss(max(14, math.ceil(1.3 * azimuthal * (b - a) / (2.0 * math.pi)) + 6))
                phi.append(a + (b - a) * x)
                weight.append((b - a) * w)
            phi, weight = np.concatenate(phi), np.concatenate(weight)
        else:
            phi = np.arange(azimuthal) * 2.0 * math.pi / azimuthal
            weight = np.full(azimuthal, 2.0 * math.pi / azimuthal)
        rho = self.rim(phi)[0]
        x, w = _gauss(radial)
        points = self._at(phi[:, None], rho[:, None] * x)
        return points, (weight[:, None] * rho[:, None] ** 2 * w * x).ravel()


def _deepest(margins, centre, half: float, count: int = 31):
    """The point of a square where the worst margin is lowest (None when the domain is empty there)."""

    best = np.asarray(centre, float)
    for _ in range(5):
        axis = np.linspace(-half, half, count)
        points = best + np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
        m = margins(points)
        worst = np.where(np.isfinite(m), m, OUTSIDE).max(axis=1)
        k = int(worst.argmin())
        best, half = points[k], half * 4.0 / count
    return best if worst[k] < 0.0 else None


def domain_nodes(outer, holes, centre, scale: float, radial: int, azimuthal: int, *, search: bool = False):
    """Signed quadrature nodes of the domain where every ``outer`` margin is <= 0 and every ``holes`` margin is > 0.

    ``prod (1 - C_k)`` over the holes expands into signed integrals over intersections, each of them star-shaped."""

    count = holes(np.asarray(centre, float)[None]).shape[1]
    points, weights = [], []
    for size in range(count + 1):
        for chosen in itertools.combinations(range(count), size):
            def margins(x, chosen=chosen):
                return np.concatenate([outer(x), holes(x)[:, list(chosen)]], axis=1) if chosen else outer(x)

            start = _deepest(margins, centre, 1.5 * scale) if chosen or search else centre
            if start is None:
                continue
            p, w = Star(margins, start, scale).nodes(radial, azimuthal)
            points.append(p)
            weights.append((-1) ** size * w)
    if not points:
        return np.zeros((0, 2)), np.zeros(0)
    return np.concatenate(points), np.concatenate(weights)


# ------------------------------------------------------------------------------------------------ the system


@dataclass
class Trace:
    """Where rays end: position (X, Y) and optical direction cosines (p, q) at the end plane, optical path, transmitted
    power for unpolarized light, field vectors (2 polarizations x 3 sensor-frame components) and the aperture margins."""

    xy: np.ndarray
    pq: np.ndarray
    path: np.ndarray
    power: np.ndarray | None
    field: np.ndarray | None
    outer: np.ndarray
    holes: np.ndarray
    stop: np.ndarray


class Oracle:
    """Sequential tracing and sensor-plane imaging of one request. ``fields`` below are global propagation directions."""

    def __init__(self, request: dict, index: dict, extinction: dict | None = None, *, observation_id: str | None = None,
                 sensor_shift_mm: float = 0.0):
        planes = request["project"]["observations"]
        plane = next(o for o in planes if observation_id in (None, o["observation_id"]))
        pose = plane.get("pose", {})
        self.sensor_axes = rotation(pose.get("quaternion_wxyz", (1.0, 0.0, 0.0, 0.0))).T
        self.sensor = np.asarray(pose.get("position_mm", (0.0, 0.0, 0.0)), float) + sensor_shift_mm * self.sensor_axes[2]
        self.surfaces = sorted(_surfaces(request), key=lambda s: float((s.origin - self.sensor) @ self.sensor_axes[2]))
        self.index, self.extinction = index, extinction or {}
        stops = [k for k, s in enumerate(self.surfaces) if not s.refracts]
        if len(stops) != 1:
            raise ValueError("the train needs exactly one aperture stop")
        self.stop = stops[0]
        self.media = [self._sides(s)[0] for s in self.surfaces] + [self._sides(self.surfaces[-1])[1]]
        for one, two in zip(self.surfaces, self.surfaces[1:]):
            if self._sides(one)[1] != self._sides(two)[0]:
                raise ValueError(f"surface {two.name} starts in {self._sides(two)[0]}, but the light is in {self._sides(one)[1]}")
        if self.extinction.get(self.media[0], 0.0):
            raise ValueError("the light arrives from infinity: its medium cannot absorb")
        self._arguments = (request, index, extinction)
        self._options = {"observation_id": observation_id, "sensor_shift_mm": sensor_shift_mm}
        self._pupils: dict = {}

    def shifted(self, shift_mm: float) -> Oracle:
        """The same train with the sensor moved along its normal; everything is traced again."""

        options = dict(self._options, sensor_shift_mm=self._options["sensor_shift_mm"] + shift_mm)
        return Oracle(*self._arguments, **options)

    def _sides(self, s: Surface):
        """The media before and after a surface for light travelling along the sensor normal."""

        return (s.behind, s.ahead) if s.axes[2] @ self.sensor_axes[2] > 0.0 else (s.ahead, s.behind)

    def n(self, medium: str, wavelength: float) -> float:
        return float(self.index[medium][wavelength])

    # -------------------------------------------------------------------------------------------- rays

    def trace(self, start, heading, wavelength: float, *, reverse: bool = False, field=None) -> Trace:
        """Trace rays through the train to the sensor plane, or from it back into object space (``reverse``).

        ``field``: (n, 2, 3) global field vectors of the two incident polarizations. Vectors are scaled so that their squared
        length is the power of the ray tube. The margins are ``(r / a)^2 - 1`` for a clear aperture and for an obstruction,
        measured whether or not the ray was already lost, plus one column that is positive for a ray with no path."""

        position, d = np.array(start, float), np.array(heading, float)
        count = len(position)
        path, depth = np.zeros(count), np.zeros(count)
        alive = np.ones(count, bool)
        outer, holes, stop = [], [], np.full((count, 2), np.nan)
        order = range(len(self.surfaces))
        with np.errstate(all="ignore"):
            for k in reversed(order) if reverse else order:
                s = self.surfaces[k]
                before, after = self._sides(s)[::-1] if reverse else self._sides(s)
                n1, n2 = self.n(before, wavelength), self.n(after, wavelength)
                p, q = (position - s.origin) @ s.axes.T, d @ s.axes.T
                t = -p[:, 2] / q[:, 2]
                for _ in range(40):
                    x, y, z = (p + t[:, None] * q).T
                    height, slope = s.sag(x * x + y * y)
                    step = (z - height) / (q[:, 2] - 2.0 * slope * (x * q[:, 0] + y * q[:, 1]))
                    t = t - step
                    if not np.any(np.abs(step) > 1e-13):
                        break
                x, y, z = (p + t[:, None] * q).T
                height, slope = s.sag(x * x + y * y)
                alive &= (np.abs(z - height) < 1e-10) & (t > -1e-9)
                position = position + t[:, None] * d
                path += n1 * t
                depth += self.extinction.get(before, 0.0) * t
                r2 = (x - s.offset[0]) ** 2 + (y - s.offset[1]) ** 2
                if s.radius is not None:
                    outer.append(r2 / s.radius**2 - 1.0)
                if s.obstruction > 0.0:
                    holes.append(r2 / s.obstruction**2 - 1.0)
                if k == self.stop:
                    stop = np.stack([x - s.offset[0], y - s.offset[1]], axis=1)
                if not s.refracts:
                    continue
                normal = np.stack([-2.0 * slope * x, -2.0 * slope * y, np.ones(count)], axis=1) @ s.axes
                normal /= np.linalg.norm(normal, axis=1)[:, None]
                normal *= np.sign(np.einsum("ij,ij->i", normal, d))[:, None]
                c1 = np.einsum("ij,ij->i", normal, d)
                c2 = np.sqrt(1.0 - (n1 / n2) ** 2 * (1.0 - c1 * c1))
                alive &= np.isfinite(c2)
                onward = (n1 / n2) * d + (c2 - (n1 / n2) * c1)[:, None] * normal
                onward /= np.linalg.norm(onward, axis=1)[:, None]
                if field is not None:
                    across = np.cross(d, normal)
                    size = np.linalg.norm(across, axis=1)
                    other = np.cross(d, np.eye(3)[np.abs(d).argmin(axis=1)])  # any transverse axis serves at normal incidence
                    across = np.where((size > 1e-9)[:, None], across, other)
                    across /= np.linalg.norm(across, axis=1)[:, None]
                    scale = np.sqrt(n2 * c2 / (n1 * c1))
                    ts = 2.0 * n1 * c1 / (n1 * c1 + n2 * c2) * scale
                    tp = 2.0 * n1 * c1 / (n2 * c1 + n1 * c2) * scale
                    along_in, along_out = np.cross(d, across), np.cross(onward, across)
                    es = np.einsum("nij,nj->ni", field, across) * ts[:, None]
                    ep = np.einsum("nij,nj->ni", field, along_in) * tp[:, None]
                    field = es[:, :, None] * across[:, None, :] + ep[:, :, None] * along_out[:, None, :]
                d = onward
            medium = self.media[0 if reverse else -1]
            if not reverse:
                t = ((self.sensor - position) @ self.sensor_axes[2]) / (d @ self.sensor_axes[2])
                position = position + t[:, None] * d
                path += self.n(medium, wavelength) * t
                depth += self.extinction.get(medium, 0.0) * t
        outer.append(np.where(alive, -OUTSIDE, OUTSIDE))
        power = None
        if field is not None:
            field = field * np.exp(-0.5 * depth)[:, None, None]
            power = 0.5 * np.einsum("nij,nij->n", field, field)
            field = field @ self.sensor_axes.T
        return Trace((position - self.sensor) @ self.sensor_axes[:2].T, self.n(medium, wavelength) * (d @ self.sensor_axes[:2].T), path,
                     power, field, np.stack(outer, axis=1), np.stack(holes, axis=1) if holes else np.zeros((count, 0)), stop)

    def _launch(self, heading):
        """The launch plane of a field, perpendicular to its direction, upstream of the first vertex, and its two axes."""

        d = np.asarray(heading, float) / np.linalg.norm(heading)
        first = self.sensor_axes[0] - (self.sensor_axes[0] @ d) * d
        first /= np.linalg.norm(first)
        return d, np.array([first, np.cross(d, first)]), self.surfaces[0].origin - 20.0 * d

    def _from_launch(self, heading, points, wavelength, polarized=False) -> Trace:
        d, axes, origin = self._launch(heading)
        points = np.asarray(points, float)
        field = np.broadcast_to(axes, (len(points), 2, 3)) if polarized else None
        return self.trace(origin + points @ axes, np.broadcast_to(d, (len(points), 3)), wavelength, field=field)

    def _aim(self, shoot, guess, step: float):
        """The two-dimensional launch parameter whose ray meets the centre of the stop (Newton)."""

        x = np.asarray(guess, float)
        for _ in range(30):
            offsets = step * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
            hit = shoot(x + offsets)
            if not np.isfinite(hit).all():
                raise ValueError("no ray through the centre of the stop was found")
            jacobian = np.stack([hit[1] - hit[2], hit[3] - hit[4]], axis=1) / (2.0 * step)
            move = np.linalg.solve(jacobian, -hit[0])
            x = x + move
            if np.abs(move).max() < 1e-13 * max(1.0, np.abs(x).max()):
                break
        return x

    def chief_launch(self, heading, wavelength: float) -> np.ndarray:
        return self._aim(lambda x: self._from_launch(heading, x, wavelength).stop, (0.0, 0.0), 1e-4)

    def chief_ray(self, heading, wavelength: float) -> tuple[float, float]:
        """(a) The sensor point (u, v) of the ray through the centre of the stop."""

        ray = self._from_launch(heading, self.chief_launch(heading, wavelength)[None], wavelength)
        return float(ray.xy[0, 0]), float(ray.xy[0, 1])

    def power_matrix(self, wavelength: float, step: float = 1e-3) -> np.ndarray:
        """(b) ``-d(p, q) / d(launch height)`` about the chief ray of the field along the sensor normal, 1/mm."""

        axis = self.sensor_axes[2]
        centre = self.chief_launch(axis, wavelength)
        columns = []
        for unit in np.eye(2):
            pq = self._from_launch(axis, centre + step * np.array([[1], [-1], [2], [-2]]) * unit, wavelength).pq
            columns.append(-(8.0 * (pq[0] - pq[1]) - (pq[2] - pq[3])) / (12.0 * step))
        return np.stack(columns, axis=1)

    def efl(self, wavelength: float) -> float:
        """(b) Focal length: ``1 / sqrt(det)`` of the power matrix (the geometric mean of its two principal powers), times the
        object-space index, so that a distant field lies at ``f tan(theta)`` in the paraxial image."""

        matrix = self.power_matrix(wavelength)
        return float(math.copysign(1.0, np.trace(matrix)) * self.n(self.media[0], wavelength) / math.sqrt(np.linalg.det(matrix)))

    # -------------------------------------------------------------------------------------------- illumination

    def point_irradiance(self, sensor_point, wavelength: float, *, radial: int = 24, azimuthal: int = 96) -> float:
        """(c) Irradiance at a sensor point per unit radiance: ``integral of T cos(theta) dOmega`` in front of the sensor.

        Rays start on the sensor and run backwards; ``T`` is the unpolarized transmittance, the same in both directions. The
        radiance is the one in front of the sensor (``(n' / n)^2`` times the scene's when the outer media differ)."""

        point = np.asarray(sensor_point, float) @ self.sensor_axes[:2] + self.sensor

        def shoot(cosines, polarized=False):
            cosines = np.asarray(cosines, float)
            with np.errstate(all="ignore"):
                w = np.sqrt(1.0 - np.sum(cosines**2, axis=1))
            d = -(cosines @ self.sensor_axes[:2] + w[:, None] * self.sensor_axes[2])
            field = None
            if polarized:
                a = self.sensor_axes[0] - (d @ self.sensor_axes[0])[:, None] * d
                a /= np.linalg.norm(a, axis=1)[:, None]
                field = np.stack([a, np.cross(d, a)], axis=1)
            return self.trace(np.broadcast_to(point, d.shape), d, wavelength, reverse=True, field=field)

        line = self.sensor_axes @ (point - self.surfaces[self.stop].origin)
        centre = self._aim(lambda x: shoot(x).stop, line[:2] / np.linalg.norm(line), 1e-6)
        points, weights = domain_nodes(lambda x: shoot(x).outer, lambda x: shoot(x).holes, centre, 0.02, radial, azimuthal)
        return float(weights @ shoot(points, polarized=True).power)

    # -------------------------------------------------------------------------------------------- transfer functions

    def pupil(self, heading, wavelength: float, radial: int, azimuthal: int) -> dict:
        """Signed launch-plane nodes of the light that passes, with everything the image needs at each ray."""

        key = (tuple(np.asarray(heading, float)), wavelength, radial, azimuthal)
        if key in self._pupils:
            return self._pupils[key]
        chief = self.chief_launch(heading, wavelength)
        scale = 0.5 * (self.surfaces[self.stop].radius or 1.0)
        points, weights = domain_nodes(lambda x: self._from_launch(heading, x, wavelength).outer,
                                       lambda x: self._from_launch(heading, x, wavelength).holes, chief, scale, radial, azimuthal)
        out = dict(self._rays(heading, wavelength, points), weights=weights, points=points, chief=chief)
        out["flux"] = float(weights @ out["power"])
        out["centroid"] = (weights * out["power"]) @ out["xy"] / out["flux"]
        self._pupils = {key: out}  # one pupil: the two routes and several windows share it
        return out

    def _rays(self, heading, wavelength, points) -> dict:
        """Trace launch points with polarization; the Jacobian ``d(p, q) / d(launch)`` is a fourth-order difference."""

        ray = self._from_launch(heading, points, wavelength, polarized=True)
        h = 1e-3
        columns = []
        for unit in np.eye(2):
            pq = [self._from_launch(heading, points + k * h * unit, wavelength).pq for k in (1, -1, 2, -2)]
            columns.append((8.0 * (pq[0] - pq[1]) - (pq[2] - pq[3])) / (12.0 * h))
        jacobian = np.abs(columns[0][:, 0] * columns[1][:, 1] - columns[0][:, 1] * columns[1][:, 0])
        return {"xy": ray.xy, "pq": ray.pq, "path": ray.path, "power": ray.power, "field": ray.field, "jacobian": jacobian,
                "outer": ray.outer, "holes": ray.holes}

    def flux(self, heading, wavelength: float) -> float:
        """Transmitted flux per unit incident irradiance (mm^2 of the wavefront before the train)."""

        return self.pupil(heading, wavelength, 24, 96)["flux"]

    def line_otf_image(self, heading, wavelength: float, frequencies, reference, *, half_width_mm: float = 0.12) -> dict:
        """Route 1. The sensor field is the direct sum of the traced rays as plane waves (Debye), without a grid in the pupil.

        A ray carries ``A = E sqrt(d launch / d(p, q))`` and the phase ``k (path - p X - q Y)`` at its own sensor point, so
        ``E(X, Y) = integral A exp(i phase) exp[i k (p X + q Y)] dp dq``. ``|E|^2`` summed over both polarizations is multiplied
        by a flat window with infinitely smooth edges and Fourier transformed at the asked frequencies. The divisor is the
        flux of the rays: the window's loss at zero frequency is reported (``captured``), never normalized away. The window
        smooths ``H`` over a few ``1 / half_width``, so frequencies much nearer to zero than that need a larger one."""

        frequencies = np.atleast_2d(np.asarray(frequencies, float))
        lam = wavelength * NM
        probe = self.pupil(heading, wavelength, 24, 96)
        span = probe["pq"].max(axis=0) - probe["pq"].min(axis=0)
        # the phase k p X at the window's edge sets the number of nodes; both rules leave a margin over the Nyquist count
        reach = math.pi * float(np.hypot(*span)) * half_width_mm / lam
        pupil = self.pupil(heading, wavelength, math.ceil(0.3 * reach) + 24, math.ceil(1.5 * reach) + 64)
        centre = pupil["centroid"]
        local = pupil["xy"] - centre
        k = 2.0 * math.pi / lam
        path = pupil["path"] - pupil["path"].mean()
        phase = k * (path - np.sum(pupil["pq"] * local, axis=1))
        amplitude = (pupil["field"] * (np.sqrt(0.5 * pupil["jacobian"]) * pupil["weights"] * np.exp(1j * phase))[:, None, None] / lam)
        amplitude = amplitude.reshape(len(phase), 6).T
        grids = []
        for axis in range(2):
            # |E|^2 has frequencies up to span / lambda: this pitch leaves the asked ones free of aliases
            pitch = 1.0 / (1.1 * (span[axis] * 1.02 / lam + np.abs(frequencies[:, axis]).max()))
            half = math.ceil(half_width_mm / pitch)
            grids.append(np.arange(-half, half + 1) * pitch)
        weights = [_window(g / half_width_mm) * (g[1] - g[0]) for g in grids]
        fields = np.zeros((6, len(grids[0]), len(grids[1])), complex)
        for part in np.array_split(np.arange(len(phase)), max(1, len(phase) // 20000)):
            waves = [np.exp(1j * k * np.outer(g, pupil["pq"][part, axis])) for axis, g in enumerate(grids)]
            for component in range(6):
                fields[component] += (waves[0] * amplitude[component, part]) @ waves[1].T
        intensity = np.sum(np.abs(fields) ** 2, axis=0)
        kernels = [np.exp(-2j * math.pi * np.outer(frequencies[:, axis], grids[axis])) * weights[axis] for axis in range(2)]
        transfer = np.einsum("fi,ij,fj->f", kernels[0], intensity, kernels[1], optimize=True) / pupil["flux"]
        shift = centre - np.asarray(reference, float)
        return {"flux": pupil["flux"], "transfer": transfer * np.exp(-2j * math.pi * frequencies @ shift), "centroid": centre,
                "captured": float(weights[0] @ intensity @ weights[1] / pupil["flux"]), "rays": len(phase)}

    def line_otf_pupil(self, heading, wavelength: float, frequencies, reference, *, degree: int = 24, radial: int = 40,
                       azimuthal: int = 128) -> dict:
        """Route 2. ``H(f) = integral A(c + s/2).A*(c - s/2) dc / integral |A|^2`` over direction cosines, ``s = lambda f``.

        The traced field, phase and aperture margins are fitted as polynomials of (p, q) over the pupil widened by 3 %. The
        overlap of the two displaced pupils has its own polar rule, conforming to its rim and split at its corners.
        ``fit_error`` is the largest phase error (rad) of the fit at rays that were not fitted."""

        frequencies = np.atleast_2d(np.asarray(frequencies, float))
        lam = wavelength * NM
        k = 2.0 * math.pi / lam
        chief = self.chief_launch(heading, wavelength)
        star = Star(lambda x: self._from_launch(heading, x, wavelength).outer, chief, 0.5 * (self.surfaces[self.stop].radius or 1.0))
        widen = 1.03
        count = 6 * degree
        phi = np.arange(count) * 2.0 * math.pi / count
        rho = widen * star.rim(phi)[0]
        radii = np.sin(0.5 * math.pi * (np.arange(2 * degree) + 0.5) / (2 * degree))
        rays = self._rays(heading, wavelength, star._at(phi[:, None], rho[:, None] * radii))
        middle = self._from_launch(heading, chief[None], wavelength)
        middle_path = middle.path[0]

        def quantities(r):
            local = r["xy"] - np.asarray(reference, float)
            length = r["path"] - middle_path - np.sum(r["pq"] * local, axis=1)
            vectors = r["field"].reshape(len(length), 6) * np.sqrt(0.5 / r["jacobian"])[:, None]
            return np.concatenate([k * length[:, None], vectors, r["outer"][:, :-1], r["holes"]], axis=1)

        centre = middle.pq[0]
        size = 1.02 * np.abs(rays["pq"] - centre).max()
        values = quantities(rays)
        coefficients = np.linalg.lstsq(_basis((rays["pq"] - centre) / size, degree), values, rcond=1e-15)[0]
        # apertures that no ray of the widened pupil comes near cannot limit it
        near = values[:, 7:].max(axis=0) > -1e-3
        near[rays["outer"].shape[1] - 1:] = True
        bounds = int(near[:rays["outer"].shape[1] - 1].sum())
        keep = np.concatenate([np.ones(7, bool), near])
        values, coefficients = values[:, keep], coefficients[:, keep]
        columns = values.shape[1]

        def fitted(c):
            return _basis((np.asarray(c, float) - centre) / size, degree) @ coefficients

        between = rho[::5, None] / widen * np.array([0.17, 0.52, 0.83, 0.97])
        checks = self._rays(heading, wavelength, star._at(phi[::5, None] + 0.4 * phi[1], between))
        error = np.abs(fitted(checks["pq"]) - quantities(checks)[:, keep])
        # a fit says nothing outside the fitted region: its rim closes the domain
        dense = np.arange(720) * math.pi / 360
        rim = self._from_launch(heading, star._at(dense, 0.999 * widen * star.rim(dense)[0]), wavelength).pq - centre
        angle = np.unwrap(np.arctan2(rim[:, 1], rim[:, 0]))
        if angle[-1] < angle[0]:
            angle, rim = angle[::-1], rim[::-1]
        length = np.hypot(*rim.T)

        def guard(c):
            c = np.asarray(c, float) - centre
            turn = angle[0] + np.mod(np.arctan2(c[:, 1], c[:, 0]) - angle[0], 2.0 * math.pi)
            return (np.hypot(*c.T) / np.interp(turn, [*angle, angle[0] + 2.0 * math.pi], [*length, length[0]]) - 1.0)[:, None]

        def overlap(shift):
            def both(c, first, last, guarded):
                parts = []
                for sign in (0.5, -0.5):
                    part = fitted(c + sign * shift)[:, first:last]
                    if guarded:
                        # beyond the guard only the guard counts
                        g = guard(c + sign * shift)
                        part = np.concatenate([np.where(g > 0.0, -OUTSIDE, part), g], axis=1)
                    parts.append(part)
                return np.concatenate(parts, axis=1)

            points, weights = domain_nodes(lambda c: both(c, 7, 7 + bounds, True), lambda c: both(c, 7 + bounds, columns, False),
                                           centre, 0.6 * size, radial, azimuthal, search=True)
            if not len(points):
                return 0.0
            one, two = fitted(points + 0.5 * shift), fitted(points - 0.5 * shift)
            return (weights * np.sum(one[:, 1:7] * two[:, 1:7], axis=1)) @ np.exp(1j * (one[:, 0] - two[:, 0]))

        flux = float(np.real(overlap(np.zeros(2))))
        transfer = np.array([overlap(lam * f) / flux for f in frequencies])
        return {"flux": flux, "transfer": transfer, "fit_error": float(error[:, 0].max()), "margin_error": float(error[:, 7:].max())}

    def otf(self, heading, wavelengths, weights, frequencies, *, reference=None, route: str = "image", **options) -> dict:
        """(d) The transfer function of several lines on one sensor plane: ``sum(w D H) / sum(w D)``.

        ``weights``: incident irradiance of each line, ``D`` its transmitted flux per unit of it. Every ``H`` is measured from
        ``reference``, by default the chief ray of the middle line, so lateral color stays in the phases."""

        if reference is None:
            reference = self.chief_ray(heading, wavelengths[len(wavelengths) // 2])
        solve = {"image": self.line_otf_image, "pupil": self.line_otf_pupil}[route]
        lines = [solve(heading, w, frequencies, reference, **options) for w in wavelengths]
        flux = np.array([line["flux"] for line in lines])
        share = np.asarray(weights, float) * flux
        transfer = np.array([line["transfer"] for line in lines])
        return {"reference": tuple(map(float, reference)), "flux": flux, "lines": transfer, "transfer": share @ transfer / share.sum(),
                "detail": lines}


def _window(x):
    """1 within half the width, 0 at the edge, with every derivative continuous."""

    t = np.clip(2.0 * (1.0 - np.abs(x)), 0.0, 1.0)
    with np.errstate(all="ignore"):
        up, down = np.where(t > 0.0, np.exp(-1.0 / t), 0.0), np.where(t < 1.0, np.exp(-1.0 / (1.0 - t)), 0.0)
    return up / (up + down)


def _basis(x, degree: int):
    """Products of Chebyshev polynomials up to a total degree."""

    tables = np.empty((degree + 1, len(x), 2))
    tables[0], tables[1] = 1.0, x
    for k in range(2, degree + 1):
        tables[k] = 2.0 * x * tables[k - 1] - tables[k - 2]
    i, j = np.array([(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]).T
    return (tables[i, :, 0] * tables[j, :, 1]).T


# ------------------------------------------------------------------------------------------------ fixtures

#: Published Sellmeier terms (l in um): SCHOTT N-BK7 and F2, PMMA after Sultanova, Kasarova and Nikolov (2009).
SELLMEIER = {
    "N-BK7": ((1.03961212, 0.231792344, 1.01046945), (0.00600069867, 0.0200179144, 103.560653)),
    "F2": ((1.34533359, 0.209073176, 0.937357162), (0.00997743871, 0.0470450767, 111.886764)),
    "PMMA": ((1.1819,), (0.011313,)),
}
BANDS_NM = {"N-BK7": (310.0, 2325.0), "F2": (334.0, 2325.0), "PMMA": (437.0, 1052.0)}


def sellmeier_index(terms, wavelength_nm: float) -> float:
    l2 = (wavelength_nm / 1000.0) ** 2
    return math.sqrt(1.0 + sum(b * l2 / (l2 - c) for b, c in zip(*terms)))


def tilt_quaternion(tx_deg: float, ty_deg: float) -> list[float]:
    """``Ry(ty) Rx(tx)``: a right-handed turn about the fixed x axis, then about the fixed y axis."""

    a, b = math.radians(tx_deg) / 2.0, math.radians(ty_deg) / 2.0
    return [math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.cos(a) * math.sin(b), -math.sin(a) * math.sin(b)]


def _face(name, z, radius, before, after, curvature=0.0, conic=0.0, even=(), mount=0.5) -> dict:
    out = {"surface_id": name, "geometry": "sag" if curvature or even else "plane", "origin_mm": [0.0, 0.0, z], "normal": [0.0, 0.0, 1.0],
           "aperture": {"shape": "circle", "radius_mm": radius}, "mount_margin_mm": mount, "medium_negative": before,
           "medium_positive": after, "interaction": {"kind": "refract"}}
    if out["geometry"] == "sag":
        out.update(u_axis=[1.0, 0.0, 0.0], curvature_per_mm=curvature, conic=conic, aspheric_coefficients=list(even))
    return out


def _stop(radius, medium="air", obstruction=0.0, mount=8.0) -> dict:
    return {"surface_id": "stop", "geometry": "plane", "origin_mm": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0],
            "aperture": {"shape": "circle", "radius_mm": radius, "obstruction_radius_mm": obstruction}, "mount_margin_mm": mount,
            "medium_negative": medium, "medium_positive": medium, "interaction": {"kind": "aperture_stop"}}


def _component(name, z, surfaces, decenter=(0.0, 0.0), quaternion=(1.0, 0.0, 0.0, 0.0)) -> dict:
    return {"instance_id": name, "pose": {"position_mm": [decenter[0], decenter[1], z], "quaternion_wxyz": list(quaternion)},
            "surfaces": surfaces}


def _sensor(z, medium="air") -> dict:
    return {"observation_id": "sensor", "pose": {"position_mm": [0.0, 0.0, z], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}, "medium": medium}


def perfect_conic(*, stop_radius_mm: float = 4.0, obstruction_mm: float = 0.0, absorption_per_mm: float = 0.0):
    """A plano-hyperbolic singlet without aberration on axis: ``(request, index, extinction)``.

    Collimated light meets the plane face at normal incidence. The rear face has the vertex radius ``-(n - 1) f`` and the
    conic ``-n^2``, which makes every path to the focus equal, at any aperture. f = 40 mm, F/5 by default, n = 1.5, in unit
    index (the built-in ``air``)."""

    n, f = 1.5, 40.0
    lens = [_face("front", 0.0, 7.0, "air", "glass"),
            _face("rear", 4.0, 7.0, "glass", "air", curvature=-1.0 / ((n - 1.0) * f), conic=-n * n)]
    material = {"kind": "constant", "material_id": "glass", "refractive_index": n, "valid_wavelength_nm": [300.0, 1100.0],
                "absorption_coefficient_per_mm": absorption_per_mm}
    request = {"project": {"name": "Plano-hyperbolic singlet", "materials": [material], "observations": [_sensor(9.0 + f)],
                           "components": [_component("STOP", 0.0, [_stop(stop_radius_mm, obstruction=obstruction_mm)]),
                                          _component("LENS", 5.0, lens)]}}
    index = {"air": dict.fromkeys(WAVELENGTHS_NM, 1.0), "glass": dict.fromkeys(WAVELENGTHS_NM, n)}
    return request, index, {"glass": absorption_per_mm}


#: The objective's two polymer elements: vertex curvature (1/mm) and A4 ... A16, face by face.
_ASPHERES = (
    ("a1", 0.0, 1.65, 0.2835, (-1.1992e-3, -5.9494e-4, 1.0867e-4, 9.4619e-6, -1.8936e-6, -6.8185e-7, -1.0611e-7)),
    ("a2", 1.6, 1.7, 0.1968, (-4.4373e-3, -1.1223e-4, -4.8406e-6, 1.0071e-5, 8.3315e-7, -4.847e-7, -2.607e-7)),
    ("a3", 3.954, 2.0, 0.27099, (-8.5385e-3, -1.2523e-3, -2.5348e-5, 3.6526e-6, -1.0486e-6, -3.7042e-7, -1.1389e-9)),
    ("a4", 5.554, 2.1, 0.25665, (-4.4433e-3, -8.8835e-4, -1.4739e-4, 5.2159e-6, 3.4008e-6, 4.9715e-7, -1.314e-7)),
)


def asymmetric_objective(*, tilt_deg=(0.0, 0.0), decenter_mm=(0.0, 0.0), absorption_per_mm: float = 0.0):
    """An original compact objective along +z: ``(request, index, extinction)``.

    A cemented N-BK7 / F2 doublet, the stop, then a rigid group of two PMMA even aspheres with terms through order 16.
    f = 12 mm, F/3.6, corrected to a semi-field of 14 degrees; the front face vignettes slightly from about 11 degrees on.
    Doublet, stop and asphere group are separate components.

    ``tilt_deg = (tx, ty)`` and ``decenter_mm = (dx, dy)`` place the asphere group: it turns about the vertex of its first
    face by ``Ry(ty) Rx(tx)`` (right-handed, about the fixed axes, x first), and that vertex then moves by (dx, dy).
    ``absorption_per_mm`` is the bulk power absorption of all three materials."""

    doublet = [_face("d1", 0.0, 1.9, "air", "N-BK7", 0.14003), _face("d2", 1.8, 1.9, "N-BK7", "F2", -0.085844),
               _face("d3", 2.6, 1.9, "F2", "air", 0.099355)]
    media = (("air", "PMMA"), ("PMMA", "air")) * 2
    group = [_face(name, z, radius, *sides, curvature, 0.0, even) for (name, z, radius, curvature, even), sides in zip(_ASPHERES, media)]
    materials = [{"kind": "sellmeier", "material_id": name, "b": list(b), "c_um2": list(c), "valid_wavelength_nm": list(BANDS_NM[name]),
                  "absorption_coefficient_per_mm": absorption_per_mm} for name, (b, c) in SELLMEIER.items()]
    request = {"project": {"name": "Doublet and two aspheres", "materials": materials, "observations": [_sensor(14.567)],
                           "components": [_component("DOUBLET", 0.0, doublet), _component("STOP", 3.201, [_stop(1.47)]),
                                          _component("ASPHERES", 3.801, group, decenter_mm, tilt_quaternion(*tilt_deg))]}}
    index = {name: {w: sellmeier_index(terms, w) for w in WAVELENGTHS_NM} for name, terms in SELLMEIER.items()}
    index["air"] = dict.fromkeys(WAVELENGTHS_NM, 1.0)
    return request, index, dict.fromkeys(SELLMEIER, absorption_per_mm)
