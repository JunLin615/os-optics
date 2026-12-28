"""The exposure bound's counts of left-out light against independent references (issue #31).

One piece of left-out light, wherever it starts, brings every surface at most ``crossing_field(surface) x factor(surface)`` times
its own amplitude (``validation/resonance.py``), with lens crossings raised to the all-orders count
(``validation/lens_enclosure.py``) where larger -- or the surface has no bound and the run names the path. The references here are
written in this file and share no step with the counts under test:

* ``_RayTree``: the specular ray tree of a scene, every reflection and transmission a ray of its own, its amplitudes at each surface
  summed in phase;
* ``_worst_chain_field``: the largest field energy conservation allows in a row of partial reflectors, whatever their phases;
* ``_meetings``: real rays through two singlets, for the refracting faces light passes twice between two reflections.

Every power rating is fixture data declared in the test project.
"""

from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pytest

from os_optics import builders as B
from os_optics.config import NumericalConfig
from os_optics.contracts import ProjectSnapshot, Target
from os_optics.contracts.materials import ConstantIndexMaterial
from os_optics.contracts.optics import CircularAperture, SagSurface
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.surfaces.geometry import intersect
from os_optics.scene.lower import lower_scene
from os_optics.validation import closed_returns, lens_bodies, pipeline, resonance

from helpers import run
from test_coating_use import _catalog_rating, _example
from test_return_pairs import LAM, _coat, _constant, _scene

RATING = 1e12
WAIST = 0.5
INDEX = 1.5168
#: A test-only glass of known zero bulk loss, so a bound decides its target.
GLASS = ConstantIndexMaterial(material_id="GLASS", refractive_index=INDEX, valid_wavelength_nm=(400.0, 1100.0), absorption_coefficient_per_mm=0.0)
ENVELOPE = 4.5  # beam radii: a 1/e^2 beam carries 3e-18 of its power beyond


# ------------------------------------------------------------------------------------------------ scenes


def _project(*components) -> ProjectSnapshot:
    return ProjectSnapshot(components=components, materials=(GLASS,))


def _laser(position, direction, wavelength_nm: float = LAM):
    return B.laser("S", wavelength_nm=wavelength_nm, power_W=1.0, waist_radius_mm=WAIST, position=position, direction=direction)


def _lens(name: str, x: float, r1: float = 101.32, r2: float = -101.32, thickness: float = 4.0, clear: float = 12.7,
          reflectance: float = 0.0025, position=None, axis=(1.0, 0.0, 0.0)):
    lens = B.singlet_lens(name, r1_mm=r1, r2_mm=r2, thickness_mm=thickness, clear_radius_mm=clear, material="GLASS",
                          position=position or (x, 0.0, 0.0), axis=axis)
    return _coat(lens, _constant(reflectance))


def _fed_at(angle_deg: float, *others) -> ProjectSnapshot:
    """An antireflection-coated biconvex singlet with its beam aimed at the front vertex at ``angle_deg`` to the axis."""
    s, c = math.sin(math.radians(angle_deg)), math.cos(math.radians(angle_deg))
    return _project(_laser((-30.0 * c - 2.0, -30.0 * s, 0.0), (c, s, 0.0)), _lens("L", 0.0), *others)


def _train(count: int, reflectance: float = 0.0025) -> ProjectSnapshot:
    return _project(_laser((-60.0, 0.0, 0.0), (1.0, 0.0, 0.0)), *(_lens(f"L{i}", 40.0 * i, reflectance=reflectance) for i in range(count)))


def _window(name: str, x: float):
    window = B.window(name, position=(x, 0.0, 0.0), thickness_mm=5.0, clear_radius_mm=12.7, material="GLASS")
    return _coat(window, _constant(0.0025))


def _folded_faces(reflectance: float) -> ProjectSnapshot:
    """Two meniscus lenses facing each other through a 45 deg mirror; the two faces that face each other reflect ``reflectance``
    and curve toward the light between them (a stable folded cavity of radii 200 mm, 96 mm long)."""
    mirror = B.mirror_for_reflection("M", position=(50.0, 0.0, 0.0), d_in=(1.0, 0.0, 0.0), d_out=(0.0, 1.0, 0.0), clear_radius_mm=12.7)
    a = _lens("A", 0.0, 200.0, 200.0, clear=10.0)
    b = _lens("Bb", 0.0, -200.0, -200.0, clear=10.0, position=(50.0, 50.0, 0.0), axis=(0.0, 1.0, 0.0))

    def strong(part, face):
        return part.model_copy(update={"surfaces": tuple(s if not s.surface_id.endswith(face) else s.model_copy(update={
            "interaction": s.interaction.model_copy(update={"coating": _constant(reflectance)})}) for s in part.surfaces)})

    return _project(_laser((-50.0, 0.0, 0.0), (1.0, 0.0, 0.0)), strong(a, "back"), mirror, strong(b, "front"))


def _mach_zehnder() -> ProjectSnapshot:
    """Two balanced splitters and two mirrors at 45 deg, arms of 100 mm, an antireflection-coated lens before them."""
    turn = (-math.sqrt(0.5), math.sqrt(0.5), 0.0)
    splitters = [B.npbs(name, position=position, normal=turn) for name, position in (("B1", (0.0, 0.0, 0.0)), ("B2", (100.0, 100.0, 0.0)))]
    mirrors = [B.mirror_for_reflection("M1", position=(100.0, 0.0, 0.0), d_in=(1.0, 0.0, 0.0), d_out=(0.0, 1.0, 0.0)),
               B.mirror_for_reflection("M2", position=(0.0, 100.0, 0.0), d_in=(0.0, 1.0, 0.0), d_out=(1.0, 0.0, 0.0))]
    return _project(_laser((-100.0, 0.0, 0.0), (1.0, 0.0, 0.0)), _lens("L", -50.0), *splitters, *mirrors)


def _rated(project: ProjectSnapshot, wavelength_nm: float = LAM, maximum: float | None = 1.0, value: float = RATING) -> ProjectSnapshot:
    """Every optical element rated, each with a utilization target of ``maximum`` (``None``: no target)."""
    rating = _catalog_rating(wavelength_nm, value)
    parts = tuple(c if c.source is not None or not c.surfaces else c.model_copy(update={"power_ratings": (rating,)}) for c in project.components)
    targets = () if maximum is None else tuple(Target(target_id=f"u-{c.instance_id}", device_id=c.instance_id, metric="power_rating_utilization",
                                                      maximum=maximum) for c in parts if c.power_ratings)
    return project.model_copy(update={"components": parts, "targets": targets})


def _bounds(result) -> dict[str, float | None]:
    return {s.surface_id: s.ratings[0].exposure_upper_bound for s in result.exposures.surfaces if s.ratings}


def _withheld(result) -> list:
    return [i for i in result.issues if i.code.value == "EXPOSURE_BOUND_WITHHELD"]


# ------------------------------------------------------------------------------------------------ the ray tree


def _dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


class _RayTree:
    """The scene's surfaces as spheres and planes with their apertures, and the specular ray tree through them."""

    def __init__(self, project: ProjectSnapshot, wavelength_nm: float = LAM) -> None:
        self.scene, library = _scene(project)
        self.wavelength_nm = wavelength_nm
        self.surfaces = [(s, resonance._index(library, s.medium_pos, wavelength_nm), resonance._index(library, s.medium_neg, wavelength_nm))
                         for s in self.scene.surfaces if s.interaction.kind != "observe"]
        self.gains = resonance.return_gains(self.scene, library, [wavelength_nm])[wavelength_nm]

    def count(self, surface_id: str) -> float:
        """The field of one piece the bound counts at the surface."""
        return self.gains.crossing_field(surface_id) * self.gains.factor(surface_id)

    def hit(self, p, d):
        best = None
        for k, (s, _, _) in enumerate(self.surfaces):
            if s.geometry == "plane":
                along = _dot(d, s.normal)
                if abs(along) < 1e-14:
                    continue
                times = [_dot([s.origin[i] - p[i] for i in range(3)], s.normal) / along]
            else:
                w = [p[i] - float(s.center[i]) for i in range(3)]
                b, q = _dot(w, d), _dot(w, d) ** 2 - _dot(w, w) + s.radius**2
                times = [-b - math.sqrt(q), -b + math.sqrt(q)] if q > 0.0 else []
            for t in times:
                if t > 1e-8 and (best is None or t < best[0]):
                    x = [p[i] + t * d[i] for i in range(3)]
                    if self.inside(s, x):
                        best = (t, k, x)
        return best

    @staticmethod
    def inside(s, x) -> bool:
        if s.geometry != "plane":
            w = [x[i] - float(s.center[i]) for i in range(3)]
            along = _dot(w, s.cap_axis)
            return along > 0.0 and _dot(w, w) - along * along <= s.aperture_radius**2
        a = s.aperture
        if a is None:
            return True
        w = [x[i] - s.origin[i] for i in range(3)]
        u, v = _dot(w, s.u_axis) - a.offset_u, _dot(w, s.v_axis) - a.offset_v
        return u * u + v * v <= a.p1 * a.p1 if a.shape == "circle" else abs(u) <= a.p1 and abs(v) <= a.p2

    def onward(self, k: int, x, d) -> list:
        """(direction, amplitude) of the reflection and the transmission of a ray of unit amplitude."""
        s, positive, negative = self.surfaces[k]
        m = list(s.normal) if s.geometry == "plane" else [(x[i] - float(s.center[i])) / s.radius for i in range(3)]
        dn = _dot(d, m)
        n1, n2 = (positive, negative) if dn < 0.0 else (negative, positive)
        inter = s.interaction
        if inter.kind == "mirror" and inter.reflective_side != "both" and (inter.reflective_side == "positive") != (dn < 0.0):
            return []
        c = min(abs(dn), 1.0)
        sine = math.sqrt(1.0 - c * c)
        mirrored = [d[i] - 2.0 * dn * m[i] for i in range(3)]
        if inter.kind == "refract" and n1 * sine >= n2:
            return [(mirrored, 1.0)]
        if inter.coating is None:
            if inter.kind == "mirror":
                return [(mirrored, 1.0)]
            c2 = math.sqrt(1.0 - (n1 * sine / n2) ** 2)
            r = max(abs(n1 * c - n2 * c2) / (n1 * c + n2 * c2), abs(n2 * c - n1 * c2) / (n2 * c + n1 * c2))
            t = math.sqrt(1.0 - min(abs(n1 * c - n2 * c2) / (n1 * c + n2 * c2), abs(n2 * c - n1 * c2) / (n2 * c + n1 * c2)) ** 2)
        else:
            validity = inter.coating.declared_validity
            in_air = validity is not None and validity.aoi_reference == "AIR_EQUIVALENT"
            angle = math.degrees(math.asin(min(n1 * sine if in_air else sine, 1.0)))
            reflectance, transmittance = resonance._coating(inter.coating, self.wavelength_nm, angle, angle)
            r, t = math.sqrt(reflectance), math.sqrt(transmittance)
        out = [(mirrored, r)]
        if inter.kind == "refract":
            e = n1 / n2
            f = (e * c - math.sqrt(1.0 - e * e * sine * sine)) * (1.0 if dn < 0.0 else -1.0)
            out.append(([e * d[i] + f * m[i] for i in range(3)], t))
        elif inter.kind != "mirror":
            out.append((list(d), t))
        return [(way, a) for way, a in out if a > 0.0]

    def arrivals(self, p, d, amplitude: float, cut: float, most: int = 4000) -> dict[str, float]:
        """Per surface the summed amplitudes of everything a ray becomes, down to ``cut`` (left out below it: a lower estimate)."""
        out: dict[str, float] = {}
        waiting = [(p, d, amplitude)]
        for _ in range(most):
            if not waiting:
                break
            p, d, a = waiting.pop()
            found = self.hit(p, d)
            if found is None:
                continue
            _, k, x = found
            sid = self.surfaces[k][0].surface_id
            out[sid] = out.get(sid, 0.0) + a
            waiting += [(x, way, a * share) for way, share in self.onward(k, x, d) if a * share > cut]
        return out

    def beam(self, rays: int, seed: int = 3) -> list:
        """Rays of the source's beam: its chief ray and ``rays`` in its envelope of position and direction."""
        source = self.scene.sources[0]
        length = math.sqrt(_dot(source.direction, source.direction))
        d0 = [v / length for v in source.direction]
        e1 = [-d0[1], d0[0], 0.0]
        e1 = [v / math.hypot(d0[0], d0[1]) for v in e1]
        e2 = [d0[1] * e1[2] - d0[2] * e1[1], d0[2] * e1[0] - d0[0] * e1[2], d0[0] * e1[1] - d0[1] * e1[0]]
        far = self.wavelength_nm * 1e-6 / (math.pi * WAIST)
        rng = random.Random(seed)
        out = [(list(source.position), d0)]
        for _ in range(rays):
            g = [rng.gauss(0.0, 1.0) for _ in range(4)]
            k = ENVELOPE * rng.random() ** 0.25 / math.sqrt(sum(v * v for v in g))
            a, b, s, t = (k * v for v in g)
            d = [d0[i] + far * (s * e1[i] + t * e2[i]) for i in range(3)]
            size = math.sqrt(_dot(d, d))
            out.append(([source.position[i] + WAIST * (a * e1[i] + b * e2[i]) for i in range(3)], [v / size for v in d]))
        return out

    def most(self, rays: int, events: int = 12, cut: float = 0.02) -> dict[str, float]:
        """Per surface the largest sum any piece brings: every beam ray, and each branch it meets on its first ``events`` events,
        started anew at unit amplitude."""
        worst: dict[str, float] = {}
        for p, d in self.beam(rays):
            pieces = [(p, d, 1.0)]
            for _ in range(events):
                if not pieces:
                    break
                p1, d1, a = pieces.pop(0)
                for sid, value in self.arrivals(p1, d1, 1.0, cut).items():
                    worst[sid] = max(worst.get(sid, 0.0), value)
                found = self.hit(p1, d1)
                if found is not None:
                    _, k, x = found
                    pieces += [(x, way, a * share) for way, share in self.onward(k, x, d1) if a * share > 0.01]
        return worst


# ------------------------------------------------------------------------------------------------ light a lens holds


@pytest.mark.parametrize("angle", (0.0, 45.0))
def test_a_lens_below_its_critical_angle_keeps_its_bound(angle):
    tree = _RayTree(_fed_at(angle))
    reference = tree.most(12)
    assert {"L/front", "L/back"} <= set(reference)
    assert all(value <= tree.count(sid) for sid, value in reference.items())
    result = run(_rated(_fed_at(angle)))
    assert all(bound is not None for bound in _bounds(result).values())
    assert not _withheld(result)
    if angle == 0.0:  # (at 45 deg the ghosts' polarization differs from the rating's test beam)
        assert [t.assessment.value for t in result.targets] == ["MET"]


@pytest.mark.parametrize("angle", (75.0, 85.0))
def test_light_a_lens_holds_exceeds_the_count_and_leaves_its_faces_without_a_bound(angle):
    """A beam at 75 or 85 deg to the axis: what the front face reflects inside the glass meets faces beyond the critical angle and
    comes back at full field, more often than the count allows. The run names the lens and leaves its target undecided."""
    project = _fed_at(angle)
    tree = _RayTree(project)
    reference = tree.most(40)
    assert max(reference[sid] / tree.count(sid) for sid in ("L/front", "L/back")) > 1.0
    result = run(_rated(project))
    bounds = _bounds(result)
    assert bounds["L/front"] is None and bounds["L/back"] is None
    held = [i for i in _withheld(result) if i.numerical_context["cause"] == "LIGHT_HELD_IN_LENS"]
    assert {i.location for i in held} <= {"surface:L/front", "surface:L/back"} and held
    for notice in held:
        context = notice.numerical_context
        assert set(context["lens_surfaces"]) == {"L/front", "L/back"} and context["held_at_surface"] in context["lens_surfaces"]
        assert context["held_angle_deg"] > context["critical_angle_deg"] == pytest.approx(math.degrees(math.asin(1.0 / INDEX)), abs=0.1)
        assert notice.status.value == "NOT_APPLICABLE"
    status = {t.target_id: t.assessment.value for t in result.targets}
    assert status["u-L"] == "INDETERMINATE"


def _thick_lens_met_at(point, along_deg: float):
    """A biconvex lens of 8 mm radii whose front face a ray at ``along_deg`` to the x axis meets at ``point``, 6.21 mm off its axis
    and 40.25 deg to it: the ray goes in and runs around under the faces, each time beyond the critical angle."""
    radius, thickness, height, feed = 8.0, 12.4, 6.21, 40.25
    turn = math.radians(along_deg - feed)
    axis, across = (math.cos(turn), math.sin(turn), 0.0), (-math.sin(turn), math.cos(turn), 0.0)
    met = radius - math.sqrt(radius * radius - height * height) - thickness / 2.0  # (along the axis from the lens's middle)
    middle = tuple(point[i] - met * axis[i] - height * across[i] for i in range(3))
    return _lens("L", 0.0, radius, -radius, thickness, 6.4, position=middle, axis=axis)


@pytest.mark.parametrize("fold", ("none", "mirror", "coated mirror", "splitter"))
def test_a_fold_before_a_lens_hides_no_light_the_lens_holds(fold):
    """The reflection a window of 1e-9 leaves out reaches a lens that holds it, straight or through a fold: its faces take more
    than the count, and the run gives them no bound."""
    half = math.sqrt(0.5)
    window = B.window("W", position=(0.0, 0.0, 0.0), axis=(half, -half, 0.0), thickness_mm=3.0, clear_radius_mm=12.7, material="GLASS")
    window = _coat(window, _constant(1e-9))
    mirror = B.mirror_for_reflection("M", position=(0.0, 30.0, 0.0), d_in=(0.0, 1.0, 0.0), d_out=(1.0, 0.0, 0.0))
    folds = {"none": (), "mirror": (mirror,), "coated mirror": (_coat(mirror, _constant(0.99)),),
             "splitter": (B.npbs("M", position=(0.0, 30.0, 0.0), normal=(half, -half, 0.0)),)}[fold]
    lens = _thick_lens_met_at((30.0, 30.0, 0.0), 0.0) if folds else _thick_lens_met_at((0.0, 30.0, 0.0), 90.0)
    project = _project(_laser((-50.0, 0.0, 0.0), (1.0, 0.0, 0.0)), window, *folds, lens)
    tree = _RayTree(project)
    reference: dict[str, float] = {}
    for k in range(-20, 21):
        for sid, value in tree.arrivals([0.05 * k, 5.0, 0.0], [0.0, 1.0, 0.0], 1.0, 1e-3).items():
            reference[sid] = max(reference.get(sid, 0.0), value)
    assert max(reference[sid] / tree.count(sid) for sid in ("L/front", "L/back")) > 1.2
    result = run(_rated(project))
    bounds = _bounds(result)
    assert bounds["L/front"] is None and bounds["L/back"] is None
    assert {i.location for i in _withheld(result) if i.numerical_context["cause"] == "LIGHT_HELD_IN_LENS"} == {"surface:L/front", "surface:L/back"}


def test_weak_turn_can_feed_a_lossless_lens_return():
    """A 0.9% mirror takes a window ghost into an R8 lens (#31). Trace 512 internal visits independently.
    Each face gets at least 256 times the power transmitted by the entry face."""
    half = math.sqrt(0.5)
    window = B.window("W", position=(0.0, 0.0, 0.0), axis=(half, -half, 0.0), thickness_mm=3.0, clear_radius_mm=12.7, material="GLASS")
    window = _coat(window, _constant(1e-12))
    mirror = B.mirror_for_reflection("M", position=(0.0, 30.0, 0.0), d_in=(0.0, 1.0, 0.0), d_out=(1.0, 0.0, 0.0))
    mirror = _coat(mirror, _constant(0.009))
    turn = math.radians(-34.5751)
    axis, across = (math.cos(turn), math.sin(turn), 0.0), (-math.sin(turn), math.cos(turn), 0.0)
    offset = 8 - math.sqrt(64 - 6.1726**2) - 5.8608
    middle = tuple(p - offset * a - 6.1726 * b for p, a, b in zip((30.0, 30.0, 0.0), axis, across))
    lens = _lens("L", 0.0, 8.0, -8.0, 11.7216, 7.69, position=middle, axis=axis)
    project = _project(_laser((-50.0, 0.0, 0.0), (1.0, 0.0, 0.0)), window, mirror, lens)
    tree = _RayTree(project)
    point, direction = [0.0, 5.0, 0.0], [0.0, 1.0, 0.0]
    power = 1.0
    visits = {"L/front": 0, "L/back": 0}
    for visit in range(514):
        _, k, point = tree.hit(point, direction)
        surface = tree.surfaces[k][0].surface_id
        ways = tree.onward(k, point, direction)
        if visit >= 2:
            visits[surface] += 1
            assert len(ways) == 1 and ways[0][1] == 1.0
        direction, amplitude = ways[-1]
        direction = [v / math.sqrt(_dot(direction, direction)) for v in direction]
        power *= amplitude**2
    assert visits == {"L/front": 256, "L/back": 256}
    assert 256 * power == pytest.approx(2.29824)
    for sid in ("L/front", "L/back"):
        assert 256 * power > tree.gains.crossings(sid) * tree.gains.power_factor(sid)
    for maximum in (None, 1.0):
        result = run(_rated(project, maximum=maximum))
        assert _bounds(result)["L/front"] is None and _bounds(result)["L/back"] is None
        assert {i.location for i in _withheld(result) if i.numerical_context["cause"] == "LIGHT_HELD_IN_LENS"} == {"surface:L/front", "surface:L/back"}


def test_a_missed_critical_ray_cannot_certify_the_lens(monkeypatch):
    """Suppress the witnesses in a case where the independent tree exceeds the partial-reflection count."""
    monkeypatch.setattr(lens_bodies._Walk, "branches", lambda *args: [])
    project = _fed_at(85.0)
    tree = _RayTree(project)
    assert any(value > tree.count(sid) for sid, value in tree.most(12).items())
    for maximum in (None, 1.0):
        result = run(_rated(project, maximum=maximum))
        assert _bounds(result) == {"L/front": None, "L/back": None}
        assert {i.location for i in _withheld(result) if i.numerical_context["cause"] == "LENS_RETURN_NOT_CERTIFIED"} == {
            "surface:L/front", "surface:L/back"}
        assert all(t.assessment.value == "INDETERMINATE" for t in result.targets)


def test_all_orders_count_covers_the_train_without_samples(monkeypatch):
    counts = []
    real = lens_bodies.enclosure

    def recorded(*args):
        count, reason = real(*args)
        assert count is not None, reason
        counts.append(count)
        return count, reason

    monkeypatch.setattr(lens_bodies._Walk, "branches", lambda *args: [])
    monkeypatch.setattr(lens_bodies, "enclosure", recorded)
    project = _train(3)
    result = run(_rated(project))
    reference = _RayTree(project).most(4, cut=0.001)
    assert len(reference) == 6 and max(reference.values()) <= min(counts)
    assert all(value is not None for value in _bounds(result).values())


def test_a_faint_line_without_launch_data_cannot_inherit_another_beams_certificate():
    scene, library = _scene(_fed_at(0.0))
    line = ("S", 0)
    held = lens_bodies.held_light(scene, library, NumericalConfig(), (), {line: 1.0}, faint={line: (LAM, 1e-9)})
    assert held[LAM]["L/front"].field_bound is None
    assert held[LAM]["L/front"].uncertified


def test_lens_screen_exhaustion_leaves_the_bound_open(monkeypatch):
    monkeypatch.setattr(lens_bodies, "MAX_LIVE_RAYS", 0)
    result = run(_rated(_fed_at(0.0)))
    assert _bounds(result)["L/front"] is None and _bounds(result)["L/back"] is None
    assert {i.location for i in _withheld(result) if i.numerical_context["cause"] == "LENS_RETURN_SCREEN_INCOMPLETE"} == {
        "surface:L/front", "surface:L/back"}


def test_light_a_prism_turns_into_a_lens_is_followed():
    """The entrance face's transmission, left out of the trace, is turned by total internal reflection in a right-angle prism and
    reaches a lens that holds it."""
    from test_solid_folds import LAMBDA, _solid

    prism = _solid("right_angle")
    tree = _RayTree(prism, LAMBDA)
    p, d = tree.beam(0)[0]
    while (found := tree.hit(p, d)) is not None:
        _, k, x = found
        p, d = x, tree.onward(k, x, d)[-1][0]  # (the transmission, or the total reflection)
    lens = _thick_lens_met_at([p[i] + 30.0 * d[i] for i in range(3)], math.degrees(math.atan2(d[1], d[0])))
    project = prism.model_copy(update={"components": (*prism.components, lens), "materials": (*prism.materials, GLASS)})
    result = run(_rated(project, LAMBDA), numerical=NumericalConfig(negligible_power_fraction=0.97))
    held = [i for i in _withheld(result) if i.numerical_context["cause"] == "LIGHT_HELD_IN_LENS"]
    assert {i.location for i in held} == {"surface:L/front", "surface:L/back"}


def test_a_surface_beside_a_lens_that_holds_light_keeps_its_bound(monkeypatch):
    """A strong biconcave lens, whose ghosts pass the critical angle, before a window: the window's bound is what it is without the
    screen, and holds the ray tree's sum at it."""
    lens = _lens("L", 0.0, -10.0, 10.0, 2.0, 7.0)
    project = _project(_laser((-30.0, 0.0, 0.0), (1.0, 0.0, 0.0)), lens, _window("W", 40.0))
    tree = _RayTree(project)
    reference = tree.most(12)
    assert all(reference[sid] <= tree.count(sid) for sid in ("W/front", "W/back"))
    bounds = _bounds(run(_rated(project)))
    monkeypatch.setattr(pipeline, "held_light", lambda *args: {})
    without = _bounds(run(_rated(project)))
    assert {sid for sid, bound in bounds.items() if bound is None} == {"L/front", "L/back"}
    assert all(bounds[sid] == without[sid] for sid in ("W/front", "W/back"))


def test_a_targets_threshold_moves_neither_the_bound_nor_what_withholds_it():
    for angle in (0.0, 85.0):
        project = _fed_at(angle)
        results = [run(_rated(project, maximum=maximum)) for maximum in (None, 1e-15, 1.0, 1e9)]
        assert len({tuple(sorted(_bounds(r).items())) for r in results}) == 1
        assert len({tuple((i.location, i.message) for i in _withheld(r)) for r in results}) == 1


# ------------------------------------------------------------------------------------------------ returns through curved faces


def test_a_folded_cavity_of_curved_faces_is_a_closed_return(monkeypatch):
    """Two lens faces of 99.9 % facing each other through a mirror: the light between them comes back 1 / (1 - 0.999) times. The pairs
    and the open paths alone count less; the run has no bound there and names the trail."""
    project = _folded_faces(0.999)
    with monkeypatch.context() as patch:
        patch.setattr(closed_returns, "curved_returns", lambda sc: ())
        alone = _RayTree(project)
    middle = alone.arrivals([20.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0, 1e-3, most=20000)
    assert middle["Bb/front"] > 2.0 * alone.count("Bb/front")
    tree = _RayTree(project)
    assert tree.count("A/back") == math.inf and tree.gains.search.termination == closed_returns.RETURN_FOUND
    result = run(_rated(project))
    assert all(bound is None for bound in _bounds(result).values())
    (named,) = [i for i in _withheld(result) if i.numerical_context["cause"] == "CLOSED_RETURN_NOT_BOUNDED"]
    (trail,) = named.numerical_context["closed_return_surfaces"]
    assert set(trail.split(", ")) == {"A/back", "M/face", "Bb/front"}
    assert {t.assessment.value for t in result.targets} == {"INDETERMINATE"}


def test_a_folded_pair_of_antireflection_coated_lenses_keeps_its_bounds():
    tree = _RayTree(_folded_faces(0.0025))
    reference = tree.most(4)
    assert reference and all(value <= tree.count(sid) < math.inf for sid, value in reference.items())


def _worst_chain_field(amplitudes) -> float:
    """The largest field, both directions summed, a unit field started anywhere in a row of lossless partial reflectors can bring
    to a face, over every phase between them: the fields of a resonant stack."""

    def together(part) -> float:  # (the reflectance of a row at resonance: relativistic addition of its amplitudes)
        up = down = 1.0
        for r in part:
            up, down = up * (1.0 + r), down * (1.0 - r)
        return (up - down) / (up + down)

    n, best = len(amplitudes), 0.0
    before = [together(amplitudes[:i]) for i in range(n + 1)]
    after = [together(amplitudes[i:]) for i in range(n + 1)]
    for start in range(n + 1):
        right, left = [0.0] * (n + 1), [0.0] * (n + 1)
        right[start] = 1.0 / (1.0 - before[start] * after[start])
        left[start] = after[start] * right[start]
        for j in range(start, n):
            right[j + 1] = right[j] * math.sqrt(1.0 - amplitudes[j] ** 2) / (1.0 - amplitudes[j] * after[j + 1])
            left[j + 1] = after[j + 1] * right[j + 1]
        for j in range(start - 1, -1, -1):
            left[j] = left[j + 1] * math.sqrt(1.0 - amplitudes[j] ** 2) / (1.0 - amplitudes[j] * before[j])
            right[j] = before[j] * left[j]
        best = max(best, *(right[k] + left[k + 1] for k in range(n)))
    return best


def _chain_count(amplitudes) -> float:
    """The count of ``crossing_field`` times ``factor`` for a row of faces met once each, as its docstring states it."""
    n = len(amplitudes)
    fields, pieces, powers = ([1.0] + [0.0] * n for _ in range(3))  # j! e_j of the amplitudes, of ones, of the powers
    for r in amplitudes:
        for j in range(n, 0, -1):
            fields[j] += j * r * fields[j - 1]
            pieces[j] += j * pieces[j - 1]
            powers[j] += j * r * r * powers[j - 1]
    paths = 1.0 + sum(min(fields[j], math.sqrt(pieces[j] * min(1.0, powers[j]))) for j in range(1, n + 1))
    pairs = 1.0 + sum(a * b / (1.0 - a * b) for a, b in itertools.combinations(amplitudes, 2))
    return max(2.0, math.sqrt(2.0) * paths) * pairs


def _row_gain(row) -> float:
    """The field the strongest closed trail of three faces of a row keeps per round: from one end face to the middle one, back, on
    to the other end and back, so it takes one of the two ends twice."""
    return max((a * b * c * max(a, c) for a, b, c in itertools.combinations(row, 3)), default=0.0)


def test_a_row_of_coated_lens_faces_is_held_by_the_pairs_and_the_open_paths():
    """Every row whose strongest closed trail keeps at most ``HELD_ROUND_GAIN`` of the field: the count exceeds the field of the row at
    resonance for up to 40 faces, of equal and of mixed reflectances. A stronger row can exceed it, and is a closed return."""
    rng = random.Random(5)
    for n in (2, 3, 4, 6, 8, 12, 16, 24, 40):
        rows = [[math.sqrt(p)] * n for p in (0.001, 0.0025, 0.01, 0.04, 0.0858)]
        rows += [[rng.choice((0.01, 0.05, 0.1, 0.2, 0.29)) for _ in range(n)] for _ in range(30)]
        for _ in range(30):  # (two strong faces among weak ones)
            row = [rng.choice((0.01, 0.05, 0.1)) for _ in range(n)]
            for k in rng.sample(range(n), 2):
                row[k] = rng.choice((0.5, 0.9, 0.995))
            rows.append(row)
        for row in rows:
            if _row_gain(row) > closed_returns.HELD_ROUND_GAIN:
                continue
            assert _worst_chain_field(row) <= _chain_count(row), row
    # (the nearest found by a random search over rows at the limit: weak faces between two strong ones, 0.78 of the count)
    near = [0.9847, 0.2974, 0.2974, 0.2974, 0.2974, 0.9999]
    assert 0.99 * closed_returns.HELD_ROUND_GAIN < _row_gain(near) < closed_returns.HELD_ROUND_GAIN
    assert 0.7 * _chain_count(near) < _worst_chain_field(near) < _chain_count(near)
    strong = [0.995, 0.9, 0.99995]
    assert _worst_chain_field(strong) > _chain_count(strong)


@pytest.mark.parametrize("count", (1, 3, 6))
def test_the_count_of_a_lens_train_is_at_least_the_field_of_its_faces_at_resonance(count):
    for reflectance in (0.0025, 0.04):
        tree = _RayTree(_train(count, reflectance))
        assert not tree.gains.closed_cycles
        field = _worst_chain_field([math.sqrt(reflectance)] * (2 * count))
        assert all(field <= tree.count(s.surface_id) < math.inf for s, _, _ in tree.surfaces)


# ------------------------------------------------------------------------------------------------ folds inside one solid


@pytest.mark.parametrize("kind, tilt", [("cube", (0.0, 0.0)), ("pbs", (0.0, 0.0)), ("penta", (0.0, 0.0)), ("right_angle", (0.0, 0.0)),
                                        ("cube", (0.04, -0.03)), ("penta", (0.03, 0.04)), ("right_angle", (0.05, 0.055))])
def test_everything_a_ray_becomes_inside_a_solid_is_within_the_count(kind, tilt):
    from test_solid_folds import LAMBDA, _solid

    tree = _RayTree(_solid(kind, *tilt), LAMBDA)
    reference = tree.most(2, events=6, cut=0.01)
    assert reference
    for sid, value in reference.items():
        assert value <= tree.count(sid), (sid, value, tree.count(sid))
        assert kind == "right_angle" or tree.count(sid) < math.inf  # (its uncoated faces close a pair at the critical angle)


# ------------------------------------------------------------------------------------------------ faces light passes twice


def _caps(x: float, r1: float, r2: float, thickness: float, clear: float) -> list[tuple]:
    """A singlet's faces: (centre on the axis, radius, side of the centre the cap is on, clear radius, index outside the
    sphere, index inside it)."""
    out = []
    for vertex, r, glass_behind in ((x, r1, True), (x + thickness, r2, False)):
        within = INDEX if glass_behind == (r > 0.0) else 1.0
        out.append((vertex + r, abs(r), -1.0 if r > 0.0 else 1.0, clear, 1.0 + INDEX - within, within))
    return out


def _passed_twice(caps, p, d, reflections: int = 2) -> int | None:
    """The index of a face some light of the ray passes twice with no reflection, partial or total, in between, in its course of at
    most ``reflections`` reflections (``None``: none)."""
    waiting = [(p, d, 1.0, 0, frozenset())]
    while waiting:
        p, d, n, done, passed = waiting.pop()
        best = None
        for k, (c, radius, cap, clear, _, _) in enumerate(caps):
            w = (p[0] - c, p[1], p[2])
            b = _dot(w, d)
            q = b * b - _dot(w, w) + radius * radius
            for t in (-b - math.sqrt(q), -b + math.sqrt(q)) if q > 0.0 else ():
                x = (p[0] + t * d[0], p[1] + t * d[1], p[2] + t * d[2])
                if t > 1e-9 and (best is None or t < best[0]) and (x[0] - c) * cap > 0.0 and x[1] ** 2 + x[2] ** 2 <= clear * clear:
                    best = (t, k, x)
        if best is None:
            continue
        _, k, x = best
        c, radius, _, _, outside, inside = caps[k]
        m = ((x[0] - c) / radius, x[1] / radius, x[2] / radius)
        dn = _dot(d, m)
        n1, n2 = (outside, inside) if dn < 0.0 else (inside, outside)
        if abs(n1 - n) > 1e-9:
            continue  # (past the edge of one face into the glass: no light of a real lens)
        if k in passed:
            return k
        e = n1 / n2
        turned = 1.0 - e * e * (1.0 - dn * dn)
        if turned > 0.0:
            f = (e * abs(dn) - math.sqrt(turned)) * (1.0 if dn < 0.0 else -1.0)
            waiting.append((x, tuple(e * d[i] + f * m[i] for i in range(3)), n2, done, passed | {k}))
        if done < reflections:
            waiting.append((x, tuple(d[i] - 2.0 * dn * m[i] for i in range(3)), n, done + 1, frozenset()))
    return None


def _singlet_pairs():
    """The 180 pairs of biconvex and biconcave singlets of 8, 12 and 20 mm radii at five gaps between them (at the rims of concave
    faces), 4 mm thick, clear to 0.6 of their radius."""
    for r1, r2 in itertools.product((8.0, 12.0, 20.0), repeat=2):
        for s1, s2 in itertools.product((1.0, -1.0), repeat=2):
            for gap in (0.5, 2.0, 5.0, 12.0, 30.0):
                rims = sum(0.2 * r for r, s in ((r1, s1), (r2, s2)) if s < 0.0)  # (the sag at 0.6 of the radius)
                yield (0.0, s1 * r1, -s1 * r1, 4.0, 0.6 * r1), (4.0 + rims + gap, s2 * r2, -s2 * r2, 4.0, 0.6 * r2)


def test_a_lens_whose_face_light_passes_twice_between_reflections_has_no_bound():
    """The counts take a refracting face once between two reflections. 540 two-singlet configurations (180 pairs of fast lenses, beams at
    0, 5 and 15 deg, five heights over three quarters of the aperture, up to two reflections): light passes a face twice in some
    of them, and in each of those the run withholds the bound of that lens's faces."""
    found = 0
    for feed, lenses in itertools.product((0.0, 5.0, 15.0), _singlet_pairs()):
        caps = [cap for lens in lenses for cap in _caps(*lens)]
        d = (math.cos(math.radians(feed)), math.sin(math.radians(feed)), 0.0)
        clear = lenses[0][4]

        def start(share: float) -> tuple[float, float, float]:
            return -10.0 * d[0], share * clear - 10.0 * d[1], 0.0

        hits = ((share, _passed_twice(caps, start(share), d)) for share in (-0.75, -0.35, 0.0, 0.35, 0.75))
        twice = next(((share, k) for share, k in hits if k is not None), None)
        if twice is None:
            continue
        found += 1
        share, k = twice
        lens = f"L{k // 2}"
        parts = [_lens(f"L{i}", x + t / 2.0, r1, r2, t, rho) for i, (x, r1, r2, t, rho) in enumerate(lenses)]
        result = run(_rated(_project(_laser(start(share), d), *parts)))
        bounds = _bounds(result)
        assert bounds.get(f"{lens}/front") is None and bounds.get(f"{lens}/back") is None, (feed, lenses, share)
    assert 0 < found < 180


def test_last_transmissions_in_a_separated_train_match_the_full_walk(monkeypatch):
    """The forward cone saves steps in either direction. Retain the complete history test,
    rays inside glass, and reflections that could still lead to a critical incidence."""
    scene, library = _scene(_train(4, 0.015))
    rng = np.random.default_rng(358)
    size = 2048
    o = rng.uniform((-5.0, -10.0, -1.0), (-5.0, 10.0, 1.0), (size, 3))
    d = rng.uniform((1.0, -0.8, -0.1), (1.0, 0.8, 0.1), (size, 3))
    o[1::2, 0], d[1::2, 0] = 125.0, -1.0
    d /= np.sqrt(np.sum(d * d, axis=1))[:, None]
    o[:3] = [[-5, 0, 0], [125, 0, 0], [0, 0, 0]]
    d[:3] = [[1, 0, 0], [-1, 0, 0], [0.6, 0.8, 0]]

    def run_walk(prune):
        walk = lens_bodies._Walk(scene, library, NumericalConfig(), LAM)
        assert walk.forward
        if not prune:
            walk.forward.clear()
        steps = 0
        nearest = walk.nearest

        def counted(points, directions):
            nonlocal steps
            steps += len(points)
            return nearest(points, directions)

        monkeypatch.setattr(walk, "nearest", counted)
        rays = walk.rays(o, d, 1.0, 0)
        rays.left[size // 2:] = lens_bodies.REFLECTIONS
        rays.passed[0, 4] = rays.passed[1, 3] = True
        rays.n[2] = INDEX
        walk.run(rays)
        assert {3, 4} <= walk.again and 1 in walk.held
        return (walk.held, walk.again), steps

    fast, fewer = run_walk(True)
    full, more = run_walk(False)
    assert fast == full
    assert fewer < more


def test_close_singlets_and_a_decentered_train_use_the_full_walk():
    for second in (_lens("B", 10.0), _lens("B", 40.0, position=(40.0, 0.1, 0.0))):
        scene, library = _scene(_project(_laser((-60, 0, 0), (1, 0, 0)), _lens("A", 0.0), second))
        assert not lens_bodies._Walk(scene, library, NumericalConfig(), LAM).forward


def test_the_screen_finds_the_surface_each_ray_meets_first():
    """The distances worked out together, block by block, name the surface that comes first when each is crossed by itself: spheres, planes,
    a tilted mirror and an aspheric face, with rays in every direction and more of them than one block holds."""
    asphere = _lens("A", 150.0)
    face = asphere.surfaces[0]
    bent = SagSurface(surface_id="face", origin_mm=(0.0, 0.0, 20.0), normal=(0.0, 0.0, 1.0), u_axis=(1.0, 0.0, 0.0), curvature_per_mm=0.01,
                      aspheric_coefficients=(1e-6,), aperture=CircularAperture(radius_mm=10.0), medium_positive=face.medium_negative,
                      medium_negative=face.medium_negative, interaction=face.interaction)
    mirror = B.mirror_for_reflection("M", position=(90.0, 0.0, 0.0), d_in=(1.0, 0.0, 0.0), d_out=(0.0, 1.0, 0.0), clear_radius_mm=12.7)
    project = _project(_laser((-60.0, 0.0, 0.0), (1.0, 0.0, 0.0)), _lens("L", 0.0), _window("W", 40.0), mirror,
                       asphere.model_copy(update={"surfaces": (*asphere.surfaces, bent)}))
    cfg = NumericalConfig()
    library = MaterialLibrary(project.materials, cfg)
    scene, _ = lower_scene(project, cfg, library)
    walk = lens_bodies._Walk(scene, library, cfg, LAM)
    assert walk.alone and {scene.surfaces[i].geometry for i in walk.met} == {"plane", "sphere", "sag"}
    rng = np.random.default_rng(31)
    rays = 2 * lens_bodies.BLOCK_RAYS + 77
    start = rng.uniform((-30.0, -8.0, -8.0), (200.0, 8.0, 8.0), (rays, 3))
    way = rng.normal(size=(rays, 3)) * (1.0, 0.3, 0.3)
    way /= np.sqrt(np.sum(way * way, axis=1))[:, None]
    alone = np.array([intersect(scene.surfaces[i], start, way, cfg).t for i in walk.met])
    first = np.where(np.isfinite(alone.min(axis=0)), alone.argmin(axis=0), -1)
    assert np.array_equal(walk.nearest(start, way), first)
    assert set(first.tolist()) == {-1, *range(len(walk.met))}


# ------------------------------------------------------------------------------------------------ common designs


def _catalog_solid(kind: str) -> ProjectSnapshot:
    from test_solid_folds import _solid

    return _solid(kind)


#: Common designs, every surface of which has an upper bound: the project, its wavelength (nm) and the utilization targets it meets (the
#: other targets are open for a reason that is not the bound: a rating's test conditions, a glass of unstated bulk loss).
DESIGNS = {
    "window": (lambda: _project(_laser((-50.0, 0.0, 0.0), (1.0, 0.0, 0.0)), _window("W", 0.0)), LAM, {"u-W"}),
    "antireflection-coated lens": (lambda: _fed_at(0.0), LAM, {"u-L"}),
    "antireflection-coated lens train": (lambda: _train(3), LAM, set()),
    "Mach-Zehnder": (_mach_zehnder, LAM, {"u-L", "u-B1", "u-M1", "u-M2"}),
    "cube splitter": (lambda: _catalog_solid("cube"), None, set()),
    "polarizing cube": (lambda: _catalog_solid("pbs"), None, set()),
    "penta prism": (lambda: _catalog_solid("penta"), None, set()),
    "focusing lens": (lambda: _example("focus"), 780.0, set()),
    "lens and fold mirror": (lambda: _example("folded"), 780.0, set()),
}


@pytest.mark.parametrize("name", DESIGNS)
def test_common_designs_keep_their_bounds_and_decisions(name, real_catalog_store, monkeypatch):
    """The all-orders lens enclosure can change the faint field and hence the depth of probing.
    No design in this table loses a finite bound or changes a notice or target decision."""
    build, wavelength, met = DESIGNS[name]
    project = build()
    rated = _rated(project, wavelength or project.components[0].source.wavelength_nm)
    result = run(rated)
    bounds = _bounds(result)
    assert bounds and all(bound is not None for bound in bounds.values())
    assert {t.target_id for t in result.targets if t.assessment.value == "MET"} == met
    monkeypatch.setattr(pipeline, "held_light", lambda *args: {})
    monkeypatch.setattr(closed_returns, "curved_returns", lambda sc: ())
    without = run(rated)
    original = _bounds(without)
    assert bounds.keys() == original.keys() and all(value is not None for value in original.values())
    assert _withheld(without) == _withheld(result)
    if not lens_bodies.lens_bodies(_scene(project)[0]):
        assert bounds == original
    assert [(t.target_id, t.assessment) for t in without.targets] == [(t.target_id, t.assessment) for t in result.targets]
