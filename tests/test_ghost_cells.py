"""The proof behind the ghost analysis's power bound (``os_optics.results.ghost_cells``): the bound covers all the light of a fast
lens, counted here ray by ray.

References computed here, independently of the Engine:

* a Monte Carlo of a biconvex singlet: rays drawn from the beam's Gaussian distribution, traced through two spheres written out
  below with each ray's own polarization and Fresnel coefficients, their power counted by the number of reflections;
* rays drawn at random inside each cell and traced through the surfaces one by one: every one has to stay within the radius and
  the angle the cell claims, and no surface a ray meets may be one its cell is said to miss.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from os_optics import builders as B
from os_optics.contracts import (
    EngineeringComponentSnapshot,
    PlaneSurface,
    ProjectSnapshot,
    RectangularAperture,
    RefractInteraction,
)
from os_optics.contracts.materials import ConstantIndexMaterial
from os_optics.contracts.request import ValidationRequest
from os_optics.errors.status import Status
from os_optics.local import run_optical_project
from os_optics.math.vectors import dot, norm, normalize
from os_optics.optics.gaussian import GState
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.surfaces import reflect_dir, refract
from os_optics.optics.surfaces.geometry import intersect
from os_optics.results import ghost_cells as cells_of
from os_optics.results import load_run
from os_optics.results.ghost_trace import GhostTracer
from os_optics.scene.lower import lower_scene
from os_optics.scene.model import ApertureG
from test_ghosts import LINE, NBK7, _ghost_project, _nbk7, _prescription

WL = 587.5618
RADIUS, THICKNESS, SEMI, MOUNT = 31.0, 7.0, 10.0, 10.5  # a biconvex N-BK7 singlet of f / 1.5
EPS = 1e-9


def _run(text: str, waist_mm: float, **kwargs):
    return load_run(run_optical_project(_ghost_project(text, waist_mm=waist_mm, **kwargs)))


# ------------------------------------------------------------------------------------------------- a ray count of the singlet


def _sphere(o, d, center_x, sign):
    """The hit of rays with the sphere about ``(center_x, 0, 0)``: ``sign`` -1 the face toward -x, +1 the one toward +x."""
    rel = o - np.array([center_x, 0.0, 0.0])
    b = np.sum(rel * d, axis=1)
    disc = b * b - (np.sum(rel * rel, axis=1) - RADIUS * RADIUS)
    root = np.sqrt(np.maximum(disc, 0.0))
    for t in (-b - root, -b + root):
        p = o + t[:, None] * d
        good = (disc > 0.0) & (t > 1e-9) & (np.sign(p[:, 0] - center_x) == sign)
        if good.mean() > 0.5:
            return p, (p - np.array([center_x, 0.0, 0.0])) / RADIUS, good
    raise AssertionError("no face ahead")


def _fresnel(d, normal, field, n1, n2):
    """Reflectance, and the directions and fields behind, of rays with the unit complex fields ``field``."""
    n = np.where((np.sum(d * normal, axis=1) > 0.0)[:, None], -normal, normal)
    ci = -np.sum(d * n, axis=1)
    st = n1 / n2 * np.sqrt(np.maximum(1.0 - ci * ci, 0.0))
    ct = np.sqrt((1.0 - st * st).astype(complex))
    s = np.cross(d, n)
    length = np.linalg.norm(s, axis=1)
    s = np.where((length > 1e-12)[:, None], s / np.maximum(length, 1e-300)[:, None], np.array([0.0, 1.0, 0.0]))
    rs, rp = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct), (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    ts, tp = 1.0 + rs, n1 / n2 * (1.0 + rp)
    back = d + 2.0 * ci[:, None] * n
    on = n1 / n2 * d + (n1 / n2 * ci - ct.real)[:, None] * n
    es, ep = np.sum(field * s, axis=1), np.sum(field * np.cross(d, s), axis=1)

    def out(direction, a, b):
        e = (a * es)[:, None] * s + (b * ep)[:, None] * np.cross(direction, s)
        size = np.sqrt(np.sum(np.abs(e) ** 2, axis=1))
        return e / np.maximum(size, 1e-300)[:, None], size * size

    e_back, reflectance = out(back, rs, rp)
    e_on, _ = out(on / np.linalg.norm(on, axis=1)[:, None], ts, tp)
    return np.where(st >= 1.0, 1.0, reflectance), back, e_back, on / np.linalg.norm(on, axis=1)[:, None], e_on


def _counted(waist: float, bounces: int, rays: int = 40000) -> tuple[float, list[float]]:
    """(the power that passes beside the lens, the power reflected at each ray's ``k``-th reflection inside it, k = 1, 2, ...),
    relative to a collimated beam's of the radius ``waist``."""
    rng = np.random.default_rng(33)
    y, z = rng.normal(0.0, waist / 2.0, (2, rays))
    beside = float(np.mean(y * y + z * z > MOUNT * MOUNT))
    inside = y * y + z * z < SEMI * SEMI
    o = np.stack([np.full(rays, -50.0), y, z], axis=1)[inside]
    d = np.tile([1.0, 0.0, 0.0], (o.shape[0], 1))
    field = np.tile([0.0, 1.0, 0.0], (o.shape[0], 1)).astype(complex)
    power = np.full(o.shape[0], 1.0 / rays)
    n_glass = _nbk7(WL)
    p, normal, _ = _sphere(o, d, RADIUS, -1.0)
    r, _, _, d, field = _fresnel(d, normal, field, 1.0, n_glass)
    born = []  # (the front face's own reflection leaves for good)
    power, o, face = power * (1.0 - r), p, 1.0
    for _ in range(bounces):
        p, normal, good = _sphere(o, d, RADIUS if face < 0.0 else THICKNESS - RADIUS, face)
        good &= p[:, 1] ** 2 + p[:, 2] ** 2 < SEMI * SEMI  # (beyond, the light meets the lens's edge)
        p, normal, d, field, power = p[good], normal[good], d[good], field[good], power[good]
        r, d, field, _, _ = _fresnel(d, normal, field, n_glass, 1.0)
        born.append(float(np.sum(power * r)))
        power, o, face = power * r, p, -face
    return beside, born


@pytest.fixture(scope="module", params=(5.0, 7.0))
def fast(request):
    """A singlet of f / 1.5 whose Gaussian beam is not valid at its faces (the beam's waist radius in mm)."""
    return request.param, _run(_prescription(RADIUS, -RADIUS, THICKNESS, 27.0, SEMI), request.param)


def _upper(doc, line: str = LINE) -> float:
    q = doc.quantity(line + "unlisted_power_upper_relative_to_line")
    assert q.interval.kind.value == "PROVEN" and doc.completeness.proven
    assert q.value <= q.interval.upper
    return float(q.interval.upper)


def test_the_bound_of_a_fast_singlet_is_proven_and_covers_every_ray(fast):
    waist, results = fast
    primary = next(p for p in results.result.paths if p.path_id == LINE[:-1])
    assert primary.segments[-1].beam_radius_start_mm is None  # (its Gaussian model is not valid behind the lens)
    beside, born = _counted(waist, 5)
    for order in (1, 2, 3, 4):
        doc = results.ghosts("image", {"max_bounce_order": order, "max_listed": 100, "convergence": False})
        assert doc.arrays[LINE + "completeness"]["ghost_surface_meetings_with_sampled_angles"] == 0
        # the light beside the lens and every reflection beyond the bounce order: the bound lies above them, far below the input
        assert beside + born[order] <= _upper(doc) < 0.1


def test_what_a_wider_enumeration_finds_stays_below_the_narrower_ones_bound(fast):
    _waist, results = fast
    requests = [{"max_bounce_order": order, "max_listed": listed, "convergence": False}
                for order, listed in ((1, 1), (1, 100), (2, 2), (2, 100), (3, 100), (4, 100))]
    docs = [results.ghosts("image", request) for request in requests]
    bounds = [_upper(doc) for doc in docs]
    assert bounds[1] <= bounds[0] and bounds[3] <= bounds[2] and bounds[1] >= bounds[3] >= bounds[4] >= bounds[5]
    for i, narrow in enumerate(docs):
        known = {tuple(row["bounce_surfaces"]) for row in narrow.arrays[LINE + "ghosts"]}
        for wide in docs[i + 1:]:
            if not known <= {tuple(row["bounce_surfaces"]) for row in wide.arrays[LINE + "ghosts"]}:
                continue  # (its own list is cut short: it leaves out a ghost the narrower one lists)
            rows = [row for row in wide.arrays[LINE + "ghosts"] if tuple(row["bounce_surfaces"]) not in known]
            ends = [float(wide.quantity(f"{LINE}{row['path_id']}.{'end_' if row['direction'] == 'BACKWARD' else ''}power_relative_to_line").value)
                    for row in rows]
            rest = float(wide.quantity(LINE + "unlisted_power_upper_relative_to_line").value)
            assert math.fsum([*ends, rest]) <= bounds[i] * (1.0 + EPS)


# ------------------------------------------------------------------------------------------------- the cells hold their rays


def _scene(text: str):
    results = _run(text, 3.0)
    validated = ValidationRequest.model_validate(results.request)
    cfg = validated.configuration.numerical
    scene, _ = lower_scene(validated.project, cfg, MaterialLibrary(validated.project.materials, cfg))
    return {s.surface_id: s for s in scene.surfaces}, cfg


def _aspheric() -> str:
    return "\n".join(line.replace("STANDARD", "EVENASPH").replace(",,,,,,yes", ",-0.8,2e-5,-1e-8,,,yes") if line.startswith("1,") else
                     line.replace("STANDARD", "EVENASPH").replace(",,,,,,", ",-1.5,-1e-5,,,,") if line.startswith("2,") else line
                     for line in _prescription(RADIUS, -RADIUS, THICKNESS, 27.0, SEMI).split("\n"))


def _turned(rng, d, angle):
    """Directions at the angles ``angle`` from ``d``, on random sides."""
    side = np.cross(d, normalize(rng.normal(size=d.shape), 0.0)[0])
    side, _ = normalize(side, 0.0)
    return np.cos(angle)[:, None] * d + np.sin(angle)[:, None] * side


def _drawn(rng, cells):
    """A ray inside each cell: a point within ``a`` of the centre's, a direction within ``b``."""
    count = cells.a.size
    offset = normalize(rng.normal(size=(count, 3)), 0.0)[0] * (cells.a * rng.random(count) ** 0.3)[:, None]
    d = _turned(rng, cells.d, np.minimum(cells.b, 1.0) * rng.random(count) ** 0.3)
    return cells.o + offset, d


def _beam(waist_mm: float, z_mm: float):
    axis = np.array([1.0, 0.0, 0.0])
    q = complex(z_mm, math.pi * waist_mm * waist_mm / (WL * 1e-6))
    return axis, GState(True, Status.PASS, None, "", WL, 1.0, q, q, 1.0, 1.0, np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))


@pytest.mark.parametrize("text", (_prescription(RADIUS, -RADIUS, THICKNESS, 27.0, SEMI), _aspheric()), ids=("spheres", "aspheres"))
@pytest.mark.parametrize("waist_mm, z_mm", ((4.0, 0.0), (0.0008, 10.0)), ids=("collimated", "diverging"))
def test_a_ray_of_a_cell_stays_in_it_through_the_lens(text, waist_mm, z_mm):
    surfaces, cfg = _scene(text)
    front, rear = surfaces["LENS/L1-S1"], surfaces["LENS/L1-S2"]
    n = _nbk7(WL)
    axis, state = _beam(waist_mm, z_mm)
    vertex = float(intersect(front, np.array([[-300.0, 0.0, 0.0]]), axis[None, :], cfg).t[0]) - 300.0
    start = np.array([vertex - 5.0, 0.0, 0.0])
    cells = cells_of.seed(cells_of.whole(1.0), start, axis, state, 5.0, None)
    assert cells.total_W == pytest.approx(1.0 - math.exp(-2.0 * cells_of.REACH ** 2), rel=1e-12)
    rng = np.random.default_rng(5)
    repeat = np.repeat(np.arange(cells.a.size), 4)
    rays = [np.take(getattr(cells, name), repeat, axis=0) for name in ("o", "d", "a", "b", "power_W", "share")]
    cells = cells_of.LightCells(*rays, None)
    o, d = _drawn(rng, cells)
    held = 0
    # in through the front face, reflected at the rear and the front face, out at the rear face
    for surf, n1, n2, turn in ((front, 1.0, n, False), (rear, n, 1.0, True), (front, n, 1.0, True), (rear, n, 1.0, False)):
        met = cells_of.meet(cells, surf, cfg)
        h = intersect(surf, o, d, cfg)
        both = met.placed & np.isfinite(h.t)
        assert (norm(h.point - met.point)[both] <= met.e[both] + EPS).all()
        assert (np.arccos(np.minimum(dot(h.normal, met.normal), 1.0))[both] <= met.psi[both] + 1e-7).all()
        aoi, centre = (np.arccos(np.minimum(np.abs(dot(v, w)), 1.0)) for v, w in ((d, h.normal), (cells.d, met.normal)))
        assert (np.abs(aoi - centre)[both] <= (cells.b + met.psi)[both] + 1e-7).all()
        if turn:
            out, holds = cells_of.reflected(cells, met, surf, cfg), np.ones(both.shape, dtype=bool)
            d = reflect_dir(d, h.normal, cfg.zero_vector_tol)[0]
        else:
            out, holds = cells_of.refracted(cells, met, surf, n1, n2, cfg)
            d = refract(d, h.normal, n1, n2, cfg.zero_vector_tol).d_out
        both &= holds
        assert (np.arccos(np.minimum(dot(d, out.d), 1.0))[both] <= out.b[both] + 1e-7).all()
        # the ray starts no farther behind the centre's start, along it, than the cell says
        assert (dot(h.point - met.point, out.d)[both] >= -out.back[both] - EPS).all()
        out.keep(both)
        cells, o, d, held = out, h.point[both], d[both], int(both.sum())
    assert held > repeat.size // 4


@pytest.mark.parametrize("text", (_prescription(RADIUS, -RADIUS, THICKNESS, 27.0, SEMI), _aspheric(), _prescription(None, 12.0, 2.0, 27.0, SEMI)),
                         ids=("spheres", "aspheres", "plane and deep sphere"))
def test_no_ray_meets_a_surface_its_cell_is_said_to_miss(text):
    surfaces, cfg = _scene(text)
    rng = np.random.default_rng(7)
    count = 20000
    for surf in (surfaces["LENS/L1-S1"], surfaces["LENS/L1-S2"]):
        vertex = float(intersect(surf, np.array([[-300.0, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]), cfg).t[0]) - 300.0
        o = np.array([vertex, 0.0, 0.0]) + rng.uniform(-1.0, 1.0, (count, 3)) * np.array([12.0, 14.0, 14.0])
        d = _turned(rng, np.tile([1.0, 0.0, 0.0], (count, 1)) * rng.choice([-1.0, 1.0], count)[:, None], rng.uniform(0.0, 1.5, count))
        length = rng.uniform(0.0, 30.0, count)
        cells = cells_of.LightCells(o, d, rng.uniform(0.0, 0.5, count), rng.uniform(0.0, 0.1, count), np.ones(count), np.ones(count))
        flagged = cells_of.may_meet(cells, surf, length, cfg)
        for _ in range(8):
            ray_o, ray_d = _drawn(rng, cells)
            h = intersect(surf, ray_o, ray_d, cfg)
            meets = np.isfinite(h.t) & h.inside & (dot(h.point - o, d) <= length)
            assert flagged[meets].all()
        assert 0.02 < flagged.mean() < 0.6  # (neither all of them nor none)


def test_no_ray_returns_to_the_surface_its_cell_is_said_to_leave():
    rng = np.random.default_rng(9)
    for text in (_prescription(None, 12.0, 2.0, 27.0, SEMI), _aspheric()):
        surfaces, cfg = _scene(text)
        surf = surfaces["LENS/L1-S2"]
        count = 20000
        o = np.stack([np.full(count, -300.0), *rng.uniform(-7.0, 7.0, (2, count))], axis=1)
        start = intersect(surf, o, np.tile([1.0, 0.0, 0.0], (count, 1)), cfg)
        d = _turned(rng, np.tile([1.0, 0.0, 0.0], (count, 1)) * rng.choice([-1.0, 1.0], count)[:, None], rng.uniform(0.0, 1.5, count))
        leaves = np.abs(dot(d, start.normal)) > 0.05
        cells = cells_of.LightCells(start.point[leaves], d[leaves], np.full(int(leaves.sum()), 1e-6), np.full(int(leaves.sum()), 1e-3),
                                    np.ones(int(leaves.sum())), np.ones(int(leaves.sum())), surf)
        flagged = cells_of.may_return(cells)
        h = intersect(surf, cells.o + 1e-6 * cells.d, cells.d, cfg)
        returns = np.isfinite(h.t) & h.inside & (h.t > 1e-3)
        assert flagged[returns].all() and not flagged.all()


def test_a_cell_beside_a_sphere_is_said_to_miss_it_only_where_its_widest_ray_does():
    """Rays turned toward the sphere: beyond the point nearest its centre they come closer still than there."""
    surfaces, cfg = _scene(_prescription(None, 12.0, 2.0, 27.0, SEMI))
    surf = next(s for s in surfaces.values() if s.geometry == "sphere")
    rng = np.random.default_rng(4)
    count = 200000
    b, a = rng.uniform(0.02, 0.35, count), rng.uniform(0.0, 0.3, count)
    d = normalize(rng.normal(size=(count, 3)), 0.0)[0]
    side = normalize(np.cross(d, rng.normal(size=(count, 3))), 0.0)[0]
    before = rng.uniform(0.0, 3.0 * surf.radius, count)
    offset = surf.radius + a + before * b + rng.uniform(0.0, 1.0, count)
    o = surf.center + offset[:, None] * side - before[:, None] * d
    flagged = cells_of.may_meet(cells_of.LightCells(o, d, a, b, np.ones(count), np.ones(count)), surf, np.full(count, np.inf), cfg)
    h = intersect(surf, o - a[:, None] * side, np.cos(b)[:, None] * d - np.sin(b)[:, None] * side, cfg)
    meets = np.isfinite(h.t) & h.inside
    assert meets.sum() > 100 and flagged[meets].all()


def test_a_cell_met_near_the_equator_of_a_sphere_that_reaches_past_its_radius_is_not_said_to_end_on_it():
    """The singlet's front face (R 31 mm) given a reach of 31.3 mm (clear aperture 30.8 mm, mount ring 0.5 mm), which the contract
    allows: its cap ends at the equator. Cells coming sideways whose centre rays meet it a little above the equator have rays that
    meet the whole sphere below it, miss the cap and go on; where a cell is said to end on the face, or its leg to end within a
    length, every ray drawn inside it meets the face within that length."""
    surfaces, cfg = _scene(_prescription(RADIUS, -RADIUS, THICKNESS, 27.0, SEMI))
    surf = replace(surfaces["LENS/L1-S1"], aperture_radius=30.8, mount_margin=0.5)
    assert surf.aperture_radius + surf.mount_margin > surf.radius
    axis = surf.cap_axis
    side = normalize(np.cross(axis, [0.0, 0.0, 1.0])[None, :], 0.0)[0][0]
    heights = np.array([0.05, 0.1, 0.15, 1.0, 3.0])
    point = surf.center + heights[:, None] * axis - np.sqrt(surf.radius ** 2 - heights ** 2)[:, None] * side
    count = heights.size
    cells = cells_of.LightCells(point - 5.0 * side, np.tile(side, (count, 1)), np.full(count, 0.2), np.zeros(count), np.ones(count),
                                np.ones(count), None)
    met = cells_of.meet(cells, surf, cfg)
    assert met.placed.all()
    e = np.where(met.placed, met.e, 0.0)
    ending = met.placed & (met.support_room >= e)
    length = np.where(met.placed, met.t + met.advance, np.inf)
    rng = np.random.default_rng(31)
    rays = 20000
    for row in range(count):
        o, d = _drawn(rng, cells.rows(np.full(rays, row)))
        h = intersect(surf, o, d, cfg)
        within = np.isfinite(h.t) & (dot(h.point - cells.o[row], np.broadcast_to(cells.d[row], d.shape)) <= length[row] + EPS)
        if ending[row] or np.isfinite(length[row]):
            assert within.all(), (heights[row], int((~within).sum()))
        else:
            assert not within.all()  # (some rays do miss the cap: the case is not vacuous)
    # (higher up, the cells end on the face as before)
    assert not ending[:3].any() and ending[3:].all() and np.isfinite(length[3:]).all()


# ------------------------------------------------------------------------------------------- light that leaves the chief ray's path


def _light_not_followed(components, observation, materials=(), order: int = 1):
    """A ghost trace's (bound on the light not on its paths over the source's power, tracer)."""
    request = ValidationRequest(project=ProjectSnapshot(name="t", components=tuple(components), observations=(observation,), materials=tuple(materials)))
    cfg = request.configuration.numerical
    library = MaterialLibrary(request.project.materials, cfg)
    scene, _ = lower_scene(request.project, cfg, library)
    (src,) = scene.sources
    tracer = GhostTracer(scene, library, cfg, max_order=order, floor_W={(src.source_id, 0): 0.0})
    tracer.run()
    return tracer.rest(src.source_id, 0, set())[1] / src.power_W, tracer


def _laser(**kwargs):
    return B.laser("L", **{"wavelength_nm": 633.0, "waist_radius_mm": 4.0, "position": (-20.0, 0.0, 0.0), **kwargs})


def _glass(**kwargs):
    return ConstantIndexMaterial(material_id="g", valid_wavelength_nm=(400.0, 900.0), refractive_index=1.5,
                                 **{"absorption_coefficient_per_mm": 0.0, **kwargs})


def test_joint_bound_counts_overlapping_mirror_shadows_once():
    """Two mirrors beside the axis, with a wide stop between them to separate the two legs.
    One shadow lies entirely in the same cells as the other. Moving it across the axis
    puts it in disjoint cells, so both mirrors must contribute their full bounds."""
    first = B.mirror("M", position=(-5.0, 7.0, 0.0), normal=(-1.0, 0.0, 0.0), clear_radius_mm=4.0)
    stop = B.aperture_stop("S", position=(0.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), radius_mm=30.0)
    detector = B.observation_plane("image", position=(20.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0), absorbing=True)
    beam = [_laser(power_W=1.0), first, stop]
    single, _ = _light_not_followed(beam, detector)
    assert 0.05 < single < 0.1
    for side in (1, -1):
        second = B.mirror("N", position=(5.0, side * 7.0, 0.0), normal=(-1.0, 0.0, 0.0), clear_radius_mm=4.0)
        joint, tracer = _light_not_followed([*beam, second], detector)
        assert [piece.power_upper_W for piece in tracer.unfollowed] == pytest.approx([single, single])
        assert joint == pytest.approx(single if side == 1 else 2.0 * single)


@pytest.mark.parametrize("end", ("stop", "detector"))
def test_light_a_mirror_takes_before_the_surface_the_path_ends_at_is_counted(end):
    """A mirror beside the chief ray sends part of the beam elsewhere: without it that light would meet the plate of a stop, or
    a detector, and end there."""
    centre, tilt, radius = 7.0, 0.8, 4.0
    mirror = B.mirror("M", position=(-5.0, centre, 0.0), normal=(-tilt, -0.6, 0.0), clear_radius_mm=radius)
    stop = [B.aperture_stop("S", position=(5.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), radius_mm=2.0)] if end == "stop" else []
    bound, _ = _light_not_followed([_laser(), mirror, *stop],
                                   B.observation_plane("image", position=(60.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0), absorbing=end == "detector"))
    y, z = np.random.default_rng(6).normal(0.0, 2.0, (2, 400000))
    turned = float(np.mean(((y - centre) / tilt) ** 2 + z * z < radius * radius))
    assert 0.015 < turned <= bound < 0.1


def test_light_that_meets_another_face_of_its_prism_first_is_counted():
    """A right-angle prism and a diverging beam: the chief ray is reflected at the hypotenuse, rays below it leave through the
    exit face straight from the entrance face."""
    s = math.sqrt(0.5)

    def face(name, origin, normal, half_mm):
        return PlaneSurface(surface_id=name, origin_mm=origin, normal=normal, aperture=RectangularAperture(half_width_mm=half_mm, half_height_mm=half_mm),
                            mount_margin_mm=0.0, medium_positive="air", medium_negative="g", interaction=RefractInteraction())

    prism = EngineeringComponentSnapshot(instance_id="P", role="prism", pose=B._pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)), surfaces=(
        face("in", (0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 10.0), face("hyp", (10.0, 0.0, 0.0), (s, 0.0, s), 10.0 / s),
        face("out", (10.0, 0.0, -10.0), (0.0, 0.0, -1.0), 10.0)))
    waist, start, height, n = 0.0012, 3.0, -8.0, 1.5
    bound, _ = _light_not_followed([_laser(waist_radius_mm=waist, position=(-start, 0.0, height)), prism],
                                   B.observation_plane("image", position=(60.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0)), [_glass()])
    ty, tz = np.random.default_rng(8).normal(0.0, 0.5 * 633e-6 / (math.pi * waist), (2, 400000))
    y, z = start * ty, height + start * tz
    slope = np.sqrt(1.0 + ty * ty + tz * tz)
    inside = tz / slope / n / np.sqrt(1.0 - (ty * ty + tz * tz) / (slope * n) ** 2)  # (the slope dz/dx in the glass)
    x = np.where(inside < 0.0, (-10.0 - z) / np.minimum(inside, -1e-300), np.inf)  # (where it meets the exit face; the hypotenuse is at x = 10 - z)
    direct = (np.abs(y) < 10.0) & (np.abs(z) < 10.0) & (x < 20.0)
    # (no face reflects more than 0.2 at the angles of these rays)
    assert 0.8 * float(np.mean(direct)) > 0.02 and 0.8 * float(np.mean(direct)) <= bound


def test_scattered_light_is_bounded_over_each_cells_own_way_through_the_glass():
    """A biconcave lens: light away from its axis crosses more glass than the chief ray and loses more to scattering."""
    mu, radius, thickness, waist = 0.1, 12.0, 2.0, 4.0
    lens = B.singlet_lens("A", r1_mm=-radius, r2_mm=radius, thickness_mm=thickness, clear_radius_mm=9.5, material="g", position=(0.0, 0.0, 0.0))
    _, tracer = _light_not_followed([_laser(waist_radius_mm=waist), lens], B.observation_plane("image", position=(60.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0)),
                                    [_glass(scattering_coefficient_per_mm=mu)])
    scattered = sum(u.power_upper_W for u in tracer.unfollowed if u.reason == "SCATTERED" and u.path_id == "L#0") / B.DEFAULT_LASER_POWER_W
    # the light of a ray at the height h that crosses at least the glass over h: 2 (R - sqrt(R^2 - h^2)) more than the centre
    # (it goes away from the axis), less the 9 % the front face reflects at most there
    rho = np.sqrt(np.sum(np.random.default_rng(12).normal(0.0, 0.5 * waist, (2, 400000)) ** 2, axis=0))
    rho = rho[rho < 8.0]
    way = thickness + 2.0 * (radius - np.sqrt(radius * radius - rho * rho))
    assert 1.1 * (1.0 - math.exp(-mu * thickness)) < 0.91 * float(np.sum(1.0 - np.exp(-mu * way))) / 400000 <= scattered


# ------------------------------------------------------------------------------------------------- faces close behind each other


def _pair(gap: float = 0.25, semi: float = 10.0) -> str:
    """A plano-convex N-BK7 lens (rear R -20 mm, 5 mm thick) ``gap`` before a convex-plano one (front R 60 mm, 4 mm thick)."""
    rows = [("first front", "inf", "5", "N-BK7"), ("first rear", "-20", f"{gap}", ""), ("second front", "60", "4", "N-BK7"),
            ("second rear", "inf", "30", "")]
    return "\n".join([
        "#! format = csv-surface-table/1", "#! name = air-spaced pair", "#! units = mm", "[surfaces]",
        "surface,type,comment,radius,thickness,material,semi_diameter,mech_semi_diameter,conic,a4,a6,a8,cylinder_axis,stop",
        "OBJ,STANDARD,object at infinity,inf,inf,,,,,,,,,",
        *(f"{i},STANDARD,{name},{radius},{thick},{glass},{semi},{semi + 0.5},,,,,,{'yes' if i == 1 else ''}"
          for i, (name, radius, thick, glass) in enumerate(rows, start=1)),
        "IMA,STANDARD,image plane,,,,,,,,,,,", "", "[materials]", "name,kind,b1,b2,b3,c1,c2,c3,min_nm,max_nm,display_name",
        "N-BK7,SELLMEIER," + ",".join(str(v) for v in NBK7) + ",300,2500,N-BK7 (fixture Sellmeier)", ""])


def _third_reflections(first_vertex: float, waist: float, semi: float = 10.0, rays: int = 40000) -> float:
    """The power the faces of ``_pair()`` reflect at each ray's third reflection, relative to a collimated beam's of the radius
    ``waist``: rays of the beam's Gaussian distribution, every reflection history followed face by face, each ray with its own
    polarization and Fresnel coefficients; light beyond a clear aperture is dropped."""
    vertices = first_vertex + np.array([0.0, 5.0, 5.25, 9.25])
    radii = (None, -20.0, 60.0, None)
    n_glass = _nbk7(WL)
    index = (1.0, n_glass, 1.0, n_glass, 1.0)  # (before the first face, between the faces, behind the last)
    rng = np.random.default_rng(34)
    y, z = rng.normal(0.0, waist / 2.0, (2, rays))
    o = np.stack([np.full(rays, first_vertex - 10.0), y, z], axis=1)
    d = np.tile([1.0, 0.0, 0.0], (rays, 1))
    field = np.tile([0.0, 1.0, 0.0], (rays, 1)).astype(complex)
    # (rays, their power, the medium they are in, the way they go, the reflections they made)
    histories, total = [(o, d, field, np.full(rays, 1.0 / rays), 0, 1, 0)], 0.0
    while histories:
        o, d, field, power, medium, way, bounces = histories.pop()
        face = medium if way > 0 else medium - 1
        if not 0 <= face < 4 or not o.shape[0]:
            continue
        if radii[face] is None:
            t = (vertices[face] - o[:, 0]) / d[:, 0]
            p, normal = o + t[:, None] * d, np.tile([1.0, 0.0, 0.0], (o.shape[0], 1))
        else:
            centre = np.array([vertices[face] + radii[face], 0.0, 0.0])
            rel = o - centre
            b = np.sum(rel * d, axis=1)
            root = np.sqrt(np.maximum(b * b - (np.sum(rel * rel, axis=1) - radii[face] ** 2), 0.0))
            t = np.where(np.sign(o[:, 0] + (-b - root) * d[:, 0] - centre[0]) == -np.sign(radii[face]), -b - root, -b + root)
            p = o + t[:, None] * d
            normal = (p - centre) / abs(radii[face])
        inside = p[:, 1] ** 2 + p[:, 2] ** 2 < semi * semi
        p, normal, d, field, power = p[inside], normal[inside], d[inside], field[inside], power[inside]
        r, back, e_back, on, e_on = _fresnel(d, normal, field, index[medium], index[medium + way])
        if bounces == 2:  # (the third reflection is counted; the light it does not reflect goes on)
            total += float(np.sum(power * r))
        else:
            histories.append((p, back, e_back, power * r, medium, -way, bounces + 1))
        histories.append((p, on, e_on, power * (1.0 - r), medium + way, way, bounces))
    return total


def test_light_starting_on_a_face_is_not_said_to_meet_the_face_close_behind_it():
    """The light inside the second lens starts on its front face and ends on its rear face, so it cannot meet the first lens's rear
    face, 0.25 mm behind at the vertices and farther away beyond, though its cells are wider than that gap: the bound lies above
    the light a ray count finds born at the third reflection, and within 1.3 times of it (2.1 times while every such cell was
    counted whole)."""
    waist = 2.5
    results = _run(_pair(), waist)
    surfaces, _cfg = _scene(_pair())
    first = float(surfaces["LENS/L1-S1"].origin[0])
    doc = results.ghosts("image", {"max_bounce_order": 2, "max_listed": 100, "convergence": False})
    assert {row["bounce_order"] for row in doc.arrays[LINE + "ghosts"]} == {1, 2}
    born = _third_reflections(first, waist)
    assert 5e-4 < born <= _upper(doc) <= 1.3 * born


def test_the_span_of_a_face_along_an_axis_holds_every_point_of_its_support():
    """Points on spheres, aspheres and planes, out to their mount rings, projected on their own axes and on axes turned up to 90 deg
    from them, about points off the face."""
    rng = np.random.default_rng(13)
    for text in (_prescription(RADIUS, -RADIUS, THICKNESS, 27.0, SEMI), _aspheric(), _prescription(None, 12.0, 2.0, 27.0, SEMI), _pair()):
        surfaces, cfg = _scene(text)
        for surf in surfaces.values():
            if surf.interaction.kind == "observe":
                continue
            reach = cells_of._reach(surf)
            count = 4000
            rho, phi = reach * np.sqrt(rng.random(count)) * (1.0 - 1e-9), rng.uniform(0.0, 2.0 * math.pi, count)
            rho[:200] = reach * (1.0 - 1e-9)  # (the rim)
            o = np.stack([np.full(count, -300.0), rho * np.cos(phi), rho * np.sin(phi)], axis=1)
            h = intersect(surf, o, np.tile([1.0, 0.0, 0.0], (count, 1)), cfg)
            points = h.point[np.isfinite(h.t)]
            assert points.shape[0] > count // 2
            own = surf.cap_axis if surf.geometry == "sphere" else surf.normal
            for k in range(12):
                turn = 0.0 if k == 0 else (0.5 * math.pi if k == 1 else rng.uniform(0.0, 0.5 * math.pi))
                axis = _turned(rng, own[None, :], np.array([turn]))[0] * rng.choice([-1.0, 1.0])
                anchor = rng.uniform(-20.0, 20.0, 3)
                low, high = cells_of._span(surf, anchor, axis, cfg)
                along = dot(points - anchor, np.broadcast_to(axis, points.shape))
                assert low <= along.min() and along.max() <= high
                if k == 0 and surf.geometry != "sag":  # (on its own axis it is no wider than the face's own extent there)
                    assert high - low <= along.max() - along.min() + 1e-3

def _rotated(surf, turn: np.ndarray, pivot: np.ndarray):
    """``surf`` turned by the rotation matrix ``turn`` about ``pivot``."""
    point, way = (lambda p: pivot + turn @ (p - pivot)), (lambda v: turn @ v)
    return replace(surf, origin=point(surf.origin), normal=way(surf.normal), u_axis=way(surf.u_axis), v_axis=way(surf.v_axis),
                   center=point(surf.center), cap_axis=way(surf.cap_axis))


def test_the_span_of_a_face_tilted_a_hair_from_the_axis_holds_every_point_of_its_support():
    """Faces tilted 1e-10 to 1e-5 rad from the axis they are projected on (two faces of a lens a hair out of parallel): the cosine
    of such a tilt rounds to 1, so the sine has to come from the axes themselves, not from it; a mount ring 10.5 mm out moves by
    up to 1e-4 mm along the axis."""
    rng = np.random.default_rng(17)
    for text in (_prescription(RADIUS, -RADIUS, THICKNESS, 27.0, SEMI), _aspheric(), _pair()):
        surfaces, cfg = _scene(text)
        for surf in surfaces.values():
            if surf.interaction.kind == "observe":
                continue
            reach = cells_of._reach(surf)
            count = 2000
            phi = rng.uniform(0.0, 2.0 * math.pi, count)
            rho = reach * (1.0 - 1e-12) * np.where(np.arange(count) < count // 2, 1.0, np.sqrt(rng.random(count)))
            o = np.stack([np.full(count, -300.0), rho * np.cos(phi), rho * np.sin(phi)], axis=1)
            h = intersect(surf, o, np.tile([1.0, 0.0, 0.0], (count, 1)), cfg)
            found = h.point[np.isfinite(h.t)]
            assert found.shape[0] > count // 2
            for tilt in (1e-10, 1e-9, 3e-9, 1e-8, 1e-7, 1e-6, 1e-5):
                c, s = math.cos(tilt), math.sin(tilt)
                about = rng.uniform(0.0, 2.0 * math.pi)  # (the tilt about an axis at this angle in the y-z plane)
                k = np.array([0.0, math.cos(about), math.sin(about)])
                cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
                turn = c * np.eye(3) + s * cross + (1.0 - c) * np.outer(k, k)
                pivot = rng.uniform(-5.0, 5.0, 3)
                tilted = _rotated(surf, turn, pivot)
                points = pivot + (found - pivot) @ turn.T
                for axis in (np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])):
                    anchor = rng.uniform(-20.0, 20.0, 3)
                    low, high = cells_of._span(tilted, anchor, axis, cfg)
                    along = dot(points - anchor, np.broadcast_to(axis, points.shape))
                    assert low <= along.min() and along.max() <= high, (surf.surface_id, tilt)


def test_light_inside_a_lens_that_goes_beyond_the_face_ahead_is_not_cleared_by_where_that_face_ends():
    """A cell inside the first lens of the pair, starting on its flat front face and turned 0.5 rad outward, so that some of its
    rays pass beyond the rear face's mount ring and go on straight: those rays do not end on the rear face, so the rear face's
    span does not clear the plane beside the lens (0.5 mm beyond its ring) that some of them meet first, though the spans of both
    faces lie wholly below that plane along its axis."""
    surfaces, cfg = _scene(_pair())
    front, rear = surfaces["LENS/L1-S1"], surfaces["LENS/L1-S2"]
    x0 = float(front.origin[0])
    side = replace(front, surface_id="SIDE/S", owner_id="SIDE", origin=np.array([x0 + 3.0, 0.0, 11.0]), normal=np.array([0.0, 0.0, 1.0]),
                   u_axis=np.array([1.0, 0.0, 0.0]), v_axis=np.array([0.0, 1.0, 0.0]), aperture=ApertureG("circle", 10.0), mount_margin=0.0,
                   walls=(), profile_edge=None, flange_z=None, outline=None)
    turn = 0.5
    cells = cells_of.LightCells(np.array([[x0, 0.0, 6.5]]), np.array([[math.cos(turn), 0.0, math.sin(turn)]]), np.array([4.0]),
                                np.array([0.01]), np.array([1.0]), np.array([1.0]), front, on_start=True)
    met = cells_of.meet(cells, rear, cfg)
    ending = met.placed & (met.support_room >= np.where(met.placed, met.e, 0.0))
    length = np.where(met.placed, met.t + met.advance, np.inf)
    assert not ending[0]
    # rays drawn inside the cell, starting on the front face within its ring; the rear face (R -20 mm, its vertex 5 mm behind the
    # front's) written out here, its ring 10.5 mm from the axis
    count = 20000
    o, d = _drawn(np.random.default_rng(29), cells.rows(np.zeros(count, dtype=np.intp)))
    o[:, 0] = x0
    on_front = o[:, 1] ** 2 + o[:, 2] ** 2 <= MOUNT * MOUNT
    rel = o - np.array([x0 - 15.0, 0.0, 0.0])
    b = np.sum(rel * d, axis=1)
    out = -b + np.sqrt(b * b - (np.sum(rel * rel, axis=1) - 400.0))  # (from inside the sphere, the way out)
    exit_point = o + out[:, None] * d
    on_rear = exit_point[:, 1] ** 2 + exit_point[:, 2] ** 2 <= MOUNT * MOUNT
    t_side = (11.0 - o[:, 2]) / d[:, 2]
    hit = o + t_side[:, None] * d
    in_side = (hit[:, 0] - x0 - 3.0) ** 2 + hit[:, 1] ** 2 <= 100.0
    within = dot(hit - cells.o, np.broadcast_to(cells.d[0], hit.shape)) <= length[0]
    first = on_front & in_side & within & (~on_rear | (t_side < out))
    assert first.sum() > 20
    assert bool(cells_of.may_meet(cells, side, length, cfg, rear, ending)[0])
    # (were every ray to end on the rear face, the spans of the two faces would clear it)
    assert not bool(cells_of.may_meet(cells, side, length, cfg, rear, np.array([True]))[0])


def test_no_ray_of_a_cell_starting_on_a_face_meets_a_face_it_is_said_to_miss():
    """Cells and rays drawn inside them along a ghost of the pair: into the first lens, reflected at its rear face and at its front
    face, then out through both lenses. On every leg no ray meets a face before the one ahead where its cell is said not to, and
    behind the first face the light's start and end clear cells the rest of the bound would not. Taken to the face beyond the one
    ahead instead, every cell some ray of which meets that one first is said to."""
    surfaces, cfg = _scene(_pair())
    faces = [surfaces[f"LENS/L{k}"] for k in ("1-S1", "1-S2", "2-S1", "2-S2")]
    n = _nbk7(WL)
    axis, state = _beam(2.5, 0.0)
    start = np.array([float(faces[0].origin[0]) - 5.0, 0.0, 0.0])
    cells = cells_of.seed(cells_of.whole(1.0), start, axis, state, 5.0, None)
    repeat = np.repeat(np.arange(cells.a.size), 4)
    cells = cells_of.LightCells(*(np.take(getattr(cells, name), repeat, axis=0) for name in ("o", "d", "a", "b", "power_W", "share")))
    o, d = _drawn(np.random.default_rng(21), cells)
    cleared, crossing = 0, 0
    for k, (face, n1, n2, turn, beyond) in enumerate(((0, 1.0, n, False, 1), (1, n, 1.0, True, 2), (0, n, 1.0, True, None),
                                                      (1, n, 1.0, False, 2), (2, 1.0, n, False, 3), (3, n, 1.0, False, None))):
        surf = faces[face]
        if beyond is not None:
            far = cells_of.meet(cells, faces[beyond], cfg)
            flagged = cells_of.may_meet(cells, surf, np.where(far.placed, far.t + far.advance, np.inf), cfg, faces[beyond],
                                        far.placed & (far.support_room >= np.where(far.placed, far.e, 0.0)))
            h, past = intersect(surf, o, d, cfg), intersect(faces[beyond], o, d, cfg)
            first = np.isfinite(h.t) & h.inside & (h.t < past.t)
            crossing += int(first.sum())
            assert flagged[first].all()
        met = cells_of.meet(cells, surf, cfg)
        ending = met.placed & (met.support_room >= np.where(met.placed, met.e, 0.0))
        length = np.where(met.placed, met.t + met.advance, np.inf)
        ahead = intersect(surf, o, d, cfg)
        assert np.isfinite(ahead.t[ending]).all()
        for other in faces:
            if other is surf or other is cells.start:
                continue
            flagged = cells_of.may_meet(cells, other, length, cfg, surf, ending)
            if k:  # (without what its start and its end say)
                cleared += int((~flagged & cells_of.may_meet(replace(cells, on_start=False), other, length, cfg)).sum())
            h = intersect(other, o, d, cfg)
            meets = np.isfinite(h.t) & h.inside & np.isfinite(ahead.t) & (h.t < ahead.t) & met.placed
            assert flagged[meets].all()
        both = met.placed & np.isfinite(ahead.t)
        if turn:
            out = cells_of.reflected(cells, met, surf, cfg)
            d = reflect_dir(d, ahead.normal, cfg.zero_vector_tol)[0]
        else:
            out, holds = cells_of.refracted(cells, met, surf, n1, n2, cfg)
            both &= holds
            d = refract(d, ahead.normal, n1, n2, cfg.zero_vector_tol).d_out
        out.keep(both)
        cells, o, d = out, ahead.point[both], d[both]
    assert cleared > 1000 and crossing > 1000
