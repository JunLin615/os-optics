"""The far-surface culling changes no result (performance).

Each trace step needs the ray parameters of every surface (``Tracer._trace``'s ``times``) only to find, per ray, the nearest
surface that stops or turns it and, for the chief ray, the surfaces within ``ray_min_advance_mm`` of its next one. A sag
surface with even-asphere or axicon terms is solved by sampling and refining a root, the costly part of a step; its rays'
entries into the window that solver searches bound the parameters from below (``geometry.sag_entry_times``). The tracer
leaves such a surface uncomputed for a step when every live ray's bound lies beyond that ray's nearest exactly computed
physical surface (``Tracer._other_times``), completes the table where a reader leaves out a physical surface
(``Obstruction.obstruct``), and the crossing reuses the hits it computed (``Obstruction.hits``).
``Tracer._cull_far_surfaces = False`` computes every surface for every ray, as before.

Tested here: the bound itself on seeded surfaces and rays (rays on, behind and inside the surface, grazing it, missing its
support, through holes, retired ``inf`` / NaN rows); the extracted window has the bits of the implementation it replaced;
and whole runs bit for bit with and without the culling -- every ``TraceOutput`` of every tracer a run makes, the result
document, the ray paths and the evaluation's input hash -- over the fixture requests, the evaluation benchmark Projects and
seeded aspheric stacks (decentred and tilted lenses, axicons, cylinders, fold mirrors, small and absorbing planes, a plane
at a vertex, beams wider than the lenses, Fresnel ghosts and their probe traces), an obstruction in front of a culled
asphere, rated and holed aspheres, a two-variable surface's solver statistics, a beam that starts inside a sag window, a
ghost analysis; and that the culling does skip solves on a five-element aspheric lens.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from os_optics import EngineConfiguration, NumericalConfig, ValidationRequest, builders as B, validate
from os_optics.config import DEFAULT_NUMERICAL_CONFIG as CFG
from os_optics.contracts import (
    CircularAperture,
    ConstantIndexMaterial,
    EngineeringComponentSnapshot,
    MirrorInteraction,
    PowerRating,
    ProjectSnapshot,
    RectangularAperture,
    RefractInteraction,
    SagSurface,
    SphereSurface,
)
from os_optics.local import EvaluationSession
from os_optics.optics import apertures
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.rays import tracer as tracer_module
from os_optics.optics.rays.footprint.obstruction import Obstruction
from os_optics.optics.rays.tracer import Tracer
from os_optics.optics.surfaces import geometry
from os_optics.optics.surfaces import sag as sg
from os_optics.optics.surfaces.geometry import Hits, intersect, sag_entry_times
from os_optics.results.model import RunResults
from os_optics.scene.lower import lower_scene
from os_optics.validation.ray_paths import ray_paths_document, validate_with_ray_paths

ROOT = Path(__file__).resolve().parents[1]
REQUESTS = sorted((ROOT / "tests" / "fixtures" / "requests").glob("*.json"))
BENCHMARKS = sorted((ROOT / "benchmarks" / "evaluation").glob("*/project.json"))
X, Y, Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
GLASS = ConstantIndexMaterial(material_id="glass", valid_wavelength_nm=(300.0, 2000.0), refractive_index=1.5168)
FLINT = ConstantIndexMaterial(material_id="flint", valid_wavelength_nm=(300.0, 2000.0), refractive_index=1.62)
FIXTURE = "test fixture rating, not product data"


# ------------------------------------------------------------------------------------------------------------- A/B runs
def _differs(a, b, path: str = "") -> str | None:
    """Where two values differ, bit for bit (arrays and floats by their bytes), or ``None``."""
    if type(a) is not type(b):
        return f"{path}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, np.ndarray):
        same = a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
        return None if same else f"{path}: array"
    if isinstance(a, float):
        return None if np.float64(a).tobytes() == np.float64(b).tobytes() else f"{path}: {a!r} vs {b!r}"
    if hasattr(a, "model_dump_json"):
        return None if a.model_dump_json() == b.model_dump_json() else f"{path}: model"
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        fields = [f.name for f in dataclasses.fields(a)]
    elif isinstance(a, dict):
        if list(a) != list(b):
            return f"{path}: keys"
        fields = None
        for key in a:
            found = _differs(a[key], b[key], f"{path}[{key!r}]")
            if found:
                return found
        return None
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for k, (x, y) in enumerate(zip(a, b, strict=True)):
            found = _differs(x, y, f"{path}[{k}]")
            if found:
                return found
        return None
    else:
        return None if a == b else f"{path}: {a!r} vs {b!r}"
    for name in fields:
        found = _differs(getattr(a, name), getattr(b, name), f"{path}.{name}")
        if found:
            return found
    return None


@dataclasses.dataclass
class _Run:
    value: object
    outputs: list
    culled: int
    steps: int


def _ab(monkeypatch, run) -> tuple[_Run, _Run]:
    """``run()`` without and with the culling: its value, the ``TraceOutput`` of every tracer it made (in order), the
    surface-steps the culling left out and the steps that built a table of sag surfaces."""
    init, other = Tracer.__init__, Tracer._other_times
    runs = []
    for flag in (False, True):
        tracers: list[Tracer] = []
        counts = [0, 0]

        def collecting(self, *args, **kwargs):
            init(self, *args, **kwargs)
            tracers.append(self)

        def counting(self, *args, **kwargs):
            culled = other(self, *args, **kwargs)
            counts[0] += len(culled)
            counts[1] += 1
            return culled

        monkeypatch.setattr(Tracer, "_cull_far_surfaces", flag)
        monkeypatch.setattr(Tracer, "__init__", collecting)
        monkeypatch.setattr(Tracer, "_other_times", counting)
        value = run()
        runs.append(_Run(value, [t.out for t in tracers], counts[0], counts[1]))
    monkeypatch.setattr(Tracer, "__init__", init)
    monkeypatch.setattr(Tracer, "_other_times", other)
    monkeypatch.setattr(Tracer, "_cull_far_surfaces", True)
    assert runs[0].culled == 0
    return runs[0], runs[1]


def _assert_same(full: _Run, culled: _Run, *, traced: bool = True) -> None:
    assert full.outputs or not traced, "the run made no trace"
    assert _differs(full.outputs, culled.outputs, "trace") is None
    assert _differs(full.value, culled.value, "value") is None


def _result_json(result) -> dict:
    data = json.loads(result.model_dump_json())
    data.get("manifest", {}).pop("runtime", None)
    return data


def _request(project: ProjectSnapshot, **numerical) -> ValidationRequest:
    return ValidationRequest(project=project, configuration=EngineConfiguration(run_layout=False, run_control=False,
                                                                                numerical=NumericalConfig(**numerical)))


def _validated(request: ValidationRequest):
    """``validate_with_ray_paths``: the result document (runtime aside) and the ray paths document."""
    result, paths = validate_with_ray_paths(request)
    return _result_json(result), ray_paths_document(paths)


# ------------------------------------------------------------------------------------------------------------- scenes
def _sag(sid: str, z: float, c: float, *, k: float = 0.0, coeffs=(), linear: float | None = None, cyl: bool = False,
         clear: float = 8.0, margin: float = 0.5, pos: str = "air", neg: str = "air", interaction=None, holes=None,
         outline=None) -> SagSurface:
    return SagSurface(surface_id=sid, origin_mm=(0.0, 0.0, z), normal=Z, u_axis=X, curvature_per_mm=c, conic=k,
                      aspheric_coefficients=tuple(coeffs), linear_sag_coefficient=linear, cylindrical=cyl,
                      aperture=CircularAperture(radius_mm=clear), mount_margin_mm=0.0 if outline is not None else margin,
                      mount_outline=outline, holes=holes, medium_positive=pos, medium_negative=neg,
                      interaction=interaction or RefractInteraction())


def _sphere(sid: str, z: float, radius: float, before: str, after: str, clear: float, margin: float = 0.5,
            fresnel: bool = False) -> SphereSurface:
    inside, outside = (after, before) if radius > 0 else (before, after)
    return SphereSurface(surface_id=sid, center_mm=(0.0, 0.0, z + radius), radius_mm=abs(radius),
                         cap_axis=(0.0, 0.0, -1.0 if radius > 0 else 1.0), aperture_radius_mm=clear, mount_margin_mm=margin,
                         medium_positive=outside, medium_negative=inside,
                         interaction=RefractInteraction(trace_fresnel_reflection=fresnel))


def _element(cid: str, position, *surfaces, axis=X, role: str = "lens", ratings=()) -> EngineeringComponentSnapshot:
    return EngineeringComponentSnapshot(instance_id=cid, role=role, pose=B._pose(position, axis), surfaces=tuple(surfaces),
                                        power_ratings=tuple(ratings))


def _unit(v) -> tuple[float, float, float]:
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)  # type: ignore[return-value]


def _aspheric_stack(seed: int) -> ProjectSnapshot:
    """2 to 5 lenses along x with even-asphere, axicon or cylindrical faces (decentred, tilted, wider or narrower than the
    beams), spheres and planes, Fresnel ghosts on some faces, sometimes a fold mirror, and observation planes: an image plane
    (absorbing, sometimes with a small area), a plane at a lens vertex and a tilted transparent one."""
    rng = np.random.default_rng(seed)

    def r(lo: float, hi: float) -> float:
        return float(rng.uniform(lo, hi))

    parts, x = [], 15.0
    for k in range(int(rng.integers(2, 6))):
        clear = r(4.0, 9.0)
        thick = r(3.5, 7.0)
        medium = "glass" if rng.random() < 0.6 else "flint"
        c1 = float(rng.choice([-1.0, 1.0])) / r(30.0, 200.0)
        kind = int(rng.integers(0, 4))
        terms = {}
        if kind == 0:
            terms = {"coeffs": (r(-3e-5, 3e-5), r(-2e-7, 2e-7)), "k": r(-1.5, 0.5)}
        elif kind == 1:
            terms = {"linear": r(-0.03, 0.03)}
        elif kind == 2:
            terms = {"coeffs": (r(-3e-5, 3e-5),), "cyl": True}
        else:
            terms = {"coeffs": (r(-2e-5, 2e-5), r(-1e-7, 1e-7), r(-1e-9, 1e-9)), "k": r(-3.0, 3.0)}
        fresnel = bool(rng.random() < 0.4)
        front = _sag("S1", 0.0, c1, clear=clear, pos=medium, neg="air",
                     interaction=RefractInteraction(trace_fresnel_reflection=fresnel), **terms)
        back_kind = int(rng.integers(0, 3))
        if back_kind == 0:
            back = _sag("S2", thick, float(rng.choice([-1.0, 1.0])) / r(40.0, 300.0), coeffs=(r(-2e-5, 2e-5),), k=r(-1.0, 1.0),
                        clear=clear, pos="air", neg=medium)
        elif back_kind == 1:
            back = _sphere("S2", thick, float(rng.choice([-1.0, 1.0])) * r(40.0, 300.0), medium, "air", clear)
        else:
            back = _sag("S2", thick, 0.0, linear=r(-0.02, 0.02), clear=clear, pos="air", neg=medium)
        tilt = _unit((1.0, r(-0.04, 0.04), r(-0.04, 0.04))) if rng.random() < 0.5 else X
        parts.append(_element(f"L{k}", (x, r(-0.4, 0.4), r(-0.4, 0.4)), front, back, axis=tilt))
        x += thick + r(4.0, 25.0)
    observations = []
    first_vertex = parts[0].pose.position_mm
    if rng.random() < 0.5:  # (a plane at the first lens's vertex: a coincident crossing)
        observations.append(B.observation_plane("V", position=tuple(first_vertex), normal=X, radius_mm=20.0))
    if rng.random() < 0.5:
        observations.append(B.observation_plane("T", position=(r(5.0, x), r(-1.0, 1.0), 0.0), normal=_unit((1.0, r(-0.5, 0.5), 0.2)),
                                                radius_mm=20.0))
    image_area = {"radius_mm": r(0.2, 2.0)} if rng.random() < 0.3 else {"radius_mm": 30.0}
    if rng.random() < 0.4:  # a fold mirror: the image plane lies off the axis, and a reflected ghost comes back past it
        parts.append(B.mirror("FOLD", position=(x + 10.0, 0.0, 0.0), normal=_unit((-1.0, 1.0, 0.0)), clear_radius_mm=15.0, reflectance=0.98))
        observations.append(B.observation_plane("IMG", position=(x + 10.0, r(30.0, 80.0), 0.0), normal=Y, absorbing=True, **image_area))
    else:
        observations.append(B.observation_plane("IMG", position=(x + r(10.0, 80.0), 0.0, 0.0), normal=X, absorbing=True, **image_area))
    sources = [B.laser(f"SRC{j}", wavelength_nm=float(rng.choice([486.13, 587.56, 656.27])), power_W=1e-3,
                       waist_radius_mm=r(0.5, 6.0), position=(0.0, r(-2.0, 2.0), r(-1.0, 1.0)),
                       direction=_unit((1.0, r(-0.08, 0.08), r(-0.05, 0.05))))
               for j in range(int(rng.integers(1, 3)))]
    return ProjectSnapshot(materials=(GLASS, FLINT), components=(*sources, *parts), observations=tuple(observations))


def _five_element_lens(*, image_x: float = 87.5377) -> ProjectSnapshot:
    """The kit's ``aspheric-lens`` prescription as surfaces (constant indices for N-BK7 and F2): a stop, five elements with
    four even-asphere faces, and the image plane; three fields at 587.6 nm."""
    def lens(cid, x, s1, s2, thickness, medium):
        return _element(cid, (x, 0.0, 0.0), s1(medium), s2(medium, thickness))

    def asph(radius, k, a4, clear, margin=0.6):
        return lambda medium, z=0.0: _sag("S1" if z == 0.0 else "S2", z, 1.0 / radius, k=k, coeffs=(a4,), clear=clear, margin=margin,
                                          pos=medium if z == 0.0 else "air", neg="air" if z == 0.0 else medium)

    def sph(radius, clear, margin=0.6):
        return lambda medium, z=0.0: (_sphere("S1", z, radius, "air", medium, clear, margin) if z == 0.0
                                      else _sphere("S2", z, radius, medium, "air", clear, margin))

    stop = B.aperture_stop("STOP", position=(0.0, 0.0, 0.0), axis=X, radius_mm=7.14286)
    elements = [
        lens("L1", 10.0, asph(31.3825470238, -1.77523262751, 2.06374318835e-6, 10.266637), sph(47.7668697037, 11.824506), 10.3826200348, "glass"),
        lens("L2", 21.9986772303, asph(99.8593349566, 42.8691209313, -9.61221297599e-6, 12.505977), sph(-86.09443317, 14.3457),
             10.2169205505, "glass"),
        lens("L3", 33.77950945177, sph(81.3207858237, 15.014999), sph(37.9158475953, 15.41986), 4.77513899811, "flint"),
        lens("L4", 44.43754337009, sph(89.6893520078, 17.289373), sph(-95.6561709198, 18.093084), 6.9238441827, "glass"),
        lens("L5", 56.26871389922, asph(86.6156302802, 9.60218965756, -2.04656642149e-6, 19.592647),
             asph(173.001125229, 4.03689157526, 4.31999214696e-6, 19.981264, margin=0.0), 18.1833092562, "flint"),
    ]
    sources = [B.laser(f"F{k}", wavelength_nm=587.5618, power_W=1e-3, waist_radius_mm=1.6, position=(-5.0, 0.0, 0.0),
                       direction=_unit((1.0, math.tan(math.radians(angle)), 0.0)))
               for k, angle in enumerate((0.0, 7.0, 14.0))]
    image = B.observation_plane("image_plane", position=(image_x, 0.0, 0.0), normal=X, radius_mm=28.0, absorbing=True)
    return ProjectSnapshot(materials=(GLASS, FLINT), components=(*sources, stop, *elements), observations=(image,))


def _trace(project: ProjectSnapshot, **kwargs):
    lib = MaterialLibrary(project.materials, CFG)
    scene, _ = lower_scene(project, CFG, lib)
    return scene, lib, Tracer(scene, lib, CFG, **kwargs).run()


# ------------------------------------------------------------------------------------------------- the bound itself
def _random_surfaces(seed: int):
    """Seeded sag surfaces ``sag_entry_times`` applies to, lowered: even aspheres, axicons, cylinders, decentred and
    rectangular supports, mount outlines, holes, tilted and decentred poses."""
    rng = np.random.default_rng(seed)

    def r(lo: float, hi: float) -> float:
        return float(rng.uniform(lo, hi))

    parts = []
    for k in range(6):
        terms: dict = {}
        kind = k % 4
        if kind == 0:
            terms = {"coeffs": (r(-1e-3, 1e-3), r(-1e-5, 1e-5)), "k": r(-2.0, 0.5)}
        elif kind == 1:
            terms = {"linear": r(-0.4, 0.4)}
        elif kind == 2:
            terms = {"coeffs": (r(-1e-3, 1e-3),), "cyl": True}
        else:
            terms = {"coeffs": (r(-1e-4, 1e-4), r(-1e-6, 1e-6), r(-1e-8, 1e-8)), "linear": r(-0.2, 0.2)}
        clear = r(3.0, 12.0)
        extra = {}
        if rng.random() < 0.3:
            extra["holes"] = (CircularAperture(radius_mm=r(0.3, 0.4 * clear), center_offset_mm=(r(-0.5, 0.5), r(-0.5, 0.5))),)
        if rng.random() < 0.3:
            extra["outline"] = RectangularAperture(half_width_mm=clear + r(0.5, 3.0), half_height_mm=clear + r(0.5, 3.0),
                                                   center_offset_mm=(r(-1.0, 1.0), r(-1.0, 1.0)))
        surface = _sag("S", 0.0, float(rng.choice([-1.0, 1.0])) / r(30.0, 150.0), clear=clear, margin=r(0.0, 2.0), **terms, **extra)
        parts.append(_element(f"E{k}", (r(-20.0, 20.0), r(-20.0, 20.0), r(-20.0, 20.0)), surface,
                              axis=_unit(tuple(rng.normal(size=3)))))
    project = ProjectSnapshot(components=tuple(parts))
    lib = MaterialLibrary(project.materials, CFG)
    scene, _ = lower_scene(project, CFG, lib)
    surfaces = [s for s in scene.surfaces if s.geometry == "sag" and s.freeform is None and (s.coefficients or s.linear != 0.0)]
    assert len(surfaces) == 6
    return surfaces, rng


def _rays(s, rng, n: int = 400):
    """Rays about a surface: from far in front and behind, from points on the surface and just off it (inside its window,
    inside a lens), grazing it, missing its support, through its holes, parallel to its axis, and retired rows (``inf``,
    NaN, zero direction)."""
    u, v, w = np.asarray(s.u_axis), np.asarray(s.v_axis), np.asarray(s.normal)
    origin = np.asarray(s.origin)
    reach = float(apertures.bounds(geometry.support_of(s))[1]) + 2.0
    a, b = rng.uniform(-reach, reach, n), rng.uniform(-reach, reach, n)
    zs, _ = sg.sag(s, sg.transverse_s(s, a, b))
    zs = np.where(np.isfinite(zs), zs, 0.0)
    on = origin + a[:, None] * u + b[:, None] * v + zs[:, None] * w
    offsets = rng.choice([0.0, 1e-12, -1e-9, 1e-6, -1e-3, 0.4, -0.4, 30.0, -30.0], size=n)
    o = on + (offsets[:, None] * w) + rng.normal(scale=0.01, size=(n, 3)) * (rng.random(n) < 0.3)[:, None]
    d = rng.normal(size=(n, 3))
    grazing = rng.random(n) < 0.2
    d[grazing] = np.cross(d[grazing], w)
    axial = rng.random(n) < 0.15
    d[axial] = np.where(rng.random(int(axial.sum()))[:, None] < 0.5, w, -w)
    d /= np.linalg.norm(d, axis=1)[:, None]
    toward = rng.random(n) < 0.4  # from far away toward a point of the surface
    o[toward] = on[toward] - 50.0 * d[toward]
    bad = [np.inf, -np.inf, np.nan]
    o[:6] = [[bad[k % 3]] * 3 for k in range(6)]
    d[6:9] = [[np.nan, 0.0, 0.0], [np.inf, 0.0, 0.0], [0.0, 0.0, 0.0]]
    return o, d


@pytest.mark.parametrize("seed", range(12))
def test_the_sag_entry_time_bounds_the_intersection_from_below(seed: int):
    surfaces, rng = _random_surfaces(seed)
    for s in surfaces:
        o, d = _rays(s, rng)
        with np.errstate(all="ignore"):
            bound = sag_entry_times(s, o, d, CFG)
            t = intersect(s, o, d, CFG).t
        assert not np.isnan(t).any()
        known = ~np.isnan(bound)
        assert np.all(t[known] >= bound[known]), (s.surface_id, np.flatnonzero(t[known] < bound[known]))
        assert np.all(np.isinf(t[bound == np.inf]))
        hit = np.isfinite(t)
        assert hit.any() and (hit & (bound > -np.inf)).any()  # (not vacuous: many rays meet the surface)


def _old_intersect_sag(s, o, d, cfg):
    """Use the inline window of os-optics 5d3b5fd, with the same grazing-root and refinement logic on both sides."""
    rel = o - s.origin
    shift = -geometry.dot(rel, d)
    p = rel + shift[:, None] * d
    a0, b0, z0 = geometry.dot(p, s.u_axis), geometry.dot(p, s.v_axis), geometry.dot(p, s.normal)
    da, db, dz = geometry.dot(d, s.u_axis), geometry.dot(d, s.v_axis), geometry.dot(d, s.normal)
    tol = cfg.aperture_edge_tol_mm
    support = geometry.support_of(s)
    tau_min = cfg.ray_min_advance_mm - shift
    u_lo, u_hi, v_lo, v_hi = apertures.bounds(support)
    a_lo, a_hi = u_lo - tol, u_hi + tol
    b_lo, b_hi = v_lo - tol, v_hi + tol
    a_far, b_far = max(abs(a_lo), abs(a_hi)), max(abs(b_lo), abs(b_hi))
    z_lo, z_hi = sg.sag_bounds(s, a_far if s.cylindrical else float(np.sqrt(a_far * a_far + b_far * b_far)))
    enter, leave = np.full(a0.shape, -np.inf), np.full(a0.shape, np.inf)
    for x0, dx, lo, hi in ((a0, da, a_lo, a_hi), (b0, db, b_lo, b_hi), (z0, dz, z_lo - tol, z_hi + tol)):
        e, lv = geometry._slab(x0, dx, lo, hi)
        enter, leave = np.maximum(enter, e), np.minimum(leave, lv)
    start = np.maximum(enter, tau_min)
    has = np.isfinite(start) & np.isfinite(leave) & (start < leave)
    frac = np.linspace(0.0, 1.0, cfg.sag_bracket_samples)
    start = np.where(has, start, 0.0)
    span = np.where(has, leave - start, 0.0)
    taus = start[:, None] + span[:, None] * frac[None, :]
    f = geometry._sag_residual(s, a0[:, None] + taus * da[:, None], b0[:, None] + taus * db[:, None], z0[:, None] + taus * dz[:, None])
    if bool(has.any()):
        taus, f = geometry._split_grazing_roots(s, (a0, b0, z0), (da, db, dz), taus, f, has, cfg)
    f0, f1 = f[:, :-1], f[:, 1:]
    change = has[:, None] & np.isfinite(f0) & np.isfinite(f1) & (f0 * f1 <= 0.0)
    tau = np.full(a0.shape, np.inf)
    first = np.zeros(a0.shape, dtype=np.int64)
    columns = np.arange(taus.shape[1] - 1)
    pending = change.any(axis=1)
    while True:
        candidates = change & (columns[None, :] >= first[:, None]) & pending[:, None]
        pending &= candidates.any(axis=1)
        rows = np.flatnonzero(pending)
        if rows.size == 0:
            break
        j = np.argmax(candidates[rows], axis=1)
        root = geometry._refine_sag_root(s, (a0[rows], b0[rows], z0[rows]), (da[rows], db[rows], dz[rows]),
                                         (taus[rows, j], taus[rows, j + 1]), (f[rows, j], f[rows, j + 1]), cfg)
        rs = np.where(np.isfinite(root), root, 0.0)
        ok = np.isfinite(root) & (root > tau_min[rows]) & geometry.aperture_inside(support, a0[rows] + rs * da[rows], b0[rows] + rs * db[rows], tol)
        tau[rows[ok]] = root[ok]
        pending[rows[ok]] = False
        first[rows] = j + 1
    hit = np.isfinite(tau)
    ts = np.where(hit, tau, 0.0)
    t = np.where(hit, shift + ts, np.inf)
    a = np.where(hit, a0 + ts * da, 0.0)
    b = np.where(hit, b0 + ts * db, 0.0)
    point = o + np.where(hit, t, 0.0)[:, None] * d
    inside = np.where(hit, geometry.aperture_inside(s.aperture, a, b, tol), True)
    normals = np.where(hit[:, None], sg.local_normals(s, a, b), s.normal)
    return Hits(t, point, normals, inside, a, b)


@pytest.mark.parametrize("seed", range(6))
def test_the_extracted_sag_window_keeps_the_bits_of_intersect(seed: int):
    surfaces, rng = _random_surfaces(100 + seed)
    for s in surfaces:
        o, d = _rays(s, rng)
        with np.errstate(all="ignore"):
            assert _differs(_old_intersect_sag(s, o, d, CFG), intersect(s, o, d, CFG)) is None


@pytest.mark.parametrize("seed", range(6))
def test_a_bundle_searched_in_blocks_of_rays_keeps_the_bits_of_intersect(seed: int, monkeypatch):
    surfaces, rng = _random_surfaces(200 + seed)
    for s in surfaces:
        o, d = _rays(s, rng)
        with np.errstate(all="ignore"):
            whole = intersect(s, o, d, CFG)
            with monkeypatch.context() as blocks:
                blocks.setattr(geometry, "_SAG_BLOCK_SAMPLES", 7 * CFG.sag_bracket_samples)  # 7 of the 400 rays at once
                assert _differs(whole, intersect(s, o, d, CFG)) is None


# ----------------------------------------------------------------------------------------------- identical results
@pytest.mark.parametrize("path", REQUESTS, ids=[p.stem for p in REQUESTS])
def test_fixture_requests_are_identical_with_and_without_culling(path: Path, monkeypatch):
    request = ValidationRequest.model_validate_json(path.read_text(encoding="utf-8"))
    _assert_same(*_ab(monkeypatch, lambda: _validated(request)), traced=path.stem != "invalid_zero_normal")


@pytest.mark.parametrize("path", BENCHMARKS, ids=[p.parent.name for p in BENCHMARKS])
def test_benchmark_projects_evaluate_identically_with_and_without_culling(path: Path, monkeypatch):
    def evaluate():
        doc = json.loads(path.read_text(encoding="utf-8"))
        outputs = ("requirements",) if doc.get("targets") else ("readings",)
        ev = EvaluationSession().evaluate(path, outputs=(*outputs, "ray_paths", "model_scope"))
        return ev.engine_input_hash, _result_json(ev.result), ev.ray_paths

    _assert_same(*_ab(monkeypatch, evaluate))


SEEDS = range(30)
#: per seed, the surface-steps the culling left out in its trace (``test_the_seeded_aspheric_stacks_do_cull``)
_CULLED: dict[int, int] = {}


@pytest.mark.parametrize("seed", SEEDS)
def test_culling_changes_no_result_in_seeded_aspheric_stacks(seed: int, monkeypatch):
    project = _aspheric_stack(seed)
    full, culled = _ab(monkeypatch, lambda: _validated(_request(project)))
    _assert_same(full, culled)
    full, culled = _ab(monkeypatch, lambda: _trace(project)[2])
    _assert_same(full, culled)
    _CULLED[seed] = culled.culled


def test_the_seeded_aspheric_stacks_do_cull(monkeypatch):
    """(The identity above is not vacuous: the culling leaves sag surfaces out in most of those scenes.)"""
    for seed in SEEDS:
        if seed not in _CULLED:  # (run alone or apart from the tests above)
            _CULLED[seed] = _ab(monkeypatch, lambda seed=seed: _trace(_aspheric_stack(seed))[2])[1].culled
    assert sum(_CULLED[seed] > 0 for seed in SEEDS) >= 3 * len(SEEDS) // 4


def _obstructed(project_extra=()) -> ProjectSnapshot:
    """A wide beam whose chief ray meets the back of a small mirror (a central obstruction), a window right behind it that
    the annulus meets first, and an aspheric lens further on: at the obstruction's step every live ray has a nearer
    physical surface than the lens."""
    secondary = _element("SEC", (0.0, 0.0, 0.0), _sag("m", 0.0, 1.0 / 300.0, k=-1.2, clear=4.0, margin=0.0,
                                                      interaction=MirrorInteraction(reflective_side="positive")), role="mirror")
    window = B.window("WIN", thickness_mm=3.0, clear_radius_mm=30.0, material="glass", position=(8.0, 0.0, 0.0))
    lens = _element("ASPH", (60.0, 0.0, 0.0), _sag("S1", 0.0, 1.0 / 80.0, k=-0.8, coeffs=(-4e-6, 1e-9), clear=25.0, pos="glass"),
                    _sag("S2", 6.0, -1.0 / 120.0, coeffs=(3e-6,), clear=25.0, neg="glass"))
    laser = B.laser("SRC", wavelength_nm=633.0, power_W=1e-3, waist_radius_mm=12.0, position=(-100.0, 0.0, 0.0), direction=X)
    image = B.observation_plane("IMG", position=(150.0, 0.0, 0.0), normal=X, radius_mm=60.0, absorbing=True)
    return ProjectSnapshot(materials=(GLASS,), components=(laser, secondary, window, lens, *project_extra), observations=(image,))


def test_an_obstruction_reads_the_completed_times(monkeypatch):
    """``Obstruction.obstruct`` leaves out the surface it stops at: it reads the whole table, completed (its rows and its
    blocking view the same as without the culling), and the run is identical."""
    seen: dict[bool, list] = {False: [], True: []}
    obstruct = Obstruction.obstruct
    left_out: list[int] = []
    other = Tracer._other_times

    def recording(self, pk, surf, h, times, si):
        seen[tracer_module.Tracer._cull_far_surfaces].append((times.copy(), self.straight.blocking_view(times).copy(), list(left_out)))
        return obstruct(self, pk, surf, h, times, si)

    def noting(self, *args):
        culled = other(self, *args)
        left_out[:] = culled
        return culled

    monkeypatch.setattr(Obstruction, "obstruct", recording)
    monkeypatch.setattr(Tracer, "_other_times", noting)
    project = _obstructed()
    full, culled = _ab(monkeypatch, lambda: _validated(_request(project)))
    _assert_same(full, culled)
    assert seen[False] and len(seen[False]) == len(seen[True])
    assert any(step[2] for step in seen[True])  # the lens was left out at the obstruction's step, and completed
    for (t_full, view_full, _), (t_culled, view_culled, _) in zip(seen[False], seen[True], strict=True):
        assert t_full.tobytes() == t_culled.tobytes() and view_full.tobytes() == view_culled.tobytes()
    assert "GAUSSIAN_CENTRAL_OBSTRUCTION" in json.dumps(full.value[0]["issues"])


def test_a_small_absorbing_plane_beside_the_obstruction_reads_the_same(monkeypatch):
    """(The completed table's blocking view with an absorbing plane of a small active area, re-formed after completion.)"""
    extra = (B.beam_dump("DUMP", position=(4.0, 9.0, 0.0), axis=X, radius_mm=1.0),)
    project = _obstructed(extra)
    plane = B.observation_plane("AREA", position=(5.0, 0.0, 0.0), normal=X, radius_mm=6.0, absorbing=True)
    project = project.model_copy(update={"observations": (*project.observations, plane)})
    _assert_same(*_ab(monkeypatch, lambda: _validated(_request(project))))


def _rating() -> PowerRating:
    return PowerRating(regime="CW", value=50.0, unit="W/cm2", wavelength_nm=587.5618, status="DECLARED", basis=FIXTURE,
                       value_definition="PEAK", beam_diameter_mm=1.0, beam_diameter_definition="1/E2", polarization="LINEAR",
                       polarization_condition="linear")


def test_rated_and_holed_aspheres_are_never_left_out(monkeypatch):
    """A rated asphere (``FootprintBounds.beside`` reads its row) and an asphere with a hole (``filled_chief`` reads its
    row) keep exact rows at every step, while an unrated one beside them is left out; the run is identical."""
    project = _five_element_lens()
    parts = list(project.components)
    k = next(i for i, c in enumerate(parts) if c.instance_id == "L2")
    parts[k] = parts[k].model_copy(update={"power_ratings": (_rating(),)})
    holed = _element("HOLED", (80.0, 0.0, 0.0), _sag("S1", 0.0, 1.0 / 200.0, coeffs=(1e-6,), clear=25.0, holes=(CircularAperture(radius_mm=1.0),),
                                                    interaction=RefractInteraction()))
    project = project.model_copy(update={"components": (*parts, holed)})
    rows: dict[str, list] = {"rated": [], "holed": [], "culled": []}
    other = Tracer._other_times

    def auditing(self, pk, times, *args):
        culled = other(self, pk, times, *args)
        index = {s.surface_id: i for i, s in enumerate(self.scene.surfaces)}
        rated, hole = index["L2/S1"], index["HOLED/S1"]
        if self._watch:
            assert rated not in self._cullable
            rows["rated"].append(times[rated].copy())
        assert hole not in self._cullable
        rows["holed"].append(times[hole].copy())
        rows["culled"].append([self.scene.surfaces[i].surface_id for i in culled])
        return culled

    monkeypatch.setattr(Tracer, "_other_times", auditing)
    full, culled = _ab(monkeypatch, lambda: _validated(_request(project)))
    _assert_same(full, culled)
    assert rows["rated"] and rows["holed"]
    assert any(ids for ids in rows["culled"]) and not any("L2/S1" in ids or "HOLED/S1" in ids for ids in rows["culled"])
    half = len(rows["holed"]) // 2  # (the run without culling, then the one with it: the same rows at every step)
    assert _differs(rows["holed"][:half], rows["holed"][half:]) is None
    assert _differs(rows["rated"][: len(rows["rated"]) // 2], rows["rated"][len(rows["rated"]) // 2:]) is None


def test_two_variable_surfaces_keep_their_solver_statistics(monkeypatch):
    """A two-variable (freeform) surface is never left out or reused: every solve counts in its ``SolverStats``."""
    request = ValidationRequest.model_validate_json((ROOT / "tests/fixtures/requests/trace_freeform_surfaces.json").read_text(encoding="utf-8"))
    project = request.project

    def stats():
        scene, _, out = _trace(project)
        found = [dataclasses.asdict(s.freeform.stats) for s in scene.surfaces if s.freeform is not None]
        return found, out

    full, culled = _ab(monkeypatch, stats)
    assert full.value[0] and any(entry["solved_rays"] for entry in full.value[0])
    _assert_same(full, culled)


def test_a_beam_that_starts_inside_a_sag_window_is_traced_the_same(monkeypatch):
    """A source between a strongly curved asphere's vertex plane and its rim, inside the window the solver searches (its
    bound there is about ``ray_min_advance_mm``), with a second asphere ahead that is left out."""
    near = _element("NEAR", (0.0, 0.0, 0.0), _sag("S1", 0.0, 1.0 / 12.0, coeffs=(2e-4,), clear=9.0, pos="glass"),
                    _sag("S2", 8.0, -1.0 / 40.0, coeffs=(-1e-5,), clear=9.0, neg="glass"))
    far = _element("FAR", (60.0, 0.0, 0.0), _sag("S1", 0.0, 1.0 / 60.0, coeffs=(-3e-6,), clear=15.0, pos="glass"),
                   _sag("S2", 5.0, -1.0 / 90.0, linear=0.01, clear=15.0, neg="glass"))
    laser = B.laser("SRC", wavelength_nm=633.0, power_W=1e-3, waist_radius_mm=0.8, position=(1.5, 6.0, 0.0),
                    direction=_unit((1.0, -0.05, 0.0)))
    image = B.observation_plane("IMG", position=(120.0, 0.0, 0.0), normal=X, radius_mm=40.0, absorbing=True)
    project = ProjectSnapshot(materials=(GLASS,), components=(laser, near, far), observations=(image,))
    lib = MaterialLibrary(project.materials, CFG)
    scene, _ = lower_scene(project, CFG, lib)
    s = next(s for s in scene.surfaces if s.surface_id == "NEAR/S1")
    entry = sag_entry_times(s, np.array([[1.5, 6.0, 0.0]]), np.array([_unit((1.0, -0.05, 0.0))]), CFG)
    assert float(entry[0]) <= 2.0 * CFG.ray_min_advance_mm  # (the source lies inside the window)
    full, culled = _ab(monkeypatch, lambda: _validated(_request(project)))
    _assert_same(full, culled)
    assert culled.culled > 0


def test_ghost_probes_and_the_ghost_analysis_are_identical(monkeypatch):
    """Fresnel reflections of an aspheric lens travel back through the stack: the untraced-light probe traces (bounded
    here by a step budget, which then runs out at the same place) and the ghost analysis's own tracer (``GhostTracer``)
    give the same results."""
    project = _five_element_lens()
    parts = []
    for c in project.components:
        if c.instance_id in ("F1", "F2"):
            continue
        if c.instance_id == "L1":
            surfaces = tuple(s.model_copy(update={"interaction": RefractInteraction(trace_fresnel_reflection=True)}) for s in c.surfaces)
            c = c.model_copy(update={"surfaces": surfaces})
        parts.append(c)
    project = project.model_copy(update={"components": tuple(parts)})

    def ghosts():
        request = _request(project, max_trace_steps=1000)
        result = validate(request)
        doc = RunResults(result=result, request=request.model_dump(mode="json")).ghosts(
            "image_plane", {"max_bounce_order": 1, "max_paths": 40, "max_trace_steps": 400})
        return _result_json(result), json.loads(doc.model_dump_json())

    full, culled = _ab(monkeypatch, ghosts)
    _assert_same(full, culled)
    assert len(full.outputs) >= 3  # (the run's trace, its probe traces and the ghost tracer)
    assert culled.culled > 0


def test_the_culling_skips_far_aspheres_on_a_five_element_lens(monkeypatch):
    """On the five-element lens (four even-asphere faces) most steps solve no asphere at all, and the crossing reuses the
    hits the step computed: at most one asphere solve per step on average, none again at a crossing."""
    solves = {"selection": 0, "crossing": 0}
    hits = Obstruction.hits
    original = tracer_module.intersect

    def counting(surface, o, d, cfg):
        if surface.geometry == "sag":
            solves["selection"] += 1
        return original(surface, o, d, cfg)

    def crossing(self, pk, si, known=None):
        if known is None and self.scene.surfaces[si].geometry == "sag":
            solves["crossing"] += 1
        return hits(self, pk, si, known)

    def run():
        solves.update(selection=0, crossing=0)
        out = _trace(project)[2]
        return out, dict(solves)

    monkeypatch.setattr(tracer_module, "intersect", counting)
    monkeypatch.setattr(Obstruction, "hits", crossing)
    project = _five_element_lens()
    full, culled = _ab(monkeypatch, run)
    assert _differs(full.outputs, culled.outputs) is None and _differs(full.value[0], culled.value[0]) is None
    stock, fast = full.value[1], culled.value[1]
    steps = culled.steps
    assert stock["selection"] == 4 * steps and stock["crossing"] > 0  # every asphere every step, and again at each crossing
    assert fast["selection"] <= steps and fast["crossing"] == 0
    assert culled.culled >= 2 * steps
