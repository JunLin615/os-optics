"""Incoherent, wide-angle irradiance per unit object radiance in a centred refracting train.

The two integrals use independent launch measures. Reverse chords give point samples. Forward
integration deposits flux in finite annuli on the extended image plane. Neither uses a beam's
chief-ray power, Gaussian envelope, the source list or the monitor's detector response.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from numbers import Real
from typing import Any, Callable

import numpy as np
from scipy.special import roots_legendre

from .._vendor.shared_contracts.design_catalog import WavelengthBandV1
from .._version import SCHEMA_VERSION
from ..contracts.request import ValidationRequest
from ..contracts.result_limits import ForwardRadiometryLimits, ReverseRadiometryLimits
from ..local.compile import APERTURE_STOP
from ..local.validity import MODEL_WAVELENGTH_OUTSIDE_BAND, _band_text, _decimal, _in_band
from ..manifest import hash_exact
from .direct_pupil import Pupil, PupilLine, PupilSamples, RadiometryError, direct_pupil
from .imaging_trace import Array
from .quantity import MODELED, modeled, unavailable

MODEL = "direct_incoherent_radiometry"
_METRICS = ("geometric_acceptance", "bulk_acceptance", "interface_acceptance", "acceptance")
_BASIS = ("geometric", "bulk extinction only", "interfaces and stops only", "all direct losses")
#: Batch size of the main forward sampler and reverse pupil scans.
_BATCH = 4096
#: Object-side illumination spans at most a hemisphere.
_HEMISPHERE_DEG = 90.0
#: Fine reverse grid defaults and inclusive bounds. The comparison grid halves each density
#: and uses one fewer boundary bisection.
_DEFAULT_ROWS = 128
_DEFAULT_CHORD_SEGMENTS = 96
_DEFAULT_ORDER = 8
_DEFAULT_BISECTIONS = 18
#: Allowed relative differences between coarse and fine estimates for each integration method.
_REVERSE_REL_TOL = 0.01
_FORWARD_REL_TOL = 0.1
#: Sobol proposals per angular stratum. A nonempty pilot shares the same minimum.
_DEFAULT_SAMPLES = 16384
_MIN_SAMPLES = 32
#: Keep the scrambled Sobol sequence of existing callers.
_SOBOL_BITS = 30
_MAX_SEED = 2**32 - 1
#: Keep one quarter of the proposal density on the full cube even when a pilot box is available.
_FULL_CUBE_SHARE = 0.25
_PILOT_BOX_SHARE = 1.0 - _FULL_CUBE_SHARE
Spectrum = Sequence[tuple[float, float]]


@dataclass(frozen=True)
class _RunRequest:
    """The run's engine input plus model limits that are not part of a bare ValidationRequest."""

    engine: dict
    models: list[dict]
    project: dict | None
    findings: list[dict]


_Request = ValidationRequest | dict | _RunRequest
_Failure = tuple[str, str]


def _catalog_limits(findings: list[dict], owner: str, member: str | None, tolerance: Decimal
                    ) -> tuple[WavelengthBandV1 | None, Decimal]:
    """A catalog body in an older run may have limits recorded only in a wavelength finding."""
    for finding in findings:
        if (finding.get("code") != MODEL_WAVELENGTH_OUTSIDE_BAND or finding.get("instance_id") != owner
                or finding.get("member_id") != member):
            continue
        for check in finding.get("validity", []):
            if check.get("minimum") is not None and check.get("maximum") is not None:
                band = WavelengthBandV1(min_nm=check["minimum"], max_nm=check["maximum"], status="DERIVED")
                return band, tolerance if check.get("setting") else Decimal(0)
    return None, tolerance


def _model_limits(run: _RunRequest, pupil: Pupil, lines: Spectrum) -> dict[float, _Failure]:
    """Every non-observation face belongs to the direct train. Check only its placed bodies."""
    owners = {face.owner_id for face in pupil.faces if face.interaction.kind == "refract"}
    declared = {entry["model_id"]: entry["model"] for entry in (run.project or {}).get("optical_models") or ()}
    blocked: dict[float, _Failure] = {}
    for element in run.models:
        owner = element["instance_id"]
        if owner not in owners:
            continue
        for body in element.get("members", [element]):
            if body["model_kind"] == APERTURE_STOP:
                continue
            member = body.get("member_id")
            label = f"{owner} member {member}" if member else owner
            tolerance = _decimal(body.get("wavelength_tolerance_rel", pupil.cfg.design_point_wavelength_rel))
            # Older manifests name the selected model. Only declared models are copied into project.json.
            model = declared.get(body.get("optical_model_id"), {})
            raw = body.get("valid_band_nm") or model.get("valid_band_nm")
            if raw is not None:
                band = WavelengthBandV1.model_validate(raw)
            elif element.get("optical_sku"):
                band, tolerance = _catalog_limits(run.findings, owner, member, tolerance)
            else:
                continue
            for nm, _ in lines:
                if band is None:
                    blocked.setdefault(nm, ("MODEL_BAND_NOT_RECORDED", f"rerun the Project to record {label}'s model band"))
                elif not _in_band(band, _decimal(nm), tolerance):
                    domain = _band_text(band.min_nm, band.max_nm, tolerance)
                    message = f"{nm:g} nm is outside {label}'s model band {domain}"
                    blocked.setdefault(nm, (MODEL_WAVELENGTH_OUTSIDE_BAND, message))
    return blocked


def _number(value: Any, name: str, *, allow_zero: bool = False) -> float:
    try:
        value = float(value) if isinstance(value, Real) and not isinstance(value, bool) else math.nan
    except OverflowError:
        value = math.nan
    if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        raise RadiometryError(f"{name} must be a finite {'nonnegative' if allow_zero else 'positive'} number")
    return value


def _integer(value: int, name: str, low: int, high: int) -> None:
    if type(value) is not int or not low <= value <= high:
        raise RadiometryError(f"{name} must be an integer from {low} to {high}")


def _setup(request: _Request, observation_id: str, spectrum: Spectrum, half_angle_deg: float,
           hood: Mapping[str, float] | None, method: str, sampling: dict
           ) -> tuple[Pupil, dict, list[tuple[float, float]], dict[float, _Failure]]:
    run = request if isinstance(request, _RunRequest) else None
    request = ValidationRequest.model_validate(run.engine if run else request)
    if request.project.project_schema_version != SCHEMA_VERSION:
        raise RadiometryError("the Engine request uses an unsupported project schema")
    if not isinstance(observation_id, str) or not observation_id:
        raise RadiometryError("specify the image observation id")
    if sampling["relative_tolerance"] >= 1.0:
        raise RadiometryError("relative_tolerance must be less than one")
    half_angle_deg = _number(half_angle_deg, "half_angle_deg")
    if half_angle_deg > _HEMISPHERE_DEG:
        raise RadiometryError("the illumination half-angle must not exceed 90 degrees")
    if math.cos(math.radians(half_angle_deg)) == 1:
        raise RadiometryError("the illumination cone is too narrow to resolve")
    if hood is not None:
        if not isinstance(hood, Mapping) or set(hood) != {"radius_mm", "setback_mm"}:
            raise RadiometryError("hood must specify radius_mm and setback_mm")
        hood = {"radius_mm": _number(hood["radius_mm"], "hood radius_mm"),
                "setback_mm": _number(hood["setback_mm"], "hood setback_mm", allow_zero=True)}
        if not all(math.isfinite(x * x) for x in hood.values()):
            raise RadiometryError("the squared hood dimensions must be representable")
    try:
        lines = sorted((_number(nm, "wavelength_nm"), _number(w, "weight")) for nm, w in spectrum)
        total = math.fsum(w for _, w in lines)
    except (ValueError, TypeError, OverflowError):
        raise RadiometryError("spectrum requires positive, finite (wavelength_nm, weight) pairs") from None
    if not lines or len(set(nm for nm, _ in lines)) != len(lines):
        raise RadiometryError("spectrum requires distinct wavelengths and at least one line")
    lines = [(nm, w / total) for nm, w in lines]
    if any(w == 0 for _, w in lines):
        raise RadiometryError("every normalized weight must be positive")
    pupil = direct_pupil(request, observation_id, half_angle_deg, hood)
    doc = {
        "model": MODEL, "method": method, "observation_id": observation_id,
        "request_hash": hash_exact(request.model_dump(mode="json")),
        "conditions": {
            "illumination": "uniform_unpolarized_radiance", "half_angle_deg": half_angle_deg,
            "spectrum": [{"wavelength_nm": nm, "weight": w} for nm, w in lines],
            "normalization": "sum_of_weighted_acceptances", "rotational_symmetry": True,
            "hood": hood, "hood_shape": "circle", "hood_reference": "first_surface_vertex",
            "image_plane": "extended_before_detector",
        },
        "sampling": sampling, "samples": [], "route": [s.surface_id for s in pupil.faces],
    }
    return pupil, doc, lines, _model_limits(run, pupil, lines) if run else {}


@dataclass
class _Estimate:
    values: Array = field(default_factory=lambda: np.zeros(len(_METRICS)))
    rays: int = 0
    hits: int = 0
    split_chords: int = 0
    missed_nodes: int = 0
    refined_nodes: int = 0
    failed_intersections: int = 0
    unknown_interfaces: int = 0
    unknown_bulk: set[str] = field(default_factory=set)
    line_failure: _Failure | None = None

    def add(self, rays: PupilSamples, weights: Array) -> None:
        keep = rays.passed & (weights > 0)
        self.hits += int(np.count_nonzero(keep))
        self.unknown_interfaces += int(np.count_nonzero(keep & rays.unknown))
        w = weights[keep]
        b, f = rays.bulk[keep], rays.interfaces[keep]
        self.values += np.array([np.sum(w), np.sum(w * b), np.sum(w * f), np.sum(w * b * f)])


def _chords(line: PupilLine, radius_mm: float, rows: int, segments: int, order: int, iterations: int) -> _Estimate:
    """Trace all membership changes on each chord. Bisect their brackets and integrate each open interval."""
    estimate = _Estimate(unknown_bulk=line.unknown_bulk)
    before = line.pupil.failures

    def sample(u: Array, v: Array) -> np.ndarray:
        estimate.rays += len(u)
        return np.concatenate([line.reverse(radius_mm, u[k:k + _BATCH], v[k:k + _BATCH]).passed
                               for k in range(0, len(u), _BATCH)])

    def audit(u: Array, v: Array) -> None:
        # Zero-weight probes guard coating coverage at known passing samples. Gauss nodes
        # are interior, so increasing order alone cannot certify a marginal band.
        if not any(s.interaction.kind == "refract" for s in line.pupil.faces):
            return
        estimate.rays += len(u)
        for k in range(0, len(u), _BATCH):
            span = slice(k, k + _BATCH)
            rays = line.reverse(radius_mm, u[span], v[span], power=True)
            estimate.unknown_interfaces += int(np.count_nonzero(rays.passed & rays.unknown))
            estimate.missed_nodes += int(np.count_nonzero(~rays.passed))

    # On axis one radial chord with measure 2*pi*v dv is sufficient. Away from it,
    # reflect across the meridional plane and use du dv = cos(theta_image) dOmega.
    axial = radius_mm == 0
    x = np.zeros(1) if axial else (np.arange(rows) + 0.5) / rows
    half = np.sqrt(1.0 - x * x)
    y = half[:, None] * np.linspace(0.0 if axial else -1.0, 1.0, segments + 1)
    passing = sample(np.repeat(x, segments + 1), y.ravel()).reshape(y.shape)
    passing[:, -1] = False
    if not axial:
        passing[:, 0] = False
    opened, sample_index = np.nonzero(passing)
    audit(x[opened], y[opened, sample_index])
    nodes, coeffs = roots_legendre(order)
    split: set[int] = set()

    def integrate(chords: np.ndarray, scan: Array, passed: np.ndarray, depth: int) -> None:
        row, column = np.nonzero(passed[:, :-1] != passed[:, 1:])
        if not len(row):
            return
        left = passed[row, column]
        lo, hi = scan[row, column], scan[row, column + 1]
        for _ in range(iterations):
            mid = (lo + hi) * 0.5
            same = sample(x[chords[row]], mid) == left
            lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
        inside = np.where(left, lo, hi)
        audit(x[chords[row]], inside)
        bounds = (lo + hi) * 0.5
        if depth:
            # A rescan lies inside one open interval. Keep both known passing ends.
            ends = scan[:, [0, -1]].ravel()
            row = np.concatenate((row, np.repeat(np.arange(len(chords)), 2)))
            bounds = np.concatenate((bounds, ends))
            inside = np.concatenate((inside, ends))
            index = np.lexsort((bounds, row))
            row, bounds, inside = row[index], bounds[index], inside[index]
        elif axial and passed[0, 0]:
            row, bounds, inside = (np.insert(a, 0, 0) for a in (row, bounds, inside))

        active = chords[row[::2]]
        split.update(active[1:][active[1:] == active[:-1]].tolist())
        batch = max(1, _BATCH // order)
        for k in range(0, len(active), batch):
            span = slice(k, k + batch)
            ids = active[span]
            a, b = bounds[::2][span], bounds[1::2][span]
            h = (b - a)[:, None] * 0.5
            v = a[:, None] + h * (1.0 + nodes)
            weights = h * coeffs * (2 * math.pi * v if axial else 2.0 / rows)
            rays = line.reverse(radius_mm, np.repeat(x[ids], order), v.ravel(), power=True)
            estimate.rays += len(rays.passed)
            opened = rays.passed.reshape(v.shape)
            bad = ~opened.all(axis=1)
            if not bad.any():
                estimate.add(rays, weights.ravel())
                continue

            # A failed Gauss node exposes a gap. Discard this interval's entire quadrature,
            # bracket all new transitions with the probe nodes, then integrate each part afresh.
            weights[bad] = 0
            estimate.add(rays, weights.ravel())
            estimate.unknown_interfaces += int(np.count_nonzero((rays.passed & rays.unknown).reshape(v.shape)[bad]))
            grid = np.column_stack((inside[::2][span][bad], v[bad], inside[1::2][span][bad]))
            valid = np.all(np.diff(grid, axis=1) > 0, axis=1) & (depth < 2)
            estimate.missed_nodes += int(np.count_nonzero(~opened[bad][~valid]))
            if valid.any():
                inner = opened[bad][valid]
                estimate.refined_nodes += int(np.count_nonzero(~inner))
                mask = np.pad(inner, ((0, 0), (1, 1)), constant_values=True)
                integrate(ids[bad][valid], grid[valid], mask, depth + 1)

    integrate(np.arange(len(x)), y, passing, 0)
    estimate.split_chords = len(split)
    estimate.failed_intersections = line.pupil.failures - before
    return estimate


def _failure(pair: tuple[_Estimate, _Estimate], metric: int, tolerance: float) -> _Failure | None:
    coarse, fine = pair
    if fine.line_failure:
        return fine.line_failure
    if any(e.failed_intersections for e in pair):
        return "SAG_INTERSECTION_NOT_CONVERGED", "an asphere intersection reached its iteration limit"
    if any(e.missed_nodes for e in pair):
        return "PUPIL_GAP_UNRESOLVED", "the chord scan and local refinements could not resolve a pupil gap"
    if not coarse.hits and not fine.hits:
        return "DARK_AT_RESOLUTION", "no transmitted pupil was resolved at either sampling density"
    if metric in (1, 3) and fine.unknown_bulk:
        return "BULK_LOSS_NOT_ESTABLISHED", f"missing bulk extinction for {sorted(fine.unknown_bulk)}"
    if metric in (2, 3) and any(e.unknown_interfaces for e in pair):
        return "INTERFACE_OUT_OF_SCOPE", "a contributing interface is grazing or outside its coating or phase data"
    if abs(fine.values[metric] - coarse.values[metric]) > tolerance * fine.values[metric]:
        return "INTEGRAL_NOT_CONVERGED", "the two sampling densities disagree beyond relative_tolerance"
    return None


def _report(pairs: list[tuple[_Estimate, _Estimate]], weights: list[float], tolerance: float, basis: str) -> dict:
    """Keep invalid lines in the result. A missing colour cannot silently reweight the spectrum."""
    row: dict[str, Any] = {}
    for i, (metric, loss) in enumerate(zip(_METRICS, _BASIS, strict=True)):
        failures = [_failure(pair, i, tolerance) for pair in pairs]
        failure = next((f for f in failures if f), None)
        if failure is not None:
            row[metric] = unavailable("sr", *failure)
        else:
            value = math.fsum(w * float(pair[1].values[i]) for pair, w in zip(pairs, weights, strict=True))
            row[metric] = modeled("sr", f"{basis}, {loss}", value=value)
    estimates = [e for pair in pairs for e in pair]
    valid = row["acceptance"]["status"] == MODELED
    delta = None
    if not any(e.line_failure or e.unknown_bulk or e.unknown_interfaces or e.failed_intersections or e.missed_nodes
               for e in estimates):
        delta = abs(math.fsum(w * float(f.values[-1] - c.values[-1]) for (c, f), w in zip(pairs, weights, strict=True)))
    # Count work and unresolved samples at both densities. Hits and split chords describe
    # only the fine grid used for the reported acceptance. Keep every count an exact integer.
    rays = hits = split_chords = 0
    missed_nodes = refined_nodes = failed_intersections = unknown_interfaces = 0
    for coarse, fine in pairs:
        hits += fine.hits
        split_chords += fine.split_chords
        for estimate in (coarse, fine):
            rays += estimate.rays
            missed_nodes += estimate.missed_nodes
            refined_nodes += estimate.refined_nodes
            failed_intersections += estimate.failed_intersections
            unknown_interfaces += estimate.unknown_interfaces
    row["diagnostics"] = {
        "converged": valid, "refinement_delta_sr": delta,
        "rays": rays, "hits": hits, "split_chords": split_chords,
        "missed_nodes": missed_nodes, "refined_nodes": refined_nodes,
        "failed_intersections": failed_intersections, "unknown_interfaces": unknown_interfaces,
    }
    return row


def _ratio(acceptance: dict, axis: dict) -> dict:
    if axis["status"] != MODELED or axis["value"] <= 0:
        return unavailable("1", "NO_AXIS_REFERENCE", "the axial acceptance is unavailable or zero")
    if acceptance["status"] != MODELED:
        return unavailable("1", acceptance["reason"], acceptance["message"])
    ratio = acceptance["value"] / axis["value"]
    if not math.isfinite(ratio):
        return unavailable("1", "NO_AXIS_REFERENCE", "the axial acceptance is too small for a finite ratio")
    return modeled("1", "acceptance divided by the axial acceptance", value=ratio)


def _finish(doc: dict, lines: list[tuple[float, float]], grids: list[list[tuple[_Estimate, _Estimate]]],
            locations: list[dict], basis: str) -> dict:
    tolerance = doc["sampling"]["relative_tolerance"]
    weights = [w for _, w in lines]
    for i, location in enumerate(locations):
        pairs = [grid[i] for grid in grids]
        row = {**location, **_report(pairs, weights, tolerance, basis)}
        row["lines"] = [{"wavelength_nm": nm, "weight": w, **_report([pair], [1.0], tolerance, basis)}
                        for (nm, w), pair in zip(lines, pairs, strict=True)]
        doc["samples"].append(row)
        axis = doc["samples"][0]
        row["relative_illumination"] = _ratio(row["acceptance"], axis["acceptance"])
        for line, ref in zip(row["lines"], axis["lines"], strict=True):
            line["relative_illumination"] = _ratio(line["acceptance"], ref["acceptance"])
    doc["axis_acceptance"] = doc["samples"][0]["acceptance"]
    return doc


def _integrate(pupil: Pupil, nm: float, failure: _Failure | None, count: int,
               rule: Callable[[PupilLine], list[tuple[_Estimate, _Estimate]]]) -> list[tuple[_Estimate, _Estimate]]:
    if failure is None:
        try:
            line = PupilLine(pupil, nm)
        except RadiometryError as exc:
            if exc.code != "MATERIAL_OUT_OF_RANGE":
                raise
            failure = exc.code, str(exc)
        else:
            return rule(line)
    return [(_Estimate(line_failure=failure), _Estimate(line_failure=failure)) for _ in range(count)]


def relative_illumination(
    request: _Request, observation_id: str, *, radii_mm: Sequence[float], spectrum: Spectrum,
    half_angle_deg: float = _HEMISPHERE_DEG, hood: Mapping[str, float] | None = None, rows: int = _DEFAULT_ROWS,
    chord_segments: int = _DEFAULT_CHORD_SEGMENTS, quadrature_order: int = _DEFAULT_ORDER,
    boundary_iterations: int = _DEFAULT_BISECTIONS, relative_tolerance: float = _REVERSE_REL_TOL,
    work_limits: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate fixed image points by reverse integration over the actual transmitted pupil.

    Use the run's Engine request and an explicit sequence of (vacuum wavelength in nm, radiance
    weight) pairs. The optional circular hood is at setback_mm toward the object from the first
    vertex. Positive radii increase strictly. The on-axis reference is always returned first.
    The fine grid and a half-density grid must agree per wavelength. A refinement difference
    is a resolution diagnostic, not a bound on unobserved narrow intervals.
    """
    try:
        limits = ReverseRadiometryLimits.model_validate({} if work_limits is None else work_limits)
    except ValueError as exc:
        raise RadiometryError(str(exc)) from None
    _integer(rows, "rows", 8, limits.rows)
    _integer(chord_segments, "chord_segments", 8, limits.chord_segments)
    _integer(quadrature_order, "quadrature_order", 4, limits.quadrature_order)
    _integer(boundary_iterations, "boundary_iterations", 4, limits.boundary_iterations)
    tolerance = _number(relative_tolerance, "relative_tolerance")
    if not isinstance(radii_mm, (Sequence, np.ndarray)) or isinstance(radii_mm, (str, bytes)):
        raise RadiometryError("radii_mm must be a sequence of radii")
    radii = [_number(r, "radius_mm", allow_zero=True) for r in radii_mm]
    if not all(math.isfinite(r * r) for r in radii):
        raise RadiometryError("the squared image radii must be representable")
    if not radii or any(b <= a for a, b in zip(radii, radii[1:])):
        raise RadiometryError("radii_mm must be nonempty and strictly increasing")
    if radii[0] != 0:
        radii.insert(0, 0.0)
    sampling = {"rows": rows, "chord_segments": chord_segments, "quadrature_order": quadrature_order,
                "boundary_iterations": boundary_iterations, "relative_tolerance": tolerance}
    if work_limits is not None:
        sampling["work_limits"] = limits.model_dump()
    pupil, doc, lines, blocked = _setup(request, observation_id, spectrum, half_angle_deg, hood, "reverse_chords", sampling)

    def rule(line: PupilLine) -> list[tuple[_Estimate, _Estimate]]:
        return [(_chords(line, r, rows // 2, chord_segments // 2, quadrature_order // 2, boundary_iterations - 1),
                 _chords(line, r, rows, chord_segments, quadrature_order, boundary_iterations)) for r in radii]

    grids = [_integrate(pupil, nm, blocked.get(nm), len(radii), rule) for nm, _ in lines]
    return _finish(doc, lines, grids, [{"radius_mm": r} for r in radii], "image projected solid angle")


def _pilot_box(line: PupilLine, annuli: list[tuple[float, float]], start: float, stop: float,
               count: int, seed: int, estimates: list[_Estimate]) -> tuple[Array, Array] | None:
    """Locate contributors with an independent pilot. It has no weight in the integral."""
    from scipy.stats import qmc

    q = qmc.Sobol(d=3, bits=_SOBOL_BITS, scramble=True, rng=seed).random(count)
    launch = q.copy()
    launch[:, 2] = start + q[:, 2] * (stop - start)
    rays, _ = line.forward(launch)
    hit = np.zeros(count, dtype=bool)
    for (lo, hi), estimate in zip(annuli, estimates, strict=True):
        contributing = (rays.radius_mm >= lo) & (rays.radius_mm < hi)
        estimate.unknown_interfaces += int(np.count_nonzero(contributing & rays.unknown))
        hit |= contributing
    if not hit.any():
        return None
    # Add one pilot-cell width to every face of the support estimate.
    pad = count ** (-1 / 3)
    return np.maximum(0, q[hit].min(axis=0) - pad), np.minimum(1, q[hit].max(axis=0) + pad)


def _importance(q: Array, box: tuple[Array, Array] | None) -> Array:
    """Sample a 1:3 mixture of the full cube and the pilot box. Return its reciprocal density."""
    if box is None:
        return np.ones(len(q))
    lower, upper = box
    full = q[:, 0] < _FULL_CUBE_SHARE
    q[full, 0] /= _FULL_CUBE_SHARE
    q[~full, 0] = (q[~full, 0] - _FULL_CUBE_SHARE) / _PILOT_BOX_SHARE
    q[~full] = lower + q[~full] * (upper - lower)
    inside = np.all((q >= lower) & (q < upper), axis=1)
    return 1.0 / (_FULL_CUBE_SHARE + inside * (_PILOT_BOX_SHARE / np.prod(upper - lower)))


def _annuli(line: PupilLine, annuli: list[tuple[float, float]], edges: list[float], count: int,
            seed: int, pilot: int) -> list[_Estimate]:
    """Integrate independent solid-angle strata. Every proposed ray counts in the denominator."""
    from scipy.stats import qmc

    pupil = line.pupil
    before = pupil.failures
    estimates = [_Estimate(unknown_bulk=line.unknown_bulk) for _ in annuli]
    area = [math.pi * (b - a) * (b + a) for a, b in annuli]
    for j, (start, stop) in enumerate(zip(edges, edges[1:])):
        box = _pilot_box(line, annuli, start, stop, pilot, seed + 4 * j + 2, estimates) if pilot else None
        sampler = qmc.Sobol(d=3, bits=_SOBOL_BITS, scramble=True, rng=seed + 4 * j)
        scale = (math.pi * pupil.faces[0].aperture.p1)**2 * (stop - start) / count
        for _ in range(0, count, _BATCH):
            q = sampler.random(min(_BATCH, count))
            weight = _importance(q, box)
            q[:, 2] = start + q[:, 2] * (stop - start)
            rays, jacobian = line.forward(q)
            radii = rays.radius_mm
            for (lo, hi), e, size in zip(annuli, estimates, area, strict=True):
                e.rays += len(q)
                mask = (radii >= lo) & (radii < hi)
                e.add(rays, np.where(mask, jacobian * weight * (scale / size), 0.0))
    for e in estimates:
        e.failed_intersections = pupil.failures - before
    return estimates


def forward_annuli(
    request: _Request, observation_id: str, *, annuli_mm: Sequence[tuple[float, float]],
    spectrum: Spectrum, half_angle_deg: float = _HEMISPHERE_DEG, hood: Mapping[str, float] | None = None,
    angular_breaks_deg: Sequence[float] = (), samples_per_stratum: int = _DEFAULT_SAMPLES, seed: int = 0,
    relative_tolerance: float = _FORWARD_REL_TOL, pilot_samples_per_stratum: int = 0,
    work_limits: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Independently estimate finite-annulus mean acceptance from object-side scrambled Sobol samples.

    Start with a disc (0, reference_radius_mm). Every bin is [inner, outer) in mm. Angular breaks
    allocate the same number of proposals per disjoint stratum, each weighted by its projected solid
    angle. The two estimates use independent scrambles and a power-of-two sample count and its half.
    An optional independent pilot concentrates three quarters of proposals near observed contributors.
    The rest still cover the entire domain and every proposal uses the mixture density.
    """
    try:
        limits = ForwardRadiometryLimits.model_validate({} if work_limits is None else work_limits)
    except ValueError as exc:
        raise RadiometryError(str(exc)) from None
    _integer(samples_per_stratum, "samples_per_stratum", _MIN_SAMPLES, min(2**_SOBOL_BITS, limits.samples_per_stratum))
    if samples_per_stratum & (samples_per_stratum - 1):
        raise RadiometryError("samples_per_stratum must be a power of two")
    _integer(seed, "seed", 0, _MAX_SEED)
    _integer(pilot_samples_per_stratum, "pilot_samples_per_stratum", 0, min(2**_SOBOL_BITS, limits.pilot_samples_per_stratum))
    if pilot_samples_per_stratum and (pilot_samples_per_stratum < _MIN_SAMPLES
                                      or pilot_samples_per_stratum & (pilot_samples_per_stratum - 1)):
        raise RadiometryError(f"pilot_samples_per_stratum must be 0 or a power of two of at least {_MIN_SAMPLES}")
    tolerance = _number(relative_tolerance, "relative_tolerance")
    if not isinstance(angular_breaks_deg, (Sequence, np.ndarray)) or isinstance(angular_breaks_deg, (str, bytes)):
        raise RadiometryError("angular_breaks_deg must be a sequence of angles")
    breaks = [_number(x, "angular break") for x in angular_breaks_deg]
    sampling = {"samples_per_stratum": samples_per_stratum, "angular_breaks_deg": breaks,
                "seed": seed, "relative_tolerance": tolerance, "pilot_samples_per_stratum": pilot_samples_per_stratum}
    if work_limits is not None:
        sampling["work_limits"] = limits.model_dump()
    pupil, doc, lines, blocked = _setup(request, observation_id, spectrum, half_angle_deg, hood, "forward_annuli", sampling)
    angles = [0.0, *breaks, doc["conditions"]["half_angle_deg"]]
    if any(b <= a for a, b in zip(angles, angles[1:])):
        raise RadiometryError("angular breaks must increase strictly inside the illumination cone")
    edges = [math.sin(math.radians(angle))**2 for angle in angles]
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise RadiometryError("angular strata must have positive projected solid angle")
    try:
        annuli = [(_number(a, "inner radius", allow_zero=True), _number(b, "outer radius")) for a, b in annuli_mm]
    except (TypeError, ValueError):
        raise RadiometryError("annuli_mm requires finite, nonnegative (inner_mm, outer_mm) pairs") from None
    if not annuli or annuli[0][0] != 0 or any(not 0 < math.pi * (b - a) * (b + a) < math.inf for a, b in annuli):
        raise RadiometryError("start with an axial disc and give each annulus finite positive area")

    def rule(line: PupilLine) -> list[tuple[_Estimate, _Estimate]]:
        coarse = _annuli(line, annuli, edges, samples_per_stratum // 2, seed, pilot_samples_per_stratum)
        fine = _annuli(line, annuli, edges, samples_per_stratum, seed + 1, pilot_samples_per_stratum)
        return list(zip(coarse, fine, strict=True))

    grids = [_integrate(pupil, nm, blocked.get(nm), len(annuli), rule) for nm, _ in lines]
    locations = [{"inner_radius_mm": a, "outer_radius_mm": b, "area_mm2": math.pi * (b - a) * (b + a)}
                 for a, b in annuli]
    return _finish(doc, lines, grids, locations, "incident projected flux per unit radiance and annular area")


__all__ = ["MODEL", "RadiometryError", "forward_annuli", "relative_illumination"]
