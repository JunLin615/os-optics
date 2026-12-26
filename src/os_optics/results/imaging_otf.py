"""Complex diffraction transfer of the lines of one source on a shared physical plane.

The Debye calculation can centre a small map on each line's own point, projected
onto this plane. Its coordinates in the Fourier kernel must include the displacement
from the common origin. Otherwise lateral colour disappears, even with complex OTFs.
Only the field on the pupil and the two line spreads of a map need to survive until the frequency grid is known.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..contracts.analysis import Convergence, ConvergenceMethod, ModelBasis, Quantity, QuantityScope
from ..contracts.basis import ValueBasis, merge_bases
from ..contracts.components import SourceSpec
from ..contracts.imaging import ImagingRequestV1
from ..diffraction.debye import scattered_at_points, scattered_on_grid
from ..errors.status import QuantityState
from .imaging_trace import RIM_SAMPLES

POLYCHROMATIC_VERSION = "1.3"
#: The spectral sum weighted by the light each line brings to the plane (``spectral_normalization`` TRANSMITTED_FLUX).
TRANSMITTED_FLUX = "TRANSMITTED_FLUX"
TRANSMITTED_FLUX_VERSION = "1.4"
#: No selected line brings light to the plane, so the ratio sum(w D H) / sum(w D) does not exist.
NO_TRANSMITTED_FLUX = "NO_TRANSMITTED_FLUX"
DC_REFERENCE = ("power through the image plane per unit irradiance on the launch plane, mm^2: the launch-plane integral of each ray's "
                "transmitted share (interfaces, coatings, samples and bulk loss along its own path)")
#: What the two spectral sums assume, after the statements both share.
LINE_DC_ASSUMPTIONS = (
    "The first selected source line on the finest grid defines the plane, origin and tangential and sagittal axes for every grid.",
    "The Fourier kernel exp(-2 pi i f x) includes each line's displacement in mm. Each line's transfer has unit value at zero frequency.",
    "The complex OTFs add with normalized relative weights before taking the modulus. No extra throughput factor or pixel response.",
)
FLUX_ASSUMPTIONS = (
    "The first selected source line that reaches the plane defines, on the finest grid, its origin and tangential and sagittal axes.",
    "The Fourier kernel exp(-2 pi i f x) includes each line's displacement in mm. Each line's transfer H has unit value at zero frequency.",
    "Each weight w is an incident power per unit area, uniform over that line's launch disc. The transmitted DC D is the launch-plane "
    "integral of the rays' transmitted share, in mm^2.",
    "The curves are sum(w D H) / sum(w D), with the modulus taken last. The source power enters once, through w. No pixel response.",
)
#: Added to either set when the request asks for the observation plane itself.
OBSERVATION_PLANE_ASSUMPTION = "The common plane is the observation plane. The first line gives the origin and the axes on it."
DIRECTIONS = ("tangential", "sagittal")


def selected_weights(source: SourceSpec, request: ImagingRequestV1, lines: dict[int, float],
                     tolerance_nm: float) -> dict[int, float]:
    """Resolve weights by spectral index. Never drop a missing or ambiguous colour and redistribute its weight."""

    declared = [(line.wavelength_nm, line.weight) for line in source.spectrum] or [(source.wavelength_nm, 1.0)]
    if request.wavelengths_nm is None:
        weights = {index: weight for index, (_, weight) in enumerate(declared)}
    else:
        weights = {}
        for position, wavelength in enumerate(request.wavelengths_nm):
            matches = [i for i, (w, _) in enumerate(declared) if abs(w - wavelength) <= tolerance_nm]
            if len(matches) != 1 or matches[0] in weights:
                raise ValueError(f"{source.source_id}: wavelengths_nm must select distinct, unambiguous source lines ({wavelength} nm)")
            index = matches[0]
            weights[index] = request.spectral_weights[position] if request.spectral_weights else declared[index][1]
    if weights.keys() != lines.keys() or any(declared[i][0] != w for i, w in lines.items()):
        raise ValueError(f"{source.source_id}: the run must identify every selected source line by index and wavelength")
    # Scale before summing so even very large finite relative weights can be normalized.
    largest = max(weights.values())
    total = math.fsum(w / largest for w in weights.values())
    return {i: (weights[i] / largest) / total for i in lines}


#: Where the transfer of a line comes from: pairs of points of its pupil, or its map where no smooth map orders the pupil.
PUPIL_PAIRS, POINT_IMAGE_MAP = "PUPIL_PAIRS", "POINT_IMAGE_MAP"


@dataclass(frozen=True)
class PupilField:
    """The field on one traced pupil, for the transfer of its image without a map (:meth:`transfer`).

    ``cells`` are the rays' columns and rows on the launch grid, ``directions`` their direction cosines along the image's two axes and
    ``solid`` the area each fills of them. ``fields`` (components, rays) is the field per unit of that area without its phase. ``path``
    is the optical path about the reference point, and ``spot`` the ray's place in the image: the path falls by it per unit of direction."""

    wavelength_mm: float  # in the image medium, for lengths in it
    count: int  # cells along one axis of the launch grid
    cells: np.ndarray
    directions: np.ndarray
    solid: np.ndarray
    fields: np.ndarray
    path: np.ndarray
    spot: np.ndarray
    spacing: float  # largest step of the direction cosines between neighbouring rays
    lit: np.ndarray  # the part of each ray's cell that is lit: a bit per point of ``imaging_trace.RIM_PATTERN``
    offset: np.ndarray  # each ray's place from the middle of its cell, in cells
    cell_of: Callable[[np.ndarray], np.ndarray]  # the smooth map from direction cosines to launch cells

    def transfer(self, frequencies: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The complex transfer (2, frequencies) along both axes, and that of the same pupil without its phase.

        It is the autocorrelation of the pupil's field, one at zero frequency. The field between the rays is read linearly from the three
        around it, each continued along its own optical path to first order. A cell without a ray holds no light, and two cells on the pupil's
        rim overlap by the points lit in both: exactly at a shift by whole cells, linearly between. The triangle's long
        side lies towards the shift: with all four rays of the cell, the corners of the pixelated rim would each cost light, and a shift
        oblique to the grid by less than a cell would lose up to 1.4 times too much."""

        rays = len(self.cells)
        # (a border of empty cells. An empty cell is the extra last ray, which carries no field)
        node = np.full((self.count + 2, self.count + 2), rays)
        node[self.cells[:, 1] + 1, self.cells[:, 0] + 1] = np.arange(rays)
        fields = np.concatenate((self.fields, np.zeros((len(self.fields), 1))), axis=1)
        places, spot = (np.concatenate((v, np.zeros((1, 2)))) for v in (self.directions, self.spot))
        path = np.append(self.path, 0.0)
        # (what the smooth map misses each ray's own cell by, so that a target on a ray reads that ray alone)
        miss = np.concatenate((self.cells + self.offset - self.cell_of(self.directions), np.zeros((1, 2))))
        lit = np.append(self.lit, np.uint16(0))
        aside = np.append(np.abs(self.offset).sum(axis=1), 0.0)
        reach = 3.0 * self.spacing  # (one cell past the outermost ray, and as far again as two rays lie off the middles of their cells)
        low, high = self.directions.min(axis=0) - reach, self.directions.max(axis=0) + reach
        k = 2.0 * math.pi / self.wavelength_mm
        light = self.fields * self.solid
        whole = float(((np.conj(self.fields) * light).real.sum(axis=0) * np.bitwise_count(self.lit)).sum()) / RIM_SAMPLES
        out, ideal = np.zeros((2, 2, len(frequencies)), dtype=np.complex128)
        for axis in (0, 1):
            for j, frequency in enumerate(frequencies):
                target = self.directions.copy()
                target[:, axis] -= self.wavelength_mm * frequency
                rows = np.flatnonzero(((target >= low) & (target <= high)).all(axis=1))
                cell = self.cell_of(target[rows]) + 1.0 - self.offset[rows]
                nearest = np.clip(np.floor(cell + 0.5), 0, self.count + 1).astype(np.intp)
                cell = cell + miss[node[nearest[:, 1], nearest[:, 0]]]
                inside = ((cell >= 0.0) & (cell < self.count + 1)).all(axis=1)
                rows, cell = rows[inside], cell[inside]
                target, corner = target[rows], np.floor(cell).astype(np.intp)
                falling = np.prod(cell - 1.0 - self.cells[rows], axis=1) < 0.0  # the shift runs along the cell's other diagonal
                across, along = (cell - corner).T
                along = np.where(falling, 1.0 - along, along)
                for right in (0, 1):
                    for up in (0, 1):
                        ray = node[corner[:, 1] + up, corner[:, 0] + right]
                        step = target - places[ray]
                        # (beyond the pupil the smooth map can fold back onto it: only a cell that is there counts)
                        near = (ray < rays) & (np.abs(step) <= ((2.0 + aside[rows] + aside[ray]) * self.spacing)[:, None]).all(axis=1)
                        ahead = np.where(falling, 1 - up, up)
                        on_diagonal = np.minimum(across, along) if right else 1.0 - np.maximum(across, along)
                        off_diagonal = np.maximum(across - along if right else along - across, 0.0)
                        weight = np.where(near, np.where(ahead == right, on_diagonal, off_diagonal), 0.0)
                        weight = weight * (np.bitwise_count(self.lit[rows] & lit[ray]) / RIM_SAMPLES)
                        pairs = weight * (light[:, rows] * np.conj(fields[:, ray])).sum(axis=0)
                        difference = self.path[rows] - path[ray] + (spot[ray] * step).sum(axis=1)
                        ideal[axis, j] += pairs.sum()
                        out[axis, j] += (pairs * np.exp(1j * k * difference)).sum()
        return out / whole, ideal / whole


@dataclass(frozen=True)
class PointImage:
    """The point spread function of one pupil as its Debye sum, of unit integral over the plane, about the pupil's own reference point."""

    k: float
    directions: np.ndarray  # (2, rays): direction cosines along the plane's two axes
    modes: list[np.ndarray]  # incoherent fields, each (components, rays)
    total: float
    period_mm: float  # of the replicas that the spacing of the rays gives the sum

    def on_grid(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Per mm^2 at ``(a[j], b[i])``: a row per ``b``."""

        out = np.zeros((b.size, a.size))
        for amplitudes in self.modes:
            field = scattered_on_grid(self.k, self.directions, amplitudes, a, b)
            out = out + (np.abs(field) ** 2).sum(axis=0)
        return out / self.total

    def at(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = np.zeros(a.size)
        for amplitudes in self.modes:
            out = out + (np.abs(scattered_at_points(self.k, self.directions, amplitudes, a, b)) ** 2).sum(axis=0)
        return out / self.total


@dataclass(frozen=True)
class CombinedImage:
    """The incoherent sum of the lines' point images about the common origin: ``(share of the light, image, displacement in mm)``."""

    parts: list[tuple[float, PointImage, np.ndarray]]

    def on_grid(self, a: np.ndarray) -> np.ndarray:
        return np.sum([share * image.on_grid(a - shift[0], a - shift[1]) for share, image, shift in self.parts], axis=0)

    def at(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.sum([share * image.at(a - shift[0], b - shift[1]) for share, image, shift in self.parts], axis=0)


def map_transfer(line: np.ndarray, coordinates_mm: np.ndarray, half_mm: float, frequencies: np.ndarray, aspect: float = 1.0) -> np.ndarray:
    """Complex transfer of a point image from one line spread of its map, with all of its light: one at zero frequency.

    ``line`` holds the share of the light in each sample at ``coordinates_mm``, from the centre of a square map of half width ``half_mm``.
    The rest of the light lies beyond the map. An aperture's edge spreads it evenly in angle, as 1 / r^3 on average over the rings, so
    its line spread is ``2 / x^2`` past the map and that less ``2 / (x^2 sqrt(1 + x^2))`` within (``x`` in half widths, to one factor).
    Left out, that light is missing from the low frequencies. Dividing by the light on the map instead raises all the others.
    Straight edges send their light along their normals instead, so :class:`PupilField` serves wherever the pupil allows it.

    ``aspect`` is the scale of the light along ``line`` over that across it, as the cosine of the tilt of a plane against the light:
    along the tilt the image is longer by its inverse. ``x`` above is then ``aspect`` times the coordinate in half widths."""

    from scipy.special import sici

    x = coordinates_mm / half_mm
    root = np.sqrt(1.0 + (aspect * x) ** 2)
    within = 2.0 / (root * (1.0 + root)) * (x[1] - x[0])
    z = 2.0 * math.pi * half_mm * np.abs(frequencies)
    past = 4.0 / aspect**2 * (np.cos(z) - z * (0.5 * math.pi - sici(z)[0]))
    beyond = (past + np.cos(np.outer(z, x)) @ within) / (4.0 / aspect**2 + within.sum())
    return np.exp(-2j * math.pi * np.outer(frequencies, coordinates_mm)) @ line + (1.0 - line.sum()) * beyond


def flux_shares(weights: np.ndarray, dc: np.ndarray) -> np.ndarray:
    """Each line's share w D / sum(w D) of the light that reaches the plane, from its incident weight and transmitted DC."""

    weights, dc = np.asarray(weights, dtype=float), np.asarray(dc, dtype=float)
    if weights.ndim != 1 or weights.shape != dc.shape or not weights.size:
        raise ValueError("weights and dc must be 1-D with one entry per spectral line")
    if not all(np.isfinite(v).all() and (v >= 0.0).all() for v in (weights, dc)):
        raise ValueError("weights and dc must be finite and nonnegative")
    # Only ratios matter. Scale each factor and their product by the largest so a common rescaling neither overflows nor vanishes.
    if weights.max() == 0.0 or dc.max() == 0.0:
        raise ValueError("no spectral line transmits flux, so the combined transfer is undefined")
    flux = (weights / weights.max()) * (dc / dc.max())
    if flux.max() == 0.0:
        raise ValueError("no spectral line transmits flux, so the combined transfer is undefined")
    flux = flux / flux.max()
    return flux / math.fsum(flux)


def combine_transfer(weights: np.ndarray, dc: np.ndarray, transfers: np.ndarray) -> np.ndarray:
    """Complex transfer sum(w D H) / sum(w D) of mutually incoherent spectral lines on one plane. Take its modulus afterwards.

    ``weights`` (lines,) are the incident powers per unit area, ``dc`` (lines,) the transmitted DC per unit incident power per unit
    area, ``transfers`` (lines, ...) each line's complex transfer normalized to one at zero frequency, all in one image frame. A line
    of zero DC adds nothing whatever finite transfer it carries. Zero total flux has no transfer and raises ``ValueError``."""

    transfers = np.asarray(transfers, dtype=np.complex128)
    shares = flux_shares(weights, dc)
    if transfers.ndim < 1 or transfers.shape[0] != shares.size:
        raise ValueError("transfers must have one leading entry per spectral line")
    if not np.isfinite(transfers).all():
        raise ValueError("transfers must be finite")
    return np.asarray(np.tensordot(shares, transfers, axes=(0, 0)), dtype=np.complex128)


@dataclass(frozen=True)
class ImageFrame:
    """The selected reference point and axes of one line on the finest requested launch grid."""

    index: int
    reference: np.ndarray
    axis: np.ndarray
    tangential: np.ndarray
    sagittal: np.ndarray
    crossing: int
    route: tuple[str, ...]
    beam: np.ndarray  # mean direction of the line's light: ``axis``, unless the common plane is the observation plane
    plane: dict[str, Any] | None = None  # the observation plane, when it is the common plane


@dataclass(frozen=True)
class LineSpread:
    """One spectral line at one grid. A failed sample carries its evidence and no distributions.

    ``distributions`` are the two line spreads of its map, each sample's share of the line's light, at ``coordinates_mm`` from the
    centre of the map, which lies ``displacement_mm`` from the common origin. A line read from its ``pupil`` alone (``mtf_only``)
    has no map: neither."""

    evidence: dict[str, Any]
    coordinates_mm: np.ndarray | None = None
    distributions: np.ndarray | None = None
    half_mm: float = 0.0
    displacement_mm: np.ndarray | None = None
    pupil: PupilField | None = None  # None: the transfer comes from ``distributions``
    # With transmitted-flux weighting: the line's DC in mm^2 (0: a dark line, without distributions), None when not established.
    dc_mm2: float | None = None
    aspects: tuple[float, float] = (1.0, 1.0)
    # The image behind the line spreads, about the centre of the map, when the request asks for the combined point spread function.
    image: PointImage | None = None

    def otf(self, frequencies: np.ndarray) -> np.ndarray:
        """Both directions at the requested frequencies, about the common origin."""

        assert self.displacement_mm is not None and (self.pupil is not None or self.distributions is not None)
        own = self.pupil.transfer(frequencies)[0] if self.pupil is not None else [
            map_transfer(line, self.coordinates_mm, self.half_mm, frequencies, aspect) for line, aspect in zip(self.distributions, self.aspects, strict=True)]
        return np.stack([np.exp(-2j * math.pi * frequencies * shift) * transfer for shift, transfer in zip(self.displacement_mm, own, strict=True)])


def _curve(values: np.ndarray, resolved: np.ndarray) -> list[Any]:
    """A real array or [real, imag] pairs, null beyond the common Nyquist frequency."""

    if np.iscomplexobj(values):
        return [[float(v.real), float(v.imag)] if ok else None for v, ok in zip(values, resolved, strict=True)]
    return [float(v) if ok else None for v, ok in zip(values, resolved, strict=True)]


@dataclass
class Spectrum:
    """Compact per-source data accumulated during the existing monochromatic analysis."""

    source: str
    weights: dict[int, float]
    frame: ImageFrame | None = None
    samples: dict[int, list[LineSpread]] = field(default_factory=dict)
    by_flux: bool = False
    # Lines that end at a surface which extinguishes every ray: the surfaces of those routes, last the extinguishing one.
    extinguished: dict[int, tuple[tuple[str, ...], ...]] = field(default_factory=dict)
    # What ``report`` found: why nothing can be combined, or else the grids that can and what qualifies their numbers.
    missing: tuple[str, str, QuantityState] | None = None
    usable: list[bool] = field(default_factory=list)
    value_basis: ValueBasis | None = None
    qualified: tuple[QuantityState, str | None] = (QuantityState.KNOWN, None)

    @property
    def lit(self) -> list[int]:
        """The lines that bring light to the plane on the finest grid."""

        return [index for index in self.weights if self.samples[index][-1].dc_mm2 != 0.0]

    def shares(self, level: int) -> dict[int, float]:
        """Each line's share of the combined light at one usable grid."""

        shares = flux_shares(*self._flux(level)).tolist() if self.by_flux else self.weights.values()
        return dict(zip(self.weights, shares, strict=True))

    def _add_dark_lines(self, grids: int) -> None:
        """A line extinguished on the route the image forms along brings no light to it. On another route its fate is open."""

        for index, routes in self.extinguished.items():
            route = next((r for r in routes if self.frame is None or r == self.frame.route[:len(r)]), None)
            if route is not None:
                evidence = {"line_id": f"{self.source}#{index}", "extinguished_at": route[-1], "transmitted_dc_mm2": 0.0}
                self.samples[index] = [LineSpread(evidence, dc_mm2=0.0) for _ in range(grids)]

    def _flux(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """Incident weights and transmitted DC (mm^2) of the selected lines at one grid, in the order of the records."""

        return np.array(list(self.weights.values())), np.array([self.samples[index][level].dc_mm2 for index in self.weights], dtype=float)

    def _weigh(self, level: int, row: dict[str, Any]) -> bool:
        """Record each line's share w D / sum(w D) of the light at one grid. False when the grid cannot give them."""

        if any(line.get("transmission_reason") for line in row["lines"]):
            return False
        try:
            shares = flux_shares(*self._flux(level))
        except ValueError:
            return False
        for line, share in zip(row["lines"], shares.tolist(), strict=True):
            line["effective_weight"] = share
        return True

    def _combine_flux(self, level: int, row: dict[str, Any], frequencies: np.ndarray, resolved: np.ndarray) -> np.ndarray:
        """Archive the unit-DC transfer of every lit line and the flux-weighted complex sum."""

        transfers = np.zeros((len(self.weights), 2, len(frequencies)), dtype=np.complex128)
        for transfer, index, record in zip(transfers, self.weights, row["lines"], strict=True):
            spread = self.samples[index][level]
            if spread.dc_mm2 == 0.0:
                continue
            transfer[:, resolved] = spread.otf(frequencies[resolved])
            transfer[:, frequencies == 0] = 1.0
            for axis, direction in enumerate(DIRECTIONS):
                record["otf_" + direction] = _curve(transfer[axis], resolved)
        return self._archive(combine_transfer(*self._flux(level), transfers), row, frequencies, resolved)

    def _combine(self, level: int, row: dict[str, Any], frequencies: np.ndarray, resolved: np.ndarray) -> np.ndarray:
        """Archive the signed per-line contributions and their sum before taking any magnitude."""

        if self.by_flux:
            return self._combine_flux(level, row, frequencies, resolved)
        combined = np.zeros((2, len(frequencies)), dtype=np.complex128)
        for (index, weight), record in zip(self.weights.items(), row["lines"], strict=True):
            transfer = np.zeros_like(combined)
            transfer[:, resolved] = self.samples[index][level].otf(frequencies[resolved])
            transfer[:, frequencies == 0] = 1.0
            for axis, direction in enumerate(DIRECTIONS):
                record["otf_" + direction] = _curve(transfer[axis], resolved)
            combined += weight * transfer
        return self._archive(combined, row, frequencies, resolved)

    @staticmethod
    def _archive(combined: np.ndarray, row: dict[str, Any], frequencies: np.ndarray, resolved: np.ndarray) -> np.ndarray:
        combined[:, frequencies == 0] = 1.0
        for axis, direction in enumerate(DIRECTIONS):
            row["otf_" + direction] = _curve(combined[axis], resolved)
            row["mtf_" + direction] = _curve(np.abs(combined[axis]), resolved)
        return combined

    def report(self, request: ImagingRequestV1, monitor: str, models: list[ModelBasis],
               quantities: list[Quantity], arrays: dict[str, Any], steps: int, tolerance: float) -> None:
        prefix = f"{self.source}#poly."
        model_id = prefix + "diffraction"
        scope = QuantityScope(source_id=self.source, observation_id=monitor)
        models.append(ModelBasis(
            model_id=model_id, name="polychromatic optical transfer on a common image plane",
            version=TRANSMITTED_FLUX_VERSION if self.by_flux else POLYCHROMATIC_VERSION,
            assumptions=(
                "The line models supply their pupil irradiances, direction-space optical paths, incoherent polarization components and the light beyond their maps.",
                *(FLUX_ASSUMPTIONS if self.by_flux else LINE_DC_ASSUMPTIONS),
                *((OBSERVATION_PLANE_ASSUMPTION,) if request.image_plane == "OBSERVATION" else ()),
            ),
        ))
        by_id = {q.quantity_id: q for q in quantities}
        inputs = []
        lines = []
        for index, weight in self.weights.items():
            line_id = f"{self.source}#{index}"
            q = by_id.get(line_id + ".mtf_tangential") or by_id[line_id + ".field"]
            inputs.append(q)
            lines.append({"line_id": line_id, "wavelength_nm": q.scope.wavelength_nm, "weight": weight})
        arrays[prefix + "spectrum"] = {
            "lines": lines, "weight_basis": "REQUEST" if request.spectral_weights else "SOURCE_POWER",
            "normalization": TRANSMITTED_FLUX if self.by_flux else "PER_LINE_DC", "pixel_response": "NONE",
        }
        if self.by_flux:
            arrays[prefix + "spectrum"]["transmitted_dc_reference"] = DC_REFERENCE

        def unavailable(reason: str, message: str, state: QuantityState = QuantityState.OUT_OF_MODEL_SCOPE) -> None:
            self.missing = (reason, message, state)
            for direction in DIRECTIONS:
                for kind in ("otf", "mtf"):
                    quantities.append(Quantity(
                        quantity_id=f"{prefix}{kind}_{direction}", name=f"polychromatic {kind.upper()}, {direction}",
                        scope=scope, basis=model_id, state=state, reason=reason, message=message,
                    ))

        grids = [request.launch_grid, 2 * request.launch_grid] if request.convergence else [request.launch_grid]
        if self.by_flux:
            self._add_dark_lines(len(grids))
        sampling = [{"launch_grid": grid, "lines": [
            self.samples[i][level].evidence.copy() if i in self.samples else {"line_id": line["line_id"], "reason": q.reason}
            for i, line, q in zip(self.weights, lines, inputs, strict=True)
        ]} for level, grid in enumerate(grids)]
        arrays[prefix + "sampling"] = sampling
        dark: set[str] = set()
        no_flux = (NO_TRANSMITTED_FLUX, "no selected spectral line brings light to the image plane, so there is no image to take a "
                   "transfer function of", QuantityState.NOT_APPLICABLE)
        if self.by_flux:
            unknown = next((line for line in sampling[-1]["lines"] if line.get("transmission_reason")), None)
            if unknown is not None:
                unavailable(unknown["transmission_reason"], f"{unknown['line_id']}: {unknown['transmission_message']}, so its share of "
                            "the light at the plane is not known", QuantityState.UNKNOWN)
                return
            dark = {f"{self.source}#{index}" for index in self.weights if index in self.samples and self.samples[index][-1].dc_mm2 == 0.0}
            inputs = [q for q, line in zip(inputs, lines, strict=True) if line["line_id"] not in dark]
            if not inputs:
                unavailable(*no_flux)
                return
        missing = next((q for q in inputs if q.values_ref is None), None)
        if missing is not None:
            unavailable(missing.reason, f"{missing.quantity_id}: {missing.message}", missing.state)
            return
        frame = self.frame
        assert frame is not None
        arrays[prefix + "rays"] = {
            "reference_line_id": f"{self.source}#{frame.index}", "reference_point_mm": frame.reference.tolist(),
            "image_axis": frame.beam.tolist(), "tangential_axis": frame.tangential.tolist(),
            "sagittal_axis": frame.sagittal.tolist(), "crossing_index": frame.crossing, "launch_grid": grids,
            **({} if frame.plane is None else {"plane": frame.plane}),
        }
        failed = next((line for line in sampling[-1]["lines"] if line.get("reason")), None)
        if failed is not None:
            unavailable(failed["reason"], f"{failed['line_id']} cannot be resolved on the common image plane")
            return
        lit = [line for line in sampling[-1]["lines"] if line["line_id"] not in dark]
        usable = [not any(line.get("reason") for line in row["lines"]) for row in sampling]
        if self.by_flux:
            usable = [ok and self._weigh(level, row) for level, (ok, row) in enumerate(zip(usable, sampling, strict=True))]
            if not usable[-1]:  # (the weight of every lit line vanishes beside those of the dark ones)
                unavailable(*no_flux)
                return
        basis = merge_bases(*(q.value_basis for q in inputs), monotone=None)
        outside = next((q for q in inputs if q.state is QuantityState.OUT_OF_MODEL_SCOPE), None)
        qualified = outside or next((q for q in inputs if q.state is not QuantityState.KNOWN), None)
        self.usable, self.value_basis = usable, basis
        if qualified is not None:
            self.qualified = (qualified.state, qualified.reason)
        cutoff = max(line["cutoff_cyc_per_mm"] for line in lit)
        frequencies = (np.linspace(0.0, cutoff, steps + 1) if request.frequencies_cyc_per_mm is None else
                       np.asarray(request.frequencies_cyc_per_mm, dtype=float))
        arrays[prefix + "frequencies_cyc_per_mm"] = frequencies.tolist()
        # (a line read from its pupil alone, without a map, limits no frequency)
        resolved = frequencies <= min((line["mtf_nyquist_cyc_per_mm"] for line in lit if "mtf_nyquist_cyc_per_mm" in line), default=math.inf)
        if not resolved.any():
            unavailable("BEYOND_NYQUIST", "all requested frequencies exceed the shared PSF sampling limit")
            self.missing = None  # (the image itself needs no frequency)
            return
        curves = [self._combine(level, row, frequencies, resolved) for level, row in enumerate(sampling) if usable[level]]

        differences = {}
        for axis, direction in enumerate(DIRECTIONS):
            for kind in ("otf", "mtf"):
                key = f"{kind}_{direction}"
                arrays[prefix + key] = sampling[-1][key]
                convergence = Convergence(method=ConvergenceMethod.NONE)
                if request.convergence:
                    difference = None
                    if len(curves) == 2:
                        coarse, fine = (curve[axis] for curve in curves)
                        change = np.abs(fine - coarse) if kind == "otf" else np.abs(np.abs(fine) - np.abs(coarse))
                        differences[key] = _curve(change, resolved)
                        difference = float(change[resolved].max())
                    convergence = Convergence(
                        method=ConvergenceMethod.REFINEMENT, parameter=f"launch_grid {request.launch_grid} doubled",
                        difference=difference, converged=difference is not None and difference <= tolerance,
                    )
                quantities.append(Quantity(
                    quantity_id=prefix + key, name=f"polychromatic {kind.upper()}, {direction}", scope=scope, basis=model_id,
                    state=self.qualified[0], reason=self.qualified[1],
                    values_ref=prefix + key, value_basis=basis, convergence=convergence,
                ))
        if differences:
            arrays[prefix + "absolute_difference"] = differences
