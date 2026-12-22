"""Complex diffraction transfer of the lines of one source on a shared physical plane.

The Debye calculation can centre a small map on each line's own point, projected
onto this plane. Its coordinates in the Fourier kernel must include the displacement
from the common origin. Otherwise lateral colour disappears, even with complex OTFs.
Only the two line spreads of a map need to survive until the frequency grid is known.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..contracts.analysis import Convergence, ConvergenceMethod, ModelBasis, Quantity, QuantityScope
from ..contracts.basis import merge_bases
from ..contracts.components import SourceSpec
from ..contracts.imaging import ImagingRequestV1
from ..errors.status import QuantityState

POLYCHROMATIC_VERSION = "1.3"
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


@dataclass(frozen=True)
class LineSpread:
    """One spectral line at one grid. A failed sample carries its evidence and no distributions."""

    evidence: dict[str, Any]
    coordinates_mm: np.ndarray | None = None
    distributions: np.ndarray | None = None

    def otf(self, frequencies: np.ndarray) -> np.ndarray:
        """Both directions at the requested frequencies, normalized by each distribution's sampled DC."""

        assert self.coordinates_mm is not None and self.distributions is not None
        phase = -2j * math.pi * frequencies[:, None] * self.coordinates_mm[:, None, :]
        return (np.exp(phase) * self.distributions[:, None, :]).sum(axis=2) / self.distributions.sum(axis=1)[:, None]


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

    def _combine(self, level: int, row: dict[str, Any], frequencies: np.ndarray, resolved: np.ndarray) -> np.ndarray:
        """Archive the signed per-line contributions and their sum before taking any magnitude."""

        combined = np.zeros((2, len(frequencies)), dtype=np.complex128)
        for (index, weight), record in zip(self.weights.items(), row["lines"], strict=True):
            transfer = np.zeros_like(combined)
            transfer[:, resolved] = self.samples[index][level].otf(frequencies[resolved])
            transfer[:, frequencies == 0] = 1.0
            for axis, direction in enumerate(DIRECTIONS):
                record["otf_" + direction] = _curve(transfer[axis], resolved)
            combined += weight * transfer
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
            model_id=model_id, name="polychromatic optical transfer on a common image plane", version=POLYCHROMATIC_VERSION,
            assumptions=(
                "The line models supply their pupil irradiances, direction-space optical paths and incoherent polarization components.",
                "The first selected source line on the finest grid defines the plane, origin and tangential and sagittal axes for every grid.",
                "The Fourier kernel exp(-2 pi i f x) includes each line's displacement in mm. Each line is normalized by its sampled DC.",
                "The complex OTFs add with normalized relative weights before taking the modulus. No extra throughput factor or pixel response.",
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
            "normalization": "PER_LINE_DC", "pixel_response": "NONE",
        }

        def unavailable(reason: str, message: str, state: QuantityState = QuantityState.OUT_OF_MODEL_SCOPE) -> None:
            for direction in DIRECTIONS:
                for kind in ("otf", "mtf"):
                    quantities.append(Quantity(
                        quantity_id=f"{prefix}{kind}_{direction}", name=f"polychromatic {kind.upper()}, {direction}",
                        scope=scope, basis=model_id, state=state, reason=reason, message=message,
                    ))

        grids = [request.launch_grid, 2 * request.launch_grid] if request.convergence else [request.launch_grid]
        sampling = [{"launch_grid": grid, "lines": [
            self.samples[i][level].evidence.copy() if i in self.samples else {"line_id": line["line_id"], "reason": q.reason}
            for i, line, q in zip(self.weights, lines, inputs, strict=True)
        ]} for level, grid in enumerate(grids)]
        arrays[prefix + "sampling"] = sampling
        missing = next((q for q in inputs if q.values_ref is None), None)
        if missing is not None:
            unavailable(missing.reason, f"{missing.quantity_id}: {missing.message}", missing.state)
            return
        frame = self.frame
        assert frame is not None
        arrays[prefix + "rays"] = {
            "reference_line_id": f"{self.source}#{frame.index}", "reference_point_mm": frame.reference.tolist(),
            "image_axis": frame.axis.tolist(), "tangential_axis": frame.tangential.tolist(),
            "sagittal_axis": frame.sagittal.tolist(), "crossing_index": frame.crossing, "launch_grid": grids,
        }
        failed = next((line for line in sampling[-1]["lines"] if line.get("reason")), None)
        if failed is not None:
            unavailable(failed["reason"], f"{failed['line_id']} cannot be resolved on the common image plane")
            return
        cutoff = max(line["cutoff_cyc_per_mm"] for line in sampling[-1]["lines"])
        frequencies = (np.linspace(0.0, cutoff, steps + 1) if request.frequencies_cyc_per_mm is None else
                       np.asarray(request.frequencies_cyc_per_mm, dtype=float))
        arrays[prefix + "frequencies_cyc_per_mm"] = frequencies.tolist()
        resolved = frequencies <= min(line["mtf_nyquist_cyc_per_mm"] for line in sampling[-1]["lines"])
        if not resolved.any():
            unavailable("BEYOND_NYQUIST", "all requested frequencies exceed the shared PSF sampling limit")
            return
        curves = [self._combine(level, row, frequencies, resolved) for level, row in enumerate(sampling)
                  if not any(line.get("reason") for line in row["lines"])]

        basis = merge_bases(*(q.value_basis for q in inputs), monotone=None)
        outside = next((q for q in inputs if q.state is QuantityState.OUT_OF_MODEL_SCOPE), None)
        qualified = outside or next((q for q in inputs if q.state is not QuantityState.KNOWN), None)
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
                    state=qualified.state if qualified else QuantityState.KNOWN, reason=qualified.reason if qualified else None,
                    values_ref=prefix + key, value_basis=basis, convergence=convergence,
                ))
        if differences:
            arrays[prefix + "absolute_difference"] = differences
