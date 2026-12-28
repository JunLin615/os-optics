"""Measure source preparation before tracing. Run with uv run --no-sync python benchmarks/bench_source_inputs.py."""

from __future__ import annotations

import json
import platform
import statistics
import time
import tracemalloc
from collections.abc import Callable, Iterator
from functools import partial

import numpy as np

from os_optics.config import DEFAULT_NUMERICAL_CONFIG
from os_optics.contracts.components import (
    EmitterField,
    EmitterGrid,
    EmitterIntensityMap,
    EmitterSpeckle,
    ExtendedEmitter,
    SpectralDensity,
    SpectralLine,
    TabulatedSpectralShape,
    TopHatSpectralShape,
)
from os_optics.contracts.polarization import JonesVector
from os_optics.optics.interference.spectrum import quadrature_lines
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.rays.emitter_samples import sobol_points
from os_optics.scene.lower import _lower_pattern

Operation = Callable[[], object]


def spectrum(bins: int, rows: int = 0) -> Operation:
    shape = (TabulatedSpectralShape(wavelength_nm=tuple(np.linspace(550, 650, rows)), density=(1.,) * rows)
             if rows else TopHatSpectralShape(center_nm=600, fwhm_nm=100))
    density = SpectralDensity(shape=shape, band_nm=(550, 650), line_count=bins)
    return partial(quadrature_lines, density)


def pattern(kind: str, side: int, realizations: int = 1) -> Operation:
    grid = EmitterGrid(columns=side, rows=side, pitch_x_mm=0.01, pitch_y_mm=0.01)
    width = side * grid.pitch_x_mm
    jones = JonesVector(ex=(1., 0.), ey=(0., 0.))
    spec = ExtendedEmitter(
        source_id="source", spectrum=(SpectralLine(wavelength_nm=633, weight=1),), power_W=1, shape="RECTANGLE",
        size_x_mm=width, size_y_mm=width, angular_law="COLLIMATED", sample_count=128, seed=42,
        intensity_map=EmitterIntensityMap(grid=grid, values=(1.,) * grid.size,
                                          interpolation="PIECEWISE_CONSTANT") if kind == "map" else None,
        field=EmitterField(grid=grid, amplitude=(1.,) * grid.size, phase_rad=(0.,) * grid.size,
                           jones=jones) if kind == "field" else None,
        speckle=EmitterSpeckle(grid=grid, illumination="UNIFORM_RECTANGLE", illumination_size_mm=(width, width),
                               phase_rms_rad=0.05, correlation_length_mm=0.04, seed=42, realizations=realizations,
                               jones=jones) if kind == "speckle" else None,
    )
    cfg = DEFAULT_NUMERICAL_CONFIG
    return partial(_lower_pattern, spec, cfg, MaterialLibrary((), cfg), "source")


def cases() -> Iterator[tuple[str, Operation]]:
    for count in (8192, 65536):
        yield f"Sobol {count}", partial(sobol_points, count, seed=42)
    for bins in (32, 256):
        yield f"top hat {bins} bins", spectrum(bins)
    for rows in (512, 4096):
        yield f"table {rows} rows, 64 bins", spectrum(64, rows)
    for kind in ("map", "field", "speckle"):
        for side in (128, 256):
            yield f"{kind} {side} x {side}", pattern(kind, side)
    yield "speckle 128 x 128, 8 screens", pattern("speckle", 128, 8)


def measure(run: Operation) -> dict:
    """Warm once. Keep allocation tracing out of the timed samples."""
    result = run()
    if result is None or getattr(result, "out_of_scope", None) is not None:
        raise ValueError("source preparation did not succeed")
    del result
    times = []
    for _ in range(5):
        start = time.process_time_ns()
        run()
        times.append(time.process_time_ns() - start)
    tracemalloc.start()
    try:
        run()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {"median_cpu_ms": round(statistics.median(times) / 1e6, 4), "peak_bytes": peak}


if __name__ == "__main__":
    print(json.dumps({"python": platform.python_version(), "numpy": np.__version__, "platform": platform.system(),
                      "machine": platform.machine(), "samples": {name: measure(run) for name, run in cases()}}, indent=2))
