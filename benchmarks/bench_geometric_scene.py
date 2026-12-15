"""Measure the contrast error of dense geometric rendering at fixed detector pitch.

Run ``python benchmarks/bench_geometric_scene.py --json contrast.json`` from a checkout.
The complete phase scans and the derivation of the reference are described in
``docs/engine/GEOMETRIC_IMAGE.md``. No catalog, external scene or renderer override is needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from os_optics import __version__
from os_optics.results import geometric_scene
from os_optics.results.geometric_psf import GeometricPSFCell, GeometricPSFGrid

SIZE = 64
FIELDS = (-32.0, 32.0)
EXTENT_DEG = (64.0, 64.0)
WAVELENGTH_NM = 550.0
PITCH_MM = 1.0
COPIES = 512
PHASES = tuple(i / 32 for i in range(32))
FREQUENCIES = tuple(i / 32 for i in range(17))


def _grid(phase: float, copies: int) -> GeometricPSFGrid:
    cells = []
    weights = np.full(2 * copies, 1 / (2 * copies))
    for y in FIELDS:
        for x in FIELDS:
            # Move only the chief. Both absolute hits, including their total weights, stay fixed.
            uv = np.repeat([[x, y], [x + 2, y]], copies, axis=0)
            cells.append(GeometricPSFCell(x, y, WAVELENGTH_NM, uv, weights, (x + phase, y), 1.0))
    return GeometricPSFGrid(FIELDS, FIELDS, (WAVELENGTH_NM,), tuple(cells))


def _measure(grid: GeometricPSFGrid, source: np.ndarray) -> tuple[geometric_scene.GeometricImage, float, float]:
    image = geometric_scene.render_geometric_image(
        grid, source, field_extent_deg=EXTENT_DEG, detector_shape=(SIZE, SIZE), pixel_pitch_mm=PITCH_MM,
    )
    # Whole periods, away from both the two-pixel ray displacement and detector spill.
    interior = image.pixels[20, 16:48, 0]
    high, low = float(interior.max()), float(interior.min())
    modulation = (high - low) / (high + low)
    launched, transmitted, inside, outside = (
        float(a[0]) for a in (image.launched_weight, image.transmitted_weight, image.inside_weight, image.outside_weight)
    )
    residual = max(abs(launched - source.sum()), abs(transmitted - launched),
                   abs(transmitted - inside - outside), abs(inside - image.pixels.sum()))
    return image, modulation, float(residual)


def _example(image: geometric_scene.GeometricImage, modulation: float) -> dict:
    return {
        "pixels": image.pixels[20, 20:26, 0].tolist(), "modulation": modulation,
        "launched": float(image.launched_weight[0]), "transmitted": float(image.transmitted_weight[0]),
        "inside": float(image.inside_weight[0]), "outside": float(image.outside_weight[0]),
    }


def benchmark() -> dict:
    # Every cell sees every active source pixel. At least half the source is lit even at Nyquist.
    limit = geometric_scene._DIRECT_PAIR_LIMIT
    if not 2 * SIZE**2 <= limit < COPIES * SIZE**2:
        raise RuntimeError("The scene no longer guarantees direct and dense paths. Recheck the pair counts.")
    grids = [(_grid(phase, 1), _grid(phase, COPIES)) for phase in PHASES]
    report = {
        "engine_version": __version__, "pixel_pitch_mm": PITCH_MM, "shape": [SIZE, SIZE],
        "field_extent_deg": EXTENT_DEG, "wavelength_nm": WAVELENGTH_NM,
        "phase_steps_per_pixel": geometric_scene._CHIEF_PHASE_STEPS, "direct_pair_limit": limit,
        "copies_per_ray": [1, COPIES], "chief_phases_px": PHASES, "frequencies": [],
    }
    max_reference_error = max_ledger_error = 0.0
    for frequency in FREQUENCIES:
        # Reduce the argument before taking the cosine so the Nyquist input is exactly 1, 0, 1, 0, ...
        line = (1 + np.cos(2 * np.pi * ((frequency * np.arange(SIZE)) % 1))) / 2
        source = np.broadcast_to(line[None, :, None], (SIZE, SIZE, 1))
        # Independent exact deposition, with zero extension and the detector crop applied last.
        reference = np.convolve(line, [0.5, 0.0, 0.5])[:SIZE]
        direct, dense = [], []
        for phase, (sparse_grid, dense_grid) in zip(PHASES, grids, strict=True):
            exact, m_exact, e_exact = _measure(sparse_grid, source)
            approx, m_dense, e_dense = _measure(dense_grid, source)
            direct.append(m_exact)
            dense.append(m_dense)
            max_reference_error = max(max_reference_error, float(np.max(np.abs(exact.pixels[..., 0] - reference))))
            max_ledger_error = max(max_ledger_error, e_exact, e_dense)
            if frequency == 0.5 and phase == 9 / 16:
                report["nyquist_9_16"] = {"direct": _example(exact, m_exact), "dense": _example(approx, m_dense)}
        absolute = np.abs(np.subtract(direct, dense))
        report["frequencies"].append({
            "cycles_per_pixel": frequency, "direct": direct, "dense": dense,
            "min_dense": min(dense), "max_dense": max(dense), "max_abs_error": float(absolute.max()),
            # DC and the two-ray cancellation at 1/4 cycle/pixel have no reference contrast.
            "max_relative_error": None if frequency in (0.0, 0.25) else float(np.max(absolute / direct)),
        })
    report["max_direct_pixel_error"] = max_reference_error
    report["max_weight_residual"] = max_ledger_error
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="write the full phase scan to this file")
    args = parser.parse_args()
    report = benchmark()
    print("cycles/pixel    direct   dense min   dense max   max |difference|")
    for row in report["frequencies"]:
        print(f"{row['cycles_per_pixel']:12.5f}  {row['direct'][0]:8.6f}    {row['min_dense']:.6f}"
              f"    {row['max_dense']:.6f}    {row['max_abs_error']:.6f}")
    print("9/16 pixel at Nyquist", json.dumps(report["nyquist_9_16"]))
    print("Max direct pixel error", report["max_direct_pixel_error"])
    print("Max weight residual", report["max_weight_residual"])
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
