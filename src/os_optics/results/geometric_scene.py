"""Rasterize full-pupil geometric ray data in linear detector coordinates."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RegularGridInterpolator

if TYPE_CHECKING:
    from .geometric_psf import GeometricPSFCell, GeometricPSFGrid

_DEFAULT_MAX_WORKING_PIXELS = 16_777_216
_WEIGHT_RESIDUAL_REL_TOL = 1e-10
_DIRECT_PAIR_LIMIT = 1_000_000
_CHIEF_PHASE_STEPS = 8


@dataclass(frozen=True)
class GeometricPSFImage:
    """Detector raster and weight ledger for one field point and spectral line."""

    pixels: NDArray[np.float64]
    launched_weight: float
    transmitted_weight: float
    inside_weight: float
    outside_weight: float


@dataclass(frozen=True)
class GeometricImage:
    """Integrated detector pixel weights (H, W, K) and per-line weight ledgers."""

    pixels: NDArray[np.float64]
    launched_weight: NDArray[np.float64]
    transmitted_weight: NDArray[np.float64]
    inside_weight: NDArray[np.float64]
    outside_weight: NDArray[np.float64]


def _detector(shape, pitch, center):
    height, width = map(operator.index, shape)
    pitch = float(pitch)
    center = np.asarray(center, dtype=np.float64)
    if height < 1 or width < 1 or not math.isfinite(pitch) or pitch <= 0:
        raise ValueError("detector shape and pixel pitch must be positive")
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("detector center must be a finite (u, v) pair")
    return (height, width), pitch, center


def _deposit_into(pixels, x, y, weight):
    """Deposit joint ray coordinates and return the weight outside the raster."""
    height, width = pixels.shape
    # Exclude points with no overlap before converting floating indices to integers.
    overlap = (x > -1) & (x < width) & (y > -1) & (y < height)
    outside = float(weight[~overlap].sum())
    x, y, weight = x[overlap], y[overlap], weight[overlap]
    ix, iy = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    dx, dy = x - ix, y - iy
    for col, x_weight in ((ix, 1 - dx), (ix + 1, dx)):
        for row, y_weight in ((iy, 1 - dy), (iy + 1, dy)):
            inside = (col >= 0) & (col < width) & (row >= 0) & (row < height)
            contribution = weight * x_weight * y_weight
            np.add.at(pixels, (row[inside], col[inside]), contribution[inside])
            outside += float(contribution[~inside].sum())
    return outside


def _require_complete(cell):
    if cell.untraced_weight != 0:
        raise ValueError("detector rasterization requires a complete geometric PSF trace")


def deposit_geometric_psf(
    cell: GeometricPSFCell,
    *,
    detector_shape: tuple[int, int],
    pixel_pitch_mm: float,
    center_uv_mm: tuple[float, float] = (0.0, 0.0),
) -> GeometricPSFImage:
    """Deposit absolute ray weights, including fractional spill across the raster boundary.

    Array rows increase in the negative detector v direction. The pixel centers
    are symmetric about ``center_uv_mm`` and spaced by ``pixel_pitch_mm``.
    """
    _require_complete(cell)
    shape, pitch, center = _detector(detector_shape, pixel_pitch_mm, center_uv_mm)
    height, width = shape
    with np.errstate(over="ignore"):
        u, v = ((cell.uv_mm - center) / pitch).T
    pixels = np.zeros(shape, dtype=np.float64)
    outside = _deposit_into(pixels, u + (width - 1) / 2, -v + (height - 1) / 2, cell.weights)
    transmitted = float(cell.weights.sum())
    inside = float(pixels.sum())
    return GeometricPSFImage(pixels, cell.launched_weight, transmitted, inside, outside)


def _source_axis(nodes, extent, count, *, reverse=False):
    if len(nodes) < 2 or nodes[0] > -extent / 2 or nodes[-1] < extent / 2:
        raise ValueError("PSF field grid must span the full source extent with at least two nodes per axis")
    positions = (np.arange(count, dtype=np.float64) + 0.5) * (extent / count) - extent / 2
    if reverse:
        positions = positions[::-1]
    left = np.searchsorted(nodes, positions, side="right") - 1
    left = np.clip(left, 0, len(nodes) - 2)
    fraction = (positions - nodes[left]) / (nodes[left + 1] - nodes[left])
    for node in range(len(nodes)):
        weights = np.where(left == node, 1 - fraction, np.where(left + 1 == node, fraction, 0.0))
        live = np.flatnonzero(weights)
        if live.size:
            region = slice(live[0], live[-1] + 1)
            yield node, region, positions[region], weights[region]


def _rect(x, y, *, pad_high=0.0):
    left, top = math.floor(float(x.min())), math.floor(float(y.min()))
    right, bottom = math.ceil(float(x.max()) + pad_high), math.ceil(float(y.max()) + pad_high)
    return left, top, (bottom - top + 1, right - left + 1)


def _phase_patches(x, y, weight, shape):
    """Interpolate chief positions on a subpixel lattice, then group its phases."""
    steps = _CHIEF_PHASE_STEPS
    sub_x, sub_y = x * steps, y * steps
    ix, iy = np.floor(sub_x).astype(np.intp), np.floor(sub_y).astype(np.intp)
    fx, fy = sub_x - ix, sub_y - iy
    nodes = [
        (col, row, weight * wx * wy)
        for col, wx in ((ix, 1 - fx), (ix + 1, fx))
        for row, wy in ((iy, 1 - fy), (iy + 1, fy))
    ]
    cols, rows, weights = (np.concatenate(values) for values in zip(*nodes))
    live = weights > 0
    if not np.any(live):
        return
    cols, rows, weights = cols[live], rows[live], weights[live]
    phase = (rows % steps) * steps + cols % steps
    pixel = (rows // steps) * shape[1] + cols // steps
    order = np.argsort(phase, kind="stable")
    boundaries = np.flatnonzero(np.diff(phase[order])) + 1
    for group in np.split(order, boundaries):
        phase_y, phase_x = divmod(int(phase[group[0]]), steps)
        patch = np.bincount(pixel[group], weights=weights[group], minlength=math.prod(shape)).reshape(shape)
        yield phase_x / steps, phase_y / steps, patch


def _convolve_phases(x, y, source_weight, patch_shape, dx, dy, ray_weight, max_working_pixels):
    """Convolve integer source patches with kernels deposited at their matching phases."""
    from scipy.fft import irfftn, next_fast_len, rfftn

    max_phase = 1 - 1 / _CHIEF_PHASE_STEPS
    kernel_left, kernel_top, kernel_shape = _rect(dx, dy, pad_high=max_phase)
    blurred_shape = tuple(a + b - 1 for a, b in zip(patch_shape, kernel_shape))
    fft_shape = tuple(next_fast_len(length, real=True) for length in blurred_shape)
    if math.prod(fft_shape) > max_working_pixels:
        raise ValueError("geometric image convolution exceeds max_working_pixels")
    spectrum = np.zeros((fft_shape[0], fft_shape[1] // 2 + 1), dtype=np.complex128)
    kernel = np.zeros(kernel_shape, dtype=np.float64)
    for phase_x, phase_y, patch in _phase_patches(x, y, source_weight, patch_shape):
        kernel.fill(0)
        _deposit_into(kernel, dx - kernel_left + phase_x, dy - kernel_top + phase_y, ray_weight)
        kernel_fft = rfftn(kernel, fft_shape)
        kernel_fft *= rfftn(patch, fft_shape)
        spectrum += kernel_fft
    blurred = irfftn(spectrum, fft_shape)[:blurred_shape[0], :blurred_shape[1]]
    return kernel_left, kernel_top, blurred


def _accumulate(detector, x, y, source_weight, cell, pitch, max_working_pixels):
    """Deposit translated rays without rasterizing chief and ray offsets separately."""

    left, top, patch_shape = _rect(x, y)
    height, width = detector.shape
    # Ray support with no possible contribution to this detector is still in the
    # transmitted ledger. Excluding it here avoids allocating an unused FFT area.
    ray_weight = cell.weights / cell.launched_weight
    with np.errstate(over="ignore"):
        dx, dy = ((cell.uv_mm - cell.chief_uv_mm) / pitch).T
    dy = -dy
    visible = (
        (dx > -(left + patch_shape[1])) & (dx < width - left)
        & (dy > -(top + patch_shape[0])) & (dy < height - top)
        & (ray_weight > 0)
    )
    outside = float(source_weight.sum() * ray_weight[~visible].sum())
    if not np.any(visible):
        return outside

    dx, dy, ray_weight = dx[visible], dy[visible], ray_weight[visible]
    if len(x) * len(dx) <= _DIRECT_PAIR_LIMIT:
        return outside + _deposit_into(
            detector, (x[:, None] + dx).ravel(), (y[:, None] + dy).ravel(),
            (source_weight[:, None] * ray_weight).ravel(),
        )

    kernel_left, kernel_top, blurred = _convolve_phases(
        x - left, y - top, source_weight, patch_shape, dx, dy, ray_weight, max_working_pixels,
    )
    top, left = top + kernel_top, left + kernel_left
    first_row, last_row = max(0, top), min(height, top + blurred.shape[0])
    first_col, last_col = max(0, left), min(width, left + blurred.shape[1])
    if first_row < last_row and first_col < last_col:
        rows = slice(first_row - top, last_row - top)
        cols = slice(first_col - left, last_col - left)
        detector[first_row:last_row, first_col:last_col] += blurred[rows, cols]
        cropped = (
            blurred[:rows.start, :].sum() + blurred[rows.stop:, :].sum()
            + blurred[rows, :cols.start].sum() + blurred[rows, cols.stop:].sum()
        )
        return outside + max(float(cropped), 0.0)
    return outside + float(source_weight.sum() * ray_weight.sum())


def render_geometric_image(
    grid: GeometricPSFGrid,
    source: ArrayLike,
    *,
    field_extent_deg: tuple[float, float],
    detector_shape: tuple[int, int],
    pixel_pitch_mm: float,
    center_uv_mm: tuple[float, float] = (0.0, 0.0),
    max_working_pixels: int = _DEFAULT_MAX_WORKING_PIXELS,
) -> GeometricImage:
    """Form a geometric image of an incoherent scene in linear floating point.

    ``source`` is an (H, W, K) array of incident weight per square degree, in
    the grid's wavelength order. It covers a centered (width, height) angular
    extent. Rows sample positive to negative field y. The result contains the
    integral per detector pixel. It includes optical throughput and applies a
    zero boundary at the detector window. Dense patches interpolate the chief
    phase on a one-eighth-pixel lattice and convolve once-deposited phase kernels.
    The working-size limit applies to a detector plane or a convolution.
    """
    shape, pitch, center = _detector(detector_shape, pixel_pitch_mm, center_uv_mm)
    max_working_pixels = operator.index(max_working_pixels)
    if max_working_pixels < 1:
        raise ValueError("max_working_pixels must be positive")
    if math.prod(shape) > max_working_pixels:
        raise ValueError("detector plane exceeds max_working_pixels")
    source = np.asarray(source, dtype=np.float64)
    fx = np.asarray(grid.field_x_deg, dtype=np.float64)
    fy = np.asarray(grid.field_y_deg, dtype=np.float64)
    bands = len(grid.wavelengths_nm)
    if source.ndim != 3 or min(source.shape) < 1 or source.shape[2] != bands:
        raise ValueError("source must have shape (height, width, grid wavelengths)")
    if not np.all(np.isfinite(source)) or np.any(source < 0):
        raise ValueError("source must contain finite nonnegative linear weights")
    source_height, source_width, _ = source.shape
    field_width, field_height = map(float, field_extent_deg)
    if not all(math.isfinite(extent) and extent > 0 for extent in (field_width, field_height)):
        raise ValueError("source field extent must contain two positive finite values")
    area = (field_width / source_width) * (field_height / source_height)
    if not math.isfinite(area) or area <= 0:
        raise ValueError("source pixel angular area must be representable")
    slices_x = list(_source_axis(fx, field_width, source_width))
    slices_y = list(_source_axis(fy, field_height, source_height, reverse=True))
    for cell in grid.cells:
        _require_complete(cell)
    chiefs = np.asarray([cell.chief_uv_mm for cell in grid.cells]).reshape(len(fy), len(fx), bands, 2)
    images = np.zeros((bands, *shape), dtype=np.float64)
    transmitted = np.zeros(bands, dtype=np.float64)
    outside = np.zeros(bands, dtype=np.float64)
    launched = source.sum(axis=(0, 1)) * area
    if not np.all(np.isfinite(launched)):
        raise ValueError("integrated source weights must be finite")

    for band, detector in enumerate(images):
        mapper = RegularGridInterpolator((fy, fx), chiefs[:, :, band])
        for j, ys, ay, wy in slices_y:
            for i, xs, ax, wx in slices_x:
                cell = grid.cells[(j * len(fx) + i) * bands + band]
                if not np.any(cell.weights):
                    continue
                source_weight = (source[ys, xs, band] * wy[:, None] * wx[None, :]).ravel() * area
                active = source_weight > 0
                if not np.any(active):
                    continue
                transmitted[band] += source_weight.sum() * (cell.weights.sum() / cell.launched_weight)
                x, y = np.meshgrid(ax, ay)
                uv = mapper((y.ravel()[active], x.ravel()[active]))
                with np.errstate(over="ignore"):
                    u, v = ((uv - center) / pitch).T
                if not np.isfinite(u).all() or not np.isfinite(v).all():
                    raise ValueError("chief ray mapping exceeds the detector coordinate range")
                outside[band] += _accumulate(
                    detector, u + (shape[1] - 1) / 2, -v + (shape[0] - 1) / 2,
                    source_weight[active], cell, pitch, max_working_pixels,
                )

    # Exact convolution of nonnegative inputs is nonnegative. Remove negatives
    # introduced by FFT roundoff without thresholding any positive ray weights.
    np.maximum(images, 0, out=images)
    inside = images.sum(axis=(1, 2))
    residual = transmitted - (inside + outside)
    if np.any(~np.isfinite(residual)) or np.any(np.abs(residual) > _WEIGHT_RESIDUAL_REL_TOL * transmitted):
        raise ValueError("detector accumulation failed to conserve transmitted weight")
    return GeometricImage(np.moveaxis(images, 0, -1), launched, transmitted, inside, outside)
