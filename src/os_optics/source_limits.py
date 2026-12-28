"""Source work estimates shared by Project lowering and direct Engine requests."""

from __future__ import annotations

from collections.abc import Iterator

from ._vendor.shared_contracts.optical_design.source import (
    GaussianBeamSourceV1, SampledFieldSourceV1, SampledIntensitySourceV1, SourceModelV1, SpeckleSourceV1,
)
from .config import NumericalConfig
from .contracts.components import ExtendedEmitter, SourceSpec


def _counts(source: SourceModelV1 | SourceSpec | ExtendedEmitter) -> Iterator[tuple[str, int]]:
    """Counts available before expanding a density, sampling an emitter or generating a screen."""
    if isinstance(source, (GaussianBeamSourceV1, SourceSpec)):
        density = source.spectral_density
        if density is not None:
            yield "max_density_lines", density.line_count
            if hasattr(density.shape, "density"):
                yield "max_density_rows", len(density.shape.density)
        return
    if isinstance(source, ExtendedEmitter):
        yield "max_emitter_samples", source.sample_count
        pattern = source.speckle or source.field or source.intensity_map
        if pattern is None:
            return
        longest = max(pattern.grid.columns, pattern.grid.rows)
        if source.speckle is not None:
            yield "max_speckle_grid_samples", longest
            yield "max_speckle_realizations", source.speckle.realizations
        else:
            yield "max_source_grid_samples", longest
        return
    if isinstance(source, (SampledFieldSourceV1, SpeckleSourceV1)):
        yield "max_emitter_samples", source.ray_sampling.sample_count
        grid = source.grid
    elif isinstance(source, SampledIntensitySourceV1):
        yield "max_emitter_samples", source.sampling.sample_count
        grid = source.intensity_map.grid
    else:
        yield "max_emitter_samples", source.sampling.sample_count
        return
    longest = max(grid.column_count, grid.row_count)
    if isinstance(source, SpeckleSourceV1):
        yield "max_speckle_grid_samples", longest
        yield "max_speckle_realizations", source.realizations
    else:
        yield "max_source_grid_samples", longest


def source_budget_excess(source: SourceModelV1 | SourceSpec | ExtendedEmitter, cfg: NumericalConfig) -> tuple[str, int, int] | None:
    """First violated setting, requested work and limit, before resampling or truncation."""
    for name, count in _counts(source):
        limit = getattr(cfg, name)
        if count > limit:
            return name, count, limit
    return None


def source_budget_problem(source: SourceModelV1 | SourceSpec | ExtendedEmitter, cfg: NumericalConfig) -> str | None:
    excess = source_budget_excess(source, cfg)
    if excess is None:
        return None
    name, count, limit = excess
    return f"source requires {count}, above compute_budget.{name} = {limit}"
