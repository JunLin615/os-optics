# Averaging a periodic LCOS response

Use `os_optics.results.modulator_subframes.mean_focal_irradiance` for a detector
integrating one full period of a fixed LEVELS pattern under stationary illumination.
The analysis uses the [static field kernel](../../src/os_optics/results/modulator_field.py)
for each positive-weight sample. It accepts the ordinary LCOS model and a
FOURIER_LENS request with complex output disabled.

```python
from os_optics.results.modulator_subframes import mean_focal_irradiance

result = mean_focal_irradiance(
    model, pattern, beams, request, samples, period_s=period, max_frames=budget,
)
irradiance = result.arrays["relative_irradiance_per_mm2"]
```

Supply synchronized samples, for example the output of
`os_optics_lc.engine.iter_subframe_phase_responses`. Engine has no LC dependency.
Each sample provides these attributes.

- `time_s` increases strictly from the common frame origin in the interval
  `[0, period_s)`. The origin corresponds to the start of the drive cycle.
- `weight` is a nonnegative fraction of the exposure. The sum must be one
  within an absolute rounding allowance of 1e-12. Times alone do not define
  quadrature weights.
- `response` is a static tabulated response at the selected wavelength, with
  the same number of levels throughout. It replaces the model's tables only
  for that sample. Keep the physical level mapping and polarization axes fixed.

The caller sets `max_frames` to bound work, including zero-weight samples.
Each propagation retains the static work limits. The reduction keeps one
accumulated map and per-sample scalar evidence. Exhausting the budget or a
static analysis error aborts the result. No partial exposure is renormalized.

Read the grid from `u_mm` and `v_mm`. Values are relative to incident array
power. The average is the sum of each irradiance map times its weight.
A pure phase piston preserves the entire map even when the mean field vanishes.
A patterned device can change the propagating-power normalization at each
instant. Compare with separate normalized static analyses on the same grid.

Inspect `result.scalars["frames"]` for times, weights and sources. Each
positive-weight entry has `scalars` from the static result, including response
digest, model validity, polarization limitations and normalization.
Keep the input tables, model, pattern, beam definitions and request for replay.
The reduction does not establish temporal convergence or repair unresolved
static estimates. The caller owns waveform sampling and synchronization.
The operation is in memory and leaves Project and run serialization unchanged.
