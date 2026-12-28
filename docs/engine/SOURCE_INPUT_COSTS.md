# Source preparation costs

Use these measurements when sizing [sampled sources](PHYSICS_SCOPE.md#p8b-sampled-sources-intensity-patterns-sampled-complex-fields-speckle)
and continuous spectra. Each row changes one input. The numbers cover **one operation for one source**.
Total run cost also depends on Project loading, the optical path, branching, the number of wavelengths
and the requested analyses. Allow for those separately.

| Input | Measured operation | Smaller → larger | CPU ms | Peak extra bytes |
| --- | --- | --- | ---: | ---: |
| `max_emitter_samples` | Generate five Sobol coordinates per sample | 8192 → 65536 rays | 0.7631 → 7.9081 | 656408 → 5243928 |
| `max_density_lines` | Integrate a top hat | 32 → 256 bins | 0.0089 → 0.0441 | 1921 → 19097 |
| `max_density_rows` | Integrate a table into 64 bins | 512 → 4096 rows | 1.8025 → 14.8357 | 5464 → 5464 |
| `max_source_grid_samples` | Lower an intensity map | 128² → 256² points | 0.2262 → 0.9503 | 131920 → 525024 |
| `max_source_grid_samples` | Lower and check a sampled field | 128² → 256² points | 1.0995 → 3.7976 | 1097885 → 4386069 |
| `max_speckle_grid_samples` | Lower and check one speckle screen | 128² → 256² points | 2.1872 → 10.3310 | 3091041 → 10562138 |
| `max_speckle_realizations` | Lower and check speckle at 128² | 1 → 8 screens | 2.1872 → 16.5348 | 3091041 → 3091627 |

## Estimating a change

- [Sobol points](../../src/os_optics/optics/rays/emitter_samples.py) occupy 40 bytes per sample.
  Index and direction calculations need temporary arrays too. The number of bit passes grows with the
  bit length of the sample count. This measurement ends before conversion to launch rays.
- [Quadrature](../../src/os_optics/optics/interference/spectrum.py) returns one wavelength and weight
  per bin. A table adds two input values per row. At each bin edge the integral visits rows from the
  start of the table up to that edge, so raising both counts can multiply the work. The table and
  top hat here both give unit density over 550–650 nm. A separate spectrum convergence calculation
  also integrates twice as many bins and evaluates coherence.
- [Pattern lowering](../../src/os_optics/scene/lower.py) converts Project values to float64 arrays.
  A map takes 8 bytes per grid point. A field retains two planes (weights and phase) and uses
  temporary arrays for phase step and gradient checks. The measurements use uniform illumination,
  0.01 mm pitch and 633 nm wavelength. The sampled field has flat phase.
- [Speckle generation](../../src/os_optics/optics/fields/source_fields.py) pads each side by
  `ceil(3 × correlation length / pitch)` points before convolution. Here a 0.04 mm correlation length
  adds 12 points on each side, so a 128 × 128 screen starts with 152 × 152 white deviates.
  Increasing that length at fixed pitch increases both the padded area and the kernel widths.
  The screens use 0.05 rad RMS and consecutive seeds starting at 42. Lowering checks one at a time,
  so more screens mainly increase CPU time.

## Reproduce

Run [the benchmark](../../benchmarks/bench_source_inputs.py) from a checkout with dependencies installed.

```sh
uv run --no-sync python benchmarks/bench_source_inputs.py
```

Measured on Engine [2ea3a4f](https://github.com/JunLin615/os-optics/commit/2ea3a4f580cc56d4a788804783607a9dd0d2a221),
Linux x86-64, CPython 3.14.10, NumPy 2.5.3. The script builds the input contracts first,
warms each operation once and takes the median process CPU time of five calls.
A separate call records peak traced allocations with `tracemalloc`. This leaves out the input
contracts, interpreter startup and any allocations outside the tracer. Results vary by runtime
and machine. Use them as sizing examples only.
