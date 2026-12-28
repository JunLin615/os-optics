# Full-pupil geometric image formation

`trace_geometric_psf_grid` returns weighted samples on the observation plane for
each field angle and wavelength. `deposit_geometric_psf` rasterizes a single PSF
in absolute detector coordinates. `render_geometric_image` forms a whole image
from a spatially varying PSF grid and a linear spectral scene. The three
functions use float64 coordinates and weights.

```python
import numpy as np
from os_optics.results import load_run
from os_optics.results.geometric_psf import trace_geometric_psf_grid
from os_optics.results.geometric_scene import deposit_geometric_psf, render_geometric_image

grid = trace_geometric_psf_grid(
    load_run("run"), "image_plane", source_id="source",
    field_x_deg=(-3, 0, 3), field_y_deg=(-2, 0, 2), wavelengths_nm=(550,),
    launch_grid=128,
)
point = deposit_geometric_psf(grid.cells[4], detector_shape=(400, 600), pixel_pitch_mm=0.015)

scene = np.ones((200, 300, 1), dtype=np.float64)
scene[:, 150:, :] = 0.0
image = render_geometric_image(
    grid, scene, field_extent_deg=(6, 4),
    detector_shape=(400, 600), pixel_pitch_mm=0.015,
)
```

The scene is a density of incident weight per square degree on a centered
angular rectangle. Increasing the source sampling at the same density and
angular extent preserves its total incident weight. Array columns increase in
field x or plane u, and rows decrease in field y or plane v. The last dimension
in the scene and detector images follows the requested wavelength order. A
detector pixel value is integrated linear weight at that pixel.

The renderer interpolates chief-ray position and blends neighboring PSFs on
the **source** grid. For each contributing PSF, it uses the full geometric
support in physical detector units. Sparse patches add the chief position and ray
offset before depositing on the detector. Dense patches interpolate chief
positions on a one-eighth-pixel phase grid and use a kernel deposited once for
each phase. Phase-grid points retain their exact combined position. Between
phase-grid points, the interpolation moves the chief by at most one-eighth
pixel per axis. Linear convolution uses a zero boundary at the
detector window. An offset can be skipped during convolution only when its
entire raster footprint lies beyond the detector for that source patch. Its
weight remains in the ledger. The detector and convolution working-size limit
raises an error and can be increased with `max_working_pixels` in the Python API.

The point raster's ledger uses the cell's original units. The scene ledger
uses the source's incident units and reports four totals per wavelength:

| Quantity | Definition |
| --- | --- |
| `launched_weight` | Integrated incident weight across the source scene. |
| `transmitted_weight` | Weight arriving at the observation plane before applying the detector window. |
| `inside_weight` | Weight deposited in the detector raster, equal to the pixel sum. |
| `outside_weight` | Weight beyond the detector raster, including fractional deposition across its edge. |

`transmitted_weight` equals `inside_weight + outside_weight` to floating-point
accuracy. `launched_weight - transmitted_weight` measures losses in the direct
optical route. This incorporates the trace's chosen pupil and weighting model.

For convergence checks, vary pupil sampling, field-grid spacing, and detector
pitch independently. When increasing source resolution, keep its angular
extent, linear density, and detector pitch fixed. Use encircled energy and a
linear step response at fixed millimetre offsets to compare tail transport.
Perform display encoding and exposure only after the linear image and energy
ledger have been produced.

Each field and wavelength considers N² pupil candidates for `launch_grid=N`.
Both tracing and export accept a per-call `work_limits` dictionary with an optional `launch_grid` ceiling
(default 512, CLI `--max-launch-grid`). The export records an explicit limit beside the requested count.

## Contrast at subpixel offsets

At Nyquist, a chief offset of 9/16 pixel reduces Michelson modulation from
**1.000 to 0.875** in a synthetic two-ray scene. Both runs transmit 2048
units of weight, deposit 2016 inside the detector and lose 32 outside.
Conservation alone cannot establish contrast accuracy.

Run the [benchmark](../../benchmarks/bench_geometric_scene.py) from the repository root.
It prints the envelope and saves the direct and dense measurements for each of
544 phase and frequency pairs, plus one checkerboard with offsets on both axes.
The [regression tests](../../tests/test_bench_geometric_scene.py) compare
the full scan with the analytical response.

```sh
python benchmarks/bench_geometric_scene.py --json contrast.json
```

### Reproduction

The 64 × 64 source covers 64° × 64° at 550 nm. The centered 64 × 64 detector has
1 mm pitch. At all four field corners `(x, y) = (±32°, ±32°)`, the two absolute
hits in mm are `(x, y)` and `(x + 2, y)`, each of weight 1/2. Only the chief
`(x + p, y)` moves. The horizontal phase `p` spans one pixel in steps of 1/32.
One copy of each ray uses direct deposition. Splitting each ray into 512 equal
copies triggers dense convolution with identical absolute positions and total weight.

Each source row is `s[j] = (1 + cos(2π f j)) / 2`, sampled at all frequencies
`f = k/32` cycles/pixel for integers `k = 0…16`. The independent exact detector
row is `d[j] = (s[j] + s[j−2]) / 2` with zero outside the source. The benchmark
checks every direct pixel against this row. It measures `(max − min)/(max + min)`
over columns 16 through 47 of row 20, covering whole periods away from the edges.
Here are selected results across the 32 chief phases.

| Cycles/pixel | Direct | Dense minimum | Dense maximum | Max absolute difference |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 |
| 0.0625 | 0.923880 | 0.919484 | 0.923880 | 0.004395 |
| 0.125 | 0.707107 | 0.694163 | 0.707107 | 0.012944 |
| 0.25 | 0 | 0 | 0 | 0 |
| 0.375 | 0.707107 | 0.631663 | 0.707107 | 0.075444 |
| 0.46875 | 0.980785 | 0.859365 | 0.980785 | 0.121420 |
| 0.5 | 1 | 0.875 | 1 | 0.125 |

At 0.5 cycles/pixel, the direct bright/dark pair is 1/0. Dense modulation is
1 at 1/2 and 5/8 pixel, 0.90625 at 17/32 and 19/32, and 0.875 at 9/16
(bright/dark 0.9375/0.0625). DC is flat. At 0.25 cycles/pixel the two hits
cancel the sinusoid. Both have undefined relative error, reported as `null`.

### Interpreting the envelope

Let `t` be the fractional part of `8p`. The two adjacent phase nodes place
each hit at offsets `−t/8` and `(1−t)/8` with weights `1−t` and `t`.
Linear deposition moves a fraction `a = t(1−t)/8` into each neighboring
column, leaving `1−2a` in the center. For these interior sinusoids the
resulting fractional loss in nonzero modulation is `4a sin²(π f)`.
It peaks halfway between nodes at `sin²(π f)/8`. This one-axis envelope
applies to the horizontal, integer-hit scene.

The same interpolation on both axes can lose more contrast. In the
`checkerboard_9_16` case, illuminate pixels where the row and column sum
is even and move the chief by 9/16 pixel on each axis. The two interior
responses multiply. Direct deposition still gives modulation 1, while the
dense result is `0.875² = 0.765625` (bright/dark 0.8828125/0.1171875).
The edge spill rises from 32 to 34.9677734375 units. Both ledgers close at
2048. These synthetic examples give no general accuracy bound for other
PSFs or detector crops and do not explain differences with other software.

### Choosing a reference

For a quantitative result, compare the contrast difference with the measurement's
error budget. To obtain a direct reference on a small scene, keep the full source
shape and field extent. Render disjoint groups of source pixels with all other
values set to zero, then add the linear detector arrays. Keep the number of
active pixels per group times the largest ray count in any cell at or below
the [current direct limit](../../src/os_optics/results/geometric_scene.py) of
1,000,000 pairs. With 512 copies of each ray, a group of eight complete
source rows has at most `8 × 64 × 1024 = 524,288` pairs per cell. For both
9/16-pixel targets the benchmark checks the summed image, including the
edges, and all four weight totals against the two-ray direct reference.
The JSON records the largest errors under `grouped`.

The current API selects the path automatically. For quantitative work we
recommend adding an **optional direct mode** that processes rays in batches
while keeping the default renderer. With `N` phase steps per pixel the worst Nyquist loss
in this example is `1/N`. Doubling to 16 makes 9/16 exact but moves a 0.0625
loss to 17/32. A loss below 1% at every phase of this Nyquist target would
require more than 100 phase steps per pixel.
