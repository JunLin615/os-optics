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
