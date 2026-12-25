# Sensor imaging of an assembled lens

[`sensor_imaging`](../../src/os_optics/results/sensor_imaging.py) gives the polychromatic transfer function, relative
illumination and distortion at stated points of a sensor. It traces the lens as built. Elements may be tilted or
decentred, so opposite fields are computed separately. [Direct radiometry](RADIOMETRY.md) remains the reference for a
centred train, and [`results imaging`](RESULTS_AND_EXPORT.md) for the beams of a run. [How close the two MTFs are](THROUGH_FOCUS.md#many-fields-or-a-dense-pupil)
is measured on an example.
See the [user guide](../en/sensor-imaging.md) for a first request.

## Entry points

| Caller | Call |
| --- | --- |
| Project | `os_optics.local.sensor_imaging(project, request, *, configuration_id, catalog, session, clock)` |
| JSON or browser | `json_api.sensor_imaging(document, request)`, and `run_results` with `{"kind": "sensor_imaging", "request": ...}` |
| Saved run | `RunResults.sensor_imaging(request)` |
| Engine request | `os_optics.results.sensor_imaging(request, sensor_request, *, clock)` |
| Command line | `os-optics project sensor-imaging PROJECT --request FILE`, `os-optics results sensor-imaging RUN --request FILE` |

The request is [`SensorImagingRequestV1`](../../src/os_optics/contracts/sensor_imaging.py)
(`os-optics schema sensor-imaging-request`). The report is JSON with the schema `os-optics.sensor-imaging`, version 1.0.
A Project call adds `project`, with the Project hash, the Engine input hash, the catalog version and the configuration.
`request_hash` identifies the lowered Engine request. Two calls with the same inputs give the same report apart from the
timings, which appear only when the caller passes a `clock`. A [runnable example](../../examples/sensor_imaging/evaluate.py)
keeps its Project, request and report beside it.

## Frames and units

- Lengths are in mm, wavelengths are vacuum wavelengths in nm, and frequencies are in cycles/mm on the sensor.
- `optical_axis` is the nominal axis from object to image. It defaults to the sensor normal, so state it for a tilted
  sensor. Field angles, focus shifts and the surface order refer to it.
- A field at angle `t` and azimuth `p` sends light along `cos t · a + sin t (cos p · x + sin p · y)`. With a positive
  focal length its image lies towards `+x` at azimuth 0. `azimuth_axis` sets `x` and defaults to the sensor's x axis.
  `y` is the vector product of `a` and `x`, so with a stated `azimuth_axis` the field directions do not depend on how the sensor is turned.
- Meridional is the frequency vector along the field's azimuth, sagittal the one across it. Each field lists both as
  `meridional_axis_uv` and `sagittal_axis_uv` in the sensor's `(u, v)` axes. The axial field uses the same convention at
  its own azimuth.
- The transfer kernel is `exp(-2πi f·r)`, with `r` from the field's reference chief-ray point. Lateral colour
  therefore stays in the phase of each colour before the colours are added.
- `sensor_shifts_mm` moves the sensor along the axis, positive away from the lens. The lens stays fixed.
- The same field in an ordinary Project evaluation is the source turned by `t` about the axis across the beam and aimed
  through the entrance-pupil centre. [`examples/field_angle`](../../examples/field_angle/evaluate.py) checks that its chief ray
  meets the sensor at this analysis's image point.

## Model

**Rays.** [`sequential.py`](../../src/os_optics/results/sequential.py) traces every field and colour through the faces in
order with the Engine's own intersection, refraction and power transmission. It accepts planes, sphere caps, conics and even
aspheres, with or without an `r²` term, up to the order the surface contract allows, cemented interfaces, planar stops with an aperture, opaque obstructions
and element walls. Light starts at infinity, so a body anywhere ahead of the lens can block it. Every ray that does not arrive carries
one reason:

| `lost[].reason` | Meaning |
| --- | --- |
| `OUTSIDE_CLEAR_APERTURE` | it crosses a face or stop outside its clear aperture |
| `MISSED_ELEMENT` | it meets no point of the next face |
| `OCCULTED` | an opaque body, a wall or another part of the lens is in its way |
| `TOTAL_INTERNAL_REFLECTION`, `TURNED_BACK` | it does not continue towards the sensor |
| `INTERSECTION_NOT_CONVERGED` | its intersection stays undetermined, which withholds the result |

A Newton step replaces the sampled intersection search only where one crossing is certain: the ray must be steeper than a
bound on the slope of the profile over the part of the face it can meet. Other rays take the ordinary search.

**Finding the light.** Absorbers and central obstructions can split a pupil into separate parts, and a grid that meets one part says
nothing about the others. The search therefore boxes the light that the openings alone would pass, which is one connected
part, and samples the real lens inside that box. An obstructed pupil fills less of its box, so it needs more samples.

The light at a sensor point is found by a reverse search. It starts from the directions in which the field's own light arrives through
the openings, so a slow cone at steep incidence cannot fall between two samples. The box grows until its border is dark. The integral traces
the grid cells beside light found by the search or by the previous density, and goes on until that light has a dark border.

Light can also arrive from elsewhere, such as the outer zone of a strongly aberrated lens, and can be thinner than any grid of rays. At every
sensor position a survey therefore divides all other directions into squares and asks [which are dark](../../src/os_optics/results/dark_cells.py).
It follows the centre and the corners of a square back through the lens without clipping. Each opening, critical angle and tangent contact
gives a quantity that is positive where it stops the ray. A square is dark when one of them stays positive on all five rays, by more than twice the
bend that these rays show plus a quarter of their range. Rays that land on both sides of a stop leave the square open, although each of them misses it. The bend is an
estimate and not a strict bound.
An open square gets one ray through the clipped lens, openings only. Squares beside light are kept. The others are quartered until none is
left, or until light that all these rays missed would be negligible. Light the size of four squares rarely lies between their rays, so the survey stops
when four squares measure less than 1e-3 of the light found. The kept squares are integrated on a grid of their own, finer than the
requested one where they fill a small part of their box. The survey finds all of the light when the field has none to start from, or light in several parts.

The survey starts no further division once it has taken 200 000 rays. If squares are still open then, and light of four of them would exceed 5e-3 of the light found,
the irradiance is `UNAVAILABLE` with `PUPIL_SEARCH_OPEN`. More `pupil_samples` do not help. This can happen where rays run along a face or beside a critical angle.

**Transfer.** Let `q` label a ray on a plane across the incoming light, `p = n(d·u, d·v)` be its direction cosines on the
sensor, and `W = OPL − p·(r − r_ref)`. The intensity spectrum of one colour is the autocorrelation of the pupil,

```text
F(f) = ∫ a(p)·a*(p − λf) exp(i k₀[W(p) − W(p − λf)]) d²p,   |a|² d²p = T d²q
```

Both rays of a pair are real traces, each clipped on its own. A polynomial map aims the partner ray only, and the path is
corrected to first order for the remaining aiming error. `T` contains the interface and bulk losses that the request
leaves switched on. `a` is the three-dimensional field of either of two incoherent inputs, so the object light is unpolarized.
`D = F(0)` is the transmitted area in mm² (`transmitted_dc_mm2`).

**Colours.** The combined transfer is `Σ w D H / Σ w D` with `H = F/D`, and its modulus is taken last. The weight `w` is
incident power per unit area. Losses enter once, through `D`. The transfer has no pixel response.

**Pixel response.** With a `detector` that states `pixel_pitch_mm` and `fill_factor`, [`sensor_sfr.py`](../../src/os_optics/results/sensor_sfr.py)
gives the spatial frequency response `|H(f)| · |sinc(f e_u w_u) sinc(f e_v w_v)|` along each axis `e` of the field. `sinc(x) = sin(πx)/(πx)`, and
`w = pitch · √fill_factor` is the width of the light-sensitive rectangle, as in the [detector response](RESULTS_AND_EXPORT.md#detector-response). The pixel rows follow the
sensor's `u` and `v` axes. Each field row then has `sfr.meridional` and `sfr.sagittal`:

| Key | Meaning |
| --- | --- |
| `nyquist_cyc_per_mm` | the largest frequency the pixel grid samples along this direction, `min(1 / (2 pitch_u abs(e_u)), 1 / (2 pitch_v abs(e_v)))`. On the diagonal of square pixels it is `√2` times that of a row |
| `sfr_at_nyquist` | the response there, with its factors `pixel_mtf` and `optical_mtf`. The transfer is computed at this frequency and obeys the request's convergence |
| `sfr50_frequency` | the lowest frequency where the response falls to one half, between the two computed frequencies in `between_cyc_per_mm`. The optical MTF is taken as linear between them, so closer `frequencies_cyc_per_mm` make it sharper. `SFR_ABOVE_HALF` means it is not reached at any computed frequency |
| `curve` | `pixel_mtf` and `sfr` at each requested frequency |

The response is a magnitude, as a slanted-edge measurement gives it. A contrast reversal reads positive, and `mtf[].*.transfer` keeps its sign.
The colours keep the request's weights, so include the detector's quantum efficiency in them for its own response. Aliased light, crosstalk,
charge diffusion and image processing are not modelled. The report states these assumptions in `model.sfr`. `mtf`, `transfer` and `colour_evidence`
stay optical.

**Relative illumination.** The projected irradiance at the reference chief-ray point is `Σ w ∫ T du dv` over the
direction cosines on the sensor, for uniform unpolarized object radiance. The colours are added before the sum is divided by
the same sum at this assembly's own axial image point.

**Distortion.** The chief ray passes the centre of the stop's opening at the reference wavelength. Its displacement from the axial
image is compared with the vector `f tan(angle)` along the field's azimuth. `value` is the relative error along that
vector, `across` the one perpendicular to it. `measured_focal_length` uses the parabasal focal length of the traced assembly.
`prescribed_focal_length` appears when the request states a nominal one. The two are never mixed. The measured focal length is
the geometric mean of the two principal values, which are both listed.

**Which assembly the focal length belongs to.** `focal_length`, `f_number` and `measured_focal_length` describe the lens as built, with
its tilts and decentres. To judge a perturbed assembly against its centred form, send that form as a Project of its own. With `mtf` and
`relative_illumination` set to `false`, one axial field gives its focal length and F-number without the dense pupil sums. Pass the value as
`prescribed_focal_length_mm` with the perturbed Project, and `distortion.prescribed_focal_length` refers to it. The caller decides which one its
limits refer to.

**Focus.** Moving the sensor by `δ` changes the path of a ray by exactly `δ n (d·a)`. All shifts share one trace when no
body lies in the range. Each face is bounded over its whole mounted radius from its profile and curvature, so a strong asphere whose large terms
cancel does not count as reaching the sensor. Otherwise each position is traced again and its blockage is judged on its own. `fields[].traces`
lists the ray evidence once per trace, with the shifts it serves and the status `LIT`, `BLOCKED` or `PUPIL_NOT_FOUND`.
`reuse_rays: false` traces every position separately. Only the transfer shares rays. Illumination, chief rays and distortion are always traced per
position. Positions that share rays start their illumination searches from the same directions. Their irradiances equal those of separate traces. Shared and separate transfers
differ by the square of the partner rays' small aiming error: at most 8e-8 at 32 samples and 1e-9 at 64 and 128 in the MTF of the test lens over ±0.04 mm.

## Refinement and status

Every number is computed at successive `pupil_samples` until its last change is within `convergence`. A field also refines
when a value moves across one of the caller's `crossing_levels`. The Engine reports the crossing and gives no
verdict. `numerical` holds the densities, values, differences, tolerance and crossed levels. Each sensor position, axis and
frequency is judged on its own. `projected_irradiance` must also settle, to the illumination tolerance taken as a fraction of
its value (`relative_differences`), because its ratio to the axis can settle earlier.

**Measurement at fixed densities.** Each tolerance is optional, and so is `convergence` as a whole. A quantity without a tolerance is measured at every
requested density and not compared. It keeps the status `UNAVAILABLE` with `CONVERGENCE_NOT_CHECKED`, because `MODELED` states
a converged value. Its readings are in `numerical.values`, one per entry of `numerical.pupil_samples`, with `tolerance` and `converged` set to `null`.
Any single density from 16 to 1025 is allowed, such as 64 or 128, and so is any increasing choice of up to six. A reading is
`null` where the phase is undersampled, data are missing or no light is found. `numerical.missing` then names that density with its `cause`, `reason`
and `message`, and the quantity takes the reason of the first one, so the other readings stay usable and none is lost silently. `extremes` covers
`MODELED` values only, so take the weakest reading from the fields.

| Request | Densities computed per field | Status of a usable number |
| --- | --- | --- |
| both tolerances | until all numbers settle | `MODELED`, or `NOT_CONVERGED` |
| one tolerance, both quantities | all | `MODELED` for the one, `CONVERGENCE_NOT_CHECKED` for the other |
| no tolerance | all | `CONVERGENCE_NOT_CHECKED` with readings |
| no tolerance, one density without a reading | all | that density's reason, with the other readings |
| one density with a tolerance | one | `CONVERGENCE_NOT_CHECKED` with a reading |

The commands exit with 0 when each requested transfer, illumination and distortion is `MODELED`, or has a reading at every density and no tolerance.
A tolerance that could not be tested gives 2. An unavailable `focal_length`, `f_number` or `geometry` entry does not change the exit code, so read its
status. With tolerances, `numerical.missing` may list a coarse density although a later pair settled and the value is `MODELED`.

A quantity is either `MODELED` with a `value`, or `UNAVAILABLE` with a `reason`, a `message` and one `cause`:

| `cause` | Reasons | Reading |
| --- | --- | --- |
| `PHYSICAL` | `FIELD_BLOCKED` | a named aperture or absorber is proven to stop all of the field's light |
| `MODEL` | `BULK_LOSS_NOT_ESTABLISHED`, `INTERFACE_RESPONSE_NOT_ESTABLISHED`, `MODEL_WAVELENGTH_OUTSIDE_BAND`, `MODEL_BAND_NOT_RECORDED`, `ZERO_FLUX`, `FOCAL_LENGTH_UNDEFINED`, `ENTRANCE_PUPIL_UNDEFINED`, `STOP_NOT_LIMITING`, `ON_AXIS` | data or physics are missing, or the quantity is undefined |
| `NUMERICAL` | `NOT_CONVERGED`, `CONVERGENCE_NOT_CHECKED`, `PHASE_UNDERSAMPLED`, `PUPIL_NOT_FOUND`, `PUPIL_NOT_SAMPLED`, `PUPIL_FRAME_OPEN`, `PUPIL_SEARCH_OPEN`, `PUPIL_MAP_NOT_RESOLVED`, `PUPIL_FOLDED`, `CHIEF_RAY_UNDEFINED`, `INTERSECTION_NOT_CONVERGED` | the answer is not resolved and stays unknown |

`NO_AXIS_REFERENCE` takes the cause of the axial point. Only `PHYSICAL` states a failure of the lens. The proof covers
circular clear apertures and flat circular absorbers. Each cell of the launch plane must miss one opening, or meet one absorber,
as a whole, and a cell on an edge is divided. Light that passes beside an element counts as stopped by its holder.
Other blocked fields remain `PUPIL_NOT_FOUND`. `FIELD_BLOCKED` is stated on the transfer and on the trace. The illumination of such a field has no reading.
Its reason is `PUPIL_NOT_FOUND`, or `CHIEF_RAY_UNDEFINED` where the field has no chief ray either, so read the proof from those two. A field proven
blocked is not searched in reverse. A request or train the model cannot take is an error instead:
`SENSOR_IMAGING_INVALID`, `SEQUENTIAL_OUT_OF_SCOPE`, `STOP_REQUIRED`, `STOP_UNKNOWN`, `OBSERVATION_UNKNOWN` or
`MATERIAL_OUT_OF_RANGE`. `extremes` names the field with the lowest transfer, the lowest illumination and the largest
distortion, and lists the fields without a value.

## Data for another program

With `colour_evidence: true` every field of every position also has `levels`, one entry per computed density. They are
the terms of the sums above, given whether or not the density has converged. A request with one density gives them too. `levels[].colours[]` holds, per colour:

| Key | Meaning |
| --- | --- |
| `weight` | the request's incident power per unit area |
| `transmitted_dc_mm2` | `D`: the launch area times its transmission |
| `transmitted_dc` | `D / incident_area_mm2`: transmitted over incident power, between 0 and 1 |
| `clear_area_mm2`, `rays` | the area and the rays that pass, and why the others do not |
| `transfer[].meridional`, `.sagittal` | `[re, im]` of `H`, one at zero frequency, about the field's reference chief-ray point |
| `projected_sr` | the integral of `T du dv` at that point, before weighting |
| `unavailable` | `quantity`, `cause`, `reason` and `message` of each term that is `null` |

- `incident_area_mm2` is a square across the light that holds every ray able to meet the first face. All fields, colours
  and densities of a report share it, so it cancels from the sums. Do not divide `transmitted_dc_mm2` by `clear_area_mm2`
  instead. Colours can be clipped differently, and that ratio loses the difference.
- `|Σ w D H / Σ w D|` equals the density's entry in `numerical.values`. `Σ w · projected_sr` equals the one of `projected_irradiance`.
- A colour that is proven blocked has `transmitted_dc` 0, a `null` transfer and nothing in `unavailable`. Any other `null` is
  unknown. In particular, `PHASE_UNDERSAMPLED` gives no transfer, not zero.
- To compare all fields at the same densities, omit the tolerances. With them, each field stops at the density where it has settled.
- Fields are independent, and each request measures the axial reference itself. A set of directions can therefore be split between requests.
- The axial field has the axes of its own azimuth. For the sensor's `u` and `v`, give the azimuth at which `meridional_axis_uv` is
  `[1, 0]`. Reversing an axis conjugates the transfer and leaves its modulus.

`f_number` is the measured focal length over the diameter of the axial entrance pupil at the reference wavelength. Rays aimed at the
stop's rim outline that pupil, and the diameter is that of the circle of equal area, so it does not depend on `pupil_samples`. It is
`UNAVAILABLE` with `STOP_NOT_LIMITING` when another aperture takes part of that light, and with `ENTRANCE_PUPIL_UNDEFINED` when the stop is
not circular or its rim is not reached.

## Geometry of the train

The report describes the sensor as built. All sensor distances are measured along the train axis, so a position at `sensor_shift_mm` has
`track_length` and `rear_clearance` larger by exactly that shift.

`geometry` comes from [`train_geometry`](../../src/os_optics/results/train_geometry.py). It bounds thickness, air gaps, stop
clearances, track length and rear clearance over the full radial interval, on the clear aperture and on the mechanical support.

Each extremum has a `value_mm`, reached at the listed points, and a `bound_mm`, which no point of the surface passes. Compare a limit
with `bound_mm` to show that it holds and with `value_mm` to show that it is broken. `summary.status` is `CLEAR`,
`CONFLICT`, `INVALID_SURFACE` or `UNRESOLVED`. Two faces on one axis are measured along that axis, others along the train axis.
`nonadjacent` compares faces, and a stop's plate with a face, that meet where no face between them reaches, because that face
is smaller or decentred. `summary.not_compared` names the contacts that no status covers. `ELEMENT_SIDES` are the sides of an element
between its rims: a tilted side can reach past the rear rim and meet a stop plate there. That depth grows with the square of the
tilt, to about 0.5 µm for a 5 mm thick, 20 mm wide element at 0.5° and 8 µm at 2°. `STOP_PLATE_PAIRS` are the plates of two stops.
Contacts within the aperture tolerance are `TOUCHING`. Rounding allowances are floating-point estimates, not directed rounding.

## Not covered

- Mirrors, gratings, gradient or birefringent media, and freeform, axicon, cylindrical and toroidal faces. An XY polynomial of equal
  `x²` and `y²` terms alone is not freeform here: it is the `r²` term (`A2`) of an even asphere, as [prescription import](PRESCRIPTION_IMPORT.md) writes it.
- Ghosts, scattered light and polarized object light. Of the detector, only the [pixel's light-sensitive area](#model) is modelled.
- Finite object distances. Every field is collimated.
- Diffraction inside the lens. The field on the last pupil is geometric.
- A proof of blockage by non-circular apertures.
- Holes through a stop or a face.

For the MTF on the sensor of a system with mirrors, or of a run's own beams, use [`results imaging`](RESULTS_AND_EXPORT.md#imaging-analysis)
with `"image_plane": "OBSERVATION"`.

## Checks

- [The oracle comparison](../../tests/test_sensor_imaging_oracle.py) runs a cemented doublet with two tilted and decentred
  order-16 aspheres at four azimuths against [a tracer that shares no code with the Engine](../../tests/sequential_oracle.py).
  At 129 samples the transfers agree within 1e-3 and the chief rays within 1e-9 mm. The illumination error falls with density.
- [The model tests](../../tests/test_sensor_imaging.py) cover the symmetric limit, obstruction, blocked fields, forced
  nonconvergence, crossing levels, losses, focus reuse against fresh traces, and the shortcuts against plain intersections.
- [The evidence tests](../../tests/test_sensor_imaging_evidence.py) rebuild the combined numbers from the colours' terms, and check
  the F-number against a bisected pupil edge and the proof of blockage on both sides of its limit.
- [The tests of the caller's choices](../../tests/test_sensor_imaging_choices.py) cover one and several densities with and without tolerances, 17 and
  37 directions split between requests, uneven sensor positions with shared and separate rays, and a centred reference focal length.
- [The search tests](../../tests/test_sensor_imaging_search.py) compare f/100 at 45° and f/25 at 65° with the independent tracer's integral, divided
  pupils with their area, and the rays and results of nine sensor positions with one position and with separate traces. A disc and a ring of light behind an
  aberrated singlet are compared with a count along one radius of directions, also where the ring is only 0.0014 wide in direction cosines. Behind tilted, aspheric
  and several-element lenses a dense count over the hemisphere checks that no square with light is called dark.
- [The geometry tests](../../tests/test_train_geometry.py) compare extrema with closed forms and dense scans.
- [The interface tests](../../tests/test_sensor_imaging_interfaces.py) compare every entry point and the stored example.

[The benchmark](../../benchmarks/bench_sensor_imaging.py) times any Project. Its times and memory do not qualify a lens.
Time grows with the square of the density and with the number of fields and colours. `fields[].levels[].rays_traced` counts the rays of the searches,
the pupil, its partners and the reverse integrals. The first density carries the searches. A trace runs in fixed batches, and the
kept pupil arrays grow with the square of the density.
