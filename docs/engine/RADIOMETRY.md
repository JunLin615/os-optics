# Direct radiometry of a rotationally symmetric train

[Point and annulus integrals](../../src/os_optics/results/radiometry.py) share the
[direct pupil samples](../../src/os_optics/results/direct_pupil.py). The [regressions](../../tests/test_radiometry.py)
compare an unobscured and annular pupil to closed-form projected solid angles, a plane plate to independent
scalar integrals, and forward proposals to full-aperture flux. See the [user guide](../en/radiometry.md)
for the command and a settings file.

## Inputs and scope

The Python functions `relative_illumination(request, observation_id, *, radii_mm, spectrum, ...)` and
`forward_annuli(request, observation_id, *, annuli_mm, spectrum, ...)` take an Engine `ValidationRequest`
or its JSON object. A saved run offers `RunResults.radiometry(monitor, request)`, the CLI
`os-optics results radiometry RUN --monitor ID --request settings.json [--out report.json]` and the
`json_api.run_results` query `{"kind": "radiometry", "monitor": ID, "request": settings}`. For each run
entry point the settings are the keyword arguments, with exactly one of `radii_mm` and `annuli_mm`.
The stored Engine request supplies the optical model, numerical settings and input hash. The output includes the
method, observation, physical route, conditions, sampling, per-colour results and the combined values. A
saved-run query also includes the run identity and checks the request hash against its input hash.

A saved-run query checks the requested vacuum wavelengths against each refracting body on the direct route.
The original launch spectrum and its overall scope status cannot decide a new spectrum. The
[run summary](../../src/os_optics/local/run.py) records the selected model's `valid_band_nm` in
`element_models`, per member for a compound unit, with `wavelength_tolerance_rel` for a single design point.
The [band check](../../src/os_optics/local/validity.py) includes both endpoints and applies that tolerance only
to a single point. Older runs can supply declared bands from the saved Project and catalog limits from a
matching wavelength finding. Bare Engine requests carry only the material and interface limits.
The [two-direction tests](../../tests/test_radiometry.py) change the source and query independently.

The object at infinity has uniform unpolarized radiance within `half_angle_deg` (0 exclusive to 90 inclusive,
default 90). Wavelengths are distinct positive vacuum nm. Each pair in `spectrum` gives a wavelength and a
positive radiance weight. Normalize the weights to sum to one. The optional `hood` has a circular opening of
`radius_mm` at `setback_mm` toward the object from the first vertex. Only entrance points on the image side
of this opening are admitted. The observation represents an infinite flat plane before sensor response.
Neither the observation's active window nor its acceptance cone clips this plane.

The model requires a centred sequence with a common axis normal to the observation plane. It follows the
vertex order through circular stops and isotropic, homogeneous refractors (planes, sphere caps and rotational
conic or even-asphere sag, with or without an `r²` term). Annular apertures are supported. Every clear aperture must be crossed on the expected
side in sequence. On each segment in either direction the intended face must be the first contact.
A second intersection with a face already crossed, even in its clear aperture, would require an extra
interaction and excludes the ray. Finite profiles, opaque flanges and side walls also count on the
path from the object to the entrance and from the last face to the image. Contacts beyond the image
do not clip this path.

The input must represent a physically ordered train, with no crossing faces or additional
mechanical obstructions. The calculation does not check mechanical feasibility. It rejects incompatible media,
unsupported interactions, non-circular or off-axis optics or mounts, other absorbing observations, and differing ambient media.
A single lossless ambient on both ends cancels the index-squared radiance factor. It models the direct contribution
only. A reflected branch, TIR, a bypass or scattering into the receiver does not contribute. Surface scatter,
diffraction, multiple passes and pixel response are outside this model.

The existing Engine intersections, aperture membership, Snell, Fresnel and Jones operations apply to every
quadrature node. With a coating, read the transmitted power at the **forward incident** angle on either
traversal, including any declared validity range. The two orthogonal incident polarizations have equal weight.
For reciprocal isotropic coatings the reverse Jones map is the transpose in reciprocal bases and has the same
unpolarized mean transmitted power. Each segment of length `L` in mm contributes `exp(-alpha L)` with the
material's extinction in mm⁻¹. An unstated loss never silently becomes an assumed lossless medium.

## Reverse measure

At fixed image radius `h`, integrate `T(u,v) du dv` over the unit disc of transverse direction cosines.
Here `du dv = cos(theta_image) dOmega`. The radial image coordinate lies along the observation's v axis.
At `h = 0`, integrate one radius with measure `2 pi v dv`. Otherwise reflect the positive u half-disc across
the meridian. Use midpoint rows along u. Along v, scan each chord, bisect every detected change of passage,
then apply Gauss–Legendre quadrature separately on every open interval. Recheck passed scan points and
the inner side of the refined boundaries for missing surface response with zero integration weight.

If a Gauss node is blocked inside an open interval, discard that interval's quadrature. Use the nodes and
both known passing ends to bracket the gap. Bisect each new transition and integrate the resulting open
intervals separately. Allow at most two local subdivisions. A failed node outside the known passing ends or
a remaining gap invalidates the integral. This check cannot find a gap that all the probes miss.

The default fine settings are `rows=128`, `chord_segments=96`, `quadrature_order=8` and
`boundary_iterations=18`. The comparison halves the first three and uses one fewer bisection.
The on-axis point is always included first. Narrow openings can escape both scans. Increase both grid dimensions
when a stop changes, particularly around a dark band. Increase quadrature order to resolve changes in
transmission inside each interval. The radial sag solver retains the Engine's own bracket count and tolerance.

## Forward measure

Launch on the first physical face, independently of the reverse pupil. By rotational symmetry fix the entrance
point's azimuth. Sample `r²/R²` on the front projection of radius `R`, the relative azimuth `phi/(2 pi)`
and `t = sin²(theta_object)`. For a unit entrance normal `n`, optical axis `a` and incident direction `d`,
the projected-area correction is `max(0, (d·n)/((a·n)(a·d)))`. A surface obscured by another part of its
entrance profile is excluded. The first disc in `annuli_mm` sets the reference area. Deposit each transmitted
sample at its actual landing radius in every matching half-open annulus `[inner, outer)`.

Optional `angular_breaks_deg` partition the object cone. For a stratum of width `delta_t`, multiply the
sum of corrected transmissions in each bin by `pi² R² delta_t / N`, with `N` counting all proposed rays,
including misses. Dividing by `pi (outer² - inner²)` gives the annular mean in sr. Bins can overlap and are
correlated. A finite ring and an axial disc need not reproduce a point and its axial value.

Each stratum uses scrambled Sobol points. `samples_per_stratum` defaults to 16384 and must be a power of two.
The comparison uses half as many points with a different scramble. `seed` defaults to zero.
`pilot_samples_per_stratum` defaults to zero. When supplied, a separate pilot locates a box around contributors.
Three quarters of the production proposals target the box and a quarter sample the full unit cube. The
importance weight is the reciprocal mixture density `1/(1/4 + 3 I_box/(4 volume_box))` on **both** proposal paths.
A pilot with no hits leaves a uniform proposal. Pilot rays do not enter the flux estimate or the proposed
sample count. A pilot hit outside the coating domain still flags an unknown response in its bin.
The run's sampling settings record the pilot size separately.

## Sampling limits

Pass `work_limits` with one or more integer ceilings on the corresponding inputs. With `radii_mm`, defaults
are 4096 rows, 2048 chord segments, order 64 and 48 bisections. Each off-axis scan starts with
`rows × (chord_segments + 1)` tests. Each detected edge adds one test per bisection. Each open interval
adds `quadrature_order` rays before rescans. The on-axis scan needs only one row.

With `annuli_mm`, defaults are 2²⁴ samples per stratum and 4096 pilot samples. A 30-bit Sobol sequence
represents up to 2³⁰ points. Each stratum and line uses N + N/2 main proposals and two pilots of P points each.
An 8192-point pilot array alone occupies 196608 bytes as three float64 coordinates per proposal.
A higher ceiling leaves the requested count unchanged. See `sampling.work_limits` when supplied.

## Reading the quantities

For unit source radiance the direct acceptance has unit sr. `geometric_acceptance` includes aperture and
TIR exclusions, `bulk_acceptance` adds bulk loss only, `interface_acceptance` adds surface and stop losses
only, and `acceptance` includes both. Integrate the combined transmission per ray. A product of average
transmissions need not equal their joint average. The dimensionless `relative_illumination` is the weighted
sum of acceptances divided by the weighted sum on axis. Individual `lines` also give single-colour ratios.
Across a rotationally symmetric receiver, integrating acceptance against `2 pi h dh` gives mm²·sr.

The `MODELED` and `UNAVAILABLE` documents follow [quantity.py](../../src/os_optics/results/quantity.py).
Each wavelength must pass the comparison for a metric. The absolute coarse/fine difference must be at most
`relative_tolerance` times the fine estimate (default 0.01 for reverse and 0.1 for forward).
`diagnostics.refinement_delta_sr` is the absolute difference of the two weighted estimates.
It is a resolution check, with no confidence coverage or bound on unseen light. `split_chords` counts fine rows
with multiple detected intervals. `refined_nodes` counts blocked probes sent for local subdivision across both
grids and `missed_nodes` counts unresolved ones. `hits` counts the retained fine quadrature nodes or accepted
forward samples.

| Reason | Consequence |
| --- | --- |
| `DARK_AT_RESOLUTION` | Neither grid resolved a geometric opening in the bin. Refine before interpreting it as dark. |
| `PUPIL_GAP_UNRESOLVED` | Local refinement could not resolve a gap. Increase chord resolution and boundary iterations. |
| `SAG_INTERSECTION_NOT_CONVERGED` | An asphere refinement failed. The sample cannot be treated as vignetted. |
| `INTEGRAL_NOT_CONVERGED` | The comparison exceeded its tolerance. Increase the sampling density. |
| `MODEL_WAVELENGTH_OUTSIDE_BAND` | A model excludes the requested line. Both integrators skip that line and withhold all weighted acceptances and ratios. Other lines keep their weights and values. |
| `MODEL_BAND_NOT_RECORDED` | A saved catalog model lacks recoverable limits. Rerun the Project with its catalog to record them. |
| `MATERIAL_OUT_OF_RANGE` | A refractive index is unavailable. The line cannot be traced. |
| `BULK_LOSS_NOT_ESTABLISHED` or `INTERFACE_OUT_OF_SCOPE` | The affected transmission is withheld. Independent geometric values can remain available. |
| `NO_AXIS_REFERENCE` | The axial acceptance is unavailable or zero. Absolute values at other radii remain independently queryable. |
