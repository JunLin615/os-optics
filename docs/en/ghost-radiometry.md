# Measure ghost power on a sensor

Use [results ghosts](results.md) with a `radiometry` request when you need both the brightest pixel and the sum
over a rectangular sensor. Omit `radiometry` for the beam analysis with primary-relative powers, focus, irradiance
and the unlisted-power bound.

## Set the illumination and detector

For a run with first refracting face `W/S1` and monitor `sensor`, save the following as `ghosts.json`.
Surface IDs are the full IDs in the run's optical paths. This example uses 16 samples so it is easy to check
on a small plate. Increase the count and trace budgets before interpreting a finely pixelated image.

```json
{
  "max_bounce_order": 2,
  "radiometry": {
    "first_surface_id": "W/S1",
    "sample_count": 16,
    "polarization": "UNPOLARIZED_JONES",
    "sensor_reflectance": 0.05,
    "detector": {"pixel_count": [32, 32], "pixel_pitch_mm": [1, 1]}
  }
}
```

```bash
os-optics results ghosts run --monitor sensor --request ghosts.json
```

Each source supplies its axis, power and spectrum. This analysis replaces the Gaussian profile with a uniform
collimated disc perpendicular to that axis. Its default radius covers the first face's projected clear aperture.
An explicit `launch_radius_mm` can underfill it. The reported projected area describes only the illuminated
part that reaches the aperture. Upstream obstructions still block light. Each field is measured separately.
When you provide `wavelengths_nm`, each wavelength must match exactly one distinct line of each selected source
within 0.000001 nm. Read `selected_wavelengths_nm` for the actual lines. The engine keeps their original powers.

The sensor occupies the monitor's active area intersected with the pixel array. The surrounding plane is black.
Specify pixel count and pitch in increasing monitor `[u, v]` order. `center_uv_mm` defaults to the monitor origin.
Pixel indices start at zero. A cell includes its low edges and excludes its high edges. Power is incident on
the full cell before reflection or detection. Fill factor, quantum efficiency and electronic response do not
change it. The monitor's acceptance cone limits the measurement. A ray striking the sensor outside that cone
can still reflect.

## Read the two normalizations

- `first_surface` uses the incident watts at the named clear face before its first interaction.
- Add `"stop_surface_id": "A/stop"` inside `radiometry` for `direct_stop`. Give a finite stop or refracting
  aperture downstream. A launch position qualifies if its unreflected ray reaches that opening. Both numerator
  and denominator use those same positions, including for paths reflected before the stop. The denominator
  keeps their incident watts at the first face.

In `arrays["SRC#0.radiometry"]`, read the first spectral line of source `SRC`. In `arrays["SRC.radiometry"]`,
read its selected lines combined. For each normalization, `window_ppm` sums ghost power across the sensor
and `peak_pixel_ppm` uses the strongest pixel. Both divide by `incident_W` and multiply by one million.
The primary is separate in `primary_window_W`. The peak is taken after adding incident watts from all routes,
lines and polarization components in each pixel. Inspect `by_order` for exactly two reflections, and `paths`
for individual surface sequences. A sensor reflection and total internal reflection each count as one.
`max_listed` truncates the path table only. When the selected spectrum has a peak, `at_source_peak_W` gives
each line, order and route's contribution at that same `source_peak_pixel_uv`. To reproduce the peak, sum
those contributions once across lines, or across listed paths plus `unlisted_at_source_peak_W`. Individual
`peak_pixel_W` values can occur at different pixels.

## Compare coatings

State `sensor_reflectance` explicitly as a flat power fraction (zero for no return) or a tabulated S/P coating.
For a coating study, each item in `radiometry.coatings` names a `surface_id` and supplies both `from_positive`
and `from_negative` as constant or tabulated power responses. The incident side follows the surface normal.
Each table uses vacuum wavelength in nm and actual angle in its incident medium in degrees.

Each ray uses the replacement response on the side it meets. The original coating's angle and wavelength
limits no longer apply when the run identifies that exact face. Findings for other faces, material and
element limits, and findings with uncertain locations still apply. The original run remains unchanged.

Supply a fresh pair for each film thickness. Optional `thickness_scale` records the ratio to nominal for those
data. It never rescales R or T. Read the observed angle and S/P coefficient ranges in each line's
`components[].coating_ranges`. The residual A is 1 − R − T. A scalar sensor treats all nonreflected light
as lost. Its flat response covers 100–20000 nm. With a sensor table, transmitted power leaves the model.
Read `components[].power_by_sink_W` for sensor residual, sensor transmission, coating and bulk losses as well
as omitted reflections. `SOURCE_JONES` uses the source polarization. `UNPOLARIZED_JONES` launches both orthogonal states at
each position with equal power. Replacement faces use the bare interface phases and the sensor has equal
physical s and p phase. If a coating has a declared air-equivalent validity range, the model checks it with
the Snell invariant in addition to the table grid. Always tabulate the coefficients themselves in the incident medium.

## Check the limits

The analysis covers specular isotropic interfaces, stops, absorbers and observation planes. A missing
bulk-loss model, out-of-range response, uncharacterized coated total reflection or exhausted trace budget
withholds the affected score and its spectral sum. Check `failures` and `execution`. A denominator without
samples gives `NO_INCIDENT_SAMPLES`. The relative power floor applies to each reflected branch as a fraction of
its sample's initial power in one polarization component. `max_paths` budgets the spawned interface reflections,
and `max_trace_steps` covers all samples, components, lines and fields in the query.

The finite estimates carry `value_basis.kind = ESTIMATE` and `state = UNKNOWN` for threshold decisions.
With `convergence` enabled, compare the first half of the Sobol positions with the full sample. Raise the
sample count, repeat with different seeds and check nearby field angles. A point histogram can miss a narrow
peak. The samples provide no continuous-field bound or manufacturing guarantee. Diffraction, diffuse scatter,
pixel microlenses and interference between routes are outside this model.
