# Changelog

Earlier releases are summarized in `src/os_optics/_version.py` and on
[PyPI](https://pypi.org/project/os-optics/#history).

## 0.20.0

Projects need no change, and a Project that uses none of the new fields keeps its hash. The Engine schema is 1.15.0 (was
1.14.0) and the numerical config 1.8.0 (was 1.7.0); both are part of the engine input, so every Engine input hash changes:
a run saved with 0.19.0 reads `HISTORICAL` (reason `ENGINE_CHANGED`) in `results freshness`. **Run the Project again** to
compare it with this version; `project verify` still reads the saved run. The ray geometry model (1.3) is unchanged and
json_api stays 1.9 (with added methods: `cold_stop`, `thermal_sweep`).

Version fields that moved: ghost analysis 1.6 (was 1.3), modulator field analysis 1.1 (was 1.0), model
`birefringence_uniaxial` 1.1 (was 1.0), run manifest 1.3 (1.1 and 1.2 still read), ray data 2.1 (2.0 still read), assembly
plan checks 1.2.0 (was 1.1.0), resolver kernel 1.1.0, Assembly Detail and the local drawing 4.3 (4.1 and 4.2 still read),
assembly preview scene 3.2, mechanical catalog USER schema up to 1.4 (1.0 still read); the Engine reads public catalog schema
3.8 (3.0 to 3.7 still read). New: imaging 1.5 (with `polychromatic_psf` or `image_plane: OBSERVATION`), cold-stop analysis
and request 1.0, thermal sweep 1.0 and display geometry index 1.0. The Viewer requests display geometry catalog 2.0.
Results for the same input can change without a format change in imaging 1.2, 1.3 and 1.4, through-focus 1.0, sensor
imaging report 1.0 and cavity analysis 1 (see below). Compare `engine_build_id` and `engine_input_hash` to identify the
calculation behind a saved result.

Numerical config 1.8.0 adds the sampling, surface-crossing, integration, return, scatter, probe and harmonic budgets that a
Project now sets through `compute_budget` (#490, #525, #532); every default keeps the earlier size.

Engine schema 1.15.0 adds, all optional: `DetectionQuantity.interval`; `DetectionValidity.within` may be null (a reader that
expects a boolean must allow it); the omitted part `WAVELENGTH_OUTSIDE_QE_TABLE`; `RefractInteraction.diffractive` with its
issue codes and the sink `UNTRACED_DIFFRACTION_ORDERS`; `SampleEmission.excitation_power_max_W`,
`SampleEmissionLine.power_max_W` and the sink `SOURCE_NOT_DERIVED`; `AxialGradientIndexMaterial.gradient`; the issue code
`CRYSTAL_LAYER_INTERFERENCE`; `SurfaceExposure.turned_light` with its model `TurnedLightAtSurface`; odd radial asphere
coefficients and A19 / A20; `SourceSpec.point_pupil_sine` and `GAUSSIAN_POINT_PUPIL`; a surface's `rim_finish`,
`surface_quality` and `substrate_free`; sided mirrors and physical aperture contours; and `numerical_context` on issues.
The description of a two-beam pair's `phase_difference_rad` now names the grating groove phase (#405).

### Breaking changes and migration

- **Hosted design ordering is retired in the client** (#459, closes #117). `OpenSciClient` no longer has `submit`, the
  mounting sheets, `assembly_preview`, `validate_assembly`, `assembly_detail`, `assembly_drawing`, the artifact sets and
  files, and the optical layouts of a resolution or an Order; multipart uploads are gone. `os-optics resolve` and the other
  retired design-ordering forms answer `USE_LOCAL_PLAN` and exit 67 locally, with no HTTP request, credential lookup or
  anonymous probe. Migrate to the local path: `os-optics assembly plan derive PROJECT --out PLAN`, `assembly plan bom PLAN
  --purchase --out BOM.json`, `order quote BOM.json` (previews and drawings: `assembly plan preview` / `draw`). BOM quotes,
  order tracking and reading historical documents remain. `project update-catalog` ends its `next_steps` with
  `PLAN_AND_QUOTE` (was `SUBMIT` with the retired `os-optics resolve RUN_DIR`) (#599).
- **Pyodide is no longer an engine target** (#442). The CLI, Python API and JSON API run on native CPython; the local
  viewer still displays completed simulations in a browser. New validations record `PYTHON_LOCAL`; historical records keep
  their original identity.
- **Modulator field output keys** (#303). The entries of `validity.normalization_unresolved` no longer carry `null_share` and
  `stated_relative_error_estimate`, which 0.19.0 published for a beam of stated polarization: read `relative_error_estimate`
  and the cause `QUADRATURE_NOT_CONVERGED` (see Modulator fields below). The modulator field analysis version is 1.1, so a
  reader can tell the two forms apart.

### Results that change for the same input

- **Imaging MTF** (#305, #325, #366). Every imaging MTF (per line, polychromatic, diffraction-limited, through-focus) is now
  the autocorrelation of the traced pupil field, with the pupil rim resolved inside the launch cells. It no longer depends
  on `psf_half_width_um`, and `psf.transfer` says `PUPIL_PAIRS`. Before, the light beyond the point image map was left out:
  in `examples/through_focus` the polychromatic MTF at 25 and 50 cycles/mm is 0.8 % to 1.8 % lower than in 0.19.0, and the
  per-line MTF at zero frequency is 1.0 (was 0.982 to 0.990).
- **Imaging encircled energy** (#286). The annuli follow the map's sampling, and a map coarser than the cut-off's Nyquist
  pitch withholds the encircled radii as `PSF_UNDERSAMPLED`. Encircled radii of a 5° double Gauss field move by up to 5e-4
  relative. `window_light_share` has a maximum.
- **Sensor imaging** (#306, #356). The search for the light at a sensor point starts from the field's own light and finds
  slow cones (f/100 at 45°) and thin rings it missed. `projected_sr` and relative illumination change within the sampling
  error (in `examples/sensor_imaging` by −0.39 % to +0.27 %), and `rays_traced` now counts the search rays. A lens with an
  `r²` (A2) term is accepted as an even asphere (#296).
- **Modulator fields** (#303, #396). Each beam is integrated over every pixel's (or sub-pixel sample's) active aperture
  instead of being taken at the pixel centres (#396), so every `MODULATOR_FIELD` value moves toward the exact one: wide
  beams (100 pitches and more) by about 1e-5 or less, beams of 4 to 30 pitches and weak orders near the pixel envelope's
  zeros by up to tens of percent. `DEVICE_PLANE` takes each pixel's moments at its centre, so its summed power matches
  `delivered_relative_power` to the midpoint rule's error over a pixel instead of exactly. The analysis takes longer: about
  8 to 10 times as long for the 1000 × 1000-pixel devices measured in #396. The normalization of a modulator field resolves
  light near the horizon: a lossless blaze's order table now sums to 1 within 0.2 % (one towards the horizon summed to 6.8),
  and ordinary devices move by about 1e-6. An unresolved normalization is named in `validity.normalization_unresolved` with
  `relative_error_estimate` and the cause `QUADRATURE_NOT_CONVERGED`. The keys `null_share` and
  `stated_relative_error_estimate` are removed (a breaking change; see above). An unresolved aperture moment states its
  error as an absolute share of the incident power (`aperture_moment_error_basis`, #461).
- **Ghost bounds** (#339, #388, #389, #400, #453, #481; ghost analysis 1.6). The bound on ghosts not listed is proven in fast lenses,
  annular beams and aspheres (`completeness.proven` true where it was `NOMINAL`) and is tighter: on the double Gauss fixture
  (on axis / 5°) it is 0.198 / 0.205 of the line's input, `PROVEN` (#388); 0.19.0 gave 0.22 / 0.34, `NOMINAL`.
- **Light beside the traced beams.** Planes that read `KNOWN_ZERO` now read `BOUNDED` where light can reach them, and a
  maximum power target there may become `INDETERMINATE`: light a surface beside the chief ray turns (`TURNED_LIGHT`, #311,
  #343, #362), light passing beside a detector's active area (`PAST_ACTIVE_AREA`, #338) and light beside a lens, window or
  thin lens inside the beam, now traced as its own beam ending in `:beside` (#371). A `coherent_power_W` target behind an
  overfilled ideal thin lens reads `OUT_OF_MODEL_SCOPE`. The bound behind a plate no longer counts the plate twice (#357),
  and the Gaussian share beside an edge is integrated directly, so these bounds are slightly smaller (#319).
- **Power ratings** (#352, #361). Light turned onto a rated surface is counted in its exposure (`turned_light`). A lens
  whose left-out light may be held by total internal reflection gets no upper bound (`EXPOSURE_BOUND_WITHHELD`, cause
  `LIGHT_HELD_IN_LENS`), so some ratings that were decided become `INDETERMINATE` or `CONDITIONS_NOT_VERIFIED`. The
  `exposures` and `power-ratings` exports gain `local_model_applicability` and `model_scope_issue_codes` (#344).
- **Plane-faced solids the fold analysis does not take** (#31). A plane-faced element whose planes may close a walk
  through three or more of them and that the fold analysis does not take -- two or more body media (a cemented compound
  prism, a Glan prism), a crystal body, faces that bound no one convex body (an L, U or chevron, two plates in one
  element), a body side or index it cannot tell, a source inside or a grating face -- is now a closed return: no surface
  its left-out light reaches has an exposure upper bound, and the `CLOSED_RETURN_NOT_BOUNDED` notice gives why in
  `solid_fold_reasons` (`SEVERAL_BODY_MEDIA`, `CRYSTAL_BODY`, `NOT_ONE_CONVEX_BODY`, `BODY_SIDE_UNDETERMINED`,
  `BODY_INDEX_UNKNOWN`, `SOURCE_INSIDE_BODY`, `GRATING_FACE`). Before, its faces kept bounds that left its internal folds
  out. Rows of planes (a cemented stack, a Wollaston or Rochon prism) keep their bounds; for tilted planes in a row, that
  those bounds hold every internal fold is not shown (#420). The exposure model text says so.
- **Model scope marks** (#336, #344, #345, #402, #404). Rays an analysis traces itself (imaging, ghosts, through-focus,
  fields) are judged against the elements' published ranges: a number they carry outside a range is `OUT_OF_MODEL_SCOPE`.
  Findings on sampled light mark only the planes behind the element. Numbers computed with a coating held at its single
  design point state `assumed: HELD_AT_NEAREST_STATED_POINT`. At a coating stated at several single wavelengths, where the
  Engine interpolates between them, a value beyond the outermost line is held too: the finding states `assumed` where any
  value was held, and `details.design_point.held_at` gives, per value of `observed`, the point it was held at (`null` where
  interpolated). Each number keeps the mark of the light it reads (#404).
- **Detectors** (#302). Light outside the QE table no longer withholds the photocurrent: it is a `LOWER_BOUND` with the part
  `WAVELENGTH_OUTSIDE_QE_TABLE`. Each quantity states its proven `interval`. On a plane out of model scope the detector's
  numbers are `ESTIMATE`, and a `detector_snr` or `lock_in_snr` target is `OUT_OF_MODEL_SCOPE` (was `UNKNOWN`).
- **Harmonics** (#279, #331). A `power_W` target with `wavelength_nm` beside a harmonic of unestablished power is decided on
  an interval (was `UNKNOWN`), and the plane's `power_by_wavelength` row gives the established power with `complete: false`.
- **Fluorescence and Raman samples** (#346). A lens before a sample no longer fails the Project with
  `SAMPLE_EXCITATION_NOT_KNOWN`: the excitation lies between two ends and every emission reading is a lower bound.
- **Light a budget stopped** (#56). A beam the interaction limit or the trace budget stops is counted only on the planes
  its light may reach, so a plane it cannot reach keeps its known value or known zero (was undecided on every plane). A
  branch the path budget refuses, a line not launched, and every scene with a scattering medium are unchanged, and so is a
  stop whose light may enter a crystal that generates a second harmonic (the harmonic's own coatings are not bounded).
- **Two-beam pairs** (#401, #405). Behind ideal or tabulated thin lenses, Faraday rotators and gratings,
  `phase_difference_rad` and `combined_power_collinear_W` are stated on the thin-element path (was `PHASE_UNDEFINED`). Where
  both beams take the same orders of a grating, the estimate adds the groove phase between their hit points (#405), which
  can be thousands of rad for beams millimetres apart; a grating whose orders the beams do not share still adds nothing.
- **Cavities** (#365, #377, #391, #392). A beam cut by one stop or absorbing plane before the input mirror now has injected,
  circulating, transmitted and reflected powers, as lower bounds with a proven interval. Where a stop the trace keeps cuts
  the beam, the injected power is bounded: it was the trace's chief-ray power, `KNOWN`.
- **Crystal faces** (#370; model `birefringence_uniaxial` 1.1). Uncoated crystal faces are split by Maxwell's boundary
  conditions, so the leakage of Glan, Rochon and Wollaston prisms is right (a skewed Glan prism: 1.44e-5 W, was 6.2e-8 W).
  `CRYSTAL_LAYER_INTERFERENCE` gives the range a thin layer between two crystals may put on the passed power.
- **Axial gradient-index media** (#324). Rays are followed to a cosine of 0.01 to the axis (was 0.05) with an adaptive path
  quadrature, so exit points and optical paths near the turning point are more accurate.
- **Assembly plan placement** (#290, #298; plan checks 1.2.0). Placement is judged by the declared bodies, not only the
  origins: a plan whose part passes through the board is `HAS_ERRORS`. `PLACEMENT_OUTSIDE_BOARD` offers `BOARD` and
  `CUSTOMER_TABLE` only when one can hold the design.
- **Assembly plan check** (#409). The check judges each mount's bore at the optic's worst beam incidence, as derive does:
  a bore that clips the beam is `BEAM_CLIPPED_AT_INCIDENCE` (ERROR), and one that passes only the lenient check on an
  unrecorded clear aperture is `OBLIQUE_CLEARANCE_UNVERIFIED` (UNKNOWN). A `move_optic` with `refix: KEEP_HOLE` past the
  holder's slot travel gives `RANGE_EXCEEDED` (was `FIXATION_HOLE_INVALID` / `NOT_ON_SLOT`). So a plan that passed may now
  report errors.
- **Assembly plan DOF reason and declared optics** (#110). A retained DOF that a compatible mount delivers, but not
  together with the optic's other retained DOFs, now reads `not_delivered_reason: NOT_COMBINABLE_WITH_OTHER_DOFS` (was
  `NO_COMPATIBLE_HARDWARE`). A component whose declared optical model does not say where the beam leaves it (no frame,
  or a unit without ports) gives `DECLARED_OPTIC_BEAM_PATH_UNDEFINED` (UNKNOWN, PLAN_OPTICS; was no finding), so such
  a plan is `INCOMPLETE` (exit 2). Both values are added to plan schema `os-optics.assembly_plan` 1.0: earlier plans open
  unchanged, but a revision that states one is refused by 0.15.0 to 0.19.0 (`PLAN_DIR_INCONSISTENT`, exit 66).
- **Prescription import.** `.zmx` `OBDC`, `SQAP` and `SQOB` are read on surfaces instead of being skipped as
  `SYSTEM_SETTING_NOT_MODELLED` (`SQOB` is refused) (#307, #310). `.len` `AP r` without `CHK` off the stop is accepted with
  `APERTURE_NOT_CHECKED` (#308). `SQAP` on a lens face is now its rectangular clear aperture, so light in the circle of the
  face's semi-diameter beside the rectangle is stopped (it passed with `APERTURE_SHAPE_NOT_MODELLED` before) (#57).
- **Customer tables** (#289). A table with a side above 32 000 mm is refused (`MAX_TABLE_SIZE_MM`); larger tables that
  failed now derive.
- **Samples named as fields** (#385, #393). A sample's emission named in `fields` of `results ghosts`, `results imaging` or
  through-focus is refused (was `COMPLETED` with no quantities, or `NO_ARRIVAL`).
- **Returns inside lenses, wedges and plane-faced solids** (#462, #473, #482, #495, #529). A finite lens exposure bound needs
  the continuous calculation through every order of internal reflection (isotropic spherical singlets and supported trains);
  otherwise the surface has no exposure upper bound. Weak turns at non-lens faces are followed at any share (the 1 % threshold
  is gone), wedges and tilted rows of glasses whose returns the solid analysis cannot certify withhold their crossing counts
  and bounds, and all closed walks inside a solid are counted. Some ratings that were decided become `INDETERMINATE`;
  a proven overload of a singlet with a flat face, or beside a stop or beam dump, stays `FAIL` (#609, closes #601).
- **Light left beside the traced beams** (#455, #457, #476). A probe of an untraced branch keeps the optical history of its
  parent, light a turned share may send into a harmonic-generating crystal stops the reach and power searches there, and
  sampled light left behind is charged only to the planes its ray cones may reach.
- **Coherence** (#477). A pair whose differing pass has an unbounded delay reports `[0, 1]` beside its zero-delay estimate,
  and thin-element chief paths and phases are carried through arrivals, monitors and exports.
- **Ghosts** (#453, #481; ghost analysis 1.5, 1.6). The default ghost analysis needs a beam source (an emitter-only run is
  `GHOSTS_INVALID`) and its bound covers the selected beam lines only; a ghost cell is charged once across successive surfaces.
- **Held optical data** (#471, #505). Light outside a material's or table's stated range is traced at the nearest endpoint
  or row, and the affected geometry, Gaussian state, polarization and powers are marked with the requested and held
  wavelengths; affected targets stay `INDETERMINATE`.
- **Samples without an excitation upper bound** (#499). The sample emits from the supported lower end and readings that
  count it carry `SOURCE_NOT_DERIVED`.
- **A failed beam line no longer stops the run** (#478). When arithmetic fails while launching or tracing one line, the run
  continues without it, books its input as `SOURCE_NOT_TRACED` and reports execution `PARTIAL` (`NUMERICAL_FAILURE`).
- **Near-parallel unbounded observation planes** (#504). The crossing decision needs more than 8 ulp beyond
  `parallel_dot_tol`, so a plane nearly parallel to a beam reads the same after a tiny pose scaling.
- **Curved stops and coated planes in air** (#486, #497). A curved stop with air on both sides is traced at its sag as one
  transmitting face (`substrate_free`), and a freestanding coated plane keeps its coating in sequential imports.
- **Cavity injection** (#411, #450). A double-pass path never takes a first-pass bound as its own, and each modulator beam
  keeps its own bound.
- **Crystal waves** (#414, #451). Two crystal waves found apart after their split are traced as two beams; hard-clipped waves
  are not separated as Gaussians.
- **Assembly plans** (#454, #460, #539, #547). Beam paths end on entry to an optic with no defined exit, an explicit hole
  beyond slot travel is `FIXATION_HOLE_INVALID` (`BEYOND_SLOT_TRAVEL`), assumed transmission apertures stay unverified
  during mount selection and a shared mount profile with conflicting axial stops is `MOUNT_SEAT_STOP_VARIES`.
- **Prescriptions** (#447, #536). AGF reference air uses the record's TD temperature, and named ZMX glasses with the
  placeholder pair n = 1.5, V = 40 are resolved by name or reported `GLASS_UNKNOWN` instead of being read as measurements.
- **System pupils** (#448). Moving a whole centred design along or about Z carries its entrance pupil planes and configured
  component poses.

### Added

- **Cold stops** (#315). `os-optics project cold-stop`, `json_api.cold_stop`: exit pupil of an infrared lens,
  `cold_stop_efficiency` and `cold_stop_fill_ratio`. Guide: [cold stop](docs/en/cold-stop.md).
- **Thermal sweeps** (#320, #330, #355). `os-optics project thermal`, `json_api.thermal_sweep` and
  `project_at_temperature` evaluate a design at stated temperatures with stated expansion coefficients. Guide:
  [thermal](docs/en/thermal.md).
- **Diffractive surfaces** (#318, #341). A refracting face may carry a diffractive phase; `.zmx` `BINARY_2` and CSV
  `DIFFRACTIVE` rows import and export it.
- **Imaging options** (#314). `polychromatic_psf: true` adds the combined point image and its encircled energy;
  `image_plane: "OBSERVATION"` measures on a tilted observation plane, also through mirrors.
- **SFR on pixels** (#299). A sensor-imaging request with `detector` reports `sfr` per field.
- **Tilted and off-axis prescriptions** (#307, #308, #310, #312). Coordinate breaks, mirrors, decentres, tilts and off-axis
  sections import from `.zmx`, `.seq`, `.len` and the CSV table.
- **Apertures on lens faces** (#57). A rectangular clear aperture or one beside the vertex on a lens face imports from
  `.zmx` (`SQAP`, `OBDC`), `.seq` (`REX`, `REY`, `ADX`, `ADY`), `.len` (a special aperture) and the CSV table; the lens
  keeps its round body and passes light only through that part of the face.
- **Media** (#350, #353). A source may lie inside an element (`medium`), and lens files with an object or image space other
  than air import.
- **Glass search** (#322). `catalog materials --nd MIN MAX --vd MIN MAX`; every material shows `n_d` and `v_d`.
- **Nominal axis** (#304). `project_layout` follows the axis past gratings (`grating_orders`), uniaxial crystals and
  gradient-index rods.
- **Combined gradients** (#371). A material may state a radial and an axial index gradient together.
- **Large order tables** (#387). Modulator `ORDERS` tables beyond 4 194 304 bins are computed instead of refused.
- **Modulator pattern files on every path** (#369). Workspace commands and `assembly plan run-optics` take `--pattern-dir`,
  and the JSON surface takes `pattern_files`.
- **Assembly plans.** `derive --from PLAN` keeps the recorded derive settings (`--no-inherit` to drop them) (#288);
  `os-optics view PLAN --catalog FILE` (#294); the purchase BOM report states `plan_status` and `findings` (#297).
- **Assembly plans of one configuration** (#148). `assembly plan derive --configuration ID` (`derive_plan(configuration_id=...)`,
  `json_api.derive_assembly_plan(..., configuration_id=...)`) plans one configuration of a Project with configurations,
  with the whole `project run` directory or that configuration's run as `--run`; an undeclared id is refused with the new
  plan error code `CONFIGURATION_UNKNOWN`. The plan contract gains the optional field `bindings.project.configuration_id`
  (plan schema still 1.0; plans without it keep their bytes and digests), also recorded by a derive with
  `--run RUN_DIR/configurations/ID`, the printed recovery, and kept by `--from`, edits and `run-optics`. The call result
  and each `history.jsonl` line, the CLI summaries, `check --json`, the design BOM's `plan` and the purchase BOM report's
  `source` state `configuration_id` when a plan records one.
- **Vertical optical axes in assembly plans** (#145; plan checks 1.2.0). The plan finding code `OPTICAL_AXIS_VERTICAL`
  (INFO, the whole plan, check `PLAN_LAYOUT`) lists the design items the plan does not mount whose optical axis stands
  vertical in the lab, as in a prescription imported along +Z, with the numbers of the `PROJECT_POSE` recipe for the
  Project (`turn_axis`, `turn_angle_deg`, `turn_pivot_mm`, `translation_mm`) and what that turn leaves behind
  (`left_behind`: the declared system apertures, which stay perpendicular to design Z and are to be removed from the
  turned Project, and the configurations that state poses of their own). It changes no status, so an upright lens
  stack stays `READY`, but `status.counts.info` and the finding list of such a plan grow by one when it is checked again.
  The messages of the placement findings are unchanged, so stored revisions still open. The documented recipe now turns
  the free observation planes too, uses the mean of the component origins as an explicit pivot and removes the system
  aperture. `project check` (and `project update`'s check) gains the advisory warning `SYSTEM_APERTURE_AXIS_MISMATCH`
  (also in `capabilities` `check_warnings`): a declared system aperture that a Gaussian-beam field source does not
  propagate along, as after such a turn, which the pupil analyses, the cold stop, prescription export and the thermal sweep
  do not describe. A Project whose field sources propagate towards +Z, as every imported one, gets no new warning.
- **Imaging** (#417, #464, #466). `mtf_only` computes diffraction MTF scans from pupil pairs without a point image map where
  every grid supplies a smooth pupil (otherwise an internal map with the usual sampling limits is used); MTF scopes identify
  their object field and reference axis.
- **MTF acceptance in Project runs** (#541, closes #104). Optional monochromatic diffraction MTF points and sampled
  lower-limit curves with direct samples, signed margins and the limiting condition.
- **Aspheres** (#467, #534). Odd radial coefficients (A3 to A19) beside the even ones, and A20, in Projects, tracing, CSV and
  ZMX (`ODDASPHE`, `XOSPHERE`).
- **Prescription exchange** (#472, #537, #542, #548, #500, #463, #573; closes #204, #57, #317, #35). Placed mirror trains
  export with an AGF read-back of the model glasses; CODE V and OSLO radial phase imports; wedged and immersed folds,
  elliptical lens apertures and joined prisms import; external index tables, provenance and Cauchy model glasses round-trip;
  `--all-configurations` verifies every zoom state of an edited ZMX hand-off; non-air image loss is reported on export.
- **Sided mirrors, aperture contours and ray histories** (#606). Independent mirror faces and coatings (also on facets),
  finite apertures and through holes traced against their physical contours, and opt-in sampled-ray histories in selective
  evaluations.
- **Budgets and work limits** (#490, #491, #498, #508, #511, #516, #525 to #532). Every sampling, refinement, integration,
  return, scatter, probe and harmonic limit is a Project `compute_budget` setting or a per-request `work_limits` entry of
  imaging, through-focus, sensor imaging, sampled sources, pupils, focal fields, ghosts, cold stops, detectors, PSF,
  radiometry, irradiance, modulators and cavities, each with a default, a schema description and a preflight cost
  (`capabilities().analysis_work_limits`). An input beyond a limit is refused before allocation.
- **Structured diagnostics** (#493, #502, #507, #509, #510, #512 to #524, #533). Every issue code has a registered set of
  facts in `numerical_context`; messages are one sentence and actions stay within the tools.
- **Evaluation sessions** (#469, #483, #496). Bounded evaluation products and catalogs are retained across candidate
  switches (capacities and evictions visible), a checked edit's lowering is reused by the next run, and every evaluation
  capability states bilingual text and measured costs.
- **Point pupils** (#480). `point_pupil_sine` traces a finite geometric cone from a point, independently of Gaussian validity.
- **Lens surfaces** (#465, #479). Optional `surface_quality` (scratch-dig, ISO callouts, Ra, Rq) and `rim_finish: FLAT` for a
  sharp opaque flat rim.
- **Primary views** (#488, #569, #570). `primary_view` previews the primary trace, `display=True` a lighter mesh; optical
  views can show registered CAD parts with measured path crossings.
- **Optomechanical assemblies** (#441, #603; from #440 and #588). Plan, compare and reopen compositions with verified catalog
  bindings and on-demand display geometry; delivered models and assembly inputs stay usable across catalog refreshes and
  refusals.
- **Assembly plans** (#475, #485, #492, #494, #456). Editable insertion paths and compound member steps; customer hardware and
  declared boxes in the preview scene (3.2); plan findings in the local drawing (4.3) and outlined in views; refusal
  commands under `error.details`; generic ADAPTER and OTHER rows in USER mechanical catalogs (schema 1.4).
- **LCOS subframes** (#580). `results.modulator_subframes` averages the focal irradiance of synchronized subframes.
- **Materials** (#449, #538, #546). Documented 3-5 µm temperature models, supplier-specific MWIR absorption comparisons and the
  Fairfield PVD ZnSe record `ZNSE_HOWE2026_FAIRFIELD`.
- **Examples** (#540, #545). A two-lens 2x design example, and how to build and orient native mirrors.

### Fixed

- **Large rectangular arrays** (#613). The CLI skips a redundant solid inspection when deciding how to report an
  evaluation's exit status. A requested inspection, a record or a complete run still checks the geometry. For suitable
  boxes, the contact search stops at the first point that reaches the maximum possible contact depth.
- `results imaging` with a dense launch grid needs about half the memory and time (#342); lens Projects with power
  ratings take 25 % to 45 % less time (#359, #360).
- A run never replaces a person's own modulator pattern file in its run directory (#378), and removes the staged files an
  earlier killed run left (#292).
- A workspace accepts a validation record of one of its Project's configurations (#395).
- `rebind_catalogs` re-evaluates mount findings, and the drawing recovery edit rebinds the catalogs (#380). Each edit op
  reports its own changed items (#295). Plan refusals repeat `--plan-id` and `--tolerance`, and notes quote the commands
  they name (#293).
- Exporting a lens with a rectangular clear aperture returns a refusal report instead of raising `TypeError` (#355).
- Every JSON API method answers an exception it does not document as `INTERNAL_ERROR` with the exception's `type`
  (through `json_api.call_method`; `run_results` and `configurations_comparison` also when called directly), as the
  command line's exit 70 does, instead of raising it to the host (#45).
- The `cavity` and `thermal` rows of `os-optics capabilities` name the `pattern_files` and `pattern_dir` arguments their
  entry points take (#416). A grating order's groove path adds its three components in index order, the same bits on
  every Python, as its description says; the built-in `sum` compensated them from Python 3.12 (#413).
- Catalog checks and lookups work in read-only stores (`CATALOG_STORE_READ_ONLY` for writes) (#452).
- Runs verify at read boundaries and reuse the evaluated optics (#458); local Project saves and runs are protected against
  concurrent writes and upgrades, and verification recomputes the digest from the stored request (#596).
- Monitor providers: `doctor` reports them and the disable switch takes 0, off, false and no (#489).
- The package description links resolve outside the source tree (#572 and this release); a refused catalog product in
  `export-prescription` names its `optical_sku` (#599).
- Declared surface inputs are normalized and thin-sample validity reaches the plane, detector and targets (#468); declared
  optics compile in their supplied model frame with missing hulls extended (#484); large facet patches stay whole (#474).
- Tests pass with pytest 9.2 and NumPy 2.6 (#602). The share of a beam stopped before a plane is computed in bounded
  batches, so a small bench no longer needs about 4 GB (#608, closes #598). Identical one-sample LCOS fields give the
  per-pixel power bit for bit on every platform (#610, closes #590).

### Changed

- **Workspace validations of configurations name their configuration.** `workspace_status` rows and the
  `workspace_record_validation` reply carry `configuration_id`, the configuration a validation was compared with (`null`
  for the Project itself). For a Project with configurations, `current_validation` is `null` until every configuration
  has a `CURRENT` validation, and the new `current_validations` gives the latest one per configuration (#407).
- **Curved beams on a modulator** (#397). `results modulator` names a beam whose wavefront is too curved for the pixel
  aperture moments to reach their tolerance (`validity.aperture_moments_unresolved`, reason
  `MODULATOR_APERTURE_MOMENTS_UNRESOLVED`) with the share of its power they leave out and the bound on how far it may
  move a relative power. The run's check `aperture_moment_omitted_share` fails, and above a bound of 0.01 every value but
  the incident power is `OUT_OF_MODEL_SCOPE`. A beam the moments resolve keeps its payload and hashes.

### Known issues

- Clipped Gaussian beams are treated as in 0.19.0 (#583, #584, #587): a beam clipped by several similar rims in turn
  reuses the Gaussian share at each rim, and a power target on a small detector or pinhole at an aberration-dominated focus
  is decided from the paraxial Gaussian, so such a power limit or window rating can read as met where wave optics says it
  is exceeded. Fixes merged to `main` (#585, #591, #595, #600) withheld coherent sums, peaks, exposure bounds and ghost
  bounds for ordinary designs and were reverted before this release (#607).
  For a close decision, [check the power independently](docs/en/results.md#power-on-a-small-detector-or-behind-a-stop)
  even when the run reports `PASS`. Propagate the field from before the first aperture when several openings clip it (#612).

### Development

- `scripts/dev_wheel.py` builds a wheel from any commit or working tree, with a build record for downstream repositories
  (#276, #281).
- The checks of `tests/test_hygiene.py` pass again on main: the quarter turn of the `PROJECT_POSE` recipe, the decimals of a
  `SYSTEM_APERTURE_AXIS_MISMATCH` warning's beam axes and the floor share of followed stopped light are named, documented
  module constants, and the degree of an aperture moment is added without the built-in `sum`. No result changes.
- The Node parity harness, its lockfile and the Pyodide CI shards are removed; the optical regressions run on native Python
  (#442). The paired evaluation benchmark measures run writes (#470).
- The full suite passes again on `main` (#607): the Dec 31 clipping series is reverted, hygiene findings in the display
  geometry and imaging modules are fixed without behaviour change and the unreleased 1.15.0 contract baseline is re-recorded.

## 0.19.0

Projects need no change and keep their hashes. The Engine schema is 1.14.0 (was 1.13.0) and is part of the engine input, so
every Engine input hash changes: a run saved with 0.18.0 or earlier reads `HISTORICAL` (reason `ENGINE_CHANGED`) in
`results freshness`. **Run the Project again** to compare it with 0.19.0 or to use the new analyses. The saved run stays
readable, and `project verify` reports a 0.18.0 run as `CONSISTENT`. The ray geometry model is 1.3 (was 1.2). The numerical
config (1.7.0), json_api (1.9, with added methods and queries) and the package dependencies are unchanged.

Check these cases after the upgrade:

- light that reaches the edge of a lens. The flange outside a face's own edge and the glass side now block it where it
  really meets them;
- a `.zmx` file whose mechanical radius `MEMA` is larger than `DIAM`. Without an `OEMA` record the curve now ends at `DIAM`
  and the report says `PROFILE_EXTENT_AMBIGUOUS`. Some files written by earlier versions are of this kind. Saved Projects
  are not affected;
- a CSV prescription with `wavelengths_in = AIR`, whose design band now keeps its end wavelengths.

### Added

- **Sensor imaging for lenses as built.** Evaluate the MTF, relative illumination and distortion of a lens with tilted or
  decentred elements at stated sensor points with [sensor imaging](docs/en/sensor-imaging.md)
  (`project sensor-imaging`, `results sensor-imaging`, `json_api.sensor_imaging`). With tolerances, a number is refined over
  the pupil density or stays unknown. Without them, the report gives its reading at each chosen density. The report also
  bounds element thickness and air gaps over their full radius and measures the F-number. `colour_evidence` lists each
  colour's transmitted light, complex transfer and irradiance for other programs.
- **Through-focus imaging.** Repeat the imaging analysis at several positions of the image plane with
  [through-focus imaging](docs/en/through-focus.md). Positions share one dense trace of the lens where nothing lies between
  them, and the report says where a new trace was needed. `reuse_rays: false` traces every position on its own.
- **Relative illumination and ghost power.** Measure direct [relative illumination](docs/en/radiometry.md) off axis with a
  reverse pupil integral and a forward annulus check. Compare [sampled ghosts](docs/en/ghost-radiometry.md) using separate
  masks, sensor integrals and pixel peaks.
- **Polychromatic transfer.** Combine the complex optical transfer functions of several wavelengths at a common plane on
  request, with the curves and refinement diagnostics of each. `spectral_normalization: TRANSMITTED_FLUX` weighs the lines by
  the light each one transmits. The default is unchanged. `results imaging --format text` prints the MTF at 50 and
  100 cycles/mm in one line per curve.
- **LCOS reflection matrices.** An LCOS `TABLE` phase response may state each drive level's whole reflection matrix
  (`orthogonal_amplitude`, `orthogonal_phase_rad` and the `coupling_ab_*` / `coupling_ba_*` elements), for example from
  [os-optics-lc](https://github.com/JunLin615/os-optics-lc/issues/27). `results modulator` then maps each pixel's field by
  its matrix, and the ray trace reflects a uniform level by it and keeps the coupled light in a pattern's power bounds
  (`MODULATOR_POLARIZATION_COUPLED`). A response without these fields keeps its payload, hashes and results.
- **LCOS sub-pixel fields.** An LCOS modulator pattern may state `subpixel_fields`: the reflected field at `s_x x s_y`
  samples per pixel and one wavelength, a complex `.npy` file bound by its SHA-256, for example the fringing fields that
  [os-optics-lc](https://github.com/JunLin615/os-optics-lc/issues/10) computes. `results modulator` then samples the beam
  at the samples and propagates them, so the lower efficiency of short-period gratings and their zero order appear; the
  ray trace takes such a device as patterned and bounds its beams (`MODULATOR_SUBPIXEL_FIELD`). A pattern without them
  keeps its payload, hashes and results.
- **Prescriptions and drawings.** Read extended even aspheres through A18 from ZMX files. The CSV column `a2` gives the
  r^2 term of an even asphere, and a nonzero `a1`, which means a cone slope, is reported with the correct mapping.
  `os-optics surface sag PROJECT --surface S1 --at 0,3,6` prints the sag of a saved Project to compare with the vendor's
  drawing. Material records can be pinned from local AGF files by SHA-256, and `prescription_identity` compares
  prescriptions. Guides: [ZMX files](docs/en/zmx.md), [catalog](docs/en/catalog.md#open-a-prescription-with-a-local-agf-file).
- **Tolerance edits.** [Optical tolerances](docs/en/tolerances.md) maps decentre, tilt, spacing, radius and index errors to
  Project operations. `set_component_pose` and `set_observation_pose` accept `rotation: {axis, angle_deg}`, and a zero tilt
  leaves the Project and its hash as they were.
- **Pupil trace sessions** reuse a checked lowering for repeated ray batches from the same Project.
- **Rim inspection.** `project solids --rim` inspects a finite lens [rim](docs/en/finite-rims.md) with a flat platform you
  specify.
- **Customer tables** (#109). Enter imperial threads such as `1/4-20` with `--table-thread`. The preview
  uses `1-4-20` for the grid. Set `--table-thickness-mm` to match the slab below the mounting face.
  Without a thickness, the preview and the height checks both use 12.7 mm. Older plans keep their digests.
- **Earlier mechanical catalogs.** `catalog sync --mechanical-release VERSION` fetches the release a saved plan needs and
  keeps the active one. `OPENSCI_MECHANICAL_CATALOG_URL` names the manifest of a static mirror.
- **Order reviews.** `order quote --address ADDRESS_ID` keeps the shipping address in the commands it prints. The JSON API's
  `check_bom_review` checks an edited review against its purchase BOM offline.
- **Camera view.** A page can save the viewer's camera with `getCameraPose()` and restore it with
  [`setCameraPose(pose)`](docs/engine/VIEWER_MATERIALS.md).

### Changed

- **Finite lens edges.** The trace follows finite lens profiles, opaque flanges and side walls, and separates close
  intersections with an asphere. The solid check covers the thickness minima between radial samples and refuses undefined
  endpoints. It lists an edge thickness above the review ratio as INFO up to 150 % of the clear diameter and as a warning
  above it, and gives the typical range.
- **ZMX apertures.** Import and export keep the clear aperture, the chip zone and the mechanical edge apart and report edges
  the Project does not represent. `require_full_rims=True` refuses them.
- **Vignetted pupils.** Imaging checks the rim of the launched light before it accepts a vignetted pupil. A field whose pupil
  is not enclosed reports `PUPIL_UNDERSAMPLED`. A coating outside its range or an unresolved pupil withholds the curves
  that depend on it. The document lists the default fields it left out and the requested wavelengths that matched no line.
- **Modulator power.** `results modulator` names normalizations that the propagating field does not resolve
  (`normalization_unresolved`) and the beams that light both states of a micromirror array (`micromirror_interception`).
- **Anchor-only assembly plans** (#142). When OpenSci mounts no optic, `derive` now sizes and centres the board
  on the non-source origins. A light source can stand beside the board without increasing the purchase size or
  shifting the optics off the board. Recentring an anchor-only plan uses the same rule. Plans with only
  light sources still use all origins. A failed mounting attempt with no hardware placed also excludes
  light sources from the candidate board footprint.
- **Drawings.** Check `drawable` before requesting an [assembly drawing](docs/en/assembly-plan.md). The derive summary
  offers `draw` only when available. Both derive and check report the remedy for an empty dimension list.
- **Diagnostics.** `GAUSSIAN_TWISTED_ASTIGMATISM` names the surface and the alignment that failed and says how to read the
  traced rays. Monitor queries explain overlapping bounds on untraced power. A run's summary and manifest carry a
  `status_note` that explains the overall status beside the target assessments.

### Fixed

- **Board fit for customer-supplied optics** (#154). If a customer-supplied optic lies beside the board,
  `derive` tries the same supports again with every non-source origin included. When no allowed layout
  fits within the search budget, the original layout and its placement warnings remain. A folded design
  with a customer-owned end lens now keeps a valid direction for its holder slot after rounding.
- An interrupted write of an assembly plan's `plan.json` is restored from the plan's verified journal.
- The power of a beam pair at a dark port of an interferometer follows the same rounding rule as its plane and stays inside
  its recorded bounds (#73).
- CSV prescriptions given in air wavelengths keep both ends of their design band (#167).
- Commands that read JSON files accept the UTF-8 or UTF-16 byte-order mark that Windows PowerShell writes (#227).
- `catalog sync` reports a mechanical catalog manifest answered with HTTP 429 as `UNAVAILABLE` and keeps the active release.
- Viewer labels stay inside narrow windows (#223).

## 0.18.0

Projects need no change: the Engine schema (1.13.0), numerical config (1.7.0), json_api (1.9) and every Project and
Engine input hash are unchanged. A run saved with 0.17.0 reads `CURRENT` in `results freshness` (`engine_build_matches`
false) and `CONSISTENT` in `project verify`.

### Added

- **Light and dark viewer page.** The `os-optics view` page follows a light or a dark theme, its 3D scene included: the theme
  a host sets on `<html data-os-optics-theme="light|dark">` (followed in place, without a reload, a camera reset or a shader
  rebuild), else `?theme=light|dark` in the address, else the system's preference. On the light scene each beam keeps its
  wavelength's hue, deepened only as far as 3 : 1 contrast needs; the dark scene is the previous look, with the light casing
  under blue and violet beams. Panels, labels, legend swatches and the axis triad follow. The page reports
  `window.__opensciViewer.themeSupport === 1` and `<html data-os-optics-theme-applied>`. **Save PNG** keeps writing the
  run's own figure (pixel for pixel the 0.17.0 picture in either theme); `--snapshot`, the scene documents and the
  calculations are unchanged. Reference: [viewer materials](docs/engine/VIEWER_MATERIALS.md).
- **Monitor providers.** A package installed beside the Engine can register a provider in the entry-point group
  `os_optics.monitor_providers`: `provider(kind, origin_dir)` is asked for a monitor for each evaluation that has none
  (`run`, `evaluate`) and once for each `os-optics` command that evaluates nothing (`command`: `catalog`, `schema`,
  `--help`, `results`, ...). Its monitor observes the evaluation beside the run's own monitor and is told a summary when
  it ends (`finished(summary)`: status, targets met of declared, Project hash, duration). It cannot stop or fail a run,
  and every number, hash and run file is unchanged; `OS_OPTICS_MONITOR_PROVIDERS=0` turns providers off. So a viewer can show
  a script's own `EvaluationSession` loop, or `project run` in a terminal, as it happens. Reference:
  [results and export](docs/engine/RESULTS_AND_EXPORT.md#runs-of-many-beams).

### Changed

- **Beam height of an anchor-only assembly plan** (#219). When no optic needs OpenSci hardware, `assembly plan derive`
  refuses an explicit `--beam-height-mm` outside the bound mechanical policy's inclusive range: `PROJECT_REJECTED` with
  `reason` `OUTSIDE_SUPPORTED_RANGE`, `requested_beam_height_mm` and `supported_beam_height_mm`, and no revision is
  written. Either endpoint is accepted; the default height and plans that mount hardware are unchanged. Reference:
  [assembly plan](docs/en/assembly-plan.md).
- **Fidelity of LCOS and DMD modulators in the run manifest** (#221). The `element_models` row of a spatial light
  modulator (`MODULATOR`), catalog or Project-declared, reports `fidelity` `IDEAL_THIN_ELEMENT`, given by the same
  `model_fidelity` rule as the catalog listing and the 3D view. Only that manifest metadata changes; earlier run
  archives still verify and reload. Reference: [results and export](docs/engine/RESULTS_AND_EXPORT.md).
- `os-optics interop show optimization-tolerance` points to os-optics-kit for tolerance sweeps and sensitivity
  rankings, beside SciPy or Optuna for custom optimization and SALib for global sensitivity analysis (#216).

## 0.17.0

Projects need no change: the Engine schema (1.13.0), numerical config (1.7.0) and every Project and Engine input hash
are unchanged. A run saved with 0.16.0 reads `CURRENT` in `results freshness` (`engine_build_matches` false) and
`CONSISTENT` in `project verify`.

### Added

- **Prescription export** (#199, #204). `os-optics project export-prescription PROJECT --out FILE [--format
  zmx|seq|csv|surface-table-json] [--configuration ID] [--glass name|model] [--catalog FILE] [--report FILE]
  [--no-read-back]`, `os_optics.prescription.export_prescription(project, format=...)` and the JSON API's
  `export_prescription(document, options)` write a coaxial Project's optics as a sequential prescription: a `.zmx`
  subset (`zemax-zmx/1`), a documented CODE V `.seq` subset (`codev-seq/1`, catalogue glasses named by their
  manufacturer, a prescription's tabulated glass kept as private-glass nodes), the engine's own CSV surface table
  (`csv-surface-table/1`) or a JSON surface table. Each export has a report that says per feature `EXACT`, `DEGRADED`
  or `REFUSED` with a stable code (vocabulary `os_optics.prescription.export_report:ExportCode`); a refused export
  writes no file, and by default the written text is read back and compared. A Project off the axis origin is reported
  as a frame shift; backward field sources, a glass with no dispersion (`MODEL_GLASS_CONSTANT`) and outputs that name
  the Project, the catalog or each other are refused. `os_optics.prescription.extract_surface_table(project)` returns
  the ordered surface table alone, and `capabilities()["prescription_write_formats"]` lists the formats. Guide:
  [Exporting a lens prescription](docs/engine/PRESCRIPTION_EXPORT.md).

### Fixed

- `order quote`: the `TOO_MANY_ROUNDS` recovery hint quotes the review and BOM paths, so a path with a space, an
  apostrophe or a backslash can be copied into sh and PowerShell (#214).
- `--format` choices of the CLI list each export format name once.

## 0.16.0

Upgrade note: the probes of untraced light (ghost reflections, coating transmissions, clipped light) now trace at most
the default budget (512 paths, 2048 steps) unless the Project declares a power rating or a target that reads that
light's bound. A Project that raised `compute_budget` to finish that cascade, with only geometry targets, can therefore
leave targets `UNKNOWN` (`MAX_PATHS`) that 0.15.0 decided: declare the power target, or inspect the light with
`os-optics results ghosts`. See "Changed" below.

### Added

- **Paraxial analysis in a session** (os-optics#200). `EvaluationSession.paraxial_analysis(project, request)` analyses a
  Project with the session's catalog, model kind and compiled elements. After an evaluation of the same Project it
  compiles no element, keeps every element and Engine product the session holds, and counts as a lowering in
  `statistics()`. `paraxial_analysis` takes `compiled=` (a dictionary the caller keeps, as `lower_project` does) and
  `model_kind=`. The reply is unchanged. The JSON API and `project paraxial` are unchanged.
- **Parametric candidates** (os-optics#203). `os_optics.local.ParametricSession(project, variables, outputs, targets,
  catalog)` evaluates candidates of one Project that differ in a few numbers, each variable an address of a number the
  Project holds or `{"pose_of": ID, "axis": "x" | "y" | "z"}`. `evaluate(values)` equals `EvaluationSession.evaluate` of
  the edited Project (`edited_payload(values)`): the same Engine input hash and values, bit for bit. A candidate that
  moves only positions is lowered by moving the poses of the candidate before it (`lowering.reposed_lowering`): nothing
  parsed, lowered or compiled (`statistics()["reposed"]`). `evaluate_batch(candidates, return_exceptions=False)` returns
  the candidates' evaluations in input order. A Project with configurations is refused.

### Changed

- **The probes of untraced light keep the default budget unless a power requirement reads them** (os-optics#202). The
  probe pass that follows ghost reflections, coating transmissions and clipped light traces on the Project's
  `max_paths` / `max_trace_steps`, as before and byte for byte, when the Project declares a power rating or a target
  that reads that light's bound (`power_W`, `coherent_power_W`, the detector metrics, the two-beam irradiance and
  visibility metrics, `power_rating_utilization`). Otherwise each limit is at most the default (512 paths, 2048 steps),
  so a larger `compute_budget` no longer raises it: on the kit's aspheric-lens case (8192 / 200000, spot-size targets)
  `untraced_light` takes about 11-15 times its `readings` evaluation (two runs on a shared Linux host) instead of about
  380 times (217 s before). Light the probes leave is recorded as
  before: a `MAX_PATHS` notice, which now states the probes' allowance, the stop in
  `outcome.execution.budgets.exhausted_by_phase.untraced_light` under the run limit the allowance comes from, a
  `BUDGET` part in each plane's `value_basis`, and `MAX_PATHS` on the targets it leaves undecided. Where the probes stop
  at the default without such a requirement, the notice and a dark plane's `suggested_action` say that a larger budget
  follows no more of that light, and point to declaring the power target or to `os-optics results ghosts`. This also
  changes the notice of such a run at exactly the default budget (snapshot `trace_freeform_surfaces`). A beam or
  two-beam geometry target on a plane where it selects no traced beam reads only whether untraced light may arrive, so
  without a power target there it may stay undecided where a raised budget finished the cascade.
- **An identical candidate in a session** (os-optics#203). An `EvaluationSession` does not parse an equal Project
  document again, hashes the Project of `Evaluation.identity` once, and reads the ray paths and model-scope findings of an
  identical evaluation again instead of making them: they are listed in `Evaluation.reused` and no longer in `executed`,
  and `statistics()["executions"]` no longer counts them for such an evaluation. Every output is unchanged. On the kit's
  aspheric lens (`requirements`, a new equal document and `identity` read per call), an identical candidate took 21-24 ms
  instead of 80-160 ms (medians of 30 calls in interleaved processes on a shared 16-core host at load 28-37).
- **Compiled elements kept by what they compile from** (os-optics#201). A declared element, and each member of a
  `COMPOUND` unit, is kept under a digest of its own model and the materials, coatings and member models it names, with
  the design point and the environment; editing one model compiles again only the member that places it. An
  `EvaluationSession` keeps the compiled elements in a bounded least-recently-used cache
  (`EvaluationSession(compiled_cache_size=...)`, `os_optics.local.CompiledElementCache`; default the larger of 32 and
  twice the most entries one lowering used; 0 keeps nothing) instead of those of the latest Project only, so a
  central-difference loop (base, +h, -h, base, ...) compiles each element state once. The optical-solid check takes each
  element's own body and findings from the same cache; the checks between bodies and against unit envelopes always run.
  `statistics()` adds `compiled_members`, `reused_members`, `evicted_elements`, `held_elements`,
  `compiled_cache_size`, `inspected_bodies`, `reused_bodies`, `evicted_bodies` and `held_bodies`; `compiled_elements`
  and `reused_elements` keep counting components. A plain dictionary passed as `compiled=` keeps the latest-lowering
  rule. Requests, Engine input hashes and results are unchanged.
- **Far aspheric surfaces left out of a trace step** (os-optics#203). At each trace step the tracer skips the root
  search of an even-asphere (sag) surface when a lower bound of every live ray's intersection time with it lies beyond
  that ray's nearest exactly computed surface, and reuses the crossing surface's hits instead of intersecting it again.
  Watched, holed and freeform surfaces are never skipped. Results are bit for bit those of the full search
  (`Tracer._cull_far_surfaces = False` restores it). On the kit's aspheric lens a probe evaluation took about 40 % less
  time; spherical lenses are unchanged.

- **Facet solids around optics** (os-optics#92). The optical-solid check (`project check`, `project solids`, every run)
  takes a `FACET_SOLID`'s closed facets as its body, convex or not, instead of the box around them: a lens may sit inside
  a ring mount, tube or cell of facets. The depth of a shared point is its exact signed distance from the facets.
  Tessellated facets lie up to their stated chord deviation (`max_chord_deviation_mm`) from the part's true surface, so
  the true parts share the facets' measured depth give or take the deviations of both bodies (summed: the allowance).
  Measured deeper than the 1e-6 mm tolerance plus the allowance, the parts overlap and the Project is refused
  (`OPTICAL_BODIES_OVERLAP`, the allowance in `limit_mm`). A measured overlap, contact or gap within the allowance of the
  tolerance cannot be decided from the facets: `OPTICAL_BODIES_CONTACT_UNDETERMINED` with `reason`
  `WITHIN_CHORD_DEVIATION`, the measured depth (`value_mm`, negative for a gap) and the allowance (`limit_mm`), a
  WARNING while the true parts may overlap (an INFO when they cannot, but may touch or be clear). It does not refuse the
  run, and it certifies neither a contact nor a clearance. A tessellated part at a compound unit's envelope (a body entering it,
  a member reaching outside it, `MEMBER_OUTSIDE_ENVELOPE`) is decided the same way. `FACETED_EXACT` facets keep the tolerance alone. The design geometry (the layout's reservation) is still
  the box. Measured on one core: a lens in a 5000-facet ring 0.9 s, in a 40000-facet ring 4.9 s.
- **Faces around holes** (os-optics#92). A planar face of facets around holes (the annular face of a ring mount, a tube,
  a pinhole holder) is traced as one plane whose clear aperture is its outline less its holes, instead of facet by
  facet: a beam on the annulus no longer divides at the facets' edges (`FACET_EDGE_DIVIDES_BEAM`, `OUT_OF_MODEL_SCOPE`)
  and such a part has fewer traced faces (`max_mesh_patches`). Light passes the holes as any surface's holes. A face
  whose hole touches its outline or another hole, or whose outlines have more than 1024 corners together, is still
  traced facet by facet. Faces, and so the traced faces' ids (`<instance>/facets.t<k>`), change for such parts; runs
  of them must be run again.
- **Paraxial placement without the optical-solid check** (os-optics#200). The paraxial and cavity analyses
  (`paraxial_analysis`, `cavity_analysis`, `project paraxial`, `project cavity`) lower the Project without the
  optical-solid check, whose report they never read; they never refused a Project for it. Their results are unchanged.
  On the kit's five-element aspheric lens, a paraxial analysis takes 76 ms instead of 416 ms.

### Unchanged

- Engine schema 1.13.0, numerical config 1.7.0, json_api 1.9, and every Project and Engine input hash. A run saved with
  0.15.0 reads `CURRENT` in `results freshness` (`engine_build_matches` false) and `CONSISTENT` in `project verify`.
  Run it again with 0.16.0 where the untraced-light probes or a faceted part with holes (above) take part.

## 0.15.0

### Added

- **Readings of quantities** (os-optics#59). A reading names a metric and a target's selectors with no comparison
  (`[{reading_id, metric, observation_id, source_id, wavelength_nm, parameters, ...}]`). Python
  (`EvaluationSession.evaluate(readings=...)`, `Evaluation.readings`, `RunResults.readings`), the JSON API
  (`evaluate_project` / `evaluate_prepared` `readings`, the `run_results` query kind `readings`) and the CLI
  (`project evaluate --readings FILE`, `results readings RUN --readings FILE`) answer each one with a `Quantity`: value,
  unit, state and `value_basis`. It is measured by the targets' measurement path and qualified by the model-scope
  findings as the target of the same selection is. The plan adds what its metric reads (`needed_by`
  `reading:<id>`); an excluded capability leaves it `NOT_COMPUTED`. An ambiguous selection is refused for that reading
  alone (`READING_AMBIGUOUS`, naming each candidate beam); malformed readings refuse the request (`READINGS_INVALID`).
- **Configuration selection on every analysis surface** (os-optics#49). `configuration_id` is a named parameter of the
  JSON methods `evaluate_project`, `prepare_evaluation`, `evaluate_prepared`, `linear_optical_network` and
  `inspect_optical_solids`, of `EvaluationSession.evaluate` and of `project solids --configuration`. The evaluation
  records it (`identity.configuration_id`, omitted for a Project of its own), and the imaging, field, ghost and
  focal-field documents of a configuration's run or evaluation state it in their settings. `load_run` and the
  `run_results` query know a configuration's run directory as such.
- **Spatial light modulators in a Project** (`MODULATOR` model kind, #27). An LCOS phase modulator or a digital
  micromirror device, declared (`optical_models`, or the native classes `modulator.lcos_phase` and `modulator.dmd_tilt`)
  or a catalog product, compiles, lowers, runs, is written, verified, reopened and rerun like any other component.
  - The component states the pattern it shows (`modulator_pattern`): a `UNIFORM` value, or a `FILE`: a NumPy `.npy`
    array beside the Project, bound by its SHA-256. The Engine request carries the digest; the arrays travel beside it
    (`patterns` of `os_optics.evaluate`, `pattern_files` of the run functions and of the JSON API methods
    `check_project`, `update_project`, `run_project`, `evaluate_project` and `prepare_evaluation`, `--pattern-dir` of
    `project check`, `project update`, `project run`, `project evaluate`, `project network` and `project pupil`; by
    default the directory of the Project file). Every analysis that traces a run again reads the run's pattern files
    (`RunResults.patterns`); a trace never takes a pattern file whose array it was not given for an unknown pattern: it
    refuses it (`INVALID_INPUT`, reason `MODULATOR_PATTERN_NOT_SUPPLIED`). Optical solids, sections, layouts and the
    paraxial analyses read no pattern array and need no pattern file.
  - A refused pattern names its component: `MODULATOR_PATTERN_REQUIRED`, `_CONTENT_UNSUPPORTED` (also a pattern on a
    component that is not a modulator), `_MISSING`, `_HASH_MISMATCH` and `_INVALID` (no `.npy` file, a malformed
    header, shape, dtype or values; a file name that differs from another pattern's only by case, or a Windows device
    name).
  - A run copies each pattern file into its run directory, lists it in `manifest.json` (role `modulator_pattern/<name>`)
    and `project verify` checks it (also the copies beside a configured run's `project.json`); `RUN/project.json` reruns
    with it and the run stays `CURRENT`. A run never removes a pattern file beside `project.json`: run in the Project's
    own directory, the person's pattern file is the copy it lists.
  - The ray trace splits the light (PHYSICS_SCOPE P10m): a DMD into an on beam and an off beam by the share of the
    beam's spot on each mirror state, each reflected about its state's tilted normal; an LCOS into the field across its
    modulated axis, reflected specularly, and the modulated field, steered by the pattern's mean phase gradient (a
    uniform value is a reflecting retarder). Each carries at most its share x `fill_factor x reflectance`. The pixel
    lattice and the pattern spread that light into diffraction orders the trace does not follow, so every DMD beam, and
    every LCOS beam except a uniform value on a `fill_factor` of exactly 1 with a stated reflectance, states its power as
    that upper bound (`power_upper_bound_W`; `OUT_OF_MODEL_SCOPE`, `MODULATOR_POWER_BOUNDED`, reason
    `MODULATOR_DIFFRACTION_IN_ANALYSIS`), never as a value; `results modulator` computes the orders. Directions, the
    ledger (the incident power booked once to `UNMODELLED_RESPONSE`) and the arithmetic shared by every runtime are as
    before. A pattern that is not one ramp leaves the modulated beam with no Gaussian beam and no optical path; network
    exports through a modulator, or behind a modulator's bounded or unfollowed beam, are refused
    (`PHASE_UNDEFINED_MODULATOR`). The ghost analysis states a primary behind a modulator `BOUNDED`
    (`BEAM_POWER_UNKNOWN`) and a ghost carrying such light `UNKNOWN`, never a `KNOWN` 0.
  - `set_component_product` / `set_component_model` keep the component's pattern; a native modulator's component
    template shows a uniform start pattern.
  - `catalog list` and `catalog_products(summary=True)` list a catalog that holds a modulator product (#179; it failed
    with an internal error, exit 70). A modulator's row states fidelity `IDEAL_THIN_ELEMENT`, as the 3D view does, and
    its `mechanism`, `pixel_count` (`[columns, rows]`) and `pitch_mm` (`[x, y]`); `--wavelength-nm` / `wavelength_nm`
    select it within its product's `working_band_nm`. The rows of other products are unchanged.
  - Contracts: Engine schema 1.13.0 (the `modulator` interaction); public catalog schema 3.7 (category `MODULATOR`,
    forms `LCOS_PHASE_MODULATOR` and `DIGITAL_MICROMIRROR_DEVICE`; no published catalog carries one yet). Projects stay
    `2.0`: `modulator_pattern` and the new model kind are optional, so existing Projects keep their bytes and hashes.
- **Modulator field analysis** (`MODULATOR_FIELD` 1.0, #27). `RunResults.modulator_field(device_id, request)`,
  `os-optics results modulator RUN --device ID [--request FILE]` and `json_api.run_results` kind `modulator` analyse the
  light a run's spatial light modulator returns from its pixels by scalar Fraunhofer diffraction (PHYSICS_SCOPE P10n,
  request schema `modulator-field-request`): the back focal plane of an ideal lens, the outgoing directions, the
  diffraction orders of a periodic pattern, the power through an observation plane's active area, or the reflected
  field on the device.
  - The device, its pose and its pattern are resolved from the run by the instance id (declared or catalog: the same
    result); the beams on it come from tracing the run's request again in-process.
  - The reply is an analysis document bound to the run (Engine build, input and result hashes, settings hash; the
    settings name the device, pattern digest, phase-response digest, wavelength and power normalization). Relative
    powers are fractions of the light on the pixel array; absolute ones are known with a stated reflectance and bounded
    (`REFLECTANCE_NOT_STATED`, `INCIDENT_POWER_UNKNOWN`) otherwise.
  - Each mirror state of a DMD sends out the power its mirrors receive: the states' fields are scaled so each state's
    propagating power equals its share of the light on the array, keeping their coherent sum and the lattice orders (a
    50/50 pattern gives two clusters of 0.459 and 0.461 of the light, not 0.55 and 0.37). Uniform patterns and LCOS
    results are unchanged, bit for bit.
  - `COLLECTION` projects directions straight to the plane only in the far field of the beams on the device. It states
    the bound on its error against Gaussian propagation (`arrays.collection.far_field`, the validity check
    `collection_far_field_error`, limit `COLLECTION_FAR_FIELD_MAX_ERROR` 0.01, reached at about 6.92 Rayleigh ranges);
    beyond the limit the collected powers are `OUT_OF_MODEL_SCOPE` (`COLLECTION_NOT_FAR_FIELD`) with an estimate,
    never `KNOWN`.
  - Refusals are codes (`MODULATOR_FIELD_*`, exit 1), among them `MODULATOR_FIELD_COLLECTION_OBSTRUCTED` for an
    element between the device and the collecting plane.
  - `scripts/modulator_system_evidence.py` runs a vortex on an LCOS and the orders of a striped micromirror array
    through `native build`, `project run` and `results modulator` against independent references.
- **Local assembly plans** (`os_optics.assembly_plan`, `os-optics assembly plan derive | show | check | edit | history |
  preview | draw | bom | run-optics`, schema `os-optics.assembly_plan` 1.0). A plan says which mount, post, post holder
  and board hole hold each optic, who supplies each part and what is bought. It is derived, edited, checked, previewed
  and drawn on this computer, with no token and no network. A plan directory keeps every revision, the Projects they
  bind and a journal with op ids (`--op-id`, `--expect-base`, `--require-check`). Item ids stay stable across revisions.
  A candidate with findings is still written. The derivation's findings about a part (e.g. `MOUNT_NOT_FOUND`) survive
  edits that only change what is bought or pinned, and `revert_to` restores the target revision's findings with its
  decisions (#112).
- **Public mechanical catalog** (`opensci.public_mechanical_catalog` 1.0). It covers posts, post holders, mounts and
  breadboards (`OS-MECH-*`) with their engineering facts and the basis of each fact, as one conservative profile per
  identity. `catalog sync` also fetches it when the service offers it (verified by SHA-256; its absence is not an
  error). Also new: `catalog mechanical list | show | status`, and `--mechanical FILE` / `OS_OPTICS_MECHANICAL_CATALOG`
  for user-provided documents, including your own hardware (`USER-MECH-*`).
- **Assembly kernel** (`os_optics.assembly_plan.kernel`): mount, post and holder selection, beam-height lift, layout
  search and diagnosis over the public mechanical catalog.
  - Ties are broken by delivered degrees of freedom, surplus, evidence basis and identity.
  - A refusal becomes a finding on a fallback candidate (`DERIVE_FELL_BACK` with the refusal's finding).
  - Work budgets end in `SEARCH_BUDGET_EXHAUSTED`, never a hang.
- **Plan checks**, plan-level and on every edit:
  - interface: shape, size, thickness range, transmissive aperture, thread, post diameter, board thread, insertion
    depth, height closure;
  - DOF delivery, fixation holes and declared envelopes (`declare_envelope`, `RESERVED_SPACE_INTRUSION`);
  - supply and optics freshness (an optic move marks the bound run `STALE`; `run-optics` binds a new one);
  - the unchanged local layout check of the plan's preview package;
  - placement (`PLAN_CHECKS_VERSION` 1.1.0): `PLACEMENT_BELOW_BOARD` (error), `PLACEMENT_OUTSIDE_BOARD` and
    `PLACEMENT_ABOVE_HEIGHT_RANGE` (warnings) name a design item whose origin lies below the board top, outside the
    board (a light source excepted) or above the mechanical policy's highest beam height, with the distances, the
    board, the beam height and the changes that clear them. A plan with no optic to mount gets the smallest allowed
    board that holds the XY span of every design origin;
  - configurations: a plan of a Project that declares configurations mounts its base geometry and reports it
    (`CONFIGURATION_NOT_SELECTED`, a warning listing the configurations and those whose component poses the base
    equals), and such a plan is never `CURRENT` for any run. `run-optics` refuses it (exit 65,
    `CONFIGURATION_NOT_SELECTED`) with the commands that plan one configuration, which name the `--catalog` and
    `--mechanical` files given and repeat the settings the plan records (customer table, beam height, board-size
    limit, time limit and the optics still your own); a setting the command line cannot express is named in
    `next_note`, not guessed (#146, #149). A run of a Project's configurations given as a plan's run is refused
    (`RUN_HAS_CONFIGURATIONS`, exit 65, with the per-configuration commands). A run
    directory without `local_validation.json` is named in its `PROJECT_REJECTED` message. `run-optics --mechanical
    FILE` passes the documents to the bind.
- **Local outputs of a plan:**
  - the Assembly Preview Package with a `LOCAL_PLAN` binding (manifest 3.1, local usage terms);
  - Assembly Detail 3.2;
  - the Detailed drawing 4.2, titled "Assembly drawing of your design", with a parts legend from the design BOM (who
    supplies each row);
  - `assembly draw PACKAGE --design-bom FILE`;
  - `assembly plan draw` refuses a plan with nothing to dimension (every optic and component placed as an anchor, as
    in an imported prescription) with `DRAWING_NOTHING_TO_DIMENSION` instead of `PLAN_HAS_FINDINGS`; its details name
    the anchor items and the optics a re-derive with the same mechanical catalog would mount (`mountable`; never an
    optic no mount of the catalog holds), and the CLI prints the commands as argument lists and per shell
    (`next_argv`, `next_shells`, `next_commands`, `next_note`): one edit of the drawn plan, bound to it with
    `--expect-base` and `--require-check` (`set_supply`, then `set_mounting CHAIN`), which keeps the board, the
    customer table, the recorded settings, the optic's place and the bound run; a derive into a separate plan when
    that edit cannot apply; read-only commands for a historical revision. The texts run as printed in Windows
    PowerShell and Git Bash, a JSON `--op` included (#146, #149).
    `PLAN_HAS_FINDINGS` always lists its blocking findings. `draw --help` lists draw's exit codes and refusals.
  Existing 3.0 / 3.1 / 4.1 packages still verify and draw byte-identically.
- **The viewer opens a plan without a token** (`os-optics view PLAN_DIR` or a plan package; `--finding ID`): parts are
  coloured by their check status, and finding pairs are highlighted.
- **Bills of materials:**
  - the design BOM (`os-optics.design_bom` 1.0, every item, lines `D1..Dn`);
  - the purchase BOM, which is exactly the version-2 quote body (`PLAN` and `SPARE` lines; customer-owned and
    unselected items are excluded and reported). `--schema-version 1` writes the earlier body.
- **Purchase BOM quotes** (`os-optics order quote BOM.json [--confirm REVIEW.json]`, `client.quote_bom`). The service's
  line review (`ORDERABLE` / `CHANGES_REQUIRED`) gets a review file with a proposed confirmation, which is checked
  locally before it is sent. The review file names the BOM it belongs to (`bom_request_sha256`, `round`):
  `--confirm` with another BOM, a missing BOM or an unbound review is refused before anything is sent
  (`CONFIRMATION_BOM_MISMATCH`, `INPUT_FILE_UNREADABLE`, `CONFIRMATION_NOT_POSSIBLE`). A confirmation answered with
  new changes writes the next round (`BOM.review-2.json`), confirmed the same way; a later review's `submitted`
  confirmation must be the BOM with the recorded decisions applied (`earlier_decisions`), the recorded service review
  must list exactly the submitted lines, and the confirmation sent must be the BOM with every recorded decision
  applied, in every round (`REVIEW_INCONSISTENT` otherwise, nothing sent). `--review-out` never replaces an input file, directly or through its temporary name
  (`REVIEW_OUT_COLLISION`), and one that cannot be created is refused (`REVIEW_OUT_UNWRITABLE`), both before sending; a
  review that cannot be written after sending still prints the answer and its `resolution_id` (exit 73). The
  `order create` next command of an `ORDERABLE` quote is printed like the confirmation command (`next_argv`,
  `next_shells`, `next_commands`), and both repeat `--api-url` and `--token-file` when they were given (the token
  file by its absolute path, never the token; a value that has the form of a token is never repeated), as do the
  re-quote hints, so the confirmation and the Order go to the service that quoted, with the same token. The
  `order create` refusals `DESIGN_ALREADY_ORDERED` and `BOM_CHANGES_UNCONFIRMED` of a command given `--api-url` or
  `--token-file` name the next command with them (the additional Order also with the same `--address`); without
  them nothing changes (#132, #130). A
  `confirmed_changes` whose decisions have the wrong shape (for example an array `line_id`) is refused with
  `PART_LIST_INVALID` (exit 65, `details.decision`, `details.fields`) before anything is sent, and a replacement
  quantity above an `ABOVE_LIMIT` line's limit is refused locally (`DOES_NOT_RESOLVE` with the `limit`). The service's
  `TOO_MANY_ROUNDS` refusal gets a hint: quote the confirmed lines as a new BOM.
- **Account handoff without a token:** the registration and sign-in URLs (`OPENSCI_ACCOUNT_URL`), the token location
  and the resume command (`resume_argv`; `resume_command` with `resume_shells`, the shells it is quoted for -- sh, and
  on Windows PowerShell and sh with one text whenever one exists, paths written with `/`; `resume_commands` per
  shell). It keeps every option that changes the request (`--schema-version`, `--confirm`, `--review-out`,
  `--api-url`, `--json`) with absolute paths; the `next_command` of a review is printed the same way and keeps
  `--json`. The same BOM gives the same idempotency key.
- **JSON API 1.9:**
  - new methods `derive_assembly_plan`, `check_assembly_plan`, `apply_assembly_plan_ops`, `assembly_plan_preview`,
    `assembly_plan_drawing`, `assembly_plan_bom`, `mechanical_catalog` and `read_project_value`;
  - the `design_bom` option of `generate_assembly_drawing`;
  - JSON Schemas (`os-optics schema assembly-plan | assembly-plan-ops | design-bom | purchase-bom | bom-review |
    public-mechanical-catalog`).
- `scripts/local_assembly_smoke.py` runs the plan journey on an installed wheel. CI runs it on the candidate wheel.
- **Native sequential prescription import:** `os_optics.prescription.read_prescription_project(path, catalog=...)`
  opens a centered sequential `.zmx`, `.len` or `.seq` file as a validated native Project with editable elements, field
  probes and the prescribed image plane; the zoom positions of a multi-configuration file become native
  configurations. A prescription's own tabulated glass table becomes a native Project material whose
  `TabulatedDispersionV1.origin` is `SOURCE_TABLE` (`SourceTableIndexMaterial`); `PublicMaterialV1` refuses that
  origin, so a catalog material never states it. See [Importing a lens prescription](docs/engine/PRESCRIPTION_IMPORT.md).
- **Any Project value by its stable-id address** (#169): an address is a `/`-separated path whose list segments are
  the items' ids (`optical_models/<model_id>/model/surfaces/<surface_id>/radius_mm`, `.../members/<member_id>/pose`,
  `components/<instance_id>/nominal_pose/position_mm/0`, `observations/<id>/...`, `targets/<id>/...`,
  `configurations/<id>/component_poses/<instance_id>/...`); an integer index only for lists without ids. It works for
  every model kind and every instance-level field. Read with `os-optics project get PROJECT ADDRESS`,
  `json_api.read_project_value` (JSON API method; `capabilities().project_ops.read`) or `os_optics.local.read_value`;
  write any JSON value with the Project operation `set_value {address, value}` (atomic, the edited Project validated as
  a whole). `components/<id>/model/...` reads the model the component is simulated with (its declared model, or its
  product's model in the pinned catalog release) and is read-only (`ADDRESS_READ_ONLY` names where to write or how to
  copy a catalog model in). Refusals `ADDRESS_INVALID` / `ADDRESS_NOT_FOUND` (with the `candidates` the container holds)
  / `ADDRESS_READ_ONLY` (`AddressErrorCode`, in the refusal registry). No Project schema change: existing Projects keep
  their bytes and hashes.
- **System aperture:** the optional `system_aperture` of a Project or configuration (`ENTRANCE_PUPIL_DIAMETER`,
  `OBJECT_NA`, `IMAGE_F_NUMBER`, `FLOAT_BY_STOP`), `system_aperture_analysis` and `trace_system_pupil`, and `os-optics
  project pupil`. See [System aperture analysis](docs/engine/SYSTEM_APERTURE.md).

### Changed

- The BOM-only OpenSci service retires the following. The client maps each retirement by its code and prints the local
  command that replaces it, with recovery `USE_LOCAL_PLAN` and exit 67:
  - design ordering: `resolve`, and `order create` of a design resolution (`ORDERING_BASIS_RETIRED`);
  - hosted previews and drawings, optical layouts, mounting sheets and artifact sets (`ROUTE_RETIRED`);
  - derived mechanics and other order options (`ORDER_OPTION_RETIRED`).
- Drawings are never uploaded. `assembly drawing` keeps the files on this computer, and `--no-upload` is accepted and
  has no effect.
- `BOM_CHANGES_UNCONFIRMED` (409) has the recovery `CONFIRM_BOM_CHANGES`.
- `native describe modulator.lcos_phase` names a phase response's optional `source`, the key the contract reads. It
  named `basis`, which a build refuses. It also lists the `data_kind` values. `modulator.lcos_phase` and
  `modulator.dmd_tilt` state their catalog equivalents: `MODULATOR` `LCOS_PHASE_MODULATOR` and
  `DIGITAL_MICROMIRROR_DEVICE`, compared on the row's `pixel_count` and `pitch_mm`.
- `os-optics --help`, the package description, the READMEs and the agent guide name the companion packages and when to
  use each: os-optics-kit (one `optical-design` agent skill, plus modulator patterns), os-optics-lens (starting
  prescriptions) and the optional os-optics-lc (an LCOS phase response computed from its liquid-crystal cell; never a
  DMD).

### Unchanged

- Numerical config 1.7.0 and every Project hash. Engine input hashes do change: Engine schema 1.13.0 is part of the
  lowered request, so a run saved with 0.14.0 reads as not current (`results freshness`) and should be run again.
- Existing valid catalog documents using schemas 3.0 through 3.6 remain valid as written.
  Publishing a `MODULATOR` product requires schema 3.7.
