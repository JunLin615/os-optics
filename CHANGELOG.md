# Changelog

Earlier releases are summarized in `src/os_optics/_version.py` and on
[PyPI](https://pypi.org/project/os-optics/#history).

## Unreleased

### Changed

- **Curved beams on a modulator** (#397). `results modulator` names a beam whose wavefront is too curved for the pixel
  aperture moments to reach their tolerance (`validity.aperture_moments_unresolved`, reason
  `MODULATOR_APERTURE_MOMENTS_UNRESOLVED`) with the share of its power they leave out and the bound on how far it may
  move a relative power. The run's check `aperture_moment_omitted_share` fails, and above a bound of 0.01 every value but
  the incident power is `OUT_OF_MODEL_SCOPE`. A beam the moments resolve keeps its payload and hashes.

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
