# os-optics — Architecture

Status: describes the Engine at the contract version `SCHEMA_VERSION` of `src/os_optics/_version.py`; a change that moves a
boundary stated here updates it in the same change. This document is normative for module
boundaries, public contracts and dependency choices. Physics scope is in
`PHYSICS_SCOPE.md` and numerical conventions in `NUMERICAL_CONVENTIONS.md`.

## 1. What the engine is

`os-optics` is a **deterministic, offline engineering computation library**. One evaluation is a pure function of its
request and of the `EvaluationState` the caller holds (section 7); without a state it is one call:

```
ValidationRequest (Pydantic, JSON)  ->  validate()  ->  ValidationResult (Pydantic, JSON)
```

It is not a database, web API, cloud service, supplier resolver, catalog or
file store. It performs no I/O of any kind while computing (no network, no
filesystem reads of user data, no environment probing other than the
Python/NumPy versions recorded in the manifest, no clocks, no global
mutable caches, no multiprocessing).

Invariant: same canonical input + same engine version + same
`NumericalConfig` = same result within the declared numerical tolerance.

## 2. Layering

```
 JSON / Python objects
        |
        v
 contracts/   Pydantic v2, frozen, extra="forbid", JSON friendly   <-- public boundary
        |  (validated, then lowered once)
        v
 scene/       lowering: contracts -> numpy-backed internal structures (dataclasses)
        |
        v
 math/ optics/ layout/ control/   pure numerical code, NumPy arrays / dataclasses, no Pydantic in loops
        |
        v
 validation/  targets, aggregation, issue synthesis   -> Pydantic results
        |
        v
 manifest/    canonical serialization, hashing
```

Rules:

* Pydantic objects are created only at the boundary (input validation and
  result assembly), never inside ray/beam/optimizer inner loops.
* `math/` depends on NumPy only. `optics/`, `layout/`, `control/` depend on
  `math/`, `config` and `errors/`, never on `contracts/` request/result types
  except through `scene/` lowering.
* `contracts/` never import `optics/` etc. (one-way dependency), so contracts
  can be frozen independently of algorithms.
* No module reads a module-level mutable. All tolerances travel in an explicit
  `NumericalConfig` object (frozen, hashed into the manifest).

## 3. Package layout

```
src/os_optics/
  __init__.py          public API: validate, validate_json, __version__, contracts re-exports
  _version.py          ENGINE_VERSION, SCHEMA_VERSION, NUMERICAL_CONFIG_VERSION, MODEL_VERSIONS
  config.py            NumericalConfig (all epsilons/tolerances, each documented)
  errors/              Status, ErrorCode, ValidationIssue, EngineInputError
  math/                vectors, rotation (quaternion), pose, rng (PCG64 -> uniform/normal)
  contracts/           frozen public models (see 4)
  scene/               contracts -> internal lowering
  optics/
    materials/         constant / Sellmeier / tabulated n(lambda), coatings, range checks
    surfaces/          plane & sphere intersection, aperture, Snell/reflect/TIR, thin lens
    polarization/      Jones calculus, transverse-basis transport, Fresnel, elements
    gaussian/          q-parameter / ABCD (x,y independent), truncation, applicability
    rays/              non-sequential scheduling, packets, trace records and virtual observations
      propagation/     straight legs and gradient-index transport
      footprint/       surface bounds, aperture clipping, central obstructions, light beside a lens and pupil cells
      interactions/    interfaces, thin elements, transmission, gratings, modulators, crystals and second harmonics
    interference/      two-beam analytic model
  layout/              footprint, keepout, beam envelope, moving envelope (Shapely, 2D/2.5D only)
  control/             actuators, sensors, Jacobian, Levenberg-Marquardt, recoverability, Monte Carlo
  validation/          target metric registry, out-of-scope registry, pipeline, ray_paths (chief / pupil ray export)
  evaluation/          the capability table, the evaluation plan and EvaluationState (composable evaluation, section 7)
  manifest/            canonical JSON, hashing, ValidationManifest assembly
  catalog/             the local public optical catalog store (verified releases, state.json) and its synchronization with
                       the catalog service (manifest + conditional GET, sha256-verified downloads, heartbeat, import);
                       the only place besides client/ with network access (remote.py)
  local/               local design workflow: catalog resolution (explicit > installed in memory > local store, pinned
                       release first), ProjectDocumentV2 -> Engine lowering, compile.py (the one optical model -> Engine
                       element compiler: catalog products through a catalog resolver, Project-declared models through a
                       Project resolver, compound units flattened into one component), declared.py (catalog -> declared
                       model copies), model validity guards, LocalValidationRecordV1, run_optical_project (the stages of
                       run.py composed by evaluate.py: EvaluationSession, selective evaluation), parametric.py
                       (ParametricSession: candidates that differ in a few numbers; a pose-only candidate lowered by
                       moving poses, lowering.reposed_lowering), run directory (artifacts.py),
                       json_api.py (JSON-in/JSON-out entry points for local hosts),
                       prepared.py (the JSON API's prepared evaluation handles: EvaluationSession objects kept by handle,
                       bounded, least recently used evicted),
                       submission.py (the transport-free commercial submission body + idempotency keys; re-exported by client/)
  results/             the scientific result layer of a run (load_run -> RunResults): monitors, arrivals, paths, power
                       budget, rays, geometric wavefront, irradiance map, metric descriptors; CSV / JSONL / JSON / NPZ
                       export built in memory (docs/engine/RESULTS_AND_EXPORT.md)
  optical_view/        Optical Simulation View: scene builder over one run's result + ray paths, GLB writer (no I/O)
  network/             linear optical network export (opensci-linear-optical-network/v1, contracts/network.py): per source two
                       lab-polarized probe traces of the same tracer, output-mode clustering by Gaussian mode overlap, transfer
                       matrix from quantized path terms, element Jones matrices (TraceObserver.branch_spawned), classical-limit
                       check against the coherent superposition (docs/engine/LINEAR_OPTICAL_NETWORK.md); local/network.py lowers a
                       Project for it
  assembly/            local assembly layout / gross-collision check of a verified Assembly Preview Package (stage six):
                       GLB -> closed welded meshes, winding-number ray-column overlap, interface engagement zones,
                       AssemblyLocalValidationV1 (pure Python floats, deterministic across CPython builds)
  assembly_plan/       local assembly plans, including chain placement, derivation, edits and checks
  _vendor/             the vendored contract bundle shared with the OpenSci service (design, catalog, optical
                       view, assembly preview package + local validation result, catalog release manifest); no catalog data
  cli.py               `os-optics catalog|project|assembly|schema|validate|compare`
  cli_results.py       `os-optics results ...` / `os-optics export ...` (stdio and the export file only)
  cli_network.py       `os-optics project network PROJECT` (the network JSON on stdout or --out)
  cli_evaluate.py      `os-optics project evaluate PROJECT [--outputs ...]` / `--describe [ID]` (json_api.evaluate_project)
```

In `assembly_plan/`, [chain.py](../../src/os_optics/assembly_plan/chain.py) places an optic and its supports.
Both derivation and [edits](../../src/os_optics/assembly_plan/ops.py) use
[`derive.ChainBuilder`](../../src/os_optics/assembly_plan/derive.py) to turn a placement into items, links and findings.
For an edit, construct the builder with the Project, current plan content and kernel board. Call `add_chain` with
the placement, classified optic and hardware ids by role, or `add_anchor` with the classified component.
[The derivation tests](../../tests/test_derive.py) compare rebuilt chains with the original plan for both resolved
and unresolved hardware.

### Reviewed component trials

[ComponentTrials](../../src/os_optics/assembly_plan/component_trials.py) accepts a separately pinned
`opensci.component_trials` input. Its entries name disjoint mechanical identities and reviewed cases.
The optical and mechanical file digests must match. The command builds a temporary mechanical document
with its own content digest. It never activates that document or writes a release to the catalog store.
Only the selected case can provide the request and fit evidence to a mount, accessory or seated lens
planner. Replacement hardware is local to that solve. External Project bindings preserve the reviewed
datum, including the relative source and coupon geometry for clear-edge cases. Known blocked paths
remain visible for diagnosis. A saved preview binds the inputs and any external Project. Reopening
recomputes every result field, including the empty purchase BOM, before accepting the snapshot.

An interface library contains only [single-interface cases](../../src/os_optics/assembly_plan/component_interface.py).
Mixing these with component previews is rejected. The loader recalculates all interface cases before
listing them. The solver uses the selected identity, its reviewed evidence and, for stage references,
the bound base catalog. A dimension budget may use an identity without a collision model. The resulting
`INTERFACE_ONLY` snapshot records a local fit, skips system collision checks and cannot grant ordinary
planning or purchasing eligibility.

For a cube seat with a model version conflict the default is refusal. A reviewed `cube_relief` case
may bind `evidence.selected_reference` to the host `sku`, a lowercase `source_sha256`, the exact
`tested_request` and scope `VIRTUAL_ONLY`. The reviewer checks the file digest before pinning the
library. The engine checks these fields and requires a quarantined, unverified collision profile.
The input request cannot supply this evidence. All seating and interference checks still run.
The fit carries the conflict and reference digest, and the pose warns about the model version.

An explicit `component solve --place` maps these same checks to [local poses](../../src/os_optics/assembly_plan/component_placement.py).
The library loader still requires the reviewed inputs. For flat seats, opposed rings and fixed jaw
openings the caller may override just the flat disc thickness. Request locks apply to the effective
dimensions. An untested jaw thickness within the arm limit retains a contact warning. A hard
overrun fails. A span without measured end positions stays in a midpoint frame. The `LOCAL_PLACEMENT`
snapshot records its host, poses, warnings and assumptions. Reopening recalculates the pose from
the pinned case and the effective thickness and compares the full snapshot. Neither mode runs a
system collision check.

[Project selection](../../src/os_optics/assembly_plan/component_project.py) resolves one instance in
the pinned optical release, checks role, delivery and mounting eligibility, then records the Project
hash, SKU and pose. Eligible prescriptions replace only the trial lens or disc. Orderable unmounted
bare optics require an explicit geometry study. Simulation-only and housed products remain excluded.
The effective request and reference data are separate. A free observation can move the reviewed
fixture as a rigid body about the vertical. A screen projects its local footprint into that observation.

The `ring_stack` interface binds an assumed pair with a reviewed working face, ring thread and host
port. The opposed faces set the minimum occupied length. The model has no adapter datum or remaining
travel. An optional thickness override changes the stack about the disc center.

For `screen_spot` the operator pins front fixture projections in panel-centered YZ coordinates.
The caller may change the endpoint, offset or diameter for a +X circular spot. Subtract the offset
from the front endpoint and add half the thickness along X to find the panel center. A negative
edge margin or nonpositive distance margin to any projected box prevents placement. The latter is
a conservative screen. Reopening uses the effective request and the original projections.
Neither interface derives a support chain or updates the underlying catalog facts.

### Shared-board composition

[Target screening](../../src/os_optics/assembly_plan/composition_target.py) tries each compatible
choice on a fresh ledger without committing substitutions. The solve repeats approval and fit checks.
An existing anchor gains one parent. Its native identity and pose stay fixed. For a round seat the
signed optical axis determines the support yaw, contact determines its XY and height determines insertion.
Explicit grid locks and existing reservations precede the search. A rigid mount can pass its own incident
or outgoing beam segment only if both ends of the axial overlap lie strictly inside its documented bore.
All other segments retain the ordinary box check. This check covers axes only. A composition never
promotes a trial into a native revision or authorizes procurement.

When binding a complete optical run for a branched layout, [run axes](../../src/os_optics/assembly_plan/run_axes.py)
verify the result and its input and result hashes against the local record. The revision digest covers
the optional `bindings.optics_run.chief_axes` polylines in design coordinates. With `check_openings`,
every route must match the current Project, component visits, parent branch and absorbing endpoint.
The composition transforms the matched surfaces into the board frame for both screening and viewing.
It [checks every segment of a visit](../../tests/test_plan_run_axes.py) through a supported opening.
Any missing or ambiguous match keeps the entire nominal set. Saved plans without these paths replay
unchanged. Ordinary support search still uses nominal axes.

The optional `part_settings` map in the pinned composition inputs is keyed by public mechanical SKU.
[Settings validation](../../src/os_optics/assembly_plan/part_settings.py) binds it to the combined identities.
Missing allowances are zero. A preview can report a conditional diametral or axial shortfall, with
the signed gap and provenance. Only approximate static screening envelopes contribute an allowance
to a pair. A neutral CAD bound for a stationary rotary mount can independently prove separation after
a proxy hit. The original bodies still check beam paths, reservations and board edges. The ordinary
mechanical release, construction tolerances, claim of physical fit and purchasing rules are unchanged.

An optional [loaded seat](../../src/os_optics/assembly_plan/project_seat.py) binds an explicit list of
optical SKUs to an existing recipe. The planner rechecks the selected thread variant and curved
contact annuli, or each incident and reflected path at both ends of every mirror opening. It exempts
only those segments in the corresponding housing body. The choice reuses a native optical instance,
requires explicit trial approvals and records unresolved contacts separately. The same solver runs
on candidate probes, joint placement and [replay](../../tests/test_composition_seats.py).

For tubes and irises, [fork checks](../../src/os_optics/assembly_plan/kernel/tube_contact.py)
project the fork and arm bounds at the yaw of each reachable hole. The shoulder and known screw
head also have to stay on the board. This only establishes a single static orientation.

[CompositionPlanner](../../src/os_optics/assembly_plan/composition.py) reads a local
`opensci.assembly_plan.composition_inputs` 1.0 document. Its `bindings` contain both catalog file hashes.
Each `libraries` key is the SHA-256 of its exact UTF-8 component library string.
[Catalog sync](../../src/os_optics/catalog/assembly_catalog.py) negotiates optional assembly inputs
on the mechanical manifest. It checks both active release hashes, the size, the file digest and the
planner's nested bindings before activation. Reads recheck the cached file and the matching release
pair. A remote omission, denial or invalid replacement leaves the local selection intact. The
[mechanical store](../../src/os_optics/catalog/mechanical.py) retains the last selected descriptor for
each optical and mechanical digest pair. A new library for the same pair supersedes the earlier one.
Replaying that earlier library still requires its approved archive entry or a reviewed file and its
independent digest. See [sync tests](../../tests/test_assembly_catalog_sync.py) and
[replay tests](../../tests/test_assembly_catalog_archive.py).
The catalog browser joins preview identities by SKU. The support resolver uses the original documents.
An existing mechanical identity can have an empty-mount recipe without redefining its geometry.
`recipes` map names to a target SKU, kind, approved case and required actions. The service supplies
public dimensions and installation alternatives. Private evidence stays with the reviewer.
The caller selects a recipe and any permitted hole or position variables. Existing component and interface
snapshots keep their own schemas and cannot be promoted through this command.

The separate `opensci.assembly_plan.composition` 1.0 snapshot records its request and prior requests with
their digests. An optional ordinary base must open and pass validation with the bound documents. Recompute
the base context, project transform and every overlay revision before accepting a saved result. The original
1.0 support contract and its embedded collision checks stay in force. Replaying against a changed base fails.

[Layout](../../src/os_optics/assembly_plan/composition_layout.py) owns instance IDs, support parents, other
contacts, reservations and design quantities for one attempt. The board top is at world Z=0 in millimetres.
A fresh ledger per choice combination prevents partial reservations on retry. The engine preserves original
instances, including the source, and checks nominal beam segments against added bodies. Native planners
handle internal fits. Cross-group checks use solid primitives where supported, conservative envelopes for
screening or tilt, and explicit unknowns for absent geometry. A screen overlap is a risk. Keepouts and
the dedicated stage envelope checks can reject a placement. A local datum cannot create a board pose.

[StagePayload](../../src/os_optics/assembly_plan/kernel/translation_stage.py) supplies thickness, taps and
bounds to both selection and placement. The ordinary observation planner retains its virtual payload.
The [stage adapter](../../src/os_optics/assembly_plan/stage_payload.py) accepts a separately bound identity
or an empty face. A stage reference already includes its output offset. Apply only the final layer's
accumulated translation when carrying a reviewed receiver pose into the board frame. A post replacement
removes the stock projection before screening. Trial snapshots always prohibit purchase export.

The [reference placement boundary](../../src/os_optics/assembly_plan/composition_reference.py) accepts
separate reviewed recipes with source-labelled facts. Every such recipe requires `REFERENCE_ASSEMBLY`
and lists the missing real-world evidence. The solver validates the selected post, face, carrier or panel
against its local case, checks the path to the board and tags the affected rows and connections with
`placement_basis=ASSUMED_REFERENCE`. The original identity, collision eligibility, local case and ordinary
plan stay unchanged. The available board path depends on the declared assumptions. The input library
must retain the prior recipe if both scopes are to be offered. Each snapshot still requires the exact
library that produced it. Recomputing a snapshot digest cannot turn assumptions into measurements.

### Native display adapters

The command line supplies an authorized reader to the [display resolver](../../src/os_optics/viewer/display_geometry.py).
Only the catalog transport handles display HTTP requests and loopback checks. The resolver can synchronize
access to a per-reader mesh cache with a lock. It never starts threads or selects a catalog release.
The normal viewer consumes GLB or falls back to simplified meshes. For explicitly configured local CAD,
the [native worker adapter](../../src/os_optics/viewer/cad_worker.py) starts the selected Python reader
with a fixed module name and a timeout. It drops the display trial token. The mesh loader checks the
returned arrays in memory. The solver needs neither this process nor a CAD installation.

The [section helpers](../../src/os_optics/layout/sections.py) cut holes and triangulate oriented 2D
profiles with Shapely. The viewer extrudes the caps and boundaries. Preview dimensions and faceting
do not change the collision bodies of the synchronized mechanical release.

### Estimated rotation stops

[Rotation seating](../../src/os_optics/assembly_plan/kernel/rotation_seat.py) applies when a `ROTATION` mount
has a `seat_stop_x_mm` value with basis `PREVIEW_ASSUMPTION`. [Catalog mechanics](../../src/os_optics/assembly_plan/optics.py)
check effective delivery as a bare optic, a supported flat plate form, dimensions and any modeled faces.
The kernel requires a single round transmissive disk and places its local origin at mount
`x = seat_stop_x_mm - axial_max_mm`. Plan checks compare the transformed rear face center and direction
with the stop after edits. A successful nominal fit keeps an explicit warning about unverified retention.

### Mount-specific post compatibility

Schema `1.3` permits a threaded `SINGLE` mount to restrict post selection via `compatible_post_skus`.
The optional array must be nonempty, sorted and unique. Each entry references a `SINGLE` post in the
same release with matching top thread and `solid` collision geometry. The list restricts support
enumeration, pins and plan checks. Omitting it preserves the existing thread rules. Membership conveys
no measurement of thread engagement or depth.

### Static collision profiles

Schema `1.3` embeds `mode`, `quality`, `bounds_mm` and `bodies` under each OPENSCI identity's
`collision` field. The role comes from the identity kind. `MechanicalSources` loads the profiles
during catalog resolution. The plan pins the entire document's SHA-256 in `collision_sha256`.
A plan using this schema reopens against that same document, with no separate collision file.
The kernel restricts static support choices to `solid` profiles. Checks and previews reject
a mismatched binding. See [embedded geometry tests](../../tests/test_plan_embedded_collision.py).

Dedicated component previews call `KernelCatalog.for_component_planning` on the original document.
The typed preview roles can consume `screen` profiles from an embedded release. Ordinary supports
still require `solid`. A component catalog cannot satisfy a static plan's collision binding.
The stage trial checks the payload and sweeps the entire reference box by each layer's cumulative
displacement along each motion segment. Selection retries free choices while preserving user pins.
The output binds the document's content digest and records its assumptions. This separate trial
does not enable embedded stage geometry in an ordinary `derive --translation-stage` plan.
See [component catalog tests](../../tests/test_plan_component_catalog.py).

For boards with `thickness_mm` listed in `profile.conservative_parameters`, the envelope uses the maximum thickness. Only these boards require `collision.min_thickness_mm`, strictly between zero and that maximum. The top is at Z = 0. Side clearance uses the highest possible supporting surface at minus the minimum thickness.

#### Separate files for schemas 1.0 through 1.2

[The loader](../../src/os_optics/assembly_plan/collision.py) accepts bounded UTF-8 JSON with
`schema` set to `assembly.collision/1`, the byte hash `mechanical_sha256`, a reviewed source
catalog digest `source_digest` and `profiles` keyed by every identity of that one document.
Each profile carries `role` (mechanical kind), `source_sha256`, `quality`, `mode`,
`bounds_mm` (lower XYZ followed by upper XYZ) and up to 64 uniquely named `bodies`.
A body is either a `box` with `id`, `kind`, `min_mm` and `max_mm`, or a `cylinder` with
`id`, `kind`, `center_mm`, `radius_mm` and `height_mm` along local Z. Both use the
mechanical part frame. Reviewed and derived profiles allow filled geometry (`solid`)
or screening only (`screen`). Preview and quarantined profiles require `unverified` and
an empty body list. The offline reviewer verifies source alignment, coverage and evidence.
Runtime validates the pinned bytes and the mechanical binding without access to CAD.

Pass `collision=raw_bytes, collision_sha256=verified_sha256` to `derive_plan`.
The pin participates in the revision digest. Existing unbound plans keep their original
serialization. Older readers may reject the optional field. The kernel filters candidates
before ranking and uses yawed boxes and vertical cylinders during fixation search. A split
holder keeps its orientation while the fork rotates. Plan checks rebuild the bodies from
recorded poses after edits. The resulting findings augment the preview check. Examples
use [synthetic hardware](../../tests/test_plan_collision.py) and
[cylinder contact controls](../../tests/test_kernel_cylinders.py).

## 4. Public contracts

### 4.1 Frozen (physics/math layer)

`Vector3`, `Quaternion`, `Pose3D`, `Ray`, `RaySegment`, `OpticalSurface`
(plane, sphere; apertures; interactions), `OpticalPort`, `OpticalPath`,
`BeamState`, `GaussianBeamState`, `JonesVector`, `PolarizationBasis`,
`MaterialOpticalModel` (+ `CoatingModel`), `Target`, `Observation`,
`ValidationResult`, `ValidationIssue`, `ValidationManifest`, `NumericalConfig`.

"Frozen" means: field names and semantics may only change via a
`SCHEMA_VERSION` bump plus migration. This is enforced: `tests/fixtures/contract_freeze.json` stores the JSON-Schema hash of
each frozen model and `tests/test_fixtures_cli_freeze.py::test_frozen_contracts_are_unchanged_since_the_recorded_baseline`
fails on any change without a version bump (`python tests/generate_fixtures.py --freeze` rewrites the baseline). The version
moves once per release: the first change after a published release bumps it, and further changes before the next release
re-record the baseline within that unreleased version (`--freeze --unreleased`); a published version's contracts never
change in place.

### 4.2 Engine-side input snapshots

`EngineeringComponentSnapshot`, `EngineeringEnvelopeSnapshot`,
`ActuatorSpec`, `ControlSpec`, `SourceSpec` (wrapper fields other than the
physical beam parameters), `ProjectSnapshot` (container fields such as ids,
names, revision metadata), `ValidationRequest.project` envelope. An envelope's footprints are stated in its
plan-parallel frame (`EngineeringEnvelopeSnapshot.frame_pose`); an element's `mount_margin_mm` is the width of the
opaque mount ring around its clear aperture (rays beyond it pass by).

The engine never imports an ORM or `DesignPart`/`SupplierPart`/`AssemblyImplementation`; data reaches it as these
snapshots (`Database model -> adapter -> Engineering*Snapshot -> engine`).

## 5. Dependency decisions

| Package | Decision | Reason |
|---|---|---|
| numpy | required, `>=2.3,<3` | vector math |
| scipy | required, `>=1.16,<2` | interpolation (`PchipInterpolator`, `RegularGridInterpolator`) |
| pydantic | required, `>=2.11,<3` | public contracts |
| shapely | required, `>=2.1,<3` | `layout/` handles footprints, keepouts and planar sections |
| networkx | not adopted | the graph operations here only need trees |
| trimesh | not adopted | the Engine intersects analytic surfaces and planar facets directly with NumPy |

Shapely does 2D/2.5D footprint booleans, distances and buffering. It does
not replace 3D physics: beam/ray propagation, apertures and surface
intersection are NumPy.

## 6. Runtime targets

The engine runs on native CPython (`requires-python = ">=3.11"`, `MIN_PYTHON` in
`src/os_optics/_version.py`). CI exercises Python 3.11 with the declared dependency floors and 3.14 with the
lock. Install the pure Python wheel (`py3-none-any`) and the binary wheels of its dependencies from PyPI.
The numerical conventions keep scientific results and hashes reproducible across Python builds.

The CLI, Python API and local JSON API use the same engine. New local validation and assembly records identify
the runtime as `PYTHON_LOCAL`. Existing records keep the runtime identity supplied by their original producer.
The local viewer renders the engine's scene with JavaScript in a browser. It does not load a Python interpreter.

## 7. Statefulness

None in the Engine. `validate()` is a pure function of `(request)`. Caches (e.g., material
index lookups inside one trace) live for one call. There are no module-level
caches or mutable globals in the Engine. `engine_build_id` is recomputed per call from the
installed package's `.py` source bytes (read-only) and is used only for
the manifest; it cannot influence physics. Reuse across calls is an explicit object the
caller holds: an `EvaluationState` (below) keeps each capability's product and the build
id; a local `EvaluationSession` keeps that state, the catalogs it loaded and a bounded, least-recently-used store of
compiled elements keyed by what each compiles from, with the optical bodies its solid checks inspected
(`local/compiled_cache.py`), and for an identical candidate the latest Project document it parsed and the ray paths and
model-scope findings it read last. The local workflow's catalog store memoizes the parsed releases it reads
(`local/catalog.py`, at most four) and holds the releases a host installs in memory.

The [optical-solid checks](../../src/os_optics/optical_solids/checks.py) keep placed bounds, axial crossings
and sampled points on each placement. Replacing the pose starts with an empty memo. For two bodies defined
by exactly six rectangular half-spaces, the check projects the corners of each into the other frame.
The intervals include face slack and outward rounding through both transforms. Only a proved separation
beyond the contact tolerance in both directions removes the boundary searches. The axial surface test
remains independent. A box member wholly inside a rectangular unit envelope can be certified by the same
projection. Ambiguous cases retain the original sampling and refinement. The report still counts every pair.
The [box tests](../../tests/test_optical_solids_boxes.py) compare the resulting findings against the full
search for offset bodies, rotations, large translations and near contacts.

For two nondegenerate rectangular bodies with complete face patches, the contact search also bounds
the depth it could reach from either side. Each coordinate of a planar patch is monotone in each
parameter. The search encloses the face corners in local coordinates and again after the world
transform, then bounds each signed plane depth in the other body. It can stop at the first witness
that reaches the upper bound because a tie keeps the earlier point. The batched depth calculation
preserves the scalar operation order and the sample indices. Incomplete bounds use the original search.
The [contact tests](../../tests/test_optical_solids_contacts.py) compare both search orders and diagnostics.

Composable evaluation. An evaluation is a plan over named capabilities, one constant
table (`os_optics/evaluation/capabilities.py`), each with one implementation:

| Capability | Level | Requires | Phases | Implementation |
|---|---|---|---|---|
| `solid_check` | local | -- | lower | `local/lowering.py` `solid_check` |
| `scene` | engine | -- | (in trace) | `validation/pipeline.py` `_scene_node` |
| `beam_trace` | engine | scene | trace | `_beam_trace_node` |
| `secondary_rays` | engine | beam_trace | emitters | `_secondary_rays_node` |
| `plane_readings` | engine | beam_trace, secondary_rays; in a Project evaluation also model_scope | observation_results | `_plane_readings_node` |
| `power_ledger` | engine | plane_readings | -- | `_power_ledger_node` |
| `untraced_light` | engine | beam_trace, secondary_rays | untraced_light | `_untraced_light_node` |
| `plane_bounds` | engine | plane_readings, power_ledger, untraced_light | bounds, return_analysis | `_plane_bounds_node` |
| `surface_exposures` | engine | power_ledger; untraced_light for a design that states a power rating | exposures, return_analysis | `_surface_exposures_node` |
| `beam_pairs` | engine | plane_readings | interference | `_beam_pairs_node` |
| `layout` / `control` | engine (an Engine request only) | -- (flags `run_layout` / `run_control`) | -- | `_layout_node` / `_control_node` |
| `requirements` | engine | per target, `MetricDescriptor.requires`; in a Project evaluation also model_scope | targets | `_requirements` |
| `ray_paths` | local | beam_trace | ray_paths | `local/run.py` `traced_evaluation` (`validation/ray_paths.py`) |
| `model_scope` | local | ray_paths, plane_readings | model_scope | `local/run.py` `scope_findings` |
| `record` | local | solid_check, model_scope, the request's complete scope, every declared target | record | `local/run.py` `run_record` |
| `view` | local | ray_paths, plane_readings | scene | `local/run.py` `run_view` |

When [the evaluation CLI](../../src/os_optics/cli_evaluate.py) determines whether a target assessment
sets the exit code, it lowers the project for its request without inspecting solids. The evaluation plan
owns that work. A readings-only request skips it, `solid_check` can report findings on its own, and
`record` still applies the full check. The [CLI tests](../../tests/test_evaluation_cli.py) check these paths.

The run directory is no capability of an evaluation (an evaluation writes nothing): the table's
`EXPORTS` row `run_files` (`local/artifacts.py`, phase write) says how it is written --
`Evaluation.write_run(dir)`, `run_optical_project(project, output_dir=...)` or
`os-optics project run --out-dir`. `layout` and `control` run from an Engine request
(`os_optics.evaluate(request, capabilities=["layout"])`); a Project evaluation neither lists nor
accepts them.

An optional [sample history](../../src/os_optics/optics/rays/sample_history.py) belongs to a session's
recorder. The policy is fixed at session construction. When `secondary_rays` traces extended emitters,
the instrumented `SampleTracer` reads the same packets as the ordinary trace. It uses each native
known-power row as it is appended, including off-area and rejected crossings. The selected policy has no
effect on the evaluation plan, validation result, physical identity, trace hash or run files. Consumers
caching these side records separately should include the policy (`selection`), schema, version and
evaluation identity. A new trace replaces the recorder's evidence. Each completed evaluation retains its
own read-only snapshot. See the [history tests](../../tests/test_sample_history.py).

The `opensci.sample_history` version 1 document covers the traced extended emitters only. `coverage`
is sparse by monitor, source and spectral line. `unknown_power_crossings` counts geometrical crossings
omitted from the native row table because their power is unknown. The per-line `summaries` count
distinct samples and paths within each bin. Only `counted` rows contribute to `power_W`.
Missing entries of `group_counts` have zero interactions. Branches inherit a cursor per monitor at
the split so preceding rows remain unique. For multi-plane details, the cursor order gives the most
recent selected crossing. `preceding_observation_id` and `preceding_row_index` identify that row
within the same source and spectral line. `previous_row_index` links only within the current plane.
Coincident crossings follow the trace's native order. A crossing includes the physical events of its ancestors.
In `events` mode each entry of `paths` keeps only its own events and declares how many events of
the parent's full history it inherits. `representatives` retains the first counted example of each
distinct monitor, source and interaction-count signature up to the chosen limit, across wavelengths.
An example identifies the source line, sampling seed (in `lines`), sample and branch for replay.
`terminations` counts path ends. `sinks` copies the sample tracer's booked power, including any
unfollowed shares. A system-wide budget, including beam light or uncertain excitation of a sample,
requires `power_ledger`. The [user guide](../en/results.md#follow-samples-from-an-extended-emitter)
describes selection, limits and crossing order.

`plan_evaluation` adds the requirements of what is requested (and of each selected
target's metric) and refuses a selection it cannot run: an excluded capability that something
requested requires (`EXCLUDED_CAPABILITY_REQUIRED`, naming what requires it and the preset the
caller wrote), and the record with a selection of targets that leaves a declared target out
(`TARGET_SELECTION_INCOMPLETE`). `validate(request)` is `evaluate(request)`: the complete plan of
the same nodes; `os_optics.evaluate(request, capabilities=..., state=...)` runs a narrowed one,
whose result names its scope (`ValidationResult.evaluation`: requested, executed, not computed
with what each produces, the declared targets not selected) and states what did not run as not
computed (a plane without the plane bounds: `quantity_state` `NOT_COMPUTED`, `untraced_power_W`
null). Every target it is asked to assess has a result. A target on a stage the request itself
turns off reads as in `validate`; a target whose verdict a capability outside the evaluation would
decide is `UNKNOWN` with issue code `CAPABILITY_NOT_COMPUTED`, naming the capability to add. The local
run is the same composition one level up: `run_optical_project(project)` is
`EvaluationSession().evaluate(project, outputs=("complete",)).run()` -- the stages of
`local/run.py` (`prepare_project`, `traced_evaluation`, `scope_findings`, `run_record`,
`run_view`, `bound_run`) composed by `local/evaluate.py`; a `readings` evaluation runs
the stages its plan names and enters no other phase. An `EvaluationState` binds its
products to the physical identity (build, the design's physical inputs, numerical
configuration, schema version). It keeps the two most recently used identities by default. A changed target threshold
reuses them, and an evaluation over a state equals a fresh one of the same scope. A session
reads the ray paths and model-scope findings of an identical evaluation again (the same
recorder unchanged since, Engine input hash, compiled element objects and result) instead
of making them again.
`os-optics project evaluate --describe` and `json_api.evaluation_capabilities` publish
the table.

Ray paths. `validate_with_ray_paths(request)` runs `validate` once with a
read-only `TraceObserver` from [the trace records](../../src/os_optics/optics/rays/records.py) attached to the tracer. The
tracer calls it when a packet starts (source or branch point), after it is
advanced to a surface, after each interaction and when its path ends; the
observer copies positions, directions and alive masks and never writes back.
With no observer the tracer is unchanged. The resulting `RayPathTrace` is bound
to the run by the manifest's `input_hash` / `trace_hash`.

Result layer. A local run writes its ray paths as `ray_data.json`
(`ray_paths_document`, run manifest 1.1, checked by `verify_run_artifacts`).
`os_optics.results` reads a run directory (or its files in memory, or a bare
Engine result, or an evaluation held in memory: `Evaluation.results()`) and derives its
tables from the recorded results, so a table and its exports are a pure function of the
run's bytes. The wavefront and irradiance map are analysis over stored data (geometric
OPD of the stored pupil rays; the paraxial Gaussian superposition of the stored
arrivals), not new physics in the tracer. The imaging, ghost and field analyses are
the exception: they trace the run's own request again with their own pupil or field
sampling (`results/imaging_trace.py`, `results/ghost_trace.py`, `results/field.py`). A
query of a part an evaluation did not compute is refused with `NOT_COMPUTED`. `json_api.run_results` exposes the same queries to
local JSON callers. See `docs/engine/RESULTS_AND_EXPORT.md`.

## 8. Extension points

* New element type: add a discriminated-union member in `contracts/optics.py`
  and an interaction handler in `optics/surfaces/interaction.py`.
* New Project-declared model kind: add it to the Project contract's `ProjectSimulationModelV1` (vendored
  `_vendor/shared_contracts/optical_design/optical_model.py`) and compile it in `local/compile.py` (`compile_model`) into existing Engine surfaces;
  lowering, validity, the Optical Simulation View and both runtimes then use it with no other physics path. Its roles
  (`local/lowering.py` `DECLARED_MODEL_ROLES`) and its scene body (`optical_view/builder.py` `declared_body`) follow.
* New metric: register in `validation/metrics.py`; unsupported physics goes
  into the explicit out-of-scope registry (returns `OUT_OF_MODEL_SCOPE`).
