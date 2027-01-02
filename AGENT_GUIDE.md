# Agent guide

OS Optics simulates optical designs locally: PyPI `os-optics`, command `os-optics`,
`import os_optics`. Tools, cases and skills are in `os-optics-kit`. Human guides:
[English](docs/en/README.md) · [简体中文](docs/zh-CN/README.md).

## Install and check

```bash
python -m pip install os-optics
os-optics doctor
os-optics catalog mechanical list
```

Python 3.11+.
`os-optics <command> --help` and `os-optics capabilities` describe every command.

The `protected` extra is optional: it adds only `cryptography`, for opening encrypted commercial
Assembly Preview and Assembly Detail deliveries; install it as the
[installation guide](docs/en/installation.md#opening-encrypted-commercial-deliveries) describes.

## Design, run, read

```bash
os-optics project example --kind beam_expander > project.json
os-optics project check project.json
os-optics project run project.json --out-dir run
os-optics results targets run
os-optics view run --no-browser --snapshot shots
```

Edit with `os-optics project update project.json --ops ops.json -o revised.json`: all
operations and the check pass, or nothing is written. `results freshness RUN --project P`
says whether a saved run matches an edited Project. `results describe` and `export` read
the scientific data without rerunning. Further analyses: `results imaging|ghosts|field RUN
--monitor ID`, `results focal-field --request FILE [RUN --monitor ID]`, `project cavity
PROJECT` and `results configurations RUN`.
`results geometric-psf RUN --help` exports float64 geometric ray positions and pixel weights with an energy ledger.
`project run` reports progress on stderr; Ctrl-C stops it (exit 130, `run_stopped.json`; other files are kept).
Details: [results](docs/en/results.md).

## Plan the assembly, buy the parts

The engine plans the mounting locally;
you buy the parts as a BOM. No token and no network are needed until the quote:

```bash
os-optics assembly plan derive project.json --out plan
os-optics assembly plan show plan --items
os-optics assembly plan edit plan --ops ops.json --op-id ID --expect-base DIGEST
os-optics assembly plan check plan
os-optics view plan --no-browser --snapshot shots
os-optics assembly plan draw plan --out drawing
os-optics assembly plan bom plan --purchase --out bom.json
os-optics order quote bom.json
```

Catalog lookups check for updates on first use and when due. To force a refresh, run
`os-optics catalog sync` and inspect `mechanical.outcome` and `mechanical.schema_version`.
For schema `1.3`, derive uses the catalog's embedded geometry automatically. Only `solid`
parts qualify for ordinary static support selection. Record the returned `collision_sha256`
and keep that mechanical version for rechecks. If the task requires collision checking, verify
that the plan has a pin before reporting the result. With earlier schemas, use a matching
`--mechanical FILE` and `--collision FILE --collision-sha256 VERIFIED_SHA256` from independent
review when available.

Check the overall status after every edit. A passing preview alone can miss a clearance conflict
in a detailed support. Use `--require-check` on edits to refuse new errors or unknown results.
See [static collision checks](docs/en/assembly-plan.md#static-collision-checks) for scope and recovery.

Browse `os-optics catalog mechanical list` and inspect a part with
`os-optics catalog mechanical show SKU`. An `assembly` entry offers optional preview paths. Discover
their conditions with `os-optics assembly plan compose list --sku SKU`. The ordinary support solver
uses the mechanical release alone. An empty mount says nothing about the fit of a given optic.

Start with the required functions and locks for each instance. Leave room for multi-hole supports
and sensitive adjustments before committing flexible forks. `--max-board-size-mm` sets a limit only.
Use `catalog mechanical list --optic-diameter MM` for round mounts, including nominal jaw ranges.
Verify contact and the assembly route separately. Use `assembly plan alternatives PLAN --instance ID`
with `--mount SKU` or `--fixations` to compare checked base edits. Inspect actual range axes and modes.
A slot can allow coarse travel without fine adjustment. A fixed support cannot deliver tip and tilt.

Before reporting an unsupported catalog optic, check `support_search.instances` in the plan summary.
Run `os-optics assembly plan compose list --plan PLAN --instance ID` for each unmounted target.
For a reviewed curved lens or front mirror, keep the returned `project_seat` flag.
Inspect `part_settings`, `fit` and any `refinements`. An empty housing or flat sample alone gives
no evidence of a loaded fit. Keep conditional thread entry and opposed ring assumptions explicit.
Inspect `recipes` and `rejected`. Each returned `choice` uses the existing instance. Review `requires`
with the user before putting allowed actions in `choice.approve`. Solve with the same `--plan PLAN`,
then reopen the snapshot and check the parent link, occupied holes, substitutions and risks.
Report `screening.refinements` separately. A close envelope contact still needs verification.
Inspect `diagnosis.base_supports` for neighbours that could move within the user's constraints.
For competing groups, an explicit `order_budget` permits bounded retries in a different order.
Include materially different fixtures and stage orientations among the authorized choices. Inspect
`choice_index`, the blocking item and `search.stop_reason` before changing a limit. An attempt cap
can leave choices open. An order cap can leave other group orders open even when `untested` is zero.
With permission to try a custom centering sleeve on an undersized bare plate, check
`compose list --plan PLAN --instance ID --geometry-only`. Review the aperture, radial engagement
and `requires`. Report the sleeve separately and keep coupling, retention and travel unverified.
After changing the base, refresh the choices, digest and all shared checks before comparing designs.
Keep the original plan and the trial result separate. If a bare optic is orderable without mounting,
an explicit `--geometry-only` search can check local fit. It cannot change availability or supply.

For a lens seat or disc, authorize a post change with `RESELECT_POST` separately from a holder
change with `RESELECT_SUPPORT`. A rejected candidate at one frame may work at another. When the
user allows a rigid move, use `assembly plan compose optimize --plan PLAN --request search.json --out NEW`.
Build the request from the pinned composition and allowed absolute frames. Protect required base holes
with `keep_fixations`. Reopen `NEW/composition.json` against `NEW/plan`. Check `truncated`, each group’s
scope, remaining detector offsets and aperture warnings. For split beams bind the full run with
`derive --run` or `run-optics` and use `check_openings`. Read `screening.chief_axes` and the scope
of each opening. Both traced and nominal checks cover the axis only. Preserve the optical poses.
Report assumed housing, sensor attachment and physical verification separately.

Carry the purpose of each terminal observation into assembly. For visual inspection consider a screen,
for recorded images a camera, and for power measurements a detector. Use
`os-optics assembly plan compose list --plan PLAN --observation ID` for a free absorbing plane.
Read the [receiver instructions](docs/en/assembly-plan.md#receivers-on-terminal-observations).
Set `check_receivers` and account for every intended endpoint in `screening.receivers`.
An adapter alone reserves space. A monitor along a continuing beam should remain transparent.

To [share board holes and space](docs/en/assembly-plan.md#compose-a-shared-board), use the synchronized
choices with `--plan PLAN` and the listed `bindings.base_digest`. Keep user constraints locked,
authorize only explicit substitutions and use `require_board` to require a board path. Read the scope
of each group and the shared screening report. Preserve the original plan and every accepted revision.
For `ASSUMED_REFERENCE`, show the missing evidence and assumptions before selection. Approve
`REFERENCE_ASSEMBLY` only if the user permits a hypothetical attachment, along with each permitted action.
Exclude these choices from confirmed-fit requests. Report measurements, assumptions and derived values
separately, including the effect on the proposed position.

For a [reviewed component trial](docs/en/assembly-plan.md#reviewed-component-trials), use
`os-optics assembly plan component list` with the synchronized catalogs when the service offers cases.
Choose a SKU and read `component show SKU` before selecting a case. Keep user-locked parts, verify any
replacement hardware is allowed and check the effective dimensions in the result. If the case conflicts,
report the reason or select a permitted alternative. `component solve SKU --case ID --out trial.json`
and `component reopen trial.json` return a preview with a design BOM only. Exit 0 means the trial ran.
The snapshot remains `INCOMPLETE`. Never submit it for a quote or claim full-system clearance.

For `scope=INTERFACE_ONLY`, use the [interface case](docs/en/assembly-plan.md#single-interface-calculations).
Bind a Project only for a matching `project_target`. Report the local measurements in `result.fit` with the case assumptions and
exclusions. A hole pattern match leaves the payload side open. A trial disc does not define a range.
For a conditional pose, add `--place` to `component solve`. Read `result.placement.frame`, `bodies`
and `warnings` in the `LOCAL_PLACEMENT` result. Only use `--thickness-mm` when `component show`
reports `local_placement.thickness_override`. Check the effective `case.request` against the user's
dimensions and preserve the reference hardware. Report unverified contacts explicitly.
With `MODEL_VERSION_CONFLICT`, report the selected reference and limit the result to the virtual
test block. Keep the quarantined model out of automatic support selection.

For `ring_stack`, report the assumed pair and `required_span_mm`. Adapter depth, seating and thread
engagement remain separate checks. For `screen_spot`, use a +X incident endpoint on the front face
with `--place --endpoint-mm X Y Z --beam-mm DIAMETER --spot-yz-mm Y Z`. These dimensions describe a
circular footprint relative to the screen center. A projected shadow is a risk indication. Report
the panel pose without inferring any post, holder or board attachment.

A plan with findings is still written. Read `status.state` (`READY`,
`READY_WITH_WARNINGS`, `INCOMPLETE`, `HAS_ERRORS`; exit 0, 0, 2, 1) and each finding's
items, interface and basis before editing. Edits are atomic. `--op-id` replays safely.
`--expect-base` refuses an edit when the head changed. Moving an optic marks the
bound run `STALE`; `assembly plan run-optics` binds a new one. `order quote` exits 1
for `CHANGES_REQUIRED`: show the changed lines to the person, then confirm with
`--confirm bom.review.json`. Without a token it sends nothing and prints the sign-in
pages and the same command to resume. OpenSci checks supply only, never fit; it does
not assemble. `resolve` and hosted previews and drawings are retired (exit 67,
recovery `USE_LOCAL_PLAN`). Branch on these codes: `PLACEMENT_BELOW_BOARD` (error),
`PLACEMENT_OUTSIDE_BOARD`, `PLACEMENT_ABOVE_HEIGHT_RANGE` (warnings): a design item's
declared body (below) or origin against the board; act on `details.changes` (`PROJECT_POSE`,
`BEAM_HEIGHT`, `BOARD`, `CUSTOMER_TABLE`), which lists only what can clear the finding. `OPTICAL_AXIS_VERTICAL` (info,
in `show --json`): parts whose optical axis stands vertical; its details give the `PROJECT_POSE` turn and move,
and `left_behind` what the turn does not move (remove the listed system apertures from the turned Project). `CONFIGURATION_NOT_SELECTED`: a Project with configurations
is planned on its base geometry; plan one configuration from
`RUN_DIR/configurations/ID/project.json` with `--run RUN_DIR/configurations/ID` (run the
derive's `next_argv` without a shell, or `next_commands[shell]`; replace only `RUN_DIR` /
`NEW_PLAN_DIR_<id>`, in a text by a name without spaces or quotes). `RUN_HAS_CONFIGURATIONS`: a whole configurations run given as
`--run`; its `error.details.next_argv` lists the per-configuration commands, with the refused command's settings, `--plan-id` and `--tolerance`. A command that `next_note` names in prose is written so both shells read it back unchanged.
After reopening a base plan, `show` and `check` summaries give direct `derive --configuration ID`
commands in `next_argv`. Use the bound Project and a fresh output directory for each configuration.
Read all plan refusal commands under `error.details`. In the JSON API, `configuration_prefixes` there lists
the completed configurations' file prefixes. Drawing command templates use `PLAN` for a matching local plan.
For `DRAWING_NOTHING_TO_DIMENSION`, read `error.details.reason` and
[`error.details.remedy`](docs/en/assembly-plan.md) (`null` when no change is suggested).
`details.mountable` names the optics a re-derive with the same mechanical catalog would mount.
Follow `error.details.next_argv` for the current plan. It can offer a guarded edit (`--expect-base`), then
the draw. `BASE_CHANGED` means draw again. Plan outputs give `next_commands` as `{shell: [text, ...]}`, one text per
command; `order quote` gives `{shell: text}` for its one command. Details:
[assembly plans](docs/en/assembly-plan.md), [hardware](docs/en/hardware.md).

### Inspect mechanical appearance

Use `os-optics view --part SKU` for the reference pose of one synchronized part.
For an actual placement use `os-optics view PLAN` or add `--composition SNAPSHOT`
to replay a saved composition. Omit PLAN for a standalone composition. Select **Realistic** for
component finishes and **Save PNG** for the current view. Check the reported sources and fallbacks.
The Viewer downloads missing authorized GLBs on demand. Set `OPENSCI_CATALOG_CHECK_INTERVAL=0`
for offline use. Use `--fetch-display` to revalidate immediately. Parts added
by the assembly catalog use simplified geometry until the display index matches that exact document.
Parametric models and estimated finishes are for preview only. Use the assembly checks for fit.
A service refusal leaves verified local customer models usable. An old index cannot authorize
new downloads after a refusal. Offline HTML requires separate export rights.

## Tools, cases and skills

```bash
python -m pip install os-optics-kit
os-optics-kit skills list
os-optics-kit skills install --dest DIR
os-optics-kit cases list
```

The kit ships one agent skill, `optical-design`: `skills install --dest DIR` writes
`DIR/optical-design/`, whose `SKILL.md` routes to a reference per tool (such as edit,
sweep, compare, tolerance, candidates and modulator) and to worked workflows; `skills list` prints its index as compact JSON. Source:
[JunLin615/os-optics-kit](https://github.com/JunLin615/os-optics-kit).

## Starting prescriptions and spatial light modulators

- A starting lens: [os-optics-lens](https://github.com/JunLin615/os-optics-lens) searches
  native Projects offline (`python -m pip install os-optics-lens`, `os-optics-lens help
  quickstart`); `os-optics-lens project ID --out P.json` writes one, then
  `os-optics project check P.json`.
- An SLM or DMD (os-optics 0.15.0 or newer): native `modulator.lcos_phase` /
  `modulator.dmd_tilt` (`os-optics native describe CLASS`) or a `MODULATOR` catalog product,
  `os-optics results modulator RUN --device ID`, and `os-optics-kit modulator` for templates,
  patterns, placement and analysis. A DMD (micromirrors) never needs os-optics-lc.
- An LCOS whose phase response must come from liquid-crystal cell physics:
  [os-optics-lc](https://github.com/JunLin615/os-optics-lc) (optional:
  `python -m pip install os-optics-lc`) writes a
  `MODULATOR` model or its `TABLE` phase responses (`data_kind` `INDEPENDENTLY_COMPUTED`)
  for `os-optics-kit modulator place --model` or `pattern --response`. A known response is
  stated in the model directly.

## Interpret before deciding

Read computation completion, quantity validity, optional target assessment and
freshness separately. Target assessments are `MET`, `UNMET`, `INDETERMINATE` or
`NOT_APPLICABLE`. Retain bounds and scope diagnostics: a bounded quantity is an
interval, and an unrelated unavailable quantity does not invalidate every result.
No configured target means no requirement was assessed.

On a small detector, behind a pinhole or after clipping by several similar apertures,
a Gaussian power interval can miss the actual power. Before relying on a close target
or window rating, [check the spot against the opening](docs/en/results.md#power-on-a-small-detector-or-behind-a-stop)
and verify with an independent field calculation starting before the first cut.
Report the uncertainty if this check is unavailable, even when the target reads `MET`.

`project run`, `workspace run` and `validate` exit by `--status-contract`, named as
`exit_contract` in the run summary. Default `requirements`: 0 completed with every declared
target `MET` (or none declared), 1 a target `UNMET`, 2 `INDETERMINATE` or `NOT_APPLICABLE`,
3 the calculation did not complete (`PARTIAL`, including `RETURN_ANALYSIS_BUDGET`, or
`FAILED`). `aggregate` (or `OS_OPTICS_STATUS_CONTRACT=aggregate`) exits by the run status:
`PASS`/`WARNING`/`NOT_APPLICABLE` 0, `FAIL` 1, `UNKNOWN` 2, `OUT_OF_MODEL_SCOPE` 3.
`execution`: 0 completed, 1 partial or failed. A request refused as `OUT_OF_MODEL_SCOPE` exits
3 (1 under `execution`); `validate` exits 1 for invalid input. Every command: 64 usage error or a file in `--out-dir` the run did not write, 65 input that cannot
be simulated, 66 `project verify` found an inconsistent directory. `results targets` exits 0
whenever it answers, including an unmet target.

Saved results retain their identities after edits. Freshness reasons identify
physical, target or computation-budget changes. Inspect older results as historical
evidence and rerun when the task needs the edited design. A run made by 0.19.0 or earlier reads
`HISTORICAL` under 0.20.0 (reason `ENGINE_CHANGED`) although its Project is unchanged; run it again. Hash checks establish
artifact consistency; analytical or experimental checks establish other claims.
Purchasing eligibility is reported by the commercial operation separately.

## Inputs, limits and recovery

Establish wavelength (nm), power (W), Gaussian 1/e² intensity **radius** and position
(mm), object IDs, poses and the customer's actual target bounds. Coordinates are
right-handed; quaternions are `[w, x, y, z]`. Discover local axes before translating
or rotating. Example geometry is a starting point to adapt.

The Project's computation budget (`set_compute_budget`) limits paths and trace steps.
Inspect limited or partial results before increasing a limit.

Invalid edits are refused atomically. Repeating absolute operations changes nothing;
use `--expect-hash` so a changed Project is refused with its current hash. After an
interrupted response, inspect the saved Project and its hash before retrying a
relative `transform`. Report the command, versions, units, selected assessments,
freshness and artifact paths.

## Review an assembly order

After `assembly plan check`, use a current optical run and a passing layout. A reviewed local evidence file must provide the matching plan ID, revision, content and BOM digests, millimetre envelopes, dependencies, motion offsets and a complete mapping of geometry to BOM units. Supply an independently reviewed scene to include a standalone Viewer. A digest detects changed inputs, it does not certify their geometry.

```bash
os-optics assembly plan sequence PLAN --evidence envelopes.json --request request.json --scene scene.json --out trial
```

Pin the plan digest and evidence SHA-256 in an `opensci.sequence_request/1` request. Use `entry` set to `AUTO` or a supplied route, an ordered `installed_prefix` of completed step names, a `measurements` object and an explicit boolean `allow_reorder`. Leave reordering disabled unless authorized. Use a fresh output directory. Read the decision before using the steps. Exit 0 provides a conditional preview. Exit 2 records a blocked decision without steps or a Viewer. Exit 65 refuses stale or invalid inputs. Recompute evidence after a geometry change. The output never certifies physical fit or authorizes purchase.

For a customer light source represented only by a design point, explicitly list its item ID in the evidence array `source_anchors`. Only unpurchased CUSTOMER_LIGHT_SOURCE items qualify. They remain in the BOM. Read `unmodelled_sources` for the housings and installation paths excluded from screening. A source with a body must use its geometry instead.
