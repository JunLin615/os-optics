# Local assembly plans

[User guide](README.md) · English · [简体中文](../zh-CN/assembly-plan.md)

A local assembly plan says how your Project is built on a breadboard: which mount holds each optic, on which post, in which post holder, fixed on which board hole, who supplies each part and what you buy. `os-optics assembly plan` derives, edits, checks and draws it on your computer. These plan commands run offline without an OpenSci Account token. Its inputs are the Project, the [public optical catalog](catalog.md) and the [public mechanical catalog](mechanical-catalog.md).

The plan is checked whenever it changes. Every revision is kept, so you can reopen any of them, compare them and go back to one. When it is ready, the purchase BOM it writes is the file `os-optics order quote` sends ([Continue to hardware](hardware.md)).

With a separate fork, the holder and clamp both rest on the board. The clamp (`clp-1`) turns around the tube and owns the fixing hole. Use its ID for `set_fixation`. With an integrated base, use the holder ID (`hld-1`). Both designs can share a board. The design BOM records the included screw (for example M6) on the clamp line. The purchase BOM counts the clamp once. `READY` indicates a checked layout. A quote still needs a confirmed price.

For a rotation mount with an estimated axial stop, the solver and manual checks accept only bare, round, parallel-faced plates. These include waveplates, windows, filters, linear polarizers and plate beamsplitters with suitable dimensions. The plan checks that the rear face rests on the stop and reports `ROTATION_SEAT_PREVIEW_ASSUMPTION`. Confirm retainer travel, thread engagement and locking before assembly.

Some mounts list compatible post SKUs under `compatible_post_skus` in `os-optics catalog mechanical list`. Choose a listed post from that release even if another post has the same thread. The solver and checks also apply this list to pinned posts and manual replacements. Check usable thread depth separately before assembly.

## Derive a plan

```bash
os-optics catalog mechanical list       # or: os-optics catalog import FILE (optical and mechanical releases)
os-optics project example --kind focus > project.json
os-optics assembly plan derive project.json --out plan
```

`derive` places each catalog optic in a mount, post and holder at its design height and turns the integrated base or separate clamp towards the nearest free hole of the smallest breadboard that holds the layout. Your own components keep their design positions. The planner reserves space for known optical envelopes. When no hardware fits, the plan is still written and the findings explain why.

If the origin of a mounted optic or a part you supply falls beside the board, `derive` tries the same supports again with every non-source origin included in the footprint. It can use different fixing holes or a larger allowed board. A light source may stay beside the board. If the retry cannot fit the parts within your constraints and the search budget, you keep the original layout and a `PLACEMENT_OUTSIDE_BOARD` warning for each customer-supplied optic still outside.

Options: `--max-board-size-mm X Y` limits the board, `--beam-height-mm H` sets the height of the design plane, `--customer-table X Y` places the plan on your own optical table, `--customer-owned INSTANCE_ID` marks an optic you already have, `--run RUN_DIR` binds an optics run, and `--from PLAN` derives again from an earlier plan, keeping its item ids, supply, purchase choices and pinned hardware. It also keeps the settings the base plan recorded (customer table, beam height, board-size limit, time limit and customer-owned optics) and says on standard error which it kept: a flag changes one of them, and `--no-inherit` derives with only the flags you give. `--mechanical FILE` (repeatable) or `OS_OPTICS_MECHANICAL_CATALOG` uses mechanical documents you name, including your own `USER-MECH-*` hardware. With `--from`, they replace the base plan's documents of their publisher only: naming only USER documents keeps the OPENSCI release the plan binds.

For a 600 × 450 mm optical table with 1/4-20 holes on a one-inch grid, you can specify the actual thickness in mm.

```bash
os-optics assembly plan derive project.json --out plan --customer-table 600 450 --table-pitch-mm 25.4 --table-edge-offset-mm 12.7 --table-thread 1/4-20 --table-thickness-mm 31.75
```

Use the same `customer_table` object in `derive_plan(..., options=...)` or in a `set_board` edit.

A table side may be up to 32000 mm; a larger one is refused (`PROJECT_REJECTED`, or `OP_MALFORMED` in an edit, exit 65). The preview marks every hole of a table with at most 1024 holes. On a larger table it marks the holes around the plan's parts, and the package's hole grid still describes the whole table.

```json
{"op":"set_board","customer_table":{"size_x_mm":600,"size_y_mm":450,"pitch_mm":25.4,"edge_offset_mm":12.7,"thread":"1/4-20","thickness_mm":31.75}}
```

The mounting surface stays at lab z = 0. The checked table and the preview slab extend down by `thickness_mm`. It defaults to 12.7 mm, including in older plans. Enter a positive thickness up to 31,999.95 mm so the preview can represent the grid markers accurately. The plan and recovery commands keep the thread spelling you entered. The hole grid uses `1-4-20` and the holder-to-board interface uses `1-4-20-GRID25.4`. The older input `1-4-20` works too. An M6 fastener still gives an `INTERFACE_MISMATCH` finding with rule `BOARD_THREAD`.

Threads accept ASCII letters and digits, periods, hyphens and slashes. The interface designation including the grid pitch must fit in 40 characters. An invalid thread gives `PROJECT_REJECTED` on derive or `PLAN_OP_INVALID` on edit, with no revision written.

An older plan without support chains can have a longer thread that fits the grid alone. You can still open, check and preview those revisions and replay a recorded edit. Choose a shorter valid thread with `set_board` before adding a chain or deriving again.

If there is no optic for OpenSci to mount, choose a `--beam-height-mm` within the mechanical catalog’s range, including either endpoint. Outside that range, `derive` reports `PROJECT_REJECTED` with the allowed heights and writes no revision.

The plan puts the Project's design +Z axis along lab height. Design z = 0 lies `--beam-height-mm` above the board top. With no optic for OpenSci to mount, `derive` preserves all relative positions and centres the board on the XY span of the non-source origins. If every part is a light source, it uses all origins. It chooses the smallest board allowed by `--max-board-size-mm` that fits this span with both edge margins. If none fits, it uses the smallest allowed board and reports any non-source origins outside it.

If the size limit excludes every available board, this path considers all available boards again. Check the selected size before purchase. For an anchor-only plan, `set_board` with `recentre: true` uses the same non-source origins, or all origins when there are only light sources. A failed mounting attempt with no hardware placed uses the same origins for its candidate board and still reports the mounting error.

Parts you place yourself are checked against the board:

- `PLACEMENT_BELOW_BOARD` (error): the part's body reaches below the board top. The body is the design geometry of a catalog product, or the geometry your Project declares for the part (`optical_models`). A part beside the board may reach down as far as the board's underside. `details.below_by_mm` is measured from the lowest point of the body and `details.body_z_mm` gives its height range. A part without a known geometry is judged by its origin (`details.judged_by` says `BODY` or `ORIGIN`).
- `PLACEMENT_OUTSIDE_BOARD` (warning): the part's origin lies beside the board. Light sources may stand there.
- `PLACEMENT_ABOVE_HEIGHT_RANGE` (warning): the part's origin lies above the highest beam height the breadboard hardware reaches.
- `OPTICAL_AXIS_VERTICAL` (information; the status does not change): the optical axis (local +Z) of the parts in `details.items` stands vertical, within the mechanical policy's horizontal tolerance, as in a prescription imported along +Z. `details.items` lists the first 16 of them, with `optical_axis_lab`, and `details.items_total` counts them. Such a part is still checked where it stands, so an upright lens stack within the height range is `READY`. `details.turn_axis`, `details.turn_angle_deg`, `details.turn_pivot_mm` and `details.translation_mm` are the numbers of the `PROJECT_POSE` recipe below for your Project. Use them when the whole design is built along that axis. `details.left_behind` lists what that turn does not move: `system_aperture_addresses`, every system aperture the Project declares (`system_aperture`, `configurations/<id>/system_aperture`), and `configuration_ids`, the configurations that state poses of their own; each list holds the first 8, and `system_apertures_total` and `configurations_total` count them. The summary leaves information findings out: read them with `os-optics assembly plan show plan --json`.

`details.changes` names what can clear each finding:

- `PROJECT_POSE`: turn or move the design in the Project, then derive again. For a design built along +Z, such as an imported prescription, turn it a quarter turn so its optical axis is horizontal. Then move it down so the axis lies at design z = 0, which the plan puts `--beam-height-mm` above the board. `OPTICAL_AXIS_VERTICAL` gives the numbers for your Project. Run `os-optics project update project.json --ops turn.json -o project.json` with `turn.json` `[{"op": "transform", "selector": {"ids": ["SRC1", "SRC2", "M1", "M2", "image"]}, "rotation": {"axis": [1, 0, 0], "angle_deg": 90}, "pivot": {"point_mm": [XC, YC, H]}}, {"op": "transform", "selector": {"ids": ["SRC1", "SRC2", "M1", "M2", "image"]}, "translation_mm": [0, 0, -H]}]`, then `os-optics assembly plan derive project.json --from plan`. List every component and every observation plane that is not attached to a component (here the image plane `image`), so that they keep their places relative to each other. The turn moves nothing else. A system aperture always puts the entrance pupil perpendicular to design Z, so no turn can carry it: when `details.left_behind.system_aperture_addresses` is not empty, add `{"op": "set_value", "address": ADDRESS, "value": null}` for each of these addresses to the same `turn.json`, and keep the upright Project for `os-optics project pupil`, the cold stop, prescription export and the thermal sweep. If you keep a system aperture in the turned Project, `os-optics project check` warns `SYSTEM_APERTURE_AXIS_MISMATCH` and those analyses refuse or do not describe it. The poses that the configurations in `details.left_behind.configuration_ids` state stay where they are too: turn them by the same motion (`set_value` at `configurations/<id>/component_poses/<instance_id>/nominal_pose`), or plan the upright Project. Turn about the horizontal axis the components are spread along (`details.turn_axis`: `[1, 0, 0]` for a telescope whose sources stand off along X), so that spread stays horizontal. The pivot `[XC, YC, H]` is the mean of the component origins (`details.turn_pivot_mm`). The move `[0, 0, -H]` (`details.translation_mm`) then puts their mean height at design z = 0. A part whose body reaches further below the axis than the beam height still reaches below the board top;
- `BEAM_HEIGHT` (listed only when it alone can clear the finding without causing the opposite one): `os-optics assembly plan derive project.json --from plan --beam-height-mm H`;
- `BOARD` (listed only when a catalog board, recentred, holds the plan's hardware and the origins of the parts you place, light sources aside, with the edge margin; the board may be larger than `--max-board-size-mm`): `os-optics assembly plan edit plan --op '{"op": "set_board", "opensci_sku": "SKU", "recentre": true}'`;
- `CUSTOMER_TABLE` (listed only when a table of at most 32000 mm a side holds them; `details.customer_table_min_size_mm` is a size that does, with room to put mounting hardware on the table's holes): `os-optics assembly plan derive project.json --from plan --customer-table X Y`.

A part whose origin is on the board may overhang its edge. The check compares declared geometry with the board, not CAD models: it knows nothing of the holders you use for your own parts, and a round body close to the board edge can be reported although it just clears it. Nothing is turned for you. A plan with an error is still written, so you can change it and derive again with `--from`.

The command prints a summary: the plan id, the revision, its `content_digest`, the status and the findings that need attention, and the next commands to run.

### A Project with configurations

A Project that declares configurations (a zoom, for example) is planned on its base geometry: the component poses of the Project itself. The plan says so with the warning `CONFIGURATION_NOT_SELECTED`, whose `details.geometry_matches` lists the configurations whose component poses equal the base, and `run-optics` refuses such a plan (exit 65, `CONFIGURATION_NOT_SELECTED`), because the run of each configuration is the run of another geometry. To plan one configuration, run every configuration once and derive one plan per configuration from that configuration's Project and run; `derive` and the refusal print these commands:

```bash
os-optics project run plan/projects/HASH.json --out-dir RUN_DIR
os-optics assembly plan derive RUN_DIR/configurations/config-1/project.json --run RUN_DIR/configurations/config-1 --from plan --out NEW_PLAN_DIR_config-1
```

A plan made with `--from` keeps the base plan's `plan_id` and item ids; its content digest differs. A run of a Project's configurations holds each configuration's run in `RUN_DIR/configurations/<id>`, beside the `project.json` it ran: give that directory as `--run`. The whole run directory is refused as a plan's run (`RUN_HAS_CONFIGURATIONS`, exit 65), and its `error.details.next` names each configuration's directory, repeating the refused command's settings, `--plan-id`, `--tolerance`, `--catalog` and `--mechanical`.

You can also plan one configuration directly: `derive project.json --configuration config-1` plans that configuration's geometry (its component poses, as `project run --configuration config-1` runs it), and `--run` may then be the whole `RUN_DIR`, whose `configurations/config-1` run is bound, or that configuration's own run. An id the Project does not declare, or `--configuration` for a Project without configurations, is refused (`CONFIGURATION_UNKNOWN`, exit 65); a `RUN_DIR` that holds no completed run of that configuration is refused with `RUN_HAS_CONFIGURATIONS`.

```bash
os-optics assembly plan derive project.json --configuration config-1 --run RUN_DIR --from plan --out plan-config-1
```

A plan of one configuration records it in each revision (`bindings.project.configuration_id`), and so does a plan derived from `RUN_DIR/configurations/<id>/project.json` with `--run RUN_DIR/configurations/<id>`, the printed commands above. A derive `--from` a plan that binds the same Project keeps its configuration, as do edits and `run-optics`. The summaries of `derive`, `show`, `check` and `edit`, the `plan` of `check --json`, each `history` line, the design BOM's `plan` and the purchase BOM report's `source` state it as `configuration_id`; the purchase BOM itself, the request body `order quote` sends, does not. Plans of a Project of its own, plans of the base geometry and plans written before this field carry no `configuration_id` and reopen unchanged, with the same digests.

Read plan refusal commands under `error.details`, including `error.details.next_argv` for `draw` when there is nothing to dimension. The JSON API returns the same command templates with `PLAN` standing for a local plan directory whose head matches the supplied revision. Pass the same optical and mechanical catalog files. On `RUN_HAS_CONFIGURATIONS`, the JSON API provides `error.details.configuration_prefixes`, for example `configurations/config-1/`. Strip that prefix from the matching file keys to use that configuration's files.

When `CONFIGURATION_NOT_SELECTED` appears after reopening a plan, the `show` and `check` summaries give `next_argv` commands for `derive --configuration ID`. Each uses the saved Project and a new output directory. The head uses `--from PLAN` to keep its settings. Earlier revisions omit it because it would otherwise use the current head. `show --json` still returns the stored revision itself.

The printed commands come in three forms: `next` (texts for your default shell), `next_argv` (argument lists, for an Agent that runs them without a shell) and `next_commands` (one list of texts per shell, `posix` and, on Windows, `powershell`; `next_shells` says which shells the `next` texts are for). Replace only `RUN_DIR`, `NEW_PLAN_DIR_<id>`, `NEW_PLAN_DIR` and `DRAWING_DIR` by a directory of your own. In a text from `next` or `next_commands`, use a name or relative path without spaces or quotes, such as `run1` or `runs/zoom`: a placeholder can be the start of a longer argument (`RUN_DIR/configurations/config-1`), and a quoted path there does not stay one argument in Windows PowerShell. For a directory whose path has spaces, replace the placeholder inside the arguments of `next_argv` and run that list without a shell; `preview.zip` and `BOM.json` are written in the current directory. The commands name the `--catalog` and `--mechanical` files you gave and repeat the settings the plan records: the customer table (size, pitch, edge offset, thread and any specified thickness), the beam height, the board-size limit, the time limit and the optics that are still yours (`--customer-owned`; one you later set to OpenSci supply is not repeated). If a recorded setting is invalid, `next_note` identifies it and the commands that need it are omitted. `os-optics view PLAN --catalog FILE` reads the same optical catalog file for that view only, without importing it or changing the active release on this device, so the printed `view` carries the `--catalog` you gave. The PowerShell text of an argument that holds `"` (a JSON `--op`) picks its quoting by the PowerShell edition and `$PSNativeCommandArgumentPassing`, so it runs in Windows PowerShell 5.1 and in PowerShell 7; it also covers an argument that ends with `\` and has a space. When no PowerShell text exists (such an argument holds a line break), every text is for `posix` only and `next_note` says so.

### Static collision checks

When sync activates an OpenSci mechanical catalog with schema `1.3`, the solver uses the collision geometry in that catalog automatically.

```bash
os-optics assembly plan derive project.json --out plan
os-optics assembly plan check plan --json
```

The plan records the exact mechanical file's SHA-256 as `collision_sha256`. Keep that catalog in the local store to reopen the plan offline. If it is missing, [restore the bound version](mechanical-catalog.md). The Engine rejects separate collision flags for a `1.3` catalog and refuses to downgrade an existing collision-bound `1.3` plan to nominal shapes.

The solver checks candidate supports against other chains, the board edge and nominal beam segments.
It can try other fixing holes before committing. Only profiles marked `solid` are eligible. The board
supplies its working area and hole grid. Static screening profiles, unverified profiles and moving stages
are outside this mode. A derived frame remains a preview assumption. Direct mates still use the support
interface checks. Results describe the supplied simplified shapes at the chosen poses. Verify physical
tolerances, motion, fastening and access separately.

#### Earlier mechanical catalogs

For ordinary static supports, give the file and its trusted SHA-256 together. Obtain the hash from
the independent catalog review. Computing a new hash from an unreviewed file defeats this check.

```bash
os-optics assembly plan derive project.json --out plan --mechanical mechanical.json --collision collision.json --collision-sha256 "$VERIFIED_SHA256"
os-optics assembly plan check plan --mechanical mechanical.json --json
```

The file must match one mechanical document. The summary and revision record `collision_sha256`.
Reopen, edit, check and derive with `--from` reuse the saved geometry. To replace it during derivation,
supply a new verified pair. Missing or changed evidence blocks replay. A fresh derivation with a `1.0`–`1.2` catalog and neither
argument keeps the built-in nominal shapes. Read the overall plan state and findings, including
`SUPPORTS_COLLIDE`, even when the separate preview layout check passes.

## The plan directory

| Entry | Content |
| --- | --- |
| `revisions/r0001.json` ... | every revision, never changed once written |
| `plan.json` | a copy of the newest revision (the head) |
| `projects/<hash>.json` | every Project a revision is bound to |
| `mechanical/<sha256>.json` | copies of your own mechanical documents, so the plan reopens offline |
| `collision/<sha256>.json` | copies of separately supplied collision files for older catalogs only |
| `runs/<hash>.json` | the Local Validation record of each bound optics run |
| `history.jsonl` | the journal: one line per derive, edit or rebind, with its op id |

`os-optics assembly plan show PLAN` checks the whole directory first. `--items` lists every item with its supply, purchase, chain, board hole and adjustment ranges. `--revision N` shows an earlier revision and `--json` prints the revision document. `history PLAN` prints the journal.

An interrupted write can leave `plan.json` missing or behind the journal. If only this copy differs, opening the plan
checks it again under the write lock and restores the copy. The command reports the restored revision on stderr.
If a process stopped abruptly and left `plan.lock`, wait for any command using the plan to finish.
Only remove the leftover lock once you have confirmed that no process is using the plan. Then run
`os-optics assembly plan show PLAN` again.
If the copy cannot be written, exit 66 includes recovery instructions. Once all writers have stopped, copy the
revision named by the last journal entry (for example `revisions/r0002.json`) to `plan.json`. If the journal,
revisions or bound Projects fail verification, the command exits 66 without attempting this repair.

Every item has a stable id (`opt-1`, `mnt-1`, `pst-1`, `hld-1`, `clp-1`, `brd-1`, `cmp-1`, `env-1`). An id is never reused: an edit that replaces a part keeps its id, and a removed part's id is retired.

## Check a plan

Each revision records the check made when it was written. `os-optics assembly plan check PLAN` checks it again with this Engine and the catalogs you have now. It leaves revisions unchanged. Use `--out FILE` to save the result. The check covers:

- Each chain must fit the optic's shape, size, thickness and clear aperture. The check uses the same beam angle and offset as selection. A clipped footprint gives `BEAM_CLIPPED_AT_INCIDENCE`. Clearance that relies on an assumed aperture gives `OBLIQUE_CLEARANCE_UNVERIFIED`. For a transmitted beam this includes an unrecorded opening or one marked `PREVIEW_ASSUMPTION`, even at normal incidence. The plan stays incomplete until a suitable opening is verified.
- Check the mount thread against the post, its diameter and insertion depth against the holder, the height reached and the fixing screw against the board thread.
- Keep each fixing hole within its fork slot, leave declared envelopes clear and avoid sharing holes. When a `KEEP_HOLE` move stays on the slot centreline but exceeds its travel, the check reports `RANGE_EXCEEDED` with the optic's slot-travel `range_id`. Selecting a hole beyond the slot with `set_fixation` gives `FIXATION_HOLE_INVALID` with reason `BEYOND_SLOT_TRAVEL` on the holder or fork.
- placement: each part you place yourself: its body, or its origin when no geometry is known, below the board top (error); its origin outside the board (warning; a light source may stand beside it) or above the highest beam height the hardware reaches (warning);
- the layout and collision check of the plan's preview package: interference between parts, parts outside the board, the beam axis blocked by hardware;
- supply and catalogs: parts nobody supplies, optics OpenSci supplies without a mount, identities missing from the catalogs in use;
- adjustments: each degree of freedom your Project retains that the hardware does not deliver (`DOF_NOT_DELIVERED`, warning), with `details.reason`: `NO_COMPATIBLE_HARDWARE`, `HARDWARE_DID_NOT_FIT`, `SLOT_NOT_ALONG_AXIS`, or `NOT_COMBINABLE_WITH_OTHER_DOFS` when a compatible mount delivers it but none delivers it together with the optic's other retained degrees of freedom;
- optics: whether the optics run bound to the plan is still current for its Project, whether the plan mounts the base geometry of a Project with configurations, and each of your own parts whose declared optical model (`optical_models`) does not say where the beam leaves it (`DECLARED_OPTIC_BEAM_PATH_UNDEFINED`, unknown, with `details.reason` `FRAME_REQUIRED` or `PORTS_REQUIRED` and the model field to declare in `details.fields`). Derive and check end the nominal beam path where it enters the cylinder enclosing that part, even for a single flat face. Declare the model's `frame`, or a unit's `ports`, and derive again with `--from`.

A finding names its part or the pair of parts it is about, the interface when it is about one, the check that found it, and its basis. Its severity sets the status:

| Status | Meaning | Exit code |
| --- | --- | --- |
| `READY` | no finding but information | 0 |
| `READY_WITH_WARNINGS` | warnings only | 0 |
| `INCOMPLETE` | a check could not be evaluated (`UNKNOWN`), e.g. a missing fact or your own hardware the preview cannot show | 2 |
| `HAS_ERRORS` | at least one error | 1 |

A finding whose part rests on a conservative profile of the mechanical catalog has basis `CONSERVATIVE_PROFILE`: the real part may fit better than the profile says.

## Edit a plan

`os-optics assembly plan edit PLAN --op JSON` (repeatable) or `--ops OPS.json` applies operations as one new revision. Either all of them are applied or none is.

| Operation | What it does |
| --- | --- |
| `move_optic` | moves an optic (`delta_design_mm` or `position_design_mm`, optional `quaternion_wxyz`) in the Project; its chain follows and the holder is fixed again when its slot no longer reaches the hole (`refix` `NEAREST_HOLE`, the default; `KEEP_HOLE` keeps the hole and the check reports `RANGE_EXCEEDED`) |
| `adjust` | moves an optic within one of its declared ranges (`range_id`, `delta`) |
| `set_hardware` | replaces a mount, post, holder or clamp (`opensci_sku`, OS-MECH or USER-MECH) |
| `set_fixation` | moves the integrated base or separate clamp to another fixing hole (`hole: [i, j]`) |
| `set_insertion` | Set an item's or compound member's insertion path, or change the member order. |
| `set_frame` | sets absolute `translation_mm` and `yaw_deg` for the whole design. Refit existing hardware around `occupied` holes and preserve the fixing item IDs in `keep_fixations`. |
| `set_board` | replaces the board (`opensci_sku` or `customer_table`), `recentre` to centre the layout on it |
| `set_supply` | `OPENSCI` or `CUSTOMER_OWNED` for an item |
| `set_purchase` | whether an item is bought, its quantity and its spare units |
| `set_mounting` | `ANCHOR` (you mount the optic) or `CHAIN` (OpenSci hardware) |
| `rederive_chain` | selects an optic's hardware again (`keep` names hardware to keep) |
| `pin` | keeps an item's hardware when the plan is derived again |
| `declare_envelope` / `remove_envelope` | reserves (or frees) space for a part of yours known only by its size: a `BOX` or `CYLINDER` in lab coordinates |
| `rebind_catalogs` | binds the plan to the catalogs in use now |
| `revert_to` | makes an earlier revision's decisions the new head |

```bash
os-optics assembly plan edit plan --op '{"op": "set_hardware", "item_id": "mnt-2", "opensci_sku": "OS-MECH-..."}'
os-optics assembly plan edit plan --op '{"op": "move_optic", "item_id": "opt-2", "delta_design_mm": [-25, 0, 0]}' --write-project moved.json
```

`--require-check` refuses an edit that adds an error or an unknown finding. `--op-id ID` names the edit: sending the same id with the same operations again answers from the journal and writes nothing; the same id with other operations is refused. `--expect-base DIGEST` refuses the edit when the head is no longer the revision you read. A refused edit writes nothing and exits 65.

Findings of the derivation, such as `MOUNT_NOT_FOUND`, stay with their part until an operation changes how it is placed, held or supplied: `set_purchase` and `pin` keep them. `revert_to` restores the findings the target revision recorded, together with its decisions. `rebind_catalogs` checks `MOUNT_NOT_FOUND` and an unsupported orientation again against the catalogs it binds: the finding stays when it still holds and is dropped when a mount of the new catalog holds the optic, which `set_mounting` with `CHAIN` then mounts. To clear such a finding, fit hardware that holds the part or derive the plan again with `--from`.

Moving an optic changes the Project, so the optics results bound to the plan become stale. The edit reports `project_changed` and `run_freshness`, and the status says `optics_results: STALE`. `os-optics assembly plan run-optics PLAN --out RUN_DIR` runs the Project on your computer and binds the new run; the results are then `CURRENT` again. A plan does not hold the pattern files of a modulator (`.npy`): name their directory with `--pattern-dir DIR`.

Read `placement.insertion` in `derive --json` or the stored revision. Follow `assembly_order`. Each `path` ends at the placed pose. Subtract the unit vector `direction_lab` times `travel_mm` from the final position to get the start. Translation and rotation progress together. `rotation_deg` counts signed right-hand degrees about this direction through the moving origin, including full turns.

Default paths are `PREVIEW_ASSUMPTION`. The board stays in place. Other items move down by the board's longer side length, except catalog optics which move along local +Z. The default turn is zero. A `COMPOUND` unit lists `member_steps` after placing the unit. Members enter along unit +Z by the envelope length, deepest first. A member's `pose_in_unit` is relative to the unit. Supply a `member_id` to change its path or a full `member_order` list to change the order. User motions keep their lab directions after edits. Review them after a move. Earlier plans may lack paths. The check does not certify swept clearance, thread fit or barrel access.

This example models two turns over 2 mm along a tilted axis. Use your own measured motion.

```bash
os-optics assembly plan edit plan --op '{"op":"set_insertion","item_id":"mnt-1","path":{"direction_lab":[0.6,0,-0.8],"travel_mm":2,"rotation_deg":720}}'
```

## Preview, view and draw

```bash
os-optics assembly plan preview plan --out preview.zip      # the Assembly Preview Package of the plan
os-optics view plan                                         # the 3D assembly in your browser, coloured by the checks
os-optics view plan --finding f-1a2b3c4d5e6f                # frames the parts of one finding
os-optics assembly plan draw plan --out drawing             # the assembly drawing of your design (SVG and PDF)
```

Use `--finding ID` to frame the affected part or pair. Yellow outlines stay visible through other parts in the browser and in `--snapshot` images. In the browser these outlines remain visible when you turn general outlines off.

Run `os-optics assembly verify-drawing drawing` to check the four drawing files. For local plans it recognizes the adjacent `preview.zip` and `assembly-detail.json` as inputs and skips them without warnings. It does not verify those inputs.

The manifest’s `LOCAL_PLAN` usage terms are advisory. The Viewer uses this declaration to allow `--write-html` for local plan packages. The package hash checks internal consistency. It cannot authenticate who created the package or grant redistribution rights. Display assets have separate export permissions.

The preview package (manifest `3.1`, scene `3.2`) binds the revision and its design BOM. The layout check includes your `USER-MECH-*` hardware. Mates retain the supplied diameter and depth. A declared box keeps its local corners and `USER_DECLARED` basis.

Drawing `4.3` records plan findings by item or pair in `validation.plan_findings`. The independent layout result is `validation.status`. Ordinary drawing refuses blocking plan findings (`PLAN_HAS_FINDINGS`). Use `draw --diagnostic` to see a sheet with the errors or unknowns (exit 2). Both modes require dimensionable geometry.

Check `drawable` in the `derive` summary or the output of `check` (including `--json` and `--out`). A `READY` plan can still have no dimensions. For example, if you supply L1 in the focus example, `drawable` is false and `remedy` is `SET_SUPPLY_OPENSCI`. Only a drawable plan gets a `draw` command in the derive summary. `derive --json` returns the stored revision unchanged.

When `drawable` is false, `drawing_refusal` gives the reason code for ordinary drawing. A blocking plan finding takes precedence. If there are no dimensions, `drawing_reason` and `remedy` match the drawing error's details below. If a plan or layout finding blocks a drawing and the diagnostic sheet fits, `diagnostic_available` is true and you can request `draw --diagnostic`.

Both checks lay out the views, dimensions, part numbers and notes in memory using the projected geometry and the default drawing language. They produce no drawing files. A check with custom tolerances reports the result for those tolerances. Run `check` with the default tolerances to match `draw`.

`draw` exits 65 with `DRAWING_NOTHING_TO_DIMENSION` when it cannot produce any dimensions. In `error.details`, `code` is `DETAIL_NOTHING_TO_DIMENSION`. The `reason` is `NO_MOUNTED_PART` if the scene contains only the board, or `NO_DIMENSIONABLE_FEATURE` if other parts are present but none of the drawing rules apply.

`board_item_id` identifies the board and `scene_parts` lists the part IDs. `anchor_items` lists up to 64 plan items outside the scene in item ID order. Each entry gives `item_id`, `role`, `design_instance_id`, `supply` and `supply_reason`. `anchor_items_total` counts them all.

`mountable` lists each optic that OpenSci offers to mount and that the current mechanical catalog can hold in its design orientation. Each entry gives its `item_id` and any required supply changes in `ops`. A product supplied unmounted stays off this list even if you own it or change its mounting in the plan. Both `mountable` and `remedy` consider all items, even those beyond the first 64.

| `error.details.remedy` | What you can do |
| --- | --- |
| `SET_SUPPLY_OPENSCI` | At least one mountable optic is yours. Use the `set_supply` operations in `mountable` to let OpenSci supply those optics before mounting them. |
| `REDERIVE` | OpenSci already supplies all the mountable optics. Deriving the plan again with the current mechanical catalog can mount them without changing supply. |
| `REPLACE_WITH_CATALOG_OPTIC` | No existing optic can be mounted with this catalog. If the design permits, replace a non-catalog Project component with a mountable catalog optic and derive a new plan. Check the new optical design before using it. |
| `null` | No remedy is known for these items with this catalog. |

When `mountable` lists optics, the CLI checks a possible edit in memory. If it works, the CLI prints an `edit` command followed by `draw`. The edit uses `set_supply` where needed and `set_mounting` with `CHAIN` to mount the optics in their original positions. When the plan is bound to other catalogs than the ones `draw` uses, the edit starts with `rebind_catalogs`, so the plan is bound to the catalog its new hardware comes from. It keeps the board, customer table, recorded derive settings and bound optics run. `--require-check` checks the result and `--expect-base` binds the edit to the drawn revision. If the plan has changed, the edit stops with `BASE_CHANGED` and writes nothing. Run `draw` again to get the current commands.

If the edit cannot be applied, the commands derive the drawn Project into a separate plan `NEW_PLAN_DIR` with the recorded settings and leave your plan unchanged. Drawing an earlier revision (`--revision N`) prints read-only commands for revision N and the draw of the head. An optic with no matching mount (`MOUNT_NOT_FOUND`) or an unsupported orientation gets no mounting command. `preview`, `view` and `bom --design` still show the plan. Drawings are never uploaded. `--locale zh-CN` draws in Simplified Chinese.

### Optional display geometry

The Viewer requests a V2 display index for both customer and internal views. An additional SKU from the synchronized assembly catalog requires the exact SHA-256 of that catalog in the display index, even offline. If no matching index is available locally or from the service, the Viewer uses simplified geometry for that SKU without requesting its asset. Ordinary mechanical catalog parts remain eligible. Run `os-optics catalog sync` to refresh the catalogs.

Find a SKU with `os-optics catalog mechanical list`. Run `os-optics view --part SKU` to inspect its reference pose. This also works for synchronized composition parts. There is no placement or fit check in this view. A missing required body sends the entire part back to its catalog primitives. If only the collision bounds are available, the preview labels the envelope. Realistic mode counts CAD models and parametric previews separately by SKU. Select a part to inspect its source and fidelity.

```bash
os-optics view preview.zip
os-optics view plan
os-optics view plan --composition support.json
os-optics view stage-plan --mechanical mechanical.json --catalog optical.json --fetch-display
os-optics view plan --fetch-display --write-html assembly.html
```

Choose **Engineering** (default) or **Realistic** in the assembly page’s Rendering menu. Engineering keeps the check colors. Realistic applies per-component GLB finishes, reflections and contact shading. Parts without detailed geometry keep their simplified meshes. Finishes are preview estimates. On first use Realistic hides labels and outlines and accents a single-color design axis with no assigned wavelength. Each mode remembers these settings. Use **Save PNG** for the interactive look. `--snapshot` uses software rendering. Display choices never change optical tracing, placement or collision checks.

Pass the snapshot saved by `compose solve` to `--composition`. Include the original plan directory and catalog inputs for a bound composition. Omit the plan directory for a standalone composition. The Viewer replays the snapshot against the current revision and checks its bindings before fetching assets for the base and additional parts. Stale plans or catalogs stop the replay. Moving bodies follow the solved poses. Retaining rings, jaws and iris openings reflect the known configuration. Insufficient placement data keeps the simplified part and records the fallback reason. The standalone `compose solve --html` preview does not request detailed assets.

An internal trial may specify a local appearance file with `OPENSCI_CAD_APPEARANCE`. Finishes require matching source and mesh digests. Direct CAD uses a neutral finish without a valid match. Default exports omit private finish ranges.

An Assembly Preview Package opens offline using its packaged meshes. For ordinary viewing the Python client checks the bound index when due and downloads missing authorized GLBs on demand. It verifies the exact OpenSci mechanical version and document SHA-256. Set `OPENSCI_CATALOG_CHECK_INTERVAL=0` for cached assets only or use `--fetch-display` to revalidate immediately. A translation-stage plan also requires an explicit local `--mechanical` input.

If the index drops a part or the service refuses a request, the Viewer can still display a complete model previously saved for the same part and catalog binding. It checks the files again when you reopen the plan. The Viewer prefers a verified update when available. A `no-store` response keeps new data off disk and leaves previously saved files intact.

Ordinary viewing uses customer-cache permissions. Only eligible GLBs can be saved to disk, subject to cache permission and the service's cache policy. The disk cache is scoped by service origin, use, mechanical version and document digest. `--write-html` selects export permissions because the HTML embeds meshes. Previously saved export assets remain available for the same binding. A model saved for viewing alone cannot be used for export. An authorized internal trial requires `OPENSCI_DISPLAY_TRIAL_TOKEN`, `--fetch-display` and a configured loopback service. Use the interactive view or `--snapshot` with the trial index. Trial indexes, asset bytes and CAD meshes are kept in memory by the client. The per-file limit is 32 MiB for GLB and 256 MiB for internal-trial catalog CAD (STEP or IGS with the optional worker).

A stage needs one complete representation of its ordered body chain (`base` followed by the mechanical catalog's axis keys). The Viewer tries eligible internal-trial CAD with matching groups, then a complete GLB set at one LOD and fidelity. If neither passes authorization, integrity and geometry checks, the whole stage uses its native preview and reports the fallback reason. Body meshes share the stage's reference frame. The Viewer applies the saved base pose plus each body's cumulative world-space offset, including parent motion and base yaw, once. The virtual payload and observation marker use their already solved positions. Scene notes and selection details flag motion as a preview estimate. Retainers, springs and micrometers follow their assigned bodies. Their individual motion and deformation have not been measured.

The native stage view shows the stage component with its board, virtual payload, observation and any specified obstacles. Clicking a visible body highlights that body, and its details identify the owning stage item and associated design BOM line when available. Static enhanced meshes retain the existing assembly item's selection. Click empty space to clear the selection. Stage display retains placement warnings and preview assumptions, including the virtual payload and any assumed travel reference or direction. Display geometry serves visual inspection only. Plan status, optical results, layout and interference checks, BOMs, package generation and purchase eligibility follow the existing engineering inputs and rules.

### Open a local CAD file

```bash
os-optics view model.step
os-optics view model.igs --write-html model.html
```

The Viewer accepts local STEP/STP and IGS/IGES files. Set `OPENSCI_CAD_PYTHON` to the Python executable in a separate environment with `opensci-display-geometry-tool` installed. The worker requires Python 3.12 or 3.13, `cadquery-ocp==7.9.3.1.1`, NumPy and Pydantic. The worker also needs matching `opensci_data.geometry.body_bindings` and `shared_contracts.display_geometry` modules. In a development checkout, add the source directories for these two packages to the worker’s Python search path. It tessellates the model in its source frame and returns a neutral mesh in millimetres. Optional `OPENSCI_CAD_CACHE_DIR` enables a private mesh cache for local files. Catalog CAD uses a separate in-memory route. Catalog IGES uses an anonymous pipe on macOS or a memory file on Linux with memfd support. Local IGES files use the worker's file reader.

## Bills of materials

```bash
os-optics assembly plan bom plan --design                         # every item of the plan
os-optics assembly plan bom plan --purchase --out bom.json        # what you buy
os-optics order quote bom.json
```

The design BOM lists every item, in lines `D1`, `D2`, ...: OpenSci optics, then OpenSci hardware by role, then your own hardware, your optical table and your own components, with who supplies each. The purchase BOM is exactly the request body of a quote: one `PLAN` line per part number you buy and one `SPARE` line per part number with spare units. Items you own or did not select are left out and listed in the report (`--report FILE`). `--schema-version 1` writes the earlier body for a service that reads only version 1 (spares are added to the quantities). A plan that buys nothing has no purchase BOM (exit 65, `PURCHASE_BOM_EMPTY`). The purchase BOM is an aid, not a gate: it is written whatever the plan's status. Its report states `plan_status` and the revision's ERROR and UNKNOWN `findings`, a plan with errors adds a warning there and on standard error, and you or your agent decide whether to use it.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | done; the plan is `READY` or `READY_WITH_WARNINGS` (`draw`: the Detailed drawing) |
| 1 | done; the plan `HAS_ERRORS` (the revision or output is written; `derive` still writes the plan) |
| 2 | done; the plan is `INCOMPLETE` (`draw`: a diagnostic sheet) |
| 64 | usage error, or a file that cannot be read or written |
| 65 | Refused due to an invalid Project or operation, missing mechanical catalog, `CONFIGURATION_NOT_SELECTED` on `run-optics`, `RUN_HAS_CONFIGURATIONS` on `--run`, `CONFIGURATION_UNKNOWN` on `derive --configuration`, or a drawing refusal (`PLAN_HAS_FINDINGS`, `DRAWING_NOTHING_TO_DIMENSION`, or a failed layout check without `--diagnostic`). No new revision or drawing files. Opening the plan may restore `plan.json`. |
| 66 | the plan directory is inconsistent |
| 70 | an internal error of os-optics |

## Python and JSON

```python
from os_optics import assembly_plan as ap

result = ap.derive_plan("project.json", out_dir="plan")
plan = ap.open_plan("plan")
plan.edit([{"op": "set_purchase", "item_id": "pst-1", "selected": True, "spare_units": 1}])
body, report = ap.purchase_bom(plan)
```

`ap.check_plan`, `ap.plan_preview`, `ap.plan_drawing` and `ap.design_bom` take a plan directory or an open plan; `ap.apply_plan_ops` edits a revision in memory. A host that is not a Python program uses the JSON API methods `derive_assembly_plan`, `check_assembly_plan`, `apply_assembly_plan_ops`, `assembly_plan_preview`, `assembly_plan_drawing`, `assembly_plan_bom` and `mechanical_catalog`. `os-optics schema assembly-plan` (also `assembly-plan-ops`, `design-bom`, `purchase-bom`, `bom-review`, `public-mechanical-catalog`) prints the JSON Schema of each document.

## Trial assembly of a horizontal lens tube

Use `assembly plan tube` for one lens in a tube on a removable-stud post, a stepped holder and a separate fork. This explicit local branch writes a single version 1.1 JSON file. It leaves the standard plan directory, automatic mount selection and purchase flow unchanged.

```sh
os-optics assembly plan tube --catalog optics.json --mechanical mechanical.json --project project.json --instance L --request support.json --out trial.json --viewer trial.html
os-optics assembly plan tube --catalog optics.json --mechanical mechanical.json --project project.json --instance L --reopen trial.json --edit changes.json --out revised.json --viewer section.html --section
```

Use the actual instance ID and catalog identities. In `support.json` supply `tube_sku`, `clamp_sku`, `fork_sku` and `board_sku`. The Project supplies the lens and its pose. For a free trial omit both Project options and specify `optical_sku`, `origin_mm` and a horizontal unit `axis`. A positive `rotation_deg` rotates about +Z before `translation_mm` moves the assembly to board coordinates. Optional pins are `post_sku`, `holder_sku`, `post_xy_mm`, `center_mm` and the zero-based board `hole`. The distances `a_mm` and `center_mm` start at the negative tube end. An edit replaces only the requested input fields. Reopening verifies both catalogs, the prescription, the placement, the contacts and the BOM.

The trial assumes a removed stud, an M4 through screw with a 7 mm diameter head, 4 mm head height and 8 mm under-head length, and two movable retaining rings. The assembly may need an extra ring. Check `assumptions` and `unverified` before using the result. No thread engagement, tool access, clamping strength or complete collision check is certified. This trial generates no purchase lines.

## Trial assembly of a dual-ring laser clamp

Bind an existing source instance to a mechanical 1.2 or 1.3 catalog and a housing request.

```sh
os-optics assembly plan laser-clamp --mechanical mechanical.json --project project.json --instance SRC --request housing.json --out trial.json
os-optics assembly plan laser-clamp --mechanical mechanical.json --project project.json --instance SRC --reopen trial.json
```

Supply `clamp_sku`, `board_sku` and `sections` in the request. Each section has `start_mm`, `end_mm`, `diameter_mm` and a Boolean `grippable`. Cover the full housing continuously from depth zero at the front toward the rear. The bound Project source supplies the emission point and the horizontal axis from local +Z. A positive `emission_depth_mm` puts the housing front ahead of the emission point.

Optional choices are `emission_depth_mm` (0), `spacer_height_mm` (25), `spacer_diameter_mm` (16), `holes` (an ordered pair of zero-based board holes, or automatic when omitted or null), `occupied` (empty), `insertion_end` (`FRONT` or `REAR`, default `FRONT`), `tilt_deg` (0) and `ring_spacing_mm` (117). The trial uses a horizontal coaxial housing and the fixed zero-tilt clamp. Keep the Ø60 zero-clearance warning when evaluating insertion.

The command prints the snapshot and optionally creates a new file. Reopening recomputes the placement against the bound Project, instance and catalog and rejects changed snapshots. The design BOM references the customer source once and records the nominal support requirements. The purchase BOM is empty.

Add `--html FILE` to either command to create a standalone Viewer preview. Use `--html FILE --section` for a longitudinal section through the optical axis and spacer axes. Choose distinct new paths for the snapshot and HTML. The preview uses the recomputed placement and shows schematic contacts and spacer envelopes.

## Reviewed component trials

Use a local trial to position a special mount, evaluate a lens seat with a replacement stud, or check
a diaphragm, laser clamp or tube assembly. When the service offers
assembly choices for this release pair, the commands below read their checked local copies. Look for
`assembly.component` in `os-optics catalog mechanical show SKU`. Some parts offer only a composition.
For an independent review, supply `--library FILE --library-sha256 DIGEST` or the pair
`OS_OPTICS_COMPONENT_LIBRARY` and `OS_OPTICS_COMPONENT_SHA256`. Match the optical and mechanical
catalogs used to review the file. These trials leave ordinary support selection unchanged.

```sh
os-optics assembly plan component list
os-optics assembly plan component list --kind fixed_lens --match '{"identity":{"holds":{"size_mm":12.7}}}'
os-optics assembly plan component show SKU
os-optics assembly plan component show SKU --case ID --request-out request.json
os-optics assembly plan component solve SKU --case ID --request request.json --out trial.json
os-optics assembly plan component reopen trial.json
```

Replace `SKU` and `ID` with a returned SKU and one of its `case_ids`. Use new paths for outputs.
`--match` compares specified fields in the original `identity` and the reviewed `request`. Arrays must
match in full. Recheck the effective opening in `result.seat.clear_aperture_mm` when replacing a ring.
`show` includes conditions, exclusions and rejected cases. A known beam obstruction or an out-of-range
clamp diameter excludes that case from selection. Exit 65 reports a refusal. Inspect
`error.details.alternatives` when present. Only authorize a case consistent with the user's fixed parts.
The optional `--request` must match the complete effective request.

For a compatible `project_target`, add `--project design.json --instance TARGET` to the solve command.
Reopen with the same `--project design.json`. Use `--project-out` only for cases with a reference Project.
Fixed seats recalculate contact and retainer clearance from the catalog prescription. Their trial board,
height and holes are local. Tubes use the Project lens, and irises use its circular stop. A source
clamp still needs the reviewed housing assumptions. Free observations can translate or turn about
the vertical. A clear-edge case also keeps its relative beam and coupon geometry.
For a screen on a free horizontal observation, supply `--place --beam-mm D` and optionally
`--spot-yz-mm U V`. The Project fixes the endpoint. The assumed footprint verifies neither a detector
response nor a board attachment.

Exit 0 from `solve` or `reopen` means the calculation succeeded. The `COMPONENT_PREVIEW_ONLY` snapshot
is `INCOMPLETE`. Read `case.conditions`, `case.exclusions` and `result.design_bom` for the assumptions,
virtual parts and required accessories. The purchase BOM stays empty. Optical clearance, physical fit,
and collisions outside the stated scope remain unverified. Reopening recomputes the entire snapshot
and refuses changed inputs or results.

### Single-interface calculations

Use the same commands for synchronized interface cases or a separate reviewed interface file with
its independent SHA-256. Check the returned `scope` before using a result. For `INTERFACE_ONLY`, choose an
exact case with `component list --kind stage_pattern` or
`component list --kind jaw_contact --match '{"request":{"diameter_mm":25}}'`.
Read `component show SKU`, then use `solve` and `reopen` as above. For cases accepting a catalog disc,
the Project supplies its exact diameter and thickness. Do not combine this with `--thickness-mm`.
The supported jaw positions, retainer and contact planes still apply.

Read `result.fit` together with the case conditions and exclusions. A stage pattern can align mounting
holes while the sensor side remains unknown. A jaw calculation covers one opening and the tested
thicknesses only. Other cases cover nominal flat seats, original disc positions, opposed rings,
bevels on virtual cubes and screw head clearance in a slot. Do not infer an adjustment range, replace
hardware silently or add a support chain. The snapshot remains `INCOMPLETE`, with
`collision_status=NOT_RUN`, `physical_fit=UNVERIFIED` and an empty purchase BOM.

A virtual cube study can use a quarantined model only when the reviewed library explicitly identifies
the selected file and the tested configuration. Read `result.fit.model_version_conflict` and
`result.fit.reference_sha256`. The placement retains the `MODEL_VERSION_CONFLICT` warning.
The check covers the virtual block only. It cannot qualify a physical cube or clear the model for planning.

#### Conditional local placement

Use `os-optics assembly plan component solve SKU --case ID --place --out local.json` to place the
trial bodies at the selected interface. Reopen with `os-optics assembly plan component reopen local.json`.
The result has `scope=LOCAL_PLACEMENT`. Read `result.placement.host_sku` and `frame` before using
`bodies[].position_mm` and `quaternion_wxyz`. The coordinates are relative to the mount, stage or
midpoint of the available axial span. Discs and rings are centred on their local X axis. A slot places
an empty mount. A four-hole pattern places the plate with its local +Z along the stage output normal.

When `component show` reports `local_placement.thickness_override=true`, supply the desired flat disc
thickness with `--place --thickness-mm 3.98`. The engine recalculates the axial budget for the chosen
flat seat, opposed rings or fixed jaw opening. Diameter, jaw angles, ring count, washer and other
conditions remain locked. `--request` must match the entire effective `case.request`. When thickness
changes, `case.reference` records the source inputs and conditions. The original contact evidence
applies only at reviewed thicknesses. For a 4 mm jaw limit, an untested 3.98 mm disc has 0.02 mm
remaining and a `JAW_CONTACT_UNVERIFIED` warning. A 4.01 mm disc fails with `ARM_INTERFERENCE`.

For `ring_stack`, two assumed retaining rings face a flat disc in the `DISC_CENTER` frame.
The nominal threads of the host and rings must match the adapter. A different `--thickness-mm`
changes the required axial space in `result.fit.required_span_mm`. The body depth, supplied
ring count and thread engagement remain unknown.

For `screen_spot`, use `--place --endpoint-mm 100 10 50 --spot-yz-mm 2 -3 --beam-mm 4`.
The first three numbers locate the beam center on the front face. The offset is measured from the
screen center along Y and Z. The last number is the circular spot diameter in mm. All omitted values
come from the case. At normal incidence along +X the front center in this example is (100, 8, 53).
The panel center is half its thickness farther along +X. The entire spot must fit the rectangle.
Touching its boundary is allowed. Touching a projected fixture box raises `FRONT_SHADOW_RISK`,
which calls for review. The screen trial omits all support hardware.

Read `result.placement.warnings` and `case.exclusions`. The pose covers local dimensions only. System
collision checks, optical clearance, locking and load capacity remain unverified. The trial stays
`INCOMPLETE`, with an empty purchase BOM.

## Compose a shared board

Use `os-optics assembly plan compose` when a reviewed component and an ordinary support layout must share holes and space.
This local extension has its own revision history. It reads the ordinary plan without writing to it.
Use `list` to discover choices for the active pair of catalogs.
For an independent review, provide `--library FILE --library-sha256 DIGEST` with matching catalogs.
The component and interface libraries retain their separate bindings.

```bash
os-optics assembly plan compose list
os-optics assembly plan compose list --sku SKU
os-optics assembly plan compose solve --request request.json --out first.json --html trial.html
os-optics assembly plan compose edit first.json --expected-base "$FIRST_DIGEST" --request next.json --out second.json
os-optics assembly plan compose reopen second.json
```

For an existing layout, add `--plan PLAN` to every command and copy `bindings.base_digest` from the listing into
`base_digest` in each request. Otherwise start from a catalog board. Replace the example identifiers with the exact
board SKU, recipe name and required actions from your reviewed inputs. Include only changes the user allows.

To support a catalog optic that ordinary derivation left as an anchor, read `support_search.instances`
in the summary. Screen its actual prescription on the existing board before reporting a missing mount.

```bash
os-optics assembly plan compose list --plan PLAN --instance ID
os-optics assembly plan compose solve --plan PLAN --request request.json --out bound.json --html trial.html
os-optics assembly plan compose reopen bound.json --plan PLAN
```

Copy the returned `board_sku` and `bindings.base_digest` to the request. In a group with
`require_board: true`, copy the proposed `choice` and add only approved actions from `requires` to
`approve`. Review `rejected` if there is no fit. A probe makes no edits. A successful group links
the original item to the added support once and retains the SKU, pose and other chains. Omit `grid`
to search reachable holes. An explicit hole is binding. `RESELECT_SUPPORT` permits another compatible
holder for a seated lens or disc, or another post and holder for a tube or iris.
For a lens seat or disc, `RESELECT_POST` separately permits a post change. Review the new post,
insertion and assumptions in `post_fit`. A different post must still pass the stud and end checks.
For an iris or tube near the board edge, the solver checks the oriented fork at each reachable hole,
including its shoulder and any known screw head. Keep an explicit hole fixed if it is a design constraint.

For an orderable bare optic without a mounting offer, `--geometry-only` explicitly requests a separate
fit study for a fixed seat or supported flat-disc case. This flag is available on `component solve`
and on `compose list --instance ID`. A composition requires `GEOMETRY_ONLY` in `approve` for that study.
It carries no purchase or installation eligibility. Keep geometry results separate from nominal
placements, empty fixtures, local component checks and physical acceptance.

For an undersized bare parallel plate, `compose list --plan PLAN --instance ID --geometry-only`
can also propose a `centering_sleeve` in a rotation mount. Check `fit.sleeve`, the seat stop, insertion,
radial overlap and usable aperture. Keep the returned `choice` and approve both `GEOMETRY_ONLY`
and `ASSUMED_CENTERING_SLEEVE` only if authorized. The customer-supplied sleeve has no catalog SKU.
The preview assumes zero nominal clearance. Manufacture, axial capture, rotation coupling, locking
and the swept assembly still need verification.

New compositions use snapshot version 1.1. Reopening a 1.0 result preserves the original placement
order and collision rules. Editing it keeps the original revisions. For offline review across library
updates an operator can set `OPENSCI_ASSEMBLY_ARCHIVE` to the absolute path of a JSON array of trusted
`assembly_catalog` manifest entries. Each entry needs its original cached bytes. Only `compose reopen`
and `view --composition` select an archived descriptor by digest. The optical and mechanical
files must still match. An archived view stays offline even with `--fetch-display`. It can use matching
customer models on this device. Archived HTML uses simplified geometry. New solves use the current inputs.

```json
{
  "board_sku": "BOARD-SKU",
  "occupied": [[2, 4]],
  "groups": [{
    "id": "source",
    "locked": true,
    "require_board": true,
    "choices": [{"recipe": "clamped-source", "approve": ["TEST_HOUSING", "SUPPORT_SPACER"]}]
  }]
}
```

- Use `list --sku SKU` to inspect required actions, dimensions and limitations. A clamp binds to an existing
  `instance` or the reviewed source. An optional pair of `holes` pins its spacers. The original emission point stays fixed.
- Choose one or more allowed alternatives per group. `occupied` uses zero-based board indices. A supported post or
  reference base can take `grid`. A stage takes four `holes`, a reviewed axis position in `positions_mm` or a target
  `target_anchor_mm`. Set `auto_holes` to true for an authorized hole search in a reviewed selection frame.
  Use `occupied_output_uv_mm` for taps on that stage. A real adapter replaces the illustrative plate.
- `obstacles_mm` lists forbidden boxes as six numbers, minimum XYZ followed by maximum XYZ. Set `budget` to limit
  the number of choice combinations attempted. The solver tries locked groups first and rebuilds reservations for
  each attempt. An exhausted budget leaves alternatives unexplored.
- An edit supplies the whole replacement request. A lock preserves the selected recipe, choices, board and placement.
  Retain the original file for undo. Reopening rechecks every revision. Failed edits leave the prior file intact.
- Check each group's `scope`. With `require_board` set to true, an alignment, virtual diagnostic or local-only fit
  fails with the missing connection inputs. Empty mounts and reference bases retain their specific limits.
  `design_bom.local_only` holds unconnected parts separately. The Viewer uses nominal geometry, envelopes and
  markers. Read `screening.risks` and `screening.unverified` before interpreting any result.

A catalog may offer an additional `ASSUMED_REFERENCE` choice for a SKU. This is an
opt-in layout study. Read `missing`, `reference.warnings` and each entry in `reference.parameters`
before selecting it. Each entry carries a value, its basis and its source. Bases distinguish
documented and measured dimensions, selected parts, inferences, assumptions and calculations.
`uses_assumptions=true` identifies calculations that depend on a hypothesis.

Use the exact alternative recipe ID with `REFERENCE_ASSEMBLY` and every other permitted action
in `approve`. You cannot provide substitute evidence in a request. With these approvals,
`require_board` accepts a path through an assumed joint. It never certifies physical fit.
These placements retain the original missing inputs, carry `placement_basis` in the design BOM
and appear as assumed in the Viewer. The ordinary recipe stays independent.

For an independent screen study the selected board hole determines the post and panel position.
Use `target_endpoint_mm` to require a specific front-face spot. An incompatible endpoint fails.
This case accepts a board only and cannot move an existing Project. An adapter on a stage replaces
the carrier's sample optic and retainer. It follows the selected stage position.

Exit 0 means the preview ran. The status remains `INCOMPLETE`, with no purchase export. Static clearance, optical
performance, thread engagement, load capacity and actual installation require their own evidence.

### Receivers on terminal observations

Use the confirmed Project and its run. Keep transparent sampling planes clear. Look up each
free absorbing endpoint by its observation ID. An observation already attached to a device
belongs to that device. The receiver preview needs a finite aperture and a front-side terminal
hit along the plane's positive local Z direction. Its coverage test uses the active centre,
including any in-plane offset, and a circle enclosing the aperture. This is a design requirement,
not a measured beam diameter.

```sh
os-optics assembly plan compose list --plan PLAN --observation OBS_ID
```

- Read `target` in board coordinates. `recipes` contains centred upright screen trials,
  `rejected` explains unsuccessful placements, and `adapters` lists unloaded stage options.
  Each adapter's `facing_yaw_deg` lists orientations that face the target beam. An empty list means no
  compatible orientation. Hole patterns, travel and clearance still require a placement check.
  Recheck the selected choice in the full board request with `require_board: true`.
- For a horizontal path, the screen choice uses `observation` and the returned approvals
  including `PROJECT_SCREEN`. It replaces the independent example spot. Supply only authorized
  actions in `approve`. An optional `spot_yz_mm` moves the panel under the fixed target.
  Positive values place the active centre to the panel's local +Y side or above its centre.
  Inspect the fixture shadow, edge margin, post insertion and hole. A different holder or
  post needs `RESELECT_SUPPORT` or `RESELECT_POST` respectively.
- To plan a stage, set `"check_receivers":true` and map the stage group to the observation
  in `stage_targets`. Try the adapter first. In `screening.detector_offsets` the
  `target_uvn_mm` vector is relative to its outer face along local U, V and the outward normal.
  For a facing receiver, `incident_uvn` must be [0, 0, −1]. Change the stage or its yaw if needed.

To preview a customer-supplied head, add `ASSUMED_RECEIVER` to the stage choice's approvals
and add a `receiver` object to that choice. The example assumes a camera whose active surface
is at the front of a 12 mm deep housing, with a 5 mm spacer behind it.

```json
{"kind":"CAMERA","size_mm":[26,26,12],"active_size_mm":[8,8],"offset_uv_mm":[0,0],"spacer_mm":5}
```

Use `CAMERA`, `POWER_SENSOR`, `BEAM_PROFILER` or `SCREEN`. Give width, height and depth,
and either a centred active rectangle or `active_diameter_mm`. For a catalog panel, supply
`kind: SCREEN` and `sku` in place of all dimensions and authorize `REPLACE_SCREEN_SUPPORT`.
The kit supports are removed from the placement. Both routes use an assumed attachment.
Select the in-plane offset and spacer to suit the device. The front is one device depth plus
the spacer above the plate. Zero spacing requires back-face overlap. A positive spacer adds
a bridge envelope between the two contact pads. By default both offset and spacer are zero.

Receiver choices enable `screening.receivers` automatically. Explicit `check_receivers` also
reports empty endpoints. Distinguish `UNASSIGNED`, `ADAPTER_ONLY`, `DEVICE_BOUND` and
`RECEIVER_PREVIEW`. Read the group's `receiver`, the shared risks and the design BOM together.
Check the remaining swept volume, attachment, load, optical response and actual sensor recess separately.
An unmodelled device window, full beam and live readout remain outside this preview.

### Loaded mirrors, curved lenses and per-part allowances

Inspect `os-optics catalog mechanical show SKU` for the optional `part_settings` bound to the
composition catalog. The settings apply to previews of this SKU. Missing allowances are zero.
The ordinary mount's `holds.size_tolerance_mm` still screens the nominal optic size.

| Field | Use in a composition |
| --- | --- |
| `entry_diameter_mm` | Allowable shortfall in the estimated opening **diameter** for the selected thread. |
| `thickness_mm` | Allowable axial shortfall for a reviewed loaded seat. A missing contact surface still fails. |
| `envelope_mm` | One-sided allowance for a stationary screening envelope. Only participating screening envelopes contribute to the sum. |
| `neutral_bounds_mm` | Additional CAD bounds of a stationary rotation mount. These can prove separation after a coarse overlap. |

For a free Project instance use `compose list --plan PLAN --instance ID`. Keep the returned choice
including `project_seat: true` and approve only the assumptions you accept. The loaded trial is
distinct from the original empty housing or flat sample. A mirror uses its front face, actual
thickness, assumed back support and two retaining rings. Bind the run and enable `check_openings`
for split beams. A curved lens uses its prescription for both annular contacts. For `fit.thread_entries`
read the selected variant, `gap_mm`, `allowance_mm`, `basis` and status. An excess blocks that variant.

Check both `screening.risks` and `screening.refinements`. A conditional contact still needs inspection.
Allowances cannot authorize a wrong part, missing aperture, blocked axis, duplicate hole or rigid
collision. Loaded seats remain `GEOMETRY_ONLY`. Confirm the actual parts, locking and motion separately.

### Compare supports before editing

```bash
os-optics catalog mechanical list --optic-diameter 25
os-optics assembly plan alternatives PLAN --instance ID --mount SKU
os-optics assembly plan alternatives PLAN --instance ID --fixations
```

The diameter screen covers round seats with their stated tolerances, nominal jaw ranges and reference diameters.
It does not check contact, thickness or availability. The narrower `--holds-size` filter still reads the nominal
`holds.size_mm` field. Inspect `catalog mechanical show SKU` for a composition-only route before swapping hardware.

For an ordinary supported optic, compare the current chain with other reachable holes or repeat `--mount`
to try named replacements and refit their supports. Each proposal runs the ordinary edit checks independently
at `base_digest`. Inspect the proposed hardware, holes and `ranges` including axes, limits and adjustment modes.
Preserve user restrictions on holes and parts. To accept one proposal, save its `ops` as a JSON array and run
`assembly plan edit PLAN --ops OPS.json --expect-base DIGEST --require-check`. Verify `result_digest`.
Query and replay overlays again. The comparison covers the base only.

For an unsupported instance, read `optic_dimensions` and the `diagnosis` on each rejected choice.
`base_supports` links interfering parts to their instances and fixing holes. Nested counts measure failed
trials, including repeated parts. For a group conflict, set `order_budget` in the composition to a positive
integer to try additional placement orders. The first order counts. A failed group can precede an unlocked
blocking group. The search stops at the first viable order. Each order retains the original choices,
approvals and fixed holes. All orders share `budget` when set. Read `search.orders` and the original failures.
Exhaustion leaves alternatives untested. Omitting `order_budget` preserves the original single order.

Within one order the solver interleaves different authorized fixtures and tries alternatives across groups.
When a placement fails, later groups cannot repair that same failed prefix. Their combinations count as
`skipped` and consume no further attempts. Read `search` on success or `error.details` on failure.
`allowed = attempts + skipped + untested` covers the orders started. A failure's zero-based `choice_index`
refers to the submitted group. A fixed stage or payload obstruction can identify its first blocking item.
`ATTEMPT_LIMIT` and `ORDER_LIMIT` leave work open. Check `pending_orders` separately.
`EXHAUSTIVE` covers the submitted choices for the orders tried. `OPTIMAL` reaches the score lower bound.
Neither verifies physical fit. With no `budget` the solver imposes no additional combination limit.

For upright round post holders with a documented concentric foot the solver checks circular separation
of that base after the box test. Knobs, forks, other bodies and unknown footprints retain their own checks.
Stage motion still uses swept envelopes.

For rejected mount swaps, `details.reason` distinguishes `NOT_IN_BASE_CATALOG` (inspect the composition
catalog too) from `COLLISION_PROFILE_NOT_SOLID` (no usable solid collision profile for this ordinary chain).
With `check_openings`, a self-centering mount can use a full-mount axial gauge only at the reviewed diameter,
thickness, shoulder and jaw angles. Off-center and oblique axes retain risks. Missing evidence keeps the
envelope check. Axis clearance does not establish clearance of the full beam or retention of the optic.

### Search alternative board frames

Start with a checked ordinary plan and a composition request bound to its digest. Optimization creates a
new branch. It does not edit or inherit locks from an earlier composition snapshot. Supply all required
groups, approved actions, hole constraints and allowed choices again. For example, given a request
containing a single permitted clamp choice in group `source` with an explicit source `instance`:

```bash
jq '{composition: (. + {check_openings:true}), frame_budget:12,
     align_source:{group:"source",radius_mm:8}}' request.json > search.json
os-optics assembly plan compose optimize --plan PLAN --request search.json --out NEW
os-optics assembly plan check NEW/plan
os-optics assembly plan compose reopen NEW/composition.json --plan NEW/plan
os-optics view NEW/plan --composition NEW/composition.json --fetch-display
```

- Omit `align_source` to try only the supplied frames. Otherwise the search samples XY shifts for both
  clamp feet within the specified radius of each frame. Approve the housing and spacers separately.
- `frames` defaults to the current frame. Each entry gives absolute `translation_mm` and `yaw_deg`.
  Add `clear_fixations` to free selected grid holes for overlays. In the outer object, `keep_fixations`
  lists fixing holder or clamp IDs whose holes cannot change. An existing native stage, independent
  reserved envelope or multi-hole fixation cannot be moved by this operation.
- In `composition`, set `stage_targets` to a mapping such as `{"receiver":"image"}` from stage group to
  observation ID. Offer stage alternatives as choices. Among equally screened combinations the search
  minimizes the worst adapter distance, then the sum. `screening.detector_offsets` gives the remaining
  board XYZ vector from each outer adapter face. A carrier and detector still need separate verification.
- Set `check_openings` to check supported apertures. For a split beam, bind the complete optical run
  with `derive --run` or `run-optics`. When all current paths match, `screening.chief_axes` maps each
  branch to its traced path. The composition and its Viewer include refraction through both plate
  surfaces. Each opening then reports `RUN_CHIEF_AXIS_ONLY`. Older plans, record-only bindings and
  incomplete, stale or ambiguous routes retain `NOMINAL_AXIS_ONLY`. After rebinding, use the new
  `base_digest` and solve again. The original snapshot still belongs to the original plan.
  Read `screening.openings` together with the warnings. A positive margin covers the axis only.
- `NEW/optimization.json` records the attempts, their scores or rejection reasons and the selected
  zero-based index. `frame_budget` limits frames, `composition.budget` limits combinations per frame.
  Check `truncated`. Failure describes only the sampled alternatives. The result remains a trial.

## Manual translation stage trial

The `translation-stage`, `iris`, `laser-clamp` and `tube` commands can use a single active mechanical catalog. An explicit `--mechanical FILE` selects that file. When multiple sources are configured, choose one file. The tube command can also resolve its optical catalog from the Project or active release. Keep the same catalog for replay.

To let the planner choose a stage and four board holes, replace `BOARD_SKU` with a catalog identity and save this as `select.json`.

```json
{"select":{"board_sku":"BOARD_SKU","payload":"VIRTUAL_PLATE_50X50X8","required_normal":"+Z",
           "local_axes":["X","Y"],"quaternion_wxyz":[1,0,0,0]}}
```

```sh
os-optics assembly plan translation-stage --request select.json --out trial.json --html trial.html
os-optics assembly plan translation-stage --request select.json --reopen trial.json
```

Add `stage_sku`, `yaw_deg` or `holes` inside `select` to lock those choices. With embedded 1.3 geometry, the planner sweeps the reference box along each stage layer's motion. It rejects board overhang and overlap with supplied obstacles, trying other unlocked placements. The conservative box can reject a physically clear pose. The result is a component preview with an empty purchase BOM. Ordinary static chains exclude these screened components.

For a Z-only lift, select `local_axes: ["Z"]` with an upward output face. Add
`assume_reference_at_min: true` to use the reference pose as the lower end of a
preview stroke. The allowed positive displacement reaches the nominal total
travel, and the plan records `PREVIEW_ASSUMPTION`. With the field omitted, the
plan accepts the reference position and provides no adjustment range. The
midstroke option applies to the original translation stages.

Each of the four virtual load plate holes must match an M6 tap within the
hole-alignment tolerance. A missing or wrong-thread tap returns
`PAYLOAD_PATTERN_MISMATCH` before the plan can generate a BOM.

For a fixed trial with a local 1.2 file, save these choices as `stage.json`. The four zero-based hole indices form a 50 mm square. The 50 × 50 × 8 mm plate is a virtual payload with four 6.6 mm through holes on a 25 mm square.

```json
{
  "stage_sku": "STAGE_SKU",
  "board_sku": "BOARD_SKU",
  "holes": [[6,4],[6,6],[8,4],[8,6]],
  "payload": "VIRTUAL_PLATE_50X50X8",
  "reference_from_min_mm": {"lower": 12.5, "upper": 12.5},
  "positions_mm": {"lower": 10, "upper": 10},
  "order": ["upper", "lower"],
  "obstacles": [{"min_mm": [216,112,40], "max_mm": [223,119,59]}]
}
```

```sh
os-optics assembly plan translation-stage --mechanical mechanical.json --request stage.json --out plan.json --html stage.html
os-optics assembly plan translation-stage --mechanical mechanical.json --request stage.json --reopen plan.json
```

Both `start_positions_mm` and `positions_mm` are absolute offsets in mm from the CAD pose. Omitted axes default to zero in each map. Every nonzero offset needs an explicit assumed distance from the lower stop, `reference_from_min_mm`. The total stroke is 25 mm per guide. The example assumes a midpoint and moves along positive base directions. The XY keys name the lower and upper layers. `order` lists each key once and defaults to the bottom-up sequence.

Optional `yaw_deg` rotates the stage about board +Z in quarter turns (0, 90, 180, 270). Use `occupied` to reserve other grid holes. Filter with `required_axes` (unsigned world axes) and `required_normal` (signed world axis). The trial accepts manual control and top-entry screws. It cannot confirm locking or auxiliary-hole use.

The example clears the red block by moving the upper layer first. Reversing the order gives `PATH_COLLISION`. The solid payload envelope is checked against fixed world boxes, including each straight segment. `preview_risks` reports possible overlaps or board overhang of simplified stage parts. Fasteners, access, load rating and complete physical clearance remain unverified. The design BOM counts one stage and the purchase BOM stays empty.

Add `--project reference.json --observation P --project-out trial.json` to move one observation from the centre of the outer payload face at the CAD pose. Its orientation and all unbound objects stay fixed. Run the trial Project separately for new optical results. Keep the original request, catalog, Project and observation ID for re-opening. Output paths must be new and distinct.

## Select a manual stage in a plan

Use a local 1.2 mechanical file and one free observation. Save this example as `request.json`. The Project has observation P at (187.48799, 137.5, 46) mm with quaternion (0.5, 0.5, 0.5, 0.5). Its local X and Z point along world Y and X. The payload face must point along world +Z.

```json
{
  "observation_id": "P", "board_sku": "BOARD_SKU",
  "payload": "VIRTUAL_PLATE_50X50X8", "local_axes": ["X", "Z"],
  "required_normal": "+Z", "assume_midstroke": true
}
```


```sh
os-optics assembly plan derive reference.json --out stage-plan --translation-stage request.json --mechanical mechanical.json --catalog optical.json
os-optics assembly plan show stage-plan --items --mechanical mechanical.json --catalog optical.json
os-optics assembly plan edit stage-plan --op '{"op":"adjust","item_id":"stg-1","range_id":"rng-stg-1-upper","delta":2}' --mechanical mechanical.json --catalog optical.json --write-project moved.json
os-optics assembly plan check stage-plan --mechanical mechanical.json --catalog optical.json
os-optics view stage-plan --mechanical mechanical.json --catalog optical.json --write-html stage.html
```

These plan commands return 2 for a written or inspected `INCOMPLETE` plan. The legacy preview package cannot represent the moving layers, so whole-layout validation stays unknown. The native view shows the stage subassembly only and does not support `--finding`. The design BOM includes the stage. Purchase export is disabled.

An explicit request authorizes the virtual plate. Without optical support chains, the design coordinates are board coordinates plus the optional beam height. Otherwise the existing lab frame, occupied fixations and chain boxes constrain placement. Omit `stage_sku`, `holes` and `yaw_deg` to search. The selector prefers fewer axes, less travel and then central bases. The midpoint assumption enables nominal travel of ±12.5 mm. Without it only the CAD reference is available.

Use the returned range IDs. Each `adjust` moves only the bound observation in the Project, so rerun optics. The stage base stays fixed. `set_hardware` matches the new SKU to the current target. For `set_fixation`, specify the minimum grid indices of the four holes and optionally a quarter-turn yaw. Reopening replays edits and checks travel and collisions. A failed edit leaves the previous revision intact.

## Review an assembly order

After `assembly plan check`, use a current optical run and a passing layout. A reviewed local evidence file must provide the matching plan ID, revision, content and BOM digests, millimetre envelopes, dependencies, motion offsets and a complete mapping of geometry to BOM units. Supply an independently reviewed scene to include a standalone Viewer. A digest detects changed inputs, it does not certify their geometry.

```bash
os-optics assembly plan sequence PLAN --evidence envelopes.json --request request.json --scene scene.json --out trial
```

Pin the plan digest and evidence SHA-256 in an `opensci.sequence_request/1` request. Use `entry` set to `AUTO` or a supplied route, an ordered `installed_prefix` of completed step names, a `measurements` object and an explicit boolean `allow_reorder`. Leave reordering disabled unless authorized. Use a fresh output directory. Read the decision before using the steps. Exit 0 provides a conditional preview. Exit 2 records a blocked decision without steps or a Viewer. Exit 65 refuses stale or invalid inputs. Recompute evidence after a geometry change. The output never certifies physical fit or authorizes purchase.

For a customer light source represented only by a design point, explicitly list its item ID in the evidence array `source_anchors`. Only unpurchased CUSTOMER_LIGHT_SOURCE items qualify. They remain in the BOM. Read `unmodelled_sources` for the housings and installation paths excluded from screening. A source with a body must use its geometry instead.

Use arrays of strings for each step's `members` and `requires`. A member sharing a unit ID must map to that unit. Install all aliases of a kit in one step. Install a part with its native support or declare the support step as a direct or transitive prerequisite in `requires`. This preserves support order during reordering.

Set the supply in `units` from the design BOM. Use `native_selected` for fully selected OPENSCI lines and `native_unselected` for unselected ones. Reserve `customer_owned` for unpurchased CUSTOMER_OWNED parts. Unresolved supply, partial selection within a line and spares prevent preview.
