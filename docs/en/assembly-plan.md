# Local assembly plans

[User guide](README.md) · English · [简体中文](../zh-CN/assembly-plan.md)

A local assembly plan says how your Project is built on a breadboard: which mount holds each optic, on which post, in which post holder, fixed on which board hole, who supplies each part and what you buy. `os-optics assembly plan` derives, edits, checks and draws it on your computer. It needs no OpenSci Account token and makes no network connection. Its inputs are the Project, the [public optical catalog](catalog.md) and the [public mechanical catalog](mechanical-catalog.md).

The plan is checked whenever it changes. Every revision is kept, so you can reopen any of them, compare them and go back to one. When it is ready, the purchase BOM it writes is the file `os-optics order quote` sends ([Continue to hardware](hardware.md)).

## Derive a plan

```bash
os-optics catalog sync                  # or: os-optics catalog import FILE (optical and mechanical releases)
os-optics project example --kind focus > project.json
os-optics assembly plan derive project.json --out plan
```

`derive` places each catalog optic in a mount, post and holder at its design height and turns the holder towards the nearest free hole of the smallest breadboard that holds the layout. Your own components keep their design positions. The planner reserves space for known optical envelopes. When no hardware fits, the plan is still written and the findings explain why.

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

A plan made with `--from` keeps the base plan's `plan_id` and item ids; its content digest differs. A run of a Project's configurations holds each configuration's run in `RUN_DIR/configurations/<id>`, beside the `project.json` it ran: give that directory as `--run`. The whole run directory is refused as a plan's run (`RUN_HAS_CONFIGURATIONS`, exit 65), and its `details.next` names each configuration's directory, repeating the refused command's settings, `--plan-id`, `--tolerance`, `--catalog` and `--mechanical`.

You can also plan one configuration directly: `derive project.json --configuration config-1` plans that configuration's geometry (its component poses, as `project run --configuration config-1` runs it), and `--run` may then be the whole `RUN_DIR`, whose `configurations/config-1` run is bound, or that configuration's own run. An id the Project does not declare, or `--configuration` for a Project without configurations, is refused (`CONFIGURATION_UNKNOWN`, exit 65); a `RUN_DIR` that holds no completed run of that configuration is refused with `RUN_HAS_CONFIGURATIONS`.

```bash
os-optics assembly plan derive project.json --configuration config-1 --run RUN_DIR --from plan --out plan-config-1
```

A plan of one configuration records it in each revision (`bindings.project.configuration_id`), and so does a plan derived from `RUN_DIR/configurations/<id>/project.json` with `--run RUN_DIR/configurations/<id>`, the printed commands above. A derive `--from` a plan that binds the same Project keeps its configuration, as do edits and `run-optics`. The summaries of `derive`, `show`, `check` and `edit`, the `plan` of `check --json`, each `history` line, the design BOM's `plan` and the purchase BOM report's `source` state it as `configuration_id`; the purchase BOM itself, the request body `order quote` sends, does not. Plans of a Project of its own, plans of the base geometry and plans written before this field carry no `configuration_id` and reopen unchanged, with the same digests.

The printed commands come in three forms: `next` (texts for your default shell), `next_argv` (argument lists, for an Agent that runs them without a shell) and `next_commands` (one list of texts per shell, `posix` and, on Windows, `powershell`; `next_shells` says which shells the `next` texts are for). Replace only `RUN_DIR`, `NEW_PLAN_DIR_<id>`, `NEW_PLAN_DIR` and `DRAWING_DIR` by a directory of your own. In a text from `next` or `next_commands`, use a name or relative path without spaces or quotes, such as `run1` or `runs/zoom`: a placeholder can be the start of a longer argument (`RUN_DIR/configurations/config-1`), and a quoted path there does not stay one argument in Windows PowerShell. For a directory whose path has spaces, replace the placeholder inside the arguments of `next_argv` and run that list without a shell; `preview.zip` and `BOM.json` are written in the current directory. The commands name the `--catalog` and `--mechanical` files you gave and repeat the settings the plan records: the customer table (size, pitch, edge offset, thread and any specified thickness), the beam height, the board-size limit, the time limit and the optics that are still yours (`--customer-owned`; one you later set to OpenSci supply is not repeated). If a recorded setting is invalid, `next_note` identifies it and the commands that need it are omitted. `os-optics view PLAN --catalog FILE` reads the same optical catalog file for that view only, without importing it or changing the active release on this device, so the printed `view` carries the `--catalog` you gave. The PowerShell text of an argument that holds `"` (a JSON `--op`) picks its quoting by the PowerShell edition and `$PSNativeCommandArgumentPassing`, so it runs in Windows PowerShell 5.1 and in PowerShell 7; it also covers an argument that ends with `\` and has a space. When no PowerShell text exists (such an argument holds a line break), every text is for `posix` only and `next_note` says so.

## The plan directory

| Entry | Content |
| --- | --- |
| `revisions/r0001.json` ... | every revision, never changed once written |
| `plan.json` | a copy of the newest revision (the head) |
| `projects/<hash>.json` | every Project a revision is bound to |
| `mechanical/<sha256>.json` | copies of your own mechanical documents, so the plan reopens offline |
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

Every item has a stable id (`opt-1`, `mnt-1`, `pst-1`, `hld-1`, `brd-1`, `cmp-1`, `env-1`). An id is never reused: an edit that replaces a part keeps its id, and a removed part's id is retired.

## Check a plan

Each revision records the check made when it was written. `os-optics assembly plan check PLAN` checks it again with this Engine and the catalogs you have now. It leaves revisions unchanged. Use `--out FILE` to save the result. The check covers:

- the interfaces of each chain: the optic in its mount (shape, size, thickness range, clear aperture for a transmissive optic), the mount's bore against the beam at the angle and offset at which the Project's beam meets the optic (`BEAM_CLIPPED_AT_INCIDENCE`, an error, when the bore clips the beam; `OBLIQUE_CLEARANCE_UNVERIFIED`, unknown, when only an assumed clear aperture lets the beam pass; derive picks mounts by the same rule), the mount's thread on the post, the post diameter in the holder, the insertion depth and the height it closes, the holder's thread in the board;
- the layout: every holder on a board hole within its fork slot, no hole shared, nothing inside a declared envelope. When the holder's fork points at its hole but the slot does not reach it, as after a `move_optic` with `refix` `KEEP_HOLE`, the finding is `RANGE_EXCEEDED` with the optic's slot-travel `range_id`;
- placement: each part you place yourself: its body, or its origin when no geometry is known, below the board top (error); its origin outside the board (warning; a light source may stand beside it) or above the highest beam height the hardware reaches (warning);
- the layout and collision check of the plan's preview package: interference between parts, parts outside the board, the beam axis blocked by hardware;
- supply and catalogs: parts nobody supplies, optics OpenSci supplies without a mount, identities missing from the catalogs in use;
- adjustments: each degree of freedom your Project retains that the hardware does not deliver (`DOF_NOT_DELIVERED`, warning), with `details.reason`: `NO_COMPATIBLE_HARDWARE`, `HARDWARE_DID_NOT_FIT`, `SLOT_NOT_ALONG_AXIS`, or `NOT_COMBINABLE_WITH_OTHER_DOFS` when a compatible mount delivers it but none delivers it together with the optic's other retained degrees of freedom;
- optics: whether the optics run bound to the plan is still current for its Project, whether the plan mounts the base geometry of a Project with configurations, and each of your own parts whose declared optical model (`optical_models`) does not say where the beam leaves it (`DECLARED_OPTIC_BEAM_PATH_UNDEFINED`, unknown, with `details.reason` `FRAME_REQUIRED` or `PORTS_REQUIRED` and the model field to declare in `details.fields`). The plan keeps only that part's position and does not know the beam past it. Declare the model's `frame`, or a unit's `ports`, and derive again with `--from`.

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
| `set_hardware` | replaces a mount, post or holder (`opensci_sku`, OS-MECH or USER-MECH) |
| `set_fixation` | fixes a holder on another board hole (`hole: [i, j]`) |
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

## Preview, view and draw

```bash
os-optics assembly plan preview plan --out preview.zip      # the Assembly Preview Package of the plan
os-optics view plan                                         # the 3D assembly in your browser, coloured by the checks
os-optics view plan --finding f-1a2b3c4d5e6f                # frames the parts of one finding
os-optics assembly plan draw plan --out drawing             # the assembly drawing of your design (SVG and PDF)
```

The preview package (manifest `3.1`) is bound to the plan revision and its design BOM. A plan that holds your own `USER-MECH` hardware has no preview package yet: the plan checks still run on it. `draw` writes the Detailed drawing (schema `4.2`) when the layout check passes. It refuses a plan with plan-level errors or unknown findings (`PLAN_HAS_FINDINGS`, which lists them), and with `--diagnostic` writes a diagnostic sheet for a layout check that did not pass (exit 2).

Check `drawable` in the `derive` summary or the output of `check` (including `--json` and `--out`). A `READY` plan can still have no dimensions. For example, if you supply L1 in the focus example, `drawable` is false and `remedy` is `SET_SUPPLY_OPENSCI`. Only a drawable plan gets a `draw` command in the derive summary. `derive --json` returns the stored revision unchanged.

When `drawable` is false, `drawing_refusal` gives the reason code for ordinary drawing. A blocking plan finding takes precedence. If there are no dimensions, `drawing_reason` and `remedy` match the drawing error's details below. If only layout validation blocks a drawing, `diagnostic_available` is true and you can request `draw --diagnostic`.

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
| 65 | Refused due to an invalid Project or operation, missing mechanical catalog, `CONFIGURATION_NOT_SELECTED` on `run-optics`, `RUN_HAS_CONFIGURATIONS` on `--run`, `CONFIGURATION_UNKNOWN` on `derive --configuration`, or a drawing refusal (`PLAN_HAS_FINDINGS`, `DRAWING_NOTHING_TO_DIMENSION`, `PLAN_USER_HARDWARE_NOT_PROJECTABLE`, or a failed layout check without `--diagnostic`). No new revision or drawing files. Opening the plan may restore `plan.json`. |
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
