# The public mechanical catalog

[User guide](README.md) · English · [简体中文](../zh-CN/mechanical-catalog.md)

A local assembly plan is derived from two public catalogs. The [optical catalog](catalog.md) describes the optics. The mechanical catalog describes the OpenSci mounts, posts, post holders, fork clamps and breadboards (`OS-MECH-*` part numbers) that hold them. It is a public document, `opensci.public_mechanical_catalog` with support for versions `1.0`, `1.1`, `1.2`, `1.3` and `1.4`. It lists, for each part number:

- its kind and its English and Chinese names;
- the engineering facts the plan derivation reads, such as a post's diameter, length and thread, or a mount's centre height, the optic it holds and its adjustment travel;
- the basis of each fact (`DATASHEET`, `REVIEWED_REFERENCE`, `CAD_DERIVED`, `FAMILY_RULE` or `PREVIEW_ASSUMPTION`);
- simple shapes for the viewer.

It carries engineering and preview data without pricing.

Version `1.0` supports integrated fork bases. Version `1.1` also supports a stepped round holder and a separate `FORK_CLAMP`. The clamp carries the slot and the included fixing screw. The Engine checks the tube, shoulder, slot and board thread together. It uses both post ends, contact coverage and through depth to compute a nominal insertion range for each pair. A range based on `PREVIEW_ASSUMPTION` does not certify clamping strength.

When a part number represents multiple hardware variants, the document gives one profile marked `CONSERVATIVE`. The profile uses the largest envelope, the smallest clear aperture and travel, and the narrowest thickness and insertion ranges. The parameters that differ between products are listed in `profile.conservative_parameters`.

An axial stop sets the mounting position. When `profile.conservative_parameters` lists `seat_stop_x_mm`, the variants have no common stop. Automatic selection skips that mount (`MOUNT_SEAT_STOP_VARIES`). A manual swap reports `INTERFACE_MISMATCH` with the same rule. Use a distinct part number for each supported variant, keeping its seat, thickness range, aperture, bore depths and support geometry together. Omit the stop for a centred mount only when the centred position applies to all members.

Version `1.2` extends the engineering fields while keeping `1.0` and `1.1` readable. Supported OpenSci `1.2` releases can be synchronized or imported. For preview data such as translation stages, laser clamps, iris diaphragms, tube clamps and mount lens seats, pass a local document explicitly with `--mechanical FILE`. The stored-release path rejects those previews in version `1.2`.

Version `1.3` adds a `collision` profile to every OpenSci part. Each profile gives the quality of the evidence, the bounds in millimetres and the simplified bodies available for checking. Only `solid` parts qualify for ordinary static support selection. The Engine excludes `screen` (screening only) and `unverified` parts from that selection. A trial catalog can include restricted previews. See [assembly plans](assembly-plan.md) for the scope of the check.

If one breadboard number covers several thicknesses, `thickness_mm` gives the thickest board. The Engine uses `collision.min_thickness_mm` to check clearance beside the board, where the thinnest variant leaves the least room above the supporting surface. The top face remains at Z = 0 for every variant.

Display geometry has its own optional index, bound to the OpenSci mechanical version and SHA-256 of the exact document bytes. The mechanical catalog provides engineering facts and simple preview shapes. A translation stage's ordered axis keys define the moving bodies after `base`. The Viewer requires one complete display representation for that chain and falls back to the native preview for the entire stage if none is available. See [local assembly plans](assembly-plan.md) for Viewer behavior.

## Get the catalog

Start with `os-optics catalog mechanical list`. By default, list and show obtain the active catalog on first use and check it periodically. Status, explicit files and plan bindings remain local. To refresh immediately, use the following command.

`os-optics catalog sync` downloads the current optical release. When the service offers a mechanical catalog, the same command also downloads its current release, checks its SHA-256, size and content, and activates it. Check `mechanical.outcome` for the result.

When offered, `mechanical.assembly_catalog` describes optional [assembly choices](assembly-plan.md#compose-a-shared-board) bound to the exact optical and mechanical files. Sync checks the download and the embedded component libraries. The same commands work offline after sync. A catalog pair without matching choices still supports ordinary plans.

If the service omits the assembly choices or a refresh fails, you can still use the last verified choices for that exact optical and mechanical pair. `NOT_OFFERED` describes the service response. A verified update can supply new choices. For a saved composition that needs a superseded library, follow the [archive instructions](assembly-plan.md#compose-a-shared-board).

`os-optics catalog mechanical list --json` joins the part numbers once and maps each optional path in `assembly_catalog.choices`. The compact list and `catalog mechanical show SKU` include an `assembly` field where applicable. `catalog=ASSEMBLY` means that a part is available through the preview commands only. A part from `MECHANICAL` can also have special preview choices. Always check the selected recipe's limits. A preview cannot grant ordinary support compatibility or purchasing rights.

After a successful sync, check `mechanical.schema_version`. For `1.3`, `mechanical.collision` counts parts in each mode. Run `os-optics catalog mechanical list` to see each part's `collision_mode`. The same download supplies both mounting data and collision geometry. The Engine can solve offline without a display download or a CAD reader.

| Outcome | Meaning | Exit code for ordinary sync |
| --- | --- | --- |
| `DOWNLOADED` | The current release was stored and is now active. | 0 |
| `ALREADY_STORED` | This device already holds the current release; it is active. | 0 |
| `NOT_OFFERED` | The mechanical manifest returned HTTP 404, or the optical mirror has no mechanical route. | From the optical sync |
| `UNAVAILABLE` | The manifest returned another 4xx response, or the connection failed, timed out or returned a server error. A notice on stderr names the active release that stays in use. | From the optical sync |
| `FAILED` | The manifest or file was invalid, verification failed or the service refused a listed file with a 4xx response. | 1 |

To restore a plan, use the version in `MECHANICAL_CATALOG_NOT_AVAILABLE`. For example, if the plan needs `m1.0123456789ab`, run the following command.

```bash
os-optics catalog sync --mechanical-release m1.0123456789ab
```

An explicit mechanical release skips the optional display index. Use the Viewer to fetch display geometry when needed.

The manifest must still list the requested release. The command stores it alongside other releases and activates it only if there is no active mechanical release. It checks the active optical file and fetches the same version again if the file is damaged. On a new device it also downloads the current optical release. In the response, compare the requested `mechanical.mechanical_version` with the default `mechanical.active`. If the command cannot fetch or verify the named release, it exits with 1. You can combine the option with the optical `--release VERSION`. An optical request alone leaves the mechanical store unchanged.

For a static mirror, set `OPENSCI_MECHANICAL_CATALOG_URL` to the mechanical manifest's HTTPS URL. Its `release_path_template` starts at the site's root and contains `{mechanical_version}` once. A manifest at `https://example.org/parts/manifest.json` can use `/parts/releases/{mechanical_version}.json`. An optical mirror's file URL alone causes no mechanical request. Plain HTTP works only on the local machine.

A computer that cannot reach the service imports a release from a file. The command recognises a mechanical document by its schema:

```bash
os-optics catalog import public_mechanical_catalog.json
```

These commands also report the mechanical catalog in their `mechanical` block:

- `catalog status` shows the active and stored releases, without using the network;
- `catalog check` asks the service for its current release;
- `catalog verify` re-checks every stored file, and exits with 66 when one is damaged.

Releases are stored in the catalog store, under `mechanical/` in `OPENSCI_CATALOG_DIR`. A release is written once and is never replaced by different bytes. None of these commands needs a token.

## Use your own hardware

Version `1.4` extends USER `1.2` documents. Use `THREAD_ADAPTER` for modeled thread conversions and `DETECTOR_ADAPTER` for detector mounting plates. Choose `ADAPTER` for other adapters or `OTHER` for unmodeled hardware such as a cable clip. Both generic kinds carry the common names, single profile, color and visual primitives. Leave `basis` empty. Inspect them with `catalog mechanical list --kind ADAPTER` or `--kind OTHER`. They supply no interface facts for automatic placement. Collision profiles remain specific to OpenSci `1.3`.

A plan can also use hardware you own, described in a USER document. In a USER document:

- `publisher` is `USER`;
- part numbers have the form `USER-MECH-*`;
- `mechanical_version` is a short lower-case label;
- there is no `policy`;
- `content_digest` is the document's own digest.

`os-optics catalog mechanical seal FILE --out FILE` fills in `content_digest` and checks the document as `--mechanical FILE` does. It writes the document as its osc1 canonical bytes (compact JSON with sorted keys). Without `--out`, it only prints the report. It exits with 65 for an OPENSCI document or a document that is not valid once sealed, and with 64 for a file it cannot read or write. Seal the document again after each change.

A plan binds each USER document by the SHA-256 of its exact bytes. A host of the JSON API should therefore pass a USER document as its text or bytes. A document passed as a JSON object is identified by its canonical bytes, which are the bytes `seal` writes. If a plan binds other bytes of a USER document with the same `mechanical_version`, `check_assembly_plan`, `apply_assembly_plan_ops`, `assembly_plan_preview` and `assembly_plan_drawing` refuse the object with `MECHANICAL_CATALOG_INVALID` (`details.reason` `USER_DOCUMENT_BYTES_REQUIRED`) and do not rebind the plan.

Pass it with `--mechanical FILE`. The option can be repeated: at most one OPENSCI document and eight USER documents can be used, and they must not describe the same part number twice. You can also name the files in `OS_OPTICS_MECHANICAL_CATALOG`, separated by the system path separator (`;` on Windows, `:` elsewhere).

A command uses the documents in this order:

1. the `--mechanical FILE` documents;
2. otherwise, the documents named by `OS_OPTICS_MECHANICAL_CATALOG`;
3. for a plan, the OPENSCI release the plan was derived with, together with the plan's own copies of its USER documents;
4. otherwise, the active stored release.

Documents you name replace only those of the same publisher. If you name only USER documents, a plan command, including `assembly plan derive --from PLAN`, keeps the OPENSCI release the plan binds. If you name only an OPENSCI document, the plan keeps its own copies of its USER documents.

A plan therefore reopens offline.

## Browse the catalog

```bash
os-optics catalog mechanical list --kind MOUNT
os-optics catalog mechanical list --holds-size 25.4
os-optics catalog mechanical show OS-MECH-...
os-optics catalog mechanical status
```

The commands work as follows:

- `list` prints one entry per part number, with its kind, name, key facts, profile and publisher. With `--json`, it prints the identity documents in full.
- `show` prints one identity document. It exits with 1 for an unknown part number.
- `status` names the documents in effect and the stored releases.

Without any document, these commands exit with 65 (`list` and `show`) or 1 (`status`), and the output says how to get one.

The explicit local 1.2 projection adds `LENS_TUBE` and `TUBE_CLAMP` for [tube trials](assembly-plan.md). A removable stud and a compatible upper tapped hole must both be evidenced. A marked depth does not certify effective thread depth. The tube clamp's M4 through screw and the coaxial M6 tapped port occupy one location. The fork alone claims a board hole. The projection can include contact envelopes for the holder knob, tool and fork arm.

Schema 1.2 supports `TRANSLATION_STAGE` as an explicit local preview. List shows the ordered axis keys, unsigned guide axes, travel per axis and output face summary. Show includes the reference output origin and the separate base counterbore, output tap and auxiliary hole arrays. The preview records no mechanical zero, signed limits or resolution.

A Z-only lift uses the same identity kind with the body chain `base → Z`. Its base uses four through holes with a clearance diameter. Each output tap carries its own thread and UV centre. The nominal travel and output origin describe the total stroke and the reference geometry respectively.

```bash
os-optics catalog mechanical list --kind TRANSLATION_STAGE --mechanical ./mechanical.json
os-optics catalog mechanical show STAGE_SKU --mechanical ./mechanical.json
```
