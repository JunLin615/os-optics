# The public mechanical catalog

[User guide](README.md) · English · [简体中文](../zh-CN/mechanical-catalog.md)

A local assembly plan is derived from two public catalogs. The [optical catalog](catalog.md) describes the optics. The mechanical catalog describes the OpenSci mounts, posts, post holders and breadboards (`OS-MECH-*` part numbers) that hold them. It is a public document, `opensci.public_mechanical_catalog` version `1.0`. It lists, for each part number:

- its kind and its English and Chinese names;
- the engineering facts the plan derivation reads, such as a post's diameter, length and thread, or a mount's centre height, the optic it holds and its adjustment travel;
- the basis of each fact (`DATASHEET`, `REVIEWED_REFERENCE`, `CAD_DERIVED`, `FAMILY_RULE` or `PREVIEW_ASSUMPTION`);
- simple shapes for the viewer.

It carries no price and no supplier data.

Some OpenSci part numbers are made by more than one supplier product. For these, the document gives one conservative profile, marked `CONSERVATIVE`. The profile uses the largest envelope, the smallest clear aperture and travel, and the narrowest thickness and insertion ranges. The parameters that differ between products are listed in `profile.conservative_parameters`.

## Get the catalog

`os-optics catalog sync` downloads the current optical release. When the service offers a mechanical catalog, the same command also downloads its current release, checks its SHA-256, size and content, and activates it. Check `mechanical.outcome` for the result.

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

A plan can also use hardware you own, described in a USER document. In a USER document:

- `publisher` is `USER`;
- part numbers have the form `USER-MECH-*`;
- `mechanical_version` is a short lower-case label;
- there is no `policy`;
- `content_digest` is the document's own digest.

`os-optics catalog mechanical seal FILE --out FILE` fills in `content_digest` and checks the document as `--mechanical FILE` does. It writes the document as its osc1 canonical bytes (compact JSON with sorted keys). Without `--out`, it only prints the report. It exits with 65 for an OPENSCI document or a document that is not valid once sealed, and with 64 for a file it cannot read or write. Seal the document again after each change.

A plan binds each USER document by the SHA-256 of its exact bytes. A host of the JSON API should therefore pass a USER document as its text or bytes. A document passed as a JSON object is identified by its canonical bytes, which are the bytes `seal` writes. If a plan binds other bytes of a USER document with the same `mechanical_version`, `check_assembly_plan`, `apply_assembly_plan_ops`, `assembly_plan_preview`, `assembly_plan_drawing` and `assembly_plan_bom` refuse the object with `MECHANICAL_CATALOG_INVALID` (`details.reason` `USER_DOCUMENT_BYTES_REQUIRED`) and do not rebind the plan.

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
