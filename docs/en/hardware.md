# From design to hardware

[User guide](README.md) · English · [简体中文](../zh-CN/hardware.md)

[OpenSci](https://opensci-optics.com/) supplies the parts of your optical system. The engine designs and simulates the system on your computer and plans how it is mounted. It turns the plan into a purchase list (a BOM) that your OpenSci Account quotes and orders. The plan, its preview and its drawing are made on your computer, and none of them is uploaded.

## The workflow

**Design → simulate → local assembly plan → purchase BOM → quote → order → delivery**

The BOM decides what you buy:

| You buy | The BOM lists |
| --- | --- |
| Optical components only | The `OS-OPT-*` lines of your optics |
| Optics with OpenSci mechanics | The optics plus the mounts, posts, post holders and breadboard of the plan (`OS-MECH-*`) |
| Spare units | Extra lines with `"purpose": "SPARE"` |
| A build on your own optical table | The plan's parts without the breadboard line |

OpenSci checks that every line can be supplied. It does not check whether the parts fit together: the local plan does that, and so do its checks and drawing. You assemble the system yourself.

## Connect your Account

Start at the [OpenSci website](https://opensci-optics.com/). Your Account gives you the service URL and the Agent-token setup. Set `OPENSCI_API_URL` to that URL, complete the token setup shown in your Account, and check the connection:

```bash
os-optics account status
```

You can plan and write the BOM before you have an Account. If no token is on this device, `os-optics order quote` sends nothing and keeps your BOM in its file. It prints the registration and sign-in pages of your Account and says where to save the token. Then you run the command it prints: the same BOM, review and output files as absolute paths and the same `--schema-version`, quoted for your shell (PowerShell on Windows, sh elsewhere), so it sends the same request. `OPENSCI_ACCOUNT_URL` selects another Account website. Sending the same BOM again gives the same request, so a repeated command never creates a second quote.

## Get a configuration

Plan the mounting of a saved Project on your computer, then write the purchase BOM. The plan uses the [mechanical catalog](mechanical-catalog.md) and works without a token or a network connection:

```bash
os-optics assembly plan derive project.json --out plan
os-optics assembly plan preview plan --out preview.zip
os-optics view plan
os-optics assembly plan draw plan --out drawing --locale en
os-optics assembly plan bom plan --purchase --out bom.json
```

You can also write the BOM yourself. Each line has an OpenSci part number and a quantity; `line_id` and `purpose` (`PLAN` or `SPARE`) are optional:

```json
{"schema": "opensci.commercial.part_list_submission", "schema_version": "2",
 "lines": [{"opensci_sku": "OS-OPT-...", "quantity": 2},
           {"opensci_sku": "OS-MECH-...", "quantity": 2, "purpose": "SPARE"}]}
```

Quote it:

```bash
os-optics order quote bom.json
```

By default, the command writes `bom.review.json` beside `bom.json`. Before sending the request, it checks that the location is writable even when the quote will be `ORDERABLE` and no review file will be needed. If the folder is read-only, use `--review-out FILE` to choose a writable location in an existing folder. A missing folder or an unwritable file stops the command before it sends anything (`REVIEW_OUT_UNWRITABLE`, exit 64). The review file cannot overwrite the BOM or the file you confirm (`REVIEW_OUT_COLLISION`, exit 64).

For details see [review output checks](../engine/RESULTS_AND_EXPORT.md#review-output-checks).

OpenSci reviews each line and returns one of three results.

- **Every line can be supplied** (`ORDERABLE`, exit 0). The output prints the prices and the next command, `os-optics order create RESOLUTION_ID`. When you quoted with `--api-url`, the next command repeats it, so the order goes to the same service.
- **Some lines cannot be supplied as listed** (`CHANGES_REQUIRED`, exit 1). A line may not be an orderable OpenSci product, may be temporarily unavailable, or may ask for more units than one line allows. The output lists those lines and writes `bom.review.json`. That file proposes to keep the other lines and to remove the changed ones. You can edit its decisions: for example, a smaller quantity for a line above the limit (at most that limit), or another part number. Then send it with `os-optics order quote bom.json --confirm bom.review.json`. The quote cannot be ordered until its changes are confirmed. A decision with a field of the wrong type, such as a `line_id` that is not text, is refused before anything is sent (`PART_LIST_INVALID`, exit 65).
  - The review file records the BOM it was written for. `--confirm` needs that same BOM: a review of another BOM, or a BOM file that does not exist, is refused before anything is sent (`CONFIRMATION_BOM_MISMATCH`, `INPUT_FILE_UNREADABLE`).
  - If supply changes again before you confirm, the answer is a new review, `bom.review-2.json`. Confirm it the same way, with the same BOM: `os-optics order quote bom.json --confirm bom.review-2.json`.
  - From round 3 onward, a review needs the history of earlier decisions (`earlier_decisions`). If that field is missing, the command stops before sending anything (`CONFIRMATION_NOT_POSSIBLE`, exit 65). Run `os-optics order quote bom.json` again without `--confirm` and use the new review.
  - If OpenSci stored the quote but the command could not write its review (`REVIEW_NOT_WRITTEN`, exit 73), the command prints the quote's `resolution_id`. Repeat the same command with another `--review-out FILE` to replay that quote and save the review.
- **No line can be supplied** (`BOM_NOT_ORDERABLE`, exit 67). The review file is written, nothing is stored, and you change the BOM before quoting again.

Keep the quote's `resolution_id` (lowercase UUID) and the original `line_id` of each remaining line. In
`confirmed_changes`, give one decision per changed line. Both quote commands check the fields before sending.

| Decision | Required fields | What to put in the confirmed BOM |
|---|---|---|
| `REMOVED` | `decision`, `line_id` | Omit the line. |
| `QUANTITY_CHANGED` | `decision`, `line_id`, `quantity` | Keep the line with its new positive whole quantity. |
| `SUBSTITUTED` | `decision`, `line_id`, `quantity`, `opensci_sku` | Keep the line with its replacement part number and quantity. |

Use only the listed fields. For a malformed decision, `details.decision` counts from 1 and `details.fields`
names the fields to fix. In Python or a browser, pass the original BOM and edited review as objects to
`json_api.check_bom_review(bom, review)`. A successful offline check returns the request body in
`confirmation`. The service checks availability again when you send it.

`--schema-version 1` sends the earlier part-list form to a service that does not quote BOMs yet. That form has no `purpose` and no confirmation.

## Place the order

Choose the shipping address in your OpenSci Account. Review the lines, the total and the agreement of the quote, then create the order:

```bash
os-optics order create RESOLUTION_ID
```

To use a different address, choose its ID with `os-optics account address list` and add `--address ADDRESS_ID` to `order create`. If the quote needs confirmation, review the changes first. In the command under `error.details.next_argv`, replace `BOM.json` and `REVIEW.json` with your files. For example, if you used the default review file, run

```bash
os-optics order quote bom.json --confirm bom.review.json --address ADDRESS_ID
```

The confirmation prints the next command with the same address ID. Only `order create` sends it. The review file does not store it. If the organization already placed an order, check the earlier orders with the person before using `--additional-order` to buy again.

When you specify `--api-url` or `--token-file`, keep those options as printed. They also appear in the command for adding a missing address and in the optional `feedback.command`. The token file appears by path only.

Follow the payment instructions in the order. After the transfer, report it with `os-optics order report-transfer ORDER_ID`. OpenSci confirms receipt and ships the parts.

The assembly drawing comes from your local plan (`os-optics assembly plan draw`), in English or, with `--locale zh-CN`, in Chinese, as SVG and PDF. It is never uploaded. A plan whose parts are all your own has nothing to dimension: draw then exits 65 with `DRAWING_NOTHING_TO_DIMENSION` and names the optics OpenSci can mount, while a plan with blocking findings exits 65 with `PLAN_HAS_FINDINGS`.

The retired commands `resolve`, `assembly preview`, `assembly drawing`, `view --resolution`, hosted layouts, mounting sheets and `artifacts` exit 67 with `USE_LOCAL_PLAN` and a hint. They send no request, even with a token. The service refuses `resolve-parts --mechanics derived` with `ORDER_OPTION_RETIRED`. List every part in the BOM.

Explore the platform and available products at **[opensci-optics.com](https://opensci-optics.com/)**.
