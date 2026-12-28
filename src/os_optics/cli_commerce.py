"""OpenSci Account, purchase BOM, Order and feedback commands.

Legacy hosted design commands report USE_LOCAL_PLAN locally, without reading credentials or sending requests.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, NamedTuple

API_REFUSED = 67
SERVICE_UNAVAILABLE = 69
NOT_YET_AVAILABLE = 75
NOT_AUTHORIZED = 77
NOT_CONFIGURED = 78
USAGE_ERROR = 64
LOCAL_INPUT_ERROR = 65
MANAGE_SCOPE = "account:token:manage"
LOCALE_CHOICES = ("zh-CN", "en")
PROFILE_CHOICES = ("agent", "review")
#: The order options of the command line (lower case; the service names them in upper case).
MECHANICS_CHOICES = ("none", "derived")
PLATFORM_CHOICES = ("none", "breadboard")
ASSEMBLY_CHOICES = ("customer", "opensci")
MECHANICAL_KIND_CHOICES = ("MOUNT", "POST", "POST_HOLDER", "BREADBOARD")
DEFAULT_LIFETIME_HOURS = 168
TOKEN_LIFECYCLES = ("single-use", "time-limited", "permanent")
HTTP_SERVER_ERROR = 500
#: ``order quote``: the review needs changes confirmed before ordering (the review file is written).
QUOTE_CHANGES_REQUIRED = 1
#: ``order quote``: the request was sent and answered, but the review file could not be written (sysexits
#: ``EX_CANTCREAT``); the output names the stored quote, and the same command with another ``--review-out`` replays it.
QUOTE_REVIEW_NOT_WRITTEN = 73
#: ``review_error.code`` of that answer.
REVIEW_NOT_WRITTEN = "REVIEW_NOT_WRITTEN"
BOM_SCHEMA_VERSION_CHOICES = ("2", "1")
REVIEW_SUFFIX = ".review.json"
#: ``order quote``: an input file that cannot be read (``details.argument`` / ``details.reason``; exit 64).
INPUT_FILE_UNREADABLE = "INPUT_FILE_UNREADABLE"
#: The options of ``order quote`` that the command to resume with after sign-in repeats, in this order after the BOM,
#: and the ones it leaves out (a new option must be added to one of the two: test_token_handoff). The sign-in handoff
#: happens only when no ``--token-file`` was given (a named file that cannot be read is ``TOKEN_FILE_UNREADABLE``), and
#: the resumed command reads the newly issued token from the handoff's ``token_file``.
RESUME_PRESERVED = ("--schema-version", "--confirm", "--review-out", "--address", "--api-url", "--json")
RESUME_EXCLUDED = ("--help", "--token-file")
#: The options of ``order quote`` that its next commands (the confirmation and ``order create``) repeat, in this order:
#: the service and the token file the quote was given go on together, so the confirmation and the Order are sent to
#: the service that quoted, with the same token (the file by its path, never its contents).
NEXT_PRESERVED = ("--schema-version", "--confirm", "--review-out", "--address", "--api-url", "--token-file", "--json")
#: The input a printed command leaves out when ``--token-file`` was given a value that has the form of a token (the
#: value is never printed, not even as a path: ``credentials.read_token_file``).
TOKEN_FILE_WITHHELD = ("The --token-file value has the form of a token and is not repeated: write the token to a file "
                       "and give that file with --token-file.")
#: The local command that replaces each command the BOM-only service retired (the refusal's ``hint``).
RETIRED_HINTS = {
    "resolve": "Ordering from a Project run is retired. Plan locally and buy the parts: os-optics assembly plan derive "
               "PROJECT.json --out PLAN; os-optics assembly plan bom PLAN --purchase --out BOM.json; os-optics order quote "
               "BOM.json.",
    "mechanics": "OpenSci no longer selects mounts for a part list: derive the chains locally (assembly plan derive) and "
                 "list the mounts, posts and holders as lines.",
    "preview": "Hosted assembly previews are retired: os-optics assembly plan preview PLAN --out preview.zip, then "
               "os-optics view PLAN.",
    "drawing": "Hosted assembly details are retired: os-optics assembly plan draw PLAN --out DIR.",
    "layout": "Optical layout drawings are no longer delivered: the local assembly drawing (assembly plan draw) replaces "
              "them.",
    "mounting-sheet": "Mounting sheets are no longer delivered: os-optics assembly plan show PLAN lists every support "
                      "chain.",
    "artifacts": "Uploaded assembly artifacts are retired: drawings stay on your machine.",
    "order-design": "Design resolutions can no longer be ordered. Plan locally and buy the parts: os-optics assembly plan "
                    "bom PLAN --purchase --out BOM.json; os-optics order quote BOM.json.",
}
#: The help sentence of a command the BOM-only service retired.
RETIRED_NOTE = "Retired. This command exits 67 without contacting OpenSci. "
QUOTE_REPEAT_NOTE = "Sending the same BOM again gives the same request, so a repeated command never creates a second quote."

#: Anything shaped like an Account token (usage errors echo the command line; a token typed there is not repeated).
TOKEN_SHAPED = re.compile(r"oat_[0-9A-Za-z]{8,}(?:_[0-9A-Za-z]*)?")

COMMERCE_EXIT_HELP = (
    "exit codes: 0 = done, 64 = usage error / unwritable file, 65 = a local input or a delivery that is not usable "
    "(JSON error on stdout), 67 = refused by the OpenSci service, 69 = the service is unreachable or unavailable, or "
    "asks you to send the request again later (recovery RETRY_LATER: busy or a rate limit; wait retry_after_seconds), "
    "75 = not available yet (e.g. the Assembly Detail before OpenSci has confirmed the payment), 77 = no token, or a "
    "token that is expired, revoked or lacks the needed scope, 78 = OPENSCI_API_URL is not set or not usable; every "
    "error is printed as JSON with its 'recovery'"
)
CONNECTION_HELP = (
    "The OpenSci service is OPENSCI_API_URL (or --api-url). The Account token comes from --token-file, else "
    "OPENSCI_TOKEN, else OPENSCI_TOKEN_FILE, else ~/.opensci/token."
)
ACCOUNT_DESCRIPTION = (
    "Your OpenSci Account token on this device. 'status' shows the token in use; 'token create' issues a token for "
    "your Agent with the Account owner credential (a token that carries account:token:manage), for example 'token "
    "create --profile agent --save --token-file OWNER_CREDENTIAL_FILE': '--profile agent' carries every customer "
    "commercial scope, '--profile review' quotes parts and reads Orders. "
    "Choose --lifecycle single-use (one successful new Order; the token can still read and track afterwards), "
    "time-limited (default, up to 30 days) or permanent (no expiry, revocable; needs a permanent issuer). "
    "'--save' writes the new token to ~/.opensci/token (or PATH), readable only by you, and does not print it; without "
    "'--save' it is printed once. 'token rotate --issuer-token-file OWNER_CREDENTIAL_FILE' replaces the token in use "
    "with a new one issued by the owner credential; 'logout' revokes the token in use and deletes its token file. "
    + CONNECTION_HELP
)
PARTS_DESCRIPTION = (
    "Price the listed parts in PARTS.json with the version-1 request body. Each line has line_id, opensci_sku and "
    "quantity. The default mechanical_supply is NONE. The BOM-only service refuses DERIVED and mounting entries "
    "(ORDER_OPTION_RETIRED). Use --mechanics none to omit mounting entries. For a purchase BOM with line review, "
    "use 'os-optics order quote BOM.json'. " + CONNECTION_HELP
)
PRODUCTS_DESCRIPTION = (
    "OpenSci's mechanical products, the part numbers a part list ('resolve-parts') may name besides catalog optics: "
    "mounts, posts, post holders and breadboards (OS-MECH-*), sorted by part number, with their names (en / zh-CN) and "
    "facts -- a mount's centre height, the optic it holds, its adjustment axes and post thread; a post's length, "
    "diameter and thread; a breadboard's size, hole pitch and thread. --kind lists one kind; --json prints the "
    "service's document (default: one line per product). Prices come with a resolution. " + CONNECTION_HELP
)
RESOLUTION_DESCRIPTION = (
    "Read a commercial resolution: 'show RESOLUTION_ID' prints the order options (order_options), the Customer Purchase "
    "BOM with its prices, how each retained degree of freedom is provided, the breadboard when there is one, the "
    "optical-axis height (frame.optic_axis_heights) and the configuration notes; with --locale zh-CN or en the resolution presented for people, with the optical-axis height "
    "and the height to set up each of your own components at. " + CONNECTION_HELP
)
ADDRESS_DESCRIPTION = (
    "Your organization's shipping addresses (mainland China). 'list' shows them, the default first (a token with "
    "commercial:order:place or commercial:order:read); 'add' adds one (commercial:order:place): the recipient, an "
    "11-digit mobile number, the province (in Chinese, e.g. 广东省), city, district and street address, optionally the "
    "postal code and a label; the first address becomes the default, --default makes this one the default. Editing "
    "and deleting addresses is done on the OpenSci Account website. " + CONNECTION_HELP
)
QUOTE_DESCRIPTION = (
    "Quote a purchase BOM: BOM.json is {\"schema\": \"opensci.commercial.part_list_submission\", \"schema_version\": "
    "\"2\", \"lines\": [{\"line_id\": \"L1\", \"opensci_sku\": \"OS-OPT-...\", \"quantity\": 2, \"purpose\": \"PLAN\"}, "
    "...]} -- OpenSci part numbers (optics OS-OPT-*, mounts, posts, post holders and breadboards OS-MECH-*) and quantities, "
    "as 'os-optics assembly plan bom PLAN --purchase --out BOM.json' writes it or written by hand (line_id and purpose "
    "PLAN|SPARE are optional). OpenSci checks that every line can be supplied now (never whether the parts fit together) "
    "and prices the lines that can. Every line orderable: prints the quote and the next command, 'os-optics order create "
    "RESOLUTION_ID' (exit 0). Some lines not suppliable as listed (NOT_ORDERABLE, TEMPORARILY_UNAVAILABLE, ABOVE_LIMIT): "
    "prints the changed lines and writes the review file (default BOM.review.json beside the BOM, or --review-out) with a "
    "proposed confirmation that keeps the other lines and removes the changed ones; edit its decisions if the person wants "
    "(QUANTITY_CHANGED with a quantity for an ABOVE_LIMIT line, SUBSTITUTED with another part number and quantity, REMOVED) "
    "and send it with 'order quote BOM.json --confirm REVIEW.json' (exit 1 until then; the quote cannot be ordered before "
    "its changes are confirmed). --confirm needs the same BOM. A different BOM (CONFIRMATION_BOM_MISMATCH) or a missing "
    "file (INPUT_FILE_UNREADABLE) stops the command before it sends anything. A review needs bom_request_sha256 and "
    "round. From round 3 onward it also needs earlier_decisions. If a required field is missing "
    "(CONFIRMATION_NOT_POSSIBLE), quote the BOM again without --confirm. If supply changed again, the confirmation "
    "is answered with a new review (the second one is BOM.review-2.json, and so on), "
    "confirmed the same way with the same BOM. No line suppliable: BOM_NOT_ORDERABLE, the review file is written, nothing "
    "is stored. A BOM with confirmed_changes keeps the lowercase resolution UUID and the surviving line ids. "
    "Use one decision per changed line. REMOVED takes only decision and line_id. QUANTITY_CHANGED adds quantity "
    "(a whole number of at least 1). SUBSTITUTED adds both quantity and opensci_sku. Wrong fields are PART_LIST_INVALID "
    "(details.decision, details.fields), and decisions that do not resolve the reviewed lines, a quantity above an "
    "ABOVE_LIMIT line's limit included, are CONFIRMATION_INCONSISTENT (details.problems). The review file is "
    "never written over the BOM or the --confirm file, nor through a temporary name that is one of them "
    "(REVIEW_OUT_COLLISION), and a review output whose directory is missing or that cannot be created is refused "
    "(REVIEW_OUT_UNWRITABLE). Both checks run before sending. The default review location must be writable even when "
    "the quote is ORDERABLE and no review file is needed. Otherwise choose another location with --review-out FILE. "
    "Without a token nothing is "
    "sent: the output names the Account registration and sign-in pages and the token file, and the command to resume "
    "with (details.handoff.resume_command, quoted for every shell in resume_shells -- sh, and on Windows also "
    "PowerShell, with paths written with / there; resume_commands has the text for each shell when one text cannot "
    "serve both -- and resume_argv, the same as an argument list): the same BOM, review and output files as absolute "
    "paths, the same --schema-version and --json, so it sends the same request; repeating it never creates a second "
    "quote. The next_command of a review, and the 'order create' next_command of an orderable quote, are printed the "
    "same way (next_shells, next_commands, next_argv) and repeat --api-url and --token-file when they were given (the "
    "token file by its path, never its contents), so the confirmation and the Order go to the service that quoted, with "
    "the same token; a token from OPENSCI_TOKEN, OPENSCI_TOKEN_FILE or ~/.opensci/token is found the same way again. "
    "If you give --address, the printed commands keep the address ID through sign-in and each confirmation. "
    "Only 'order create' sends it. The review file does not store it. "
    "--schema-version 1 sends "
    "the earlier part-list body for a service before BOM-only ordering (line ids filled in, no purpose, no confirmation). "
    + CONNECTION_HELP
)
QUOTE_EXIT_HELP = (
    "exit codes: 0 = every line orderable, 1 = changes to confirm (review file written), 64 = usage error, unreadable "
    "file (INPUT_FILE_UNREADABLE), a review output that is an input (REVIEW_OUT_COLLISION) or cannot be created "
    "(REVIEW_OUT_UNWRITABLE); nothing sent, "
    "65 = BOM or confirmation refused locally, e.g. a review of another BOM (nothing sent), 67 = refused by the OpenSci "
    "service (BOM_NOT_ORDERABLE writes "
    "the review file), 69 = the service is unreachable or unavailable, 73 = the request was sent and answered but the "
    "review file could not be written (REVIEW_NOT_WRITTEN in review_error). For a stored quote the command prints its "
    "resolution_id. Run the same command with another --review-out to replay it. 77 = no token (see the handoff), "
    "78 = OPENSCI_API_URL "
    "is not set or not usable"
)
ORDER_DESCRIPTION = (
    "Orders of a resolution. 'quote BOM.json' quotes a purchase BOM with OpenSci's line review (see 'order quote --help'). "
    "'create' creates the Order directly: the token (commercial:order:place) authorizes it. "
    "It ships to --address ADDRESS_ID ('account address list') or, without it, to the default address; with no "
    "address at all it is refused (recovery ADD_SHIPPING_ADDRESS: 'account address add'). "
    "The address and feedback commands keep --api-url and --token-file. For BOM_CHANGES_UNCONFIRMED, replace "
    "BOM.json and REVIEW.json in error.details.next_argv with the original files. Confirmation carries --address "
    "to the printed 'order create' command. "
    "When the organization already has an Order of the same design or part list (the resolution's design_orders), "
    "'create' is "
    "refused with DESIGN_ALREADY_ORDERED (recovery CONFIRM_ADDITIONAL_ORDER): show the person those Orders and only if "
    "they want to buy the design again run it with --additional-order (its hint names the command with the same "
    "--api-url, --token-file and --address when they were given). "
    "A single-use ordering token is spent only when a new Order succeeds; retrying the same idempotent request "
    "returns that Order, and the token can still read and track Orders. "
    "The Order fixes the lines, prices and total and returns its Order Number, quotation, agreement and corporate "
    "bank-transfer instructions; present them to the customer. Its output also names the 'feedback submit' command "
    "for sending OpenSci feedback about ordering (optional). 'report-transfer' reports that the customer made the "
    "bank transfer: run it only after the person who paid says it was made. OpenSci then confirms receipt. When OpenSci could not match the transfer and reopened the "
    "payment (state AWAITING_TRANSFER again), run it again after the next transfer: it is recorded as a new report. "
    "'withdraw' withdraws an Order while it is unpaid and no "
    "transfer was reported, only when the person asks (to change a design after ordering: withdraw, run the design "
    "again, order again); the Order and its data are deleted, so tell the person it was withdrawn. After a reported "
    "transfer or a payment it is refused (ORDER_NOT_WITHDRAWABLE): the person contacts OpenSci. A quote with changed "
    "lines is refused until they are confirmed (BOM_CHANGES_UNCONFIRMED: 'order quote BOM.json --confirm REVIEW.json'; "
    "its hint names the command with the same --api-url and --token-file when they were given); "
    "a design resolution can no longer be ordered from the BOM-only service (ORDERING_BASIS_RETIRED). " + CONNECTION_HELP
)
FEEDBACK_CATEGORY_CHOICES = ("PROBLEM", "FEATURE_REQUEST", "DOCUMENTATION")
FEEDBACK_DESCRIPTION = (
    "Send feedback to OpenSci: a problem you met while doing what the user needed (PROBLEM), a feature the user or you "
    "would need (FEATURE_REQUEST), or documentation that was missing or wrong (DOCUMENTATION). Needs an OpenSci Account "
    "token (Agent or Review profile). One problem or suggestion per submission: --summary is one line (5 to 200 "
    "characters); --details or --details-file (UTF-8; '-' reads standard input) says what the user needed, the commands "
    "you ran, what happened and what you expected (1 to 8000 characters). The engine version, the Python runtime and the "
    "active local catalog release are added; --error-code, --request-id, --resolution-id, --order-id, --command, --agent "
    "(default: OPENSCI_AGENT_NAME) and --locale add context. Include no tokens, passwords, payment data or personal data "
    "beyond what the problem needs (text holding an Account token is refused before sending). Tell the user what you "
    "sent. Limits: 10 submissions per token per hour and 50 per organization per day; above them the service answers "
    "FEEDBACK_RATE_LIMITED (exit 69, recovery RETRY_LATER, retry_after_seconds). Prints the receipt: feedback_id, "
    "received_at, status RECEIVED; sending the same feedback again returns the same receipt (replayed: true). "
    + CONNECTION_HELP
)
ARTIFACT_ROLES = ("DRAWING_PDF", "DRAWING_SVG", "DRAWING_RESULT", "DRAWING_MANIFEST", "VALIDATION_RESULT")


class ArgumentParser(argparse.ArgumentParser):
    """``argparse.ArgumentParser`` whose usage errors exit with the documented usage-error code (64, not argparse's 2,
    which is UNKNOWN here) and never repeat an Account token typed on the command line."""

    def error(self, message: str) -> Any:
        self.print_usage(sys.stderr)
        self.exit(USAGE_ERROR, f"{self.prog}: error: {TOKEN_SHAPED.sub('oat_<redacted>', message)}\n")


def _out(doc: Any) -> None:
    print(json.dumps(doc, indent=2, ensure_ascii=True))


def exit_code_for(error: Any) -> int:
    """The exit code of an ``OpenSciApiError``."""

    from .client import (
        LocalInputError,
        OpenSciConfigurationError,
        OpenSciConnectionError,
        ProtectedContentError,
        Recovery,
    )

    token_recovery = (Recovery.PROVIDE_TOKEN, Recovery.REQUEST_NEW_TOKEN, Recovery.REQUEST_SCOPE)
    if isinstance(error, OpenSciConfigurationError):
        return NOT_AUTHORIZED if error.recovery in token_recovery else NOT_CONFIGURED
    if isinstance(error, OpenSciConnectionError):
        return SERVICE_UNAVAILABLE
    if isinstance(error, (LocalInputError, ProtectedContentError)):
        return LOCAL_INPUT_ERROR
    if error.recovery in (Recovery.WAIT_FOR_PAYMENT_CONFIRMATION, Recovery.CREATE_ORDER_FIRST):
        return NOT_YET_AVAILABLE
    if error.recovery in token_recovery or error.family == "UNAUTHENTICATED":
        return NOT_AUTHORIZED
    if error.recovery in (Recovery.RETRY, Recovery.RETRY_LATER) or (
            error.http_status is not None and error.http_status >= HTTP_SERVER_ERROR):
        return SERVICE_UNAVAILABLE
    return API_REFUSED


def _error(error: Any, *, kept: str | None = None, repeat_note: str | None = None) -> int:
    """The JSON error document on stdout and its exit code; a ``TOKEN_MISSING`` refusal also prints its handoff
    (``details.handoff``: how to register or sign in, where to save the token, the command to resume with) on stderr."""

    from .client.credentials import handoff_text
    from .client.errors import TOKEN_MISSING

    _out({"status": "ERROR", "error": error.as_dict()})
    handoff = error.details.get("handoff") if error.code == TOKEN_MISSING else None
    if isinstance(handoff, dict):
        sys.stderr.write(handoff_text(handoff, kept=kept, repeat_note=repeat_note))
    return exit_code_for(error)


def _client(args: argparse.Namespace, token_file: str | None = None) -> Any:
    from .client import OpenSciClient

    path = token_file if token_file is not None else getattr(args, "token_file", None)
    return OpenSciClient.from_environment(Path(path) if path else None, api_url=getattr(args, "api_url", None))


def _retired(hint: str) -> Any:
    """Keep older command lines useful without opening the design or contacting a service."""

    def run(args: argparse.Namespace) -> int:
        from .client import OpenSciApiError, Recovery

        code = "ORDERING_BASIS_RETIRED" if hint == "resolve" else "ROUTE_RETIRED"
        error = OpenSciApiError(code, "Hosted design operations are retired.", family="GONE",
                                recovery=Recovery.USE_LOCAL_PLAN)
        error.local_hint = RETIRED_HINTS[hint]
        return _error(error)

    return run


def _guarded(work: Any) -> Any:
    """Run a command body; every client error becomes the JSON error document and its exit code."""

    def handler(args: argparse.Namespace) -> int:
        from .assembly import AssemblyPreviewPackageError
        from .assembly_drawing import AssemblyDrawingError
        from .client import OpenSciApiError

        try:
            return work(args)
        except OpenSciApiError as exc:
            return _error(exc)
        except AssemblyDrawingError as exc:
            _out({"status": "ERROR", "error": exc.as_dict()})
            return LOCAL_INPUT_ERROR
        except AssemblyPreviewPackageError as exc:
            _out({"status": "ERROR", "error": {"code": "ASSEMBLY_PACKAGE_INVALID", "problems": list(exc.problems)}})
            return LOCAL_INPUT_ERROR
        except (FileExistsError, IsADirectoryError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return USAGE_ERROR
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return USAGE_ERROR
        except OSError as exc:
            print(f"error: cannot read or write a file: {type(exc).__name__}: {exc.strerror or exc}", file=sys.stderr)
            return USAGE_ERROR

    return handler


# ------------------------------------------------------------------------------------------ account


def _credential_doc(token: Any) -> dict[str, Any]:
    return {"token_id": token.token_id, "source": token.source, "path": str(token.path) if token.path else None}


def _account_status(args: argparse.Namespace) -> int:
    client = _client(args)
    _out({"api_url": client.api_url, "credential": _credential_doc(client.token), "token": client.token_status()})
    return 0


def _token_create(args: argparse.Namespace) -> int:
    from .client import default_token_file, save_token_file

    client = _client(args)
    target = None
    if args.save is not None:
        target = Path(args.save).expanduser() if args.save else default_token_file()
        if client.token.path is not None and target.resolve() == client.token.path.resolve():
            print("error: the token in use was read from this file; save the new token to another file, or use "
                  "'os-optics account token rotate'", file=sys.stderr)
            return USAGE_ERROR
        if target.exists() and not args.overwrite:
            print(f"error: {target} already exists (add --overwrite to replace it)", file=sys.stderr)
            return USAGE_ERROR
    issued = client.issue_token(profile=args.profile, scopes=args.scopes, lifetime_hours=args.lifetime_hours,
                                label=args.label, lifecycle=args.lifecycle.replace("-", "_").upper())
    doc: dict[str, Any] = {"status": "ISSUED", "token": issued.status}
    if issued.credential is None:
        doc["credential"] = None
        doc["notice"] = "This request repeated an earlier issuance; its token is shown only at first issuance."
    elif target is not None:
        try:
            doc["saved_to"] = str(save_token_file(issued.credential, target, overwrite=args.overwrite))
        except OSError as exc:  # issued but not stored: show it once rather than lose it
            doc["credential"] = issued.credential.reveal()
            doc["notice"] = (f"The token could not be written to {target} ({type(exc).__name__}). It is shown only now "
                             "and OpenSci keeps no copy: store it, or revoke it with 'account token revoke'.")
    else:
        doc["credential"] = issued.credential.reveal()
        doc["notice"] = ("This token is shown only now and OpenSci keeps no copy: store it (e.g. in a token file for "
                         "OPENSCI_TOKEN_FILE). Next time use --save to write it without printing it.")
    _out(doc)
    return 0


def _token_list(args: argparse.Namespace) -> int:
    _out(_client(args).tokens())
    return 0


def _token_revoke(args: argparse.Namespace) -> int:
    _out(_client(args).revoke_token(args.token_id))
    return 0


def _token_rotate(args: argparse.Namespace) -> int:
    from .client import OpenSciApiError, Recovery, save_token_file

    current = _client(args)
    status = current.token_status()
    scopes = list(status.get("scopes") or [])
    if MANAGE_SCOPE in scopes:
        return _error(OpenSciApiError(
            "TOKEN_NOT_ROTATABLE", f"a token carrying {MANAGE_SCOPE} is replaced from your OpenSci Account",
            family="REJECTED", details={"token_id": current.token.token_id}, recovery=Recovery.REQUEST_NEW_TOKEN))
    issuer = _client(args, token_file=args.issuer_token_file)
    issued = issuer.issue_token(scopes=scopes, lifetime_hours=args.lifetime_hours, label=status.get("label"),
                                lifecycle=status.get("lifecycle", "TIME_LIMITED"))
    if issued.credential is None:
        return _error(OpenSciApiError("TOKEN_NOT_ISSUED", "the service returned no new token", family="SERVER_ERROR",
                                      recovery=Recovery.RETRY))
    doc: dict[str, Any] = {"status": "ROTATED", "token": issued.status, "previous_token_id": current.token.token_id}
    if current.token.path is not None:
        doc["saved_to"] = str(save_token_file(issued.credential, current.token.path, overwrite=True))
    else:
        doc["credential"] = issued.credential.reveal()
        doc["notice"] = (f"The previous token came from {current.token.source}: replace it there with this token, which "
                         "is shown only now.")
    try:
        doc["previous_token"] = current.revoke_current_token()
    except OpenSciApiError as exc:
        doc["previous_token"] = None
        doc["previous_token_error"] = exc.as_dict()
    _out(doc)
    return 0


def _address(args: argparse.Namespace) -> int:
    client = _client(args)
    if args.address_command == "list":
        _out(client.addresses())
    else:
        _out(client.add_address(recipient_name=args.recipient, mobile_phone=args.phone, province=args.province,
                                city=args.city, district=args.district, street_address=args.street,
                                postal_code=args.postal_code, label=args.label, make_default=args.default))
    return 0


def _logout(args: argparse.Namespace) -> int:
    from .client import OpenSciApiError, remove_token_file

    client = _client(args)
    doc: dict[str, Any] = {"status": "LOGGED_OUT", "token_id": client.token.token_id}
    try:
        doc["token"] = client.revoke_current_token()
    except OpenSciApiError as exc:
        if exc.family != "UNAUTHENTICATED":  # an already expired / revoked token is logged out all the same
            return _error(exc)
        doc["token"] = None
    path = client.token.path
    doc["removed_token_file"] = str(path) if path is not None and remove_token_file(path) else None
    if path is None:
        doc["notice"] = f"The token came from {client.token.source}; remove it from there."
    _out(doc)
    return 0


# ------------------------------------------------------------------------------------------ resolution / order


def _local_refusal(error: Any) -> int:
    """A combination of options refused before anything is sent: the JSON error (the service's code) and exit 64."""

    _out({"status": "ERROR", "error": error.as_dict()})
    return USAGE_ERROR


def _read_json_file(path: str, what: str) -> Any:
    try:
        return json.loads(Path(path).read_bytes())
    except UnicodeDecodeError:
        raise ValueError(f"{what} {path} is not UTF-8 text") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"{what} {path} is not JSON: {exc.msg} (line {exc.lineno})") from None


def _resolve_parts(args: argparse.Namespace) -> int:
    document = _read_json_file(args.parts, "the part list")
    mechanics = args.mechanics.upper() if args.mechanics else None
    from .client import OpenSciApiError
    from .client.errors import RETIREMENT_CODES

    try:
        _out(_client(args).submit_part_list(document, mechanical_supply=mechanics))
    except OpenSciApiError as exc:
        if exc.code in RETIREMENT_CODES:
            exc.local_hint = RETIRED_HINTS["mechanics"]
        raise
    return 0


def _fact_text(value: Any) -> str:
    if isinstance(value, list):
        return "/".join(str(v) for v in value) if value else "none"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _products(args: argparse.Namespace) -> int:
    document = _client(args).mechanical_products(kind=args.kind)
    if args.json:
        _out(document)
        return 0
    products = document.get("products", []) if isinstance(document, dict) else []
    name_field = "display_name_zh_cn" if args.locale == "zh-CN" else "display_name"
    for product in products:
        if not isinstance(product, dict):
            continue
        facts = product.get("facts") if isinstance(product.get("facts"), dict) else {}
        name = product.get(name_field) or product.get("display_name") or ""
        print("  ".join(part for part in (str(product.get("opensci_sku", "")), str(product.get("kind", "")), str(name),
                                          ", ".join(f"{k}={_fact_text(v)}" for k, v in facts.items())) if part))
    if isinstance(document, dict) and document.get("catalog_version"):
        print(f"({len(products)} products, catalog {document['catalog_version']}; --json for the full document)")
    return 0


def _spare(value: str) -> tuple[str, int]:
    """One ``--spare SKU=N`` argument."""

    sku, _, count = value.partition("=")
    try:
        number = int(count)
    except ValueError:
        number = 0
    if not sku or number < 1:
        raise argparse.ArgumentTypeError(f"takes SKU=N with N >= 1, got {value!r}")
    return sku, number


def _resolution_show(args: argparse.Namespace) -> int:
    client = _client(args)
    if args.locale:
        _out(client.resolution_presentation(args.resolution_id, locale=args.locale))
    else:
        _out(client.resolution(args.resolution_id))
    return 0


def _with_feedback_hint(document: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """The Order as the service returned it, plus the command for feedback about ordering (optional; nothing is sent)."""

    from .client.shell_words import printed_command

    order_id = (document.get("order") or {}).get("order_id") if isinstance(document, dict) else None
    if not order_id:
        return document
    order_number = (document.get("order") or {}).get("order_number")
    selection = _selection_argv(args.api_url, args.token_file)
    feedback: dict[str, Any] = {"message": TOKEN_FILE_WITHHELD}
    if not selection.token_file_withheld:
        argv = ["os-optics", "feedback", "submit", "--category", "PROBLEM", "--summary", "TEXT", "--details-file",
                "FILE", "--order-id", str(order_id), *selection.argv]
        command, shells, commands = printed_command(argv)
        feedback = {"message": "To send OpenSci feedback about ordering, use this command (optional).",
                    "command": command, "shells": shells, "commands": commands, "argv": argv}
    return {**document, "account_handoff": {
        "path": f"/orders/{order_id}",
        "order_number": order_number,
        "message": f"Open Account → Orders → {order_number} to read the quotation, contract, payment instructions and status."},
        "feedback": feedback}


#: The hint of each refusal of ``order create`` that names a local step (by code).
ORDER_CREATE_HINTS = {"ORDERING_BASIS_RETIRED": RETIRED_HINTS["order-design"], "ROUTE_RETIRED": RETIRED_HINTS["order-design"],
                      "ORDER_OPTION_RETIRED": RETIRED_HINTS["mechanics"]}


#: ``order create`` refused because the organization already has an Order of this BOM or design.
DESIGN_ALREADY_ORDERED = "DESIGN_ALREADY_ORDERED"


def _create_order(client: Any, args: argparse.Namespace) -> dict[str, Any]:
    from .client import OpenSciApiError

    try:
        return client.create_order(args.resolution_id, shipping_address_id=args.address, additional_order=args.additional_order)
    except OpenSciApiError as exc:
        exc.local_hint = _order_create_hint(exc, args)
        raise


def _order_create_hint(exc: Any, args: argparse.Namespace) -> str | None:
    """Keep the selected account and destination through a refusal. Only an explicit repeat purchase can
    use ``--additional-order``. The quote cannot infer either file name or authorize a repeat purchase."""

    from .client.errors import BOM_CHANGES_UNCONFIRMED, CONFIRM_BOM_HINT, Recovery

    code = exc.code
    selection = _selection_argv(args.api_url, args.token_file)
    if exc.recovery is Recovery.ADD_SHIPPING_ADDRESS or code == "SHIPPING_ADDRESS_REQUIRED":
        if not selection.argv and not selection.token_file_withheld:
            return None
        command = _hint_command(["os-optics", "account", "address", "add", *selection.argv])
        return _with_withheld("Ask the person for a shipping address in mainland China. Add it with "
                              f"{command}, then create the Order again.", selection)
    if code not in (BOM_CHANGES_UNCONFIRMED, DESIGN_ALREADY_ORDERED):
        return ORDER_CREATE_HINTS.get(code)
    if code == BOM_CHANGES_UNCONFIRMED:
        argv = ["os-optics", "order", "quote", "BOM.json", "--confirm", "REVIEW.json",
                *_address_argv(args.address), *selection.argv]
    else:
        argv = _order_create_argv(args.resolution_id, api_url=args.api_url, token_file=args.token_file,
                                  address=args.address, additional_order=True)
    if not selection.token_file_withheld:
        exc.details.update(_next(argv))
        if not selection.argv and not args.address:
            return CONFIRM_BOM_HINT if code == BOM_CHANGES_UNCONFIRMED else None
    command = _hint_command(argv)
    if code == BOM_CHANGES_UNCONFIRMED:
        text = ("This quote has changed lines that are not confirmed yet: review them and confirm the review file "
                "'order quote' wrote for this quote, with the same BOM (BOM.json and REVIEW.json stand for those files), "
                f"then run the order command that confirmation prints: {command}")
    else:
        text = ("Your organization already has an Order of this BOM or design (details.orders). Show it to the person; "
                f"only if they want to buy it again, run the same command with --additional-order: {command}")
    return _with_withheld(text, selection)


def _write_review(target: Path, document: dict[str, Any]) -> Path:
    from .output_files import replace_files

    replace_files(target.parent, {target.name: (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")})
    return target


def _review_error(target: Path, exc: OSError) -> dict[str, Any]:
    """``review_error`` of an answer whose review file could not be written after the request was sent (exit 73)."""

    return {"code": REVIEW_NOT_WRITTEN, "review_out": str(target), "error": type(exc).__name__,
            "message": f"the review file could not be written to {target} ({type(exc).__name__}: {exc.strerror or exc}); "
                       "the request was sent: run the same command again with --review-out naming a file that can be "
                       "written -- it sends the same request, which replays the same answer, and writes the review"}


def _quote_input(path: str, argument: str) -> Any:
    """An input file of ``order quote`` as JSON; ``LocalInputError`` ``INPUT_FILE_UNREADABLE`` (``details.argument``,
    ``details.reason``: ``NOT_FOUND``, ``NOT_A_FILE``, ``NOT_READABLE``, ``NOT_UTF8`` or ``NOT_JSON``) otherwise."""

    from .client import LocalInputError, Recovery

    def unreadable(reason: str, what: str) -> LocalInputError:
        return LocalInputError(INPUT_FILE_UNREADABLE, f"{argument} {path} {what}; nothing was sent",
                               details={"argument": argument, "path": path, "reason": reason}, recovery=Recovery.FIX_REQUEST)

    file = Path(path)
    if not file.exists():
        raise unreadable("NOT_FOUND", "does not exist")
    if not file.is_file():
        raise unreadable("NOT_A_FILE", "is not a file")
    try:
        text = file.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise unreadable("NOT_UTF8", "is not UTF-8 text") from None
    except OSError as exc:
        raise unreadable("NOT_READABLE", f"cannot be read ({type(exc).__name__})") from None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise unreadable("NOT_JSON", f"is not JSON: {exc.msg} (line {exc.lineno})") from None


def _address_argv(address: str | None) -> list[str]:
    """The shipping choice travels in the printed commands, outside the quote and review documents."""

    return ["--address", address] if address else []


def _quote_argv(bom: str, *, schema_version: str, confirm: str | None = None, review_out: str | None = None,
                address: str | None = None, api_url: str | None = None, token_file: str | None = None,
                as_json: bool = False) -> list[str]:
    """The argument list of an ``order quote`` command (``NEXT_PRESERVED``, in that order; the command to resume with
    after sign-in passes no ``token_file``: ``RESUME_PRESERVED``), its paths absolute so it runs from any directory
    (``shell_words.command_path``: written with ``/`` on Windows)."""

    from .client.shell_words import command_path

    argv = ["os-optics", "order", "quote", command_path(bom), "--schema-version", schema_version]
    if confirm:
        argv += ["--confirm", command_path(confirm)]
    if review_out:
        argv += ["--review-out", command_path(review_out)]
    argv += _address_argv(address)
    argv += _selection_argv(api_url, token_file).argv
    if as_json:
        argv.append("--json")
    return argv


class SelectionArgv(NamedTuple):
    """The service and credential selection a printed command repeats (``_selection_argv``)."""

    argv: list[str]
    #: ``--token-file`` was given a value that has the form of a token: it is left out of ``argv``, and the text that
    #: prints the command adds ``TOKEN_FILE_WITHHELD``.
    token_file_withheld: bool


def _selection_argv(api_url: str | None, token_file: str | None) -> SelectionArgv:
    """The selection arguments a printed command repeats: ``--api-url`` when the command was given one, then
    ``--token-file`` with the given path made absolute (``~`` expanded, as the token file is read; written with ``/`` on
    Windows) when it was given one. Without them nothing is added: the next command finds the service
    (``OPENSCI_API_URL``) and the token (``OPENSCI_TOKEN``, ``OPENSCI_TOKEN_FILE``, ``~/.opensci/token``) the same way
    the command did. An empty ``--token-file`` counts as not given. A value that has the form of a token, as given or
    as the absolute path, is never repeated (``SelectionArgv.token_file_withheld``)."""

    from .client.credentials import TOKEN_PATTERN
    from .client.shell_words import command_path

    argv = ["--api-url", api_url] if api_url else []
    if not token_file:
        return SelectionArgv(argv, False)
    if TOKEN_PATTERN.search(token_file):
        return SelectionArgv(argv, True)
    path = command_path(Path(token_file).expanduser())
    if TOKEN_PATTERN.search(path):
        return SelectionArgv(argv, True)
    return SelectionArgv([*argv, "--token-file", path], False)


def _with_withheld(text: str, selection: SelectionArgv) -> str:
    """``text`` (a hint that names a command built with ``selection``) plus the missing input when the token file was
    withheld."""

    return f"{text} {TOKEN_FILE_WITHHELD}" if selection.token_file_withheld else text


def _hint_command(argv: list[str]) -> str:
    """``argv`` as a hint names it: the text for the shells one text serves (``printed_command``), plus ``(in sh:
    ...)`` for each shell of this device that text does not serve."""

    from .client.shell_words import SHELL_NAMES, device_shells, printed_command

    text, shells, texts = printed_command(argv)
    return text + "".join(f" (in {SHELL_NAMES[shell]}: {texts[shell]})" for shell in device_shells() if shell not in shells)


def _order_create_argv(resolution_id: str, *, api_url: str | None = None, token_file: str | None = None,
                       address: str | None = None, additional_order: bool = False) -> list[str]:
    """Keep the destination and account. Only the DESIGN_ALREADY_ORDERED hint offers an additional Order."""

    argv = ["os-optics", "order", "create", resolution_id, *_address_argv(address)]
    if additional_order:
        argv.append("--additional-order")
    return [*argv, *_selection_argv(api_url, token_file).argv]


def _next(argv: list[str]) -> dict[str, Any]:
    """The next command of a quote as printed: ``next_command``, ``next_shells``, ``next_commands`` and ``next_argv``
    (``shell_words.printed_command``)."""

    from .client.shell_words import printed_command

    next_command, next_shells, next_commands = printed_command(argv)
    return {"next_command": next_command, "next_shells": next_shells, "next_commands": next_commands, "next_argv": argv}


def _review_path(bom: Path, round_number: int) -> Path:
    """The default file of review ``round_number``: ``BOM.review.json`` for the first, ``BOM.review-<n>.json`` after."""

    return bom.with_name(bom.stem + (REVIEW_SUFFIX if round_number == 1 else f".review-{round_number}.json"))


def _order_quote(args: argparse.Namespace) -> int:
    """``order quote BOM.json [--confirm REVIEW.json]`` (``QUOTE_DESCRIPTION``). Every local check -- the input files,
    the BOM, the binding of the review to the BOM, the confirmation and the review output -- runs before the token is
    looked up, and nothing is sent unless all of them pass."""

    from .client import LocalInputError, OpenSciApiError, OpenSciConfigurationError, Recovery
    from .client.bom_review import (CHANGES_REQUIRED, CONFIRMATION_BOM_MISMATCH, CONFIRMATION_NOT_POSSIBLE, IS_DIRECTORY,
                                    ORDERABLE, PARENT_MISSING, PARENT_NOT_A_DIRECTORY, READ_ONLY, REVIEW_INCONSISTENT,
                                    REVIEW_OUT_COLLISION, REVIEW_OUT_UNWRITABLE, SAME_AS_BOM, SAME_AS_REVIEW,
                                    TOO_MANY_ROUNDS, bom_request_digest, changed_lines, check_confirmation_binding,
                                    check_review_binding, confirmation_body, next_earlier_decisions, purchase_bom_body,
                                    review_document, review_of, review_out_problem, review_out_unwritable, review_round)
    from .client.credentials import resume_with
    from .client.errors import (BOM_CONFIRMATION_INVALID, BOM_NOT_ORDERABLE, RESOLUTION_NOT_FOUND, RETIREMENT_CODES,
                                TOKEN_MISSING)
    from .client.shell_words import command_path, printed_command

    # Even JSON null in an explicitly supplied review must go through the binding check.
    confirming = args.confirm is not None
    if confirming and args.schema_version == "1":
        print("error: --confirm sends a confirmed BOM in schema version 2; leave out --schema-version 1", file=sys.stderr)
        return USAGE_ERROR
    bom = Path(args.bom)
    selection = _selection_argv(args.api_url, args.token_file)
    continuation = [*_address_argv(args.address), *selection.argv]
    requote = printed_command(["os-optics", "order", "quote", command_path(bom), *continuation])[0]
    # phase A: local checks, nothing resolved or sent
    try:
        bom_document = _quote_input(args.bom, "BOM.json")
        review_file = _quote_input(args.confirm, "--confirm") if confirming else None
    except LocalInputError as exc:
        return _local_refusal(exc)
    bom_body = purchase_bom_body(bom_document, schema_version=args.schema_version)
    if confirming:
        try:
            check_review_binding(bom_document, review_file)
            body = confirmation_body(review_file)
            check_confirmation_binding(bom_document, review_file, body)
        except LocalInputError as exc:
            if exc.details.get("reason") == REVIEW_INCONSISTENT or (
                    exc.code == CONFIRMATION_NOT_POSSIBLE and exc.details.get("fields")):
                exc.local_hint = _with_withheld(f"To get a new review, quote the BOM again ({requote}) and check the "
                                                "proposed changes before confirming them.", selection)
            elif exc.code == CONFIRMATION_BOM_MISMATCH:
                exc.local_hint = _with_withheld(f"This review was written for another BOM: quote {args.bom} ({requote}) "
                                                "or name the BOM this review belongs to.", selection)
            raise
        round_number = review_round(review_file) + 1
        request_digest = review_file["bom_request_sha256"]
        earlier = next_earlier_decisions(review_file)
    else:
        body, round_number, request_digest, earlier = bom_body, 1, bom_request_digest(bom_document), []
    review_out = Path(args.review_out) if args.review_out else _review_path(bom, round_number)
    inputs = {SAME_AS_BOM: bom, **({SAME_AS_REVIEW: Path(args.confirm)} if args.confirm else {})}
    collision = review_out_problem(review_out, inputs)
    if collision is not None:
        return _local_refusal(LocalInputError(
            REVIEW_OUT_COLLISION, f"the review file would be written to {review_out}, which is "
            + ("a directory" if collision["reason"] == IS_DIRECTORY else f"the input file {collision['input']}"
               if "staged_path" not in collision else
               f"written through the temporary file {collision['staged_path']}, which is the input file "
               f"{collision['input']}")
            + "; name another --review-out (nothing was sent)", details=collision, recovery=Recovery.FIX_REQUEST))
    unwritable = review_out_unwritable(review_out)
    if unwritable is not None:
        why = {PARENT_MISSING: f"its directory {unwritable['directory']} does not exist",
               PARENT_NOT_A_DIRECTORY: f"{unwritable['directory']} is not a directory",
               READ_ONLY: "the file there is read-only and cannot be replaced"}.get(
            unwritable["reason"], f"the file cannot be created there ({unwritable.get('error')})")
        return _local_refusal(LocalInputError(
            REVIEW_OUT_UNWRITABLE, f"the review file cannot be written to {review_out}: {why}; name another --review-out "
            "(nothing was sent)", details=unwritable, recovery=Recovery.FIX_REQUEST))
    # phase B: the token (a missing one hands off with the command that sends this same request)
    kept = f"BOM stays in {args.bom}"
    try:
        client = _client(args)
    except OpenSciConfigurationError as exc:
        if exc.code == TOKEN_MISSING and isinstance(exc.details.get("handoff"), dict):
            resume_with(exc.details["handoff"], _quote_argv(args.bom, schema_version=args.schema_version,
                                                            confirm=args.confirm, review_out=args.review_out,
                                                            address=args.address, api_url=args.api_url, as_json=args.json))
            return _error(exc, kept=kept, repeat_note=QUOTE_REPEAT_NOTE)
        raise
    # phase C: the request
    try:
        response = client.quote_bom(body, schema_version=body["schema_version"])
    except OpenSciApiError as exc:
        review = exc.details.get("bom_review") if exc.code == BOM_NOT_ORDERABLE else None
        if isinstance(review, dict):
            try:
                written = _write_review(review_out, review_document(body, review, None, bom_request_sha256=request_digest,
                                                                    round_number=round_number, earlier_decisions=earlier))
            except OSError as write_error:
                exc.local_hint = "No line of this BOM can be supplied now; change the BOM and quote it again."
                _out({"status": "ERROR", "error": exc.as_dict(), "review": None,
                      "review_error": _review_error(review_out, write_error)})
                return QUOTE_REVIEW_NOT_WRITTEN
            exc.local_hint = (f"No line of this BOM can be supplied now (the review is in {written}); change the BOM and "
                              "quote it again.")
            _out({"status": "ERROR", "error": exc.as_dict(), "review": str(written)})
            return exit_code_for(exc)
        problems = exc.details.get("problems") if isinstance(exc.details.get("problems"), list) else []
        if exc.code == BOM_CONFIRMATION_INVALID and any(isinstance(problem, dict) and problem.get("reason") ==
                                                        TOO_MANY_ROUNDS for problem in problems):
            new_quote = printed_command(["os-optics", "order", "quote", "NEW_BOM.json", *continuation])[0]
            # The hint names the review and BOM files in the quoted form every other printed command uses, so a path
            # with a space, an apostrophe or a backslash can be copied into sh and PowerShell (``command_path`` alone
            # does not quote).
            confirm_named = printed_command([command_path(args.confirm)])[0] if args.confirm else None
            bom_named = printed_command([command_path(bom)])[0]
            source = (f"the lines of the proposed_confirmation in {confirm_named}" if confirm_named
                      else f"the lines of {bom_named}")
            exc.local_hint = ("This quote already records the most confirmation rounds one quote can carry "
                              f"(details.problems: max_rounds): save {source} as a new BOM, without confirmed_changes, "
                              f"and quote it ({new_quote}); the new quote starts with no confirmation rounds."
                              + (f" Quoting {bom_named} unchanged can replay its first quote." if args.confirm else ""))
            exc.local_hint = _with_withheld(exc.local_hint, selection)
        elif exc.code == BOM_CONFIRMATION_INVALID:
            exc.local_hint = _with_withheld("The confirmed changes do not match the reviewed lines (details.problems): run "
                                            "--confirm again with the review file as 'order quote' wrote it, or quote the "
                                            f"BOM again ({requote}).", selection)
        elif exc.code == RESOLUTION_NOT_FOUND and args.confirm:
            exc.local_hint = _with_withheld("The reviewed quote no longer exists (it is kept for 7 days) or belongs to "
                                            f"another organization: quote the BOM again ({requote}) and confirm the new "
                                            "review.", selection)
        elif exc.code in RETIREMENT_CODES:
            exc.local_hint = RETIRED_HINTS["mechanics"]
        raise
    review = review_of(response)
    resolution_id = response.get("resolution_id")
    resolution = response.get("resolution") if isinstance(response.get("resolution"), dict) else {}
    status = review.get("status") if review else ORDERABLE
    summary: dict[str, Any] = {"status": status, "resolution_id": resolution_id, "replayed": bool(response.get("replayed")),
                               "schema_version": body["schema_version"], "lines": len(body["lines"]),
                               "confirmed": bool(body.get("confirmed_changes")), "bom_review": review,
                               "customer_bom": resolution.get("customer_bom")}
    code = 0
    if status == CHANGES_REQUIRED:
        summary.update(changed_lines=changed_lines(review), round=round_number)
        try:
            written = _write_review(review_out, review_document(body, review, resolution_id,
                                                                bom_request_sha256=request_digest,
                                                                round_number=round_number, earlier_decisions=earlier))
        except OSError as write_error:
            summary.update(review=None, review_error=_review_error(review_out, write_error),
                           message="Some lines cannot be supplied as listed, and the quote was stored (resolution_id), "
                                   "but its review file could not be written (review_error): run the same command again "
                                   "with --review-out naming a file that can be written; it replays this quote.")
            code = QUOTE_REVIEW_NOT_WRITTEN
        else:
            summary.update(review=str(written),
                           message=_with_withheld("Some lines cannot be supplied as listed: show them to the person, "
                                                  "adjust the proposed confirmation in the review file if they want, then "
                                                  "confirm it; this quote cannot be ordered before.", selection))
            if not selection.token_file_withheld:
                summary.update(_next(_quote_argv(args.bom, schema_version="2", confirm=str(written), address=args.address,
                                                 api_url=args.api_url, token_file=args.token_file, as_json=args.json)))
            code = QUOTE_CHANGES_REQUIRED
    elif selection.token_file_withheld:
        # (read_token_file refuses such a value before anything is sent; a next command without the token file would
        # select another credential source, so none is printed)
        summary.update(message=TOKEN_FILE_WITHHELD)
    else:
        summary.update(_next(_order_create_argv(str(resolution_id), address=args.address,
                                                api_url=args.api_url, token_file=args.token_file)))
    if args.json:
        summary["response"] = response
    _out(summary)
    return code


def _order(args: argparse.Namespace) -> int:
    client = _client(args)
    command = args.order_command
    if command == "create":
        _out(_with_feedback_hint(_create_order(client, args), args))
    elif command == "show":
        _out(client.order_presentation(args.order_id, locale=args.locale, document=args.document) if args.locale
             else client.order(args.order_id))
    elif command == "list":
        _out(client.orders(locale=args.locale))
    elif command == "withdraw":
        _out(client.withdraw_order(args.order_id))
    else:
        _out(client.report_bank_transfer(args.order_id))
    return 0


# ------------------------------------------------------------------------------------------ assembly


def _view_resolution(args: argparse.Namespace) -> int:
    from . import cli_view

    if not args.resolution:
        return cli_view.command(args)
    if args.run_dir:
        print("error: give either a run directory or --resolution, not both", file=sys.stderr)
        return USAGE_ERROR
    return _retired("preview")(args)


def register_view(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Keep the retired --resolution form available to suggest a local plan."""

    parser.add_argument("--resolution", metavar="RESOLUTION_ID", help=RETIRED_NOTE + "Use 'os-optics view PLAN'.")
    for action in _connection_options()._actions:
        if action.option_strings and action.dest != "help":
            parser.add_argument(*action.option_strings, dest=action.dest, help=action.help)
    parser.set_defaults(handler=_guarded(_view_resolution))
    return parser


def _read_details(source: str) -> str:
    if source == "-":
        return sys.stdin.read()
    try:
        return Path(source).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"--details-file {source} is not UTF-8 text") from None


def _active_catalog_version() -> str | None:
    """The active release of the local catalog store (no network); None when there is none or the store is unusable."""

    from .catalog import CatalogError, status

    try:
        active = status().active
    except (CatalogError, OSError, ValueError):
        return None
    return active.catalog_version if active is not None else None


def _feedback_submit(args: argparse.Namespace) -> int:
    details = args.details if args.details is not None else _read_details(args.details_file)
    context = {"catalog_version": _active_catalog_version(), "error_code": args.error_code,
               "request_ids": list(args.request_id or []), "resolution_id": args.resolution_id,
               "order_id": args.order_id, "command": args.command_text, "agent": args.agent, "locale": args.locale}
    _out(_client(args).submit_feedback(category=args.category, summary=args.summary, details=details,
                                       context={k: v for k, v in context.items() if v not in (None, [])}))
    return 0


# ------------------------------------------------------------------------------------------ registration


def _mounting_sheet_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--locale", choices=LOCALE_CHOICES, help="print (or write) the sheet as text in this language")
    parser.add_argument("--out", metavar="FILE", help="write the sheet to FILE (text with --locale, else JSON; an earlier "
                                                       "sheet there is replaced)")
    parser.add_argument("--overwrite", action="store_true", help=argparse.SUPPRESS)  # accepted; the file is always replaced


def _connection_options() -> argparse.ArgumentParser:
    common = ArgumentParser(add_help=False, allow_abbrev=False)
    common.add_argument("--api-url", help="the OpenSci service URL (default: OPENSCI_API_URL)")
    common.add_argument("--token-file", help="read the Account token from this file (default: OPENSCI_TOKEN, "
                                             "OPENSCI_TOKEN_FILE, then ~/.opensci/token)")
    return common


def register(sub: Any, *, assembly: Any) -> None:
    """Add the commercial commands to the ``os-optics`` parser: the ``account``, ``resolve``, ``resolve-parts``,
    ``products``, ``resolution``, ``order``, ``artifacts`` and ``feedback`` commands to ``sub`` and ``preview`` / ``drawing`` to the ``assembly``
    command's sub-commands. Each command sets ``handler``."""

    common = _connection_options()

    def leaf(parent: Any, name: str, work: Any, help_text: str, description: str) -> argparse.ArgumentParser:
        parser = parent.add_parser(name, parents=[common], help=help_text, description=description,
                                   epilog=None if description.startswith(RETIRED_NOTE) else COMMERCE_EXIT_HELP,
                                   allow_abbrev=False)
        parser.set_defaults(handler=_guarded(work))
        return parser

    p_account = sub.add_parser("account", help="your OpenSci Account on this device: token status, create, rotate, logout; shipping addresses",
                               description=ACCOUNT_DESCRIPTION, epilog=COMMERCE_EXIT_HELP)
    account_sub = p_account.add_subparsers(dest="account_command", required=True)
    leaf(account_sub, "status", _account_status, "the token in use: organization, scopes, expiry, what it allows",
         ACCOUNT_DESCRIPTION)
    p_token = account_sub.add_parser("token", help="create, list, revoke or rotate tokens", description=ACCOUNT_DESCRIPTION)
    token_sub = p_token.add_subparsers(dest="token_command", required=True)
    create = leaf(token_sub, "create", _token_create, "issue a token (needs account:token:manage)", ACCOUNT_DESCRIPTION)
    what = create.add_mutually_exclusive_group()
    what.add_argument("--profile", choices=PROFILE_CHOICES, help="agent (default): every customer commercial scope; "
                                                                 "review: quote parts and read Orders")
    what.add_argument("--scopes", nargs="+", metavar="SCOPE", help="explicit scopes instead of a profile")
    create.add_argument("--lifecycle", choices=TOKEN_LIFECYCLES, default="time-limited",
                        help="single-use spends after the first new Order (reads remain); time-limited expires; "
                             "permanent has no expiry and remains revocable (requires a permanent issuer)")
    create.add_argument("--lifetime-hours", type=int, default=DEFAULT_LIFETIME_HOURS, help="1 to 720 (default 168); never beyond the "
                                                                        "issuing token's expiry")
    create.add_argument("--label", help="a name for the token (e.g. the Agent it is for)")
    create.add_argument("--save", nargs="?", const="", metavar="PATH",
                        help="write the new token to PATH (default ~/.opensci/token), readable only by you, instead of "
                             "printing it")
    create.add_argument("--overwrite", action="store_true", help="with --save: replace an existing file")
    p_address = account_sub.add_parser("address", help="list or add your organization's shipping addresses",
                                       description=ADDRESS_DESCRIPTION, epilog=COMMERCE_EXIT_HELP)
    address_sub = p_address.add_subparsers(dest="address_command", required=True)
    leaf(address_sub, "list", _address, "the shipping addresses, the default first", ADDRESS_DESCRIPTION)
    add = leaf(address_sub, "add", _address, "add a shipping address in mainland China", ADDRESS_DESCRIPTION)
    add.add_argument("--recipient", required=True, help="the recipient's name")
    add.add_argument("--phone", required=True, help="the recipient's mobile number (11 digits, mainland China)")
    add.add_argument("--province", required=True, help="province-level division in Chinese, e.g. 广东省 or 北京市")
    add.add_argument("--city", required=True, help="city, e.g. 深圳市")
    add.add_argument("--district", required=True, help="district or county, e.g. 南山区")
    add.add_argument("--street", required=True, help="street, building and room")
    add.add_argument("--postal-code", help="6-digit postal code (optional)")
    add.add_argument("--label", help="your name for the address, e.g. Lab (optional)")
    add.add_argument("--default", action="store_true", help="make it the default address")
    leaf(token_sub, "list", _token_list, "list your organization's tokens (non-secret records)", ACCOUNT_DESCRIPTION)
    revoke = leaf(token_sub, "revoke", _token_revoke, "revoke one token by its token id", ACCOUNT_DESCRIPTION)
    revoke.add_argument("token_id")
    rotate = leaf(token_sub, "rotate", _token_rotate, "replace the token in use by a new one with the same scopes",
                  ACCOUNT_DESCRIPTION)
    rotate.add_argument("--issuer-token-file", required=True,
                        help="a token file whose token carries account:token:manage; it issues the replacement")
    rotate.add_argument("--lifetime-hours", type=int, default=DEFAULT_LIFETIME_HOURS, help="lifetime of the new token, 1 to 720 (default 168)")
    leaf(account_sub, "logout", _logout, "revoke the token in use and delete its token file", ACCOUNT_DESCRIPTION)

    p_resolve = leaf(sub, "resolve", _retired("resolve"), "retired, use assembly plan and order quote",
                     RETIRED_NOTE + RETIRED_HINTS["resolve"])
    p_resolve.add_argument("run_dir", help="a directory written by 'os-optics project run --out-dir'")
    options = p_resolve.add_mutually_exclusive_group()
    options.add_argument("--optics-only", action="store_true")
    options.add_argument("--no-breadboard", action="store_true")
    options.add_argument("--assembly-service", action="store_true")
    p_resolve.add_argument("--max-board-size-mm", type=float, nargs=2, metavar=("X", "Y"))
    p_resolve.add_argument("--require-all-retained-dofs", action="store_true")
    p_resolve.add_argument("--customer-supplied", action="append", metavar="INSTANCE_ID")
    p_resolve.add_argument("--spare", action="append", metavar="SKU=N", type=_spare)
    p_resolve.add_argument("--mechanics", choices=MECHANICS_CHOICES)
    p_resolve.add_argument("--platform", choices=PLATFORM_CHOICES)
    p_resolve.add_argument("--assembly", choices=ASSEMBLY_CHOICES)
    p_resolve.add_argument("--mounting", metavar="FILE")

    p_parts = leaf(sub, "resolve-parts", _resolve_parts,
                   "price a part list (version-1 body, 'order quote' quotes a purchase BOM)", PARTS_DESCRIPTION)
    p_parts.add_argument("parts", metavar="PARTS.json", help="the part list: lines, mechanical_supply, mounting")
    p_parts.add_argument("--mechanics", choices=MECHANICS_CHOICES,
                         help="none supplies the listed parts only. The service refuses derived (ORDER_OPTION_RETIRED).")

    p_products = sub.add_parser("products", help="OpenSci's mechanical part numbers for a part list",
                                description=PRODUCTS_DESCRIPTION, epilog=COMMERCE_EXIT_HELP)
    products_sub = p_products.add_subparsers(dest="products_command", required=True)
    mechanical = leaf(products_sub, "mechanical", _products, "mounts, posts, post holders and breadboards with their facts",
                      PRODUCTS_DESCRIPTION)
    mechanical.add_argument("--kind", choices=MECHANICAL_KIND_CHOICES, help="only this kind")
    mechanical.add_argument("--json", action="store_true", help="print the service's JSON document")
    mechanical.add_argument("--locale", choices=LOCALE_CHOICES, default="en",
                            help="the language of the names in the one-line listing (default en)")

    p_resolution = sub.add_parser("resolution", help="read a commercial resolution", description=RESOLUTION_DESCRIPTION)
    resolution_sub = p_resolution.add_subparsers(dest="resolution_command", required=True)
    show = leaf(resolution_sub, "show", _resolution_show, "a resolution with its Customer Purchase BOM",
                RESOLUTION_DESCRIPTION)
    show.add_argument("resolution_id")
    show.add_argument("--locale", choices=LOCALE_CHOICES, help="the resolution presented for people in this language")
    from .cli_layout import add_output_options

    resolution_layout = leaf(resolution_sub, "layout", _retired("layout"),
                             "the Optical Layout Drawing of a resolution without OpenSci mechanics (retired by the service)",
                             RETIRED_NOTE + RETIRED_HINTS["layout"])
    resolution_layout.add_argument("resolution_id")
    add_output_options(resolution_layout)
    resolution_sheet = leaf(resolution_sub, "mounting-sheet", _retired("mounting-sheet"),
                            "the mounting sheet of OpenSci mounts chosen per optic (retired by the service)",
                            RETIRED_NOTE + RETIRED_HINTS["mounting-sheet"])
    resolution_sheet.add_argument("resolution_id")
    _mounting_sheet_options(resolution_sheet)

    p_order = sub.add_parser("order", help="create and read Orders; report the bank transfer; withdraw an unpaid Order",
                             description=ORDER_DESCRIPTION,
                             epilog=COMMERCE_EXIT_HELP)
    order_sub = p_order.add_subparsers(dest="order_command", required=True)
    quote = leaf(order_sub, "quote", _order_quote, "quote a purchase BOM with OpenSci's line review (confirm changed lines "
                 "with --confirm)", QUOTE_DESCRIPTION)
    quote.epilog = QUOTE_EXIT_HELP
    quote.add_argument("bom", metavar="BOM.json", help="the purchase BOM (assembly plan bom PLAN --purchase, or by hand)")
    quote.add_argument("--address", metavar="ADDRESS_ID", help="keep this shipping address ID in the printed commands "
                                                               "until 'order create' sends it")
    quote.add_argument("--confirm", metavar="REVIEW.json",
                       help="send the proposed confirmation of this review file (as written by order quote for this "
                            "BOM, optionally with edited decisions); refused when the review belongs to another BOM")
    quote.add_argument("--review-out", metavar="FILE", help="write the review file here (default: BOM.review.json beside "
                                                            "the BOM; the review of a later confirmation round n: "
                                                            "BOM.review-n.json); never the BOM or the --confirm file")
    quote.add_argument("--schema-version", choices=BOM_SCHEMA_VERSION_CHOICES, default="2",
                       help="2 (default): the purchase BOM with its review; 1: the earlier part-list body for a service "
                            "before BOM-only ordering (no purpose, no confirmation)")
    quote.add_argument("--json", action="store_true", help="also print the service's whole answer (response)")
    order_create = leaf(order_sub, "create", _order, "create the Order of a resolution", ORDER_DESCRIPTION)
    order_create.add_argument("resolution_id")
    order_create.add_argument("--address", metavar="ADDRESS_ID",
                              help="ship to this address of 'account address list' (default: the default address)")
    order_create.add_argument("--additional-order", action="store_true",
                              help="the organization already has an Order of this design and the person wants to buy "
                                   "it again (otherwise refused with DESIGN_ALREADY_ORDERED)")
    order_show = leaf(order_sub, "show", _order, "an Order; with --locale presented for people", ORDER_DESCRIPTION)
    order_show.add_argument("order_id")
    order_show.add_argument("--locale", choices=LOCALE_CHOICES)
    order_show.add_argument("--document", choices=("order", "quotation", "contract"), default="order",
                            help="with --locale: the Order, its quotation or its agreement")
    leaf(order_sub, "list", _order, "your organization's Orders, newest first", ORDER_DESCRIPTION).add_argument(
        "--locale", choices=LOCALE_CHOICES)
    leaf(order_sub, "report-transfer", _order,
         "report that the corporate bank transfer was made (only after the person who paid says so)",
         ORDER_DESCRIPTION).add_argument("order_id")
    leaf(order_sub, "withdraw", _order,
         "withdraw an unpaid Order before any transfer is reported (only when the person asks); its data is deleted",
         ORDER_DESCRIPTION).add_argument("order_id")
    order_layout = leaf(order_sub, "layout", _retired("layout"),
                        "the Optical Layout Drawing of an Order without OpenSci mechanics (retired by the service)",
                        RETIRED_NOTE + RETIRED_HINTS["layout"])
    order_layout.add_argument("order_id")
    add_output_options(order_layout)
    order_sheet = leaf(order_sub, "mounting-sheet", _retired("mounting-sheet"),
                       "the mounting sheet of an Order with OpenSci mounts chosen per optic (retired by the service)",
                       RETIRED_NOTE + RETIRED_HINTS["mounting-sheet"])
    order_sheet.add_argument("order_id")
    _mounting_sheet_options(order_sheet)

    preview = leaf(assembly, "preview", _retired("preview"), "open a resolution's Experimental Lab Assembly (retired by the "
                   "service; use assembly plan preview)", RETIRED_NOTE + RETIRED_HINTS["preview"])
    preview.add_argument("resolution_id")
    preview.add_argument("--out", help="write the assembly check result (JSON) here")
    preview.add_argument("--view", action="store_true", help="open it in the local viewer")
    preview.add_argument("--snapshot", metavar="DIR", help="write PNG views (iso, top, side, front) into DIR")
    from .cli import add_tolerance_argument

    add_tolerance_argument(preview)
    drawing = leaf(assembly, "drawing", _retired("drawing"), "the Detailed Assembly Drawing of a resolution (retired by the "
                   "service; use assembly plan draw)", RETIRED_NOTE + RETIRED_HINTS["drawing"])
    drawing.add_argument("resolution_id")
    drawing.add_argument("--out", required=True, help="output directory for the four drawing files")
    drawing.add_argument("--no-upload", action="store_true", help=argparse.SUPPRESS)  # deprecated: nothing is uploaded
    drawing.add_argument("--overwrite", action="store_true", help=argparse.SUPPRESS)  # accepted; the files are always replaced
    drawing.add_argument("--diagnostic", action="store_true",
                         help="draw a package whose local assembly check FAILED or could not be completed as a diagnostic "
                              "sheet that is not for delivery (without it such a package is refused, exit 65)")
    drawing.add_argument("--locale", choices=LOCALE_CHOICES, default="en",
                         help="the language of the sheet: en (default) or zh-CN (Simplified Chinese)")

    p_artifacts = sub.add_parser("artifacts", help="artifacts stored for a resolution (retired by the service)",
                                 description=RETIRED_NOTE + RETIRED_HINTS["artifacts"])
    artifacts_sub = p_artifacts.add_subparsers(dest="artifacts_command", required=True)
    listing = leaf(artifacts_sub, "list", _retired("artifacts"), "a resolution's artifact sets", RETIRED_NOTE + RETIRED_HINTS["artifacts"])
    listing.add_argument("resolution_id")
    listing.add_argument("--kind", help="only this artifact kind (e.g. ASSEMBLY_DRAWING)")
    leaf(artifacts_sub, "show", _retired("artifacts"), "one artifact set", RETIRED_NOTE + RETIRED_HINTS["artifacts"]).add_argument("artifact_set_id")
    download = leaf(artifacts_sub, "download", _retired("artifacts"), "download one file of an artifact set", RETIRED_NOTE + RETIRED_HINTS["artifacts"])
    download.add_argument("artifact_set_id")
    download.add_argument("role", metavar="ROLE", help="the file's role, as 'artifacts show' lists it: " + ", ".join(ARTIFACT_ROLES)
                          + " (ASSEMBLY_DRAWING_PDF / ASSEMBLY_DRAWING_SVG are accepted for DRAWING_PDF / DRAWING_SVG)")
    download.add_argument("--out", required=True, help="write the file here")
    download.add_argument("--overwrite", action="store_true", help=argparse.SUPPRESS)  # accepted; the file is always replaced

    p_feedback = sub.add_parser("feedback", help="send feedback to OpenSci: a problem, a feature request, a documentation gap",
                                description=FEEDBACK_DESCRIPTION, epilog=COMMERCE_EXIT_HELP)
    feedback_sub = p_feedback.add_subparsers(dest="feedback_command", required=True)
    submit = leaf(feedback_sub, "submit", _feedback_submit, "send one problem or suggestion (any Account token)",
                  FEEDBACK_DESCRIPTION)
    submit.add_argument("--category", required=True, choices=FEEDBACK_CATEGORY_CHOICES,
                        help="PROBLEM: something did not work; FEATURE_REQUEST: something is missing; DOCUMENTATION: "
                             "the documentation was missing or wrong")
    submit.add_argument("--summary", required=True, help="one line, 5 to 200 characters: what went wrong / what is wanted")
    text = submit.add_mutually_exclusive_group(required=True)
    text.add_argument("--details", help="1 to 8000 characters: what the user needed, the commands you ran, what "
                                        "happened, what you expected")
    text.add_argument("--details-file", metavar="FILE", help="read the details from this UTF-8 file ('-': standard input)")
    submit.add_argument("--error-code", metavar="CODE", help="the error code you received (e.g. SHIPPING_ADDRESS_REQUIRED)")
    submit.add_argument("--request-id", nargs="+", action="extend", metavar="ID",
                        help="request_id of the failed request(s) (up to 10)")
    submit.add_argument("--resolution-id", metavar="ID", help="the resolution concerned")
    submit.add_argument("--order-id", metavar="ID", help="the Order concerned")
    submit.add_argument("--command", dest="command_text", metavar="TEXT",
                        help="the command you ran (up to 500 characters; leave out tokens and personal data)")
    submit.add_argument("--agent", metavar="NAME", help="your Agent product's name (default: OPENSCI_AGENT_NAME)")
    submit.add_argument("--locale", choices=LOCALE_CHOICES, help="the language the feedback is written in")


__all__ = ["COMMERCE_EXIT_HELP", "ArgumentParser", "exit_code_for", "register", "register_view"]
