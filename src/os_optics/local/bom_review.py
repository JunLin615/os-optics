"""Purchase BOM quotes: the request body, the service's line review, and the confirmation of changed lines.

A purchase BOM (``opensci.commercial.part_list_submission`` version ``2``) is a list of OpenSci part numbers and
quantities -- optics (``OS-OPT-*``), mounts, posts, post holders and breadboards (``OS-MECH-*``) -- that
``os-optics assembly plan bom PLAN --purchase`` writes or a person writes by hand::

    {"schema": "opensci.commercial.part_list_submission", "schema_version": "2",
     "lines": [{"line_id": "L1", "opensci_sku": "OS-OPT-...", "quantity": 2, "purpose": "PLAN"},
               {"line_id": "L2", "opensci_sku": "OS-MECH-...", "quantity": 1, "purpose": "SPARE"}]}

``line_id`` and ``purpose`` (``PLAN``, the default, or ``SPARE``) are optional (the service numbers lines ``L1..Ln``
when no line states its id). OpenSci checks that each line can be supplied now, never whether the parts fit together:
the answer carries a review (``resolution.bom_review``) whose status is ``ORDERABLE`` (order the resolution) or
``CHANGES_REQUIRED`` (some lines cannot be supplied as listed: each line has a status ``OK``, ``NOT_ORDERABLE``,
``TEMPORARILY_UNAVAILABLE`` or ``ABOVE_LIMIT``). A quote whose lines changed is ordered only after the changes are
confirmed: the confirmed BOM is sent again with ``confirmed_changes`` naming the reviewed resolution and one decision per
changed line (``REMOVED``; ``QUANTITY_CHANGED`` with the new quantity, which resolves an ``ABOVE_LIMIT`` line only;
``SUBSTITUTED`` with another part number and quantity). With no line that can be supplied the service answers ``422
BOM_NOT_ORDERABLE`` with the review in ``details.bom_review`` and stores nothing.

The review file (``os-optics.bom_review`` 1.0) keeps what was sent, the service's review verbatim and a proposed
confirmation (the OK lines unchanged, ``REMOVED`` for every changed line); a person or an Agent may edit its decisions
and lines before ``order quote BOM.json --confirm REVIEW.json`` sends it. ``confirmation_body`` checks it first, by the
service's own rule: every decision names a changed line, every changed line has exactly one decision, a quantity change
alone does not resolve a line that cannot be supplied and a replacement quantity on an ``ABOVE_LIMIT`` line is at most
its limit, every line states its id, and the decisions turn the reviewed lines into exactly the submitted lines
(``CONFIRMATION_INCONSISTENT``). Both quote paths first check the reviewed quote's UUID and each decision's
exact fields and values (``PART_LIST_INVALID``, ``details.decision`` and ``details.fields`` for a decision).
Each line has at most one decision. Even without a review file, the confirmed BOM must keep the line ids
of changed quantities and substitutions and omit those of removals.

A review file also names the purchase request it belongs to, so a confirmation is only ever sent for its own BOM:

* ``bom_request_sha256``: the SHA-256 of the BOM's normal form (``bom_request_digest``: its lines with their ids --
  ``L1..Ln`` when no line states one -- part numbers, quantities and purposes, ``PLAN`` by default; never the
  ``confirmed_changes`` or the editable ``proposed_confirmation``);
* ``round``: 1 for the review of a BOM quote, ``n + 1`` for the review written in answer to the confirmation of a
  round-``n`` review (when supply changed again). A later round copies ``bom_request_sha256`` of the file it confirmed,
  so it still names the original BOM;
* ``earlier_decisions``: the decisions of each confirmation sent before the one in ``submitted``, one list per
  confirmation in order (empty or absent for the first and the second review). With the decisions of ``submitted`` they are
  every change made to the BOM's lines so far.

``check_review_binding(BOM, REVIEW)`` refuses a review file of another BOM (``CONFIRMATION_BOM_MISMATCH``), one whose
``submitted`` body is not that BOM -- for the first review the BOM's normal form itself, for a later one the BOM's
lines with the recorded decisions applied, line by line (same line ids, in the BOM's order; every change a recorded
decision) -- or whose recorded service review does not list exactly the submitted lines (the service reviews every
submitted line, in request order) (``details.reason`` ``REVIEW_INCONSISTENT``), and one without these fields
(``CONFIRMATION_NOT_POSSIBLE``: quote the BOM again). ``check_confirmation_binding(BOM, REVIEW, BODY)`` then refuses a
confirmation body that is not the BOM's lines with every recorded decision and its own applied (the same code and
reason), so the body that is sent is always the named BOM changed only by recorded decisions.

Version ``1`` (``--schema-version 1``, for a service before BOM-only ordering) is the earlier part-list body: line ids
are filled in (``L1..Ln``) when no line states one, ``mechanical_supply`` is ``NONE``, and a line with a ``purpose``
cannot be sent (spare units are then added to the quantities by the BOM writer).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import TypeAdapter, ValidationError

from .._vendor.shared_contracts.common import UuidString
from .submission import canonical_json_bytes

PART_LIST_SCHEMA = "opensci.commercial.part_list_submission"
BOM_SCHEMA_VERSIONS = ("1", "2")
#: The top-level fields of a version-2 purchase BOM and the fields of one line.
BOM_FIELDS = ("schema", "schema_version", "lines", "confirmed_changes", "mechanical_supply")
LINE_FIELDS = ("opensci_sku", "quantity", "line_id", "purpose")
PURPOSES = ("PLAN", "SPARE")
DEFAULT_PURPOSE = "PLAN"
MECHANICAL_SUPPLY_NONE = "NONE"
LINE_ID_PREFIX = "L"
REVIEW_SCHEMA = "os-optics.bom_review"
REVIEW_SCHEMA_VERSION = "1.0"
ORDERABLE = "ORDERABLE"
CHANGES_REQUIRED = "CHANGES_REQUIRED"
OK = "OK"
#: Line statuses a quantity change alone does not resolve (the part cannot be supplied at all right now).
UNSUPPLIABLE = ("NOT_ORDERABLE", "TEMPORARILY_UNAVAILABLE")
DECISION_FIELDS = {
    "REMOVED": {"decision", "line_id"},
    "QUANTITY_CHANGED": {"decision", "line_id", "quantity"},
    "SUBSTITUTED": {"decision", "line_id", "quantity", "opensci_sku"},
}
DECISIONS = tuple(DECISION_FIELDS)
#: The line status whose replacement quantity must stay within the line's ``limit``.
ABOVE_LIMIT = "ABOVE_LIMIT"
#: The decisions that carry a replacement quantity.
QUANTITY_DECISIONS = ("QUANTITY_CHANGED", "SUBSTITUTED")
#: The fields of ``confirmed_changes`` and the service's wire identity of the reviewed quote.
CONFIRMED_CHANGES_FIELDS = ("resolution_id", "decisions")
_RESOLUTION_ID = TypeAdapter(UuidString)
#: Local refusal codes (nothing is sent).
BOM_INVALID = "PART_LIST_INVALID"
CONFIRMATION_INCONSISTENT = "CONFIRMATION_INCONSISTENT"
CONFIRMATION_NOT_POSSIBLE = "CONFIRMATION_NOT_POSSIBLE"
CONFIRMATION_BOM_MISMATCH = "CONFIRMATION_BOM_MISMATCH"
#: The ``details.reason`` of a ``CONFIRMATION_BOM_MISMATCH`` whose review's ``submitted`` body is not the BOM it names.
REVIEW_INCONSISTENT = "REVIEW_INCONSISTENT"
FIRST_ROUND = 1
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class BomReviewError(ValueError):
    """A refusal of a purchase BOM or its review, before a client or service is needed."""

    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})


def _invalid(message: str, **details: Any) -> BomReviewError:
    return BomReviewError(BOM_INVALID, message, details=details)


def _lines(document: Mapping[str, Any]) -> list[dict[str, Any]]:
    lines = document.get("lines")
    if not isinstance(lines, list) or not lines:
        raise _invalid("a purchase BOM has a non-empty list of lines", fields=["lines"])
    checked = []
    for index, line in enumerate(lines):
        if not isinstance(line, Mapping):
            raise _invalid(f"line {index + 1} is not an object", line=index + 1)
        unknown = sorted(set(line) - set(LINE_FIELDS))
        if unknown:
            raise _invalid(f"line {index + 1} has unknown fields: {', '.join(unknown)} (a line has {', '.join(LINE_FIELDS)})",
                           line=index + 1, fields=unknown)
        sku, quantity = line.get("opensci_sku"), line.get("quantity")
        if not isinstance(sku, str) or not sku:
            raise _invalid(f"line {index + 1} needs an opensci_sku", line=index + 1, fields=["opensci_sku"])
        if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity < 1:
            raise _invalid(f"line {index + 1} needs a whole quantity of at least 1", line=index + 1, fields=["quantity"])
        if "purpose" in line and line["purpose"] not in PURPOSES:
            raise _invalid(f"line {index + 1}: purpose is {' or '.join(PURPOSES)}", line=index + 1, fields=["purpose"])
        if "line_id" in line and (not isinstance(line["line_id"], str) or not line["line_id"]):
            raise _invalid(f"line {index + 1}: line_id is a non-empty text", line=index + 1, fields=["line_id"])
        checked.append(dict(line))
    stated = [line["line_id"] for line in checked if "line_id" in line]
    if stated and len(stated) != len(checked):
        raise _invalid("either every line states its line_id or none does", fields=["lines"])
    if len(set(stated)) != len(stated):
        raise _invalid("line ids are unique", fields=["lines"])
    return checked


def _whole_quantity(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _check_confirmed_changes(changes: Any, lines: list[dict[str, Any]], *, with_review: bool) -> None:
    """On a plain quote check membership against the lines left after the changes. With a review the full
    replay in ``confirmation_problems`` also knows which lines were flagged and why a line differs."""

    if not isinstance(changes, Mapping):
        raise _invalid("confirmed_changes is an object with resolution_id and decisions", fields=["confirmed_changes"])
    unknown = sorted(str(name) for name in set(changes) - set(CONFIRMED_CHANGES_FIELDS))
    if unknown:
        raise _invalid(f"confirmed_changes has unknown fields: {', '.join(unknown)} (it has "
                       f"{', '.join(CONFIRMED_CHANGES_FIELDS)})", fields=unknown)
    _check_decisions(changes.get("decisions"))
    try:
        _RESOLUTION_ID.validate_python(changes.get("resolution_id"))
    except ValidationError:
        raise _invalid("confirmed_changes: resolution_id is the lowercase UUID of the reviewed quote",
                       fields=["resolution_id"]) from None
    if with_review:
        return
    if any("line_id" not in line for line in lines):
        raise _invalid("a confirmed BOM keeps the line_id of every remaining line", fields=["line_id"])
    remaining = {line["line_id"] for line in lines}
    for index, decision in enumerate(changes["decisions"], start=1):
        line_id, kind = decision["line_id"], decision["decision"]
        if (line_id in remaining) == (kind == "REMOVED"):
            rule = "must be absent from" if kind == "REMOVED" else "must appear in"
            raise _invalid(f"confirmed_changes decision {index}: a {kind} line {rule} the confirmed BOM",
                           decision=index, fields=["line_id"], line_id=line_id)


def _check_decisions(decisions: Any) -> None:
    """Check the fields and values in one round, including rounds kept in a later review."""

    if not isinstance(decisions, list):
        raise _invalid("confirmed_changes: decisions is a list", fields=["decisions"])
    seen: set[str] = set()
    for index, decision in enumerate(decisions, start=1):
        where = f"confirmed_changes decision {index}"
        if not isinstance(decision, Mapping):
            raise _invalid(f"{where} is not an object", decision=index, fields=[])
        line_id = decision.get("line_id")
        if not isinstance(line_id, str) or not line_id:
            raise _invalid(f"{where}: line_id is a non-empty text", decision=index, fields=["line_id"])
        kind = decision.get("decision")
        if kind not in DECISIONS:
            raise _invalid(f"{where}: decision is one of {', '.join(DECISIONS)}", decision=index, fields=["decision"],
                           line_id=line_id)
        allowed = DECISION_FIELDS[kind]
        wrong = sorted(str(field) for field in allowed.symmetric_difference(decision))
        if wrong:
            raise _invalid(f"{where}: {kind} requires exactly {', '.join(sorted(allowed))}", decision=index, fields=wrong)
        if line_id in seen:
            raise _invalid(f"{where}: a line has at most one decision", decision=index, fields=["line_id"], line_id=line_id)
        seen.add(line_id)
        if "quantity" in decision and not _whole_quantity(decision["quantity"]):
            raise _invalid(f"{where}: quantity is a whole number of at least 1", decision=index, fields=["quantity"],
                           line_id=line_id)
        if "opensci_sku" in decision and (not isinstance(decision["opensci_sku"], str) or not decision["opensci_sku"]):
            raise _invalid(f"{where}: opensci_sku is a non-empty text", decision=index, fields=["opensci_sku"],
                           line_id=line_id)


def purchase_bom_body(document: Mapping[str, Any], *, schema_version: str = "2") -> dict[str, Any]:
    """The request body of ``POST /api/v1/part-list-submissions`` for a purchase BOM document, in version ``2`` (the
    file as it is, after the local check of its lines and any ``confirmed_changes``) or ``1`` (module
    docstring). Raises ``BomReviewError`` ``PART_LIST_INVALID`` for a document that cannot be sent (nothing is
    sent)."""

    return _purchase_body(document, schema_version=schema_version, with_review=False)


def _purchase_body(document: Mapping[str, Any], *, schema_version: str, with_review: bool) -> dict[str, Any]:
    if schema_version not in BOM_SCHEMA_VERSIONS:
        raise ValueError(f"schema_version must be one of {', '.join(BOM_SCHEMA_VERSIONS)}")
    if not isinstance(document, Mapping):
        raise _invalid("a purchase BOM is a JSON object", fields=[])
    unknown = sorted(set(document) - set(BOM_FIELDS))
    if unknown:
        raise _invalid(f"unknown purchase BOM fields: {', '.join(unknown)} (a purchase BOM has {', '.join(BOM_FIELDS)}; "
                       "OpenSci no longer selects mounts or assembles: list every part as a line)", fields=unknown)
    if document.get("schema", PART_LIST_SCHEMA) != PART_LIST_SCHEMA:
        raise _invalid(f"schema is {PART_LIST_SCHEMA}", fields=["schema"])
    if document.get("schema_version", "2") not in BOM_SCHEMA_VERSIONS:
        raise _invalid(f"schema_version is one of {', '.join(BOM_SCHEMA_VERSIONS)}", fields=["schema_version"])
    if document.get("mechanical_supply", MECHANICAL_SUPPLY_NONE) != MECHANICAL_SUPPLY_NONE:
        raise _invalid("mechanical_supply can only be NONE: OpenSci no longer selects mounts for a part list; derive the "
                       "chains locally (os-optics assembly plan derive) and list the mounts, posts and holders as lines",
                       fields=["mechanical_supply"])
    lines = _lines(document)
    if schema_version == "2":
        body: dict[str, Any] = {"schema": PART_LIST_SCHEMA, "schema_version": "2", "lines": lines}
        if document.get("confirmed_changes") is not None:
            _check_confirmed_changes(document["confirmed_changes"], lines, with_review=with_review)
            body["confirmed_changes"] = document["confirmed_changes"]
        if "mechanical_supply" in document:
            body["mechanical_supply"] = MECHANICAL_SUPPLY_NONE
        return body
    if document.get("confirmed_changes") is not None:
        raise _invalid("confirmed changes need schema version 2", fields=["confirmed_changes"])
    spares = [index + 1 for index, line in enumerate(lines) if "purpose" in line]
    if spares:
        raise _invalid("a line with a purpose cannot be sent in schema version 1: write the BOM again with "
                       "'assembly plan bom PLAN --purchase --schema-version 1' (spares merged into the quantities)",
                       fields=["purpose"], lines=spares)
    numbered = [{"line_id": line.get("line_id", f"{LINE_ID_PREFIX}{index + 1}"), "opensci_sku": line["opensci_sku"],
                 "quantity": line["quantity"]} for index, line in enumerate(lines)]
    return {"schema": PART_LIST_SCHEMA, "schema_version": "1", "lines": numbered, "mechanical_supply": MECHANICAL_SUPPLY_NONE}


def bom_normal_form(document: Mapping[str, Any]) -> dict[str, Any]:
    """The purchase request a BOM document states, as the service normalizes it (version 2): every line with its id
    (``L1..Ln`` when no line states one), part number, quantity and purpose (``PLAN`` by default). ``confirmed_changes``
    and ``mechanical_supply`` are not part of it. Raises ``BomReviewError`` ``PART_LIST_INVALID`` for lines that cannot
    be sent."""

    if not isinstance(document, Mapping):
        raise _invalid("a purchase BOM is a JSON object", fields=[])
    lines = _lines(document)
    return {"schema": PART_LIST_SCHEMA, "schema_version": "2",
            "lines": [{"line_id": line.get("line_id", f"{LINE_ID_PREFIX}{index + 1}"), "opensci_sku": line["opensci_sku"],
                       "quantity": line["quantity"], "purpose": line.get("purpose", DEFAULT_PURPOSE)}
                      for index, line in enumerate(lines)]}


def bom_request_digest(document: Mapping[str, Any]) -> str:
    """The lowercase hex SHA-256 of ``canonical_json_bytes(bom_normal_form(document))``: the purchase request a review
    file belongs to (``bom_request_sha256``)."""

    return hashlib.sha256(canonical_json_bytes(bom_normal_form(document))).hexdigest()


def review_of(response: Mapping[str, Any]) -> dict[str, Any] | None:
    """The line review of a quote answer (``resolution.bom_review``), or None (an earlier service answers without)."""

    resolution = response.get("resolution") if isinstance(response, Mapping) else None
    review = resolution.get("bom_review") if isinstance(resolution, Mapping) else None
    return dict(review) if isinstance(review, Mapping) else None


def changed_lines(review: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The review lines whose status is not ``OK``, in order."""

    return [dict(line) for line in review.get("lines", ()) if isinstance(line, Mapping) and line.get("status") != OK]


def _line_key(line: Mapping[str, Any]) -> tuple[Any, Any, Any, Any]:
    return line.get("line_id"), line.get("opensci_sku"), line.get("quantity"), line.get("purpose", DEFAULT_PURPOSE)


def review_document(submitted: Mapping[str, Any], review: Mapping[str, Any], resolution_id: str | None, *,
                    bom_request_sha256: str | None = None, round_number: int = FIRST_ROUND,
                    earlier_decisions: Sequence[Sequence[Mapping[str, Any]]] = ()) -> dict[str, Any]:
    """The review file (module docstring): with ``resolution_id`` (a persisted CHANGES_REQUIRED quote) a proposed
    confirmation that keeps every OK line and removes every changed one; without it (no line could be supplied) none.
    ``submitted`` is the body that was sent; ``bom_request_sha256`` the request the review belongs to (default: the
    digest of ``submitted``, which is right for the first review only); ``round_number`` its ``round``;
    ``earlier_decisions`` the decisions of the confirmations sent before ``submitted`` (``next_earlier_decisions`` of
    the review file confirmed)."""

    if not isinstance(round_number, int) or isinstance(round_number, bool) or round_number < FIRST_ROUND:
        raise ValueError("round_number is a whole number of at least 1")
    if round_number > FIRST_ROUND and bom_request_sha256 is None:
        raise ValueError("a later round names the BOM of the first round (bom_request_sha256)")
    if len(earlier_decisions) != max(round_number - 2, 0):
        raise ValueError("a round-n review records the decisions of the n - 2 confirmations before its submitted one")
    digest = bom_request_sha256 if bom_request_sha256 is not None else bom_request_digest(submitted)
    document: dict[str, Any] = {"schema": REVIEW_SCHEMA, "schema_version": REVIEW_SCHEMA_VERSION, "resolution_id": resolution_id,
                                "bom_request_sha256": digest, "round": round_number,
                                "earlier_decisions": [[dict(decision) for decision in decisions]
                                                      for decisions in earlier_decisions],
                                "submitted": dict(submitted), "bom_review": dict(review)}
    if resolution_id is not None:
        lines = [{"line_id": line["line_id"], "opensci_sku": line["opensci_sku"], "quantity": line["quantity"],
                  "purpose": line.get("purpose", DEFAULT_PURPOSE)}
                 for line in review.get("lines", ()) if isinstance(line, Mapping) and line.get("status") == OK]
        decisions = [{"line_id": line["line_id"], "decision": "REMOVED"} for line in changed_lines(review)]
        document["proposed_confirmation"] = {"schema": PART_LIST_SCHEMA, "schema_version": "2", "lines": lines,
                                             "confirmed_changes": {"resolution_id": resolution_id, "decisions": decisions}}
    return document


def _apply(review_lines: Sequence[Mapping[str, Any]], decisions: Mapping[str, Mapping[str, Any]]) -> list[tuple]:
    expected = []
    for line in review_lines:
        decision = decisions.get(line["line_id"]) if isinstance(line.get("line_id"), str) else None
        if line.get("status") == OK or decision is None:
            expected.append(_line_key(line))
        elif decision.get("decision") == "QUANTITY_CHANGED":
            expected.append((line.get("line_id"), line.get("opensci_sku"), decision.get("quantity"),
                             line.get("purpose", DEFAULT_PURPOSE)))
        elif decision.get("decision") == "SUBSTITUTED":
            expected.append((line.get("line_id"), decision.get("opensci_sku"), decision.get("quantity"),
                             line.get("purpose", DEFAULT_PURPOSE)))
    return expected


def confirmation_problems(review: Mapping[str, Any], body: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The reasons ``body`` (a version-2 BOM with ``confirmed_changes``) does not confirm ``review`` (the service's
    rule, module docstring), sorted by line id and reason; empty when it does. A ``QUANTITY_CHANGED`` or
    ``SUBSTITUTED`` quantity above the ``limit`` of an ``ABOVE_LIMIT`` line is ``DOES_NOT_RESOLVE`` with that ``limit``
    (a line without a whole ``limit`` is left to the service). It never raises on JSON of another shape: a decision
    that is not an object or whose ``line_id`` is not a text is ``UNKNOWN_LINE`` (``purchase_bom_body`` refuses those
    first)."""

    review = review if isinstance(review, Mapping) else {}
    body = body if isinstance(body, Mapping) else {}
    raw_lines = review.get("lines") if isinstance(review.get("lines"), list) else []
    review_lines = [line for line in raw_lines if isinstance(line, Mapping)]
    by_id = {line["line_id"]: line for line in review_lines if isinstance(line.get("line_id"), str)}
    changes = body.get("confirmed_changes") if isinstance(body.get("confirmed_changes"), Mapping) else {}
    raw = changes.get("decisions") if isinstance(changes.get("decisions"), list) else []
    problems: list[dict[str, Any]] = []
    decisions: dict[str, Mapping[str, Any]] = {}
    for decision in raw:
        line_id = decision.get("line_id") if isinstance(decision, Mapping) else None
        if not isinstance(line_id, str):
            problems.append({"line_id": None, "reason": "UNKNOWN_LINE"})
            continue
        kind = decision.get("decision")
        if kind not in DECISIONS:
            problems.append({"line_id": line_id, "reason": "UNKNOWN_DECISION"})
            continue
        if line_id in decisions:
            problems.append({"line_id": line_id, "reason": "DUPLICATE_DECISION"})
            continue
        decisions[line_id] = decision
        line = by_id.get(line_id)
        if line is None:
            problems.append({"line_id": line_id, "reason": "UNKNOWN_LINE"})
        elif line.get("status") == OK:
            problems.append({"line_id": line_id, "reason": "NOT_FLAGGED"})
        elif kind == "QUANTITY_CHANGED" and line.get("status") in UNSUPPLIABLE:
            problems.append({"line_id": line_id, "reason": "DOES_NOT_RESOLVE"})
        elif kind in QUANTITY_DECISIONS and line.get("status") == ABOVE_LIMIT and _whole_quantity(line.get("limit")) \
                and _whole_quantity(decision.get("quantity")) and decision["quantity"] > line["limit"]:
            problems.append({"line_id": line_id, "reason": "DOES_NOT_RESOLVE", "limit": line["limit"]})
    for line in review_lines:
        line_id = line.get("line_id")
        if line.get("status") != OK and not (isinstance(line_id, str) and line_id in decisions):
            problems.append({"line_id": line_id if isinstance(line_id, str) else None, "reason": "MISSING_DECISION"})
    lines = [line for line in body["lines"] if isinstance(line, Mapping)] if isinstance(body.get("lines"), list) else []
    if any("line_id" not in line for line in lines):
        problems.append({"line_id": None, "reason": "LINE_IDS_REQUIRED"})
    expected = _apply(review_lines, decisions)
    submitted = [_line_key(line) for line in lines]
    if not problems and submitted != expected:
        first = next((i for i, (a, b) in enumerate(zip(expected, submitted)) if a != b), min(len(expected), len(submitted)))
        problems.append({"line_id": None, "reason": "LINES_DIFFER", "expected_line_ids": [k[0] for k in expected],
                         "submitted_line_ids": [k[0] for k in submitted], "first_difference": first})
    return sorted(problems, key=lambda p: (str(p.get("line_id") or ""), p["reason"]))


def _not_possible(message: str, **details: Any) -> BomReviewError:
    return BomReviewError(CONFIRMATION_NOT_POSSIBLE, message, details=details)


def review_round(review_file: Mapping[str, Any]) -> int:
    """The ``round`` of a review file that ``check_review_binding`` accepted."""

    return int(review_file["round"])


def _decisions_of(body: Any) -> list[Any] | None:
    changes = body.get("confirmed_changes") if isinstance(body, Mapping) else None
    decisions = changes.get("decisions") if isinstance(changes, Mapping) else None
    return list(decisions) if isinstance(decisions, list) else None


def next_earlier_decisions(review_file: Mapping[str, Any]) -> list[list[dict[str, Any]]]:
    """The ``earlier_decisions`` of the review that answers the confirmation of ``review_file`` (one that
    ``check_review_binding`` accepted): its own, then -- after the first review -- the decisions of its ``submitted``
    confirmation."""

    if review_round(review_file) == FIRST_ROUND:
        return []
    return [*([dict(decision) for decision in decisions] for decisions in review_file.get("earlier_decisions", ())),
            [dict(decision) for decision in _decisions_of(review_file["submitted"]) or ()]]


def _replayed_lines(bom_document: Mapping[str, Any], rounds: Sequence[Any]) -> list[tuple] | None:
    """The BOM's lines (normal form) with each confirmation's decisions applied in order, as line keys; None when a
    decision names no current line, repeats a line within its confirmation, or is not a decision."""

    current = {line["line_id"]: dict(line) for line in bom_normal_form(bom_document)["lines"]}
    for decisions in rounds:
        try:
            _check_decisions(decisions)
        except BomReviewError:
            return None
        for decision in decisions:
            line_id, kind = decision["line_id"], decision["decision"]
            if line_id not in current:
                return None
            if kind == "REMOVED":
                del current[line_id]
                continue
            current[line_id]["quantity"] = decision["quantity"]
            if kind == "SUBSTITUTED":
                current[line_id]["opensci_sku"] = decision["opensci_sku"]
    return [_line_key(line) for line in current.values()]


def _submitted_is_the_bom(bom_document: Mapping[str, Any], review_file: Mapping[str, Any], round_number: int) -> bool:
    """Whether the review's ``submitted`` body is the request of ``bom_document`` (module docstring)."""

    submitted = review_file.get("submitted")
    if not isinstance(submitted, Mapping):
        return False
    try:
        lines = purchase_bom_body(submitted, schema_version="2")["lines"]
    except BomReviewError:
        return False
    earlier = review_file.get("earlier_decisions", [])
    if round_number == FIRST_ROUND:
        # A plain quote can already carry a confirmation, but no earlier round belongs to this review.
        return earlier == [] and bom_request_digest(submitted) == bom_request_digest(bom_document)
    own = _decisions_of(submitted)
    if not isinstance(earlier, list) or len(earlier) != round_number - 2 or own is None:
        return False
    if any("line_id" not in line for line in lines):
        return False
    return _replayed_lines(bom_document, [*earlier, own]) == [_line_key(line) for line in lines]


def _review_is_of_submitted(review_file: Mapping[str, Any]) -> bool:
    """Whether the review file's ``bom_review`` lists exactly the lines of its ``submitted`` body (normal form), in
    order: the service reviews every submitted line in request order, with its id, part number, quantity and purpose."""

    review, submitted = review_file.get("bom_review"), review_file.get("submitted")
    if not isinstance(review, Mapping) or not isinstance(review.get("lines"), list) or not isinstance(submitted, Mapping):
        return False
    try:
        expected = [_line_key(line) for line in bom_normal_form(submitted)["lines"]]
    except BomReviewError:
        return False
    return [_line_key(line) if isinstance(line, Mapping) else None for line in review["lines"]] == expected


def _inconsistent(message: str, digest: str, recorded: Any, round_number: int) -> BomReviewError:
    return BomReviewError(CONFIRMATION_BOM_MISMATCH, message,
                           details={"bom_request_sha256": digest, "review_bom_request_sha256": recorded,
                                    "reason": REVIEW_INCONSISTENT, "round": round_number})


def check_review_binding(bom_document: Mapping[str, Any], review_file: Any) -> None:
    """Check that this review belongs to the purchase request of ``bom_document`` before sending anything.

    ``CONFIRMATION_NOT_POSSIBLE`` covers a non-review file, missing BOM binding or stored quote, and a missing
    ``earlier_decisions`` field from round 3 onward. ``CONFIRMATION_BOM_MISMATCH`` identifies a different BOM by its
    digest, or an inconsistent review (``details.reason`` ``REVIEW_INCONSISTENT``). The submitted lines must match the
    original BOM with the recorded decisions applied, and the service must have reviewed those same lines.
    """

    if not isinstance(review_file, Mapping) or review_file.get("schema") != REVIEW_SCHEMA:
        raise _not_possible(f"the file is not a review file ({REVIEW_SCHEMA}) written by 'os-optics order quote'")
    recorded, round_number = review_file.get("bom_request_sha256"), review_file.get("round")
    if not isinstance(recorded, str) or not _SHA256_HEX.fullmatch(recorded) or not isinstance(round_number, int) \
            or isinstance(round_number, bool) or round_number < FIRST_ROUND:
        raise _not_possible("this review file does not name the BOM it belongs to (it was written by an earlier "
                            "os-optics, or edited): quote the BOM again (os-optics order quote BOM.json) and confirm the "
                            "new review", fields=["bom_request_sha256", "round"])
    if not review_file.get("resolution_id"):
        raise _not_possible("this review has no quote to confirm: no line of the BOM could be supplied, so nothing was "
                            "stored; change the BOM and quote it again", resolution_id=review_file.get("resolution_id"))
    digest = bom_request_digest(bom_document)
    if digest != recorded:
        raise BomReviewError(CONFIRMATION_BOM_MISMATCH, "the review file belongs to another BOM than the one named; "
                              "nothing was sent", details={"bom_request_sha256": digest, "review_bom_request_sha256": recorded})
    if round_number > 2 and "earlier_decisions" not in review_file:
        raise _not_possible(f"review round {round_number} is missing the history of earlier decisions (earlier_decisions). "
                            "To confirm changes, quote the BOM again and use the new review.",
                            fields=["earlier_decisions"], round=round_number)
    if not _submitted_is_the_bom(bom_document, review_file, round_number):
        raise _inconsistent("the review file's submitted body is not the BOM it names "
                            + ("" if round_number == FIRST_ROUND else "with the recorded decisions applied ")
                            + "(the file was edited); nothing was sent", digest, recorded, round_number)
    if not _review_is_of_submitted(review_file):
        raise _inconsistent("the review file's bom_review does not list the lines of its submitted body (the file was "
                            "edited); nothing was sent", digest, recorded, round_number)


def check_confirmation_binding(bom_document: Mapping[str, Any], review_file: Mapping[str, Any],
                               body: Mapping[str, Any]) -> None:
    """Refuse a confirmation ``body`` (``confirmation_body`` of ``review_file``, which ``check_review_binding`` accepted
    for ``bom_document``) that is not the BOM's lines (normal form) with every recorded decision applied -- those of
    ``earlier_decisions``, of the ``submitted`` confirmation after the first review, and the body's own -- line by line
    (``CONFIRMATION_BOM_MISMATCH``, ``details.reason`` ``REVIEW_INCONSISTENT``; nothing is sent)."""

    round_number = review_round(review_file)
    recorded = review_file.get("bom_request_sha256")
    rounds = [] if round_number == FIRST_ROUND else [*review_file.get("earlier_decisions", []),
                                                     _decisions_of(review_file.get("submitted"))]
    lines = body.get("lines") if isinstance(body.get("lines"), list) else []
    sent = [_line_key(line) if isinstance(line, Mapping) and "line_id" in line else None for line in lines]
    expected = _replayed_lines(bom_document, [*rounds, _decisions_of(body)])
    if expected is None or None in sent or sent != expected:
        raise _inconsistent("the confirmation is not the BOM it names with the recorded decisions applied (the review "
                            "file was edited); nothing was sent", bom_request_digest(bom_document), recorded, round_number)


def confirmation_body(review_file: Mapping[str, Any]) -> dict[str, Any]:
    """The body ``--confirm REVIEW.json`` sends: the review file's ``proposed_confirmation`` (as edited), checked
    against its review first (module docstring). Raises ``BomReviewError`` ``CONFIRMATION_NOT_POSSIBLE`` (a review
    without a persisted quote, or not a review file) or ``CONFIRMATION_INCONSISTENT`` (``details.problems``)."""

    if not isinstance(review_file, Mapping) or review_file.get("schema") != REVIEW_SCHEMA:
        raise BomReviewError(CONFIRMATION_NOT_POSSIBLE, f"the file is not a review file ({REVIEW_SCHEMA}) written by "
                              "'os-optics order quote'")
    resolution_id = review_file.get("resolution_id")
    proposed = review_file.get("proposed_confirmation")
    review = review_file.get("bom_review")
    if not resolution_id or not isinstance(proposed, Mapping) or not isinstance(review, Mapping):
        raise BomReviewError(CONFIRMATION_NOT_POSSIBLE, "this review has no quote to confirm: no line of the BOM could be "
                              "supplied, so nothing was stored; change the BOM and quote it again",
                              details={"resolution_id": resolution_id})
    body = _purchase_body(proposed, schema_version="2", with_review=True)
    changes = body.get("confirmed_changes")
    if not isinstance(changes, Mapping) or changes.get("resolution_id") != resolution_id:
        raise BomReviewError(CONFIRMATION_INCONSISTENT, "the confirmation names another quote than the review",
                              details={"resolution_id": resolution_id,
                                       "problems": [{"line_id": None, "reason": "OTHER_RESOLUTION"}]})
    problems = confirmation_problems(review, body)
    if problems:
        raise BomReviewError(CONFIRMATION_INCONSISTENT, "the confirmed changes do not turn the reviewed lines into the "
                              "submitted lines (details.problems); nothing was sent",
                              details={"resolution_id": resolution_id, "problems": problems})
    return body
