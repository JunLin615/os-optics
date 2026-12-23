"""Purchase BOMs for the commercial client.

The local checks and review documents live in os_optics.local.bom_review so an offline host can use them
without importing the client. This adapter translates refusals to LocalInputError and checks output paths.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from functools import wraps
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

from ..local import bom_review as _review
from ..local.bom_review import (CHANGES_REQUIRED, CONFIRMATION_BOM_MISMATCH, CONFIRMATION_INCONSISTENT,
                                CONFIRMATION_NOT_POSSIBLE, ORDERABLE, REVIEW_SCHEMA, changed_lines, confirmation_problems,
                                next_earlier_decisions, review_of, review_round)
from ..output_files import staged_path
from .errors import LocalInputError, Recovery

REVIEW_INCONSISTENT = _review.REVIEW_INCONSISTENT
BOM_INVALID = _review.BOM_INVALID
REVIEW_OUT_COLLISION = "REVIEW_OUT_COLLISION"
REVIEW_OUT_UNWRITABLE = "REVIEW_OUT_UNWRITABLE"
#: The ``reason`` of the service's ``BOM_CONFIRMATION_INVALID`` problem for a quote that already records the most
#: confirmation rounds one quote can carry (``max_rounds``): the BOM is quoted again, without ``confirmed_changes``.
TOO_MANY_ROUNDS = "TOO_MANY_ROUNDS"
#: The ``reason`` of a ``REVIEW_OUT_COLLISION`` (``details.staged_path`` when it is the temporary name that collides).
SAME_AS_BOM = "SAME_AS_BOM"
SAME_AS_REVIEW = "SAME_AS_REVIEW"
IS_DIRECTORY = "IS_DIRECTORY"
#: The ``reason`` of a ``REVIEW_OUT_UNWRITABLE``.
PARENT_MISSING = "PARENT_MISSING"
PARENT_NOT_A_DIRECTORY = "PARENT_NOT_A_DIRECTORY"
NOT_CREATABLE = "NOT_CREATABLE"
READ_ONLY = "READ_ONLY"
#: The ``error`` of a Windows ``NOT_CREATABLE`` refused by its name before any file is touched: a name in the device
#: namespace (``\\.\``), an NTFS alternate data stream (``NAME:STREAM``), or a name Windows reserves
#: (``os.path.isreserved``: a device name such as ``NUL`` or ``CON`` with any extension, a name ending in a dot or space,
#: a character a file name cannot hold).
DEVICE_NAMESPACE = "DEVICE_NAMESPACE"
ALTERNATE_DATA_STREAM = "ALTERNATE_DATA_STREAM"
RESERVED_NAME = "RESERVED_NAME"
#: The permissions of the temporary file ``review_out_unwritable`` creates and removes at once (readable by its owner only).
PROBE_FILE_MODE = 0o600
#: The reserved-name rules of ``ntpath.isreserved`` (Python 3.13), for the Pythons before it.
_WINDOWS_RESERVED_CHARACTERS = frozenset({chr(code) for code in range(32)} | set('"*:<>?|/\\'))
_WINDOWS_DEVICE_NAMES = frozenset({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
                                  | {f"{port}{digit}" for port in ("COM", "LPT") for digit in "123456789\xb9\xb2\xb3"})

_Args = ParamSpec("_Args")
_Result = TypeVar("_Result")


def _client_check(check: Callable[_Args, _Result]) -> Callable[_Args, _Result]:
    """Keep the client exception and recovery code at the client boundary."""

    @wraps(check)
    def checked(*args: _Args.args, **kwargs: _Args.kwargs) -> _Result:
        try:
            return check(*args, **kwargs)
        except _review.BomReviewError as exc:
            raise LocalInputError(exc.code, str(exc), details=exc.details, recovery=Recovery.FIX_REQUEST) from exc

    return checked


purchase_bom_body = _client_check(_review.purchase_bom_body)
bom_normal_form = _client_check(_review.bom_normal_form)
bom_request_digest = _client_check(_review.bom_request_digest)
review_document = _client_check(_review.review_document)
check_review_binding = _client_check(_review.check_review_binding)
check_confirmation_binding = _client_check(_review.check_confirmation_binding)
confirmation_body = _client_check(_review.confirmation_body)


def _same_file(path: Path, other: str | Path) -> bool:
    if os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(other)):
        return True
    try:
        return path.exists() and path.samefile(other)
    except OSError:
        return False


def review_out_problem(out: str | Path, inputs: Mapping[str, str | Path]) -> dict[str, Any] | None:
    """Why the review file cannot be written to ``out`` without touching an input, or None: ``out`` is an existing
    directory (``IS_DIRECTORY``), or ``out`` or its temporary name (``output_files.staged_path``, which the writer
    deletes and creates; ``details.staged_path``) is one of ``inputs`` (``{reason: path}``, e.g. ``{SAME_AS_BOM:
    BOM.json}``), whatever the spelling: the same absolute name (``./`` and ``..`` resolved, the case of Windows), or
    the same file (``Path.samefile``: the case of a case-insensitive file system, a symbolic or hard link)."""

    target = Path(out)
    if os.path.isdir(target):
        return {"review_out": str(out), "reason": IS_DIRECTORY}
    written: list[tuple[Path, dict[str, str]]] = [(target, {})]
    if target.name:  # (a path without a final name, such as the Windows device namespace's //./NUL, has no temporary one)
        staged = staged_path(target)
        written.append((staged, {"staged_path": str(staged)}))
    for path_written, extra in written:
        for reason, path in inputs.items():
            if _same_file(path_written, path):
                return {"review_out": str(out), "reason": reason, "input": str(path), **extra}
    return None


def _windows_reserved_name(name: str) -> bool:
    """Whether Windows reserves the file name ``name`` (``ntpath.isreserved`` of Python 3.13 for one name)."""

    if name[-1:] in (".", " "):
        return name not in (".", "..")
    if _WINDOWS_RESERVED_CHARACTERS.intersection(name):
        return True
    return name.partition(".")[0].rstrip(" ").upper() in _WINDOWS_DEVICE_NAMES


def _windows_name_error(out: str | Path, target: Path) -> str | None:
    """Why Windows cannot hold the final name of ``out`` as a file, or None (only on Windows)."""

    if os.name != "nt":
        return None
    if os.fspath(out).replace("/", "\\").startswith("\\\\.\\"):
        return DEVICE_NAMESPACE
    if ":" in target.name:  # (``Path.name`` holds no drive)
        return ALTERNATE_DATA_STREAM
    if getattr(os.path, "isreserved", _windows_reserved_name)(target.name):
        return RESERVED_NAME
    return None


def review_out_unwritable(out: str | Path) -> dict[str, Any] | None:
    """Why the review file cannot be written to ``out``, or None. On Windows, a final name the file system cannot hold
    as a file, refused before anything is touched (``NOT_CREATABLE``, ``details.error`` ``DEVICE_NAMESPACE``,
    ``ALTERNATE_DATA_STREAM`` or ``RESERVED_NAME``); its directory does not exist (``PARENT_MISSING``) or is not a
    directory (``PARENT_NOT_A_DIRECTORY``); on Windows, an existing file at ``out`` that is read-only, which cannot be
    replaced there (``READ_ONLY``; elsewhere a read-only file is replaced); or its temporary name cannot be created there
    (``NOT_CREATABLE``, ``details.error``: a name the file system cannot hold, a directory that cannot be written, a
    temporary file an earlier attempt left that cannot be removed). The probe removes such a leftover, then creates the
    temporary name exclusively and removes it at once. Call it after ``review_out_problem``, which makes sure that name
    is no input."""

    target = Path(out)
    parent = target.parent
    details: dict[str, Any] = {"review_out": str(out), "directory": str(parent)}
    name_error = _windows_name_error(out, target)
    if name_error is not None:
        return {**details, "reason": NOT_CREATABLE, "error": name_error}
    if not os.path.lexists(parent):
        return {**details, "reason": PARENT_MISSING}
    if not os.path.isdir(parent):
        return {**details, "reason": PARENT_NOT_A_DIRECTORY}
    if os.name == "nt" and os.path.lexists(target) and not os.access(target, os.W_OK):
        return {**details, "reason": READ_ONLY}
    staged = staged_path(target)
    if os.path.isdir(staged):
        return {**details, "reason": NOT_CREATABLE, "staged_path": str(staged), "error": "IsADirectoryError"}
    try:
        if os.path.lexists(staged):
            os.unlink(staged)  # (left by an earlier attempt; the writer would delete it too)
        os.close(os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PROBE_FILE_MODE))
    except (OSError, ValueError) as exc:
        return {**details, "reason": NOT_CREATABLE, "staged_path": str(staged), "error": type(exc).__name__}
    try:
        os.unlink(staged)
    except OSError as exc:
        return {**details, "reason": NOT_CREATABLE, "staged_path": str(staged), "error": type(exc).__name__}
    return None


__all__ = [
    "CHANGES_REQUIRED",
    "CONFIRMATION_BOM_MISMATCH",
    "CONFIRMATION_INCONSISTENT",
    "CONFIRMATION_NOT_POSSIBLE",
    "ORDERABLE",
    "REVIEW_OUT_COLLISION",
    "REVIEW_OUT_UNWRITABLE",
    "REVIEW_SCHEMA",
    "TOO_MANY_ROUNDS",
    "bom_normal_form",
    "bom_request_digest",
    "changed_lines",
    "check_confirmation_binding",
    "check_review_binding",
    "confirmation_body",
    "confirmation_problems",
    "next_earlier_decisions",
    "purchase_bom_body",
    "review_document",
    "review_of",
    "review_out_problem",
    "review_out_unwritable",
    "review_round",
]
