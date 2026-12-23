"""Thread spellings shared by the plan, its kernel and the assembly preview scene."""

from __future__ import annotations

import re

METRIC_COARSE_PITCH = {"M2": "0.4", "M2.5": "0.45", "M3": "0.5", "M4": "0.7", "M5": "0.8", "M6": "1.0", "M8": "1.25"}


def metric_designation(thread: str) -> str:
    """Add ISO coarse pitch to a bare metric thread (M6 -> M6x1.0). Leave other threads unchanged."""

    return f"{thread}x{METRIC_COARSE_PITCH[thread]}" if thread in METRIC_COARSE_PITCH else thread


def interface_thread(thread: str) -> str:
    """The scene accepts hyphens for imperial fractions. The plan keeps the supplied thread separately."""

    return metric_designation(thread).replace("/", "-")


def same_board_thread(first: str, second: str) -> bool:
    """Match the two spellings of an imperial fraction without equating arbitrary supplier codes."""

    if first == second:
        return True
    fraction, alias = (first, second) if "/" in first else (second, first)
    return re.fullmatch(r"[0-9]+/[0-9]+-[0-9]+", fraction) is not None and interface_thread(fraction) == alias


def format_number(value: float, digits: int = 6) -> str:
    text = f"{round(value, digits) + 0.0:.{digits}f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def board_designation(thread: str, pitch_mm: float) -> str:
    """The complete holder-to-board mate designation, including its hole pitch in mm."""

    return f"{interface_thread(thread)}-GRID{format_number(pitch_mm, 3)}"
