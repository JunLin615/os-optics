"""Per-SKU allowances for provisional fits. Never change the underlying measured geometry."""

from math import isclose
from typing import Literal

from pydantic import ValidationError

from .._vendor.shared_contracts.base import StrictContractModel
from .component_trials import TrialError
from .kernel.geometry import YawBox, overlap_depth
from .mechanical.model import Finite, NonNegative

_LIMIT_ROUNDOFF_MM = 1e-12


class PartSettings(StrictContractModel):
    basis: Literal["PREVIEW_ASSUMPTION", "CAD_DERIVED", "DATASHEET"]
    entry_diameter_mm: NonNegative = 0
    thickness_mm: NonNegative = 0
    envelope_mm: NonNegative = 0
    neutral_bounds_mm: tuple[Finite, Finite, Finite, Finite, Finite, Finite] | None = None


def read_settings(document, identities):
    """Bind settings to actual mechanical identities, including base members used as supports."""
    if "part_settings" not in document:
        return {}
    rows = document["part_settings"]
    if not isinstance(rows, dict) or not rows or not rows.keys() <= identities.keys():
        raise TrialError("INVALID_PART_SETTINGS")
    for sku, row in rows.items():
        try:
            parsed = PartSettings.model_validate(row)
        except ValidationError as exc:
            raise TrialError("INVALID_PART_SETTINGS", sku=sku) from exc
        if len(row) < 2 or None in row.values():
            raise TrialError("INVALID_PART_SETTINGS", sku=sku)
        if box := parsed.neutral_bounds_mm:
            part = identities[sku]
            shape = part.get("collision", {})
            outer = shape.get("bounds_mm")
            if (parsed.basis != "CAD_DERIVED" or shape.get("mode") != "solid" or not outer
                    or part.get("kind") != "MOUNT" or part.get("mount_kind") != "ROTATION"
                    or any(not outer[i] <= box[i] < box[i+3] <= outer[i+3] for i in range(3))
                    or not box[0] < 0 < box[3] or not box[1] < 0 < box[4]
                    or not box[2] <= 0 < part["centre_height_mm"] < box[5]):
                raise TrialError("INVALID_NEUTRAL_BOUNDS", sku=sku)
    return rows


def within(shortfall, limit):
    """Keep a decimal boundary inclusive despite binary subtraction. Zero is always strict."""
    return shortfall <= limit or (limit > 0 and isclose(shortfall, limit, rel_tol=0, abs_tol=_LIMIT_ROUNDOFF_MM))


def assess(gap, settings, field):
    """Positive gap means nominal clearance. Negative gap consumes this one allowance."""
    limit = settings.get(field, 0)
    status = "NOMINAL" if gap >= 0 else "CONDITIONAL" if within(-gap, limit) else "EXCEEDS_LIMIT"
    return dict(gap_mm=gap, allowance_mm=limit, status=status, basis=settings.get("basis", "STRICT"))


def separated(first, second, neutral):
    """A second enclosing box can prove separation. Never change the original board or beam checks."""
    a, b = neutral.get(first.owner), neutral.get(second.owner)
    return bool((a and overlap_depth(a, second) <= 0) or (b and overlap_depth(first, b) <= 0)
                or (a and b and overlap_depth(a, b) <= 0))


def neutral_box(part, settings, name, pose, profile, moving):
    bounds = settings.get("neutral_bounds_mm")
    if not bounds or moving or profile != part.get("collision"):
        return None
    return YawBox(name, tuple(bounds[:3]), tuple(bounds[3:]), pose)
