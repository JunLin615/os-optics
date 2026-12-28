"""Resource limits of one analysis request, independent of any Project or run."""

from __future__ import annotations

from pydantic import Field

from ..base import StrictContractModel


def limit(default: int, meaning: str, cost: str) -> int:
    """A count with a cost model discoverable from the request schema."""
    return Field(default, ge=1, strict=True, description=meaning, json_schema_extra={"preflight_cost": cost})


class WorkLimits(StrictContractModel):
    """Upper bounds on requested counts. Physical validity and convergence are checked separately."""

    def check(self, **counts: int) -> None:
        for name, count in counts.items():
            maximum = getattr(self, name)
            if count > maximum:
                raise ValueError(f"{name} must be at most {maximum}, got {count}. To allow more, raise work_limits.{name}")
