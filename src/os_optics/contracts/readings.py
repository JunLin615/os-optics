"""Readings of quantities: a metric read without a requirement (os-optics#59).

A reading names a quantity the way a target does -- its metric and the selectors a target states (the plane, the element,
the source and spectral line, the metric's parameters), in the Project's vocabulary -- and states no comparison. It is
measured by the targets' measurement path (``validation.metrics.measure_targets``): the same beams are selected, the same
number is read and the same model-scope findings qualify it. Its answer is a ``Quantity`` (value, unit, state and
``value_basis``) instead of a pass / fail status.

A reading the Engine cannot answer as written is refused on its own (``ReadingRefusal``), and every other reading of the
request is answered: a selection that matches more than one beam (pair, operand) names each candidate it could read, a
reading that names no source of the Project, a metric that does not exist or a parameter its metric does not take states
the code a declared target would carry (``LocalRunErrorCode``).
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field, model_validator

from .analysis import Quantity
from .base import Id, OmitAbsentFields, StrictModel


class ReadingV1(StrictModel):
    """One quantity to read: ``metric`` (``os-optics results metrics`` describes each) with the selectors of a target of
    that metric (``TargetV1``: ``device_instance_id``, ``observation_id``, ``source_id`` / ``source_id_b``,
    ``wavelength_nm`` / ``wavelength_nm_b`` and the metric's ``parameters``) and no comparison."""

    reading_id: Id
    metric: str = Field(min_length=1)
    device_instance_id: str | None = None
    observation_id: str | None = None
    source_id: str | None = None
    source_id_b: str | None = Field(None, description="Second beam for two-beam metrics.")
    wavelength_nm: float | None = Field(None, gt=0, description="Select one spectral component.")
    wavelength_nm_b: float | None = Field(None, gt=0, description="The second operand's spectral line of a geometric pair metric.")
    parameters: dict[str, float | str] = Field(default_factory=dict, description="The metric's parameters (path_id, crossing_index, ...).")


class ReadingBeam(StrictModel):
    """A beam on a plane as a selection names it."""

    source_id: str
    wavelength_nm: float
    path_id: str
    crossing_index: int = 0


class ReadingCandidate(OmitAbsentFields, StrictModel):
    """One beam (a pair's two beams; ``operand`` ``a`` / ``b``: an operand of a geometric pair metric) an ambiguous selection
    matches."""

    absent_omitted: ClassVar[tuple[str, ...]] = ("operand",)

    operand: Literal["a", "b"] | None = None
    beams: tuple[ReadingBeam, ...] = Field(min_length=1)


class ReadingRefusal(OmitAbsentFields, StrictModel):
    """Why one reading is not answered: ``READING_AMBIGUOUS`` (its selection matches more than one beam, pair or operand:
    ``candidates`` lists each; narrow it with source_id / wavelength_nm / parameters path_id, path_id_a / path_id_b) or the
    code a declared target of the same metric and selectors would carry (``TARGET_INVALID``, ``TARGET_PARAMETER_INVALID``,
    ``UNKNOWN_SOURCE_REFERENCE``)."""

    absent_omitted: ClassVar[tuple[str, ...]] = ("candidates",)

    code: str
    message: str
    candidates: tuple[ReadingCandidate, ...] = ()


class ReadingResultV1(OmitAbsentFields, StrictModel):
    """The answer to one reading: its ``quantity`` (``quantity_id`` the reading id, ``name`` the metric), or its ``refusal``."""

    absent_omitted: ClassVar[tuple[str, ...]] = ("quantity", "refusal")

    reading_id: Id
    metric: str
    quantity: Quantity | None = None
    refusal: ReadingRefusal | None = None

    @model_validator(mode="after")
    def _answered_or_refused(self) -> "ReadingResultV1":
        if (self.quantity is None) == (self.refusal is None):
            raise ValueError(f"reading {self.reading_id!r} has a quantity or a refusal, exactly one")
        return self


__all__ = ["ReadingBeam", "ReadingCandidate", "ReadingRefusal", "ReadingResultV1", "ReadingV1"]
