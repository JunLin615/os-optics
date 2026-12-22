"""Recognition of rotationally symmetric terms shared by tracing and finite surfaces."""

from __future__ import annotations

from .._vendor.shared_contracts.common.sag_shapes import XY_POLYNOMIAL, SagForm


def radial_a2(form: SagForm | None) -> float | None:
    """The coefficient of r² in 1/mm for an equal x², y² pair, accounting for the normalization radius."""

    if form is None or form.kind != XY_POLYNOMIAL or len(form.terms) != 2:
        return None
    (i, j, a), (k, m, b) = form.terms
    if a != b or {(i, j), (k, m)} != {(2, 0), (0, 2)}:
        return None
    return a * form.scale * form.scale
