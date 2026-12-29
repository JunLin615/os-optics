"""Convert a radial optical path in millimetres to the native phase in radians."""

from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext

from .._vendor.shared_contracts.design_catalog.optical_catalog import MAX_DIFFRACTIVE_ORDER
from .csv_table import NUMBER_MAX, NUMBER_MIN
from .errors import PrescriptionErrorCode as E, SourceLocation, refuse
from .ir import CONVERSION_DIGITS, IrDiffractive

_NM_PER_MM = 1_000_000  # Exact integer for Decimal arithmetic.

_TWO_PI = Decimal("6.283185307179586476925286766559005768394")


def radial_phase(location: SourceLocation, unit: str, refracting: bool,
                 order: Decimal, order_location: SourceLocation,
                 wavelength: Decimal, wavelength_location: SourceLocation, nm_per_unit: int | Decimal,
                 terms: tuple[Decimal, ...]) -> IrDiffractive:
    """At R = 1 mm, A_i = 2π c_i / λ₀. The traced order multiplies the phase only in the engine."""
    if not refracting or unit != "mm":
        raise refuse(E.UNSUPPORTED_FEATURE, "radial phase requires a refracting face and millimetre lens units", location)
    if order != order.to_integral_value() or order.copy_abs() > MAX_DIFFRACTIVE_ORDER:
        raise refuse(E.VALUE_INVALID, f"expected integer diffraction order within ±{MAX_DIFFRACTIVE_ORDER}", order_location)
    if wavelength <= 0:
        raise refuse(E.VALUE_INVALID, "expected positive construction wavelength", wavelength_location)
    with localcontext(Context(prec=CONVERSION_DIGITS, rounding=ROUND_HALF_EVEN)):
        scale = _TWO_PI * _NM_PER_MM / (wavelength * nm_per_unit)
        coefficients = tuple(scale * value for value in terms)
    if any(a and not NUMBER_MIN <= a.copy_abs() <= NUMBER_MAX for a in coefficients):
        raise refuse(E.VALUE_INVALID, "phase coefficient outside supported numeric range", location)
    return IrDiffractive(location, Decimal(1), coefficients, int(order))
