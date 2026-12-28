"""Shared axial bounds for the importer and the sequential writer."""

from decimal import Decimal

from .._vendor.shared_contracts.design_catalog import PrescriptionSurfaceV1


#: The envelope is rounded outward to this step (mm).
ENVELOPE_QUANTUM = Decimal("0.000001")
#: Bound refinement work per face. Unresolved intervals retain their conservative outer bounds.
_MAX_ENVELOPE_SPLITS = 4096
#: Refining an extremum to a hundredth of the outward rounding step is sufficient (mm).
_ENVELOPE_REFINEMENT_MM = ENVELOPE_QUANTUM / 100


def radial_quadratic(sag) -> Decimal | None:
    """Physical A2 in 1/mm for an additive XY term a (x² + y²) / R². Other shapes are not radial here."""
    if getattr(sag, "kind", None) != "XY_POLYNOMIAL":
        return None
    terms = {(t.x_power, t.y_power): Decimal(t.value_mm) for t in sag.terms}
    if set(terms) != {(2, 0), (0, 2)} or terms[(2, 0)] != terms[(0, 2)] or not terms[(2, 0)]:
        return None
    return terms[(2, 0)] / Decimal(sag.normalization_radius_mm) ** 2


def radial_sag_range(profile: PrescriptionSurfaceV1, edge: Decimal) -> tuple[Decimal, Decimal]:
    """Enclose a radial (or cylindrical) sag from its vertex to its own edge, including interior extrema.

    The conic slope is monotone up to a possible vertical tangent. Bound the polynomial slope by
    interval Horner evaluation in r. Wherever the sum can change sign, bound the sag from both
    endpoints and subdivide until the bracket cannot matter on the envelope scale. Even on reaching
    the work limit, keep the outer bounds, never just a sampled extremum.
    """
    zero = Decimal(0)
    # EVENASPH and XASPHERE encode the quadratic coefficient as an additive XY shape.
    a2 = zero if profile.sag is None else radial_quadratic(profile.sag)
    if a2 is None:
        raise ValueError("a non-radial sag needs a directional envelope")

    def value(r: Decimal) -> Decimal:
        # profile_sag takes the squared profile coordinate, including for cylinders.
        return profile.profile_sag(r * r) + a2 * r * r

    end = value(edge)
    if not a2 and not profile.aspheric_coefficients and not profile.odd_aspheric_coefficients and not profile.linear_sag_coefficient:
        return min(zero, end), max(zero, end)

    radius = Decimal(profile.radius_mm) if profile.radius_mm else None
    conic = 1 + Decimal(profile.conic or 0)
    linear = Decimal(profile.linear_sag_coefficient or 0)
    terms = [2 * a2]
    for first, coefficients in ((3, profile.odd_aspheric_coefficients), (4, profile.aspheric_coefficients)):
        for j, coefficient in enumerate(coefficients or ()):
            n = first + 2 * j
            while len(terms) < n - 1:
                terms.append(zero)
            terms[n - 2] = n * Decimal(coefficient)

    def conic_slope(r: Decimal) -> Decimal:
        if radius is None:
            return zero
        disc = radius * radius - conic * r * r
        return (r / disc.sqrt() if disc > 0 else Decimal("Infinity")).copy_sign(radius)

    low, high = min(zero, end), max(zero, end)
    stack = [(zero, edge, zero, end, zero, conic_slope(edge))]
    splits_left = _MAX_ENVELOPE_SPLITS
    while stack:
        a, b, za, zb, ca, cb = stack.pop()
        lo = hi = zero
        for coefficient in reversed(terms):
            lo = coefficient + lo * (a if lo >= 0 else b)
            hi = coefficient + hi * (b if hi >= 0 else a)
        lo = min(ca, cb) + linear + lo * (a if lo >= 0 else b)
        hi = max(ca, cb) + linear + hi * (b if hi >= 0 else a)
        if lo >= 0 or hi <= 0:
            continue  # monotone, both endpoints already included

        width = b - a
        bottom = max(za + lo * width, zb - hi * width)
        top = min(za + hi * width, zb - lo * width)
        if bottom >= low and top <= high:
            continue
        mid = (a + b) / 2
        if (splits_left == 0 or mid in (a, b)
                or max(low - bottom, top - high) <= _ENVELOPE_REFINEMENT_MM):
            low, high = min(low, bottom), max(high, top)
            continue
        splits_left -= 1
        zm = value(mid)
        cm = conic_slope(mid)
        low, high = min(low, zm), max(high, zm)
        stack.append((mid, b, zm, zb, cm, cb))
        stack.append((a, mid, za, zm, ca, cm))
    return low, high
