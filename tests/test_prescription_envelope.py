"""The imported unit must enclose the continuous surfaces, including a rim between radial samples."""

from decimal import Decimal

import pytest

from declared_helpers import surface
from os_optics._vendor.shared_contracts.design_catalog import PrescriptionSurfaceV1
from os_optics.local import load_public_catalog
from os_optics.prescription import import_prescription
from os_optics.prescription.profile_bounds import ENVELOPE_QUANTUM, radial_sag_range


@pytest.mark.parametrize("axis", ["", "X", "Y"])
def test_envelope_contains_extrema_between_sample_rings(axis):
    # Front sag = (r² - 1)² / 8 - 1/8, rear sag is the opposite. No sample at 1 mm
    # on a 64-step mesh over this diameter, and the error exceeds the outward rounding step.
    text = f"""surface,radius,thickness,material,semi_diameter,k,a4,cylinder_axis
1,-2,1.4,N-BK7,1.24,-1,0.125,{axis}
2,2,10,,1.24,-1,-0.125,{axis}
"""
    envelope = import_prescription(text, catalog=load_public_catalog()).optical_models[0].model.envelope
    assert Decimal("-0.125002") <= Decimal(envelope.z_min_mm) <= Decimal("-0.125")
    assert Decimal("1.525") <= Decimal(envelope.z_max_mm) <= Decimal("1.525002")


def test_envelope_does_not_extend_a_short_surface_to_a_longer_neighbour():
    text = """surface,radius,thickness,material,semi_diameter,k,a4,mech_semi_diameter
1,-2,1.4,N-BK7,0.74,-1,0.125,0.8
2,inf,10,,1.24,,,1.24
"""
    # The front stops before the minimum. The plateau stays at the sag at 0.8 mm.
    envelope = import_prescription(text, catalog=load_public_catalog()).optical_models[0].model.envelope
    assert Decimal(envelope.z_min_mm) == Decimal("-0.1088")
    assert Decimal(envelope.z_max_mm) == Decimal("1.4")


@pytest.mark.parametrize(("scale", "coefficient"), [("1", "-0.25"), ("4", "-4")])
def test_xy_encoded_quadratic_keeps_the_interior_minimum(scale, coefficient):
    shape = {"kind": "XY_POLYNOMIAL", "normalization_radius_mm": scale,
             "terms": [{"x_power": i, "y_power": 2 - i, "value_mm": coefficient} for i in (0, 2)]}
    profile = PrescriptionSurfaceV1(**surface(1, "0", clear="1.24", sag=shape, aspheric_coefficients=["0.125"]))
    lo, hi = radial_sag_range(profile, Decimal("1.24"))
    exact = profile.sag_at(Decimal("1"))
    assert exact == Decimal("-0.125")
    assert exact - ENVELOPE_QUANTUM <= lo <= exact
    assert 0 <= hi <= ENVELOPE_QUANTUM


def test_vertical_rim_and_linear_sag():
    # r - sqrt(1 - r²) would be monotone. Here the conic opposes the axicon term:
    # 1 - sqrt(1 - r²) - r has its minimum at 1/sqrt(2), and a vertical tangent at 1.
    p = PrescriptionSurfaceV1(**surface(1, "0", clear="1", radius="1", linear_sag_coefficient="-1"))
    lo, hi = radial_sag_range(p, Decimal(1))
    exact = 1 - Decimal(2).sqrt()
    assert exact - ENVELOPE_QUANTUM <= lo <= exact
    assert 0 <= hi <= ENVELOPE_QUANTUM
