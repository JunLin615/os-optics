"""Normal-incidence classification across quaternion roll, reversals and resolvable small tilts."""

import math

import pytest

from kernel_fixture import ND_FILTER, ROTATION_DEEP, mount
from os_optics.assembly_plan.kernel import OpticRequest, ResolverPolicyV1
from os_optics.assembly_plan.kernel.models import BeamPathV2
from os_optics.assembly_plan.kernel.resolve import _incidences, oblique_basis, oblique_status


def _optic(roll):
    # Every (a, b, a, b) unit quaternion maps +Z to +X. The roll can perturb |normal| by one ulp.
    a = 1 / math.sqrt(2 * (1 + roll**2))
    return OpticRequest("plate", ND_FILTER.optical_sku, "part_list", (0., 0., 0.),
                        (a, a * roll, a, a * roll), (), ND_FILTER)


def _incidence(optic, distance, slope, offset=0):
    path = BeamPathV2(
        "beam", ((-distance, offset, 0.), (0., offset, 0.), (distance, offset + distance * slope, 0.)),
        ("source", "plate", "end"),
    )
    return _incidences((optic,), [path])["plate"]


@pytest.mark.parametrize("distance", [35.0, -35.0])
def test_rolled_plate_at_normal_incidence_has_no_wall_depth_requirement(distance):
    optic = _optic(16)
    carrier = mount("ROLL", "ROTATION", clear_aperture=20.)
    incidence = _incidence(optic, distance, 0, offset=0.25)
    assert incidence.cos_theta == 1 and incidence.offset_mm == 0.25
    assert oblique_basis(optic, carrier, incidence) == ()
    assert oblique_status(optic, carrier, incidence, ResolverPolicyV1()) == "CLEAR"
    # This does not supply the missing wall depths or a missing clear aperture.
    assert oblique_basis(optic, carrier) == ("retainer_depth_mm", "rear_depth_mm")
    assert oblique_status(optic, ROTATION_DEEP, incidence, ResolverPolicyV1()) == "UNVERIFIED"


@pytest.mark.parametrize("slope", [1e-13, -1e-9, 0.01])
def test_tilt_still_requires_both_depths_even_when_the_dot_product_rounds_to_one(slope):
    optic = _optic(1)
    carrier = mount("ROLL", "ROTATION", clear_aperture=20.)
    incidence = _incidence(optic, 40., slope)
    assert incidence.cos_theta < 1
    assert oblique_basis(optic, carrier, incidence) == ("retainer_depth_mm", "rear_depth_mm")
    assert oblique_status(optic, carrier, incidence, ResolverPolicyV1()) == "UNVERIFIED"
