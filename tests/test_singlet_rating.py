"""A clear overload survives either ordering of the flat face and non-returning neighbours (#601)."""

import math

import pytest

from os_optics import builders as B
from os_optics.contracts import ConstantCoating, PowerRating, ProjectSnapshot, Target

from helpers import run


@pytest.mark.parametrize(("front", "back", "extra"), [
    (103.0, math.inf, ()),
    (math.inf, -103.0, ()),
    (205.0, -205.0, (B.beam_dump("D", position=(400, 0, 0), axis=(1, 0, 0), radius_mm=20),)),
    (205.0, -205.0, (B.aperture_stop("A", position=(-50, 0, 0), axis=(1, 0, 0), radius_mm=10),)),
])
def test_singlet_exceeds_declared_peak(front, back, extra):
    coating = ConstantCoating(reflectance_s=0.0025, reflectance_p=0.0025, transmittance_s=0.9975, transmittance_p=0.9975)
    rating = PowerRating(regime="CW", value=2.6, unit="W/cm2", value_definition="PEAK", wavelength_nm=780.0, status="DECLARED",
                         basis="synthetic test", beam_diameter_mm=0.2, beam_diameter_definition="1/E2", polarization="LINEAR")
    lens = B.singlet_lens("L", r1_mm=front, r2_mm=back, thickness_mm=2.8, clear_radius_mm=11.43, material="N-BK7", position=(0, 0, 0))
    faces = tuple(s.model_copy(update={"interaction": s.interaction.model_copy(update={"coating": coating})}) for s in lens.surfaces)
    lens = lens.model_copy(update={"surfaces": faces, "power_ratings": (rating,)})
    laser = B.laser("S", wavelength_nm=780.0, power_W=1.0, waist_radius_mm=0.5, position=(-100, 0, 0), direction=(1, 0, 0))
    target = Target(target_id="u", device_id="L", metric="power_rating_utilization", maximum=1.0)
    result = run(ProjectSnapshot(components=(laser, lens, *extra), targets=(target,)))
    assert result.targets[0].status.value == "FAIL"
    first = next(x for x in result.exposures.surfaces if x.element_id == "L")
    assert first.ratings[0].status == "EXCEEDS_RATING"
