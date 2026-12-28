"""Plane-by-plane reach of sampled reflections and mirror transmissions (#56)."""

import pytest

from os_optics import builders as B
from os_optics.contracts import (ConstantCoating, EngineeringComponentSnapshot, MirrorInteraction, PlaneSurface,
                                 ProjectSnapshot, RefractInteraction)
from os_optics.contracts.components import ExtendedEmitter, SpectralLine

from helpers import run


def _sampled(mirror=False, *, folded=False, traced=False):
    emitter = ExtendedEmitter(source_id="E", spectrum=(SpectralLine(wavelength_nm=550.0, weight=1.0),), power_W=1.0,
                              shape="DISC", size_x_mm=0.2, size_y_mm=0.2, angular_law="COLLIMATED", sample_count=16, seed=1)
    source = EngineeringComponentSnapshot(instance_id="E", emitter=emitter)
    split = ConstantCoating(reflectance_s=0.2, reflectance_p=0.2, transmittance_s=0.8, transmittance_p=0.8)
    inter = MirrorInteraction(coating=split) if mirror else RefractInteraction(coating=split, trace_fresnel_reflection=traced)
    surface = PlaneSurface(surface_id="face", origin_mm=(0.0, 0.0, 10.0), normal=(0.0, 0.0, -1.0),
                           interaction=inter, medium_positive="air", medium_negative="air")
    optic = EngineeringComponentSnapshot(instance_id="A", surfaces=(surface,))
    fold = B.mirror("M", position=(0.0, 0.0, -20.0), normal=(1.0, 0.0, 1.0), up=(0.0, 1.0, 0.0))
    planes = [B.observation_plane(name, position=(0.0, 0.0, z), normal=(0.0, 0.0, 1.0), radius_mm=1.0)
              for name, z in (("front", 5.0), ("back", 20.0))]
    planes.append(B.observation_plane("fold", position=(40.0, 0.0, -20.0), normal=(1.0, 0.0, 0.0), radius_mm=1.0))
    return run(ProjectSnapshot(components=(source, optic, fold) if folded else (source, optic), observations=tuple(planes)))


@pytest.mark.parametrize("mirror", [True, False])
def test_sampled_light_is_charged_only_where_the_branch_can_go(mirror):
    result = _sampled(mirror)
    front, back, side = result.observations
    reached, clear = (back, front) if mirror else (front, back)
    assert result.power_budget.lines[0].conserved
    assert not reached.power_complete
    assert reached.untraced_power_W == pytest.approx(0.8 if mirror else 0.2)
    assert clear.power_complete and clear.untraced_power_W == 0.0
    assert side.power_complete and side.quantity_state.value == "KNOWN"


def test_another_surface_can_turn_the_sampled_reflection_to_a_dark_plane():
    side = _sampled(folded=True).observations[2]
    reference = _sampled(folded=True, traced=True).observations[2]
    assert reference.total_power_W == pytest.approx(0.2)
    assert side.untraced_power_W == pytest.approx(reference.total_power_W)
    assert not side.power_complete
