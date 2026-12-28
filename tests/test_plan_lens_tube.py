from types import SimpleNamespace

import pytest

from os_optics.assembly_plan.kernel.lens_seat import LensProfile, LensSurface
from os_optics.assembly_plan.kernel.lens_tube import (
    LensTubeError,
    ThreadInsert,
    solve_lens_tube,
)


def _tube(length=12.7, starts=(1.0, 9.7), *, front_depth=None):
    return SimpleNamespace(
        length_mm=length, outer_diameter_mm=30.5, ring_thread="SM1",
        cad_bore_mm=26.3, ring_opening_mm=23.0, ring_thickness_mm=2.0, ring_starts_mm=starts,
        bore=SimpleNamespace(thread="SM1", gender="INTERNAL", pitch_mm=0.635,
                             nominal_length_mm=length, front_depth_mm=front_depth, rear_depth_mm=None),
    )


def _lens(thickness=3.6, radius=51.5, diameter=25.4):
    return LensProfile(diameter, LensSurface(0.0, radius), LensSurface(thickness, None), 22.86)


def _insert(depth, **kwargs):
    return ThreadInsert("SM1", "EXTERNAL", 0.635, depth, **kwargs)


@pytest.mark.parametrize(("minus", "plus", "aperture"), [(0, None, 0), (21, 18, 18), (None, 20, None)])
def test_ends_limit_the_trial_opening_even_when_the_lens_seats(minus, plus, aperture):
    fit = solve_lens_tube(_tube(), _lens(), mode="DUAL_RING", a_mm=3.,
                          minus=_insert(.5, inner_diameter_mm=minus), plus=_insert(.5, inner_diameter_mm=plus))
    assert fit.contact_status == "TWO_SIDED"
    assert fit.trial_clear_aperture_mm == aperture
    assert ("OPTICAL_PATH_BLOCKED" in fit.signals) == (aperture == 0)


@pytest.mark.parametrize(("thickness", "status", "gap"), [(6.0, "GAP", 0.7), (6.7, "TWO_SIDED", 0.0)])
def test_cad_flat_block(thickness, status, gap):
    fit = solve_lens_tube(_tube(), _lens(thickness, None))
    assert fit.ring_intervals_mm == ((1, 3), (9.7, 11.7))
    assert fit.contact_status == status
    assert fit.gap_mm == pytest.approx(gap)


def test_cad_interference_and_requested_move():
    with pytest.raises(LensTubeError, match="^LENS_RING_INTERFERENCE$"):
        solve_lens_tube(_tube(), _lens(7, None))
    with pytest.raises(LensTubeError, match="^INVALID_LENS_TUBE_POSITION$"):
        solve_lens_tube(_tube(), _lens(), a_mm=3)


@pytest.mark.parametrize("tube", [_tube(), _tube(25.4, (1.0,))])
def test_plano_convex_dual_ring_example(tube):
    fit = solve_lens_tube(tube, _lens(), mode="DUAL_RING", a_mm=3)
    assert fit.origin_s_mm == pytest.approx(1.6996, abs=0.0001)
    assert fit.ring_intervals_mm[0] == (1, 3)
    assert fit.ring_intervals_mm[1] == pytest.approx((5.2996, 7.2996), abs=0.0001)
    assert fit.lens_interval_mm[0] < fit.a_mm
    assert fit.contact_status == "TWO_SIDED"
    assert fit.required_ring_count == 2
    assert fit.assumed_added_ring_count == 2 - len(tube.ring_starts_mm)
    assert fit.cad_clear_aperture_reference_mm == 23
    assert fit.trial_clear_aperture_mm == 22.86
    assert "RING_SUPPLY" in fit.unverified
    cad = solve_lens_tube(tube, _lens())
    if len(tube.ring_starts_mm) == 1:
        assert "SECOND_RING_ADDED_FOR_TRIAL" in fit.assumptions
        assert cad.contact_status == "SINGLE_RING"
        assert cad.required_ring_count == 1
        assert cad.b_mm is None
        assert cad.gap_mm is None
    else:
        assert cad.gap_mm == pytest.approx(4.4004, abs=0.0001)


def test_cad_long_tube_flip_and_stale_ring_positions():
    tube = _tube(50.8, (1.0, 47.8))
    original = solve_lens_tube(tube, _lens())
    flipped = solve_lens_tube(tube, _lens(), flipped=True)
    assert flipped.b_mm - flipped.a_mm == pytest.approx(44.8)
    assert flipped.origin_s_mm == pytest.approx(6.6)
    assert flipped.required_spacing_mm == pytest.approx(original.required_spacing_mm)
    assert flipped.plus_contact_radius_mm == pytest.approx(original.minus_contact_radius_mm)
    with pytest.raises(LensTubeError, match="^INVALID_LENS_TUBE_GEOMETRY$"):
        solve_lens_tube(_tube(starts=tube.ring_starts_mm), _lens())


@pytest.mark.parametrize(
    ("insert", "code"),
    [
        (ThreadInsert("SM1", "INTERNAL", 0.635), "THREAD_GENDER_MISMATCH"),
        (ThreadInsert("SM05", "EXTERNAL", 0.635), "THREAD_STANDARD_MISMATCH"),
        (ThreadInsert("SM1", "EXTERNAL", 0.6), "THREAD_PITCH_MISMATCH"),
        (_insert(0.5, opposed=False), "THREAD_ALIGNMENT_MISMATCH"),
        (_insert(0.5, coaxial=False), "THREAD_ALIGNMENT_MISMATCH"),
        (_insert(float("nan")), "INVALID_INSERT_DEPTH"),
        (_insert(float("inf")), "INVALID_INSERT_DEPTH"),
        (_insert(True), "INVALID_INSERT_DEPTH"),
        (_insert("1"), "INVALID_INSERT_DEPTH"),
        (ThreadInsert("SM1", "EXTERNAL", True), "THREAD_PITCH_MISMATCH"),
        (_insert(-1), "INVALID_INSERT_DEPTH"),
        (_insert(12.8), "INVALID_INSERT_DEPTH"),
    ],
)
def test_port_rejections(insert, code):
    with pytest.raises(LensTubeError, match=f"^{code}$") as error:
        solve_lens_tube(_tube(), _lens(), plus=insert)
    assert error.value.code == code
    assert error.value.end == "end.plus"


def test_nominal_interface_and_effective_depth_are_independent():
    tube = _tube(front_depth=0.5)
    fit = solve_lens_tube(tube, _lens(), minus=_insert(None, coaxial=True, opposed=True))
    assert fit.minus_insert_interval_mm is None
    assert "end.minus_INSERT_DEPTH" in fit.unverified
    assert "end.minus_THREAD_ALIGNMENT" not in fit.unverified
    with pytest.raises(LensTubeError, match="^INSERT_EXCEEDS_THREAD_DEPTH$"):
        solve_lens_tube(tube, _lens(), minus=_insert(0.6))


def test_end_inserts_share_space_and_dual_ring_repositions():
    with pytest.raises(LensTubeError, match="^END_INSERTS_OVERLAP$"):
        solve_lens_tube(_tube(), _lens(), minus=_insert(7), plus=_insert(7))
    for kwargs in ({"minus": _insert(1.5)}, {"plus": _insert(1.5)}):
        with pytest.raises(LensTubeError, match="^INSERT_RING_INTERFERENCE$"):
            solve_lens_tube(_tube(), _lens(), **kwargs)
    fit = solve_lens_tube(_tube(), _lens(), mode="DUAL_RING", minus=_insert(1.5), plus=_insert(1))
    assert fit.a_mm >= 3.5
    assert (fit.a_mm + fit.b_mm) / 2 == pytest.approx((1.5 + 11.7) / 2)
    assert fit.minus_insert_interval_mm == (0, 1.5)
    assert fit.plus_insert_interval_mm == (11.7, 12.7)
    assert "end.minus_EFFECTIVE_THREAD_DEPTH" in fit.unverified
    boundary = solve_lens_tube(_tube(), _lens(), mode="DUAL_RING", a_mm=3.5, minus=_insert(1.5))
    assert "end.minus_ZERO_RING_MARGIN" in boundary.signals
    with pytest.raises(LensTubeError, match="^LENS_TUBE_POSITION_OUT_OF_RANGE$"):
        solve_lens_tube(_tube(), _lens(), mode="DUAL_RING", a_mm=3, minus=_insert(1.5))
    with pytest.raises(LensTubeError, match="^NO_FEASIBLE_LENS_TUBE_POSITION$"):
        solve_lens_tube(_tube(), _lens(), mode="DUAL_RING", minus=_insert(4), plus=_insert(4))


def test_centering_searches_feasible_interval_for_curved_lens():
    # The vertex protrudes at the ring-only centered position.
    fit = solve_lens_tube(_tube(20), _lens(13, 12.7), mode="DUAL_RING")
    centered = (20 - fit.required_spacing_mm) / 2
    assert fit.a_mm > centered
    assert fit.a_mm == fit.feasible_a_mm[0]
    assert fit.lens_interval_mm[0] == pytest.approx(0)
    assert "end.minus_ZERO_LENS_TO_FACE_MARGIN" in fit.signals


def test_insert_checks_lens_at_shared_radius():
    lens = _lens(4.0, 25.0)
    hollow = solve_lens_tube(_tube(), lens, minus=_insert(0.9, inner_diameter_mm=20))
    assert hollow.lens_interval_mm[0] < 0.9
    assert "end.minus_INSERT_LENS_CLEARANCE" not in hollow.unverified
    unknown = solve_lens_tube(_tube(), lens, minus=_insert(0.9))
    assert "end.minus_INSERT_LENS_CLEARANCE" in unknown.unverified
    with pytest.raises(LensTubeError, match="^INSERT_LENS_INTERFERENCE$"):
        solve_lens_tube(_tube(), lens, minus=_insert(0.9, inner_diameter_mm=0))


@pytest.mark.parametrize(("diameter", "code"), [(23, "LENS_TUBE_NO_RADIAL_OVERLAP"), (26.4, "LENS_EXCEEDS_CAD_BORE")])
def test_radial_limits(diameter, code):
    with pytest.raises(LensTubeError, match=f"^{code}$"):
        solve_lens_tube(_tube(), _lens(diameter=diameter))


@pytest.mark.parametrize("flipped", [None, 0, 1, "false"])
def test_flipped_requires_a_boolean(flipped):
    with pytest.raises(LensTubeError, match="^INVALID_LENS_TUBE_FLIPPED$"):
        solve_lens_tube(_tube(), _lens(), flipped=flipped)


@pytest.mark.parametrize("position", [True, float("inf"), "3"])
def test_dual_ring_requires_a_finite_numeric_position(position):
    with pytest.raises(LensTubeError, match="^INVALID_LENS_TUBE_POSITION$"):
        solve_lens_tube(_tube(), _lens(), mode="DUAL_RING", a_mm=position)


@pytest.mark.parametrize("pitch", [0.6, True])
def test_bore_cannot_define_a_different_sm1_pitch(pitch):
    tube = _tube()
    tube.bore.pitch_mm = pitch
    with pytest.raises(LensTubeError, match="^INVALID_LENS_TUBE_GEOMETRY$"):
        solve_lens_tube(tube, _lens(), minus=ThreadInsert("SM1", "EXTERNAL", pitch))


def test_lens_flip_reflects_surfaces_about_prescription_origin():
    lens = _lens()
    flipped = lens.flipped()
    assert flipped.flipped() == lens
    assert flipped.front.vertex_z_mm == -lens.rear.vertex_z_mm
    assert flipped.rear.radius_mm == -lens.front.radius_mm
