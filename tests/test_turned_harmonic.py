"""A turned share can pump a harmonic that the coatings trap even though they transmit the pump (#435)."""

from os_optics import builders as B
from os_optics.contracts import MirrorInteraction, PowerRating, ProjectSnapshot, TabulatedCoating, Target

from helpers import run
from test_second_harmonic import matched_period, ppln, slab


def _mirror(name, x):
    one, zero = [[1.0, 1.0]] * 2, [[0.0, 0.0]] * 2
    coating = TabulatedCoating(wavelength_nm=(500.0, 600.0, 1000.0, 1100.0), aoi_deg=(0.0, 90.0), reflectance_s=(*one, *zero),
                               reflectance_p=(*one, *zero), transmittance_s=(*zero, *one), transmittance_p=(*zero, *one))
    mirror = B.mirror(name, position=(x, 0.0, 0.0), normal=(-1.0, 0.0, 0.0))
    face = mirror.surfaces[0].model_copy(update={"interaction": MirrorInteraction(reflective_side="both", coating=coating)})
    rating = PowerRating(regime="CW", value=1.0, unit="W/cm2", wavelength_nm=532.0, status="DECLARED")
    return mirror.model_copy(update={"surfaces": (face,), "power_ratings": (rating,)})


def _cavity(*, crystal=True, turned=True, absorbing=False, extra=()):
    source = B.laser("L", wavelength_nm=1064.0, waist_radius_mm=0.5, power_W=1.0, position=(-30.0, -30.0, 0.0), direction=(0.0, 1.0, 0.0))
    turn = B.mirror_for_reflection("M", position=(-28.7, 0.0, 0.0), d_in=(0.0, 1.0, 0.0), d_out=(1.0, 0.0, 0.0), clear_radius_mm=1.0)
    direct = B.laser("L", wavelength_nm=1064.0, waist_radius_mm=0.5, power_W=1.0, position=(-5.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0))
    start = (source, turn) if turned else (direct,)
    middle = (slab("PPLN", 2.0),) if crystal else ()
    plane = B.observation_plane("P", position=(20.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0), radius_mm=10.0, absorbing=absorbing)
    targets = tuple(Target(target_id=name, metric="power_W", observation_id="P", maximum=limit, unit="W", wavelength_nm=wavelength)
                    for name, wavelength, limit in (("total", None, 0.1), ("green", 532.0, 0.011)))
    return run(ProjectSnapshot(components=(*start, _mirror("M1", -10.0), *middle, _mirror("M2", 30.0), *extra),
                               materials=(ppln(2.0, matched_period()),), observations=(plane,), targets=targets))


def test_turned_harmonic_in_a_lossless_cavity_has_no_crossing_bound():
    reference = _cavity(turned=False)
    assert any(c.harmonic_power_W for c in reference.nonlinear_conversions)
    assert reference.observations[0].power_upper_bound_W is None
    clear = _cavity(crystal=False)
    assert 0.0 < clear.observations[0].power_upper_bound_W < 0.1
    assert clear.targets[0].assessment.value == "MET"
    result = _cavity()
    plane = result.observations[0]
    assert plane.power_upper_bound_W is None
    assert all(t.assessment.value == "INDETERMINATE" for t in result.targets)
    green, pump = plane.power_by_wavelength
    assert green.wavelength_nm == 532.0 and green.power_W is None and not green.complete
    assert pump.wavelength_nm == 1064.0 and not pump.complete
    assert len(result.power_budget.lines) == 1
    rated = next(s for s in result.exposures.surfaces if s.element_id == "M2")
    assert rated.turned_light[0].in_phase_power_W is None
    assert rated.turned_light[0].peak_irradiance_upper_bound_W_per_cm2 is None


def test_absorber_counts_the_share_only_once_and_keeps_known_green_light():
    green = B.laser("G", wavelength_nm=532.0, waist_radius_mm=0.5, power_W=0.01, position=(10.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0))
    result = _cavity(absorbing=True, extra=(green,))
    plane = result.observations[0]
    assert 0.01 < plane.power_upper_bound_W < 0.1
    assert result.targets[0].assessment.value == "MET"
    assert result.targets[1].assessment.value == "INDETERMINATE"
    row = plane.power_by_wavelength[0]
    assert row.wavelength_nm == 532.0 and row.power_W == 0.01 and not row.complete


def test_a_crystal_hidden_by_a_dump_does_not_open_a_harmonic_line():
    dump = B.beam_dump("D", position=(-18.0, 0.0, 0.0), axis=(-1.0, 0.0, 0.0), radius_mm=6.0)
    plane = _cavity(extra=(dump,)).observations[0]
    assert plane.power_upper_bound_W == 0.0
    assert [row.wavelength_nm for row in plane.power_by_wavelength] == [1064.0]
