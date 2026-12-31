"""Power bounds after a Gaussian loses its wings. No field solver is needed in the trace."""

from __future__ import annotations

import math

import pytest

from os_optics import builders as B
from os_optics.contracts import ProjectSnapshot, Target
from os_optics.contracts.components import PowerRating
from os_optics.contracts.materials import ConstantCoating, ConstantIndexMaterial
from os_optics.contracts.optics import RefractInteraction
from os_optics.results.irradiance import irradiance_map

from helpers import issue_codes, run

X = (1.0, 0.0, 0.0)
GLASS = ConstantIndexMaterial(material_id="glass", valid_wavelength_nm=(300, 2000), absorption_coefficient_per_mm=0,
                              refractive_index=1.5)


def _laser(w=1.0, power=1.0):
    return B.laser("L", wavelength_nm=1064, power_W=power, waist_radius_mm=w)


def _stop(i, x, radius, shift=0.0):
    return B.aperture_stop(f"S{i}", position=(x, shift, 0), axis=X, radius_mm=radius)


def _plane(i, x, radius=30.0, absorbing=False):
    return B.observation_plane(f"P{i}", position=(x, 0, 0), normal=X, radius_mm=radius, absorbing=absorbing)


def _transmitted(radius, x, w=1.0):
    zr = math.pi * w * w / 1064e-6
    return 1 - math.exp(-2 * (radius / w) ** 2 / (1 + (x / zr) ** 2))


def _ar(component):
    coating = ConstantCoating(reflectance_s=0, reflectance_p=0, transmittance_s=1, transmittance_p=1)
    return component.model_copy(update={"surfaces": tuple(
        s.model_copy(update={"interaction": RefractInteraction(coating=coating)}) for s in component.surfaces)})


def test_equal_stops_do_not_repeat_the_first_loss_or_pass_a_tight_maximum():
    positions = (100, 300, 500)
    first = _transmitted(1.12, positions[0])
    targets = tuple(Target(target_id=name, metric="power_W", observation_id="P2", **limits) for name, limits in (
        ("tight", {"maximum": 0.8518}), ("safe", {"maximum": first + 1e-9}), ("impossible", {"minimum": first + 1e-9})))
    result = run(ProjectSnapshot(components=(_laser(), *(_stop(i, x, 1.12) for i, x in enumerate(positions))),
                                 observations=tuple(_plane(i, x + 5) for i, x in enumerate(positions)), targets=targets))
    before, middle, after = sorted(result.observations, key=lambda o: o.observation_id)
    assert before.quantity_state.value == "KNOWN" and before.total_power_W == pytest.approx(first, rel=1e-10)
    # Independent scalar Fresnel-Hankel estimates (radial midpoint quadrature, 3000 nodes).
    for obs, estimate in ((middle, 0.8940), (after, 0.8781)):
        assert obs.quantity_state.value == "BOUNDED"
        assert 0 < obs.power_lower_bound_W < estimate < obs.power_upper_bound_W
        assert obs.total_power_W == obs.power_upper_bound_W == pytest.approx(first)
    assert {t.target_id: t.assessment.value for t in result.targets} == {
        "tight": "INDETERMINATE", "safe": "MET", "impossible": "UNMET"}
    assert result.power_budget.conserved
    assert result.power_budget.total_sinks["APERTURE_TRUNCATION"] == pytest.approx(1 - first)


def test_a_transparent_pickup_does_not_consume_a_clipped_beam_or_report_a_gaussian_share():
    target = Target(target_id="capture", metric="active_area_power_fraction", observation_id="P0", maximum=0.5)
    result = run(ProjectSnapshot(components=(_laser(), _stop(0, 10, 1.5)),
                                 observations=(_plane(0, 20, 0.5), _plane(1, 30)), targets=(target,)))
    assert result.targets[0].assessment.value == "INDETERMINATE"
    assert "GAUSSIAN_TRUNCATION" in result.targets[0].issue_codes
    for obs in result.observations:
        assert obs.total_power_W == pytest.approx(_transmitted(1.5, 10)) and obs.quantity_state.value == "KNOWN"
        assert obs.arrivals[0].active_area_power_fraction is None


@pytest.mark.parametrize("absorbing", [False, True])
def test_a_smaller_opening_can_reduce_even_the_upper_bound(absorbing):
    parts = (_laser(), _stop(0, 10, 1.6))
    if not absorbing:
        parts += (_stop(1, 20, 0.35),)
    plane = _plane(0, 20 if absorbing else 30, 0.35 if absorbing else 30, absorbing)
    result = run(ProjectSnapshot(components=parts, observations=(plane,)))
    (obs,) = result.observations
    reference = _transmitted(0.35, 20)
    assert obs.quantity_state.value == "BOUNDED" and result.power_budget.conserved
    assert 0 < obs.power_lower_bound_W < reference < obs.power_upper_bound_W < 0.4
    assert obs.arrivals[0].active_area_power_fraction is None


def test_shifted_edge_and_an_independent_source():
    extra = B.laser("extra", wavelength_nm=633, power_W=0.3, position=(25, 0, 0))

    def measure(shift):
        result = run(ProjectSnapshot(components=(_laser(), _stop(0, 10, 1.8), _stop(1, 20, 0.7, shift), extra),
                                     observations=(_plane(0, 30),)))
        assert result.power_budget.conserved
        return result.observations[0]

    centered, shifted = measure(0), measure(0.6)
    assert 0.3 <= shifted.power_lower_bound_W < shifted.power_upper_bound_W < centered.power_upper_bound_W
    known = next(a for a in shifted.arrivals if a.beam.source_id == "extra")
    assert known.beam.power_W == pytest.approx(0.3) and not known.power_taken_before_at


def test_two_rims_of_a_plano_convex_lens():
    lens = B.singlet_lens("pcx", r1_mm=103, r2_mm=math.inf, thickness_mm=2.8, clear_radius_mm=2.5,
                          material="glass", position=(101.4, 0, 0))
    result = run(ProjectSnapshot(materials=(GLASS,), components=(_laser(2), _ar(lens)), observations=(_plane(0, 200),)))
    (obs,) = result.observations
    single = _transmitted(2.5, 100, 2)
    assert obs.quantity_state.value == "BOUNDED" and result.power_budget.conserved
    assert obs.power_lower_bound_W < single and obs.power_upper_bound_W >= single - 1e-10
    assert obs.arrivals[0].power_taken_before_at == ("pcx/back",)
    assert result.power_budget.total_sinks["APERTURE_TRUNCATION"] == pytest.approx(1 - single)


@pytest.mark.parametrize("count,w,radius,gap,limit", [
    (1, 0.85, 1.0, 24.1, 1057.36),  # the axial Fresnel intensity can exceed even the uncut peak
    (4, 4.4, 5.0, 20, 29.59),
    (8, 4.4, 5.0, 20, 29.59),
    (2, 1.0, 2.0, 20, 700),  # below the warning threshold
    (2, 1.0, 8.0, 20, 700),  # wide control
])
def test_window_rating_needs_an_intensity_profile(count, w, radius, gap, limit):
    rating = PowerRating(regime="CW", value=limit, unit="W/cm2", wavelength_nm=1064, status="DECLARED",
                         value_definition="PEAK", unrestricted_conditions=("beam_diameter", "polarization"))
    end = 100 + gap * count
    window = _ar(B.window("W", thickness_mm=3, clear_radius_mm=20, material="glass", position=(end + 1.5, 0, 0)))
    parts = (_laser(w, 10), *(_stop(i, 100 + gap * i, radius) for i in range(count)),
             window.model_copy(update={"power_ratings": (rating,)}))
    target = Target(target_id="rating", metric="power_rating_utilization", device_id="W", maximum=1)
    result = run(ProjectSnapshot(materials=(GLASS,), components=parts, observations=(_plane(0, end - 5),), targets=(target,)))
    surfaces = [s for s in result.exposures.surfaces if s.element_id == "W"]
    assert len(surfaces) == 2 and result.power_budget.conserved
    if radius == 8:
        assert "GAUSSIAN_TRUNCATION" not in issue_codes(result)
        assert result.observations[0].total_power_W == pytest.approx(10)
        assert all(s.complete and s.ratings[0].status == "WITHIN_RATING" for s in surfaces)
        assert result.targets[0].assessment.value == "MET"
    else:
        if count in (4, 8):
            (obs,) = result.observations
            estimate = 9.2221 if count == 4 else 9.2129
            assert obs.power_lower_bound_W < estimate < obs.power_upper_bound_W
            assert obs.power_upper_bound_W == pytest.approx(10 * _transmitted(radius, 100, w))
        for s in surfaces:
            assert not s.complete and s.peak_irradiance_W_per_cm2 is None
            assert "GAUSSIAN_TRUNCATION" in s.reason_codes
            assert s.ratings[0].status == "UNKNOWN" and s.ratings[0].utilization is None
        assert result.targets[0].assessment.value == "INDETERMINATE"
        assert irradiance_map(result, "P0")["status"] == "UNAVAILABLE"


def _relay(count):
    return tuple(_ar(B.singlet_lens(f"L{i}", r1_mm=100, r2_mm=math.inf, thickness_mm=2.8, clear_radius_mm=11.43,
                                    material="glass", position=(60 + 398 * i, 0, 0))) for i in range(count))


@pytest.mark.parametrize("count,fill", [(2, 0.35), (3, 0.30), (4, 0.30), (4, 0.50)])
def test_relay_keeps_both_ends_of_the_power_interval(count, fill):
    # Near 1:1 relay. The exact public catalog replay uses a slightly different
    # focal length and coatings. Keep this control independent of catalog data.
    w = 11.43 * fill
    lenses = _relay(count)
    plane = _plane(0, 120 + 398 * (count - 1), None)
    target = Target(target_id="floor", metric="power_W", observation_id="P0", minimum=0.8)
    result = run(ProjectSnapshot(materials=(GLASS,), components=(_laser(w), *lenses), observations=(plane,), targets=(target,)))
    (obs,) = result.observations
    assert result.power_budget.conserved and obs.quantity_state.value == "BOUNDED"
    if fill == 0.50:
        # The geometric rays now fail the independent waist spread check.
        assert "GAUSSIAN_ABERRATION_DOMINATED" in issue_codes(result)
        assert obs.total_power_W is None
        assert obs.power_lower_bound_W == 0 and obs.power_upper_bound_W == 1
        assert result.targets[0].assessment.value == "INDETERMINATE"
        return
    assert 0.8 < obs.power_lower_bound_W < obs.total_power_W < obs.power_upper_bound_W
    assert result.targets[0].assessment.value == "MET"
    assert "OUT_OF_MODEL_SCOPE" not in issue_codes(result)


def test_partly_vignetted_splitter_does_not_split_the_light_outside_its_body():
    # Close to the first stop, an ideal concentric, smaller splitter can only
    # split the inner disc. The exposed annulus goes straight on at full power.
    first = _transmitted(1.8, 10)
    inner = _transmitted(1.2, 10)
    straight = first - inner + 0.25 * inner
    splitter = B.npbs("B", position=(10.01, 0, 0), normal=X, clear_radius_mm=1.2, reflectance=0.75)
    targets = tuple(Target(target_id=name, metric="power_W", observation_id="P0", **limits) for name, limits in (
        ("maximum", {"maximum": 0.26}), ("minimum", {"minimum": 0.25})))
    result = run(ProjectSnapshot(components=(_laser(), _stop(0, 10, 1.8), splitter),
                                 observations=(_plane(0, 20, None, True),), targets=targets))
    (obs,) = result.observations
    assert result.power_budget.conserved
    assert obs.power_lower_bound_W < 0.25 * inner < obs.total_power_W < 0.26 < straight < obs.power_upper_bound_W
    assert obs.quantity_state.value == "BOUNDED"
    assert any(f.surface_id == "B/coating" and f.power_W >= first - inner for f in obs.followed_light)
    assert all(t.assessment.value == "INDETERMINATE" for t in result.targets)


def _plate(margin, transmittance):
    plate = _stop(1, 20, 0.7)
    (face,) = plate.surfaces
    interaction = face.interaction.model_copy(update={"transmittance": transmittance})
    surface = face.model_copy(update={"mount_margin_mm": margin, "interaction": interaction})
    return plate.model_copy(update={"surfaces": (surface,)})


def test_unchanged_routes_through_and_beside_a_plate_share_one_projection():
    first = _transmitted(1.8, 10)
    ring = _transmitted(0.9, 20) - _transmitted(0.7, 20)
    ceiling = (math.sqrt(1 - ring) + math.sqrt(1 - first)) ** 2
    result = run(ProjectSnapshot(components=(_laser(), _stop(0, 10, 1.8), _plate(0.2, 1.0)),
                                 observations=(_plane(0, 30, None),)))
    (obs,) = result.observations
    assert result.power_budget.conserved
    assert obs.power_lower_bound_W < first - ring < obs.total_power_W
    assert obs.total_power_W == pytest.approx(ceiling)
    assert obs.power_upper_bound_W == pytest.approx(ceiling)
    assert result.power_budget.total_sinks["APERTURE_TRUNCATION"] == pytest.approx(1 - ceiling)


@pytest.mark.parametrize("margin", [0.2, 10.0])
def test_repeated_attenuating_plate_uses_incident_error_and_outer_edge(margin):
    first = _transmitted(1.8, 10)
    inner = _transmitted(0.7, 20)
    exterior = 1 - _transmitted(0.7 + margin, 20)
    error = math.sqrt(1 - first)
    through = 0.25 * (math.sqrt(inner) + error) ** 2
    bypass = (math.sqrt(exterior) + error) ** 2  # possible even where the reference tail vanishes
    plate = _plate(margin, 0.25)
    target = Target(target_id="limit", metric="power_W", observation_id="P0", maximum=through + 0.5 * bypass)
    result = run(ProjectSnapshot(components=(_laser(), _stop(0, 10, 1.8), plate),
                                 observations=(_plane(0, 30, None),), targets=(target,)))
    (obs,) = result.observations
    assert result.power_budget.conserved
    assert obs.total_power_W == pytest.approx(through)
    assert obs.power_upper_bound_W == pytest.approx(through + bypass)
    assert result.targets[0].assessment.value == "INDETERMINATE"
    assert result.targets[0].numerical_context["interval_upper"] == pytest.approx(obs.power_upper_bound_W)


@pytest.mark.parametrize("reflection", [False, True])
def test_unresolved_relay_power_is_capped_only_at_a_single_crossing(reflection):
    lenses = _relay(2)
    parts = (_laser(11.43 * 0.5), *lenses)
    if reflection:
        parts += (B.mirror("M", position=(600, 0, 0), normal=(-1, 0, 0)),)
    target = Target(target_id="limit", metric="power_W", observation_id="P0", maximum=1)
    result = run(ProjectSnapshot(materials=(GLASS,), components=parts, observations=(_plane(0, 520, None),), targets=(target,)))
    (obs,) = result.observations
    assert result.power_budget.conserved and obs.total_power_W is None
    if reflection:
        assert obs.power_upper_bound_W is None
        assert result.targets[0].assessment.value == "INDETERMINATE"
    else:
        assert obs.power_upper_bound_W == 1
        assert result.targets[0].assessment.value == "MET"


def test_opaque_plate_does_not_shield_a_rated_window_from_light_beside_it():
    rating = PowerRating(regime="CW", value=0.01, unit="W/cm2", wavelength_nm=1064, status="DECLARED",
                         value_definition="PEAK", unrestricted_conditions=("beam_diameter", "polarization"))
    window = _ar(B.window("W", thickness_mm=3, clear_radius_mm=20, material="glass", position=(40, 0, 0)))
    parts = (_laser(), _stop(0, 10, 1.8), _plate(0.2, 0.0), window.model_copy(update={"power_ratings": (rating,)}))
    target = Target(target_id="rating", metric="power_rating_utilization", device_id="W", maximum=1)
    result = run(ProjectSnapshot(materials=(GLASS,), components=parts, observations=(_plane(0, 30),), targets=(target,)))
    surface = next(s for s in result.exposures.surfaces if s.element_id == "W")
    assert result.power_budget.conserved and not surface.hits
    assert any("S1/stop" in light.turned_at for light in surface.turned_light)
    assert surface.ratings[0].status == "UNKNOWN"
    assert result.targets[0].assessment.value == "INDETERMINATE"
