"""A power-rated surface that only light turned out of a beam reaches (issue #300): its exposure reads a bound that holds that light,
or none, and a surface the light cannot reach keeps its grade (``validation/turned_light.py`` ``arrivals``, ``untraced.turned_arrivals``).

The references do not use the engine's bounds: the diffraction integral over the mirror that turns the light, and solid angles by
direct integration."""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics import ValidationRequest, builders as B, validate
from os_optics.contracts import PowerRating, ProjectSnapshot
from os_optics.validation.resonance import _Face
from os_optics.validation.turned_light import _focus

Q = math.sqrt(0.5)
NM = 780.0
WAVELENGTH_MM = 780e-6
WAIST_MM = 0.5
POWER_W = 1e-3


def _laser(waist=WAIST_MM):
    return B.laser("L", wavelength_nm=NM, waist_radius_mm=waist, power_W=POWER_W, position=(-30.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0))


def _mirror(name, position, normal, radius=1.0):
    return B.mirror(name, position=position, normal=normal, reflectance=1.0, clear_radius_mm=radius)


def _rated(component, value=1e-6):
    rating = PowerRating(regime="CW", value=value, unit="W/cm2", wavelength_nm=NM, status="DECLARED",
                         surface_ids=(component.surfaces[0].surface_id,))
    return component.model_copy(update={"power_ratings": (rating,)})


def _plane(name, position, normal, radius=50.0, **more):
    return B.observation_plane(name, position=position, normal=normal, radius_mm=radius, **more)


DUMP = _plane("dump", (60.0, 0.0, 0.0), (1.0, 0.0, 0.0), absorbing=True)


def _exposed(name, *components, planes=(DUMP,)):
    result = validate(ValidationRequest(project=ProjectSnapshot(components=components, observations=planes)))
    element = next(e for e in result.exposures.elements if e.element_id == name)
    return element, next((s for s in result.exposures.surfaces if s.element_id == name), None)


def _peak_above(height, distance):
    """The most irradiance (W/cm^2) the light the 45 deg mirror ``M`` turns up brings to points ``distance`` above it: the field of the
    beam on the mirror's disc, each point of it a source of a spherical wave (Huygens and Fresnel)."""
    t = np.linspace(-1.0, 1.0, 1201)
    u, v = np.meshgrid(t, t)
    inside = u * u + v * v <= 1.0
    along, y, z = u[inside] * Q, height + u[inside] * Q, v[inside]
    cell = (t[1] - t[0]) ** 2 * Q  # (across the beam)
    field = math.sqrt(2.0 * POWER_W / math.pi) / WAIST_MM * np.exp(-(y * y + z * z) / WAIST_MM**2)
    k = 2.0 * math.pi / WAVELENGTH_MM
    best = 0.0
    for x in np.linspace(-1.0, 1.0, 21):  # (the beam's axis meets the mirror's plane at x = -height: its image rises from there)
        r = np.sqrt((x - height - along) ** 2 + (distance - y) ** 2 + z * z)
        total = np.sum(field * np.exp(1j * k * (along + r)) / r) * cell / WAVELENGTH_MM
        best = max(best, abs(total) ** 2)
    return 100.0 * best


@pytest.mark.parametrize("height", [1.0, 1.3])
def test_a_rated_surface_only_turned_light_reaches_reads_a_bound_that_holds_it(height):
    beside = _mirror("M", (0.0, height, 0.0), (-Q, Q, 0.0))
    element, surface = _exposed("M2", _laser(), beside, _rated(_mirror("M2", (0.0, 30.0, 0.0), (-Q, -Q, 0.0), 5.0)))
    assert element.rating_status != "WITHIN_RATING" and element.max_utilization is None
    (light,) = surface.turned_light
    assert (light.kind, light.turned_at, light.source_id) == ("TURNED_LIGHT", ("M/face",), "L")
    assert surface.reason_codes == ("UNTRACED_LIGHT_BOUNDED",) and not surface.complete and not surface.hits
    peak = _peak_above(height, 30.0)
    assert peak > 1e-6
    bound = light.peak_irradiance_upper_bound_W_per_cm2
    assert peak <= bound
    assert surface.ratings[0].exposure_upper_bound >= bound  # (with the light left out as negligible)
    limit = 100.0 * 2.0 * math.pi * light.in_phase_power_W / WAVELENGTH_MM**2
    assert bound < 1e-3 * limit  # (light from a millimetre wide patch 30 mm away is not focused to a wavelength)


@pytest.mark.parametrize("rated, beside", [
    ((0.0, -30.0, 0.0), (0.0, 1.0, 0.0)),  # (below the beam: the mirror turns the light up)
    ((0.0, 30.0, 0.0), (0.0, 5.0, 0.0)),  # (the mirror clears the beam)
])
def test_a_rated_surface_turned_light_cannot_reach_keeps_its_grade(rated, beside):
    element, surface = _exposed("M2", _laser(), _mirror("M", beside, (-Q, Q, 0.0)), _rated(_mirror("M2", rated, (-Q, -Q, 0.0), 5.0)))
    assert (element.rating_status, element.max_utilization) == ("WITHIN_RATING", 0.0)
    assert surface is None or not surface.turned_light


def test_light_that_passes_beside_the_detector_its_beam_ends_on_counts_on_the_surface_behind():
    small = _plane("small", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), radius=0.6, absorbing=True)
    element, surface = _exposed("M2", _laser(), _rated(_mirror("M2", (30.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 5.0)), planes=(small,))
    assert element.rating_status != "WITHIN_RATING"
    (light,) = [x for x in surface.turned_light if x.kind == "PAST_ACTIVE_AREA"]
    beside = POWER_W * math.exp(-2.0 * 0.6**2 / WAIST_MM**2)
    assert light.turned_power_W == pytest.approx(beside, rel=0.01)
    assert light.peak_irradiance_upper_bound_W_per_cm2 > 100.0 * 2.0 * POWER_W / (math.pi * WAIST_MM**2) * math.exp(-2.0 * 0.6**2 / WAIST_MM**2)


def test_turned_light_mirrors_send_back_and_forth_without_a_loss_leaves_the_exposure_open():
    facing = [_mirror("low", (0.0, -20.0, 0.0), (0.0, 1.0, 0.0), 5.0), _rated(_mirror("high", (0.0, 20.0, 0.0), (0.0, -1.0, 0.0), 5.0), 1e9)]
    element, surface = _exposed("high", _laser(), _mirror("M", (0.0, 1.0, 0.0), (-Q, Q, 0.0)), *facing)
    (light,) = surface.turned_light
    assert light.in_phase_power_W is None and light.peak_irradiance_upper_bound_W_per_cm2 is None
    assert surface.ratings[0].exposure_upper_bound is None and "OUT_OF_MODEL_SCOPE" in surface.reason_codes
    assert element.rating_status != "WITHIN_RATING"


def test_the_part_of_the_diffraction_limit_a_patch_reaches_holds_its_solid_angle():
    rng = np.random.default_rng(300)
    t = np.linspace(-1.0, 1.0, 801)
    u, v = np.meshgrid(t, t)
    disc = u * u + v * v <= 1.0

    def face(centre, radius):
        return _Face(0, centre, radius, (0.0, 0.0, 1.0), 0.0, True, 0.0, 0.0)

    for _ in range(40):
        radius, far, across, end = rng.uniform(0.1, 5.0), rng.uniform(0.5, 60.0), rng.uniform(-20.0, 20.0), rng.uniform(0.0, 3.0)
        got = _focus(face((0.0, 0.0, 0.0), radius), face((across, 0.0, far), end))
        # (the point of the other patch nearest to this one's centre)
        d = math.sqrt(across * across + far * far)
        scale = max(d - end, 0.0) / d
        x, z = across * scale, far * scale
        if z < 0.05 * radius:
            assert got == 1.0
            continue
        r2 = (radius * u[disc] - x) ** 2 + (radius * v[disc]) ** 2 + z * z
        solid = float(np.sum(z / (r2 * np.sqrt(r2)))) * (radius * (t[1] - t[0])) ** 2
        assert solid / (2.0 * math.pi) <= got * (1.0 + 1e-2) and got <= 1.0
