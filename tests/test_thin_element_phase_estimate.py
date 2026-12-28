"""The phase of two beams one of which crosses an element that states no optical path (an ideal or tabulated thin lens, a
Faraday rotator, a grating): an estimate on the thin-element path (``THIN_ELEMENT_PATH``), stated with its bound.

The element's own optical path (its thickness and index) is not modelled, so neither the optical path difference nor the
phase is the model's value. The phase difference and the combined power are stated on the thin-element path -- an ideal lens
adds its paraxial ``-n h^2 / 2f`` at the chief ray's height, a grating both beams take in the same orders the groove phase
``m K . (r_a - r_b)`` of their hit points, a Faraday rotator or any other grating nothing, and none a substrate path -- with an ``ESTIMATE`` entry naming the passes, beside the combined power's range over every phase (the bound the
estimate stands within). The optical path difference is also an estimate: the error of any estimate of it has no bound.
Every other consumer of the beams' phase refuses explicitly (issue #44).
"""

from __future__ import annotations

import math

import pytest

from os_optics import ValidationRequest, builders as B, validate
from os_optics.contracts import EngineeringComponentSnapshot, ProjectSnapshot, Target
from os_optics.contracts.optics import (BeamSplitterInteraction, CircularAperture, DiffractionGratingInteraction, GratingOrderTable,
                                        InterfacePhases, PlaneSurface)
from os_optics.results.irradiance import irradiance_map

WAVELENGTH_NM = 633.0
K0_PER_MM = 2.0 * math.pi / (WAVELENGTH_NM * 1e-6)
LENS_PASS = "TL/lens:thin_lens:-"


def _combiner(lens_x: float = 0.0, focal_mm: float = 1e6, targets: tuple[Target, ...] = ()):
    """Two coherent 633 nm lasers combined on a splitter of stated phases, an ideal thin lens in the arm of B, whose chief ray
    meets it ``lens_x`` from its axis."""
    kw = dict(wavelength_nm=WAVELENGTH_NM, power_W=1e-3, waist_radius_mm=0.5, coherence_length_mm=50.0, coherence_group="g")
    a = B.laser("A", position=(-100.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0), **kw)
    b = B.laser("B", position=(0.0, -100.0, 0.0), direction=(0.0, 1.0, 0.0), **kw)
    bs = B.npbs("BS", position=(0.0, 0.0, 0.0), normal=B.unit((-1.0, 1.0, 0.0)))
    surface = bs.surfaces[0]
    phases = InterfacePhases(reflection_s_rad=(math.pi / 2,), reflection_p_rad=(math.pi / 2,), transmission_s_rad=(0.0,),
                             transmission_p_rad=(0.0,))
    interaction = BeamSplitterInteraction.model_validate(surface.interaction.model_copy(update={"phases": phases}).model_dump())
    bs = bs.model_copy(update={"surfaces": (surface.model_copy(update={"interaction": interaction}),)})
    lens = B.thin_lens("TL", focal_length_mm=focal_mm, clear_radius_mm=10.0, position=(lens_x, -50.0, 0.0), axis=(0.0, 1.0, 0.0))
    out = B.observation_plane("P", position=(50.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0), radius_mm=10.0)
    return validate(ValidationRequest(project=ProjectSnapshot(project_id="c", components=(a, b, bs, lens), observations=(out,),
                                                              targets=targets)))


def test_a_thin_lens_in_one_arm_gives_the_phase_as_an_estimate_within_the_range_over_every_phase():
    (pair,) = _combiner().interference
    assert "PHASE_UNDEFINED" not in pair.issue_codes
    assert pair.optical_path_difference_mm == 0 and pair.optical_path_length_mm_b == 150.0
    assert (pair.coherence_factor_min, pair.coherence_factor_max) == (0.0, 1.0)
    # the splitter states its phases: A transmitted (0), B reflected (pi/2), equal geometric arms
    assert pair.phase_difference_rad == pytest.approx(-math.pi / 2, abs=1e-6)
    for name in ("phase_difference_rad", "combined_power_collinear_W", "optical_path_difference_mm", "optical_path_length_mm_b"):
        entry = pair.value_basis[name]
        assert entry.kind.value == "ESTIMATE"
        assert [(x.input.value, x.at) for x in entry.assumed if x.input.value == "THIN_ELEMENT_PATH"] == [("THIN_ELEMENT_PATH", (LENS_PASS,))]
        assert not [x for x in entry.assumed if x.input.value == "UNSTATED_PHASE_AS_INTERFACE"]
    # the bound: every phase, from the dark to the bright end, the estimate inside it
    low, value, high = pair.combined_power_collinear_min_W, pair.combined_power_collinear_W, pair.combined_power_collinear_max_W
    assert low <= value <= high
    assert low == pytest.approx(0.0, abs=1e-9) and high == pytest.approx(2e-3, rel=1e-6)
    assert value == pytest.approx(1e-3, rel=1e-6)  # (cos(-pi/2) = 0: the powers add)
    assert pair.phase_statement.startswith(f"The phase between these beams is open: the passes {LENS_PASS} state no phase")


def test_the_estimate_adds_the_lens_paraxial_path_at_the_chief_ray_height():
    """``-n h^2 / 2f`` for the chief ray of B, ``h`` = 3 mm from the axis of a lens of f = 100 m: the phase moves by
    ``k0 h^2 / 2f`` (a - b; less the small path change of the ray the lens bends)."""
    focal_mm, h_mm = 1e5, 3.0
    (centred,) = _combiner(0.0, focal_mm).interference
    (offset,) = _combiner(h_mm, focal_mm).interference
    expected = K0_PER_MM * h_mm * h_mm / (2.0 * focal_mm)
    assert expected == pytest.approx(0.4467, abs=1e-4)
    assert offset.phase_difference_rad - centred.phase_difference_rad == pytest.approx(expected, abs=2e-3)


def test_targets_on_the_estimated_phase_and_path_difference_are_not_decided():
    targets = (Target(target_id="PH", metric="phase_difference_rad", observation_id="P", minimum=-4.0, maximum=4.0),
               Target(target_id="OPD", metric="optical_path_difference_mm", observation_id="P", minimum=-1.0, maximum=1.0),
               Target(target_id="ABS", metric="optical_path_difference_abs_mm", observation_id="P", maximum=1.0))
    result = _combiner(targets=targets)
    (pair,) = result.interference
    found = {t.target_id: t for t in result.targets}
    phase = found["PH"]
    assert phase.value == pair.phase_difference_rad and phase.assessment.value == "INDETERMINATE"
    assert phase.value_basis["value"].kind.value == "ESTIMATE"
    assert [x.input.value for x in phase.value_basis["value"].assumed] == ["THIN_ELEMENT_PATH"]
    for name in ("OPD", "ABS"):
        target = found[name]
        assert target.value == 0 and target.assessment.value == "INDETERMINATE"
        assert target.value_basis["value"].kind.value == "ESTIMATE"


def test_every_other_consumer_of_the_phase_refuses_explicitly():
    result = _combiner()
    (observation,) = result.observations
    behind = [a for a in observation.arrivals if a.beam.source_id == "B"]
    assert behind and all(a.ray_opl_defined is False and a.beam.phase_rad is not None and a.beam.optical_path_length_mm == 150.0
                          for a in behind)
    # the plane's coherent sum has no value (it reads the arrivals, whose path behind the lens is estimated)
    (superposition,) = observation.superpositions
    assert superposition.total_power_W is None and superposition.status.value == "UNKNOWN"
    assert "PHASE_UNDEFINED" in superposition.issue_codes
    # the coherent irradiance map is withheld with its reason; the incoherent one stays
    mapped = irradiance_map(result, "P", half_extent_mm=2.0, samples=21)
    assert mapped["status"] == "OK" and mapped["coherent_W_per_mm2"] is None and mapped["coherent_reason"] is not None
    assert mapped["incoherent_W_per_mm2"] is not None


def test_the_thin_element_path_names_lenses_rotators_and_gratings_but_not_a_modulator():
    from os_optics.optics.interference.two_beam import thin_element_pass_ids  # noqa: PLC0415

    lens = "T/lens:thin_lens:+@0.000000(0.000000,0.000000)"
    rotator = "F/rot:faraday_rotator:+@0.000000"
    grating = "G/g:grating_order_+1:+@10.000000(0.000000,0.000000)"
    modulator = "S/slm:modulator_open_modulated:+@0.000000"
    coating = "M/m:coating_reflection:+@45.000000"
    assert thin_element_pass_ids((lens, coating), ()) == ["T/lens:thin_lens:+"]
    assert thin_element_pass_ids((rotator,), (grating,)) == ["F/rot:faraday_rotator:+", "G/g:grating_order_+1:+"]
    assert thin_element_pass_ids((lens,), (lens,)) == []  # (a pass both make cancels)
    assert thin_element_pass_ids((coating,), ()) == []  # (a coating's open phase leaves the path stated)
    assert thin_element_pass_ids((lens, modulator), ()) == []  # (a modulator pass of open phase has no estimate)


def test_the_thin_lens_path_is_the_paraxial_lens_term_from_its_axis():
    from os_optics.optics.rays.interactions.thin_elements import thin_lens_path  # noqa: PLC0415

    center, axis = (1.0, 2.0, 3.0), (0.0, 0.0, 1.0)
    assert thin_lens_path((4.0, 6.0, 3.5), center, axis, 200.0, 1.0) == -25.0 / 400.0  # (h = 5 mm, the axial offset ignored)
    assert thin_lens_path((4.0, 6.0, 3.0), center, axis, 200.0, 1.5) == -1.5 * 25.0 / 400.0
    assert thin_lens_path((4.0, 6.0, 3.0), center, axis, -200.0, 1.0) == 25.0 / 400.0
    assert thin_lens_path((4.0, 6.0, 3.0), center, axis, math.inf, 1.0) == 0.0


# ------------------------------------------------------------------------------------------ the groove phase at a grating

PERIOD_NM = 3333.0


def _wrapped(x: float) -> float:
    return math.remainder(x, 2.0 * math.pi)


def _grating_pair(theta_i_deg: float, apart_mm: float, ahead_mm: float = 0.0, *, order: int = 1, reflection: bool = False,
                  plane_tilt_deg: float = 0.0):
    """Two coherent 633 nm lasers along ``d_in`` at ``theta_i`` to the normal (+X) of a grating at the origin (grating vector
    +Y, period 3333 nm, ``order`` followed), B ``apart_mm`` beside A on A's wavefront and ``ahead_mm`` ahead of it along the
    beam; a plane 80 mm from the origin across the order's direction, turned ``plane_tilt_deg`` about Z. Returns the result, the
    order's direction, the plane's point and normal."""
    ti = math.radians(theta_i_deg)
    d_in, across = (math.cos(ti), math.sin(ti), 0.0), (-math.sin(ti), math.cos(ti), 0.0)
    start = tuple(-60.0 * x for x in d_in)
    kw = dict(wavelength_nm=WAVELENGTH_NM, power_W=1e-3, waist_radius_mm=3.0, coherence_length_mm=50.0, coherence_group="g",
              direction=d_in)
    a = B.laser("A", position=start, **kw)
    b = B.laser("B", position=tuple(start[i] + apart_mm * across[i] + ahead_mm * d_in[i] for i in range(3)), **kw)
    table = GratingOrderTable(normalization="absolute", polarization_basis="te_tm", interpolation="linear", data_kind="assumed",
                              wavelength_nm=(600.0, 700.0), aoi_deg=(0.0, 30.0), orders=(order,),
                              efficiency_te=(0.8,) * 4, efficiency_tm=(0.8,) * 4)
    face = PlaneSurface(surface_id="g", origin_mm=(0.0, 0.0, 0.0), normal=(-1.0 if reflection else 1.0, 0.0, 0.0),
                        aperture=CircularAperture(radius_mm=12.0), medium_positive="air", medium_negative="air",
                        interaction=DiffractionGratingInteraction(mode="reflection" if reflection else "transmission", period_nm=PERIOD_NM,
                                                                  grating_vector_local=(0.0, 1.0, 0.0), orders=(order,), response=table))
    grating = EngineeringComponentSnapshot(instance_id="G", pose=B.Pose3D(), surfaces=(face,))
    # the order's direction from n sin(theta_m) = sin(theta_i) + m lambda / L (in air), derived here
    sin_m = math.sin(ti) + order * WAVELENGTH_NM / PERIOD_NM
    d_out = ((-1.0 if reflection else 1.0) * math.sqrt(1.0 - sin_m * sin_m), sin_m, 0.0)
    tilt = math.radians(plane_tilt_deg)
    normal = (d_out[0] * math.cos(tilt) - d_out[1] * math.sin(tilt), d_out[0] * math.sin(tilt) + d_out[1] * math.cos(tilt), 0.0)
    point = tuple(80.0 * x for x in d_out)
    out = B.observation_plane("P", position=point, normal=normal, radius_mm=30.0)
    result = validate(ValidationRequest(project=ProjectSnapshot(project_id="g", components=(a, b, grating), observations=(out,))))
    return result, d_in, d_out, point, normal


def _plane_wave_phase(theta_i_deg: float, apart_mm: float, ahead_mm: float, d_out, point, normal) -> float:
    """phi_a - phi_b by hand, independent of the trace: A and B on one incident wavefront are parts of one plane wave, and the
    order the grating makes of it is one plane wave ``exp(i k0 d_out . r)`` (its tangential wavevector is the incident one
    plus ``m K`` everywhere on the grating). So the two chief rays' phases differ by ``k0 d_out . (X_a - X_b)``, ``X`` where
    each crosses the plane, and B, started ``ahead_mm`` ahead along the beam, lags by ``k0 ahead_mm`` less path."""
    ti = math.radians(theta_i_deg)
    hit_b = apart_mm / math.cos(ti)  # (B's hit point on the grating, along +Y from A's at the origin)

    def crossing(y: float):
        t = sum((point[i] - (0.0, y, 0.0)[i]) * normal[i] for i in range(3)) / sum(d_out[i] * normal[i] for i in range(3))
        return tuple((0.0, y, 0.0)[i] + t * d_out[i] for i in range(3))

    xa, xb = crossing(0.0), crossing(hit_b)
    return _wrapped(K0_PER_MM * sum(d_out[i] * (xa[i] - xb[i]) for i in range(3)) + K0_PER_MM * ahead_mm)


@pytest.mark.parametrize(("theta_i_deg", "apart_mm", "ahead_mm", "order", "reflection", "tilt_deg"), [
    (0.0, 1.0, 0.0, 1, False, 0.0),
    (10.0, 1.0, 0.0, 1, False, 0.0),
    (10.0, 1.0, WAVELENGTH_NM * 1e-6 / 4.0, 1, False, 0.0),  # (a quarter wave ahead: pi/2)
    (10.0, 4.0, 0.0, 1, False, 7.0),  # (a groove phase of 7540 rad; a plane turned off the order's wavefront)
    (12.0, 2.5, 0.0, -1, True, 0.0),  # (a reflection grating, order -1)
])
def test_two_beams_taking_one_order_of_a_grating_at_different_points_carry_its_groove_phase(
        theta_i_deg, apart_mm, ahead_mm, order, reflection, tilt_deg):
    """Two beams of one wavefront take the same order of one grating ``apart`` across it: between their hit points the order
    adds the groove phase ``m K . (r_a - r_b)`` (``k0 dx (sin(theta_m) - sin(theta_i))``), which cancels the two chief rays'
    different geometric paths -- the order of a plane wave is a plane wave. The estimate states it, against the hand
    calculation; the grating's own path stays unmodelled (the ESTIMATE entry names it, estimated path difference)."""
    result, _, d_out, point, normal = _grating_pair(theta_i_deg, apart_mm, ahead_mm, order=order, reflection=reflection,
                                                    plane_tilt_deg=tilt_deg)
    (pair,) = result.interference
    expected = _plane_wave_phase(theta_i_deg, apart_mm, ahead_mm, d_out, point, normal)
    assert _wrapped(pair.phase_difference_rad - expected) == pytest.approx(0.0, abs=1e-5)
    assert "PHASE_UNDEFINED" not in pair.issue_codes and pair.value_basis["optical_path_difference_mm"].kind.value == "ESTIMATE"
    entry = pair.value_basis["phase_difference_rad"]
    assert entry.kind.value == "ESTIMATE"
    assert [(x.input.value, x.at) for x in entry.assumed] == [("THIN_ELEMENT_PATH", (f"G/g:grating_order_{order:+d}:{'+' if reflection else '-'}",))]
    # the groove phase the two hit points differ by is large: without it the phase is the geometric paths' alone
    groove = 2.0 * math.pi * order * (apart_mm / math.cos(math.radians(theta_i_deg))) / (PERIOD_NM * 1e-6)
    assert abs(groove) > 1000.0


def test_the_groove_phase_counts_only_at_gratings_whose_orders_both_beams_share():
    from os_optics.optics.interference.two_beam import groove_path_difference  # noqa: PLC0415
    from os_optics.optics.rays.records import ArrivalRecord  # noqa: PLC0415

    def arrival(steps, paths):
        rec = ArrivalRecord.__new__(ArrivalRecord)
        object.__setattr__(rec, "grating_steps", tuple(steps))
        object.__setattr__(rec, "groove_path_mm", tuple(paths))
        return rec

    a = arrival([("G1", 1), ("G2", 0)], [0.5, 0.0])
    b = arrival([("G1", 1), ("G2", 1)], [0.25, 0.75])
    # G1: order +1 both: its groove phases' difference; G2: orders 0 and +1 differ: the registration does not cancel, nothing
    assert groove_path_difference(a, b) == 0.25
    assert groove_path_difference(b, a) == -0.25
    assert groove_path_difference(a, arrival([], [])) == 0.0  # (one beam meets no grating)
    assert groove_path_difference(a, arrival([("G1", 1)], [])) == 0.0  # (a record without its groove paths)
