"""The phase of two beams one of which crosses an element that states no optical path (an ideal or tabulated thin lens, a
Faraday rotator, a grating): an estimate on the thin-element path (``THIN_ELEMENT_PATH``), stated with its bound.

The element's own optical path (its thickness and index) is not modelled, so neither the optical path difference nor the
phase is the model's value. The phase difference and the combined power are stated on the thin-element path -- an ideal lens
adds its paraxial ``-n h^2 / 2f`` at the chief ray's height, a Faraday rotator or a grating nothing, and none a substrate
path -- with an ``ESTIMATE`` entry naming the passes, beside the combined power's range over every phase (the bound the
estimate stands within). The optical path difference stays without a value: the error of any estimate of it has no bound.
Every other consumer of the beams' phase refuses explicitly (issue #44).
"""

from __future__ import annotations

import math

import pytest

from os_optics import ValidationRequest, builders as B, validate
from os_optics.contracts import ProjectSnapshot, Target
from os_optics.contracts.optics import BeamSplitterInteraction, InterfacePhases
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
    # (no optical path difference: the lens's own path is not modelled and its error has no bound)
    assert pair.optical_path_difference_mm is None and pair.optical_path_length_mm_b is None
    # the splitter states its phases: A transmitted (0), B reflected (pi/2), equal geometric arms
    assert pair.phase_difference_rad == pytest.approx(-math.pi / 2, abs=1e-6)
    for name in ("phase_difference_rad", "combined_power_collinear_W"):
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


def test_targets_on_the_estimated_phase_are_not_decided_and_the_path_difference_refuses():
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
        assert target.value is None and target.status.value == "UNKNOWN" and "PHASE_UNDEFINED" in target.issue_codes
        assert "no optical path" in target.message


def test_every_other_consumer_of_the_phase_refuses_explicitly():
    result = _combiner()
    (observation,) = result.observations
    behind = [a for a in observation.arrivals if a.beam.source_id == "B"]
    assert behind and all(a.ray_opl_defined is False and a.beam.phase_rad is None and a.beam.optical_path_length_mm is None
                          for a in behind)
    # the plane's coherent sum has no value (it reads the arrivals, whose path behind the lens is not stated)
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
