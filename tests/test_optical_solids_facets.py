"""Facet solids in the optical-solid check (``optical_solids.bodies.Facets``): the body of a ``FACET_SOLID`` is its closed
facets, not a box around them, so a lens may sit inside a ring mount of facets.

* the depth of a point in a facet solid is its signed distance: a cube against the closed form of a box, a frame (a plate
  with a square hole) at points of known distance, in the plate, in its hole, above it and beside it;
* a lens (edge radius 6.35 mm) inside a 64-sided tessellated ring (chord deviation 0.01 mm), its edge a measured depth
  ``d = 6.35 - bore cos(pi/64)`` into the bore's facets (negative: a gap), the true parts' shared depth anywhere in
  ``d -/+ 0.01``: truly intersecting (bore 6 mm, ``d`` = 0.357 mm) an overlap that refuses the Project; ``d`` within the
  deviation (seated in a bore of 6.35 mm, whose facets cut ``6.35 (1 - cos(pi/64))`` into the lens; facets touching the
  edge; a gap of 0.005 mm) not determined, a WARNING that does not refuse the run and certifies neither contact nor
  clearance (``OPTICAL_BODIES_CONTACT_UNDETERMINED``, ``WITHIN_CHORD_DEVIATION``, the measured depth and the deviation);
  a gap of the deviation itself (no overlap possible, contact or clearance open) an INFO of the same code; clear beyond
  it (a gap of 0.0102 mm, bore 6.5 mm) valid with no finding. The same facets stated exact (``FACETED_EXACT``): an overlap
  of 0.0077 mm refused, a contact ``OPTICAL_BODIES_TOUCH``, a gap of 0.005 mm clear;
* two tessellated blocks face to face: their deviations add (0.006 + 0.004 mm), a gap of 0.008 mm undetermined, 0.0102
  mm clear, a shared 0.0102 mm an overlap;
* a tessellated block at a compound unit's envelope (a Keplerian telescope's exit face) beside the axis: 0.02 mm inside
  refused, 0.005 mm inside or outside undetermined (WARNING, ``UNIT_ENVELOPE``), 0.02 mm outside valid with no finding;
  exact facets 0.005 mm inside refused and touching it valid; the same block as a member of the unit, 0.02 mm outside the
  envelope refused (``MEMBER_OUTSIDE_ENVELOPE``), 0.005 mm outside or inside undetermined, 0.02 mm inside valid, and
  exact facets 0.005 mm outside refused, 0.005 mm inside valid;
* small tessellated cubes 0.015 mm apart (0.2 mm corner to corner, 0.05 mm face to face), where the search's bounding
  spheres and box margins would not reach: undetermined, not clear;
* a Project whose lens sits in a ring mount runs, and the beam passes the lens and the bore; so does one whose contact is
  undetermined, the WARNING in the check's report.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics.local import json_api, run_optical_project
from os_optics.native_library import add_to_project, build_native_model
from os_optics.optical_solids import TOLERANCE_MM, UNDETERMINED_CONTACT, WITHIN_CHORD_DEVIATION
from os_optics.optical_solids.bodies import Facets

from declared_helpers import BAND, declared_component, nbk7, sequence, surface, with_models
from facet_helpers import convex_solid, ring
from local_helpers import plane, project, source

SIDES = 64
LENS_EDGE = 6.35
CHORD = 0.01


def _ring_model(bore: float, *, approximation: str = "TESSELLATED_FROM_CAD") -> dict:
    """An opaque ring mount (outer radius 9 mm, z from -2 to 6 mm) of ``SIDES`` sides, its bore's corners at ``bore``."""
    vertices, triangles = ring(SIDES, bore, 9.0, -2.0, 6.0)
    model = {"model_kind": "FACET_SOLID", "vertices_mm": [[f"{c:.9f}" for c in v] for v in vertices],
             "triangles": [list(t) for t in triangles], "approximation": approximation, "medium": "OPAQUE",
             "facet_groups": [{"triangles": list(range(len(triangles))), "traced": "ABSORBED"}],
             "valid_band_nm": dict(BAND), "status": "NOMINAL"}
    if approximation == "TESSELLATED_FROM_CAD":
        model["max_chord_deviation_mm"] = str(CHORD)
    return {"model_id": "RING", "model": model}


def _lens_in_ring(bore: float, **ring_fields) -> dict:
    """A plano-convex N-BK7 lens (z 0 to 3.6 mm) in the ring, both turned to light along +x."""
    lens = {"model_id": "LENS", "model": sequence([surface(1, "0", radius="25.8", clear="6"), surface(2, "3.6", clear="6")], ["N-BK7"],
                                                   edge=str(LENS_EDGE))}
    opaque = {"material_id": "OPAQUE", "display_name": "Opaque mount (index never used: every facet absorbs)",
              "dispersion": {"kind": "CONSTANT_INDEX", "refractive_index": "1.5"}, "valid_band_nm": dict(BAND)}
    document = project([source(position=(-50.0, 0.0, 0.0), waist_mm=1.0), declared_component("L1", "lens", "LENS"),
                        declared_component("MOUNT", "other_optical", "RING")], [plane("after", (100.0, 0.0, 0.0))])
    return with_models(document, [lens, _ring_model(bore, **ring_fields)], [nbk7(), opaque])


def _issues(document: dict) -> tuple[str, list[dict]]:
    report = json_api.inspect_optical_solids(document)
    assert report["ok"], report
    return report["status"], [i for i in report["issues"] if i["code"].startswith("OPTICAL_BODIES")]


def test_a_facet_solid_s_depth_is_its_signed_distance():
    cube_v, cube_t, _faces = convex_solid([(x, y, z) for z in (-1.0, 1.0) for y in (-2.0, 2.0) for x in (-3.0, 3.0)],
                                          [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]])
    cube = Facets(np.array(cube_v), np.array(cube_t), "X")
    half = np.array([3.0, 2.0, 1.0])
    points = np.random.default_rng(7).uniform(-5.0, 5.0, (400, 3))
    q = np.abs(points) - half
    box = -(np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0))  # (the box's distance, positive inside)
    assert np.allclose(cube.depths(points), box, rtol=0.0, atol=1e-12)
    # a 6 x 6 x 2 mm plate with a 2 x 2 mm square hole through it (not convex)
    vertices, triangles = ring(4, math.sqrt(2.0), 3.0 * math.sqrt(2.0), -1.0, 1.0)
    turn = np.array([[math.cos(math.pi / 4), -math.sin(math.pi / 4), 0.0], [math.sin(math.pi / 4), math.cos(math.pi / 4), 0.0], [0.0, 0.0, 1.0]])
    frame = Facets(np.array(vertices) @ turn.T, np.array(triangles), "X")  # (sides along x and y)
    known = {(0.0, 0.0, 0.0): -1.0, (0.5, 0.0, 0.0): -0.5, (2.0, 0.0, 0.0): 1.0, (2.0, 2.0, 0.5): 0.5, (2.0, 0.0, 3.0): -2.0,
             (0.0, 0.0, 2.0): -math.sqrt(2.0), (5.0, 0.0, 0.0): -2.0, (1.0, 0.0, 0.0): 0.0}
    assert frame.depths(list(known)) == pytest.approx(list(known.values()), abs=1e-12)


def test_a_lens_inside_a_ring_mount_with_clearance_is_valid():
    status, issues = _issues(_lens_in_ring(6.5))
    assert (status, issues) == ("VALID", [])


def _bore(depth: float) -> float:
    """The bore (corner radius) whose facets' middles lie ``depth`` inside the lens's edge (negative: a gap)."""
    return (LENS_EDGE - depth) / math.cos(math.pi / SIDES)


SEATED = LENS_EDGE * (1.0 - math.cos(math.pi / SIDES))  # (the depth of a 6.35 mm lens in a bore of 6.35 mm: 0.00765 mm)
OVERLAP, TOUCH, UNDETERMINED = "OPTICAL_BODIES_OVERLAP", "OPTICAL_BODIES_TOUCH", UNDETERMINED_CONTACT


@pytest.mark.parametrize(("depth", "approximation", "expected"), [
    # truly intersecting: deeper than the chord deviation -- refused whatever the facets' error
    (LENS_EDGE - 6.0 * math.cos(math.pi / SIDES), "TESSELLATED_FROM_CAD", (OVERLAP, "ERROR", "INVALID", None)),
    (CHORD + 2e-4, "TESSELLATED_FROM_CAD", (OVERLAP, "ERROR", "INVALID", None)),
    # within the deviation: the true parts may overlap, touch or be clear -- not determined, not refused
    (SEATED, "TESSELLATED_FROM_CAD", (UNDETERMINED, "WARNING", "VALID", WITHIN_CHORD_DEVIATION)),
    (0.0, "TESSELLATED_FROM_CAD", (UNDETERMINED, "WARNING", "VALID", WITHIN_CHORD_DEVIATION)),
    (-0.005, "TESSELLATED_FROM_CAD", (UNDETERMINED, "WARNING", "VALID", WITHIN_CHORD_DEVIATION)),
    # a gap of the deviation itself: no overlap is possible, but contact or clearance is open
    (-CHORD, "TESSELLATED_FROM_CAD", (UNDETERMINED, "INFO", "VALID", WITHIN_CHORD_DEVIATION)),
    # clear beyond the deviation: no finding
    (-(CHORD + 2e-4), "TESSELLATED_FROM_CAD", None),
    # the same facets stated exact keep the 1e-6 mm tolerance: an overlap, a contact, a clearance
    (SEATED, "FACETED_EXACT", (OVERLAP, "ERROR", "INVALID", None)),
    (0.0, "FACETED_EXACT", (TOUCH, "INFO", "VALID", None)),
    (-0.005, "FACETED_EXACT", None),
])
def test_a_lens_against_a_ring_s_facets_is_decided_only_beyond_their_chord_deviation(depth, approximation, expected):
    status, issues = _issues(_lens_in_ring(_bore(depth), approximation=approximation))
    if expected is None:
        assert (status, issues) == ("VALID", [])
        return
    (issue,) = issues
    code, severity, verdict, reason = expected
    assert (issue["code"], issue["severity"], status, issue.get("reason")) == (code, severity, verdict, reason)
    assert {issue["instance_id"], issue["other_instance_id"]} == {"L1", "MOUNT"}
    # the deepest point: the lens's edge against the middle of a bore facet, which lies bore cos(pi / SIDES) from the axis
    assert issue["value_mm"] == pytest.approx(depth, abs=1e-6)
    assert issue.get("limit_mm") == (CHORD if approximation == "TESSELLATED_FROM_CAD" else None)
    if code == UNDETERMINED:
        # the measured depth (or gap), the deviation and the range of the true depth are stated; nothing is called a contact
        message = issue["message"]
        assert "not determined" in message and "max_chord_deviation_mm" in message and f"{CHORD:g} mm" in message
        assert f"between {round(depth - CHORD, 6):g} and {round(depth + CHORD, 6):g} mm" in message
        assert ("may overlap, touch or be clear" in message) == (severity == "WARNING")
        assert " touch at " not in message


def test_the_band_is_the_chord_deviation_about_the_tolerance():
    """The boundaries: a measured depth just inside the deviation (plus the tolerance) is undetermined, just beyond is
    decided; a gap whose deviation cannot reach an overlap is an INFO."""

    def verdict(depth: float) -> tuple[str, str] | None:
        _, issues = _issues(_lens_in_ring(_bore(depth)))
        return (issues[0]["code"], issues[0]["severity"]) if issues else None

    assert verdict(CHORD + TOLERANCE_MM + 5e-6) == (OVERLAP, "ERROR")
    assert verdict(CHORD - 5e-6) == (UNDETERMINED, "WARNING")
    assert verdict(-(CHORD - 5e-6)) == (UNDETERMINED, "WARNING")
    assert verdict(-(CHORD + TOLERANCE_MM + 5e-6)) is None


def test_an_undetermined_contact_is_reported_and_the_project_runs():
    document = _lens_in_ring(_bore(-0.005))
    checked = json_api.check_project(document)
    assert checked["ok"] and checked["optical_solids"]["status"] == "VALID"
    (issue,) = [i for i in checked["optical_solids"]["issues"] if i["code"].startswith("OPTICAL_BODIES")]
    assert (issue["code"], issue["severity"], issue["reason"], issue["limit_mm"]) == (UNDETERMINED, "WARNING", WITHIN_CHORD_DEVIATION, CHORD)
    assert issue["value_mm"] == pytest.approx(-0.005, abs=1e-6)
    run = run_optical_project(document)
    (arrival,) = run.result.observations[0].arrivals
    assert [step.split(":")[0] for step in arrival.lineage] == ["L1/S1", "L1/S2"]


def _block(model_id: str, chord: float | None, size=(4.0, 4.0, 2.0), low=None) -> dict:
    """An opaque block of facets, ``x`` and ``y`` centred, ``z`` from 0 to its height (or from its corner ``low``);
    tessellated with ``chord`` (else exact)."""
    x0, y0, z0 = low if low is not None else (-size[0] / 2.0, -size[1] / 2.0, 0.0)
    xs, ys, zs = (x0, x0 + size[0]), (y0, y0 + size[1]), (z0, z0 + size[2])
    vertices, triangles, _faces = convex_solid([(x, y, z) for z in zs for y in ys for x in xs],
                                               [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]])
    model = {"model_kind": "FACET_SOLID", "vertices_mm": [[f"{c:.9f}" for c in v] for v in vertices],
             "triangles": [list(t) for t in triangles], "approximation": "FACETED_EXACT" if chord is None else "TESSELLATED_FROM_CAD",
             "medium": "OPAQUE", "facet_groups": [{"triangles": list(range(len(triangles))), "traced": "ABSORBED"}],
             "valid_band_nm": dict(BAND), "status": "NOMINAL"}
    if chord is not None:
        model["max_chord_deviation_mm"] = str(chord)
    return {"model_id": model_id, "model": model}


OPAQUE = {"material_id": "OPAQUE", "display_name": "Opaque part (index never used: every facet absorbs)",
          "dispersion": {"kind": "CONSTANT_INDEX", "refractive_index": "1.5"}, "valid_band_nm": dict(BAND)}


@pytest.mark.parametrize(("gap", "expected"), [(0.008, (UNDETERMINED, "WARNING")), (0.0102, None), (-0.0102, (OVERLAP, "ERROR"))])
def test_the_chord_deviations_of_two_tessellated_bodies_add(gap, expected):
    """Two blocks face to face along z, chord deviations 0.006 and 0.004 mm: the parts' shared depth lies within 0.01 mm of
    the facets' (sampled search: neither body is a solid of revolution)."""

    document = project([source(position=(-50.0, 30.0, 0.0)),
                        {**declared_component("A", "other_optical", "BLOCK_A"), "nominal_pose": {"position_mm": [0.0, 0.0, -2.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}},
                        {**declared_component("B", "other_optical", "BLOCK_B"), "nominal_pose": {"position_mm": [0.0, 0.0, gap], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}],
                       [plane("after", (100.0, 30.0, 0.0))])
    status, issues = _issues(with_models(document, [_block("BLOCK_A", 0.006), _block("BLOCK_B", 0.004, (3.0, 3.0, 2.0))], [OPAQUE]))
    if expected is None:
        assert (status, issues) == ("VALID", [])
        return
    (issue,) = issues
    assert (issue["code"], issue["severity"], status) == (*expected, "VALID" if expected[1] != "ERROR" else "INVALID")
    assert issue["value_mm"] == pytest.approx(-gap, abs=1e-6) and issue["limit_mm"] == pytest.approx(0.01, abs=1e-12)


def _telescope() -> tuple[dict, dict]:
    build = build_native_model("compound.keplerian_telescope", {
        "lens1": {"class_id": "lens.singlet", "parameters": {"focal_length_mm": "50", "design_wavelength_nm": "632.8", "material": "N-BK7",
                                                             "diameter_mm": "12.7", "form": "PLANO_EXIT"}},
        "lens2": {"class_id": "lens.singlet", "parameters": {"focal_length_mm": "150", "design_wavelength_nm": "632.8", "material": "N-BK7",
                                                             "diameter_mm": "25.4"}},
        "design_wavelength_nm": "632.8", "focal_stop_diameter_mm": "0.03"})
    base = {"schema": "opensci.project", "project_schema_version": "2.0", "design_intent": "OPTICAL_SYSTEM", "components": [
        source(position=(0.0, 0.0, -500.0), quaternion=(1.0, 0.0, 0.0, 0.0), wavelength_nm=632.8)],
        "observations": [plane("far", (0.0, 0.0, 2000.0), (1.0, 0.0, 0.0, 0.0), radius_mm=50.0)]}
    document = add_to_project(base, build, instance_id="U", position_mm=[0.0, 0.0, 0.0], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0])
    (unit,) = [m for m in document["optical_models"] if m["model"]["model_kind"] == "COMPOUND"]
    return document, unit["model"]["envelope"]


@pytest.mark.parametrize(("inside", "chord", "expected"), [
    (0.02, CHORD, (OVERLAP, "ERROR")), (0.005, CHORD, (UNDETERMINED, "WARNING")), (-0.005, CHORD, (UNDETERMINED, "WARNING")),
    (-0.02, CHORD, None), (0.005, None, (OVERLAP, "ERROR")), (0.0, None, None)])
def test_a_tessellated_part_at_a_unit_envelope_is_decided_only_beyond_its_chord_deviation(inside, chord, expected):
    """A block beside the axis (y 6 to 10 mm, inside the tube) whose face reaches ``inside`` mm past the Keplerian
    telescope's exit face into its envelope (negative: stays outside)."""

    document, envelope = _telescope()
    z_max = float(envelope["z_max_mm"])
    document = with_models(document, [*document["optical_models"], _block("BLOCK", chord)], [*document.get("model_materials", []), OPAQUE])
    document["components"].append({**declared_component("P", "other_optical", "BLOCK"),
                                   "nominal_pose": {"position_mm": [0.0, 8.0, z_max - inside], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}})
    report = json_api.inspect_optical_solids(document)
    assert report["ok"], report
    issues = [i for i in report["issues"] if i.get("other_region") == "UNIT_ENVELOPE"]
    if expected is None:
        assert issues == [] and report["status"] == "VALID"
        return
    (issue,) = issues
    assert (issue["code"], issue["severity"], issue["instance_id"], issue["other_instance_id"], issue["zone"]) == (*expected, "P", "U", "UNIT_ENVELOPE")
    assert report["status"] == ("INVALID" if expected[1] == "ERROR" else "VALID")
    assert issue["value_mm"] == pytest.approx(inside, abs=1e-6)
    assert issue.get("limit_mm") == chord
    if expected[0] == UNDETERMINED:
        assert issue["reason"] == WITHIN_CHORD_DEVIATION and "not determined" in issue["message"]
        assert f"between {round(inside - CHORD, 6):g} and {round(inside + CHORD, 6):g} mm" in issue["message"]


@pytest.mark.parametrize(("out", "chord", "expected"), [
    (0.02, CHORD, ("MEMBER_OUTSIDE_ENVELOPE", "ERROR")), (0.005, CHORD, (UNDETERMINED, "WARNING")),
    (-0.005, CHORD, (UNDETERMINED, "WARNING")), (-0.02, CHORD, None), (0.005, None, ("MEMBER_OUTSIDE_ENVELOPE", "ERROR")),
    (-0.005, None, None)])
def test_a_tessellated_member_at_its_unit_s_envelope_is_decided_only_beyond_its_chord_deviation(out, chord, expected):
    """A block as a member of the Keplerian telescope beside the axis, its face ``out`` mm before the envelope's entrance
    face (negative: inside it)."""

    document, envelope = _telescope()
    document = with_models(document, [*document["optical_models"], _block("BLOCK", chord, (3.0, 4.0, 2.0))],
                           [*document.get("model_materials", []), OPAQUE])
    (unit,) = [m for m in document["optical_models"] if m["model"]["model_kind"] == "COMPOUND"]
    z_min = float(envelope["z_min_mm"])
    unit["model"]["members"].append({"member_id": "BLK", "model_id": "BLOCK",
                                     "pose": {"position_mm": [0.0, 9.0, z_min - out], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}})
    report = json_api.inspect_optical_solids(document)
    assert report["ok"], report
    issues = [i for i in report["issues"] if i.get("member_id") == "BLK"]
    if expected is None:
        assert issues == [] and report["status"] == "VALID"
        return
    (issue,) = issues
    assert (issue["code"], issue["severity"], issue["instance_id"], issue["zone"]) == (*expected, "U", "UNIT_ENVELOPE")
    assert report["status"] == ("INVALID" if expected[1] == "ERROR" else "VALID")
    assert issue["value_mm"] == pytest.approx(out, abs=1e-6) and issue.get("limit_mm") == chord
    if expected[0] == UNDETERMINED:
        assert issue["reason"] == WITHIN_CHORD_DEVIATION and "not determined" in issue["message"]
        assert f"between {round(out - CHORD, 6):g} and {round(out + CHORD, 6):g} mm outside" in issue["message"]


@pytest.mark.parametrize(("size", "diagonal"), [(0.2, True), (0.05, False)])
def test_a_gap_within_the_deviation_is_found_between_small_parts(size, diagonal):
    """Two tessellated cubes (chord deviation 0.01 mm each) 0.015 mm apart: corner to corner along (1, 1, 1) for 0.2 mm
    cubes whose frames' origins are their far corners (their bounding spheres about the origins, 1.01 of their reach, are
    apart: the search must look beyond them by the deviations) and face to face for 0.05 mm cubes (the gap exceeds their
    boxes' search margin, 0.1 of the diagonal plus 1e-3 mm). Either is not determined, not clear."""

    gap = 0.015
    if diagonal:  # (A from 0 to size, B from -size to 0 in its frame: the facing corners are the farthest from the origins)
        models = [_block("A", CHORD, (size,) * 3, (0.0, 0.0, 0.0)), _block("B", CHORD, (size,) * 3, (-size,) * 3)]
        offset = [2.0 * size + gap / math.sqrt(3.0)] * 3
    else:
        models = [_block("A", CHORD, (size,) * 3), _block("B", CHORD, (size,) * 3)]
        offset = [0.0, 0.0, size + gap]
    document = project([source(position=(-50.0, 30.0, 0.0)), declared_component("A", "other_optical", "A", quaternion=(1.0, 0.0, 0.0, 0.0)),
                        declared_component("B", "other_optical", "B", position=offset, quaternion=(1.0, 0.0, 0.0, 0.0))],
                       [plane("after", (100.0, 30.0, 0.0))])
    status, issues = _issues(with_models(document, models, [OPAQUE]))
    (issue,) = issues
    assert (issue["code"], issue["severity"], status) == (UNDETERMINED, "WARNING", "VALID")
    assert issue["value_mm"] == pytest.approx(-gap, abs=1e-6) and issue["limit_mm"] == pytest.approx(2 * CHORD, abs=1e-12)


def test_a_lens_in_a_ring_mount_runs_and_its_beam_passes_the_bore():
    run = run_optical_project(_lens_in_ring(6.5))
    (arrival,) = run.result.observations[0].arrivals
    assert [step.split(":")[0] for step in arrival.lineage] == ["L1/S1", "L1/S2"]
    assert arrival.beam.power_W > 0.9e-3 and run.result.power_budget.conserved
