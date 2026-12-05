"""Facet solids in the optical-solid check (``optical_solids.bodies.Facets``): the body of a ``FACET_SOLID`` is its closed
facets, not a box around them, so a lens may sit inside a ring mount of facets.

* the depth of a point in a facet solid is its signed distance: a cube against the closed form of a box, a frame (a plate
  with a square hole) at points of known distance, in the plate, in its hole, above it and beside it;
* a lens (edge radius 6.35 mm) inside a 64-sided tessellated ring: with clearance (bore 6.5 mm) valid with no finding;
  in a bore of 6 mm an overlap of exactly the depth of the lens's edge beyond the bore's facets, ``6.35 - 6 cos(pi/64)``;
  seated in a bore of 6.35 mm, whose facets cut ``6.35 (1 - cos(pi/64))`` into the lens, a contact within the ring's
  stated chord deviation (``WITHIN_CHORD_DEVIATION``), and an overlap when the same facets are stated exact;
* a Project whose lens sits in a ring mount runs, and the beam passes the lens and the bore.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from os_optics.local import json_api, run_optical_project
from os_optics.optical_solids import WITHIN_CHORD_DEVIATION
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


@pytest.mark.parametrize(("bore", "approximation", "expected"), [
    (6.0, "TESSELLATED_FROM_CAD", ("OPTICAL_BODIES_OVERLAP", "ERROR", "INVALID", None)),
    (LENS_EDGE, "TESSELLATED_FROM_CAD", ("OPTICAL_BODIES_TOUCH", "INFO", "VALID", WITHIN_CHORD_DEVIATION)),
    (LENS_EDGE, "FACETED_EXACT", ("OPTICAL_BODIES_OVERLAP", "ERROR", "INVALID", None)),
])
def test_a_lens_cut_by_a_ring_s_facets_overlaps_beyond_their_chord_deviation(bore, approximation, expected):
    status, issues = _issues(_lens_in_ring(bore, approximation=approximation))
    (issue,) = issues
    code, severity, verdict, reason = expected
    assert (issue["code"], issue["severity"], status, issue.get("reason")) == (code, severity, verdict, reason)
    assert {issue["instance_id"], issue["other_instance_id"]} == {"L1", "MOUNT"}
    # the deepest point: the lens's edge against the middle of a bore facet, which lies bore cos(pi / SIDES) from the axis
    assert issue["value_mm"] == pytest.approx(LENS_EDGE - bore * math.cos(math.pi / SIDES), abs=1e-6)
    assert issue.get("limit_mm") == (CHORD if approximation == "TESSELLATED_FROM_CAD" else None)


def test_a_lens_in_a_ring_mount_runs_and_its_beam_passes_the_bore():
    run = run_optical_project(_lens_in_ring(6.5))
    (arrival,) = run.result.observations[0].arrivals
    assert [step.split(":")[0] for step in arrival.lineage] == ["L1/S1", "L1/S2"]
    assert arrival.beam.power_W > 0.9e-3 and run.result.power_budget.conserved
