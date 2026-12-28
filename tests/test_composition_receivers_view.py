"""Receiver geometry uses the solved pose and keeps the Project's virtual observations."""

from math import sqrt
from types import SimpleNamespace

import numpy as np
import pytest

from os_optics.viewer import composition, view_document
from os_optics.viewer.composition_display import receiver_part
from os_optics.viewer.model import ViewBeam, ViewMarker


def _row(kind, **dimensions):
    pose = dict(position_mm=[12, 22, 90], quaternion_wxyz=[sqrt(.5), 0., 0., sqrt(.5)])
    receiver = dict(observation="T", kind=kind, front_mm=[12, 20, 90], size_mm=[20, 16, 4], **dimensions)
    return dict(id="end.sensor", role="CUSTOMER_RECEIVER", sku=None, pose=pose, receiver=receiver)


@pytest.mark.parametrize("kind, diameter", [("CAMERA", None), ("POWER_SENSOR", 8), ("BEAM_PROFILER", 16)])
def test_active_surface_is_flush_and_rotates_with_the_housing(kind, diameter):
    part = receiver_part(_row(kind, active_size_mm=[10, 6], active_diameter_mm=diameter))
    assert part.part_class == "CUSTOMER_SUPPLIED" and part.sku is None
    np.testing.assert_allclose(part.bounds, [[2, 20, 82], [22, 24, 98]])
    sensor, = (m for m in part.meshes if m.material == "SENSOR")
    np.testing.assert_allclose(sensor.positions[:, 1], 20)
    np.testing.assert_allclose(sensor.normals[:, 1], -1)
    face = sensor.positions[:, [0, 2]] - [12, 90]
    if diameter:
        np.testing.assert_allclose(np.linalg.norm(face, axis=1), diameter / 2)
    else:
        np.testing.assert_allclose(np.abs(face), np.tile((5, 3), (len(face), 1)))
    # The sensor replaces its patch on the front cap, so two opaque faces never coincide.
    front_area = 0
    for mesh in part.meshes:
        tri = mesh.positions[mesh.triangles]
        a, b, c = tri[np.isclose(tri[:, :, 1], 20).all(axis=1)].transpose(1, 0, 2)
        front_area += np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
    assert front_area == pytest.approx(20 * 16)


def test_catalog_panel_retains_the_marker_without_restoring_the_kit_post(monkeypatch):
    panel = _row("SCREEN", active_size_mm=[20, 16])
    panel.update(role="OBSERVATION_SCREEN", sku="panel-kit", placement_basis="ASSUMED_REFERENCE")
    endpoint = np.array([12, 20, 90])
    marker = ViewMarker("T", "OBSERVATION", "T", endpoint)
    beam = ViewBeam("main", (0., 1., 0.), 532., (("DESIGN_AXIS", np.array([[12, 0, 90], endpoint])),))
    native = SimpleNamespace(parts=(), beams=(beam,), markers=(marker,))
    monkeypatch.setattr("os_optics.viewer.plan_view_scene", lambda *args, **kwargs: native)
    monkeypatch.setattr(composition, "static_part", lambda *args: pytest.fail("unmodified kit requested"))
    planner = SimpleNamespace(native=(None, None, ()), sources=SimpleNamespace(opensci=None))
    snapshot = dict(groups={}, screening={}, design_bom=dict(parts=[panel]), digest="preview", bindings={})
    scene = composition.composition_scene(planner, snapshot, display=object())
    assert scene.markers[0] is marker and scene.beams[0] is beam
    part, = view_document(scene)["parts"]
    assert part["facts"]["receiver"]["observation"] == "T"
    assert part["facts"]["placement_basis"] == "ASSUMED_REFERENCE"
    assert part["sku"] == "panel-kit" and part["bounds"]["size_mm"] == [20, 4, 16]
    white, = part["meshes"]
    assert min(white["rgb"]) > .85 and white["finish"]["roughness"] > .8
