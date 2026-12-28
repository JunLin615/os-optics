from math import sqrt

import numpy as np
import pytest

from os_optics.viewer.model import ViewMesh, view_document
from os_optics.viewer.optical import ViewerInputError
from os_optics.viewer.rigid_component import rigid_component_scene


def test_rigid_component_uses_complete_asset_and_keeps_pick_pose_on_withdrawal():
    mesh = ViewMesh(np.array([[2., 0., 0.], [3., 0., 0.], [2., 1., 0.]]), np.array([[0, 1, 2]]),
                    (.3, .4, .5), 1., "test", normals=np.tile([1., 0., 0.], (3, 1)))
    meshes = {"base": (mesh,), "carrier": (mesh,)}
    q = sqrt(.5)
    poses = {"base": {"position_mm": (1., 0., 0.), "quaternion_wxyz": (1., 0., 0., 0.)},
             "carrier": {"position_mm": (3., -2., 0.), "quaternion_wxyz": (q, 0., 0., q)}}

    class Display:
        withdrawn = False

        def select_bodies(self, sku, chain):
            assert (sku, chain) == ("MOUNT", ("base", "carrier"))
            if self.withdrawn:
                return {}, {"display_fallback": "STEP unavailable"}
            return {key: (meshes[key], {"display_source": "STEP", "display_body_key": key})
                    for key in chain}, {}

        def identity(self):
            return {"enabled": True}

    display = Display()
    scene = rigid_component_scene("part", "MOUNT", poses, meshes, display=display)
    fixed, moving = scene.parts
    np.testing.assert_allclose(fixed.meshes[0].positions, mesh.positions + [1., 0., 0.])
    np.testing.assert_allclose(moving.meshes[0].positions, [[3., 0., 0.], [3., 1., 0.], [2., 0., 0.]], atol=1e-12)
    np.testing.assert_allclose(moving.meshes[0].normals, np.tile([0., 1., 0.], (3, 1)), atol=1e-12)
    pick = view_document(scene)["parts"][1]
    assert pick["facts"]["position_mm"] == [3., -2., 0.]
    assert pick["facts"]["quaternion_wxyz"] == [q, 0., 0., q]
    display.withdrawn = True
    fallback = rigid_component_scene("part", "MOUNT", poses, meshes, display=display)
    for previous, current in zip(scene.parts, fallback.parts, strict=True):
        assert current.facts["display_source"] == "preview"
        assert current.facts["display_fallback"] == "STEP unavailable"
        assert "display_fidelity" not in current.facts
        np.testing.assert_array_equal(current.meshes[0].positions, previous.meshes[0].positions)
    with pytest.raises(ViewerInputError, match="matching solved poses"):
        rigid_component_scene("part", "MOUNT", {"base": poses["base"]}, meshes)
