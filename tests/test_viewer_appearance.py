"""Local appearance hints must neither replace geometry nor escape in a default document."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from os_optics.catalog.display_geometry import _local_appearance
from os_optics.viewer import package_view_scene, view_document
from os_optics.viewer.display_geometry import _cad_appearance
from os_optics.viewer.model import ViewMesh


def test_preview_ranges_are_bound_and_local(tmp_path):
    path = tmp_path / "hints.json"
    assert _local_appearance(str(path)) is None
    path.write_bytes(b'{"version":')
    assert _local_appearance(str(path)) is None
    mesh = ViewMesh(np.eye(3), np.array([[0, 1, 2], [2, 1, 0]]), (0.5, 0.5, 0.5), 1.0, "cad")
    digest = sha256(mesh.positions.astype("<f4").tobytes() + mesh.triangles.astype("<u4").tobytes()).hexdigest()
    source = "a" * 64
    rows = [[1, "#ababab", 0.6, 0.45], [2, "#242427", 0.3, 0.7]]
    item = dict(mesh_sha256=digest, ranges=rows)
    hints = dict(version=1, assets={source: item})
    path.write_text(json.dumps(hints))
    styled = _cad_appearance(mesh, source, _local_appearance(str(path)))
    assert styled.preview_ranges == tuple(map(tuple, rows))
    assert styled.positions is mesh.positions and styled.triangles is mesh.triangles
    assert _cad_appearance(mesh, "b" * 64, hints) is mesh
    reordered = replace(mesh, triangles=mesh.triangles[::-1])
    assert _cad_appearance(reordered, source, hints) is reordered
    for bad in ([], rows[:1], rows[::-1], [rows[0]] * 2, [[2, "#ffffff", -1, 0.2]],
                [[True, "no", 1, 0]], [[2, "#rrggbb", 1, 0]], [[2, "#ffffff", 0.7, float("nan")]]):
        item["ranges"] = bad
        assert _cad_appearance(mesh, source, hints) is mesh
    preview = Path(__file__).parent / "fixtures/assembly_preview/reference.assembly-preview.zip"
    scene = package_view_scene(preview)
    scene = replace(scene, parts=(replace(scene.parts[0], meshes=(styled,)), *scene.parts[1:]))
    assert "preview_ranges" not in view_document(scene)["parts"][0]["meshes"][0]
    assert view_document(scene, include_preview=True)["parts"][0]["meshes"][0]["preview_ranges"] == rows
