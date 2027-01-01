"""An array is one Project member and one scene body per cell, including across the 64-declaration boundary."""

from __future__ import annotations

import json

import pytest
from declared_helpers import compound_model, cylinder, declared_component, stop_model, with_models
from local_helpers import plane, project, source
from os_optics._vendor.shared_contracts.optical_design.optical_model import CompoundModelV1
from os_optics._vendor.shared_contracts.optical_view import OpticalSimulationSceneV1
from os_optics.local import json_api
from os_optics.optical_view import parse_glb


def _stops(*sizes):
    unit = compound_model(
        "unit", [(f"A{k}", "stop", (0, 0, k), (1, 0, 0, 0)) for k in range(len(sizes))], cylinder("100", "-1", "65")
    )
    for member, size in zip(unit["model"]["members"], sizes, strict=True):
        if size is not None:
            member["array"] = {"layout": "RECTANGULAR", "pitch_mm": ["2", "2"], "counts": list(size)}
    return unit


def test_array_bodies_survive_layout_complete_run_scene_reload_and_glb():
    doc = project(
        [source(position=(-100.0, 0.0, 0.0), wavelength_nm=632.8), declared_component("OBJ", "lens", "unit")],
        [plane("P", (90.0, 0.0, 0.0), radius_mm=20.0)],
    )
    design = with_models(doc, [stop_model(opening_radius_mm="0.4", edge_radius_mm="0.8"), _stops((13, 5))], [])
    ids = [f"A0_{row}_{column}" for row in range(5) for column in range(13)]
    layout = json_api.project_layout(design)
    assert layout["ok"], layout.get("error")
    unit = next(e for e in layout["layout"]["elements"] if e["element_id"] == "OBJ")
    assert [m["member_id"] for m in unit["geometry"]["members"]] == ids
    result = json_api.run_project(design)
    assert result["ok"], result.get("error")
    scene = OpticalSimulationSceneV1.model_validate_json(result["files"]["optical_scene.json"])
    geometry = next(e.geometry for e in scene.elements if e.element_id == "OBJ")
    assert [m.member_id for m in geometry.members] == ids
    assert geometry.members[-1].pose.position_mm == (12.0, 4.0, 0.0)
    gltf, _ = parse_glb(result["files"]["optical_scene.glb"])
    node = next(n for n in gltf["nodes"] if n["name"] == "element:OBJ")
    assert [gltf["nodes"][i]["extras"]["member_id"] for i in node["children"]] == ids

    # Reading a scene enforces the aggregate cell cap even in the absence of the original Project.
    cells = [geometry.members[0].model_copy(update={"member_id": f"M{i}"}) for i in range(513)]
    body = geometry.model_dump()
    assert len(type(geometry).model_validate({**body, "members": tuple(cells[:-1])}).members) == 512
    with pytest.raises(ValueError, match="at most 512"):
        type(geometry).model_validate({**body, "members": tuple(cells)})


def test_scene_cell_limit_does_not_relax_project_declaration_or_array_limits():
    def validate(*sizes):
        return CompoundModelV1.model_validate_json(json.dumps(_stops(*sizes)["model"]))

    assert len(validate(*([None] * 64)).members) == 64
    assert len(validate((16, 16), (16, 16)).members) == 2
    with pytest.raises(ValueError, match="at most 64"):
        validate(*([None] * 65))
    with pytest.raises(ValueError, match="at most 256"):
        validate((257, 1))
    with pytest.raises(ValueError, match="at most 512"):
        validate((16, 16), (16, 16), None)
