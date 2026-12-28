"""Edited ZMX hand-offs. Compare a fixed geometric pupil sample, including missed and obstructed rays."""
from __future__ import annotations

import math
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import pytest

from os_optics.local import load_public_catalog
from os_optics.local.paraxial import paraxial_analysis
from os_optics.local.system_aperture import trace_system_pupil
from os_optics.prescription import export_prescription, read_prescription_project

ROOT = Path(__file__).parent / "fixtures" / "zmx"
PUPIL = [(0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5), (1, 0), (-1, 0), (0, 1), (0, -1)]


def _rms(points):
    x, y = (math.fsum(axis) / len(points) for axis in zip(*points))
    return math.sqrt(math.fsum((u - x)**2 + (v - y)**2 for u, v in points) / len(points))


def _compare_field(a, b, source, catalog):
    samples = defaultdict(list)
    first, second = (trace_system_pupil(p, source_id=source, pupil_coordinates=PUPIL, catalog=catalog) for p in (a, b))
    assert first["entrance_pupil_z_mm"] == pytest.approx(second["entrance_pupil_z_mm"], rel=1e-10, abs=0)
    for x, y in zip(first["rays"], second["rays"], strict=True):
        assert (x["pupil_coordinate"], x["wavelength_nm"]) == (y["pupil_coordinate"], y["wavelength_nm"])
        pairs = samples[x["wavelength_nm"]]
        # The Keck centre ray falls in the hole. Match clipped/missed rays as well as image arrivals.
        assert [p["lineage"] for p in x["paths"]] == [p["lineage"] for p in y["paths"]]
        for u, v in zip(x["observations"], y["observations"], strict=True):
            xy = (u["u_mm"], u["v_mm"])
            uv = (v["u_mm"], v["v_mm"])
            assert xy == pytest.approx(uv, rel=0, abs=1e-9)
            pairs.append((xy, uv))
    assert samples
    for wave, pairs in samples.items():
        assert len(pairs) >= 2, (source, wave)
        before, after = zip(*pairs)
        assert _rms(before) == pytest.approx(_rms(after), rel=0, abs=1e-9)


@pytest.mark.parametrize("name", ["Keck_f13", "5000548a", "US04384765-1", "zoom/US20130335830_Example01P"])
def test_edited_prescription_round_trip(name, tmp_path):
    zoom = name.startswith("zoom/")
    catalog = load_public_catalog(ROOT / ("zoom/catalog.json" if zoom else "microscope-glasses.json"))
    original = read_prescription_project(ROOT / f"{name}.zmx", catalog=catalog)
    data = original.payload()
    # Move each image, including the zoom's non-nominal observation overrides.
    for item in [*data["observations"], *(o for c in data.get("configurations", []) for o in c["observation_poses"])]:
        pos = item["pose"]["position_mm"]
        pos[2] = float(Decimal(str(pos[2])) + Decimal("0.25"))
    edited = type(original).model_validate(data)
    options = dict(catalog=catalog, require_optical_match=True, all_configurations=zoom)
    result = export_prescription(edited, **options)
    assert result.ok, result.report["refused"]
    check = result.report["read_back"]
    if zoom:
        assert "MNUM 3 2" in result.text
        assert check["active_configuration"] == "config-2"
    if name == "Keck_f13":
        assert result.text.count("GLAS MIRROR") == 2 and "CLAP 1000 5480" in result.text
        losses = {(e["code"], e["field"]) for e in result.report["source_losses"] if e["where"]}
        assert {("COMMENT_LOST", "NOTE"), ("FROZEN_SURFACE_SOLVE", "PZUP"), ("DUMMY_SURFACE", "SURF")} <= losses
    path = tmp_path / "edited.zmx"
    path.write_text(result.text, encoding="utf-8", newline="")
    reopened = read_prescription_project(path, catalog=catalog)
    if zoom:
        for before, after in zip(edited.configurations, reopened.configurations, strict=True):
            assert before.model_dump(exclude={"label"}) == after.model_dump(exclude={"label"})
            if before.label != after.label:
                assert any(e["code"] == "DESCRIPTION_CHANGED" and e["where"] == before.configuration_id
                           and e["field"] == "configurations" for e in result.report["entries"])
    assert export_prescription(reopened, **options).text == result.text
    for config in edited.configurations or (None,):
        state = check["configurations"][config.configuration_id] if config else check
        assert state["prescription_hash_equal"] and state["surface_table_equal"]
        assert state["source_pose_max_difference"] <= 1e-12
        a, b = (p.configured(config.configuration_id) if config else p for p in (edited, reopened))
        assert a.observations == b.observations
        assert a.system_aperture == b.system_aperture
        assert a.model_materials == b.model_materials
        assert [m.model for m in a.optical_models] == [m.model for m in b.optical_models]
        components = [c.instance_id for c in a.components if c.optical_model_id and c.optical_role in ("lens", "mirror")]
        assert components
        request = {"components": components, "wavelength_nm": a.system_aperture.primary_wavelength_nm}
        first, second = (paraxial_analysis(p, request, catalog=catalog)["system"] for p in (a, b))
        for key in ("efl_mm", "bfl_mm", "ffd_mm"):
            assert first[key] == pytest.approx(second[key], rel=1e-10, abs=0)
        for source in (c.instance_id for c in a.components if c.source_model):
            _compare_field(a, b, source, catalog)


def test_missing_import_history_and_unsupported_mirror_edit():
    keck = read_prescription_project(ROOT / "Keck_f13.zmx")
    old = keck.payload()
    del old["prescription_import_losses"]
    assert type(keck).model_validate(old).payload() == old
    secondary = next(c for c in old["components"] if c["instance_id"] == "M2")
    secondary["nominal_pose"]["position_mm"][0] += 0.01
    result = export_prescription(old, require_optical_match=True)
    assert not result.ok
    assert any(e["where"] == "M2/S1" and e["code"] == "NON_COAXIAL_POSE" for e in result.report["entries"])


def test_zoom_requires_a_complete_verified_file():
    for option in ({"format": "seq"}, {"read_back": False}, {"configuration_id": "config-1"}):
        result = export_prescription({}, all_configurations=True, **option)
        assert not result.ok and result.report["refused"] == ["OPTIONS_INVALID"]
    catalog = load_public_catalog(ROOT / "microscope-glasses.json")
    data = read_prescription_project(ROOT / "5000548a.zmx", catalog=catalog).payload()
    source = next(c for c in data["components"] if c["instance_id"] == "SRC1")
    model = {**source["source_model"], "waist_radius_mm": 0.01}
    data["configurations"] = [{"configuration_id": "first"}, {"configuration_id": "other", "source_models": [
        {"instance_id": "SRC1", "source_model": model}]}]
    result = export_prescription(data, all_configurations=True, catalog=catalog)
    assert not result.ok and result.report["read_back"]["opened"]
    assert any(e["where"] == "other/field sources" and "SRC1" in e["detail"] and e["status"] == "REFUSED"
               for e in result.report["entries"])


def test_source_losses_survive_save_and_distinguish_substitution_from_later_edits(tmp_path):
    import material_catalog36

    path = tmp_path / "source.csv"
    path.write_text("surface,radius,thickness,material,semi_diameter,comment\n"
                    "front,60,6,S-FPL51,10,private note\nback,-40,90,,10,\n", encoding="utf-8")
    catalog = material_catalog36.catalog()
    project = read_prescription_project(path, catalog=catalog)
    payload = project.payload()
    payload["optical_models"][0]["display_name"] = "After editing"
    result = export_prescription(payload, catalog=catalog, format="surface-table-json")
    losses = {item["code"]: item for item in result.report["source_losses"]}
    assert "private note" not in str(losses)
    assert "front" in losses["COMMENT_LOST"]["where"]
    assert losses["LABEL_RENUMBERED"]["where"] == "surface back"
    assert "S-FPL51" in losses["GLASS_SUBSTITUTED"]["detail"]
    assert all(item["status"] == "DEGRADED" for item in losses.values())
