"""A shared pupil preparation never reuses the rays, or a stale prescription or file."""

from __future__ import annotations

import json

import numpy as np
import pytest

from os_optics.local import EvaluationSession, LocalRunError, trace_system_pupil

from declared_helpers import declared_component, thin_lens_model
from local_helpers import PCX_F50, catalog_document, element
from test_system_aperture import FIELD, IDENTITY, aperture, project


def test_same_design_reuses_preparation_but_each_batch_traces_again():
    doc = project(aperture("FLOAT_BY_STOP", None, stop_surface_id="IRIS/stop"))
    session = EvaluationSession()
    for y, wavelength in ((0.5, 500), (0.75, 550), (0.5, 500)):
        options = dict(source_id=FIELD, pupil_coordinates=[(0, y)], wavelength_nm=wavelength)
        received = trace_system_pupil(doc, session=session, **options)
        assert received == trace_system_pupil(doc, **options)
        assert received["rays"][0]["observations"][0]["v_mm"] == pytest.approx(2 * y)
        received["rays"].clear()
    assert session.statistics()["prepared"] == 1

    # Edit the original dictionary in place, keeping the same model and source identifiers.
    doc["optical_models"][0]["model"]["opening_radius_mm"] = "1"
    changed = trace_system_pupil(doc, session=session, **options)
    assert changed == trace_system_pupil(doc, **options)
    assert changed["entrance_pupil_radius_mm"] == 1
    assert session.statistics()["prepared"] == 2
    doc["components"][0]["source_model"]["spectral_lines"][0]["wavelength_nm"] = 520
    with pytest.raises(ValueError, match="wavelength_nm"):
        trace_system_pupil(doc, session=session, **options)
    assert session.statistics()["prepared"] == 3


def test_switch_configuration_and_edit_the_file(tmp_path):
    doc = project(aperture())
    doc["configurations"] = [{"configuration_id": "nominal"},
                             {"configuration_id": "small", "system_aperture": aperture(value=2)}]
    path = tmp_path / "project.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    session = EvaluationSession()
    options = dict(source_id=FIELD, pupil_coordinates=[(0, 0.75)], wavelength_nm=550)
    for config, y in (("nominal", 1.5), ("nominal", 1.5), ("small", 0.75)):
        result = trace_system_pupil(path, configuration_id=config, session=session, **options)
        assert result["rays"][0]["observations"][0]["v_mm"] == pytest.approx(y)
    assert session.statistics()["prepared"] == 2
    doc["optical_models"][0]["model"]["opening_radius_mm"] = "0.5"
    path.write_text(json.dumps(doc), encoding="utf-8")
    blocked = trace_system_pupil(path, configuration_id="small", session=session, **options)
    assert not blocked["rays"][0]["observations"]
    assert session.statistics()["prepared"] == 3


def test_f_number_uses_the_current_lens_and_no_cache_means_no_cache():
    doc = project(aperture("IMAGE_F_NUMBER", 5))
    doc["optical_models"].append(thin_lens_model("lens", "20"))
    doc["components"].append(declared_component("LENS", "lens", "lens", (0, 0, 3), quaternion=IDENTITY))
    session = EvaluationSession(compiled_cache_size=0)
    options = dict(source_id=FIELD, pupil_coordinates=[(0, 0.5)], wavelength_nm=550)
    for focal in ("20", "20", "10"):
        doc["optical_models"][1]["model"]["focal_length_mm"] = focal
        result = trace_system_pupil(doc, session=session, **options)
        assert result == trace_system_pupil(doc, **options)
        assert result["entrance_pupil_radius_mm"] == float(focal) / 10
    stats = session.statistics()
    assert stats["prepared"] == 6  # one system lowering and one paraxial analysis for each request
    assert stats["held_elements"] == stats["reused_elements"] == 0


def test_session_validates_external_patterns_on_every_trace(tmp_path):
    from test_modulator_run import DMD, MODULATOR_CATALOG, catalog_device, codes, file_pattern, npy

    data = npy(np.ones((1080, 1920), dtype=np.uint8))
    pattern_path = tmp_path / "mirrors.npy"
    pattern_path.write_bytes(data)
    device = catalog_device(DMD, file_pattern("BINARY", pattern_path.name, data))
    device["nominal_pose"] = {"position_mm": [0, 0, 5], "quaternion_wxyz": [0, 1, 0, 0]}
    doc = project(aperture())
    doc["components"].append(device)
    path = tmp_path / "project.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    session = EvaluationSession(catalog=MODULATOR_CATALOG)
    options = dict(source_id=FIELD, pupil_coordinates=[(0, 0)], wavelength_nm=550)
    assert trace_system_pupil(path, session=session, **options) == trace_system_pupil(path, catalog=MODULATOR_CATALOG, **options)
    pattern_path.write_bytes(b"changed")
    with pytest.raises(LocalRunError) as error:
        trace_system_pupil(path, session=session, **options)
    assert "MODULATOR_PATTERN_HASH_MISMATCH" in codes(error.value)


def test_catalog_file_is_resolved_even_when_the_project_is_unchanged(tmp_path):
    path = tmp_path / "catalog.json"
    catalog = catalog_document()
    path.write_text(json.dumps(catalog), encoding="utf-8")
    doc = project(aperture())
    doc["components"].append(element("LENS", "lens", PCX_F50, position=(0, 0, 4), quaternion=IDENTITY))
    session = EvaluationSession(catalog=path)
    options = dict(source_id=FIELD, pupil_coordinates=[(0, 0.5)], wavelength_nm=550)
    assert trace_system_pupil(doc, session=session, **options) == trace_system_pupil(doc, catalog=path, **options)
    catalog["products"] = [item for item in catalog["products"] if item["optical_sku"] != PCX_F50]
    path.write_text(json.dumps(catalog), encoding="utf-8")
    with pytest.raises(LocalRunError, match=PCX_F50):
        trace_system_pupil(doc, session=session, **options)


def test_a_session_owns_its_catalog_and_pattern_sources():
    with pytest.raises(ValueError, match="session"):
        trace_system_pupil(project(aperture()), source_id=FIELD, session=EvaluationSession(), pattern_files={})
