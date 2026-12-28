"""Synthetic numerical mesh fixtures for the optional CAD worker protocol."""

import json
from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest

from os_optics._vendor.shared_contracts.display_geometry import DisplayCadRefV2
from os_optics.viewer import model_loader as loader
from os_optics.viewer.model import view_document
from os_optics.viewer.optical import ViewerInputError

SOURCE = b"synthetic CAD"
DIGEST = sha256(SOURCE).hexdigest()


@pytest.fixture
def reference():
    return DisplayCadRefV2(
        opensci_sku="OS-TEST", format="STEP", sha256=DIGEST, size_bytes=len(SOURCE), unit="in",
        frame=dict(origin_mm=(0., 0., 0.), x=(1., 0., 0.), y=(0., 1., 0.), z=(0., 0., 1.)),
        groups=(), cacheable=False,
    )


def mesh_archive(*, manifest_changes=None, **changes):
    manifest = dict(
        revision=1, source_sha256=DIGEST, source_unit="in", cache_key="a" * 64, unit="mm",
        cache_hit="miss", appearance="neutral_default", bodies=[
            dict(key="base", triangles=1, faces=1, entities=1,
                 bounds_mm=[[0., 0., 0.], [25.4, 2., 0.]], envelope_deviation_mm=0.),
        ],
    )
    manifest.update(manifest_changes or {})
    arrays = dict(
        positions_mm=np.array([[0., 0., 0.], [25.4, 0., 0.], [0., 2., 0.]]),
        normals=np.tile([0., 0., 1.], (3, 1)), triangles=np.array([[0, 1, 2]]),
        face_ends=np.array([1]), entity_ends=np.array([1]),
        cad_bounds_mm=np.array([[0., 0., 0.], [25.4, 2., 0.]]),
    )
    arrays.update(changes)
    stream = BytesIO()
    np.savez(stream, manifest=json.dumps(manifest), **{f"body_0_{key}": value for key, value in arrays.items()})
    return stream.getvalue()


@pytest.mark.parametrize("suffix", [".STEP", ".stp", ".igs", ".IGES"])
def test_local_file_is_path_free_and_already_in_mm(tmp_path, monkeypatch, suffix):
    from os_optics.cli_view import TARGET_CAD, target_kind

    path = tmp_path / f"private name{suffix}"
    assert target_kind(str(path)) == TARGET_CAD
    monkeypatch.setenv("OPENSCI_CAD_CACHE_DIR", str(tmp_path / "cache"))

    def worker(*args, payload=None):
        assert args == ("--cache-dir", str(tmp_path / "cache"), "--", str(path))
        assert payload is None
        return mesh_archive()

    monkeypatch.setattr(loader, "_worker", worker)
    scene = loader.cad_view_scene(path)
    assert scene.bounds_max.tolist() == [25.4, 2., 0.]
    assert scene.parts[0].facts["source_unit"] == "in"
    assert scene.parts[0].facts["display_source"] == ("STEP" if suffix in (".STEP", ".stp") else "IGS")
    assert scene.parts[0].meshes[0].normals.tolist() == [[0., 0., 1.]] * 3
    assert "private name" not in json.dumps(view_document(scene))


def test_catalog_checks_source_and_sends_reference_without_path(monkeypatch, reference):
    def worker(*args, payload):
        assert args == ("--catalog-stdin",)
        header, raw = payload.split(b"\n", 1)
        assert DisplayCadRefV2.model_validate_json(header) == reference
        assert raw == SOURCE
        return mesh_archive()

    monkeypatch.setattr(loader, "_worker", worker)
    mesh, = loader.load_cad(SOURCE, reference)
    assert mesh.positions[1, 0] == 25.4
    with pytest.raises(ViewerInputError, match="reference"):
        loader.load_cad(b"x" * len(SOURCE), reference)


def test_local_cache_write_failure_is_reported_in_scene(monkeypatch):
    monkeypatch.setenv("OPENSCI_CAD_CACHE_DIR", "/dev/null/cache")
    monkeypatch.setattr(loader, "_worker", lambda *_: mesh_archive(manifest_changes={"cache_warning": "write_failed"}))
    doc = view_document(loader.cad_view_scene("local.step"))
    assert doc["parts"][0]["facts"]["cache_hit"] == "miss"
    assert doc["parts"][0]["facts"]["cache_warning"] == "write_failed"
    assert {note["code"] for note in doc["notes"]} == {"CAD_SOURCE", "CAD_CACHE_WRITE_FAILED"}
    assert "/dev/null/cache" not in json.dumps(doc)


@pytest.mark.parametrize("changes", [
    {"normals": [[0., 0., 0.]] * 3},
    {"triangles": [[0, 2, 3]]},
    {"triangles": [[0., 1., 2.]]},
    {"face_ends": [0]},
    {"entity_ends": [1, 1]},
    {"cad_bounds_mm": [[0., 0., 0.], [np.inf, 2., 0.]]},
    {"positions_mm": np.array([[0, 0, 0]] * 3, dtype=object)},
    {"unexpected": [1]},
])
def test_rejects_invalid_arrays(changes):
    with pytest.raises(ViewerInputError, match="invalid mesh archive"):
        loader._decode(mesh_archive(**changes))


@pytest.mark.parametrize("changes", [
    {"unit": "m"}, {"source_unit": "ft"}, {"revision": True}, {"cache_hit": "disk"},
    {"source_sha256": "b" * 64}, {"bodies": []}, {"origin": "/private/tmp/source.step"},
    {"cache_warning": "write_failed"},
])
def test_rejects_inconsistent_catalog_manifest(changes, reference):
    with pytest.raises(ViewerInputError, match="invalid mesh archive"):
        loader._decode(mesh_archive(manifest_changes=changes), reference)


def test_cad_process_uses_the_selected_reader_and_drops_trial_token(monkeypatch):
    import subprocess
    from types import SimpleNamespace

    def read(argv, **options):
        assert argv == ["configured-python", "-B", "-m", "opensci_display_geometry_tool.cad_reader",
                        "--npz-stdout", "--catalog-stdin"]
        assert "OPENSCI_DISPLAY_TRIAL_TOKEN" not in options["env"]
        assert not options.get("shell") and options["input"] == SOURCE
        assert options["timeout"] > 0 and options["stderr"] == subprocess.DEVNULL
        return SimpleNamespace(returncode=0, stdout=b"reader response")

    monkeypatch.setenv("OPENSCI_CAD_PYTHON", "configured-python")
    monkeypatch.setenv("OPENSCI_DISPLAY_TRIAL_TOKEN", "test-only")
    monkeypatch.setattr(subprocess, "run", read)
    assert loader._worker("--catalog-stdin", payload=SOURCE) == b"reader response"


def test_missing_worker_and_malformed_archive(monkeypatch):
    monkeypatch.delenv("OPENSCI_CAD_PYTHON", raising=False)
    with pytest.raises(ViewerInputError, match="OPENSCI_CAD_PYTHON"):
        loader.cad_view_scene("missing.step")
    for data in (b"", b"PK\x03\x04", mesh_archive()[:-10]):
        with pytest.raises(ViewerInputError, match="invalid mesh archive"):
            loader._decode(data)


def test_cad_target_only_matches_supported_file_extensions(tmp_path):
    from os_optics.cli_view import TARGET_RUN, target_kind

    directory = tmp_path / "run.STEP"
    directory.mkdir()
    assert target_kind(str(directory)) == TARGET_RUN
    for name in ("part.STEP.bak", "step", ".igs", "part.stpx"):
        assert target_kind(str(tmp_path / name)) == TARGET_RUN
        with pytest.raises(loader.ViewerInputError, match="Expected a STEP"):
            loader.cad_view_scene(tmp_path / name)
