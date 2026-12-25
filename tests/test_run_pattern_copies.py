"""A run never replaces a modulator pattern file the person put in its run directory (os-optics#367).

A run copies the ``FILE`` patterns of its Project beside its ``project.json`` and lists them in the manifest, also a file it
found there with the bytes it reads (the Project's own directory). The pattern files a run made are recorded beside the
manifest (``.manifest.json.copies``): a later run whose pattern of that name has other content replaces a recorded copy, also
one the manifest no longer lists, and refuses any other file -- the person's own, a copy the person changed, a copy in a
directory written before the record existed -- before anything is written.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from os_optics.local import run_optical_project, verify_run_artifacts
from os_optics.local.artifacts import PATTERN_COPIES_FILE, RunDirectoryOccupiedError
from test_modulator_run import DMD, MODULATOR_CATALOG, catalog_device, file_pattern, npy, scene

ON = npy(np.ones((1080, 1920), dtype=np.uint8))
OFF = npy(np.zeros((1080, 1920), dtype=np.uint8))


def _project(name: str, data: bytes) -> dict:
    return scene(catalog_device(DMD, file_pattern("BINARY", name, data)))


def _show(out, name: str, data: bytes):
    """Run the DMD showing ``data`` as the pattern file ``name`` (held in memory) into ``out``."""
    return run_optical_project(_project(name, data), catalog=MODULATOR_CATALOG.read_bytes(), output_dir=out, pattern_files={name: data})


def _listed(out) -> list[str]:
    return [entry["name"] for entry in json.loads((out / "manifest.json").read_bytes())["files"]]


def test_a_pattern_file_of_the_persons_own_in_the_projects_directory_is_never_replaced(tmp_path):
    """The issue's case: a Project run in its own directory lists the person's pattern file there; a run of another Project
    whose pattern of that name has other content is refused, the file intact and the earlier run still verifying."""
    own, other = tmp_path / "w", tmp_path / "other"
    own.mkdir()
    other.mkdir()
    (own / "on.npy").write_bytes(ON)
    (own / "project.json").write_text(json.dumps(_project("on.npy", ON)), encoding="utf-8")
    run_optical_project(own / "project.json", catalog=MODULATOR_CATALOG.read_bytes(), output_dir=own)
    assert "on.npy" in _listed(own) and (own / "on.npy").read_bytes() == ON
    assert not (own / PATTERN_COPIES_FILE).exists()  # (a file the run found is no copy it made)
    (other / "project.json").write_text(json.dumps(_project("on.npy", OFF)), encoding="utf-8")
    (other / "on.npy").write_bytes(OFF)
    before = sorted(path.name for path in own.iterdir())
    with pytest.raises(RunDirectoryOccupiedError, match="on.npy"):
        run_optical_project(other / "project.json", catalog=MODULATOR_CATALOG.read_bytes(), output_dir=own)
    assert (own / "on.npy").read_bytes() == ON and verify_run_artifacts(own) == ()
    assert sorted(path.name for path in own.iterdir()) == before
    # (the same pattern again stays the person's: still refused afterwards)
    _show(own, "on.npy", ON)
    with pytest.raises(RunDirectoryOccupiedError):
        _show(own, "on.npy", OFF)
    assert (own / "on.npy").read_bytes() == ON


def test_a_copy_a_run_made_is_replaced_by_a_later_run_whether_listed_or_not(tmp_path):
    """A copy a run made is the Engine's: a later run replaces it with other content, also once a run between them no longer
    lists it (that run keeps it, unlisted)."""
    out = tmp_path / "out"
    _show(out, "p.npy", ON)
    _show(out, "p.npy", OFF)  # (listed copy, other content)
    assert (out / "p.npy").read_bytes() == OFF and verify_run_artifacts(out) == ()
    _show(out, "q.npy", ON)
    assert "q.npy" in _listed(out) and "p.npy" not in _listed(out) and (out / "p.npy").read_bytes() == OFF
    _show(out, "p.npy", ON)  # (a copy no run lists any longer)
    assert (out / "p.npy").read_bytes() == ON and "p.npy" in _listed(out) and verify_run_artifacts(out) == ()


def test_a_copy_the_person_changed_and_a_directory_without_the_record_are_read_on_the_safe_side(tmp_path):
    """A copy whose bytes changed since a run made it, and a copy in a directory written before the record existed, are the
    person's own: a later run with other content is refused and the file stays; renamed away, the run completes."""
    out = tmp_path / "out"
    _show(out, "p.npy", ON)
    edited = npy(np.eye(1080, 1920, dtype=np.uint8))
    (out / "p.npy").write_bytes(edited)
    with pytest.raises(RunDirectoryOccupiedError):
        _show(out, "p.npy", OFF)
    assert (out / "p.npy").read_bytes() == edited
    (out / "p.npy").write_bytes(ON)
    (out / PATTERN_COPIES_FILE).unlink()  # (as written before the record existed)
    with pytest.raises(RunDirectoryOccupiedError):
        _show(out, "p.npy", OFF)
    assert (out / "p.npy").read_bytes() == ON and verify_run_artifacts(out) == ()
    (out / "p.npy").rename(out / "kept.npy")
    _show(out, "p.npy", OFF)
    assert (out / "p.npy").read_bytes() == OFF and (out / "kept.npy").read_bytes() == ON
    _show(out, "p.npy", ON)  # (made by the run that found no file there: its copy)
    assert (out / "p.npy").read_bytes() == ON


def test_a_record_that_is_no_record_lists_no_copy(tmp_path):
    out = tmp_path / "out"
    _show(out, "p.npy", ON)
    (out / PATTERN_COPIES_FILE).write_text(json.dumps({"schema": "something else", "files": []}), encoding="utf-8")
    with pytest.raises(RunDirectoryOccupiedError):
        _show(out, "p.npy", OFF)
    assert (out / "p.npy").read_bytes() == ON


def test_a_copy_a_failed_commit_moved_into_place_is_recorded(tmp_path, monkeypatch):
    """The copies a commit makes are recorded before any file is moved: a commit that fails after moving the pattern file
    (here at the last step before the manifest) leaves it recorded, so the next run replaces it."""
    from os_optics.local import artifacts

    out = tmp_path / "out"

    def fail(*_: object) -> None:
        raise OSError("held open elsewhere")

    with monkeypatch.context() as patch:
        patch.setattr(artifacts, "_record_leftover", fail)
        with pytest.raises(OSError):
            _show(out, "p.npy", ON)
    assert (out / "p.npy").read_bytes() == ON and not (out / "manifest.json").exists()
    _show(out, "p.npy", OFF)
    assert (out / "p.npy").read_bytes() == OFF and verify_run_artifacts(out) == ()
