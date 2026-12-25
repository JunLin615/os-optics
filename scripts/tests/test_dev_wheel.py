"""Tests of scripts/dev_wheel.py up to the build itself: which sources it takes, what it changes in them, and which wheel
it refuses. Run with ``python -m pytest scripts/tests`` (no Engine installation, build tool or network needed)."""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dev_wheel  # noqa: E402

VERSION_TEXT = '__version__ = "1.2.3"\nENGINE_VERSION = __version__\nSCHEMA_VERSION = "9.0.0"\n'


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def clone(tmp_path, monkeypatch):
    """A small repository with one commit, as the clone dev_wheel works in."""
    root = tmp_path / "clone"
    package = root / "src" / "os_optics"
    package.mkdir(parents=True)
    for path, text in ((package / "_version.py", VERSION_TEXT), (package / "a.py", "A = 1\n"), (package / "b.py", "B = 1\n"),
                       (root / ".gitignore", "*.log\n")):
        path.write_text(text, encoding="utf-8", newline="\n")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "user.name", "test")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "one")
    monkeypatch.setattr(dev_wheel, "ROOT", root)
    return root


def _package(folder: Path) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in (folder / "src" / "os_optics").iterdir()}


def test_a_commit_is_staged_with_only_its_version_changed(clone, tmp_path):
    committed = _package(clone)
    (clone / "src" / "os_optics" / "a.py").write_text("A = 2\n", encoding="utf-8")
    source = dev_wheel.commit_source("main")
    stated, version = dev_wheel.stage(source, tmp_path / "stage", None)
    assert (stated, version) == ("1.2.3", dev_wheel.dev_version("1.2.3", source))
    assert "local_edits" not in source and source["commit"] == _git(clone, "rev-parse", "HEAD")
    assert _package(tmp_path / "stage") == {**committed, "_version.py": VERSION_TEXT.replace("1.2.3", version)}
    assert dev_wheel.stage(source, tmp_path / "named", "2.0.0rc1") == ("1.2.3", "2.0.0rc1")
    assert _package(clone)["_version.py"] == VERSION_TEXT


def test_the_working_tree_is_built_as_it_is_and_says_so(clone, tmp_path):
    package = clone / "src" / "os_optics"
    (package / "a.py").write_text("A = 2\n", encoding="utf-8")
    (package / "b.py").unlink()
    (package / "new.py").write_text("NEW = 1\n", encoding="utf-8")
    (package / "ignored.log").write_text("x", encoding="utf-8")
    before = _git(clone, "status", "--porcelain"), _git(clone, "count-objects")
    source, env = dev_wheel.working_tree_source(tmp_path / "objects")
    _, version = dev_wheel.stage(source, tmp_path / "stage", None, env)
    assert source["local_edits"] == [f"src/os_optics/{name}.py" for name in ("a", "b", "new")]
    assert version.endswith(f".d{source['tree'][:7]}") and source["commit"][:7] in version
    staged = _package(tmp_path / "stage")
    assert (staged["a.py"], staged["new.py"]) == ("A = 2\n", "NEW = 1\n")
    assert staged.keys() == {"_version.py", "a.py", "new.py"}
    assert (_git(clone, "status", "--porcelain"), _git(clone, "count-objects")) == before


def test_an_edit_of_the_same_size_right_after_a_commit_is_built(clone, tmp_path):
    """The file keeps its size and, to the second, its time: Git sees such an edit by the time of the index alone."""
    edited, index, moment = clone / "src" / "os_optics" / "a.py", clone / ".git" / "index", (1_700_000_000, 1_700_000_000)
    _git(clone, "config", "core.trustctime", "false")  # a test cannot set that time
    os.utime(edited, moment)
    _git(clone, "update-index", "--refresh")
    os.utime(index, moment)
    (tmp_path / "clean").mkdir()
    clean, _ = dev_wheel.working_tree_source(tmp_path / "clean" / "objects")
    assert clean == {**dev_wheel.commit_source("HEAD"), "from": "checkout"}

    edited.write_text("A = 2\n", encoding="utf-8")
    os.utime(edited, moment)
    before = index.read_bytes(), index.stat().st_mtime_ns
    source, env = dev_wheel.working_tree_source(tmp_path / "objects")
    dev_wheel.stage(source, tmp_path / "stage", None, env)
    assert source.get("local_edits") == ["src/os_optics/a.py"] and source["tree"] != clean["tree"]
    assert _package(tmp_path / "stage")["a.py"] == "A = 2\n"
    assert (index.read_bytes(), index.stat().st_mtime_ns) == before


def test_local_edits_and_unknown_commits_are_refused(clone):
    assert dev_wheel.checkout_source()["commit"] == _git(clone, "rev-parse", "HEAD")
    with pytest.raises(dev_wheel.BuildError, match="is no commit"):
        dev_wheel.commit_source("0" * 40)
    (clone / "src" / "os_optics" / "new.py").write_text("NEW = 1\n", encoding="utf-8")
    with pytest.raises(dev_wheel.BuildError, match="--working-tree"):
        dev_wheel.checkout_source()


def test_a_failed_run_leaves_no_record_of_an_earlier_one(clone, tmp_path, monkeypatch, capsys):
    def fail(*_):
        raise dev_wheel.BuildError("the wheel build failed")
    monkeypatch.setattr(dev_wheel, "build_wheel", fail)
    record, other = tmp_path / dev_wheel.RECORD, tmp_path / "other.build.json"
    for arguments in ([], ["--revision", "0" * 40], ["--version", "not a version"]):
        record.write_text("{}", encoding="utf-8")
        other.write_text("{}", encoding="utf-8")
        assert dev_wheel.main(["--out", str(tmp_path), *arguments]) == 1
        assert not record.exists() and other.exists()
        assert capsys.readouterr().out == ""


def test_an_all_digit_commit_gives_the_version_a_wheel_can_carry():
    assert dev_wheel.dev_version("1.2.3", {"commit": "0123456" + "a" * 33}) == "1.2.3+git.123456"


@pytest.mark.parametrize(("built_version", "extra", "problem"), [
    ("1.2.3", {}, None),
    ("1.2.4", {}, "pass --version 1.2.4"),
    ("1.2.3", {"os_optics/a.py": "A = 3\n"}, "differs from its sources"),
    ("1.2.3", {"os_optics/added.py": ""}, "differs from its sources"),
])
def test_a_wheel_that_is_not_its_sources_is_refused(clone, tmp_path, built_version, extra, problem):
    files = {f"os_optics/{name}": text for name, text in _package(clone).items()}
    files |= {"os_optics-1.dist-info/METADATA": f"Name: os-optics\nVersion: {built_version}\n",
              "os_optics-1.dist-info/WHEEL": "Wheel-Version: 1.0\nGenerator: backend 1\n", **extra}
    wheel = tmp_path / f"os_optics-{built_version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    if problem is None:
        assert dev_wheel.check_wheel(wheel, clone, "1.2.3") == "backend 1"
    else:
        with pytest.raises(dev_wheel.BuildError, match=problem):
            dev_wheel.check_wheel(wheel, clone, "1.2.3")
