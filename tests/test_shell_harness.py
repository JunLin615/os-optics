"""The executed-shell harness (``shell_harness``) finds Git Bash from each Git layout and never takes WSL's bash."""

from __future__ import annotations

import pytest
import shell_harness


@pytest.mark.parametrize("git", ["cmd/git.exe", "mingw64/bin/git.exe", "bin/git.exe"])
def test_git_bash_is_found_from_each_git_layout(tmp_path, git):
    root = tmp_path / "Git"
    for relative in ("cmd/git.exe", "mingw64/bin/git.exe", "bin/git.exe", "usr/bin/bash.exe"):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    assert shell_harness.git_bash(root / git) == root / "usr" / "bin" / "bash.exe"


def test_a_git_without_git_bash_finds_none(tmp_path):
    system32 = tmp_path / "Windows" / "System32"
    system32.mkdir(parents=True)
    (system32 / "bash.exe").write_bytes(b"")  # WSL's bash: never taken
    (system32 / "git.exe").write_bytes(b"")
    assert shell_harness.git_bash(system32 / "git.exe") is None


def test_the_child_environment_drops_the_path_conversion_switches(monkeypatch):
    monkeypatch.setenv("MSYS_NO_PATHCONV", "1")
    monkeypatch.setenv("MSYS2_ARG_CONV_EXCL", "*")
    monkeypatch.setenv("OPENSCI_TOKEN", "x")
    env = shell_harness.child_env({"OPENSCI_TOKEN_FILE": "kept on purpose"})
    assert not {"MSYS_NO_PATHCONV", "MSYS2_ARG_CONV_EXCL", "OPENSCI_TOKEN"} & set(env)
    assert env["OPENSCI_TOKEN_FILE"] == "kept on purpose"
