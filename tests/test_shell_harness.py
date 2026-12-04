"""The executed-shell harness (``shell_harness``) finds Git Bash from each Git layout and never takes WSL's bash, and each
PowerShell runner is the edition it names."""

from __future__ import annotations

import json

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


#: Prints the edition, the version and the native argument passing mode as JSON; no native program runs, so the text
#: sets the exit code itself (the harness exits 127 when ``$LASTEXITCODE`` is ``$null``).
EDITION = ("$info = @{edition = [string]$PSVersionTable.PSEdition; major = $PSVersionTable.PSVersion.Major; "
           "minor = $PSVersionTable.PSVersion.Minor; passing = [string]$PSNativeCommandArgumentPassing}\n"
           "Write-Output (ConvertTo-Json -Compress $info)\n"
           "$global:LASTEXITCODE = 0")


@pytest.mark.parametrize("runner", shell_harness.POWERSHELLS)
def test_each_powershell_runner_is_the_edition_it_names(runner, tmp_path):
    shell_harness.require(runner)
    done = shell_harness.run_text(runner, EDITION, cwd=tmp_path)
    assert done.returncode == 0, (done.stdout, done.stderr)
    info = json.loads(done.stdout.strip().splitlines()[-1])
    if runner == shell_harness.POWERSHELL:
        assert (info["edition"], info["major"]) == ("Desktop", 5), info
    else:
        assert info["edition"] == "Core" and (info["major"], info["minor"]) >= (7, 3), info
        assert info["passing"] in ("Windows", "Standard"), info


def test_each_runner_reads_its_printed_text():
    assert [shell_harness.printed_shell(r) for r in shell_harness.RUNNERS] == ["posix", "powershell", "powershell"]
    with pytest.raises(ValueError):
        shell_harness.printed_shell("cmd")
