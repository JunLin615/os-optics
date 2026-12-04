"""Run a printed command text in a real shell of this device, as a person who pastes it does (executed verbatim).

The runners (``RUNNERS``) and the printed text each one reads (``printed_shell``):

* ``posix``: Git Bash on Windows (``usr/bin/bash.exe`` under the Git root found from ``git``; never
  ``System32\\bash.exe``, which is WSL), ``sh`` elsewhere. The text goes to ``bash --noprofile --norc -s`` / ``sh -s`` on
  standard input (UTF-8, ending in a newline), so no Windows command-line layer re-parses it. Reads the ``posix`` text.
* ``powershell``: Windows PowerShell 5.1 (``powershell.exe``), Windows only. Reads the ``powershell`` text.
* ``pwsh``: PowerShell 7 (``pwsh.exe``), Windows only. Reads the ``powershell`` text too.

A PowerShell text goes in ``-EncodedCommand`` (UTF-16LE, base64), followed by an exit statement on its own line, which
exits 127 when the program was not found (``$LASTEXITCODE`` is then ``$null``).

The child environment drops ``MSYS_NO_PATHCONV`` and ``MSYS2_ARG_CONV_EXCL`` (a person's Git Bash converts paths),
``PYTHONPATH``, ``PYTHONHOME``, ``OPENSCI_TOKEN``, ``OPENSCI_TOKEN_FILE`` and ``OS_OPTICS_MECHANICAL_CATALOG`` unless the
caller sets them on purpose, and puts the running interpreter's directory (its console scripts) first on ``PATH``.

``require(runner)`` gives the runner's command or skips: with ``OS_OPTICS_REQUIRE_SHELLS=1`` a missing Git Bash, Windows
PowerShell or PowerShell 7 on Windows fails the test instead; on CI (``CI`` set) a missing posix shell fails; elsewhere
it skips with the reason. Both PowerShells are skipped on every other OS (no device there is offered PowerShell text).
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

POSIX = "posix"
POWERSHELL = "powershell"
PWSH = "pwsh"
#: The printed texts: one for ``posix``, one for ``powershell``.
SHELLS = (POSIX, POWERSHELL)
#: The shells that run a printed text: Git Bash / sh, Windows PowerShell 5.1 and PowerShell 7.
RUNNERS = (POSIX, POWERSHELL, PWSH)
POWERSHELLS = (POWERSHELL, PWSH)
#: How a skip or failure names each runner.
RUNNER_NAMES = {POSIX: "posix", POWERSHELL: "Windows PowerShell", PWSH: "PowerShell 7 (pwsh)"}
#: Removed from the child environment unless the caller's ``env`` sets them.
SCRUBBED = ("MSYS_NO_PATHCONV", "MSYS2_ARG_CONV_EXCL", "PYTHONPATH", "PYTHONHOME", "OPENSCI_TOKEN", "OPENSCI_TOKEN_FILE",
            "OS_OPTICS_MECHANICAL_CATALOG")
#: The exit statement after a PowerShell text, on its own line.
POWERSHELL_EXIT = "exit $(if ($null -eq $LASTEXITCODE) {127} else {$LASTEXITCODE})"
GIT_ROOT_LEVELS = 4


def git_bash(git: str | os.PathLike[str] | None = None) -> Path | None:
    """Git Bash: from ``git`` (default ``shutil.which("git")``) up at most four parent directories to the first one that
    holds ``usr/bin/bash.exe`` (``Git\\cmd\\git.exe``, ``Git\\mingw64\\bin\\git.exe``, ``Git\\bin\\git.exe``)."""

    found = git if git is not None else shutil.which("git")
    if not found:
        return None
    directory = Path(found).parent
    for _ in range(GIT_ROOT_LEVELS):
        candidate = directory / "usr" / "bin" / "bash.exe"
        if candidate.is_file():
            return candidate
        if directory.parent == directory:
            break
        directory = directory.parent
    return None


def printed_shell(runner: str) -> str:
    """The printed text ``runner`` reads: ``powershell`` for both PowerShells, ``posix`` for ``posix``."""

    if runner not in RUNNERS:
        raise ValueError(f"runner is one of {', '.join(RUNNERS)}")
    return POWERSHELL if runner in POWERSHELLS else POSIX


def shell_command(shell: str) -> list[str] | None:
    """The command that reads a text in the runner ``shell`` (None when it is not on this device)."""

    if shell == POSIX:
        if os.name == "nt":
            bash = git_bash()
            return None if bash is None else [str(bash), "--noprofile", "--norc", "-s"]
        sh = shutil.which("sh")
        return None if sh is None else [sh, "-s"]
    if shell in POWERSHELLS:
        if os.name != "nt":
            return None
        exe = shutil.which(shell + ".exe") or shutil.which(shell)
        return None if exe is None else [exe, "-NoProfile", "-NonInteractive"]
    raise ValueError(f"shell is one of {', '.join(RUNNERS)}")


def require(shell: str) -> list[str]:
    """``shell_command(shell)``, or skip (fail under ``OS_OPTICS_REQUIRE_SHELLS=1`` and, for posix, on CI)."""

    if shell in POWERSHELLS and os.name != "nt":
        pytest.skip("PowerShell text is printed on Windows only")
    command = shell_command(shell)
    if command is not None:
        return command
    name = "Git Bash" if shell == POSIX and os.name == "nt" else RUNNER_NAMES[shell]
    reason = f"no {name} shell on this device"
    if os.environ.get("OS_OPTICS_REQUIRE_SHELLS") == "1" or (shell == POSIX and os.environ.get("CI")):
        pytest.fail(reason + " (shell runs are required here)")
    pytest.skip(reason)


def child_env(env: Mapping[str, str] | None = None, *, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment of a shell run: ``base`` (default this process's) without ``SCRUBBED`` (unless ``env`` sets
    them), with ``env`` on top and the interpreter's directory first on PATH."""

    extra = dict(env or {})
    out = {k: v for k, v in (os.environ if base is None else base).items() if k not in SCRUBBED}
    out.update(extra)
    scripts = str(Path(sys.executable).parent)
    out["PATH"] = scripts + os.pathsep + out.get("PATH", "")
    out.setdefault("PYTHONIOENCODING", "utf-8")
    return out


def run_text(shell: str, text: str, *, cwd: str | os.PathLike[str], env: Mapping[str, str] | None = None,
             timeout: float = 1800) -> subprocess.CompletedProcess:
    """Run ``text`` (one or more command lines) in the runner ``shell`` with ``cwd``; the completed process (stdout and
    stderr as UTF-8 text)."""

    command = require(shell)
    if shell == POSIX:
        done = subprocess.run(command, input=(text.rstrip("\n") + "\n").encode("utf-8"), cwd=cwd, env=child_env(env),
                              capture_output=True, timeout=timeout, check=False)
    else:
        script = text.rstrip("\n") + "\n" + POWERSHELL_EXIT
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        done = subprocess.run([*command, "-EncodedCommand", encoded], cwd=cwd, env=child_env(env), capture_output=True,
                              timeout=timeout, check=False)
    return subprocess.CompletedProcess(done.args, *_decoded(done))


def _decoded(done: subprocess.CompletedProcess) -> tuple[int, str, str]:
    return done.returncode, done.stdout.decode("utf-8", "replace"), done.stderr.decode("utf-8", "replace")


__all__ = ["POSIX", "POWERSHELL", "POWERSHELLS", "POWERSHELL_EXIT", "PWSH", "RUNNERS", "RUNNER_NAMES", "SCRUBBED", "SHELLS",
           "child_env", "git_bash", "printed_shell", "require", "run_text", "shell_command"]
