"""Run a printed command text in a real shell, as a person pastes it (executed-shell tests and evidence).

* ``posix``: Git Bash on Windows (``<Git root>/usr/bin/bash.exe --noprofile --norc -s``; the Git root is the first
  parent, at most four levels up, of ``git`` on ``PATH`` that holds ``usr/bin/bash.exe``; never ``System32\\bash.exe``),
  ``sh -s`` elsewhere. The text goes on stdin (UTF-8, ending in a newline), so no command-line layer re-reads it.
* ``powershell``: Windows PowerShell 5.1 (``powershell.exe``) on Windows, ``pwsh`` elsewhere when installed, with
  ``-NoProfile -NonInteractive -EncodedCommand`` (UTF-16LE base64) of the text followed, on its own line, by
  ``exit $(if ($null -eq $LASTEXITCODE) {127} else {$LASTEXITCODE})``: the program's own exit code, 127 when no program
  ran (a ``;`` after the text would be taken by a ``--%`` on that line).

The child environment (``child_env``) drops ``MSYS_NO_PATHCONV`` and ``MSYS2_ARG_CONV_EXCL`` (a person's Git Bash
converts paths), ``PYTHONPATH``, ``PYTHONHOME``, ``OPENSCI_TOKEN``, ``OPENSCI_TOKEN_FILE`` and
``OS_OPTICS_MECHANICAL_CATALOG`` unless the test sets them, and puts the running interpreter's directory and its scripts
directory first on ``PATH``.

A shell that is not found skips the test with the reason; it fails instead with ``OS_OPTICS_REQUIRE_SHELLS=1`` on
Windows (evidence runs) and, for ``posix``, on CI (``CI`` set).
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Mapping
from pathlib import Path

import pytest

POSIX = "posix"
POWERSHELL = "powershell"
SHELL_KINDS = (POSIX, POWERSHELL)
SHELL_TIMEOUT_S = 300
#: The line after the text that makes PowerShell exit with the program's code (127 when none ran).
POWERSHELL_EXIT = "exit $(if ($null -eq $LASTEXITCODE) {127} else {$LASTEXITCODE})"
DROPPED = ("MSYS_NO_PATHCONV", "MSYS2_ARG_CONV_EXCL", "PYTHONPATH", "PYTHONHOME", "OPENSCI_TOKEN", "OPENSCI_TOKEN_FILE",
           "OS_OPTICS_MECHANICAL_CATALOG")
GIT_ROOT_LEVELS = 4


def git_bash(git: str | os.PathLike[str] | None = None) -> Path | None:
    """Git Bash of the Git installation whose ``git`` is ``git`` (default: the one on ``PATH``), or None."""

    found = git if git is not None else shutil.which("git")
    if not found:
        return None
    start = Path(found).resolve().parent
    for directory in [start, *start.parents][:GIT_ROOT_LEVELS + 1]:
        bash = directory / "usr" / "bin" / "bash.exe"
        if bash.is_file():
            return bash
    return None


def shell_prefix(kind: str) -> list[str] | None:
    """The command prefix that runs a text on stdin (``posix``) or an encoded command (``powershell``), or None."""

    if kind == POSIX:
        if os.name == "nt":
            bash = git_bash()
            return [str(bash), "--noprofile", "--norc", "-s"] if bash else None
        sh = shutil.which("sh")
        return [sh, "-s"] if sh else None
    if kind == POWERSHELL:
        exe = shutil.which("powershell") if os.name == "nt" else shutil.which("pwsh")
        return [exe, "-NoProfile", "-NonInteractive", "-EncodedCommand"] if exe else None
    raise ValueError(f"shell kind is one of {', '.join(SHELL_KINDS)}")


def require_shell(kind: str) -> list[str]:
    """``shell_prefix(kind)``; a missing shell skips the test, or fails it (module docstring)."""

    prefix = shell_prefix(kind)
    if prefix is None:
        reason = f"no {kind} shell found" + (" (Git Bash: usr/bin/bash.exe under the Git root)" if kind == POSIX else "")
        if (os.name == "nt" and os.environ.get("OS_OPTICS_REQUIRE_SHELLS") == "1") or (
                kind == POSIX and os.environ.get("CI")):
            pytest.fail(reason)
        pytest.skip(reason)
    return prefix


def child_env(overrides: Mapping[str, str] | None = None, *, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment of the shell: ``base`` (default ``os.environ``) without ``DROPPED``, the interpreter's
    directories first on ``PATH``, then ``overrides`` (a test that sets one of ``DROPPED`` passes it here)."""

    env = {k: v for k, v in (base if base is not None else os.environ).items() if k not in DROPPED}
    first = [str(Path(sys.executable).parent), sysconfig.get_path("scripts")]
    env["PATH"] = os.pathsep.join([*dict.fromkeys(first), env.get("PATH", "")])
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(overrides or {})
    return env


def run_in_shell(kind: str, text: str, env: Mapping[str, str], *, cwd: str | os.PathLike[str] | None = None,
                 timeout: float = SHELL_TIMEOUT_S) -> subprocess.CompletedProcess:
    """Run ``text`` (one or more command lines, as printed) in ``kind``; the result's ``returncode`` is the program's
    own exit code in both shells, its output bytes (``decoded``)."""

    prefix = require_shell(kind)
    if kind == POSIX:
        return subprocess.run(prefix, input=(text.rstrip("\n") + "\n").encode("utf-8"), env=dict(env), cwd=cwd,
                              capture_output=True, timeout=timeout, check=False)
    encoded = base64.b64encode(f"{text}\n{POWERSHELL_EXIT}".encode("utf-16-le")).decode("ascii")
    return subprocess.run([*prefix, encoded], stdin=subprocess.DEVNULL, env=dict(env), cwd=cwd, capture_output=True,
                          timeout=timeout, check=False)


def decoded(done: subprocess.CompletedProcess) -> tuple[str, str]:
    """``(stdout, stderr)`` of ``run_in_shell`` as text (UTF-8, undecodable bytes replaced)."""

    def text(value: bytes | str | None) -> str:
        if value is None:
            return ""
        return value if isinstance(value, str) else value.decode("utf-8", errors="replace")

    return text(done.stdout), text(done.stderr)


__all__ = ["DROPPED", "POSIX", "POWERSHELL", "POWERSHELL_EXIT", "SHELL_KINDS", "child_env", "decoded", "git_bash",
           "require_shell", "run_in_shell", "shell_prefix"]
