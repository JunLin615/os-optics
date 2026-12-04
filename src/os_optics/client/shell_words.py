"""Command lines a person or an Agent can paste: an argument list quoted for the shells of this device.

``order quote`` names the command to run next (``next_command``) and the command to resume with after sign-in
(``details.handoff.resume_command``). Both come with the argument list itself (``next_argv`` / ``resume_argv``, for an
Agent that runs it without a shell), the shells the one text is quoted for (``next_shells`` / ``resume_shells``) and
the text for each shell of the device (``next_commands`` / ``resume_commands``, ``{shell: text}``).

The shells of a device (``device_shells``): ``posix`` (sh, bash, zsh) everywhere; on Windows also ``powershell``
(Windows PowerShell 5.1 and PowerShell 7, the default shells there), and ``posix`` there is Git Bash or MSYS, which many
Agents use. ``cmd.exe`` is not supported. Paths in a printed command are absolute and, on Windows, written with ``/``
(``command_path``; Windows and Python read ``C:/dir/file.json`` as ``C:\\dir\\file.json``), so no argument carries a
backslash that the two shells read differently.

``printed_command`` gives one text for every shell of the device when one exists (``quote_portable``): an argument
made only of ``[A-Za-z0-9_+=:./-]`` stays bare; one without a single quote (``'`` or one of the typographic ``‘ ’ ‚ ‛``,
which PowerShell also reads as a single quote) is written in single quotes; one without any of ``$ ` " \\ !`` and the
typographic double quotes ``“ ” „`` is written in double quotes, which keeps an apostrophe in a path. An argument that
is none of these (a ``'`` together with one of those characters) has no text both shells read the same: the command
is then the text for the device's first shell (``powershell`` on Windows), and ``*_commands`` hold one text per shell:

* ``posix``: an argument made only of ``[A-Za-z0-9_@%+=:,./-]`` stays bare; any other one, the empty one included, is
  written in single quotes, each ``'`` as ``'"'"'``.
* ``powershell``: an argument made only of ``[A-Za-z0-9_+=:./\\-]`` stays bare; any other one is written in single
  quotes, with each of the quote characters PowerShell reads as a single quote doubled. An argument that holds an ASCII
  ``"`` (a JSON ``--op``) reaches a native program differently in each PowerShell: Windows PowerShell 5.1, and
  PowerShell 7 with ``$PSNativeCommandArgumentPassing = 'Legacy'``, pass its quotes unescaped, while PowerShell 7.3 and
  later in its default ``'Windows'`` mode, or in ``'Standard'``, escape them itself. Its text therefore picks the
  argument by that variable: ``$(if ((Get-Variable PSNativeCommandArgumentPassing -ValueOnly -ErrorAction Ignore) -in
  'Standard', 'Windows') {RAW} else {LEGACY})``, where ``RAW`` is the argument in single quotes and ``LEGACY`` the
  single-quoted Windows command-line form (``subprocess.list2cmdline``) without the outer double quotes PowerShell adds
  itself to an argument with a space or tab; ``Get-Variable`` reads the variable where ``Set-StrictMode`` would refuse
  it unset. The other arguments keep their own text. This is verified in Windows PowerShell 5.1 and PowerShell 7 in
  ``'Windows'``, ``'Standard'`` and ``'Legacy'`` modes and under ``Set-StrictMode -Version Latest``, with a bare program
  and with ``& 'quoted path'`` (5.1 has no such variable, so it takes ``LEGACY``). Such an argument has no PowerShell text (``ValueError``) when it ends with a backslash
  (PowerShell 7 in ``'Legacy'`` doubles it), holds CR or LF (a printed command is one line), or has spaces or tabs only
  after an odd number of ``"`` (whether PowerShell then adds the outer double quotes itself depends on how it counts
  an escaped ``\"``, which is not verified); a program name that holds ``"`` has none either.

An argument that holds an ASCII ``"`` therefore never has a portable text (``quote_portable`` is None).

``printed_commands`` renders a list of commands (the plan commands' ``next``, ``next_argv``, ``next_shells`` and
``next_commands``, ``{shell: [text, ...]}``, one text per command): a shell for which some command has no text is left
out of all three results.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

POSIX = "posix"
POWERSHELL = "powershell"
SHELLS = (POSIX, POWERSHELL)
#: How the text names each shell.
SHELL_NAMES = {POSIX: "sh", POWERSHELL: "PowerShell"}
_POSIX_BARE = re.compile(r"[A-Za-z0-9_@%+=:,./-]+")
_POWERSHELL_BARE = re.compile(r"[A-Za-z0-9_+=:./\\-]+")
_PORTABLE_BARE = re.compile(r"[A-Za-z0-9_+=:./-]+")
#: The characters PowerShell reads as a single quote inside a single-quoted string (each is escaped by doubling it).
_POWERSHELL_QUOTES = re.compile("['‘’‚‛]")
#: The characters either shell reads specially inside a double-quoted string (``!``: history expansion of an
#: interactive bash), and the ones PowerShell reads as a double quote.
_DOUBLE_QUOTE_SPECIAL = re.compile('[$`"\\\\!“”„]')


def device_shells() -> tuple[str, ...]:
    """The shells a command printed on this device is for, the default first: ``(powershell, posix)`` on Windows, else
    ``(posix,)``."""

    return (POWERSHELL, POSIX) if os.name == "nt" else (POSIX,)


def device_shell() -> str:
    """The default shell of this device: ``powershell`` on Windows, else ``posix``."""

    return device_shells()[0]


def command_path(path: str | Path) -> str:
    """``path`` as a printed command names it: absolute, and with ``/`` on Windows."""

    absolute = Path(path).absolute()
    return absolute.as_posix() if os.name == "nt" else str(absolute)


def quote_posix(argument: str) -> str:
    """One argument as POSIX ``sh`` reads it back unchanged."""

    if _POSIX_BARE.fullmatch(argument):
        return argument
    return "'" + argument.replace("'", "'\"'\"'") + "'"


def quote_powershell(argument: str) -> str:
    """One argument as PowerShell reads it back unchanged."""

    if _POWERSHELL_BARE.fullmatch(argument):
        return argument
    return _powershell_literal(argument)


def quote_portable(argument: str) -> str | None:
    """One argument as both POSIX ``sh`` and PowerShell read it back unchanged, or None when no text does (module
    docstring)."""

    if '"' in argument:
        return None
    if _PORTABLE_BARE.fullmatch(argument):
        return argument
    if argument and not _POWERSHELL_QUOTES.search(argument):
        return "'" + argument + "'"
    if argument and not _DOUBLE_QUOTE_SPECIAL.search(argument):
        return '"' + argument + '"'
    return None


#: The native argument passing modes in which PowerShell escapes an argument's ``"`` itself (PowerShell 7.3 and later).
_ESCAPING_MODES = "'Standard', 'Windows'"
#: The value of ``$PSNativeCommandArgumentPassing``, or nothing where it is not set (Windows PowerShell 5.1), read so that
#: ``Set-StrictMode`` does not refuse an unset variable.
_PASSING_MODE = "(Get-Variable PSNativeCommandArgumentPassing -ValueOnly -ErrorAction Ignore)"


def _powershell_literal(text: str) -> str:
    """``text`` in PowerShell single quotes."""

    return "'" + _POWERSHELL_QUOTES.sub(lambda match: match.group(0) * 2, text) + "'"


def _powershell_double_quote_argument(argument: str) -> str:
    """The PowerShell text of an argument that holds ``"``: the one for the shell's argument passing mode (module
    docstring); ``ValueError`` when it has none."""

    if argument.endswith("\\") or "\r" in argument or "\n" in argument:
        raise ValueError("no PowerShell text: an argument that holds '\"' ends with a backslash or holds a line break")
    blanks = [argument[:index].count('"') % 2 for index, char in enumerate(argument) if char in " \t"]
    if blanks and 0 not in blanks:
        raise ValueError("no PowerShell text: every space of an argument that holds '\"' is after an odd number of '\"'")
    legacy = subprocess.list2cmdline([argument])
    if blanks and legacy.startswith('"') and legacy.endswith('"'):
        legacy = legacy[1:-1]
    return (f"$(if ({_PASSING_MODE} -in {_ESCAPING_MODES}) {{{_powershell_literal(argument)}}} "
            f"else {{{_powershell_literal(legacy)}}})")


def command_line(argv: Sequence[str], shell: str | None = None) -> str:
    """``argv`` as one command line of ``shell`` (default: ``device_shell()``). ``powershell``: an argument that holds
    ``"`` is written for the shell's argument passing mode (module docstring); ``ValueError`` when such an argument or
    the program name has no PowerShell text."""

    shell = shell or device_shell()
    if shell not in SHELLS:
        raise ValueError(f"shell is one of {', '.join(SHELLS)}")
    arguments = [str(argument) for argument in argv]
    if shell == POSIX:
        return " ".join(quote_posix(argument) for argument in arguments)
    if arguments and '"' in arguments[0]:
        raise ValueError("no PowerShell text: the program name holds '\"'")
    return " ".join(_powershell_double_quote_argument(argument) if '"' in argument else quote_powershell(argument)
                    for argument in arguments)


def printed_command(argv: Sequence[str], shells: Sequence[str] | None = None) -> tuple[str, list[str], dict[str, str]]:
    """``argv`` as the command to print for ``shells`` (default: ``device_shells()``, the default first): ``(text, the
    shells the text is for, {shell: text})`` -- one text for all of them when one exists (``quote_portable``), else the
    text of the first shell, and each shell's own text. A shell with no text for ``argv`` (``command_line`` raises
    ``ValueError``) is left out; ``ValueError`` when no shell is left."""

    shells = list(shells or device_shells())
    if not shells or any(shell not in SHELLS for shell in shells):
        raise ValueError(f"shells are some of {', '.join(SHELLS)}")
    arguments = [str(argument) for argument in argv]
    if len(shells) > 1:
        quoted = [quote_portable(argument) for argument in arguments]
        if all(word is not None for word in quoted):
            text = " ".join(word for word in quoted if word is not None)
            return text, shells, {shell: text for shell in shells}
    texts = {}
    for shell in shells:
        try:
            texts[shell] = command_line(arguments, shell)
        except ValueError:  # (no text of this shell: the others are printed)
            continue
    kept = [shell for shell in shells if shell in texts]
    if not kept:
        raise ValueError(f"no text of {', '.join(shells)} for this command")
    return texts[kept[0]], kept[:1], texts


def printed_commands(argvs: Sequence[Sequence[str]], shells: Sequence[str] | None = None
                     ) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """The commands ``argvs`` as printed for ``shells`` (default: ``device_shells()``, the default first): ``(texts, the
    shells the texts are for, {shell: [text, ...]})``. Each command takes its portable text when one exists, else each
    shell's own text; ``texts`` are the first kept shell's, and they are for every kept shell only when every command is
    portable. A shell for which some command has no text (``command_line`` raises ``ValueError``) is left out of all
    three; ``ValueError`` when no shell is left."""

    shells = list(shells or device_shells())
    if not shells or any(shell not in SHELLS for shell in shells):
        raise ValueError(f"shells are some of {', '.join(SHELLS)}")
    commands = [[str(argument) for argument in argv] for argv in argvs]
    texts: dict[str, list[str]] = {}
    for shell in shells:
        try:
            texts[shell] = [command_line(arguments, shell) for arguments in commands]
        except ValueError:
            continue
    kept = [shell for shell in shells if shell in texts]
    if not kept:
        raise ValueError(f"no text of {', '.join(shells)} for every command")
    portable = len(kept) > 1
    for index, arguments in enumerate(commands):
        quoted = [quote_portable(argument) for argument in arguments]
        if len(kept) > 1 and all(word is not None for word in quoted):
            text = " ".join(word for word in quoted if word is not None)
            for shell in kept:
                texts[shell][index] = text
        else:
            portable = False
    return list(texts[kept[0]]), (kept if portable else kept[:1]), {shell: texts[shell] for shell in kept}


def shells_text(shells: Sequence[str]) -> str:
    """The shells a printed command is for, as a person reads them (e.g. ``PowerShell and sh``)."""

    return " and ".join(SHELL_NAMES[shell] for shell in shells)


__all__ = ["POSIX", "POWERSHELL", "SHELLS", "SHELL_NAMES", "command_line", "command_path", "device_shell",
           "device_shells", "printed_command", "printed_commands", "quote_portable", "quote_posix", "quote_powershell",
           "shells_text"]
