"""Printed commands with an argument that holds ``"`` (a JSON ``--op``): no portable text, the PowerShell text picks the
argument by ``$PSNativeCommandArgumentPassing`` and runs in Windows PowerShell 5.1 and PowerShell 7, and a payload with
no PowerShell text falls back to ``posix`` as a whole (os-optics #146, #127). The quoting rules ``test_token_handoff.py``
pins stay as they are."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import shell_harness

from os_optics import cli_plan_recovery
from os_optics.client.shell_words import command_line, printed_command, printed_commands, quote_portable

SUPPLY = '{"op": "set_supply", "item_id": "opt-1", "supply": "OPENSCI"}'
CHAIN = '{"op": "set_mounting", "item_id": "opt-1", "mounting": "CHAIN"}'
EDIT = ["os-optics", "assembly", "plan", "edit", "C:/it's a dir/p 4", "--expect-base", "d", "--require-check", "--op", SUPPLY,
        "--op", CHAIN]


def test_quote_portable_has_no_text_for_a_double_quote():
    assert [quote_portable(a) for a in ('{"op": 1}', 'a"b', '"')] == [None, None, None]
    assert quote_portable("it's") == '"it\'s"' and quote_portable("a b") == "'a b'"  # unchanged rules
    text, shells, texts = printed_command(["os-optics", "x", 'a"b'], ["powershell", "posix"])
    assert shells == ["powershell"] and texts["posix"] == "os-optics x 'a\"b'" and text == texts["powershell"]


#: The form of an argument that holds '"' in a PowerShell text (shell_words module docstring).
PICKED = "$(if ((Get-Variable PSNativeCommandArgumentPassing -ValueOnly -ErrorAction Ignore) -in 'Standard', 'Windows') {"


def test_command_line_powershell_picks_a_double_quote_argument_by_the_passing_mode():
    text = command_line([*EDIT, "100%", "a|b"], "powershell")
    assert text.startswith("os-optics assembly plan edit 'C:/it''s a dir/p 4' --expect-base d --require-check --op " + PICKED)
    assert text.count(PICKED) == 2 and f"{{'{SUPPLY}'}} elseif (" in text and f"{{'{CHAIN}'}} elseif (" in text
    assert "--%" not in text and text.endswith(" '100%' 'a|b'")  # ('%' and '|' after a JSON argument have a text now)
    assert command_line(EDIT, "posix") == (
        "os-optics assembly plan edit 'C:/it'\"'\"'s a dir/p 4' --expect-base d --require-check "
        f"--op '{SUPPLY}' --op '{CHAIN}'")
    assert command_line(["os-optics", "--op", 'a"b'], "powershell").endswith("{'a\"b'} else {'a\\\"b'})")
    assert command_line(["os-optics", "--op", "it's \"x\""], "powershell").endswith(
        "{'it''s \"x\"'} elseif ($PSVersionTable.PSVersion.Major -ge 6) {'it''s \\\"x\\\"'} else {'it''s \"\"x\"\"'})")
    for bad in ('{"a": 1}\n', 'cr\r"', 'a b\nc\\'):
        with pytest.raises(ValueError):
            command_line([*EDIT, bad], "powershell")
        command_line([*EDIT, bad], "posix")  # posix has a text
    # a space only inside a JSON string, or a trailing backslash: a text for each edition (5.1 counts an escaped '"')
    for good in ('{"name":"a b"}', 'a "b\\', '"\\', 'C:\\my dir\\'):
        assert command_line(["os-optics", good], "powershell").startswith("os-optics " + PICKED)
        assert quote_portable(good) is None
    assert command_line(["os-optics", "a\\b\\"], "powershell") == "os-optics a\\b\\"  # no space: as before
    with pytest.raises(ValueError):
        command_line(['C:/a"b/x.exe', "y"], "powershell")
    # a command with no PowerShell text is printed for the shells that have one
    assert printed_command(["os-optics", "order", "quote", "--token-file", 'C:/tok"\n--json'], ["powershell", "posix"]) == (
        "os-optics order quote --token-file 'C:/tok\"\n--json'", ["posix"],
        {"posix": "os-optics order quote --token-file 'C:/tok\"\n--json'"})
    assert printed_command(["os-optics", "--token-file", 'C:/tok" --json'], ["powershell", "posix"])[1] == ["powershell"]
    texts, shells, by_shell = printed_commands([["os-optics", "show", "p"], EDIT], ["powershell", "posix"])
    assert shells == ["powershell"] and texts == by_shell["powershell"] and len(by_shell["posix"]) == 2
    assert by_shell["powershell"][0] == by_shell["posix"][0] == "os-optics show p"
    assert by_shell["powershell"][1] == command_line(EDIT, "powershell") and by_shell["posix"][1] == command_line(EDIT, "posix")
    texts, shells, by_shell = printed_commands([["os-optics", "show", "p q"]], ["powershell", "posix"])
    assert (texts, shells, by_shell) == (["os-optics show 'p q'"], ["powershell", "posix"],
                                         {"powershell": ["os-optics show 'p q'"], "posix": ["os-optics show 'p q'"]})


def test_a_payload_without_powershell_text_falls_back_to_posix(monkeypatch):
    monkeypatch.setattr(cli_plan_recovery, "device_shells", lambda: ("powershell", "posix"))
    argvs = [["os-optics", "assembly", "plan", "show", "C:/p"],
             ["os-optics", "assembly", "plan", "derive", "C:/x.json", "--out", "o", "--mechanical", "C:/x%y/m.json",
              '--customer-owned=a"b\rc'],
             ["os-optics", "assembly", "plan", "check", "C:/p"]]
    payload = cli_plan_recovery.next_payload(argvs)
    assert payload["next_shells"] == ["posix"] and payload["next_commands"] == {"posix": payload["next"]}
    assert len(payload["next"]) == len(payload["next_argv"]) == 3 and payload["next_argv"] == argvs
    assert all(text is not None for text in payload["next"])
    assert payload["next"][1] == command_line(argvs[1], "posix")
    assert "command 2" in payload["next_note"] and "next_argv" in payload["next_note"]
    texts, shells, by_shell = printed_commands(argvs, ["powershell", "posix"])
    assert shells == ["posix"] and list(by_shell) == ["posix"] and texts == by_shell["posix"]
    multi_line = [argvs[0], [*argvs[1][:-1], '--customer-owned=a"b\nc'], argvs[2]]
    assert cli_plan_recovery.next_payload(multi_line)["next_shells"] == ["posix"]
    # controls: without the line break PowerShell has a text ('%' included), and a payload without '"' is portable
    plain = [argvs[0], [*argvs[1][:-1], '--customer-owned=a"b'], argvs[2]]
    payload = cli_plan_recovery.next_payload(plain, "a note")
    assert payload["next_shells"] == ["powershell"] and list(payload["next_commands"]) == ["powershell", "posix"]
    assert payload["next"] == payload["next_commands"]["powershell"] and payload["next_note"] == "a note"
    assert all(len(texts) == 3 for texts in payload["next_commands"].values())
    portable = cli_plan_recovery.next_payload([argvs[0], argvs[2]])
    assert portable["next_shells"] == ["powershell", "posix"] and "next_note" not in portable
    assert portable["next_commands"]["powershell"] == portable["next_commands"]["posix"] == portable["next"]


#: Arguments that hold '"' (JSON and others) with backslashes, %, |, $, a backtick, an apostrophe, escaped quotes and
#: spaces only inside a JSON string (os-optics #194 review), and arguments with a space that end with backslashes.
HARD = ['{"op":"x"}', '{"path": "C:\\\\dir\\\\", "x": "a%PATH%b|c$HOME `d` it\'s"}', '{"q": "say \\"hi\\" \\\\"}',
        '{"a": "b c"}', 'a"b', '"',
        '{"name":"wide field"}', '{"t":"a\tb"}', '"q r"', 'a"b c', 'a\\"b c', 'x "y z" w\\', 'C:\\my dir\\', 'a b\\\\',
        '{"path":"C:\\\\my dir\\\\"}\\']
#: A person's own settings: strict mode (an unset variable is an error), and in PowerShell 7 the native argument passing
#: modes (its default on Windows is 'Windows').
STRICT = "Set-StrictMode -Version Latest\n"
PASSING = ["", STRICT, "$PSNativeCommandArgumentPassing = 'Legacy'\n", "$PSNativeCommandArgumentPassing = 'Standard'\n"]


@pytest.mark.parametrize("runner", shell_harness.RUNNERS)
def test_a_json_argument_reaches_a_program_unchanged(runner, tmp_path):
    shell_harness.require(runner)
    echo = tmp_path / "echo_argv.py"
    echo.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    sent = ["--op", SUPPLY, "--op", CHAIN, *HARD, "C:/it's a dir/p 4", "100%", "a|b"]
    text = command_line([Path(sys.executable).as_posix(), echo.as_posix(), *sent], shell_harness.printed_shell(runner))
    if runner in shell_harness.POWERSHELLS and text.startswith("'"):
        text = "& " + text
    settings = {shell_harness.PWSH: PASSING, shell_harness.POWERSHELL: ["", STRICT]}.get(runner, [""])
    for preference in settings:  # (a person's own settings)
        done = shell_harness.run_text(runner, preference + text, cwd=tmp_path)
        assert done.returncode == 0, (preference, done.stderr)
        assert json.loads(done.stdout) == sent, preference
    missing = shell_harness.run_text(runner, "os-optics-no-such-program-here --op x", cwd=tmp_path)
    assert missing.returncode == 127, (missing.stdout, missing.stderr)
