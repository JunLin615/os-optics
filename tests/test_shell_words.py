"""Printed commands with an argument that holds ``"`` (a JSON ``--op``): no portable text, the PowerShell text stops
parsing before it (``--%``), and a payload with no PowerShell text falls back to ``posix`` as a whole (os-optics #146).
The quoting rules ``test_token_handoff.py`` pins stay as they are."""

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


def test_command_line_powershell_stops_parsing_before_a_double_quote():
    assert command_line(EDIT, "powershell") == (
        "os-optics assembly plan edit 'C:/it''s a dir/p 4' --expect-base d --require-check --op --% "
        '"{\\"op\\": \\"set_supply\\", \\"item_id\\": \\"opt-1\\", \\"supply\\": \\"OPENSCI\\"}" '
        '--op "{\\"op\\": \\"set_mounting\\", \\"item_id\\": \\"opt-1\\", \\"mounting\\": \\"CHAIN\\"}"')
    assert command_line(EDIT, "posix") == (
        "os-optics assembly plan edit 'C:/it'\"'\"'s a dir/p 4' --expect-base d --require-check "
        f"--op '{SUPPLY}' --op '{CHAIN}'")
    for bad in ("100%", "a|b", "line\nbreak", "cr\r"):
        with pytest.raises(ValueError):
            command_line([*EDIT, bad], "powershell")
        command_line([*EDIT, bad], "posix")  # posix has a text
    assert command_line(["os-optics", "100%", "a|b"], "powershell") == "os-optics '100%' 'a|b'"  # before any '"'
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
             ["os-optics", "assembly", "plan", "derive", "C:/x.json", "--out", "o", '--customer-owned=a"b', "--mechanical",
              "C:/x%y/m.json"],
             ["os-optics", "assembly", "plan", "check", "C:/p"]]
    payload = cli_plan_recovery.next_payload(argvs)
    assert payload["next_shells"] == ["posix"] and payload["next_commands"] == {"posix": payload["next"]}
    assert len(payload["next"]) == len(payload["next_argv"]) == 3 and payload["next_argv"] == argvs
    assert all(text is not None for text in payload["next"])
    assert payload["next"][1] == command_line(argvs[1], "posix")
    assert "command 2" in payload["next_note"] and "'%'" in payload["next_note"] and "next_argv" in payload["next_note"]
    texts, shells, by_shell = printed_commands(argvs, ["powershell", "posix"])
    assert shells == ["posix"] and list(by_shell) == ["posix"] and texts == by_shell["posix"]
    # controls: with no '%' PowerShell has a text (after --%), and a payload without '"' is portable
    plain = [argvs[0], argvs[1][:-1] + ["C:/x/m.json"], argvs[2]]
    payload = cli_plan_recovery.next_payload(plain, "a note")
    assert payload["next_shells"] == ["powershell"] and list(payload["next_commands"]) == ["powershell", "posix"]
    assert payload["next"] == payload["next_commands"]["powershell"] and payload["next_note"] == "a note"
    assert all(len(texts) == 3 for texts in payload["next_commands"].values())
    portable = cli_plan_recovery.next_payload([argvs[0], argvs[2]])
    assert portable["next_shells"] == ["powershell", "posix"] and "next_note" not in portable
    assert portable["next_commands"]["powershell"] == portable["next_commands"]["posix"] == portable["next"]


@pytest.mark.parametrize("shell", ["posix", "powershell"])
def test_a_json_argument_reaches_a_program_unchanged(shell, tmp_path):
    shell_harness.require(shell)
    echo = tmp_path / "echo_argv.py"
    echo.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    sent = ["--op", SUPPLY, "--op", CHAIN, "C:/it's a dir/p 4"]
    text = command_line([Path(sys.executable).as_posix(), echo.as_posix(), *sent], shell)
    if shell == "powershell" and text.startswith("'"):
        text = "& " + text
    done = shell_harness.run_text(shell, text, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == sent
    missing = shell_harness.run_text(shell, "os-optics-no-such-program-here --op x", cwd=tmp_path)
    assert missing.returncode == 127, (missing.stdout, missing.stderr)
