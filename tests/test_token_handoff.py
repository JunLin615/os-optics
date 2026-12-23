"""The draft-through-sign-in handoff (#605 check 4, #576 token handoff): a token-needing command without a token sends
nothing, names the Account registration / sign-in pages (``?next=%2Ftokens``), the token file and the command to resume
with; after sign-in the same command sends the same request (the same idempotency key), so it never quotes twice."""

from __future__ import annotations

import argparse
import json
import os
import sys
import sysconfig
from pathlib import Path

import pytest

from commerce_stub import StubServer, credential_for
from os_optics.cli import main
from os_optics.client import OpenSciConfigurationError, canonical_json_bytes, idempotency_key_for, resolve_token
from os_optics.client.bom_review import purchase_bom_body
from os_optics.client.credentials import account_handoff, handoff_text
from os_optics.cli_commerce import NEXT_PRESERVED, RESUME_EXCLUDED, RESUME_PRESERVED
from os_optics.client import shell_words
from os_optics.client.shell_words import (command_line, command_path, device_shells, printed_command, quote_portable,
                                          quote_posix, quote_powershell, shells_text)
from os_optics.deployment import default_account_origin
from test_commerce_cli import token_file
from shell_harness import POWERSHELL, POWERSHELLS, RUNNERS, child_env, printed_shell, require, run_text
from test_bom_quote_cli import CHOSEN_LABEL, DEFAULT_LABEL, SECRETS, labelled_state, token_labels
from test_commerce_client import AGENT, new_state

BOM = {"schema": "opensci.commercial.part_list_submission", "schema_version": "2",
       "lines": [{"opensci_sku": "OS-OPT-TEST", "quantity": 1}, {"opensci_sku": "OS-MECH-KM-1", "quantity": 1}]}


@pytest.fixture()
def stub():
    with StubServer(new_state()) as server:
        yield server


@pytest.fixture()
def env(stub, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    for name in ("OPENSCI_TOKEN", "OPENSCI_TOKEN_FILE", "OPENSCI_ACCOUNT_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("OPENSCI_API_URL", stub.url)
    return home


def test_order_quote_without_a_token_hands_off_and_resumes_with_the_same_request(env, stub, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("OPENSCI_ACCOUNT_URL", "http://127.0.0.1:18960/account/")
    bom = tmp_path / "bom.json"
    bom.write_text(json.dumps(BOM), encoding="utf-8")
    code = main(["order", "quote", str(bom)])
    argv = ["os-optics", "order", "quote", command_path(bom), "--schema-version", "2"]
    resume, shells, texts = printed_command(argv)
    captured = capsys.readouterr()
    error = json.loads(captured.out)["error"]
    assert code == 77 and error["code"] == "TOKEN_MISSING" and error["recovery"] == "PROVIDE_TOKEN"
    assert stub.state.requests == []  # nothing was sent
    handoff = error["details"]["handoff"]
    assert handoff == {"register_url": "http://127.0.0.1:18960/account/register?next=%2Ftokens",
                       "login_url": "http://127.0.0.1:18960/account/login?next=%2Ftokens",
                       "token_file": str(env / ".opensci" / "token"), "resume_command": resume,
                       "resume_argv": argv, "resume_shells": shells, "resume_commands": texts}
    assert shells == list(device_shells())  # (a plain path: one text serves every shell of this device)
    text = captured.err.splitlines()
    assert text[0] == f"No OpenSci Account token on this device. Nothing was sent; your BOM stays in {bom}."
    assert text[1].startswith("1. Register:  http://127.0.0.1:18960/account/register?next=%2Ftokens   (or sign in: ")
    assert text[2].startswith("2. Create an Agent token there and save it to ") and "OPENSCI_TOKEN_FILE" in text[2]
    assert text[3] == f"3. Resume with the same command (quoted for {shells_text(shells)}):  {resume}"
    assert "never creates a second quote" in text[4]
    # after sign-in: the token is saved where the handoff said; the same command sends the same request
    (env / ".opensci").mkdir()
    token_file(env / ".opensci" / "token", AGENT)
    assert main(["order", "quote", str(bom)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert main(["order", "quote", str(bom)]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["replayed"] is True and second["resolution_id"] == first["resolution_id"]
    keys = {r["headers"]["Idempotency-Key"] for r in stub.state.requests if r["method"] == "POST"}
    assert keys == {idempotency_key_for("part-list-submit", canonical_json_bytes(purchase_bom_body(BOM)))}


def test_the_account_url_comes_from_the_environment_else_the_deployment_file(env, tmp_path):
    default = default_account_origin()
    assert default.startswith("https://") and "/register" not in default
    handoff = account_handoff({}, home=tmp_path)
    assert handoff["register_url"] == default.rstrip("/") + "/register?next=%2Ftokens"
    assert handoff["login_url"] == default.rstrip("/") + "/login?next=%2Ftokens"
    assert handoff["token_file"] == str(tmp_path / ".opensci" / "token") and handoff["resume_command"] is None
    custom = account_handoff({"OPENSCI_ACCOUNT_URL": "https://account.example.test/"})
    assert custom["login_url"] == "https://account.example.test/login?next=%2Ftokens"
    with pytest.raises(OpenSciConfigurationError) as missing:
        resolve_token(None, environ={"OPENSCI_ACCOUNT_URL": "http://localhost:9/account"}, home=tmp_path)
    assert missing.value.details["handoff"]["register_url"] == "http://localhost:9/account/register?next=%2Ftokens"
    assert "the command you ran" in handoff_text(missing.value.details["handoff"])


def test_any_token_needing_command_prints_the_handoff(env, capsys):
    assert main(["account", "status"]) == 77
    captured = capsys.readouterr()
    error = json.loads(captured.out)["error"]
    assert error["code"] == "TOKEN_MISSING" and set(error["details"]["handoff"]) == {
        "register_url", "login_url", "token_file", "resume_command", "resume_argv", "resume_shells", "resume_commands"}
    assert error["details"]["handoff"]["resume_argv"] is None
    assert captured.err.startswith("No OpenSci Account token on this device. Nothing was sent.")
    assert "3. Resume with the same command:  the command you ran" in captured.err


# ---- the command to resume with (DESIGN_R R3) ---------------------------------------------------------------------------

SPECIAL = ["a b", "it's", "$HOME", "`date`", "a;b", "a&b", "\u2018quoted\u2019", "", "d\u00e9j\u00e0 vu/bom.json"]


def test_quote_posix():
    assert [quote_posix(a) for a in SPECIAL] == [
        "'a b'", "'it'\"'\"'s'", "'$HOME'", "'`date`'", "'a;b'", "'a&b'", "'\u2018quoted\u2019'", "''",
        "'d\u00e9j\u00e0 vu/bom.json'"]
    assert quote_posix("/tmp/run-1/bom_v2.json") == "/tmp/run-1/bom_v2.json"
    assert quote_posix("--schema-version") == "--schema-version"
    assert command_line(["os-optics", "order", "quote", "/x y/b.json"], "posix") == "os-optics order quote '/x y/b.json'"


def test_quote_powershell():
    assert [quote_powershell(a) for a in SPECIAL] == [
        "'a b'", "'it''s'", "'$HOME'", "'`date`'", "'a;b'", "'a&b'", "'\u2018\u2018quoted\u2019\u2019'", "''",
        "'d\u00e9j\u00e0 vu/bom.json'"]
    assert quote_powershell("C:\\Users\\a\\bom.json") == "C:\\Users\\a\\bom.json"
    assert quote_powershell("C:\\dir with spaces\\bom.json") == "'C:\\dir with spaces\\bom.json'"
    assert quote_powershell("@args") == "'@args'" and quote_powershell("a,b") == "'a,b'"
    with pytest.raises(ValueError):
        command_line(["x"], "cmd")


def test_quote_portable():
    """One text both shells read the same: bare, single quotes, else double quotes (an apostrophe); else none."""

    assert quote_portable("C:/Users/a/bom.json") == "C:/Users/a/bom.json"
    assert quote_portable("--schema-version") == "--schema-version"
    assert quote_portable("C:/dir with spaces/bom.json") == "'C:/dir with spaces/bom.json'"
    assert quote_portable("C:\\dir\\bom.json") == "'C:\\dir\\bom.json'"  # (a backslash: single quotes in both)
    assert quote_portable("C:/it's here/bom.json") == '"C:/it\'s here/bom.json"'
    assert quote_portable("@args") == "'@args'" and quote_portable("a,b") == "'a,b'"
    for argument in ("it's $HOME", "it's `date`", 'it\'s "x"', "it's \\x", "it's!", "\u2018q\u2019 $x", ""):
        assert quote_portable(argument) is None, argument
    both = ["powershell", "posix"]
    text, shells, texts = printed_command(["os-optics", "order", "quote", "C:/it's here/bom.json"], both)
    assert text == "os-optics order quote \"C:/it's here/bom.json\"" and shells == both and texts == dict.fromkeys(both, text)
    text, shells, texts = printed_command(["os-optics", "order", "quote", "/tmp/it's $x/bom.json"], both)
    assert shells == ["powershell"] and text == texts["powershell"] == "os-optics order quote '/tmp/it''s $x/bom.json'"
    assert texts["posix"] == "os-optics order quote '/tmp/it'\"'\"'s $x/bom.json'"
    assert printed_command(["a b"], ["posix"]) == ("'a b'", ["posix"], {"posix": "'a b'"})
    assert device_shells() == (("powershell", "posix") if os.name == "nt" else ("posix",))
    assert command_path("bom.json") == (Path("bom.json").absolute().as_posix() if os.name == "nt"
                                        else str(Path("bom.json").absolute()))
    assert "\\" not in command_path(Path.cwd() / "a" / "b.json") or os.name != "nt"
    with pytest.raises(ValueError):
        printed_command(["x"], ["cmd"])


SHELL_TIMEOUT_S = 180


def _echo(tmp_path: Path) -> Path:
    echo = tmp_path / "echo args.py"
    echo.write_text("import json, sys\nsys.stdout.write(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    return echo


def _run(runner: str, text: str, cwd: Path, env: dict[str, str] | None = None):
    """``text`` run as pasted in ``runner`` (``shell_harness``); a PowerShell text that starts with a quoted program
    name gets the call operator a person adds to it."""

    if runner in POWERSHELLS and text.startswith(("'", '"')):
        text = "& " + text
    return run_text(runner, text, cwd=cwd, env=env, timeout=SHELL_TIMEOUT_S)


#: Path conversion of Git Bash turned off on purpose (``POSIX`` holds a POSIX path that plain Git Bash converts).
NO_PATH_CONVERSION = {"MSYS_NO_PATHCONV": "1", "MSYS2_ARG_CONV_EXCL": "*"}


@pytest.mark.parametrize("runner", RUNNERS)
def test_the_quoted_arguments_reach_a_program_unchanged(runner, tmp_path):
    """Executed: each argument, quoted for the shell, arrives at the program exactly as written."""

    require(runner)
    echo = _echo(tmp_path)
    arguments = [a for a in SPECIAL if a or runner != POWERSHELL]  # (Windows PowerShell 5.1 drops an empty native argument)
    line = command_line([sys.executable, str(echo), *arguments], printed_shell(runner))
    done = _run(runner, line, tmp_path, NO_PATH_CONVERSION)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == arguments


PORTABLE = ["C:/it's a dir/bom.json", "/tmp/it's here/b.json", "a b", "it's", "C:\\dir with space\\b.json",
            "--schema-version", "http://127.0.0.1:9", "d\u00e9j\u00e0 vu/bom.json"]


@pytest.mark.parametrize("runner", RUNNERS)
def test_the_portable_text_reaches_a_program_unchanged_in_both_shells(runner, tmp_path):
    """Executed: the one text ``printed_command`` gives for both shells is read back unchanged by each of them."""

    require(runner)
    echo = _echo(tmp_path)
    assert all(quote_portable(argument) is not None for argument in PORTABLE)
    text, shells, _ = printed_command([sys.executable, str(echo), *PORTABLE], ["powershell", "posix"])
    if quote_portable(sys.executable) is None or quote_portable(str(echo)) is None:
        pytest.skip("the interpreter's path has no text both shells read the same")
    assert shells == ["powershell", "posix"]
    done = _run(runner, text, tmp_path, NO_PATH_CONVERSION)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == PORTABLE


#: The arguments a command printed on Windows carries (absolute paths with /, UNC paths, API URLs, options), each of which
#: plain Git Bash passes unchanged (measured on windows-latest, os-optics #127).
WINDOWS_ARGUMENTS = ["C:/it's a dir/b.json", "C:/d$x/b.json", "C:/a;b", "//server/share/bom.json",
                     "//server/share/it's here/b.json", "http://127.0.0.1:9/api/v1/", "https://x.test/a", "--opt=C:/x",
                     "--schema-version", "2"]


@pytest.mark.parametrize("runner", RUNNERS)
def test_the_arguments_of_a_windows_command_reach_a_program_unchanged_in_plain_shells(runner, tmp_path):
    """Executed in plain Git Bash (path conversion on, as a person has it) and both PowerShells: the one portable text of
    a command with the arguments a Windows printed command carries passes each of them unchanged."""

    require(runner)
    program, echo = Path(sys.executable).as_posix(), _echo(tmp_path).as_posix()
    text, shells, _ = printed_command([program, echo, *WINDOWS_ARGUMENTS], ["powershell", "posix"])
    if quote_portable(program) is None or quote_portable(echo) is None:
        pytest.skip("the interpreter's path has no text both shells read the same")
    assert shells == ["powershell", "posix"]
    done = _run(runner, text, tmp_path)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == WINDOWS_ARGUMENTS


def _quote_parser() -> argparse.ArgumentParser:
    from os_optics import cli_commerce

    sub = argparse.ArgumentParser().add_subparsers()
    cli_commerce.register(sub, assembly=sub.add_parser("assembly").add_subparsers())
    order = sub.choices["order"]
    return next(a for a in order._actions if isinstance(a, argparse._SubParsersAction)).choices["quote"]


def test_resume_preserves_every_quote_option(env, tmp_path, capsys, monkeypatch):
    options = {max(action.option_strings, key=len) for action in _quote_parser()._actions if action.option_strings}
    assert options == set(RESUME_PRESERVED) | set(RESUME_EXCLUDED)  # a new option must be classified
    assert not set(RESUME_PRESERVED) & set(RESUME_EXCLUDED)
    assert options == set(NEXT_PRESERVED) | {"--help"}  # the next commands also repeat --token-file
    bom = tmp_path / "bom.json"
    bom.write_text(json.dumps(BOM), encoding="utf-8")
    review, out = tmp_path / "r.json", tmp_path / "o.json"
    assert main(["order", "quote", "bom.json", "--review-out", "o.json", "--api-url", "http://127.0.0.1:9", "--json"]) == 64
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "INPUT_FILE_UNREADABLE"  # (relative to another cwd)
    monkeypatch.chdir(tmp_path)  # relative paths become absolute: the command runs from any directory after sign-in
    assert main(["order", "quote", "bom.json", "--review-out", "o.json", "--address", "ADDR-2",
                 "--api-url", "http://127.0.0.1:9", "--json"]) == 77
    handoff = json.loads(capsys.readouterr().out)["error"]["details"]["handoff"]
    assert handoff["resume_argv"] == ["os-optics", "order", "quote", command_path(bom), "--schema-version", "2",
                                      "--review-out", command_path(out), "--address", "ADDR-2", "--api-url", "http://127.0.0.1:9", "--json"]
    from os_optics.cli_commerce import _quote_argv

    argv = _quote_argv(str(bom), schema_version="2", confirm=str(review), review_out=str(out), api_url="http://h:1",
                       address="ADDR-2", as_json=True)
    assert argv == ["os-optics", "order", "quote", command_path(bom), "--schema-version", "2", "--confirm",
                    command_path(review), "--review-out", command_path(out), "--address", "ADDR-2", "--api-url", "http://h:1", "--json"]
    assert [a for a in argv if a.startswith("--")] == list(RESUME_PRESERVED)
    token = tmp_path / "token file.txt"
    argv = _quote_argv(str(bom), schema_version="2", confirm=str(review), review_out=str(out), api_url="http://h:1",
                       address="ADDR-2", token_file=str(token), as_json=True)
    assert argv[-5:] == ["--api-url", "http://h:1", "--token-file", command_path(token), "--json"]
    assert [a for a in argv if a.startswith("--")] == list(NEXT_PRESERVED)
    assert "--token-file" not in handoff["resume_argv"]  # (the sign-in handoff happens only without one)



def test_a_selection_value_without_a_powershell_text_is_refused_not_crashed(env, tmp_path, capsys, monkeypatch):
    """A ``--token-file`` that holds '"' and a line break has no PowerShell text: on a device that prints for PowerShell
    and sh the command is refused as for any missing token file, with nothing sent, instead of failing inside the
    printing of its next command. One that holds '"' with its only space after it (as cmd.exe leaves
    ``"C:\\tok\\" --json``) has a PowerShell text and is refused the same way."""

    monkeypatch.setattr(shell_words, "device_shells", lambda: BOTH)
    bom = tmp_path / "bom.json"
    bom.write_text(json.dumps(BOM), encoding="utf-8")
    with StubServer(new_state()) as stub:
        for name in ('tok"\n--json', 'tok" --json'):
            code = main(["order", "quote", str(bom), "--token-file", str(tmp_path / name), "--api-url", stub.url])
            error = json.loads(capsys.readouterr().out)["error"]
            assert code not in (0, 70) and error["code"] != "INTERNAL_ERROR", (name, error)
        assert stub.state.requests == []


def _shell_env(home, api_url: str, *, plain: bool = False) -> dict[str, str]:
    """The environment of a shell that runs ``os-optics``; ``plain``: as a person's Git Bash has it on Windows, without
    the variables that turn off MSYS path conversion."""

    scripts = sysconfig.get_path("scripts")
    assert any((Path(scripts) / name).is_file() for name in ("os-optics", "os-optics.exe")), scripts
    drop = ("OPENSCI_TOKEN", "OPENSCI_TOKEN_FILE", "OPENSCI_ACCOUNT_URL", "MSYS_NO_PATHCONV", "MSYS2_ARG_CONV_EXCL")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(HOME=str(home), USERPROFILE=str(home), OPENSCI_API_URL=api_url,
               PATH=scripts + os.pathsep + env.get("PATH", ""), PYTHONIOENCODING="utf-8")
    if not plain:
        env.update(MSYS_NO_PATHCONV="1", MSYS2_ARG_CONV_EXCL="*")
    return env


BOTH = ("powershell", "posix")


def _hard_folder(tmp_path: Path) -> Path:
    """A folder whose path holds a backslash, a space and an apostrophe: on Windows the backslash is the separator,
    elsewhere it is a character of the folder's name."""

    folder = tmp_path / ("it's a dir with spaces" if os.name == "nt" else "it's a dir\\with spaces")
    folder.mkdir()
    assert "\\" in str(folder) and " " in str(folder) and "'" in str(folder)
    return folder


def _handoff(capsys, argv: list[str], monkeypatch) -> dict:
    """The handoff of ``argv`` without a token, printed for both shells (as on Windows): ``resume_commands`` has the
    text for each, and ``resume_command`` is the one for every shell in ``resume_shells``."""

    monkeypatch.setattr(shell_words, "device_shells", lambda: BOTH)
    code = main(argv)
    captured = capsys.readouterr()
    error = json.loads(captured.out)["error"]
    assert code == 77 and error["code"] == "TOKEN_MISSING"
    handoff = error["details"]["handoff"]
    assert (handoff["resume_command"], handoff["resume_shells"], handoff["resume_commands"]) == \
        tuple(printed_command(handoff["resume_argv"], BOTH))
    assert set(handoff["resume_commands"]) == set(BOTH)
    for shell in handoff["resume_shells"]:
        assert handoff["resume_commands"][shell] == handoff["resume_command"]
    if os.name == "nt":  # (paths written with /: one text serves PowerShell and sh, the apostrophe included)
        assert handoff["resume_shells"] == list(BOTH) and "\\" not in handoff["resume_command"]
    else:  # (a backslash and an apostrophe in one argument: no text both read the same, so one text per shell)
        assert handoff["resume_shells"] == ["powershell"]
    assert (f"3. Resume with the same command (quoted for {shells_text(handoff['resume_shells'])}):  "
            f"{handoff['resume_command']}") in captured.err
    for shell, text in handoff["resume_commands"].items():
        assert shell in handoff["resume_shells"] or f"   In {shell_words.SHELL_NAMES[shell]}:  {text}" in captured.err
    return handoff


@pytest.mark.parametrize("runner", RUNNERS)
def test_resume_command_executes_v1_with_spaces(runner, env, tmp_path, capsys, monkeypatch):
    require(runner)
    shell = printed_shell(runner)
    folder = _hard_folder(tmp_path)
    bom = folder / "the bom.json"
    bom.write_text(json.dumps(BOM), encoding="utf-8")
    with StubServer(new_state()) as a, StubServer(new_state()) as b, StubServer(new_state()) as c:
        monkeypatch.setenv("OPENSCI_API_URL", a.url)
        handoff = _handoff(capsys, ["order", "quote", str(bom), "--schema-version", "1"], monkeypatch)
        assert a.state.requests == []  # nothing was sent
        assert handoff["resume_argv"] == ["os-optics", "order", "quote", command_path(bom), "--schema-version", "1"]
        Path(handoff["token_file"]).parent.mkdir(parents=True)
        token_file(Path(handoff["token_file"]), AGENT)
        done = _run(runner, handoff["resume_commands"][shell], tmp_path, _shell_env(env, b.url, plain=True))
        assert done.returncode == 0, done.stdout + done.stderr
        assert json.loads(done.stdout)["status"] == "ORDERABLE"
        sent = [r for r in b.state.requests if r["method"] == "POST"]
        assert len(sent) == 1 and json.loads(sent[0]["body"])["schema_version"] == "1"
        # the same request as the command run directly with the token
        monkeypatch.setenv("OPENSCI_API_URL", c.url)
        assert main(["order", "quote", str(bom), "--schema-version", "1"]) == 0
        capsys.readouterr()
        direct = [r for r in c.state.requests if r["method"] == "POST"]
        assert len(direct) == 1 and direct[0]["body"] == sent[0]["body"]
        assert direct[0]["headers"]["Idempotency-Key"] == sent[0]["headers"]["Idempotency-Key"] == idempotency_key_for(
            "part-list-submit", canonical_json_bytes(purchase_bom_body(BOM, schema_version="1")))


def _administrative_share(path: Path) -> Path:
    """``path`` (on a local drive) named through the administrative share ``\\\\localhost\\<drive>$``, or skip -- fail
    under ``OS_OPTICS_REQUIRE_SHELLS=1`` -- when this device does not reach it that way."""

    drive, rest = os.path.splitdrive(str(path.resolve()))
    unc = Path(f"\\\\localhost\\{drive[:1]}$" + rest) if drive.endswith(":") else None
    if unc is None or not unc.is_file():
        reason = f"{path} is not reachable through an administrative share on this device"
        if os.environ.get("OS_OPTICS_REQUIRE_SHELLS") == "1":
            pytest.fail(reason)
        pytest.skip(reason)
    return unc


@pytest.mark.parametrize("runner", RUNNERS)
def test_resume_command_executes_with_a_unc_bom(runner, env, tmp_path, capsys, monkeypatch):
    """Executed (os-optics #128): a BOM named by a UNC path (``//server/share/...`` in the printed command) is quoted by the
    command to resume with, run as printed in plain Git Bash and both PowerShells, with the same request as the BOM
    read directly."""

    if os.name != "nt":
        pytest.skip("UNC paths are Windows paths")
    require(runner)
    shell = printed_shell(runner)
    folder = tmp_path / "unc bom dir"
    folder.mkdir()
    local = folder / "the bom.json"
    local.write_text(json.dumps(BOM), encoding="utf-8")
    unc = _administrative_share(local)
    with StubServer(new_state()) as a, StubServer(new_state()) as b, StubServer(new_state()) as c:
        monkeypatch.setenv("OPENSCI_API_URL", a.url)
        handoff = _handoff(capsys, ["order", "quote", str(unc)], monkeypatch)
        assert a.state.requests == []  # nothing was sent
        assert handoff["resume_argv"] == ["os-optics", "order", "quote", command_path(unc), "--schema-version", "2"]
        assert handoff["resume_argv"][3].startswith("//localhost/")
        Path(handoff["token_file"]).parent.mkdir(parents=True)
        token_file(Path(handoff["token_file"]), AGENT)
        done = _run(runner, handoff["resume_commands"][shell], tmp_path, _shell_env(env, b.url, plain=True))
        assert done.returncode == 0, done.stdout + done.stderr
        assert json.loads(done.stdout)["status"] == "ORDERABLE"
        sent = [r for r in b.state.requests if r["method"] == "POST"]
        monkeypatch.setenv("OPENSCI_API_URL", c.url)
        assert main(["order", "quote", str(local)]) == 0
        capsys.readouterr()
        direct = [r for r in c.state.requests if r["method"] == "POST"]
        assert len(sent) == len(direct) == 1 and sent[0]["body"] == direct[0]["body"]


@pytest.mark.parametrize("runner", RUNNERS)
def test_resume_command_executes_confirm_with_review_out_with_spaces(runner, env, tmp_path, capsys, monkeypatch):
    require(runner)
    shell = printed_shell(runner)
    folder = _hard_folder(tmp_path)
    bom = folder / "the bom.json"
    bom.write_text(json.dumps({**BOM, "lines": [*BOM["lines"], {"opensci_sku": "OS-MECH-TR-40", "quantity": 1}]}),
                   encoding="utf-8")
    out = folder / "round two's review.json"
    with StubServer(new_state()) as stub:
        monkeypatch.setenv("OPENSCI_API_URL", stub.url)
        stub.state.bom_unavailable = {"OS-MECH-TR-40"}
        prep = token_file(tmp_path / "prep-token", AGENT)
        assert main(["order", "quote", str(bom), "--token-file", str(prep)]) == 1
        review = folder / "the bom.review.json"
        capsys.readouterr()
        proposed = json.loads(review.read_text("utf-8"))["proposed_confirmation"]
        stub.state.requests.clear()
        stub.state.bom_unavailable = {"OS-MECH-KM-1"}  # supply changes: the confirmation gets a round-2 review
        handoff = _handoff(capsys, ["order", "quote", str(bom), "--confirm", str(review), "--review-out", str(out)],
                           monkeypatch)
        assert stub.state.requests == []
        assert handoff["resume_argv"] == ["os-optics", "order", "quote", command_path(bom), "--schema-version", "2",
                                          "--confirm", command_path(review), "--review-out", command_path(out)]
        Path(handoff["token_file"]).parent.mkdir(parents=True)
        token_file(Path(handoff["token_file"]), AGENT)
        done = _run(runner, handoff["resume_commands"][shell], tmp_path, _shell_env(env, stub.url, plain=True))
        answer = json.loads(done.stdout)
        assert answer["status"] == "CHANGES_REQUIRED" and answer["review"] == str(out), done.stderr
        sent = [r for r in stub.state.requests if r["method"] == "POST"]
        assert len(sent) == 1 and json.loads(sent[0]["body"]) == proposed
        assert sent[0]["headers"]["Idempotency-Key"] == idempotency_key_for("part-list-submit",
                                                                            canonical_json_bytes(proposed))
        written = json.loads(out.read_text("utf-8"))
        assert written["round"] == 2 and written["submitted"] == proposed


@pytest.mark.parametrize("runner", RUNNERS)
def test_next_command_executes_and_keeps_json(runner, env, tmp_path, capsys, monkeypatch):
    """The ``next_command`` of a review, run in each shell as printed: it keeps ``--json`` and confirms the review."""

    require(runner)
    shell = printed_shell(runner)
    folder = _hard_folder(tmp_path)
    bom = folder / "the bom.json"
    bom.write_text(json.dumps({**BOM, "lines": [*BOM["lines"], {"opensci_sku": "OS-MECH-TR-40", "quantity": 1}]}),
                   encoding="utf-8")
    with StubServer(new_state()) as stub:
        monkeypatch.setenv("OPENSCI_API_URL", stub.url)
        monkeypatch.setattr(shell_words, "device_shells", lambda: BOTH)
        stub.state.bom_unavailable = {"OS-MECH-TR-40"}
        (env / ".opensci").mkdir()
        token_file(env / ".opensci" / "token", AGENT)
        assert main(["order", "quote", str(bom), "--json"]) == 1
        quote = json.loads(capsys.readouterr().out)
        assert "response" in quote and quote["next_argv"][-1] == "--json"
        assert (quote["next_command"], quote["next_shells"], quote["next_commands"]) == \
            tuple(printed_command(quote["next_argv"], BOTH))
        review = json.loads(Path(quote["review"]).read_text("utf-8"))
        stub.state.requests.clear()
        stub.state.bom_unavailable = set()
        done = _run(runner, quote["next_commands"][shell], tmp_path, _shell_env(env, stub.url, plain=True))
        assert done.returncode == 0, done.stdout + done.stderr
        answer = json.loads(done.stdout)
        assert answer["status"] == "ORDERABLE" and answer["confirmed"] is True and "response" in answer
        sent = [r for r in stub.state.requests if r["method"] == "POST"]
        assert len(sent) == 1 and json.loads(sent[0]["body"]) == review["proposed_confirmation"]


def _printed_for(answer: dict, shell: str) -> str:
    """The text of ``answer``'s next command for ``shell``: as printed when the device prints one for that shell (on
    Windows both), else quoted from ``next_argv`` the same way."""

    assert answer["next_command"] == printed_command(answer["next_argv"])[0]
    return answer["next_commands"].get(shell) or printed_command(answer["next_argv"], BOTH)[2][shell]


@pytest.mark.parametrize("runner", RUNNERS)
def test_the_order_command_executes_against_the_service_that_quoted(runner, env, tmp_path, monkeypatch):
    """Executed in each shell, with files in a folder whose path has spaces: a quote sent to the service named with
    --api-url prints an ``order create`` command that, run as printed, orders the quote -- the returned resolution id --
    at that same service, directly and after a confirmation (whose printed command keeps --api-url too). The default
    service (OPENSCI_API_URL of the shell) receives no request."""

    require(runner)
    shell = printed_shell(runner)
    folder = _hard_folder(tmp_path)
    ready = folder / "the bom.json"
    ready.write_text(json.dumps(BOM), encoding="utf-8")
    changed = folder / "the changed bom.json"
    changed.write_text(json.dumps({**BOM, "lines": [*BOM["lines"], {"opensci_sku": "OS-MECH-TR-40", "quantity": 1}]}),
                       encoding="utf-8")
    (env / ".opensci").mkdir()
    token_file(env / ".opensci" / "token", AGENT)
    with StubServer(new_state()) as default, StubServer(new_state()) as chosen:
        url = f"{chosen.url}/api/v1/"
        shell_env = _shell_env(env, default.url, plain=True)

        def run(line: str) -> tuple[int, dict]:
            done = _run(runner, line, tmp_path, shell_env)
            assert done.stdout.strip(), done.stderr
            return done.returncode, json.loads(done.stdout)

        def ordered() -> list[str]:
            return [json.loads(r["body"])["resolution_id"] for r in chosen.state.requests
                    if r["method"] == "POST" and r["path"] == "/api/v1/orders"]

        code, quote = run(printed_command(["os-optics", "order", "quote", command_path(ready), "--api-url", url],
                                          BOTH)[2][shell])
        assert code == 0 and quote["status"] == "ORDERABLE"
        assert quote["next_argv"] == ["os-optics", "order", "create", quote["resolution_id"], "--api-url", url]
        code, placed = run(_printed_for(quote, shell))
        assert code == 0 and placed["order"]["integrity"]["commercial_resolution_id"] == quote["resolution_id"]
        assert ordered() == [quote["resolution_id"]]
        chosen.state.bom_unavailable = {"OS-MECH-TR-40"}
        code, review = run(printed_command(["os-optics", "order", "quote", command_path(changed), "--api-url", url],
                                           BOTH)[2][shell])
        assert code == 1 and review["status"] == "CHANGES_REQUIRED" and review["next_argv"][-2:] == ["--api-url", url]
        chosen.state.bom_unavailable = set()
        code, confirmed = run(_printed_for(review, shell))
        assert code == 0 and confirmed["status"] == "ORDERABLE" and confirmed["confirmed"] is True
        code, placed = run(_printed_for(confirmed, shell))
        assert code == 0 and placed["order"]["integrity"]["commercial_resolution_id"] == confirmed["resolution_id"]
        assert ordered() == [quote["resolution_id"], confirmed["resolution_id"]]
        assert default.state.requests == []


# ---- the service and the token file stay together (os-optics #132, #130) ------------------------------------------------


def test_a_missing_token_still_hands_off_without_the_token_file(env, tmp_path, capsys):
    """The sign-in handoff happens only without --token-file: its command to resume with keeps --api-url and names no
    token file, and after the newly issued token is saved where the handoff says, it quotes at the chosen service with
    that token."""

    bom = tmp_path / "bom.json"
    bom.write_text(json.dumps(BOM), encoding="utf-8")
    with StubServer(labelled_state(CHOSEN_LABEL)) as chosen:
        url = f"{chosen.url}/api/v1/"
        code = main(["order", "quote", str(bom), "--api-url", url])
        error = json.loads(capsys.readouterr().out)["error"]
        assert code == 77 and error["code"] == "TOKEN_MISSING" and chosen.state.requests == []
        handoff = error["details"]["handoff"]
        assert handoff["resume_argv"] == ["os-optics", "order", "quote", command_path(bom), "--schema-version", "2",
                                          "--api-url", url]
        Path(handoff["token_file"]).parent.mkdir(parents=True)
        token_file(Path(handoff["token_file"]), credential_for(CHOSEN_LABEL))
        assert main(handoff["resume_argv"][1:]) == 0
        quote = json.loads(capsys.readouterr().out)
        assert quote["status"] == "ORDERABLE"
        assert quote["next_argv"] == ["os-optics", "order", "create", quote["resolution_id"], "--api-url", url]
        assert token_labels(chosen) == [("POST", "/api/v1/part-list-submissions", CHOSEN_LABEL)]


@pytest.mark.parametrize("runner", RUNNERS)
def test_continuations_with_a_token_file_execute_in_each_shell(runner, env, tmp_path):
    """Executed in each shell (``shell_harness``), with the BOMs and the chosen token file in a folder whose path has a
    space and an apostrophe, while OPENSCI_API_URL and OPENSCI_TOKEN_FILE of the shell name another service and token:
    the quote given --api-url and --token-file, its printed order command, a changed quote, its printed confirmation,
    the confirmed order command, a refused ``order create`` of an already ordered quote (DESIGN_ALREADY_ORDERED) and the
    additional-order command its hint names -- every one at the chosen service with the chosen token."""

    require(runner)
    shell = printed_shell(runner)
    folder = _hard_folder(tmp_path)
    ready = folder / "the bom.json"
    ready.write_text(json.dumps(BOM), encoding="utf-8")
    changed = folder / "the changed bom.json"
    changed.write_text(json.dumps({**BOM, "lines": [*BOM["lines"], {"opensci_sku": "OS-MECH-TR-40", "quantity": 1}]}),
                       encoding="utf-8")
    chosen_file = token_file(folder / "chosen token.txt", credential_for(CHOSEN_LABEL))
    default_file = token_file(folder / "default-env token.txt", credential_for(DEFAULT_LABEL))
    with StubServer(labelled_state(DEFAULT_LABEL)) as default, StubServer(labelled_state(CHOSEN_LABEL)) as chosen:
        url = f"{chosen.url}/api/v1/"
        selection = ["--api-url", url, "--token-file", command_path(chosen_file)]
        shell_env = child_env({"OPENSCI_TOKEN_FILE": str(default_file)}, base=_shell_env(env, default.url, plain=True))

        def run(line: str) -> tuple[int, dict]:
            done = _run(runner, line, tmp_path, shell_env)
            out, err = done.stdout, done.stderr
            assert not any(secret in out + err for secret in SECRETS)
            assert out.strip(), err
            return done.returncode, json.loads(out)

        def typed(argv: list[str]) -> str:  # (a command the person types: quoted for the shell)
            return printed_command(argv, BOTH)[2][shell]

        code, quote = run(typed(["os-optics", "order", "quote", command_path(ready), *selection]))
        rid = quote["resolution_id"]
        assert code == 0 and quote["status"] == "ORDERABLE" and quote["next_argv"][4:] == selection
        code, placed = run(_printed_for(quote, shell))
        assert code == 0 and placed["order"]["integrity"]["commercial_resolution_id"] == rid
        chosen.state.bom_unavailable = {"OS-MECH-TR-40"}
        code, review = run(typed(["os-optics", "order", "quote", command_path(changed), *selection]))
        assert code == 1 and review["status"] == "CHANGES_REQUIRED" and review["next_argv"][-4:] == selection
        chosen.state.bom_unavailable = set()
        code, confirmed = run(_printed_for(review, shell))
        assert code == 0 and confirmed["status"] == "ORDERABLE" and confirmed["confirmed"] is True
        code, placed = run(_printed_for(confirmed, shell))
        assert code == 0 and placed["order"]["integrity"]["commercial_resolution_id"] == confirmed["resolution_id"]
        chosen.state.already_ordered.add(rid)
        code, refused = run(typed(["os-optics", "order", "create", rid, *selection]))
        error = refused["error"]
        assert code == 67 and error["code"] == "DESIGN_ALREADY_ORDERED" and error["recovery"] == "CONFIRM_ADDITIONAL_ORDER"
        expected = ["os-optics", "order", "create", rid, "--additional-order", *selection]
        hinted = printed_command(expected)[2][shell]
        assert hinted in error["hint"], error["hint"]
        orders = len(chosen.state.orders)
        code, extra = run(hinted)
        assert code == 0 and extra["order"]["integrity"]["commercial_resolution_id"] == rid
        assert len(chosen.state.orders) == orders + 1
        assert json.loads([r for r in chosen.state.requests if r["path"] == "/api/v1/orders"][-1]["body"]) == {
            "resolution_id": rid, "additional_order": True}
        assert {label for _, _, label in token_labels(chosen)} == {CHOSEN_LABEL}
        assert default.state.requests == []
