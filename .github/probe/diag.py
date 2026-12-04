"""Throwaway diagnostics for the Windows runner (probe branch only; not for merge)."""
import base64, json, os, shutil, subprocess, sys
from pathlib import Path

sys.path.insert(0, "tests")
import shell_harness as h  # noqa: E402
from os_optics.client.shell_words import command_line, printed_command  # noqa: E402

tmp = Path(os.environ.get("RUNNER_TEMP", "."))
print("python", sys.version, sys.executable)
for name in ("git", "bash", "sh", "pwsh", "powershell"):
    print("which", name, shutil.which(name))
print("git_bash()", h.git_bash())
for k in ("MSYS_NO_PATHCONV", "MSYS2_ARG_CONV_EXCL", "MSYSTEM", "CI", "PATH"):
    print("env", k, os.environ.get(k))


def ps(exe, script):
    enc = base64.b64encode(script.encode("utf-16-le")).decode()
    r = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-EncodedCommand", enc], capture_output=True)
    return r.returncode, r.stdout.decode("utf-8", "replace").strip(), r.stderr.decode("utf-8", "replace").strip()


for exe in ("powershell.exe", "pwsh.exe"):
    print(exe, shutil.which(exe), ps(shutil.which(exe), '$PSVersionTable.PSVersion.ToString(); $PSVersionTable.PSEdition; "[$PSNativeCommandArgumentPassing]"'))

echo = tmp / "echo args.py"
echo.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
py, ep = Path(sys.executable).as_posix(), echo.as_posix()
args = ["//server/share/bom.json", "//server/share/it's here/b.json", "//e", "//server", "C:/a;b", "http://127.0.0.1:9/api/v1/",
        "https://x.test/a", "C:/it's a dir/b.json", "C:/d$x/b.json", "/c/x", "a=/c/x", "--opt=C:/x", "\\\\server\\share\\b.json"]
for env in ({}, {"MSYS_NO_PATHCONV": "1", "MSYS2_ARG_CONV_EXCL": "*"}):
    text, shells, texts = printed_command([py, ep, *args], ["powershell", "posix"])
    print("PORTABLE", shells, text)
    done = h.run_text("posix", texts["posix"], cwd=tmp, env=env)
    got = json.loads(done.stdout) if done.returncode == 0 else None
    print("git bash", env, done.returncode, done.stderr[-500:])
    if got:
        for a, b in zip(args, got):
            print("   ", "SAME" if a == b else "CHANGED", repr(a), "->", repr(b))
for exe in ("powershell.exe", "pwsh.exe"):
    sent = ["--op", '{"op": "set_supply", "item_id": "opt-1", "supply": "OPENSCI"}', "C:/it's a dir/p 4", "//server/share/x.json"]
    text = "& " + command_line([py, ep, *sent], "powershell")
    script = text + "\n" + h.POWERSHELL_EXIT
    rc, out, err = ps(shutil.which(exe), script)
    print(exe, "--% json:", rc, "SAME" if rc == 0 and json.loads(out) == sent else f"DIFF {out!r} {err[-400:]!r}", text)
for unc in (r"\\localhost\C$\Windows", "\\\\localhost\\" + str(tmp)[0] + "$" + str(tmp)[2:], r"\\127.0.0.1\C$\Windows"):
    print("UNC", unc, os.path.exists(unc))
