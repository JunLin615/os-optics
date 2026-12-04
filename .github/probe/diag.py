"""Throwaway diagnostics, round 3: a mode-conditional PowerShell argument for an argument holding '"'."""
import base64, json, os, shutil, subprocess, sys
from pathlib import Path

sys.path.insert(0, "tests")
import shell_harness as h  # noqa: E402

tmp = Path(os.environ.get("RUNNER_TEMP", "."))
echo = tmp / "echo_args.py"
echo.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]


def ps_literal(s):
    return "'" + s.replace("'", "''") + "'"


def legacy_value(arg):
    line = subprocess.list2cmdline([arg])
    return line[1:-1] if line.startswith('"') and line.endswith('"') and (" " in arg or "\t" in arg) else line


def conditional(arg):
    return ("$(if ($PSNativeCommandArgumentPassing -in 'Standard', 'Windows') {" + ps_literal(arg) + "} else {"
            + ps_literal(legacy_value(arg)) + "})")


ARGS = ['{"op": "set_supply", "item_id": "opt-1", "supply": "OPENSCI"}', '{"op":"x"}',
        '{"path": "C:\\\\dir\\\\", "x": "a%PATH%b|c$HOME `d` it\'s"}', '{"q": "say \\"hi\\" \\\\"}', 'a"b', '"', 'x "y z" w\\']
PLAIN = ["C:/it's a dir/p 4", "--expect-base"]
prefixes = {"powershell.exe": {"default": ""}, "pwsh.exe": {"default": "", "Legacy": "$PSNativeCommandArgumentPassing = 'Legacy'\n",
                                                           "Standard": "$PSNativeCommandArgumentPassing = 'Standard'\n"}}
for exe, modes in prefixes.items():
    path = shutil.which(exe)
    for mode, prefix in modes.items():
        for call in ("python " + echo.as_posix(), "& '" + Path(sys.executable).as_posix() + "' '" + echo.as_posix() + "'"):
            words = []
            for a in ARGS:
                words += ["--op", conditional(a)]
            text = prefix + call + " " + " ".join(words) + " " + " ".join(ps_literal(p) if "'" in p or " " in p else p for p in PLAIN)
            want = [w for a in ARGS for w in ("--op", a)] + PLAIN
            script = text + "\n" + h.POWERSHELL_EXIT
            r = subprocess.run([path, "-NoProfile", "-NonInteractive", "-EncodedCommand",
                                base64.b64encode(script.encode("utf-16-le")).decode()], capture_output=True)
            out = r.stdout.decode("utf-8", "replace").strip()
            try:
                got = json.loads(out)
            except ValueError:
                got = None
            ok = got == want
            print(f"{exe:15} {mode:9} {call[:6]:6} rc={r.returncode} {'SAME' if ok else 'DIFF'}")
            if not ok:
                for i, (w, g) in enumerate(zip(want, got or [])):
                    if w != g:
                        print("      want", repr(w), "got", repr(g))
                if got is None:
                    print("      out", out[:400], r.stderr.decode("utf-8", "replace")[-400:])
print(text)
