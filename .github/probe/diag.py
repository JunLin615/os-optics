"""Throwaway diagnostics, round 4: how each PowerShell builds the command line for a string argument."""
import base64, json, os, shutil, subprocess, sys
from pathlib import Path

tmp = Path(os.environ.get("RUNNER_TEMP", "."))
echo = tmp / "echo_cl.py"
echo.write_text("import ctypes, json, sys\nk = ctypes.windll.kernel32\nk.GetCommandLineW.restype = ctypes.c_wchar_p\n"
                "print(json.dumps({'cl': k.GetCommandLineW(), 'argv': sys.argv[1:]}))\n", encoding="utf-8")
py = Path(sys.executable).as_posix()
EXIT = "exit $(if ($null -eq $LASTEXITCODE) {127} else {$LASTEXITCODE})"
VALUES = ['{\\"name\\":\\"wide field\\"}', '{\\"a\\": \\"b c\\"}', 'x \\"y z\\" w\\\\', 'a\\"b c', 'a b\\', 'a\\" b c\\"', '"q r"',
          'a"b c', '{"name":"wide field"}']
modes = {"powershell.exe": [""], "pwsh.exe": ["", "$PSNativeCommandArgumentPassing = 'Legacy'\n"]}
for exe, prefixes in modes.items():
    for prefix in prefixes:
        for v in VALUES:
            lit = "'" + v.replace("'", "''") + "'"
            script = prefix + f"& '{py}' '{echo.as_posix()}' {lit}\n" + EXIT
            r = subprocess.run([shutil.which(exe), "-NoProfile", "-NonInteractive", "-EncodedCommand",
                                base64.b64encode(script.encode("utf-16-le")).decode()], capture_output=True)
            out = r.stdout.decode("utf-8", "replace").strip()
            try:
                d = json.loads(out)
                tail = d["cl"].split(echo.as_posix(), 1)[1]
                print(f"{exe:15} {('legacy' if prefix else 'default'):8} value={v!r:32} cmdline_tail={tail!r:40} argv={d['argv']!r}")
            except Exception:
                print(exe, prefix, v, "ERR", out[:200], r.stderr[-200:])
