"""Throwaway diagnostics for the Windows runner, round 2: --% forms in Windows PowerShell 5.1 and PowerShell 7."""
import base64, json, os, shutil, subprocess, sys
from pathlib import Path

sys.path.insert(0, "tests")
import shell_harness as h  # noqa: E402

tmp = Path(os.environ.get("RUNNER_TEMP", "."))
echo = tmp / "echo_args.py"
echo.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
spaced = tmp / "echo dir"
spaced.mkdir(exist_ok=True)
shutil.copy(echo, spaced / "echo_args.py")
JSON = '{"op": "set_supply", "item_id": "opt-1", "supply": "OPENSCI"}'
J = '"{\\"op\\": \\"set_supply\\", \\"item_id\\": \\"opt-1\\", \\"supply\\": \\"OPENSCI\\"}"'
e, se = echo.as_posix(), (spaced / "echo_args.py").as_posix()
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
want = ["--op", JSON, "C:/it's a dir/p 4"]
VARIANTS = {
    "bare --%": f"python {e} --op --% {J} \"C:/it's a dir/p 4\"",
    "bare --% quoted script": f"python '{se}' --op --% {J} \"C:/it's a dir/p 4\"",
    "& bare --%": f"& python {e} --op --% {J} \"C:/it's a dir/p 4\"",
    "& quoted --%": f"& '{Path(sys.executable).as_posix()}' {e} --op --% {J} \"C:/it's a dir/p 4\"",
    "legacy & quoted --%": "$PSNativeCommandArgumentPassing = 'Legacy'\n" + f"& '{Path(sys.executable).as_posix()}' {e} --op --% {J} \"C:/it's a dir/p 4\"",
    "--% first": f"python --% {e} --op {J} \"C:/it's a dir/p 4\"",
    "single-quoted json (no --%)": f"python {e} --op '{JSON}' \"C:/it's a dir/p 4\"",
    "& single-quoted json (no --%)": f"& python {e} --op '{JSON}' \"C:/it's a dir/p 4\"",
}
for exe in ("powershell.exe", "pwsh.exe"):
    path = shutil.which(exe)
    for name, text in VARIANTS.items():
        script = text + "\n" + h.POWERSHELL_EXIT
        enc = base64.b64encode(script.encode("utf-16-le")).decode()
        r = subprocess.run([path, "-NoProfile", "-NonInteractive", "-EncodedCommand", enc], capture_output=True)
        out = r.stdout.decode("utf-8", "replace").strip()
        try:
            got = json.loads(out)
        except ValueError:
            got = None
        print(f"{exe:15} {name:32} rc={r.returncode} {'SAME' if got == want else 'DIFF ' + out[:300] + ' ' + r.stderr.decode('utf-8', 'replace')[-300:]}")
