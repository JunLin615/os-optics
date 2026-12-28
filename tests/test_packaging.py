"""Wheel contents and installation into a clean Python environment."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from os_optics import SCHEMA_VERSION, __version__, validate_json
from os_optics._version import MIN_PYTHON, NUMERICAL_CONFIG_VERSION
from os_optics.compare import compare_results
from os_optics.manifest import engine_build_id

from generate_fixtures import REQ_DIR

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def wheel(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("dist")
    proc = subprocess.run([sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(out), str(ROOT)],
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    wheels = list(out.glob("os_optics-*.whl"))
    assert len(wheels) == 1
    return wheels[0]


# ---- wheel content ---------------------------------------------------------------------------------------------------------------
def test_wheel_is_pure_python_and_declares_the_dependency_policy(wheel):
    assert wheel.name == f"os_optics-{__version__}-py3-none-any.whl"  # py3-none-any: no compiled code, installs anywhere
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        assert not any(n.endswith((".so", ".pyd", ".dll", ".dylib", ".wasm")) for n in names)
        assert "os_optics/py.typed" in names and "os_optics/cli.py" in names
        assert not any(n.startswith(("tests/", "docs/")) for n in names)
        meta = z.read(next(n for n in names if n.endswith("METADATA"))).decode()
        wheel_meta = z.read(next(n for n in names if n.endswith("/WHEEL"))).decode()
        entry = z.read(next(n for n in names if n.endswith("entry_points.txt"))).decode()
    assert "Root-Is-Purelib: true" in wheel_meta and "Tag: py3-none-any" in wheel_meta
    assert "Requires-Python: >={}.{}".format(*MIN_PYTHON) in meta
    requires = sorted(line.split(":", 1)[1].strip() for line in meta.splitlines() if line.startswith("Requires-Dist") and "extra ==" not in line)
    assert [r.split("<")[0].split(">")[0].split("=")[0] for r in requires] == ["numpy", "pydantic", "scipy", "shapely"]
    assert all("<" in r and ">=" in r for r in requires)  # lower bound = tested minimum, upper bound = next major
    assert "os-optics = os_optics.cli:main" in entry


def test_wheel_metadata_names_headless_ordering_and_only_compatible_kit_viewing(tmp_path):
    """The wheel builds, and its description names the headless commands."""
    builder = shutil.which("uv")
    assert builder is not None, "uv is required to build the candidate wheel"
    built = subprocess.run([builder, "build", "--wheel", "--out-dir", str(tmp_path), str(ROOT)],
                           capture_output=True, text=True, timeout=600)
    assert built.returncode == 0, built.stdout + built.stderr
    wheels = list(tmp_path.glob(f"os_optics-{__version__}-py3-none-any.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as archive:
        metadata = archive.read(next(name for name in archive.namelist()
                                     if name.endswith(".dist-info/METADATA"))).decode("utf-8")
    prose = " ".join(metadata.split())
    for command in ("os-optics project update", "os-optics project evaluate", "os-optics order create RESOLUTION_ID",
                    "os-optics view RUN"):
        assert command in prose, command


@pytest.mark.install
def test_clean_environment_install_from_the_wheel_needs_no_compiler(wheel, tmp_path):
    """`pip install` into a fresh venv with --only-binary=:all: (no compiler / CMake / system library can be involved), then run
    the 405 nm / 500 nm golden case through the CLI and the Python API."""
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True, timeout=300)
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    proc = subprocess.run([str(py), "-m", "pip", "install", "--only-binary=:all:", "--no-cache-dir", str(wheel)], capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    cli = subprocess.run([str(py), "-m", "os_optics", "validate", str(REQ_DIR / "interference_405_500.json")], capture_output=True, text=True, timeout=300)
    assert cli.returncode == 0, cli.stderr
    doc = json.loads(cli.stdout)
    assert doc["status"] == "PASS" and doc["interference"][0]["fringe_period_nm"] == pytest.approx(500.0, abs=1e-6)
    api = subprocess.run([str(py), "-c",
                          "import os_optics as e; from os_optics import validate_json; "
                          "print(e.__version__, e.SCHEMA_VERSION, e.NUMERICAL_CONFIG_VERSION)"], capture_output=True, text=True, timeout=300)
    assert api.stdout.split() == [__version__, SCHEMA_VERSION, NUMERICAL_CONFIG_VERSION]
    # the installed copy is byte-identical to the source tree: same build id, and the same result as the in-process engine
    ident = subprocess.run([str(py), "-c", "from os_optics.manifest import engine_build_id; print(engine_build_id())"], capture_output=True, text=True, timeout=300)
    assert ident.stdout.strip() == engine_build_id()
    assert compare_results(cli.stdout, validate_json((REQ_DIR / "interference_405_500.json").read_text(encoding="utf-8"))) == []
    # an installed package must not need dev-only files
    listing = subprocess.run([str(py), "-m", "pip", "list", "--format=json"], capture_output=True, text=True, timeout=300)
    installed = {p["name"].lower() for p in json.loads(listing.stdout)}
    assert {"numpy", "scipy", "pydantic", "shapely", "os-optics"} <= installed
    assert not installed & {"torch", "tensorflow", "sqlalchemy", "requests", "httpx", "fastapi", "trimesh", "networkx"}
