# Installation

[User guide](README.md) · English · [简体中文](../zh-CN/installation.md)

OS Optics runs on Windows, macOS, and Linux with **Python 3.11 or newer**. Choose pip for Python scripts and notebooks, or uv for a standalone command-line tool.

## Match the documentation to the installed version

The guides on `main` describe the source on `main`. The guides of a release are in its tag among the
[repository tags](https://github.com/JunLin615/os-optics/tags); the
[PyPI project page](https://pypi.org/project/os-optics/) lists the published releases.
`os-optics doctor` reports the installed version.
Its `monitor_providers` section lists installed monitoring entry points, whether providers are enabled,
and which providers this process has skipped after a failure. A fresh process starts with no recorded failures.
To disable providers, set `OS_OPTICS_MONITOR_PROVIDERS=0` (`off`, `false` and `no` also work, in any letter case).

Install the current release:

```bash
python -m pip install os-optics
```

Behaviour that is on `main` but not yet in a release needs a source installation:

```bash
python -m pip install "os-optics @ git+https://github.com/JunLin615/os-optics@main"
```

Each case in [os-optics-kit](https://github.com/JunLin615/os-optics-kit) states the engine release it
was verified with.

## Python environment

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install and check the engine:

```bash
python -m pip install os-optics
os-optics doctor
```

You can also run the CLI as `python -m os_optics`. If PowerShell activation is unavailable, use `.venv\Scripts\python.exe -m pip install os-optics` and `.venv\Scripts\python.exe -m os_optics doctor` directly.

The `protected` extra is optional; [Opening encrypted commercial deliveries](#opening-encrypted-commercial-deliveries) covers when it is needed.

## Standalone CLI with uv

With [uv](https://docs.astral.sh/uv/) installed:

```bash
uv tool install os-optics
os-optics doctor
```

If the command is not on your PATH, run `uv tool update-shell` and open a new terminal. To run a command without a persistent tool installation:

```bash
uvx --from os-optics os-optics doctor
```

## Prepare the catalog

```bash
os-optics catalog sync
os-optics catalog status
```

The catalog downloads into a local store. Later simulations use stored releases, including when working offline. `doctor` checks local installation readiness; `catalog sync` retrieves the current catalog from OpenSci.

## Upgrade

For a pip installation:

```bash
python -m pip install --upgrade os-optics
```

For a uv tool installation:

```bash
uv tool upgrade os-optics
```

Up to 0.9.0 the package was published as `opensci-engine` (command `opensci-engine`,
`import opensci_engine`). An installation under that name takes the same
`python -m pip install --upgrade os-optics`; the two packages share no files.
Then use the `os-optics` command and `import os_optics`. A `uv tool` installation under the
earlier name installs the new one with `uv tool install os-optics`, then uses `os-optics`.

Projects need no change for 0.20.0, and a Project that uses none of the new fields keeps its hash. The engine input
does change (Engine schema 1.15.0, numerical config 1.8.0), so a run made with 0.19.0 or earlier reports `HISTORICAL`
(reason `ENGINE_CHANGED`) in `os-optics results freshness`. Run the Project again to compare or continue it with
0.20.0. The saved files stay readable, and `os-optics project verify` reports a run made with 0.19.0 as `CONSISTENT`.

The commands of the retired design-ordering path (`os-optics resolve`, design orders, hosted previews, drawings, layouts
and mounting sheets) answer `USE_LOCAL_PLAN` and exit 67 without contacting the service: plan the assembly on this
device (`os-optics assembly plan derive`) and quote its parts as a BOM (`os-optics order quote`), see
[assembly plans](assembly-plan.md). The modulator-field analysis (1.1) no longer writes `null_share` and
`stated_relative_error_estimate`; read `relative_error_estimate` instead.

Tools, cases and agent skills are a separate package. `python -m pip install os-optics-kit` installs them into the same environment; the package declares the os-optics releases it supports.

## Opening encrypted commercial deliveries

The `protected` extra installs `cryptography`, which opens the AES-256-GCM envelope, and is needed only to open an
encrypted Assembly Preview or Assembly Detail delivery of a commercial resolution:

```bash
python -m pip install "os-optics[protected]"
uv tool install "os-optics[protected]"      # for a uv tool installation
```

Local design and simulation, the catalog, the 3D view, Local Validation and the local assembly check and drawing work
without it. `os-optics doctor` reports `protected_extra.installed`; opening a delivery without the extra fails with
`CRYPTO_UNAVAILABLE` and names the extra to install.

## Common setup questions

| Symptom | Next step |
| --- | --- |
| Python version error during installation | Check `python --version`; use Python 3.11+ or the uv route |
| `os-optics` command not found | Activate the environment or use `python -m os_optics` |
| `DOWNLOAD_ON_FIRST_USE` in doctor | Run `os-optics catalog sync` or start a catalog-based design |
| Catalog download fails | Check connectivity with `os-optics catalog check`; offline catalog import is described in the [catalog guide](catalog.md) |
| Service requests a newer engine | Upgrade, update the project's catalog, and rerun the design before submitting it |
| `results freshness` reports a run made with an earlier version `HISTORICAL` | Run the Project again |

Next: [Run your first optical design](getting-started.md).
