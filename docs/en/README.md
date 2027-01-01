# User guide

[Home](../../README.md) · English · [简体中文](../zh-CN/README.md)

Start with a working optical design, then explore its results and adapt it to your experiment.

1. [Install OS Optics](installation.md) — Python, virtual environments, uv, and upgrades.
2. [Run your first design](getting-started.md) — generate a project, simulate it, and open the 3D view.
3. [Work with the catalog](catalog.md) — find optics, manage releases, and reproduce a project.
4. [Read and export results](results.md) — validation, exit codes, beam data, image-quality and ghost analyses, visualization, and CSV exports.
5. [Plan the assembly](assembly-plan.md) — derive, edit, check, draw and buy your build on your own computer.
6. [Continue to hardware](hardware.md) — local assembly plan, purchase BOM, quote and order.
7. [The mechanical catalog](mechanical-catalog.md) — mounts, posts, holders and breadboards for local assembly plans.
8. [Map optical tolerances to Project edits](tolerances.md), then [run design studies and workflows](https://github.com/JunLin615/os-optics-kit/blob/main/docs/en/workflows.md) (os-optics-kit) — edit by ID, parameter sweeps, run comparison, plots, reports, sensitivity and tolerance studies, and three parameterized optical workflows.
9. [Analyze measurements](https://github.com/JunLin615/os-optics-kit/blob/main/docs/en/measurements.md) (os-optics-kit) — background subtraction, reference normalization, linear fits and residual plots.
10. [Use external scientific tools](https://github.com/JunLin615/os-optics-kit/blob/main/docs/en/interop.md) (os-optics-kit) — optimization, diffraction, quantum photonics and metasurface components with SciPy, Optuna, SALib, LightPipes, prysm, POPPY, Perceval, Piquasso and grcwa.

For a perforated plate or mirror, [specify through holes in a finite surface](through-holes.md).

## Working with a camera lens

[Read a sequential prescription](zmx.md) and [check its finite edges](finite-rims.md) before tracing.
For image quality across the sensor, use [sensor imaging](sensor-imaging.md), which also handles tilted and decentred elements.
To compare focus positions, use [through-focus imaging](through-focus.md).
To see how focus moves with temperature, [sweep the temperature](thermal.md).
For a cooled infrared detector, [match the exit pupil to the cold stop](cold-stop.md).
For illumination, compare the [transmitted pupil and a forward ring](radiometry.md). For reflections,
keep the [brightest sampled ghost pixel and the sensor integral](ghost-radiometry.md) separate.
For mirror strips, open channels or coated solids, [select the reflecting side of each face](mirror-sides.md).

## Cases, tools and skills

[os-optics-kit](https://github.com/JunLin615/os-optics-kit) holds worked cases, reusable tools and one agent skill, `optical-design`, built on the engine. Install it with `python -m pip install os-optics-kit`; `os-optics-kit cases list` lists the cases and `os-optics-kit skills install --dest SKILLS_DIR` installs the skill. Its `modulator` tool writes LCOS and DMD templates, drive patterns and placements, and reads a run's focal ring or diffraction orders.

To start from an existing lens instead of a blank Project, search [os-optics-lens](https://github.com/JunLin615/os-optics-lens), a library of native Projects: `python -m pip install os-optics-lens`, `os-optics-lens help quickstart`, then `os-optics-lens project ID --out start.project.json` and `os-optics project check start.project.json`. [os-optics-lc](https://github.com/JunLin615/os-optics-lc) is optional and only for an LCOS whose phase response must be computed from its liquid-crystal cell; a DMD, or an LCOS with a known response, needs only the engine and the kit.

| Case | Guide |
| --- | --- |
| [Beam expander](https://github.com/JunLin615/os-optics-kit/tree/main/cases/beam-expander) | [Your first design](getting-started.md) |
| [Ideal-lens focus](https://github.com/JunLin615/os-optics-kit/tree/main/cases/ideal-lens-focus) | [Results](results.md) |
| [Expansion and focus](https://github.com/JunLin615/os-optics-kit/tree/main/cases/expansion-focus), [polarization control](https://github.com/JunLin615/os-optics-kit/tree/main/cases/polarization-control), [mirror alignment](https://github.com/JunLin615/os-optics-kit/tree/main/cases/mirror-alignment) | [Design studies and workflows](https://github.com/JunLin615/os-optics-kit/blob/main/docs/en/workflows.md) |
| [Detector measurements](https://github.com/JunLin615/os-optics-kit/tree/main/cases/detector-measurements) | [Measurement analysis](https://github.com/JunLin615/os-optics-kit/blob/main/docs/en/measurements.md) |
| [Optimization](https://github.com/JunLin615/os-optics-kit/tree/main/cases/interop-optimization), [diffraction](https://github.com/JunLin615/os-optics-kit/tree/main/cases/interop-diffraction), [quantum photonics](https://github.com/JunLin615/os-optics-kit/tree/main/cases/interop-quantum), [metasurface](https://github.com/JunLin615/os-optics-kit/tree/main/cases/interop-metasurface) | [External tools](https://github.com/JunLin615/os-optics-kit/blob/main/docs/en/interop.md) |

Each case states whether it uses the optical catalog and the engine and catalog releases it was verified with. Install os-optics-kit into the same Python environment as os-optics: `python -m pip install os-optics-kit`.

These guides describe the source on `main`; [version matching](installation.md#match-the-documentation-to-the-installed-version) shows where each release's own guides are and how to install from the source. Commands expose their options through `--help`; Python APIs are documented in the installed package and the [PyPI reference](https://pypi.org/project/os-optics/).

[OpenSci website](https://opensci-optics.com/) · [Package releases](https://pypi.org/project/os-optics/#history) · [Ask a question](https://github.com/JunLin615/os-optics/issues/new/choose)
