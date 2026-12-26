# Contributing to OS Optics

Thank you for helping improve OS Optics. This repository holds the `os-optics` engine: its
source in `src/os_optics`, its tests, its documentation and the checks that build and
publish the package, including the read-only 3D viewer (`os-optics view`). Bug reports, change
proposals and pull requests are welcome. Tools, cases, agent skills and extra viewing commands
live in [os-optics-kit](https://github.com/JunLin615/os-optics-kit).

Start with the [repository guide](AGENTS.md) for the package layout, local setup and documentation map.

## Design for independent use and composition

Expose the full range of supported operations and make meaningful parameters selectable.
Let callers use each operation independently and combine compatible operations freely.
Keep application choices in optional, versioned presets. A study or competition can require
a particular workflow for its own results. General tools must remain usable without that preset.

The Engine owns physical models, numerical methods and their limits. Explain restrictions
in terms of physics, mathematics, supported model domains or a concrete implementation limit.
Keep study thresholds and acceptance decisions with the caller. A sampling request may ask
for a single density. Report the available measurements, units and actual sampling, and say
which checks ran. A single reading cannot establish convergence across densities. Preserve
unresolved numerical results, physical failures and unsupported cases as distinct outcomes.

**Review criterion.** For each new required parameter, limit, default or refusal, a reviewer checks that:

- one named operation needs it, for a physical, mathematical or implementation reason, and it applies to that operation only;
- a valid use outside the motivating workflow runs, for example a single density, another set of fields or one quantity alone;
- a case that the model cannot settle still withholds the conclusion and says why;
- existing defaults and stored results stay reproducible.

A restriction that fails one of these belongs in the caller or in an optional preset.

## Language

Write issue titles, issue bodies, pull request titles and pull request descriptions in
Chinese or English.

## Public reports

Issues and pull requests are public: don't include tokens, passwords or personal data, and use
a small example anyone can run (a released `os-optics` or this repository's source, and a
project or script with data you may share). End with checkable acceptance.

Report a security vulnerability privately through the repository's **Security** tab
(**Report a vulnerability**), not in a public issue.

## Report a bug

[Open a bug report](https://github.com/JunLin615/os-optics/issues/new/choose) and include:

- **Observed vs expected:** what you ran, what happened, and what you expected.
- **Steps to reproduce:** the exact commands or a small example project, with input values
  and units, and the catalog version if relevant.
- **Installed engine version:** from `os-optics doctor`, or the commit of this repository you
  built.
- **Where the work lives:** the documentation page or engine module (for example a path
  under `os_optics/`) involved, if you know it.
- **Acceptance:** a check that tells when the bug is fixed (see below).

## Propose a change

[Open a feature or engine change request](https://github.com/JunLin615/os-optics/issues/new/choose).
A proposal is written around the work that remains to be done:

- **Remaining work:** what has to change, stated as concrete deliverables.
- **Background** (optional): context, motivation and links.
- **Where the work lives:** the files or modules involved, such as `docs/en/results.md` or a
  module path under `os_optics/`.
- **Acceptance:** how a reviewer checks that the work is done.

If a change needs a design across modules, link it from the issue. An OpenSpec change can hold the design,
any changes to public behavior, and implementation tasks. Keep the current contract in its owning engineering
reference and link the PR's verification evidence from the issue.

## Writing the Acceptance section

Every issue ends with an Acceptance section made of checkable items. Each item states one
of:

- a given input and the expected output, with units;
- a command and the result it should produce (exit code, status, values);
- a test that fails before the change and passes after it.

For example:

```markdown
## Acceptance

- [ ] `os-optics project run project.json --out-dir run` exits 0 and `os-optics project verify run` reports the run as verified.
- [ ] `python scripts/check_docs.py` exits 0.
```

## Pull requests

Choose any useful checks, including none. An authorized Developer can merge their own focused PR
when Git can combine the branches. Resolve actual conflicts. A moving base alone requires no update,
review or rerun. Report known failures honestly. Fix new defects that prevent the requested result
and file useful follow-ups separately. Finish at the confirmed merge without waiting on CI.
External contributions retain maintainer review. Publication needs separate authorization.

Link a relevant issue if available and describe the behavior that changed.

Owner-authorized Developers can [decide architecture and technical versions](AGENTS.md#developer-authority)
and [manage issues within their assignment](AGENTS.md#github-issues) without further approval.
Release numbering and publication require separate authorization.

## Choose the checks

Request a run in Actions by choosing a workflow and the branch to check. For example,
`gh workflow run ci.yml --ref my-branch` checks that ref once the workflow is available on
the default branch. The result is advisory. Use heavy suites for owner-requested inspections
and release qualification. Reuse relevant evidence and run focused examples locally as needed.

Select `full`, `native`, `pyodide`, `browser`, `windows`, `evaluation`, `repository`, `candidate`, `docs`. For example, add `-f suite=native` to the dispatch command.

The following table is a menu for selecting focused checks. Broad suites remain available for inspection and release.
Design records under [openspec](openspec) describe checks as they were designed; this section describes current practice.

| The change touches | Checks that apply |
| --- | --- |
| Ordinary prose that runs nothing: no command, code block or install example a reader copies | None. The implementing agent reviews its own text diff, and that finishes the change: no approval, sign-off, required command or CI result. `python scripts/check_docs.py` is available to check links and anchors. |
| A copyable command or code example | The check that runs that example. The Python examples in [docs/engine/README.md](docs/engine/README.md) and [COMPOSITION.md](docs/engine/COMPOSITION.md) run in `tests/test_readme_examples.py` and `tests/test_composition.py`. Run the Python example in `README.md`, or a CLI example, from the checkout (`uv run --no-sync python`, `uv run --no-sync os-optics …`) or through the test of that command. `scripts/check_quickstart.py` keeps its own copy of the quickstart steps, which a change to those steps keeps in step. Install a wheel built with `scripts/build_dist.py` into a clean environment only for an example about installation, such as `pip install`, `uv tool install` or an extra. |
| Repository tools: `scripts/`, `.github/scripts/`, `.github/workflows/` | The `repository tooling` job (changed-line Ruff, `pytest .github/scripts/tests scripts/tests`) and whatever runs the changed tool: `check_docs.py` in `docs`; `build_dist.py`, `check_dist.py`, `check_quickstart.py` and `local_assembly_smoke.py` in `candidate`; `run_browser_tests.py` in the browser job; `ci_evaluation_comparison.sh` in `engine evaluation comparison`; the shard script and its weights in the engine shards; the test of a script that has one, such as `tests/test_release_parity_script.py`. [ci.yml](.github/workflows/ci.yml) and its planner `.github/scripts/ci_plan.py` define every job, so `full` covers a change to either. `release.yml` runs only for a published release and for its own manual build-only run. |
| Tests and shared test inputs | The changed tests, and the jobs that read a changed input: the request fixtures in Pyodide parity, the fixture catalogs in the `candidate` assembly smoke, `benchmarks/bench_evaluation.py` in `tests/test_bench_evaluation.py` and the evaluation comparison, `tests/pyodide/` in the Pyodide jobs. `tests/conftest.py` and `tests/catalog_store_helpers.py` reach every engine test. |
| One engine module, including one file under a broad directory such as `results/` or `validation/` | Its tests (see the [tracing guide](docs/engine/DEVELOPMENT.md#tracing-decisions-and-their-tests) and the [ray tracer map](docs/engine/DEVELOPMENT.md#working-on-the-ray-tracer)) and the tests of its callers, such as the CLI tests for a CLI change. Add `pytest -m install` when packaging, entry points or installed behavior change, and the evaluation comparison when evaluation time can move. |
| Printed commands and review output: `src/os_optics/client/shell_words.py` and the modules that import it (or stop importing it), `client/bom_review.py`, `output_files.py`, `tests/shell_harness.py`, the tests that import it, the tests in `WINDOWS_TESTS` (`.github/scripts/ci_plan.py`) and the helper modules and `conftest.py` they load | Their tests, and the `engine (Windows shells)` job: on a Windows runner it runs the `WINDOWS_TESTS` with `OS_OPTICS_REQUIRE_SHELLS=1`, so the printed commands execute in Git Bash, Windows PowerShell 5.1 and PowerShell 7 and a missing shell fails. Other changes, such as Markdown, other engine modules, the lock or `pyproject.toml`, do not need it. |
| The viewer (`src/os_optics/viewer`, `src/os_optics/optical_view`, the bundled three.js) or code that runs in Pyodide | The viewer and optical view tests, `scripts/run_browser_tests.py --require` for the page, and `pytest -m pyodide` for what the [parity harness](docs/engine/PYODIDE_COMPATIBILITY.md) runs: the JSON API, evaluation, assembly and the optical view payload. |
| Dependencies | Runtime constraints in `pyproject.toml` or `uv.lock`: the native suite on each CI leg whose resolved versions change (3.11 takes the declared floors of numpy, scipy, pydantic and shapely and the rest from the lock, so a lock change reaches both; 3.14 takes the lock), and Pyodide parity when the range of a package Pyodide ships changes. The build and check pins in `scripts/*requirements*.txt`: the `candidate` build and checks, `pytest -m install` (it builds with those pins) and the build-pin test in `repository tooling`. The lint group: `repository tooling`. |
| An input most results pass through: the tolerances in `config.py`, `units.py`, canonical hashing in `manifest`, the shared mathematics in `math/`, ray transport in `optics/rays/`, surface geometry in `optics/surfaces/`, the contract models with their vendored bundle, the steps every Project takes (lowering, `scene/`, the validation pipeline and its metrics), the suite's own setup (`SHARED_CORE` in `.github/scripts/ci_plan.py`), or the supported Python range | The full native suite on both CI legs, the whole Pyodide parity, and the evaluation comparison when evaluation time can move. |

### Which engine tests run

A requested `native` or `full` run takes the whole suite on both Python legs. To find a smaller set for a change, ask the
planner locally; it reads the commits and starts nothing:

```bash
python3 .github/scripts/ci_plan.py plan --base "$(git merge-base HEAD origin/main)"
```

For a change to a package module it names, on Python 3.14 with the locked dependencies:

- the tests that import it directly, then those further away by import distance while they fit 6 measured minutes beyond
  the baseline (`NEAR_SECONDS`). What is left of that time goes to tests named after the module, then to the first
  distance that did not fit as a whole, cheapest first;
- the tests of its physics domain, such as polarization, imaging or optical solids (`DOMAINS`), however they reach it;
- the baseline: every test file measured at 2 seconds or less, about half of the files, and the anchor tests (source
  hygiene, references computed another way, reproducibility, one complete Project run).

For the oldest supported Python, at the declared dependency floors, it names the quick files and the changed tests. It
leaves the full JSON comparison out of the Pyodide tests unless the change touches the shared core or the browser JSON
interface. When the selected tests take half of the suite's time, it names all of it. The plan's summary says how many
tests that reach a module from further away were not selected for it.

For an input most results pass through, the dependencies, `ci.yml` or its planner, or a path no rule covers, it names the
whole suite on both legs. These are suggestions. When a change reaches further than its imports show and the planner
should have known, add the rule. A release can request `full` on its commit where earlier evidence leaves a gap.

### CI budget

No routine workflow is needed. Keep any future automatic feedback short and advisory. Preserve the actual outcomes of requested checks.

**What a check asserts.** A check covers behavior a program or a reader relies on: computed results, installed behavior,
executable examples, valid links and anchors, a page for each supported language, tables generated from code, names that
exist, and leak guards. Prose wording, heading depth, section order and the position of content within a page are
editorial and need no test.

[Earlier CI measurements and selection rules](https://github.com/JunLin615/os-optics/blob/9b65f008c12f748604d5feac03eb49f239e6a898/CONTRIBUTING.md) are available for reference.

## Where to record a change

| What changed | Where to update it |
| --- | --- |
| A design is under discussion | Put the proposal and its acceptance criteria in the [issue](#propose-a-change). For work that continues after a PR, link the PR from the issue and name the remaining work. |
| An interface, calculation or failure mode changed | Update its [engineering reference](docs/engine/DEVELOPMENT.md#engineering-documents-repository-only) in the same PR. Link the implementation and the test that exercises the changed behavior. |
| A user command or workflow changed | Update the affected pages in [English](docs/en) and [Simplified Chinese](docs/zh-CN) with matching headings, commands and links. If the quickstart changed, update the examples in both [English](README.md#quick-start) and [Chinese](README.zh-CN.md#快速开始). |
| A fix exposed a recurring mistake | Record the rule, why it matters and the regression test or fixing commit in the reference for that area. For example, the [containment register](docs/engine/audit/CONTAINMENT_REGISTER.md) records the physical reason for withholding a value, and its [audit test](tests/test_containment_register.py) checks each recorded site. |
| A version was released | Summarize user-visible changes and compatibility in [GitHub Releases](https://github.com/JunLin615/os-optics/releases). The [release checks](docs/engine/DEVELOPMENT.md#release-check) cover the distribution built from the [package version](src/os_optics/_version.py). See [releases](#releases) for what publishing involves. |

Some reference tables come directly from code. After changing a tolerance, a viewer material finish or a
metric's declared scope, regenerate the affected tables with `uv run --no-sync python docs/engine/generate_docs.py`.
Run `uv run --no-sync pytest tests/test_docs_in_sync.py` to compare the references against their sources.

## Documentation follows the source

- The READMEs, the guides in [docs/en](docs/en) and [docs/zh-CN](docs/zh-CN) and the [agent guide](AGENT_GUIDE.md)
  describe the source on `main`. A feature pull request writes their final text once, in that pull request, in both
  languages where a language pair exists.
- Do not write release status ("unpublished", "last published", "release candidate", "not yet on PyPI"), copy the
  package's own exact version into install commands, or add placeholder links whose only purpose is a later release
  update. A feature that consumes another repository's not-yet-published `main` interface links that repository's
  source and gives the source-install instruction it needs.
- Real version constraints live in [pyproject.toml](pyproject.toml), the release configuration and the locks. Build
  identity, consumer verification and the schema and fixture guards live in their configuration and tests.
- A stale version number in the documentation is deleted rather than updated. A link that points at the wrong feature,
  or an example that does not run, is a defect worth an issue.

## Releases

- `main` accumulates accepted features together with their final documentation and may be ahead of PyPI. A merge does
  not wait for a release or for other repositories' `main` to match. Compatibility with another repository is checked
  in the pull request that needs it, against that repository's development source.
- A release publishes a version whose compatibility with the other packages, the website and the published data has
  already been confirmed. Publishing its GitHub Release runs the [release workflow](.github/workflows/release.yml):
  the tag/version and main-ancestry guards, the reproducible build, the distribution checks, the clean install and
  Trusted Publishing. The releaser confirms that run succeeded; a release does not repeat local integration runs,
  readiness reviews or compatibility campaigns.
- The workflow run records the release evidence and the GitHub Release carries the release notes. A release needs no
  wording-only follow-up pull request.

## Run the checks locally

From the repository root, run the same Ruff rules as the `repository tooling` job:

```bash
uv run --locked --isolated --only-group lint diff-quality --violations=ruff.check --fail-under=100 --include-untracked
```

This checks added and modified Python lines against the merge base with `origin/main`, including local edits
and new files. Use `--compare-branch <base-sha>` for a different base. The CI job compares the
selected commit with its first parent only, so check a branch of several commits here. To inspect all existing findings, run
`uv run --locked --isolated --only-group lint ruff check .`.

The engine tests need [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer; `uv.lock`
pins the dependencies they use:

```bash
uv sync --locked --extra test                         # .venv with the package (editable) and the test tools
uv pip install --require-hashes -r scripts/build-requirements.txt   # build + hatchling: the wheel tests build the package
uv run --no-sync pytest -m "not pyodide and not install"   # the native test suite
uv run --no-sync pytest -m install                    # builds the wheel and runs the quickstart in a clean venv
(cd tests/pyodide && npm ci) && uv run --no-sync pytest -m pyodide   # Pyodide parity; needs Node.js 20 or newer
```

Tests that use the real public optical catalog download one pinned release (about 13 MB)
into `.cache/public-catalog/` the first time they run; `python tests/catalog_store_helpers.py`
fetches it ahead, and `OS_OPTICS_TEST_PUBLIC_CATALOG` can name a copy you already have.
When the release cannot be obtained, each test module that needs it reports a failing test that names the reason
(also under `-m install` or `-m pyodide`); no test is skipped silently.

[Development notes](docs/engine/DEVELOPMENT.md) describe the fixtures, benchmarks and
conventions. The documentation checks:

```bash
# Offline checks: links and anchors, and a page in each language
python scripts/check_docs.py

# Installs a built wheel (as the CI candidate job does) or, with --engine-version, a published
# release from PyPI into a fresh virtual environment and runs the documented quickstart commands
# (needs network access)
python scripts/check_quickstart.py --engine-wheel dist/os_optics-X.Y.Z-py3-none-any.whl --work quickstart
```

Both print one compact JSON line and exit 0 when clean.

## License

The engine is MIT-licensed from release 0.14.0; releases 0.13.0 and earlier keep the licence
they were published under. By contributing, you agree that your contribution to this
repository is licensed under the [MIT License](LICENSE).
