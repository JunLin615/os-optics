# Contributing to OS Optics

Thank you for helping improve OS Optics. This repository holds the `os-optics` engine: its
source in `src/os_optics`, its tests, its documentation and the checks that build and
publish the package, including the read-only 3D viewer (`os-optics view`). Bug reports, change
proposals and pull requests are welcome. Tools, cases, agent skills and extra viewing commands
live in [os-optics-kit](https://github.com/JunLin615/os-optics-kit).

Start with the [repository guide](AGENTS.md) for the package layout, local setup and documentation map.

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

- Link the relevant issue. Use `Refs #123` for a partial delivery and `Closes #123` when the
  PR completes the issue's acceptance criteria.
- Keep one pull request focused on one issue.
- Describe what changes for which input, or which behavior a refactor preserves. Link the
  affected files and record the commands you ran, their results and any checks still pending.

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

From the repository root, run the same Ruff rules as the PR's `repository tooling` job:

```bash
uv run --locked --isolated --only-group lint diff-quality --violations=ruff.check --fail-under=100 --include-untracked
```

This checks added and modified Python lines against the merge base with `origin/main`, including local edits
and new files. Use `--compare-branch <base-sha>` for a different base. CI checks the tested commit against
the PR base or the previous main revision. To inspect all existing findings, run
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
# Offline checks: links and anchors, language pairs, README index, stale names and hosts,
# and where the optional protected extra may be named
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
