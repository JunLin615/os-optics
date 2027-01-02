# Developing OS Optics

OS Optics is a deterministic Python engine for optical design and simulation. It turns a native optical
Project into a simulation request, traces light through the design and reports scientific results and model
limits. This repository owns the Python package, its CLI and read-only 3D viewer, its tests and its releases.
The numerical core runs on native CPython. The local browser viewer displays results using JavaScript.

For a first optical design, start with the [quickstart](README.md#quick-start) or the
[agent guide to the installed CLI](AGENT_GUIDE.md). Worked designs, tools and reusable agent skills live in
[os-optics-kit](https://github.com/JunLin615/os-optics-kit). Searchable reference prescriptions live in
[os-optics-lens](https://github.com/JunLin615/os-optics-lens).

## Find your way around

The [architecture and package map](docs/engine/ENGINE_ARCHITECTURE.md#3-package-layout) describes the
layers. A request crosses the public contract boundary, becomes a numerical scene, and comes back as
a validation result. For a change to one part of that path, start here.

| Area | Where to work |
| --- | --- |
| Public interfaces | The [Python API](src/os_optics/__init__.py) and [CLI](src/os_optics/cli.py) expose the engine. The [contract models](src/os_optics/contracts) define the request and result formats, with [contract and manifest tests](tests/test_contracts_and_manifest.py). |
| Design inputs | The [catalog store](src/os_optics/catalog) supplies optical component data, [prescription readers](src/os_optics/prescription) import lens designs, and [composition](src/os_optics/composition) assembles reusable design modules. |
| Running a Project | The [local workflow](src/os_optics/local) prepares a Project. The [evaluation plan](src/os_optics/evaluation/plan.py) selects computations and [`EvaluationSession`](src/os_optics/local/evaluate.py) can reuse their results. |
| Simulation and assembly | [Optics](src/os_optics/optics), [layout](src/os_optics/layout) and [control](src/os_optics/control) implement the numerical models. [Assembly](src/os_optics/assembly) checks a physical layout. The [tracing guide](docs/engine/DEVELOPMENT.md#tracing-decisions-and-their-tests) connects individual physics decisions to focused tests. |
| Ray tracing | [Tracer](src/os_optics/optics/rays/tracer.py) schedules light packets. Start at the [physical module and test map](docs/engine/DEVELOPMENT.md#working-on-the-ray-tracer) for propagation, apertures, detectors or an optical element. |
| Reading a run | [Results](src/os_optics/results) provides scientific queries and exports. [Optical view](src/os_optics/optical_view) builds the 3D scene that the [viewer](src/os_optics/viewer) displays. |

## Develop from a checkout

With [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer, run these commands from the repository root.
The last command runs a focused suite. Substitute the test file for the area you are changing.

```sh
uv sync --locked --extra test
uv run --no-sync os-optics --help
uv run --no-sync pytest tests/test_evaluation_plan.py
```

Choose any useful checks, including none. An authorized Developer can merge their own focused PR
when Git can combine the branches. Resolve actual conflicts. A moving base alone requires no update,
review or rerun. Report known failures honestly. Fix new defects that prevent the requested result
and file useful follow-ups separately. Finish at the confirmed merge without waiting on CI.
Independent review and green CI are optional unless explicitly required.
External contributions retain maintainer review. Publication needs separate authorization.

Use [local checks](CONTRIBUTING.md#run-the-checks-locally) for a targeted question. See [Choose the checks](CONTRIBUTING.md#choose-the-checks) for optional hosted runs and [releases](CONTRIBUTING.md#releases) for publication.

[Benchmarks](benchmarks) exercise performance. The [workflows](.github/workflows) describe manual verification and release checks; [releases](CONTRIBUTING.md#releases) describes what a release involves.

Editor settings live in [.editorconfig](.editorconfig). Dependency constraints and Ruff rules live in
[pyproject.toml](pyproject.toml). When you change a dependency, run `uv lock` and include the updated
[lockfile](uv.lock) in the PR.

For changes to shared tools, follow the [design principles for independent use and composition](CONTRIBUTING.md#design-for-independent-use-and-composition).
Check that a workflow preset leaves other valid combinations available, and apply the review criterion there to every new
required parameter, limit, default or refusal.

## Update the project

When a change affects a public interface, model assumption or result, update the
[engineering reference for that area](docs/engine/DEVELOPMENT.md#engineering-documents-repository-only)
in the same PR. For user-visible commands, update the affected English and Chinese guides.
`uv run --no-sync python scripts/check_docs.py` checks links, anchors and language pairs. Guides describe
the source on `main` without release status or copied version pins; see
[documentation follows the source](CONTRIBUTING.md#documentation-follows-the-source).

In the [pull request](CONTRIBUTING.md#pull-requests), link the issue and record the checks you ran and their
results. See [where to record a change](CONTRIBUTING.md#where-to-record-a-change) for proposals, lessons
from regressions and release notes. Update this guide when a repository responsibility, entry point or
setup command changes.

## Developer authority

Within the assigned scope, owner-authorized Developers decide architecture, refactoring,
algorithms, interfaces and implementation. Make these decisions in the focused PR.
Uncertainty, implementation difficulty and possible compatibility costs do not require
owner approval. Escalate decisions outside the assignment or expressly reserved to the owner.

**Technical versions belong to Developers.** Introduce, change or retire versions for
schemas, file formats, serialization, protocols, APIs, numerical models, caches and
migrations as needed. A new field, diagnostic code or enum value can be merged in the
same PR as its format change. Do not wait for a release or an existing version bump.
Evolve unpublished formats freely. For published data, prefer to keep older projects
readable or provide a practical migration. Older software need not read new files.
Preserve user data, frozen evaluations and recorded evidence. No routine compatibility
matrix or historical version survey is required.

**Release versions belong to authorized Publishers.** Leave product and package
release numbers, release tags, release pins and publication to them. Changes to
licensing, governance or production require separate authority.

The Project schema and the assembly plan format have separate version identifiers.
Decide which contract changes and update its reader, writer and applicable baseline
in the same PR. Keep published artifacts intact.

## GitHub issues

When choosing maintenance work automatically, skip issues labeled `deferred` and any scope
explicitly deferred in a linked issue. Leave that work, its dependencies and any prototype
branches untouched until the stated condition is met and the deferral is lifted. A draft,
prerelease, tag or merged release PR does not count as a published stable release.

Owner-authorized Developers may create, update, comment on, close and reopen GitHub issues
within their assignment without further approval. Never delete issues.

- For a full fix, prefer `Closes #123` in the PR description so the issue closes on merge
  into `main`. Developers may also close resolved issues directly, including earlier fixes.
- For partial work, use `Refs #123`, record what remains and keep the issue open.
  Reopen an issue if the problem persists or returns.
- Close duplicates with a link to the issue that tracks the work. Briefly explain why
  an obsolete issue no longer applies.
