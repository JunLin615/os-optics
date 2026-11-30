# Working on the OS Optics engine

Engine code lives in [src/os_optics](src/os_optics). For running an optical design with the installed CLI, use the [Agent guide](AGENT_GUIDE.md). Tools, cases and reusable skills live in [os-optics-kit](https://github.com/JunLin615/os-optics-kit).

| Task | Start here | First check |
| --- | --- | --- |
| Change tracing, diffraction or ghost paths | [Tracing decisions and their tests](docs/engine/DEVELOPMENT.md#tracing-decisions-and-their-tests) | Run the test for the affected physical decision. |
| Change which computations run or can be reused | [`plan_evaluation`](src/os_optics/evaluation/plan.py) and [`EvaluationSession`](src/os_optics/local/evaluate.py) | [Plan tests](tests/test_evaluation_plan.py) and [session tests](tests/test_local_evaluation_session.py) |
| Change a public input, result or numerical convention | [Engine architecture](docs/engine/ENGINE_ARCHITECTURE.md) and [numerical conventions](docs/engine/NUMERICAL_CONVENTIONS.md) | [Contract and manifest tests](tests/test_contracts_and_manifest.py) and the affected physics fixture |
| Change installation or the documented quickstart | [Contributing](CONTRIBUTING.md#run-the-checks-locally) | `python scripts/check_docs.py` for links and version pins, then the documented clean-install check for an installation change |

Use the [local setup and PR checks](CONTRIBUTING.md#run-the-checks-locally) to run a test by path with `uv run --no-sync pytest <path>`. When a change moves a boundary or alters a documented contract, update its owning engineering reference in the same PR and cite the test that exercises the change.
