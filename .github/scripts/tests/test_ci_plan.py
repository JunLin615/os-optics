"""Tests for .github/scripts/ci_plan.py: the jobs a change selects, on small git repositories built here, and the
verdicts of ``verify``."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "ci_plan.py"
_spec = importlib.util.spec_from_file_location("ci_plan", SCRIPT)
ci_plan = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ci_plan
_spec.loader.exec_module(ci_plan)

PYPROJECT = """\
[project]
name = "os-optics"
description = "a small engine"
requires-python = ">=3.11"
dependencies = ["numpy>=2"]

[project.scripts]
os-optics = "os_optics.cli:main"

[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.ruff]
line-length = 120
"""

#: A miniature of the repository: a package with a shared core, a hub and a leaf module, tests that reach them
#: directly, through a helper and through package re-exports, fixtures, docs and the CI files the rules read; and a
#: printed-command module with its printers, the review output modules and a shell harness with tests that use it.
REPO = {
    "pyproject.toml": PYPROJECT,
    "uv.lock": "version = 1\n",
    "README.md": "# Engine\n\nProse.\n\n```python\nimport os_optics\n```\n",
    "CONTRIBUTING.md": "# Contributing\n\nProse.\n",
    "docs/engine/README.md": "# Engine reference\n\nSee `tests/test_leaf.py`.\n",
    "docs/engine/GUIDE.md": "# Guide\n\nProse.\n",
    ".github/workflows/ci.yml": "jobs: {}\n# --catalog tests/fixtures/catalog/candidate.json\n",
    ".github/ci-shard-weights/engine.json": json.dumps({
        "tests/test_leaf.py": 10, "tests/test_mid.py": 10, "tests/test_core.py": 100, "tests/test_big.py": 400,
        "tests/test_docs.py": 5, "tests/test_fixture.py": 5, "tests/test_install.py": 30,
        "tests/test_packaging_and_pyodide.py": 20, "tests/test_scan.py": 5, "tests/test_viewer_browser_pose.py": 1}),
    "scripts/run_browser_tests.py": 'BROWSER_TESTS = ("tests/test_viewer_browser_pose.py",)\n',
    "scripts/check_docs.py": "print('docs')\n",
    "benchmarks/bench_evaluation.py": "from os_optics.core import compute\n",
    "src/os_optics/__init__.py": "from ._version import __version__\nfrom .core import compute\n",
    "src/os_optics/_version.py": '__version__ = "1.0"\n',
    "src/os_optics/config.py": "TOLERANCE = 1e-9\n",
    "src/os_optics/core.py": "from .config import TOLERANCE\n\ndef compute():\n    return TOLERANCE\n",
    "src/os_optics/leaf.py": "def leaf():\n    return 1\n",
    "src/os_optics/mid.py": "from .leaf import leaf\n\ndef mid():\n    return leaf()\n",
    "src/os_optics/cli.py": "from .core import compute\n\ndef main():\n    return compute()\n",
    "src/os_optics/viewer/__init__.py": "",
    "src/os_optics/viewer/page.py": 'PAGE = "index.html"\n',
    "src/os_optics/viewer/assets/index.html": "<html></html>\n",
    "tests/conftest.py": "from catalog_store_helpers import FIXTURE\n",
    "tests/catalog_store_helpers.py": 'FIXTURE = "fixtures/catalog/candidate.json"\n',
    "tests/fixtures/catalog/candidate.json": "{}\n",
    "tests/fixtures/designs/one.json": "{}\n",
    "tests/fixtures/orphan.bin": "x\n",
    "tests/helpers.py": "from os_optics.mid import mid\n",
    "tests/test_leaf.py": "from os_optics.leaf import leaf\n\ndef test_leaf():\n    assert leaf() == 1\n",
    "tests/test_mid.py": "from helpers import mid\n\ndef test_mid():\n    assert mid() == 1\n",
    "tests/test_core.py": "from os_optics import compute\n\ndef test_core():\n    assert compute()\n",
    "tests/test_big.py": "import os_optics.core\n\ndef test_big():\n    assert os_optics.core.compute()\n",
    "tests/test_docs.py": ("from pathlib import Path\nROOT = Path(__file__).parents[1]\n\ndef test_docs():\n"
                           "    assert list((ROOT / 'docs' / 'engine').glob('*.md'))\n"),
    "tests/test_fixture.py": ("from pathlib import Path\nDESIGNS = Path(__file__).parent / 'fixtures' / 'designs'\n\n"
                              "def test_designs():\n    assert list(DESIGNS.glob('*.json'))\n"),
    "tests/test_install.py": "import pytest\npytestmark = pytest.mark.install\n\ndef test_wheel():\n    pass\n",
    "tests/test_packaging_and_pyodide.py": ("import pytest\nfrom os_optics._version import __version__\n\n"
                                            "@pytest.mark.install\ndef test_build():\n    pass\n\n"
                                            "@pytest.mark.pyodide\ndef test_parity():\n    pass\n"),
    "tests/test_scan.py": ("from pathlib import Path\nSRC = Path(__file__).parents[1] / 'src' / 'os_optics'\n\n"
                           "def test_no_prints():\n"
                           "    assert all('print(' not in p.read_text() for p in SRC.rglob('*.py'))\n"),
    "tests/test_viewer_browser_pose.py": "from os_optics.viewer.page import PAGE\n\ndef test_pose():\n    pass\n",
    "tests/pyodide/run_parity.mjs": "await py.runPythonAsync('from os_optics.core import compute');\n",
    "src/os_optics/client/__init__.py": "",
    "src/os_optics/client/shell_words.py": "def command_line(words):\n    return ' '.join(words)\n",
    "src/os_optics/client/credentials.py": "from . import shell_words\n\ndef handoff():\n    return shell_words\n",
    "src/os_optics/client/bom_review.py": "def review():\n    return {}\n",
    "src/os_optics/output_files.py": "def write(path, text):\n    return path\n",
    "src/os_optics/recovery.py": ("from .client.shell_words import command_line\n\ndef recover():\n"
                                  "    return command_line(['os-optics', 'plan'])\n"),
    "tests/shell_harness.py": "def run_text(text):\n    return text\n",
    "tests/test_shell_words.py": ("import shell_harness\nfrom os_optics.client.shell_words import command_line\n\n"
                                  "def test_words():\n    assert shell_harness.run_text(command_line(['a']))\n"),
    "tests/test_recovery.py": ("from shell_harness import run_text\nfrom os_optics.recovery import recover\n\n"
                               "def test_recover():\n    assert run_text(recover())\n"),
}

GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True,
                          env={**os.environ, **GIT_ENV}).stdout.strip()


def write(repo: Path, files: dict[str, str | None]) -> None:
    for name, text in files.items():
        path = repo / name
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")


def commit(repo: Path) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", "change")
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q", "-b", "main")
    write(tmp_path, REPO)
    commit(tmp_path)
    return tmp_path


def run_plan(repo: Path, *args: str, env: dict[str, str] | None = None) -> dict:
    environment = {key: value for key, value in os.environ.items()
                   if key not in {"GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "PLAN_BASE", "GITHUB_EVENT_NAME"}}
    proc = subprocess.run([sys.executable, str(SCRIPT), "plan", "--json", *args], cwd=repo, capture_output=True,
                          text=True, env={**environment, **GIT_ENV, **(env or {})}, timeout=120)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def change(repo: Path, files: dict[str, str | None] | None = None, *, rename: tuple[str, str] | None = None,
           event: str = "pull_request") -> dict:
    base = git(repo, "rev-parse", "HEAD")
    if rename:
        git(repo, "mv", *rename)
    write(repo, files or {})
    head = commit(repo)
    return run_plan(repo, "--base", base, "--head", head, "--event", event)


def modes(plan: dict) -> dict[str, str]:
    return {leg: info["mode"] for leg, info in plan["legs"].items()}


ALL_JOBS = list(ci_plan.JOBS)
FULL = {"3.11-lowest": "full", "3.14": "full"}
FOCUSED = {"3.11-lowest": "focused", "3.14": "focused"}
PRIMARY_FULL = {"3.11-lowest": "focused", "3.14": "full"}
PRIMARY_ONLY = {"3.11-lowest": "none", "3.14": "focused"}
NO_ENGINE = {"3.11-lowest": "none", "3.14": "none"}


# ------------------------------------------------------------------------------------------------------- selections


def test_prose_only_markdown_runs_nothing(repo):
    plan = change(repo, {"CONTRIBUTING.md": "# Contributing\n\nOther prose.\n",
                         "README.md": REPO["README.md"].replace("Prose.", "Better prose."),
                         "docs/engine/GUIDE.md": "# Guide\n\nOther prose.\n"})
    assert plan["selected"] == ["plan"]
    assert modes(plan) == NO_ENGINE and plan["outputs"]["engine_matrix"] == '{"include":[]}'


def test_prose_beside_an_unchanged_example_in_an_engine_page_runs_nothing(repo):
    page = "# Reference\n\nProse.\n\n```python\nfrom os_optics.leaf import leaf\n```\n\n| a | b |\n"
    write(repo, {"docs/engine/README.md": page})
    commit(repo)
    plan = change(repo, {"docs/engine/README.md": page.replace("Prose.", "Clearer prose about `leaf`.")})
    assert plan["selected"] == ["plan", "public-catalog", "engine"]  # a new code span is a name a test may check
    plan = change(repo, {"docs/engine/README.md": page.replace("Prose.", "Even clearer prose about `leaf`.")})
    assert plan["selected"] == ["plan"]


def test_what_a_program_reads_in_an_engine_page_runs_the_tests_that_read_it(repo):
    table = change(repo, {"docs/engine/GUIDE.md": "# Guide\n\nProse.\n\n| tolerance | 1e-9 |\n"})
    assert modes(table) == PRIMARY_ONLY and table["focused"] == ["tests/test_docs.py"]
    assert "docs" not in table["selected"]
    readme = change(repo, {"docs/engine/README.md": "# Engine reference\n\nSee `tests/test_mid.py`.\n"})
    assert "candidate" not in readme["selected"] and readme["focused"] == ["tests/test_docs.py"]
    # a table in the PyPI description: twine --strict renders it in the candidate
    table = change(repo, {"docs/engine/README.md": "# Engine reference\n\n| a | b |\n"})
    assert "candidate" in table["selected"]


def test_headings_links_and_pages_run_the_link_check(repo):
    heading = change(repo, {"CONTRIBUTING.md": "# Contributing to the engine\n\nProse.\n"})
    assert heading["selected"] == ["plan", "docs"]
    link = change(repo, {"CONTRIBUTING.md": "# Contributing to the engine\n\nSee [the guide](README.md).\n"})
    assert link["selected"] == ["plan", "docs"]
    added = change(repo, {"docs/en/new.md": "# New\n\nProse.\n"})
    assert added["selected"] == ["plan", "docs"]


def test_a_changed_python_example_runs_the_check_that_runs_it(repo):
    plan = change(repo, {"README.md": REPO["README.md"].replace("import os_optics", "import os_optics as o")})
    assert plan["selected"] == ["plan", "candidate"]  # check_quickstart.py runs README.md's Python block
    readme = (repo / "README.md").read_text(encoding="utf-8")
    output = change(repo, {"README.md": readme + "\n```text\nresult: 1\n```\n"})
    assert output["selected"] == ["plan"]  # printed output is not a command


def test_a_changed_command_runs_its_check_in_a_block_or_inline(repo):
    write(repo, {"tests/test_cli_run.py": ("from os_optics.cli import main\n\ndef test_run():\n"
                                           "    assert main(['project', 'run', 'p.json']) is None\n")})
    commit(repo)
    block = change(repo, {"docs/en/guide.md": "# Guide\n\n```bash\n$ os-optics project run p.json --out-dir r\n```\n"})
    assert block["focused"] == ["tests/test_cli_run.py"] and "candidate" not in block["selected"]
    inline = change(repo, {"docs/en/guide.md": "# Guide\n\nRun `os-optics project run p.json` first.\n"})
    assert inline["focused"] == ["tests/test_cli_run.py"]
    install = change(repo, {"docs/en/guide.md": "# Guide\n\nRun `uv tool install os-optics` first.\n"})
    assert install["selected"] == ["plan", "candidate"]
    script = change(repo, {"docs/en/guide.md": "# Guide\n\nRun `python scripts/check_docs.py` first.\n"})
    assert script["selected"] == ["plan", "docs"]
    unknown = change(repo, {"docs/en/guide.md": "# Guide\n\nRun `os-optics catalog list` first.\n"})
    assert unknown["selected"] == ["plan"]



def test_a_version_or_a_generated_region_a_test_reads_runs_that_test(repo):
    page = ("# Guide\n\nThe `json_api` 1.2 answers.\n\n<!-- BEGIN TABLE (generated) -->\n\n| a | b |\n\n"
            "<!-- END TABLE -->\n")
    write(repo, {"docs/engine/GUIDE.md": page})
    commit(repo)
    page = page.replace("1.2", "1.3")
    version = change(repo, {"docs/engine/GUIDE.md": page})
    assert version["focused"] == ["tests/test_docs.py"]
    region = change(repo, {"docs/engine/GUIDE.md": page.replace("| a | b |\n\n", "| a | b |\nNote.\n")})
    assert region["focused"] == ["tests/test_docs.py"]


def test_a_removed_example_and_a_deleted_page_run_their_readers(repo):
    readme = change(repo, {"README.md": REPO["README.md"].replace("```python", "```text")})
    assert readme["selected"] == ["plan", "candidate"]  # check_quickstart.py finds no Python example now
    deleted = change(repo, {"docs/engine/GUIDE.md": None})
    assert deleted["focused"] == ["tests/test_docs.py"] and "docs" in deleted["selected"]


def test_a_renamed_page_runs_only_the_link_check(repo):
    write(repo, {"tests/test_cli_run.py": ("from os_optics.cli import main\n\ndef test_run():\n"
                                           "    assert main(['project', 'run', 'p.json']) is None\n"),
                 "docs/en/guide.md": "# Guide\n\n```bash\nos-optics project run p.json\n```\n"})
    commit(repo)
    plan = change(repo, rename=("docs/en/guide.md", "docs/en/start.md"))
    assert plan["selected"] == ["plan", "docs"]


def test_wrapped_and_continued_commands_run_their_check(repo):
    write(repo, {"tests/test_cli_run.py": ("from os_optics.cli import main\n\ndef test_run():\n"
                                           "    assert main(['project', 'run', 'p.json']) is None\n"),
                 "docs/en/guide.md": "# Guide\n\n```bash\nos-optics project run p.json \\\n  --out-dir r\n```\n"})
    commit(repo)
    continued = change(repo, {"docs/en/guide.md": "# Guide\n\n```bash\nos-optics project run p.json \\\n  --out-dir s\n```\n"})
    assert continued["focused"] == ["tests/test_cli_run.py"]
    wrapped = change(repo, {"docs/en/guide.md": "# Guide\n\nRun `uv run --no-sync os-optics project run p.json`.\n"})
    assert wrapped["focused"] == ["tests/test_cli_run.py"]
    # a step named in guidance is not an example: ``pip install`` without a target, a marker run of the suite
    named = change(repo, {"docs/en/guide.md": "# Guide\n\nRun `pip install` and `pytest -m pyodide`.\n"})
    assert named["selected"] == ["plan"]
    # another package's install line is not what the candidate installs; this package with an extra is
    other = change(repo, {"docs/en/guide.md": "# Guide\n\nRun `python -m pip install os-optics-lc`.\n"})
    assert other["selected"] == ["plan"]
    extra = change(repo, {"docs/en/guide.md": '# Guide\n\nRun `python -m pip install "os-optics[protected]"`.\n'})
    assert extra["selected"] == ["plan", "candidate"]



def test_prose_in_package_data_runs_the_candidate_and_the_tests_of_its_reader(repo):
    write(repo, {"src/os_optics/leaf.py": 'HELP = "help.md"\n\ndef leaf():\n    return 1\n',
                 "src/os_optics/help.md": "# Help\n\nProse.\n"})
    commit(repo)
    plan = change(repo, {"src/os_optics/help.md": "# Help\n\nOther prose.\n"})
    assert "candidate" in plan["selected"] and "tests/test_leaf.py" in plan["focused"]

def test_a_url_in_the_pypi_description_runs_the_candidate(repo):
    readme = REPO["docs/engine/README.md"] + "\nSource: https://github.com/example/other\n"
    plan = change(repo, {"docs/engine/README.md": readme})
    assert "candidate" in plan["selected"]  # check_dist.py reads the repositories a shipped page names

#: The quick files of the miniature (one unmeasured test each): the baseline of any change to the package.
QUICK = ["tests/test_recovery.py", "tests/test_shell_words.py"]


def test_a_leaf_module_runs_its_tests_and_the_baseline_and_the_floor_leg_only_the_baseline(repo):
    plan = change(repo, {"src/os_optics/leaf.py": "def leaf():\n    return 1  # same\n"})
    assert modes(plan) == FOCUSED
    # directly, through a helper and another module, the test that reads every source file, and the quick files
    assert plan["focused"] == sorted(["tests/test_leaf.py", "tests/test_mid.py", "tests/test_scan.py", *QUICK])
    assert plan["floor"] == QUICK
    assert plan["selected"] == ["plan", "public-catalog", "engine", "repository"]
    outputs = plan["outputs"]
    assert outputs["engine_tests"].split() == plan["focused"] and outputs["engine_floor_tests"].split() == QUICK
    assert outputs["engine_markers"] == "not pyodide and not install"
    matrix = json.loads(outputs["engine_matrix"])["include"]
    assert {(entry["python"], entry["scope"], entry["shard"], entry["total"]) for entry in matrix} == {
        ("3.11-lowest", "focused", 1, 1), ("3.14", "focused", 1, 1)}


def test_a_module_most_of_the_suite_imports_directly_runs_the_whole_suite_on_the_primary_leg(repo):
    # core.py is not on the shared-core list: test_core (through the package's re-export) and test_big import it
    plan = change(repo, {"src/os_optics/core.py": REPO["src/os_optics/core.py"] + "# more\n"})
    assert modes(plan) == PRIMARY_FULL and plan["floor"] == QUICK
    matrix = json.loads(plan["outputs"]["engine_matrix"])["include"]
    assert [entry["scope"] for entry in matrix if entry["python"] == "3.14"] == ["full"] * 10
    assert plan["outputs"]["engine_tests"] == ""
    assert plan["outputs"]["engine_markers"] == "not pyodide and not install"  # the floor leg's: a full leg has none
    # in the parity closure, not the browser JSON interface: the reduced parity on one shard
    assert "engine-pyodide" in plan["selected"] and plan["outputs"]["pyodide_tests"]
    assert json.loads(plan["outputs"]["pyodide_matrix"])["include"] == [{"shard": 1, "total": 1}]


def test_the_importers_of_a_module_are_taken_nearest_first_and_the_direct_ones_always():
    def plan_with(direct: float, far: float) -> ci_plan.Plan:
        weights = {"tests/test_direct.py": direct, "tests/test_far.py": far, "tests/test_rest.py": 10_000.0}
        return ci_plan.plan_changes([("M", "src/os_optics/part.py")], ci_plan.Tree.from_files({
            "src/os_optics/__init__.py": "", "src/os_optics/part.py": "part = 1\n",
            "src/os_optics/hub.py": "from .part import part\n",
            "tests/test_direct.py": "from os_optics.part import part\n\ndef test_direct():\n    assert part\n",
            "tests/test_far.py": "from os_optics.hub import part\n\ndef test_far():\n    assert part\n",
            "tests/test_rest.py": "def test_rest():\n    pass\n", ci_plan.WEIGHTS: json.dumps(weights)}))

    assert plan_with(100, 100).focused == ["tests/test_direct.py", "tests/test_far.py"]
    cut = plan_with(100, 2 * ci_plan.NEAR_SECONDS)
    assert cut.focused == ["tests/test_direct.py"]
    reason = dict(cut.reasons)["src/os_optics/part.py"]
    assert "1 test file(s) that reach it from further away are not selected" in reason
    assert plan_with(2 * ci_plan.NEAR_SECONDS, 100).focused == ["tests/test_direct.py"]


def test_a_module_only_a_hub_imports_runs_its_named_tests_and_the_cheapest_nearest_ones():
    # assembly_plan/bom.py is imported by its package alone, and most tests of the package together exceed the budget
    names = {"test_part_orders": 30, "test_cheap": 20, "test_costly": 2 * ci_plan.NEAR_SECONDS, "test_apart": 25}
    tests = {f"tests/{name}.py": f"from os_optics.hub import part\n\ndef {name}():\n    assert part\n"
             for name in names}
    tests["tests/test_apart.py"] = "def test_apart():\n    pass\n"  # "part" within another word, and no importer
    plan = ci_plan.plan_changes([("M", "src/os_optics/part.py")], ci_plan.Tree.from_files({
        "src/os_optics/__init__.py": "", "src/os_optics/part.py": "part = 1\n",
        "src/os_optics/hub.py": "from .part import part\n", **tests, "tests/test_rest.py": "def test_rest():\n    pass\n",
        ci_plan.WEIGHTS: json.dumps({f"tests/{name}.py": cost for name, cost in names.items()}
                                    | {"tests/test_rest.py": 10_000})}))
    assert plan.focused == ["tests/test_cheap.py", "tests/test_part_orders.py"]


@pytest.fixture(scope="module")
def this_repository():
    """The plan of a modified module of this repository; one import index serves every module (it takes seconds)."""
    root = str(SCRIPT.parents[2])
    head = ci_plan.resolve("HEAD", root, fetch=False)
    tree = ci_plan.git_tree(head, head, root)
    index = ci_plan.Index(tree)

    def plan(module: str) -> ci_plan.Plan:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ci_plan, "Index", lambda *args: index)
            return ci_plan.plan_changes([("M", f"src/os_optics/{module}")], tree)

    return plan


def test_every_numerical_module_is_in_the_shared_core_or_in_a_physics_domain():
    source = SCRIPT.parents[2] / "src" / "os_optics"
    prefixes = tuple(prefix for _, domain, _ in ci_plan.DOMAINS for prefix in domain)
    numerical = [path.relative_to(source.parents[1]).as_posix() for package in (
        "optics", "math", "scene", "validation", "results", "diffraction", "evaluation", "network", "control", "layout",
        "optical_solids") for path in (source / package).rglob("*.py") if path.name != "__init__.py"]
    assert not [p for p in numerical if not ci_plan._under(p, ci_plan.SHARED_CORE) and not p.startswith(prefixes)]


@pytest.mark.parametrize("module", ["_vendor/shared_contracts/optical_design/source.py", "contracts/optics.py",
                                    "local/lowering.py", "validation/pipeline.py", "optics/surfaces/sag.py"])
def test_contract_models_and_the_path_of_every_project_run_everything(this_repository, module):
    plan = this_repository(module)
    assert {info["mode"] for info in plan.legs.values()} == {"full"}
    assert {"engine-pyodide", "evaluation"} <= set(plan.selected) and not plan.pyodide_reduced


@pytest.mark.parametrize("module, test", [
    ("assembly_plan/bom.py", "test_plan_bom"), ("cli_prescription.py", "test_prescription_import"),
    ("cli_native.py", "test_native_library"), ("cli_assembly_plan.py", "test_assembly_plan_journey"),
    ("cli_project.py", "test_project_configurations"), ("optical_view/solids.py", "test_optical_solids_bodies"),
    ("local/sample_emission.py", "test_weak_signal_chain"), ("optics/polarization/faraday.py", "test_faraday_rotator"), ("results/modulator_field.py", "test_modulator_system")])
def test_modules_of_this_repository_behind_a_hub_run_the_tests_written_for_them(this_repository, module, test):
    plan = this_repository(module)
    assert plan.legs[ci_plan.PRIMARY]["mode"] == "full" or f"tests/{test}.py" in plan.focused


@pytest.mark.parametrize("module, test", [
    ("optics/polarization/faraday.py", "test_faraday_rotator"),
    ("results/dark_cells.py", "test_sensor_imaging_search"),
    ("validation/lens_bodies.py", "test_exposure_bound_references"),
    ("validation/stopped_light.py", "test_stopped_light_reach"),
])
def test_a_physics_module_runs_the_tests_of_its_domain_that_enter_through_a_hub(module, test):
    source, target = f"src/os_optics/{module}", f"tests/{test}.py"
    files = {**SMALL, source: "def compute():\n    return 1\n",
             target: "def test_cli_run():\n    pass\n",
             ci_plan.WEIGHTS: json.dumps({**json.loads(SMALL[ci_plan.WEIGHTS]), target: 9})}
    tree = ci_plan.Tree.from_files(files)
    assert target in ci_plan.plan_changes([("M", source)], tree).focused
    assert target not in ci_plan.plan_changes([("M", "src/os_optics/other.py")], tree).focused


def test_the_anchors_and_domains_name_tests_and_sources_of_this_repository():
    root = SCRIPT.parents[2]
    tests = [path.name for path in (root / "tests").glob("test_*.py")]
    sources = [path.relative_to(root).as_posix() for path in (root / "src").rglob("*.py")]
    assert not [path for path in ci_plan.ANCHOR_TESTS if not (root / path).is_file()]
    for name, prefixes, pattern in ci_plan.DOMAINS:
        assert any(re.search(pattern, test) for test in tests), name
        assert not [p for p in prefixes if not any(source.startswith(p) for source in sources)], name
    for path in (*ci_plan.SHARED_CORE, *ci_plan.EVALUATION_INPUTS, *ci_plan.BROWSER_INTERFACE):
        assert (root / path).exists(), path


def test_a_shared_core_file_runs_both_legs_in_full_with_pyodide_and_evaluation(repo):
    plan = change(repo, {"src/os_optics/config.py": "TOLERANCE = 1e-10\n"})
    assert modes(plan) == FULL
    assert {"engine", "engine-pyodide", "evaluation", "public-catalog"} <= set(plan["selected"])
    assert plan["outputs"]["pyodide_tests"] == "" and not plan["pyodide_reduced"]
    assert len(json.loads(plan["outputs"]["pyodide_matrix"])["include"]) == ci_plan.PYODIDE_SHARDS
    assert "candidate" not in plan["selected"]
    version = change(repo, {"src/os_optics/_version.py": '__version__ = "1.1"\n'})
    assert modes(version) == FULL and "candidate" in version["selected"]


def test_only_a_pull_request_runs_the_evaluation_comparison(repo):
    for number, event in enumerate(("push", "workflow_dispatch", "schedule")):
        plan = change(repo, {"src/os_optics/config.py": f"TOLERANCE = 1e-1{number}\n"}, event=event)
        assert modes(plan) == FULL and "evaluation" not in plan["selected"]


def test_a_renamed_module_runs_the_importers_of_its_old_name_the_docs_and_the_candidate(repo):
    plan = change(repo, rename=("src/os_optics/leaf.py", "src/os_optics/leaf_renamed.py"))
    assert {"tests/test_leaf.py", "tests/test_mid.py"} <= set(plan["focused"])
    assert {"docs", "candidate", "engine", "repository"} <= set(plan["selected"])


def test_a_deleted_module_runs_its_importers(repo):
    plan = change(repo, {"src/os_optics/mid.py": None})
    assert {"tests/test_mid.py"} <= set(plan["focused"]) and "tests/test_leaf.py" not in plan["focused"]
    assert {"docs", "candidate"} <= set(plan["selected"])


def test_a_deleted_test_file_runs_no_engine_tests(repo):
    plan = change(repo, {"tests/test_fixture.py": None})
    assert modes(plan) == NO_ENGINE
    assert plan["selected"] == ["plan", "repository", "docs"]


def test_a_changed_test_file_runs_itself_and_its_marked_jobs(repo):
    plan = change(repo, {"tests/test_leaf.py": REPO["tests/test_leaf.py"] + "\ndef test_more():\n    pass\n"})
    assert modes(plan) == FOCUSED and plan["floor"] == ["tests/test_leaf.py"]
    assert plan["focused"] == ["tests/test_leaf.py"] and plan["selected"] == ["plan", "public-catalog", "engine",
                                                                               "repository"]
    marked = change(repo, {"tests/test_packaging_and_pyodide.py": REPO["tests/test_packaging_and_pyodide.py"] + "\n"})
    assert "engine-pyodide" in marked["selected"] and marked["engine_markers"] == "not pyodide"
    browser = change(repo, {"tests/test_viewer_browser_pose.py": REPO["tests/test_viewer_browser_pose.py"] + "\n"})
    assert "engine-browser" in browser["selected"]
    assert modes(browser) == NO_ENGINE  # the engine legs skip the real-browser test


def test_a_fixture_runs_the_tests_that_name_it_or_its_directory(repo):
    plan = change(repo, {"tests/fixtures/designs/one.json": '{"a": 1}\n'})
    assert plan["focused"] == ["tests/test_fixture.py"] and modes(plan) == PRIMARY_ONLY
    added = change(repo, {"tests/fixtures/designs/two.json": "{}\n"})
    assert added["focused"] == ["tests/test_fixture.py"]


def test_a_file_nobody_names_runs_the_whole_suite(repo):
    plan = change(repo, {"tests/fixtures/orphan.bin": "y\n"})
    assert modes(plan) == FULL and "engine-pyodide" in plan["selected"]


def test_the_candidate_smoke_fixture_and_package_data_run_the_candidate(repo):
    fixture = change(repo, {"tests/fixtures/catalog/candidate.json": '{"b": 2}\n'})
    assert "candidate" in fixture["selected"]
    asset = change(repo, {"src/os_optics/viewer/assets/index.html": "<html><body></body></html>\n"})
    assert {"candidate", "engine-browser"} <= set(asset["selected"])


def test_a_file_outside_the_package_and_the_tests_runs_what_names_it(repo):
    # an image the guides link to: no code names it and no distribution holds it
    plan = change(repo, {"docs/images/layout.png": "png\n"})
    assert plan["selected"] == ["plan", "docs"]
    # a data file a test reads by name: that test
    write(repo, {"tests/test_table.py": "TABLE = 'data/table.bin'\n\ndef test_table():\n    pass\n"})
    commit(repo)
    plan = change(repo, {"data/table.bin": "x\n"})
    assert plan["focused"] == ["tests/test_table.py"]


def test_a_document_named_in_a_package_docstring_does_not_run_the_package_s_tests(repo):
    write(repo, {"src/os_optics/config.py": '"""Tolerances; see docs/engine/GUIDE.md."""\nTOLERANCE = 1e-9\n'})
    commit(repo)
    plan = change(repo, {"docs/engine/GUIDE.md": "# Guide\n\nProse.\n\n| tolerance | 1e-9 |\n"})
    assert plan["focused"] == ["tests/test_docs.py"]
    assert "engine-pyodide" not in plan["selected"]


def test_a_test_reading_a_fixture_that_names_a_module_runs_for_that_module_s_imports(repo):
    write(repo, {"tests/fixtures/closure.json": '{"module": "os_optics.mid"}\n',
                 "tests/test_closure.py": ("import json\nfrom pathlib import Path\n"
                                           "SPEC = json.loads((Path(__file__).parent / 'fixtures' / 'closure.json')"
                                           ".read_text())\n\ndef test_closure():\n    pass\n")})
    commit(repo)
    plan = change(repo, {"src/os_optics/leaf.py": "def leaf():\n    return 2\n"})
    assert "tests/test_closure.py" in plan["focused"]


def test_the_workflow_and_the_planner_run_everything(repo):
    plan = change(repo, {".github/workflows/ci.yml": "jobs: {changed: 1}\n"})
    assert plan["selected"] == ALL_JOBS and modes(plan) == FULL
    assert plan["outputs"]["engine_markers"] == "not pyodide"
    assert plan["outputs"]["windows"] == "true" and plan["outputs"]["windows_tests"] == WINDOWS_TESTS


# ----------------------------------------------------------------------------------------------------- Windows job

WINDOWS_TESTS = " ".join(ci_plan.WINDOWS_TESTS)


def runs_windows(plan: dict) -> bool:
    outputs = plan["outputs"]
    assert (outputs["windows"] == "true") == ("windows" in plan["selected"])
    if outputs["windows"] == "true":
        assert outputs["windows_tests"].startswith(WINDOWS_TESTS)
    else:
        assert outputs["windows_tests"] == ""
    return outputs["windows"] == "true"


def test_the_printed_command_module_and_every_module_that_prints_with_it_run_the_windows_job(repo):
    assert runs_windows(change(repo, {"src/os_optics/client/shell_words.py": "def command_line(words):\n    return 1\n"}))
    assert runs_windows(change(repo, {"src/os_optics/recovery.py": REPO["src/os_optics/recovery.py"] + "# more\n"}))
    assert runs_windows(change(repo, {"src/os_optics/client/credentials.py": "from . import shell_words\n# more\n"}))
    # a new printer is found by its import, and so is a printer that is removed
    added = change(repo, {"src/os_optics/orders.py": "from os_optics.client.shell_words import command_line\n"})
    assert runs_windows(added)
    assert runs_windows(change(repo, {"src/os_optics/orders.py": None}))


def test_the_review_output_modules_run_the_windows_job(repo):
    assert runs_windows(change(repo, {"src/os_optics/client/bom_review.py": "def review():\n    return []\n"}))
    assert runs_windows(change(repo, {"src/os_optics/output_files.py": "def write(path, text):\n    return text\n"}))


def test_the_shell_harness_and_the_tests_that_use_it_run_the_windows_job(repo):
    assert runs_windows(change(repo, {"tests/shell_harness.py": "def run_text(text):\n    return text or 1\n"}))
    assert runs_windows(change(repo, {"tests/test_recovery.py": REPO["tests/test_recovery.py"] + "# more\n"}))
    assert runs_windows(change(repo, {"tests/test_shell_words.py": REPO["tests/test_shell_words.py"] + "# more\n"}))
    # a test the Windows job runs by name, without the harness
    assert runs_windows(change(repo, {"tests/test_bom_quote_cli.py": "def test_quote():\n    pass\n"}))


def test_a_changed_harness_test_runs_on_windows_and_helpers_of_the_windows_tests_run_the_job(repo):
    # a test that runs commands through the harness is run there too, not only the fixed list
    plan = change(repo, {"tests/test_recovery.py": REPO["tests/test_recovery.py"] + "# more\n"})
    assert runs_windows(plan) and plan["outputs"]["windows_tests"] == WINDOWS_TESTS + " tests/test_recovery.py"
    listed = change(repo, {"tests/test_shell_words.py": REPO["tests/test_shell_words.py"] + "# more\n"})
    assert listed["outputs"]["windows_tests"] == WINDOWS_TESTS
    # a helper module the Windows tests import, and the conftest pytest loads for them
    write(repo, {"tests/stub_server.py": "def serve():\n    return 1\n",
                 "tests/test_shell_words.py": "import shell_harness\nfrom stub_server import serve\n\n"
                                              "def test_words():\n    assert serve()\n"})
    commit(repo)
    assert runs_windows(change(repo, {"tests/stub_server.py": "def serve():\n    return 2\n"}))
    assert runs_windows(change(repo, {"tests/conftest.py": REPO["tests/conftest.py"] + "# more\n"}))
    # a helper only other tests import does not
    assert not runs_windows(change(repo, {"tests/helpers.py": REPO["tests/helpers.py"] + "# more\n"}))


def test_a_printer_that_stops_using_the_printed_command_module_runs_the_windows_job(repo):
    assert runs_windows(change(repo, {"src/os_optics/recovery.py": "def recover():\n    return 'os-optics plan'\n"}))


def test_other_changes_do_not_run_the_windows_job(repo):
    leaf = change(repo, {"src/os_optics/leaf.py": "def leaf():\n    return 2\n"})
    assert not runs_windows(leaf) and leaf["outputs"]["engine"] == "true"
    core = change(repo, {"src/os_optics/core.py": REPO["src/os_optics/core.py"] + "# more\n"})
    assert not runs_windows(core) and modes(core) == PRIMARY_FULL  # even a module that runs the whole suite
    shared = change(repo, {"src/os_optics/config.py": "TOLERANCE = 1e-10\n"})
    assert not runs_windows(shared) and modes(shared) == FULL
    assert not runs_windows(change(repo, {"tests/test_leaf.py": REPO["tests/test_leaf.py"] + "# more\n"}))
    assert not runs_windows(change(repo, {"uv.lock": "version = 2\n"}))
    assert not runs_windows(change(repo, {"pyproject.toml": PYPROJECT.replace('["numpy>=2"]', '["numpy>=2.1"]')}))
    assert not runs_windows(change(repo, {"pyproject.toml": "[project\n"}))  # does not parse: everything else
    prose = change(repo, {"CONTRIBUTING.md": "# Contributing\n\nShells on Windows.\n"})
    assert not runs_windows(prose) and prose["selected"] == ["plan"]
    heading = change(repo, {"CONTRIBUTING.md": "# Contributing on Windows\n\nShells on Windows.\n"})
    assert not runs_windows(heading) and heading["selected"] == ["plan", "docs"]


def test_the_windows_tests_name_test_files_and_tests_of_this_repository():
    # the Windows job refuses an entry of another form, and pytest fails on a file or test that does not exist
    root = SCRIPT.parents[2]
    for entry in ci_plan.WINDOWS_TESTS:
        path, _, name = entry.partition("::")
        assert ci_plan.TEST_FILE.match(path), entry
        text = (root / path).read_text(encoding="utf-8")
        assert not name or f"def {name}(" in text, entry


def test_the_lock_runs_every_job_that_installs_from_it(repo):
    # both legs run ``uv sync --locked`` (the oldest one then lowers only the direct dependency floors)
    plan = change(repo, {"uv.lock": "version = 2\n"})
    assert modes(plan) == FULL
    assert {"evaluation", "repository", "engine", "engine-pyodide", "engine-browser"} <= set(plan["selected"])
    assert "candidate" not in plan["selected"]


def test_pyproject_dependencies_and_metadata_select_differently(repo):
    bumped = PYPROJECT.replace('["numpy>=2"]', '["numpy>=2.1"]')
    dependencies = change(repo, {"pyproject.toml": bumped})
    assert modes(dependencies) == FULL
    assert {"engine-pyodide", "candidate", "evaluation"} <= set(dependencies["selected"])
    described = bumped.replace("a small engine", "a smaller engine")
    shown = change(repo, {"pyproject.toml": described})  # what an index shows: the built metadata only
    assert shown["selected"] == ["plan", "candidate"]
    classified = change(repo, {"pyproject.toml": described.replace(
        'requires-python', 'classifiers = ["Programming Language :: Python :: 3.14"]\nrequires-python')})
    assert classified["selected"] == ["plan", "candidate"] and "engine-pyodide" not in classified["selected"]
    entry = described.replace('os-optics = "os_optics.cli:main"', 'os-optics = "os_optics.cli:run"')
    metadata = change(repo, {"pyproject.toml": entry})
    assert modes(metadata) == FOCUSED and "candidate" in metadata["selected"]
    assert set(metadata["focused"]) == {"tests/test_install.py", "tests/test_packaging_and_pyodide.py"}
    assert metadata["engine_markers"] == "not pyodide"
    assert "evaluation" not in metadata["selected"] and "engine-pyodide" not in metadata["selected"]
    ruff = change(repo, {"pyproject.toml": entry.replace("line-length = 120", "line-length = 100")})
    assert ruff["selected"] == ["plan", "repository"]


def test_no_base_or_an_unknown_base_selects_everything(repo):
    head = git(repo, "rev-parse", "HEAD")
    for base in ("", "0" * 40, "1234567890abcdef1234567890abcdef12345678"):
        plan = run_plan(repo, "--base", base, "--head", head)
        assert plan["selected"] == ALL_JOBS and plan["everything"] and modes(plan) == FULL
    pushed = run_plan(repo, "--head", head, env={"PLAN_BASE": "0" * 40, "GITHUB_EVENT_NAME": "push"})
    assert pushed["selected"] == [job for job in ALL_JOBS if job != "evaluation"]


def test_the_github_outputs_are_written(repo, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    base = git(repo, "rev-parse", "HEAD")
    write(repo, {"src/os_optics/leaf.py": "def leaf():\n    return 1  # same\n"})
    head = commit(repo)
    run_plan(repo, "--base", base, "--head", head, env={"GITHUB_OUTPUT": str(out / "o"),
                                                        "GITHUB_STEP_SUMMARY": str(out / "s")})
    outputs = dict(line.split("=", 1) for line in (out / "o").read_text(encoding="utf-8").splitlines())
    assert set(outputs) == {"selected", "public_catalog", "engine", "pyodide", "browser", "repository", "candidate",
                            "evaluation", "windows", "docs", "engine_matrix", "engine_tests", "engine_floor_tests",
                            "engine_markers", "pyodide_matrix", "pyodide_tests", "windows_tests"}
    assert json.loads(outputs["selected"]) == ["plan", "public-catalog", "engine", "repository"]
    assert outputs["engine"] == "true" and outputs["docs"] == "false"
    assert (out / "s").read_text(encoding="utf-8").strip()


def test_focused_shards_follow_the_measured_seconds():
    tests = {f"tests/test_{index}.py": f"def test_{index}():\n    pass\n" for index in range(12)}
    weights = {name: 200.0 for name in tests} | {"tests/test_other.py": 10_000.0}
    files = {**tests, "tests/test_other.py": "def test_x():\n    pass\n",
             ".github/ci-shard-weights/engine.json": json.dumps(weights)}
    plan = ci_plan.plan_changes([("M", name) for name in list(tests)[:4]], ci_plan.Tree.from_files(files))
    assert {leg: info["shards"] for leg, info in plan.legs.items()} == {"3.11-lowest": 4, "3.14": 4}  # 800 s / 240 s
    one = ci_plan.plan_changes([("M", "tests/test_0.py")], ci_plan.Tree.from_files(files))
    assert one.legs["3.14"] == {"mode": "focused", "shards": 1}


def test_a_changed_file_whose_imports_cannot_be_read_runs_the_whole_suite():
    files = {"tests/test_a.py": "def test_a(:\n", "tests/test_b.py": "def test_b():\n    pass\n",
             "tests/test_c.py": "def test_c():\n    pass\n"}
    broken = ci_plan.plan_changes([("M", "tests/test_a.py")], ci_plan.Tree.from_files(files))
    assert set(broken.legs["3.14"].values()) == {"full", 10}
    other = ci_plan.plan_changes([("M", "tests/test_b.py")], ci_plan.Tree.from_files(files))
    assert other.legs["3.14"] == {"mode": "focused", "shards": 1} and other.focused == ["tests/test_b.py"]


#: A second miniature for the pure planner: enough tests that a few of them stay under half the suite.
SMALL = {
    "src/os_optics/__init__.py": "",
    "src/os_optics/leaf.py": 'DATA = "data.json"\n\ndef leaf():\n    return 1\n',
    "src/os_optics/data.json": "{}\n",
    "src/os_optics/other.py": "def other():\n    return 2\n",
    "tests/test_leaf.py": "from os_optics.leaf import leaf\n\ndef test_leaf():\n    assert leaf()\n",
    **{f"tests/test_filler_{index}.py": f"def test_filler_{index}():\n    pass\n" for index in range(20)},
    ci_plan.WEIGHTS: json.dumps({f"tests/test_filler_{index}.py": 5 for index in range(20)}),
}


def small_plan(changes: list[tuple[str, str]], extra: dict[str, str]) -> ci_plan.Plan:
    return ci_plan.plan_changes(changes, ci_plan.Tree.from_files({**SMALL, **extra}))


def test_a_module_of_a_directory_a_test_puts_on_the_import_path_runs_that_test():
    # tests/test_docs_in_sync.py: sys.path.insert(0, str(ROOT / "docs" / "engine")); import generate_docs
    plan = small_plan([("M", "docs/engine/generate_docs.py")], {
        "docs/engine/generate_docs.py": "def render(text):\n    return text\n",
        "tests/test_sync.py": ("import sys\nfrom pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\n"
                               "sys.path.insert(0, str(ROOT / 'docs' / 'engine'))\nimport generate_docs\n\n"
                               "def test_sync():\n    assert generate_docs.render('a') == 'a'\n")})
    assert plan.focused == ["tests/test_sync.py"]


def test_a_module_imported_by_code_a_test_runs_in_another_interpreter_runs_that_test():
    script = ('SCRIPT = "import sys; from os_optics.leaf import leaf; print(leaf())"\n\n'
              "def test_child():\n    assert SCRIPT\n")
    plan = small_plan([("M", "src/os_optics/leaf.py")], {"tests/test_child.py": script})
    assert {"tests/test_child.py", "tests/test_leaf.py"} <= set(plan.focused)


def test_a_module_imported_by_the_code_blocks_of_a_page_a_test_runs_runs_that_test():
    # tests/test_readme_examples.py executes every ```python block of docs/engine/README.md
    page = "# Engine\n\n```python\nfrom os_optics import other as o\nprint(o.other())\n```\n"
    runner = ("import re\nfrom pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\n"
              "BLOCKS = re.findall('```python', (ROOT / 'docs' / 'engine' / 'README.md').read_text())\n\n"
              "def test_blocks():\n    assert BLOCKS\n")
    plan = small_plan([("M", "src/os_optics/other.py")],
                      {"docs/engine/README.md": page, "tests/test_blocks.py": runner})
    assert "tests/test_blocks.py" in plan.focused


def test_a_test_that_scans_the_built_wheel_runs_for_every_packaged_file():
    wheel = ("import subprocess, sys\n\ndef test_wheel_is_clean(tmp_path):\n"
             "    subprocess.run([sys.executable, '-m', 'build', '--wheel', '--outdir', str(tmp_path), '.'])\n")
    module = small_plan([("M", "src/os_optics/other.py")], {"tests/test_wheel_scan.py": wheel})
    assert "tests/test_wheel_scan.py" in module.focused
    data = small_plan([("M", "src/os_optics/data.json")], {"tests/test_wheel_scan.py": wheel})
    assert {"tests/test_wheel_scan.py", "tests/test_leaf.py"} <= set(data.focused)  # and the reader of its name
    assert "candidate" in data.selected


def test_a_licence_file_runs_its_readers_with_the_install_tests_and_the_tooling_tests():
    reader = ("import pytest\nfrom pathlib import Path\npytestmark = pytest.mark.install\n"
              "ROOT = Path(__file__).resolve().parents[1]\n\n"
              "def test_licence():\n    assert (ROOT / 'LICENSE').read_text().startswith('MIT')\n")
    tooling = ("from pathlib import Path\nROOT = Path(__file__).resolve().parents[2]\n\n"
               "def test_dist():\n    assert (ROOT / 'LICENSE').read_bytes()\n")
    plan = small_plan([("M", "LICENSE")], {"LICENSE": "MIT\n", "tests/test_licence.py": reader,
                                           "scripts/tests/test_tools.py": tooling})
    assert "tests/test_licence.py" in plan.focused and plan.markers == "not pyodide"
    assert {"candidate", "repository", "engine"} <= set(plan.selected)


def test_a_focused_file_whose_every_test_is_install_marked_is_left_out_without_install_tests():
    # pytest exits 5 on a shard that collects nothing: such a file must not reach a shard that deselects install
    helper = "def make():\n    return 1\n"
    decorated = ("import pytest\nfrom helper import make\n\n@pytest.mark.install\ndef test_wheel():\n"
                 "    assert make()\n\n@pytest.mark.install\ndef test_sdist():\n    assert make()\n")
    plain = "from helper import make\n\ndef test_plain():\n    assert make()\n"
    files = {"tests/helper.py": helper, "tests/test_decorated.py": decorated, "tests/test_plain.py": plain}
    plan = small_plan([("M", "tests/helper.py")], files)
    assert plan.focused == ["tests/test_plain.py"] and plan.markers == "not pyodide and not install"
    changed = small_plan([("M", "tests/test_decorated.py")], files)
    assert changed.focused == ["tests/test_decorated.py"] and changed.markers == "not pyodide"


def test_an_added_module_runs_the_tests_that_list_the_modules_of_its_package():
    # tests/test_evaluation_plan.py: pkgutil.iter_modules(package.__path__) == {"capabilities", "plan", "state"}
    package = {"src/os_optics/kit/__init__.py": "from .one import one\n", "src/os_optics/kit/one.py": "one = 1\n"}
    by_path = ("import pkgutil\nimport os_optics.kit as package\n\ndef test_modules():\n"
               "    assert {m.name for m in pkgutil.iter_modules(package.__path__)} == {'one'}\n")
    by_name = ("import importlib\n\ndef test_each(name='one'):\n"
               "    assert importlib.import_module(f'os_optics.kit.{name}')\n")
    plan = small_plan([("A", "src/os_optics/kit/two.py")], {**package, "src/os_optics/kit/two.py": "two = 2\n",
                                                            "tests/test_by_path.py": by_path,
                                                            "tests/test_by_name.py": by_name})
    assert {"tests/test_by_path.py", "tests/test_by_name.py"} <= set(plan.focused)


def test_a_test_that_lists_a_directory_beside_it_by_a_one_part_name_runs_for_its_files():
    # tests/test_modulator_contracts.py: FIXTURES = Path(__file__).parent / "fixtures"; FIXTURES.rglob("*.json")
    lister = ("from pathlib import Path\nFIXTURES = Path(__file__).parent / 'fixtures'\n\n"
              "def test_every_fixture():\n    assert all(p.read_text() for p in FIXTURES.rglob('*.json'))\n")
    reader = "def test_named():\n    assert 'designs/one.json'\n"
    files = {"tests/test_lister.py": lister, "tests/test_named.py": reader, "tests/fixtures/designs/one.json": "{}",
             "tests/fixtures/orphan.json": "{}"}
    named = small_plan([("M", "tests/fixtures/designs/one.json")], files)
    assert named.focused == ["tests/test_lister.py", "tests/test_named.py"]
    # the broad listing does not stand in for a reader by name: a file nobody names still runs everything
    orphan = small_plan([("M", "tests/fixtures/orphan.json")], files)
    assert orphan.legs["3.14"]["mode"] == "full"


def test_the_suites_own_setup_and_pytest_configuration_run_the_real_browser_tests(repo):
    conftest = change(repo, {"tests/conftest.py": REPO["tests/conftest.py"] + "# more\n"})
    assert modes(conftest) == FULL and "engine-browser" in conftest["selected"]
    configured = change(repo, {"pyproject.toml": PYPROJECT.replace('testpaths = ["tests"]',
                                                                   'testpaths = ["tests"]\naddopts = "-ra"')})
    assert modes(configured) == FULL and "engine-browser" in configured["selected"]
    core = change(repo, {"src/os_optics/config.py": "TOLERANCE = 1e-11\n"})
    assert "engine-browser" not in core["selected"]  # a source file reaches the browser only from the viewer


def test_a_directory_in_the_head_tree_is_not_read_as_a_file(repo):
    head = git(repo, "rev-parse", "HEAD")
    blobs = ci_plan._CatFile(head, str(repo)).many(["tests", "pyproject.toml", "missing.txt", "uv.lock"])
    assert blobs == {"tests": None, "pyproject.toml": PYPROJECT, "missing.txt": None, "uv.lock": REPO["uv.lock"]}


def test_an_output_value_with_a_line_break_uses_the_delimited_form():
    text = ci_plan.github_outputs({"plain": "a b", "lines": "one\ntwo"})
    lines = text.splitlines()
    assert lines[0] == "plain=a b"
    assert lines[1].startswith("lines<<") and lines[2:4] == ["one", "two"] and lines[4] == lines[1].split("<<", 1)[1]


def test_a_failing_git_command_selects_everything(repo, monkeypatch, capsys):
    base = git(repo, "rev-parse", "HEAD")
    write(repo, {"src/os_optics/leaf.py": "def leaf():\n    return 2\n"})
    head = commit(repo)

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(128, ["git", "diff", "--name-status"])

    monkeypatch.chdir(repo)
    monkeypatch.setattr(ci_plan, "git_changes", fail)
    for name in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "PLAN_BASE", "GITHUB_EVENT_NAME"):
        monkeypatch.delenv(name, raising=False)
    assert ci_plan.main(["plan", "--base", base, "--head", head, "--json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["everything"] and plan["selected"] == ALL_JOBS


# ---------------------------------------------------------------------------------------------------------- landing


def merged(repo: Path, *, stale: bool = False, edited: bool = False) -> tuple[str, str, str]:
    """main, a topic head and their merge; ``stale``: main moved after the topic left it; ``edited``: the merge commit
    changes a file of its own."""
    git(repo, "checkout", "-q", "-b", "topic")
    write(repo, {"src/os_optics/config.py": "TOLERANCE = 1e-10\n"})
    topic = commit(repo)
    git(repo, "checkout", "-q", "main")
    if stale:
        write(repo, {"docs/engine/GUIDE.md": "# Guide\n\nMore prose.\n"})
        commit(repo)
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "merge", "-q", "--no-ff", "--no-commit", "topic")
    if edited:
        write(repo, {"src/os_optics/leaf.py": "def leaf():\n    return 3\n"})
    return base, topic, commit(repo)


def test_a_merge_of_the_tree_its_pull_request_passed_with_is_proven(repo):
    base, topic, head = merged(repo)
    asked = []
    assert ci_plan.landing_proof(base, head, lambda sha: asked.append(sha) or {7}, str(repo)) == topic
    assert asked == [topic]
    assert ci_plan.landing_proof(base, head, lambda sha: set(), str(repo)) is None  # no passed run
    assert ci_plan.landing_proof(topic, head, lambda sha: {7}, str(repo)) is None  # another base than the push's
    assert ci_plan.landing_proof(base, topic, lambda sha: {7}, str(repo)) is None  # not a merge

    def unreadable(sha):
        raise OSError("HTTP 403")
    assert ci_plan.landing_proof(base, head, unreadable, str(repo)) is None


@pytest.mark.parametrize("kind", ["stale", "edited"])
def test_a_merge_of_a_tree_the_pull_request_did_not_test_is_not_proven(repo, kind):
    base, _, head = merged(repo, **{kind: True})
    assert ci_plan.landing_proof(base, head, lambda sha: {7}, str(repo)) is None


def test_only_one_run_against_main_with_both_checks_passed_is_a_passed_suite(monkeypatch):
    def run(name, suite, conclusion="success", app="github-actions"):
        return {"name": name, "conclusion": conclusion, "app": {"slug": app}, "check_suite": {"id": suite}}

    runs = {"plan": [run("plan", 1), run("plan", 2), run("plan", 4, app="other")],
            "CI result": [run("CI result", 1), run("CI result", 2, "failure"), run("CI result", 3),
                          run("CI result", 4)]}

    def answer(request, timeout):
        name = "plan" if "check_name=plan" in request.full_url else "CI result"
        return io.BytesIO(json.dumps({"check_runs": runs[name]}).encode())

    for name, value in {"GITHUB_API_URL": "https://api.invalid", "GITHUB_REPOSITORY": "o/r", "GITHUB_TOKEN": "t"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(ci_plan.urllib.request, "urlopen", answer)
    # 2 failed, 3 is a run whose plan was not one against main, 4 is another app's
    assert ci_plan.passed_suites("0" * 40) == {1}


def test_a_proven_landing_runs_the_smoke_and_an_unproven_one_the_selection_of_the_change(repo, monkeypatch, capsys):
    base, topic, head = merged(repo)
    monkeypatch.chdir(repo)
    for name in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "PLAN_BASE", "GITHUB_EVENT_NAME"):
        monkeypatch.delenv(name, raising=False)

    def plan(event):
        assert ci_plan.main(["plan", "--base", base, "--head", head, "--event", event, "--json"]) == 0
        return json.loads(capsys.readouterr().out)

    monkeypatch.setattr(ci_plan, "landing_proof", lambda before, after: topic)
    smoke = plan("push")
    assert smoke["selected"] == ["plan", "public-catalog", "engine", "repository", "candidate"]
    assert modes(smoke) == PRIMARY_ONLY and smoke["focused"] == QUICK
    assert topic in smoke["reasons"][0]["reason"]
    assert modes(plan("pull_request")) == FULL  # a pull request never takes the smoke
    monkeypatch.setattr(ci_plan, "landing_proof", lambda before, after: None)
    assert modes(plan("push")) == FULL


# ----------------------------------------------------------------------------------------------------------- verify

SELECTED = json.dumps(["plan", "engine", "docs"])


def needs(**results: str) -> str:
    return json.dumps({job: {"result": result, "outputs": {}} for job, result in results.items()})


def test_verify_accepts_selected_successes_and_unselected_skips():
    ok, _ = ci_plan.verify(SELECTED, needs(plan="success", engine="success", docs="success", candidate="skipped"))
    assert ok


@pytest.mark.parametrize("result", ["skipped", "failure", "cancelled"])
def test_verify_refuses_a_selected_job_that_did_not_succeed(result):
    ok, _ = ci_plan.verify(SELECTED, needs(plan="success", engine=result, docs="success", candidate="skipped"))
    assert not ok


def test_verify_refuses_a_selected_job_missing_from_the_needs():
    ok, _ = ci_plan.verify(SELECTED, needs(plan="success", engine="success"))
    assert not ok


def test_verify_refuses_an_unselected_job_that_ran():
    ok, _ = ci_plan.verify(SELECTED, needs(plan="success", engine="success", docs="success", candidate="failure"))
    assert not ok


@pytest.mark.parametrize("selected", [None, "", "[]", "not json", '{"plan": true}', '["engine"]', '["plan", 1]'])
def test_verify_refuses_a_missing_plan(selected):
    ok, _ = ci_plan.verify(selected, needs(plan="failure", engine="skipped", docs="skipped"))
    assert not ok


def test_verify_refuses_a_job_without_a_result():
    results = json.dumps({"plan": {"result": "success"}, "engine": {"result": None}, "docs": {}})
    ok, _ = ci_plan.verify(SELECTED, results)
    assert not ok


def test_verify_requires_the_windows_job_only_when_it_was_selected():
    others = {"plan": "success", "engine": "success", "docs": "success"}
    with_windows = json.dumps(["plan", "engine", "windows", "docs"])
    assert ci_plan.verify(with_windows, needs(**others, windows="success"))[0]
    for result in ("skipped", "failure", "cancelled"):
        assert not ci_plan.verify(with_windows, needs(**others, windows=result))[0]
    assert ci_plan.verify(SELECTED, needs(**others, windows="skipped"))[0]
    assert not ci_plan.verify(SELECTED, needs(**others, windows="success"))[0]


def test_verify_command_exit_status(tmp_path):
    def run(selected: str, results: str) -> int:
        environment = {**os.environ, "SELECTED": selected, "NEEDS": results}
        environment.pop("GITHUB_STEP_SUMMARY", None)
        return subprocess.run([sys.executable, str(SCRIPT), "verify"], env=environment, capture_output=True,
                              timeout=60).returncode

    assert run(SELECTED, needs(plan="success", engine="success", docs="success")) == 0
    assert run(SELECTED, needs(plan="success", engine="cancelled", docs="success")) == 1
    assert run("", needs(plan="failure")) == 1
