"""Suggest which CI jobs a change needs, and check that the selected jobs passed.

CI runs only on request. Its ``plan`` job takes the requested suite and uses ``plan_everything`` and the job names here;
its ``CI result`` job runs ``verify``. The ``plan`` command answers locally what a change affects.

    python3 .github/scripts/ci_plan.py plan [--base REV] [--head REV] [--all] [--event NAME] [--json]
    python3 .github/scripts/ci_plan.py verify     # env SELECTED (JSON list of job ids), NEEDS (toJSON(needs))

``plan`` reads the changed paths (``git diff --name-status -M BASE HEAD``; a rename is a deletion of the old path and an
addition of the new one) and gives every path one or more selections with a one-line reason (CONTRIBUTING.md, "Choose
the checks"). Python modules select the Engine tests that import them, nearest importers first (a static import graph of
the head tree: every import statement, ``os_optics.`` module names in strings, the ``os-optics`` command, and ``.py``
files a test reads by path), the tests of their physics domain and the baseline; other files select the tests whose
source names them or a directory holding them. The shared kernels run the whole suite on both Python legs. A path no
rule covers, no base, or a base that cannot be read selects everything. File contents come from the head commit
(``git cat-file``), never from the working tree. An Engine leg runs ``full`` (10 shards) or ``focused`` (only its
selected test files, on as many shards as their measured seconds need) or not at all.

With ``--event push``, a merge whose tree is the tree its pull request already passed ``CI result`` with
(``landing_proof``) gets the landing smoke; without that proof it gets the same selection as a pull request. No workflow
uses this.

``verify`` passes when every selected job succeeded and every other job was skipped. Standard library only, Python
3.11 or newer.
"""
from __future__ import annotations

import argparse
import ast
import http.client
import json
import math
import os
import re
import subprocess
import sys
import tomllib
import urllib.parse
import urllib.request
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

JOBS = ("plan", "public-catalog", "engine", "engine-pyodide", "engine-browser", "repository", "candidate",
        "evaluation", "windows", "docs")
#: The Engine legs: the oldest supported Python at the declared dependency floors, and 3.14 with uv.lock.
LEGS = ("3.11-lowest", "3.14")
#: The primary leg runs the affected tests; the floor leg runs the quick files and the changed tests, unless a rule
#: selects both legs in full.
FLOOR, PRIMARY = LEGS
FULL_SHARDS = 10
SECONDS_PER_SHARD = 240.0
#: A focused set whose measured seconds reach this share of the whole suite runs the whole suite on the primary leg.
FULL_SHARE = 0.5
#: The tests of a changed module are taken outward by import distance while their measured seconds, beyond the baseline,
#: stay within this; the direct importers are always taken (``_Planner._near``). The hubs (the command line,
#: ``local/evaluate.py``) join nearly every module to nearly every test, so following them to the end would select the
#: suite for any change.
NEAR_SECONDS = 360.0
#: Every change to the package runs the test files measured at most this long (about half the files, 2 minutes) ...
QUICK_FILE_SECONDS = 2.0
#: ... and, on the primary leg, these: source hygiene, references computed another way, reproducible results and one
#: complete Project run.
ANCHOR_TESTS = ("tests/test_hygiene.py", "tests/test_optical_view_data_boundary.py", "tests/test_sequential_oracle.py",
                "tests/test_determinism_manifest.py", "tests/test_local_optical_workflow.py",
                "tests/test_model_scope_per_beam.py")
SECONDS_PER_UNMEASURED_TEST = 1.0
MIN_FILE_SECONDS = 0.5
WEIGHTS = ".github/ci-shard-weights/engine.json"
SUMMARY_LINES = 200
TEST_FILE = re.compile(r"^tests/test_[A-Za-z0-9_]+\.py$")
ZERO = re.compile(r"^0+$")

#: Inputs most results pass through (tolerances, hashing, the contract models with their vendored bundle, shared
#: mathematics, ray transport and surface geometry, the path of every Project from its lowering through the scene to the
#: evaluated metrics, the suite's setup): a change runs both legs in full, the whole Pyodide parity and the evaluation comparison.
#: A release changes ``_version.py``, so its pull request runs all of them.
SHARED_CORE = ("src/os_optics/config.py", "src/os_optics/units.py", "src/os_optics/manifest/",
               "src/os_optics/contracts/", "src/os_optics/_vendor/", "src/os_optics/__init__.py",
               "src/os_optics/_version.py", "src/os_optics/scene/", "src/os_optics/local/lowering.py",
               "src/os_optics/local/compile.py", "src/os_optics/validation/pipeline.py",
               "src/os_optics/validation/metrics.py", "src/os_optics/optics/radial.py",
               "src/os_optics/math/", "src/os_optics/optics/rays/", "src/os_optics/optics/surfaces/",
               "tests/conftest.py", "tests/catalog_store_helpers.py")
SHARED_CORE_IN_WHEEL_IDENTITY = ("src/os_optics/__init__.py", "src/os_optics/_version.py")
#: Physics domains: a change under a prefix also runs the test files whose name matches, wherever they enter the Engine.
#: Every module of the numerical packages is in the shared core or in a domain (test_ci_plan.py).
DOMAINS = (
    ("modulators", ("src/os_optics/optics/modulator.py", "src/os_optics/results/modulator_",
                    "src/os_optics/native_library/modulators.py"), r"modulator"),
    ("polarization", ("src/os_optics/optics/polarization/", "src/os_optics/validation/polarization_mixture.py"),
     r"polari[sz]|jones|faraday|birefringent|crystal"),
    ("interference", ("src/os_optics/optics/interference/", "src/os_optics/validation/superposition.py",
                      "src/os_optics/validation/pair_selection.py", "src/os_optics/validation/window_bound.py"),
     r"interfer|coheren|visibility|phase|pair|window_bound"),
    ("nonlinear", ("src/os_optics/optics/nonlinear/", "src/os_optics/validation/nonlinear.py"),
     r"shg|harmonic|nonlinear|crystal"),
    ("materials and coatings", ("src/os_optics/optics/materials/", "src/os_optics/validation/coating_use.py",
                                "src/os_optics/optics/attenuation.py", "src/os_optics/optics/complex_transmission.py"),
     r"material|coating|crystal|catalog3_physics|tabulated|attenuat|neutral_density|transmission|bulk_loss"),
    ("gaussian beams", ("src/os_optics/optics/gaussian/", "src/os_optics/optics/apertures.py"),
     r"gaussian|aperture|astigmati|golden_lenses"),
    ("fields and diffraction", ("src/os_optics/optics/fields/", "src/os_optics/diffraction/",
                                "src/os_optics/results/field.py", "src/os_optics/results/focal_field.py",
                                "src/os_optics/results/pupil_"), r"focal_field|pupil|sampled|irradiance"),
    ("imaging", ("src/os_optics/results/imaging", "src/os_optics/results/sensor_imaging.py",
                 "src/os_optics/results/through_focus.py", "src/os_optics/results/train_geometry.py",
                 "src/os_optics/results/direct_pupil.py", "src/os_optics/results/sensor_sfr.py",
                 "src/os_optics/results/own_rays.py", "src/os_optics/results/dark_cells.py",
                 "src/os_optics/local/sensor_imaging.py"),
     r"imaging|through_focus|train_geometry|direct_pupil|sensor_sfr|own_ray"),
    ("power and radiometry", ("src/os_optics/results/radiometry.py", "src/os_optics/results/irradiance.py",
                              "src/os_optics/results/ghost", "src/os_optics/validation/power.py",
                              "src/os_optics/validation/exposures.py", "src/os_optics/validation/rating_conditions.py",
                              "src/os_optics/validation/untraced.py", "src/os_optics/validation/scattered_light.py",
                              "src/os_optics/local/sample_emission.py", "src/os_optics/results/detector.py",
                              "src/os_optics/validation/detection.py", "src/os_optics/validation/observations.py",
                              "src/os_optics/validation/lens_bodies.py", "src/os_optics/validation/stopped_light.py",
                              "src/os_optics/validation/turned_light.py", "src/os_optics/results/cold_stop.py"),
     r"radiometry|power|rating|exposure|ghost|weak_signal|faint|scatter|detect|turned_light|stopped_light|cold_stop"),
    ("sampled light and traced rays", ("src/os_optics/validation/sampled_light.py", "src/os_optics/results/geometric_",
                                       "src/os_optics/results/rays.py", "src/os_optics/results/sequential.py",
                                       "src/os_optics/validation/ray_paths.py"),
     r"sampled|weak_signal|extended_source|geometric|ray_paths|sequential"),
    ("cavities and return paths", ("src/os_optics/validation/closed_returns.py",
                                   "src/os_optics/validation/resonance.py", "src/os_optics/validation/return_work.py",
                                   "src/os_optics/local/cavity"), r"cavity|return|start_and_certain"),
    ("time and frequency", ("src/os_optics/validation/time_delay.py",), r"delay|pulse|spectral|spectrum"),
    ("networks", ("src/os_optics/network/",), r"network"),
    ("control and layout", ("src/os_optics/control/", "src/os_optics/layout/", "src/os_optics/optical_layout/",
                            "src/os_optics/validation/alignment.py", "src/os_optics/validation/mechanical.py"),
     r"control|layout|dof|tolerance|alignment"),
    ("results and verdicts", ("src/os_optics/evaluation/", "src/os_optics/results/basis.py",
                              "src/os_optics/results/export.py", "src/os_optics/results/handoff.py",
                              "src/os_optics/results/model.py", "src/os_optics/results/quantity.py",
                              "src/os_optics/results/tables.py", "src/os_optics/validation/affected.py",
                              "src/os_optics/validation/descriptors.py", "src/os_optics/validation/outcome.py",
                              "src/os_optics/validation/quantity_kinds.py", "src/os_optics/validation/scope.py",
                              "src/os_optics/validation/target_parameters.py"),
     r"result|evaluation|outcome|target|scope|basis|handoff|quantity|acceptance"),
    ("optical solids", ("src/os_optics/optical_solids/", "src/os_optics/validation/solid_folds.py",
                        "src/os_optics/optical_view/solids.py"),
     r"solid|facet|edge_review|finite_rims|native_library"),
)
#: Where evaluation time is spent: a change here, in the benchmark's import closure, runs the evaluation comparison.
EVALUATION_INPUTS = ("src/os_optics/optics/", "src/os_optics/validation/", "src/os_optics/evaluation/",
                     "src/os_optics/diffraction/", "src/os_optics/results/", "src/os_optics/optical_solids/",
                     "src/os_optics/scene/", "src/os_optics/local/")
#: The browser JSON interface: a change runs the whole Pyodide parity. Other modules in its import closure run the
#: ``reduced`` one: everything but the full JSON comparison of every case.
BROWSER_INTERFACE = ("src/os_optics/local/json_api.py", "src/os_optics/local/api_registry.py")
PYODIDE_SHARDS = 3
PYODIDE_REDUCED = "not semantically_identical"
#: The scripts a job runs, so a changed script, or a documented command that runs it, selects that job.
SCRIPT_JOBS = {"scripts/check_docs.py": "docs", "scripts/build_dist.py": "candidate", "scripts/check_dist.py": "candidate",
               "scripts/release_guard.py": "candidate", "scripts/check_quickstart.py": "candidate",
               "scripts/local_assembly_smoke.py": "candidate", "scripts/run_browser_tests.py": "engine-browser"}
#: ``[project]`` keys an index displays: they change no installed file, entry point or dependency.
DESCRIPTIVE_METADATA = {"project.description", "project.classifiers", "project.keywords", "project.authors",
                        "project.urls", "project.readme", "project.license"}
#: ``scripts/check_quickstart.py`` runs the first Python block of this page in the clean install.
QUICKSTART_PAGE = "README.md"
#: Programs whose command lines a page can ask a reader to copy.
COMMAND_PROGRAMS = {"os-optics", "pip", "pip3", "pipx", "python", "python3", "py", "pytest", "uv", "uvx"}
#: Basenames too common to identify a file alone: a consumer must also name the file's directory.
GENERIC_NAMES = {"__init__.py", "README.md", "package.json", "package-lock.json", "index.html", "LICENSE",
                 "LICENSE.txt", "MANIFEST.json", "catalog.json", "config.yaml", "config.yml"}
TOP_DIRS = {"src", "tests", "scripts", "benchmarks", "docs", ".github"}
CONSUMER_DIRS = ("src/", "tests/", "scripts/", "benchmarks/", "docs/")
#: The real-browser test files when scripts/run_browser_tests.py does not name them.
BROWSER_TESTS = ("tests/test_viewer_browser_pose.py", "tests/test_viewer_browser_theme.py")
#: What the Windows job runs (Git Bash, Windows PowerShell 5.1 and PowerShell 7 on a Windows runner): the printed
#: commands, the executed-shell harness and the review output.
WINDOWS_TESTS = ("tests/test_shell_harness.py", "tests/test_shell_words.py", "tests/test_token_handoff.py",
                 "tests/test_plan_recovery_commands.py::test_printed_recovery_runs_verbatim_in_shells",
                 "tests/test_bom_quote_cli.py")
#: The printed-command module: it and the package modules that import it directly select the Windows job.
SHELL_WORDS = "src/os_optics/client/shell_words.py"
#: The modules that write the review output the Windows tests read back.
REVIEW_OUTPUT = ("src/os_optics/client/bom_review.py", "src/os_optics/output_files.py")
#: The executed-shell harness: it and the test files that import it select the Windows job.
SHELL_HARNESS = "tests/shell_harness.py"
FENCE = re.compile(r"^\s*(```|~~~)")
SCANS = re.compile(r"\.(?:r?glob|iterdir|walk)\(|\bos\.walk\(")
#: A test that builds the wheel (``python -m build --wheel``, ``scripts/build_dist.py``) reads every file it packages.
WHEEL_BUILD = re.compile(r"""["']--wheel["']|["']-m["']\s*,\s*["']build["']|\bbuild_dist\b""")
DOTTED = re.compile(r"\b(os_optics(?:\.[A-Za-z_]\w*)*)")
CODE_IMPORT = re.compile(r"(?:^|;)[ \t]*(from[ \t]+[\w.]+[ \t]+import[ \t]+[\w \t,]+|import[ \t]+[\w. \t,]+)",
                         re.M)
FROM_IMPORT = re.compile(r"\bfrom\s+(os_optics(?:\.[A-Za-z_]\w*)*)\s+import\s+([\w\s,()]+)")


# ---------------------------------------------------------------------------------------------------------- the tree


class Tree:
    """The files of the head commit, and readers of a file at the head and at the base (``None``: absent)."""

    def __init__(self, paths: Iterable[str], read_head: Callable[[str], str | None],
                 read_base: Callable[[str], str | None], read_many: Callable[[Sequence[str]], dict] | None = None):
        self.paths = frozenset(paths)
        self.read_head, self.read_base = read_head, read_base
        self._read_many = read_many

    @classmethod
    def from_files(cls, head: Mapping[str, str], base: Mapping[str, str] | None = None) -> Tree:
        base = base or {}
        return cls(head, head.get, base.get)

    def read_heads(self, paths: Sequence[str]) -> dict[str, str | None]:
        if self._read_many is not None:
            return self._read_many(paths)
        return {path: self.read_head(path) for path in paths}


def _git(args: Sequence[str], cwd: str | None = None, input_bytes: bytes | None = None) -> bytes:
    return subprocess.run(["git", *args], cwd=cwd, input=input_bytes, capture_output=True, check=True).stdout


def resolve(rev: str, cwd: str | None = None, fetch: bool = True) -> str | None:
    """The commit ``rev`` names; a missing commit is fetched once (shallow CI checkouts)."""
    for attempt in range(2):
        try:
            return _git(["rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"], cwd).decode().strip()
        except subprocess.CalledProcessError:
            if attempt or not fetch:
                return None
            try:
                _git(["fetch", "--no-tags", "--depth=1", "origin", rev], cwd)
            except subprocess.CalledProcessError:
                return None
    return None


def git_changes(base: str, head: str, cwd: str | None = None) -> list[tuple[str, str]]:
    """``(status letter, path)`` pairs; a rename or copy is the old path deleted (rename only) and the new one added."""
    out = _git(["-c", "core.quotepath=off", "diff", "--name-status", "-M", "-z", base, head], cwd)
    fields = out.decode().split("\0")
    changes, index = [], 0
    while index < len(fields) and fields[index]:
        status = fields[index][0]
        if status in "RC":
            old, new = fields[index + 1], fields[index + 2]
            if status == "R":
                changes.append(("D", old))
            changes.append(("A", new))
            index += 3
        else:
            changes.append(("M" if status == "T" else status, fields[index + 1]))
            index += 2
    return changes


class _CatFile:
    """Blob reader over one ``git cat-file --batch`` call per request batch."""

    def __init__(self, rev: str, cwd: str | None):
        self.rev, self.cwd, self.cache = rev, cwd, {}

    def many(self, paths: Sequence[str]) -> dict[str, str | None]:
        missing = [path for path in dict.fromkeys(paths) if path not in self.cache]
        if missing:
            out = _git(["cat-file", "--batch"], self.cwd, "".join(f"{self.rev}:{p}\n" for p in missing).encode())
            offset = 0
            for path in missing:
                end = out.index(b"\n", offset)
                header = out[offset:end].split()
                offset = end + 1
                self.cache[path] = None
                if len(header) == 3:  # ``<oid> <type> <size>``: the content follows (``missing`` has none)
                    size = int(header[2])
                    if header[1] == b"blob":
                        self.cache[path] = out[offset:offset + size].decode("utf-8", errors="replace")
                    offset += size + 1
        return {path: self.cache[path] for path in paths}

    def one(self, path: str) -> str | None:
        return self.many([path])[path]


def git_tree(base: str, head: str, cwd: str | None = None) -> Tree:
    paths = [p for p in _git(["-c", "core.quotepath=off", "ls-tree", "-r", "-z", "--name-only", head], cwd)
             .decode().split("\0") if p]
    heads, bases = _CatFile(head, cwd), _CatFile(base, cwd)
    return Tree(paths, heads.one, bases.one, heads.many)


# ---------------------------------------------------------------------------------------------------- the import graph


def node_of(path: str) -> str:
    """Graph key of a ``.py`` file: the dotted module name under ``src/``, else its repository path."""
    if path.startswith("src/") and path.endswith(".py"):
        parts = path[len("src/"):-len(".py")].split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts)
    return path


def _norm(text: str) -> str:
    text = text.strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text.strip("/")


def _suffix_of(path: str, ref: str) -> bool:
    return path == ref or path.endswith("/" + ref)


def _boundary(name: str) -> re.Pattern:
    return re.compile(r"(?<![\w.-])" + re.escape(name) + r"(?!\w)")


@dataclass
class _Source:
    path: str
    text: str
    imports: set[str] = field(default_factory=set)  # graph keys this module imports
    names: list[tuple[str, str]] = field(default_factory=list)  # (package, name): a name taken from a package
    reads: set[str] = field(default_factory=set)  # packages it reads as such (``__path__``, ``__file__``, f-strings)
    exports: dict[str, tuple[str, str]] = field(default_factory=dict)  # a package's re-exports: name -> (module, name)
    path_refs: set[str] = field(default_factory=set)  # string constants and maximal ``a / "b" / "c"`` runs
    parsed: bool = True
    marked: set[str] = field(default_factory=set)  # the marks every test function or class of the module carries
    own_dirs: set[str] = field(default_factory=set)  # directories beside it that it lists by a one-part name


class Index:
    """What the selection rules read from the head tree: the import graph, the test files and their weights.

    A name taken from a package (``from os_optics import validate``, ``os_optics.validate``) is an edge to the module
    the package's ``__init__`` takes it from (its re-exports, followed through nested packages and lazy ``{name:
    ".module"}`` tables); the importer also reads that ``__init__`` (a change to it selects the importer), but the
    package's other re-exports are not followed. Otherwise every test would depend on everything ``os_optics``
    re-exports. A name the ``__init__`` defines itself is an edge to the whole package."""

    def __init__(self, tree: Tree, deleted: Iterable[str] = ()):
        self.tree = tree
        self.paths = tree.paths
        wanted = sorted(p for p in self.paths if p.endswith(".py") and not p.startswith(".github/")
                        and "node_modules/" not in p)
        texts = tree.read_heads(wanted)
        self.packages = sorted({p.split("/")[1] for p in self.paths
                                if p.startswith("src/") and p.endswith("/__init__.py") and p.count("/") == 2})
        known = set(self.paths) | {p for p in deleted if p.endswith(".py")}
        self.known_paths = known
        self.modules = {node_of(p) for p in known if p.startswith("src/") and p.endswith(".py")}
        self.package_modules = {node_of(p) for p in known if p.startswith("src/") and p.endswith("/__init__.py")}
        self.entry_modules = self._entry_modules()
        self.sources: dict[str, _Source] = {}
        for path in wanted:
            if texts.get(path) is not None:
                self.sources[path] = self._read(path, texts[path])
        self._own_directories()
        self._documented_code()
        self.node_paths = {node_of(p): p for p in known if p.endswith(".py")}
        self.edges: dict[str, set[str]] = {}
        self.direct: dict[str, set[str]] = defaultdict(set)  # target node -> sources that read it without importing
        self.listers: dict[str, set[str]] = defaultdict(set)  # package -> sources that list its modules (``__path__``)
        self._link()
        self._fixture_imports()
        self.reverse: dict[str, set[str]] = defaultdict(set)
        for source, targets in self.edges.items():
            for target in targets:
                self.reverse[target].add(source)
        self.tests = sorted(p for p in self.paths if TEST_FILE.match(p))
        self.weights = self._weights()
        self.suite_seconds = sum(self.weights.values())
        self.browser_tests = self._browser_tests()
        self.install_tests = {p for p in self.tests if "pytest.mark.install" in self._text(p)}
        self.pyodide_tests = {p for p in self.tests if "pytest.mark.pyodide" in self._text(p)}
        self.install_only = {p for p in self.tests if self._only(p, "install")}
        self.pyodide_only = {p for p in self.tests if self._only(p, "pyodide")}
        self.unparsed = sorted(p for p, s in self.sources.items() if not s.parsed)
        self.pyodide_closure = self.closure(self._pyodide_roots())
        self.evaluation_closure = self.closure([node_of("benchmarks/bench_evaluation.py")])
        self.browser_closure = self.closure([node_of(p) for p in self.browser_tests])
        conftest = self.closure([node_of("tests/conftest.py")])
        self.conftest_helpers = {p for p in (self.node_paths.get(n) for n in conftest)
                                 if p and p.startswith("tests/") and p.count("/") == 1}
        self.scanners = self._package_scanners()

    # -- reading

    def _text(self, path: str) -> str:
        source = self.sources.get(path)
        return source.text if source else ""

    def _only(self, path: str, mark: str) -> bool:
        """Every test of the file carries ``mark`` (the module's ``pytestmark``, or a decorator on each test), so a
        selection without it collects nothing from the file."""
        source = self.sources.get(path)
        return self._module_mark(path, mark) or bool(source and mark in source.marked)

    def _own_directories(self) -> None:
        """A one-part name of a directory beside the file, in a file that lists directories
        (``FIXTURES = Path(__file__).parent / "fixtures"``, then ``FIXTURES.rglob("*.json")``), names that directory."""
        directories = {path.rpartition("/")[0] for path in self.paths}
        for directory in list(directories):
            while "/" in directory:
                directory = directory.rpartition("/")[0]
                directories.add(directory)
        for path, source in self.sources.items():
            here = path.rpartition("/")[0]
            if here and any(f"{here}/{ref}" in directories for ref in source.path_refs if "/" not in ref) and (
                    SCANS.search(source.text)):
                source.own_dirs = {f"{here}/{ref}" for ref in source.path_refs
                                   if ref and "/" not in ref and f"{here}/{ref}" in directories}

    def _documented_code(self) -> None:
        """A test that runs the Python blocks of a Markdown page it names by path (``tests/test_readme_examples.py``
        runs ``docs/engine/README.md``) imports what those blocks import."""
        pages = {ref: path for path, source in self.sources.items() if not path.startswith("src/")
                 for ref in source.path_refs if ref.endswith(".md") and ref in self.paths}
        if not pages:
            return
        imports: dict[str, list[ast.stmt]] = {}
        for page, text in self.tree.read_heads(sorted(pages)).items():
            statements = []
            for block in fenced_blocks(text):
                fence, _, code = block.partition("\n")
                if "py" in fence.lower():
                    statements += _code_imports(code + "\n")
            imports[page] = statements
        for path, source in self.sources.items():
            statements = [st for ref in source.path_refs if ref in imports for st in imports[ref]]
            for statement in statements:
                for alias in statement.names:
                    module = statement.module if isinstance(statement, ast.ImportFrom) else alias.name
                    if not module or module.split(".")[0] not in self.packages:
                        continue
                    if isinstance(statement, ast.ImportFrom) and f"{module}.{alias.name}" not in self.modules:
                        source.names.append((module, alias.name))
                    elif isinstance(statement, ast.ImportFrom):
                        source.imports.add(f"{module}.{alias.name}")
                    elif module not in self.package_modules:
                        source.imports.add(module)

    def listers_of(self, path: str) -> set[str]:
        """Modules that list a directory holding ``path`` by its one-part name (``_own_directories``). Such a listing
        is broad (every fixture), so it adds readers but does not replace a reader found by name."""
        return {node_of(source_path) for source_path, source in self.sources.items()
                if any(path.startswith(f"{directory}/") for directory in source.own_dirs)} - {node_of(path)}

    def _module_mark(self, path: str, mark: str) -> bool:
        return any(f"pytest.mark.{mark}" in line for line in re.findall(r"^pytestmark\s*=.*$", self._text(path), re.M))

    def _entry_modules(self) -> set[str]:
        try:
            scripts = tomllib.loads(self.tree.read_head("pyproject.toml") or "").get("project", {}).get("scripts", {})
        except tomllib.TOMLDecodeError:
            scripts = {}
        return {str(value).split(":", 1)[0].strip() for value in scripts.values()}

    def _browser_tests(self) -> tuple[str, ...]:
        text = self._text("scripts/run_browser_tests.py")
        found = tuple(sorted(set(re.findall(r"tests/test_[A-Za-z0-9_]+\.py", text))))
        return found or BROWSER_TESTS

    def _weights(self) -> dict[str, float]:
        try:
            measured = json.loads(self.tree.read_head(WEIGHTS) or "{}")
        except json.JSONDecodeError:
            measured = {}
        seconds: dict[str, float] = defaultdict(float)
        for unit, value in measured.items():
            seconds[unit.split("::", 1)[0]] += float(value)
        result = {}
        for test in self.tests:
            count = len(re.findall(r"^\s*(?:async\s+)?def test_", self._text(test), re.M))
            estimate = seconds[test] if test in seconds else count * SECONDS_PER_UNMEASURED_TEST
            result[test] = max(estimate, MIN_FILE_SECONDS)
        return result

    # -- the graph

    def _read(self, path: str, text: str) -> _Source:
        source = _Source(path, text)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                module = ast.parse(text)
        except (SyntaxError, ValueError):
            source.parsed = False
            return source
        source.marked = _common_marks(module)
        is_package = path.startswith("src/") and path.endswith("/__init__.py")
        bindings: dict[str, str] = {}  # local name -> package it is bound to
        found: dict[type, list] = defaultdict(list)
        dotted: set[int] = set()  # the value of an attribute: part of a longer ``a.b.c``
        joined: set[int] = set()  # the left operand of ``/``: part of a longer ``a / "b" / "c"``
        for node in ast.walk(module):  # one pass: the nodes the rules read
            kind = type(node)
            found[kind].append(node)
            if kind is ast.Attribute:
                dotted.add(id(node.value))
            elif kind is ast.BinOp and isinstance(node.op, ast.Div):
                joined.add(id(node.left))
        for node in found[ast.Constant]:  # first: a directory a file puts on ``sys.path`` resolves its own imports
            if isinstance(node.value, str):
                self._string(source, node.value)
                if not path.startswith("src/"):  # the code a test or script runs in another interpreter
                    for statement in _code_imports(node.value):
                        found[type(statement)].append(statement)
        for node in found[ast.BinOp]:
            if isinstance(node.op, ast.Div) and id(node) not in joined:
                source.path_refs.update(_div_runs(node))
        for node in found[ast.Import]:
            for alias in node.names:
                if alias.name.split(".")[0] not in self.packages:
                    source.imports |= self._local(path, alias.name, source.path_refs)
                elif alias.asname:
                    self._bind(source, bindings, alias.asname, alias.name)
                    if is_package:
                        source.exports[alias.asname] = (alias.name, "")
                else:
                    bindings[alias.name.split(".")[0]] = alias.name.split(".")[0]
                    if alias.name not in self.package_modules:
                        source.imports.add(alias.name)
        for node in found[ast.ImportFrom]:
            base = self._relative(path, node.level, node.module) if node.level else node.module
            if not base:
                continue
            for alias in node.names:
                if base.split(".")[0] not in self.packages:
                    source.imports |= (self._local(path, f"{base}.{alias.name}", source.path_refs)
                                       or self._local(path, base, source.path_refs))
                elif alias.name == "*":
                    source.imports.add(base)
                elif f"{base}.{alias.name}" in self.modules:
                    self._bind(source, bindings, alias.asname or alias.name, f"{base}.{alias.name}")
                else:
                    source.names.append((base, alias.name))
                if is_package and alias.name != "*":
                    source.exports[alias.asname or alias.name] = (base, alias.name)
        for node in found[ast.List] + found[ast.Tuple]:
            items = [e.value if isinstance(e, ast.Constant) else None for e in node.elts]
            if items and items[0] == "os-optics" and not path.startswith("src/"):
                source.imports |= self.entry_modules  # an argv that runs the CLI
            for first, second in zip(items, items[1:]):
                if first == "-m" and second in self.packages:
                    main = f"{second}.__main__"
                    source.imports |= {main} if main in self.modules else self.entry_modules
        for node in found[ast.JoinedStr]:  # f"os_optics.results.{name}": a module of the package chosen at run time
            head = node.values[0] if node.values else None
            if isinstance(head, ast.Constant) and isinstance(head.value, str) and head.value.endswith("."):
                if head.value[:-1] in self.package_modules:
                    source.reads.add(head.value[:-1])
        for node in found[ast.Dict] if is_package else ():
            for key, value in zip(node.keys, node.values):  # a lazy ``{name: ".module"}`` table
                if isinstance(key, ast.Constant) and isinstance(value, ast.Constant) and isinstance(value.value, str):
                    target = self._dotted(path, value.value)
                    if target in self.modules and isinstance(key.value, str):
                        source.exports[key.value] = (target, key.value)
        for node in found[ast.Attribute] if bindings else ():  # what the bound packages are used for
            if id(node) not in dotted:
                root, attrs = node, []
                while isinstance(root, ast.Attribute):
                    attrs.append(root.attr)
                    root = root.value
                if isinstance(root, ast.Name) and root.id in bindings:
                    self._use(source, bindings[root.id], attrs[::-1])
        for node in found[ast.Name] if bindings else ():
            if node.id in bindings and id(node) not in dotted:
                self._use(source, bindings[node.id], [])
        return source

    def _bind(self, source: _Source, bindings: dict[str, str], name: str, module: str) -> None:
        if module in self.package_modules:
            bindings[name] = module  # a package: what it is used for decides the edges
        else:
            source.imports.add(module)

    def _use(self, source: _Source, package: str, attrs: list[str]) -> None:
        parts = package.split(".") + attrs
        for end in range(len(parts), len(package.split(".")) - 1, -1):
            module = ".".join(parts[:end])
            if module in self.modules:
                rest = parts[end:]
                if module not in self.package_modules or not rest:
                    source.imports.add(module)
                elif rest[0].startswith("__"):
                    source.reads.add(module)
                else:
                    source.names.append((module, rest[0]))
                return

    def _dotted(self, path: str, value: str) -> str | None:
        """The module a string names: ``os_optics.x.y`` or, in a package's source, ``.y``."""
        if re.fullmatch(r"\.+[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", value) and path.startswith("src/"):
            level = len(value) - len(value.lstrip("."))
            return self._relative(path, level, value.lstrip("."))
        return value

    def _string(self, source: _Source, value: str) -> None:
        text = value.strip()
        if not source.path.startswith("src/") and (text.startswith("os-optics ")
                                                   or re.search(r"(?:^|\s)-m\s+os_optics(?:\s|$)", text)):
            source.imports |= self.entry_modules  # a command line that runs the CLI
        match = re.fullmatch(r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)(?::[\w.]+)?", text)
        if match and match[1].split(".")[0] in self.packages:
            parts = match[1].split(".")
            for end in range(len(parts), 0, -1):
                if ".".join(parts[:end]) in self.modules:
                    self._use(source, ".".join(parts[:end]), parts[end:])
                    break
        elif text.startswith(".") and source.path.startswith("src/"):
            if (target := self._dotted(source.path, text)) in self.modules:
                source.imports.add(target)  # importlib with a package-relative name
        if ("/" in text or text.endswith(".py")) and len(text) < 300 and "\n" not in text:
            source.path_refs.add(_norm(text))

    def _local(self, importer: str, name: str, refs: Iterable[str] = ()) -> set[str]:
        """The repository file a top-level import outside the packages reaches (a test helper, a sibling script, or a
        module of a directory the importer names: ``sys.path.insert(0, str(ROOT / "docs" / "engine"))``)."""
        if importer.startswith("src/"):
            return set()
        parts = name.split(".")
        here = importer.rsplit("/", 1)[0] if "/" in importer else ""
        named = [d for ref in sorted(refs) if ref and not ref.endswith(".py")
                 for d in (ref, f"{here}/{ref}" if here else ref)]
        for directory in dict.fromkeys((here, here.rsplit("/", 1)[0] if "/" in here else "", *named)):
            prefix = f"{directory}/" if directory else ""
            for candidate in (f"{prefix}{'/'.join(parts)}.py", f"{prefix}{'/'.join(parts)}/__init__.py"):
                if candidate in self.known_paths:
                    return {candidate}
        return set()

    def _relative(self, importer: str, level: int, module: str | None) -> str | None:
        if not importer.startswith("src/"):
            return None
        parts = node_of(importer).split(".")
        package = parts if importer.endswith("/__init__.py") else parts[:-1]
        if level - 1 > len(package):
            return None
        base = package[:len(package) - (level - 1)]
        return ".".join(base + ([module] if module else []))

    def _resolve(self, package: str, name: str, readers: set[str], depth: int = 0) -> set[str]:
        """The modules a name taken from ``package`` comes from; ``readers`` collects the packages passed through."""
        if f"{package}.{name}" in self.modules:
            return {f"{package}.{name}"}
        if package not in self.package_modules:
            return {package}
        readers.add(package)
        init = self.sources.get(self.node_paths.get(package, ""))
        entry = init.exports.get(name) if init else None
        if entry is None or depth > 8:
            return {package}
        module, original = entry
        if not original:
            return {module}
        return self._resolve(module, original, readers, depth + 1)

    def _link(self) -> None:
        py_by_name: dict[str, list[str]] = defaultdict(list)
        for path in self.known_paths:
            if path.endswith(".py"):
                py_by_name[path.rsplit("/", 1)[-1]].append(path)
        for path, source in self.sources.items():
            node = node_of(path)
            edges = set(source.imports)
            readers = set(source.reads)
            for package in source.reads:
                self.listers[package].add(node)
            for package, name in source.names:
                edges |= self._resolve(package, name, readers)
            for package in readers:
                self.direct[package].add(node)
            for ref in source.path_refs:
                if not ref.endswith(".py"):
                    continue
                for target in py_by_name.get(ref.rsplit("/", 1)[-1], ()):
                    if target == path or not _suffix_of(target, ref):
                        continue
                    if "/" in ref:
                        edges.add(node_of(target))  # a script run or loaded by its path: its imports count
                    elif ref not in GENERIC_NAMES:
                        self.direct[node_of(target)].add(node)
            edges.discard(node)
            self.edges[node] = edges

    def _fixture_imports(self) -> None:
        """A JSON file under tests/ that names ``os_optics`` modules (such as the import-closure declaration) is input
        to the tests that read it, which import those modules: an edge from each such test to each named module."""
        fixtures = [p for p in self.paths if p.startswith("tests/") and p.endswith(".json")]
        for path, text in self.tree.read_heads(fixtures).items():
            named = {m for m in DOTTED.findall(text or "") if m in self.modules}
            if not named:
                continue
            for reader in self.consumers(path):
                if self.node_paths.get(reader, "").startswith("tests/"):
                    self.edges.setdefault(reader, set()).update(named)

    def closure(self, roots: Iterable[str]) -> set[str]:
        """``roots`` and every module they import, transitively."""
        seen, stack = set(), list(roots)
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(self.edges.get(node, ()))
        return seen

    def dependents(self, seeds: Iterable[str]) -> set[str]:
        """``seeds`` and every module that imports one of them, transitively."""
        seen, stack = set(), list(seeds)
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(self.reverse.get(node, ()))
        return seen

    def tests_of(self, nodes: Iterable[str]) -> set[str]:
        return {path for path in (self.node_paths.get(n) for n in nodes) if path and TEST_FILE.match(path)
                and path in self.paths}

    def _pyodide_roots(self) -> set[str]:
        roots = {node_of(p) for p in self.pyodide_tests}
        harness = [p for p in self.paths if p.startswith("tests/pyodide/") and "node_modules/" not in p
                   and p.rsplit(".", 1)[-1] in {"mjs", "js", "cjs", "py"}]
        for text in self.tree.read_heads(harness).values():
            for module, names in FROM_IMPORT.findall(text or ""):
                for name in re.findall(r"\w+", names):
                    roots.add(f"{module}.{name}" if f"{module}.{name}" in self.modules else module)
            for module in DOTTED.findall(text or ""):
                parts = module.split(".")
                for end in range(len(parts), 0, -1):
                    if ".".join(parts[:end]) in self.modules:
                        roots.add(".".join(parts[:end]))
                        break
        return roots

    def _package_scanners(self) -> set[str]:
        """Test modules that read every source file of a package (hygiene and text scans, and the tests that scan the
        wheel they build), found by what they scan."""
        found = set()
        for path, source in self.sources.items():
            if not path.startswith("tests/"):
                continue
            if WHEEL_BUILD.search(source.text):
                found.add(node_of(path))
            if not SCANS.search(source.text):
                continue
            for package in self.packages:
                rooted = any(_suffix_of(ref, f"src/{package}") for ref in source.path_refs)
                if rooted or re.search(rf"\b{package}\.__file__|files\(\s*[\"']?{package}\b", source.text):
                    found.add(node_of(path))
        return found

    # -- consumers of a file

    def ancestors(self, path: str) -> list[str]:
        """The directories holding ``path`` that a source can name: not the root, a top-level directory or a package."""
        parts = path.split("/")[:-1]
        dirs = ["/".join(parts[:end]) for end in range(len(parts), 0, -1)]
        roots = TOP_DIRS | {f"src/{package}" for package in self.packages}
        return [d for d in dirs if d not in roots]

    def _refs_ending(self, last: str) -> list[tuple[str, str]]:
        """``(source path, path reference)`` pairs of the sources that may name files: references with a directory."""
        if not hasattr(self, "_refs"):
            self._refs: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for source_path, source in self.sources.items():
                if source_path.startswith(CONSUMER_DIRS):
                    for ref in source.path_refs:
                        if "/" in ref:
                            self._refs[ref.rsplit("/", 1)[-1]].append((source_path, ref))
        return self._refs.get(last, [])

    def readers_of_dir(self, directory: str) -> set[str]:
        """Modules that name ``directory`` by a path with at least two parts (``ROOT / "docs" / "engine"``)."""
        return {node_of(source) for source, ref in self._refs_ending(directory.rsplit("/", 1)[-1])
                if _suffix_of(directory, ref)}

    def consumers(self, path: str) -> set[str]:
        """Modules whose source names ``path``: its basename (with its directory for a generic name), a path to it, or a
        directory holding it (by a path with at least two parts: a single name such as ``"fixtures"`` is too common)."""
        name = path.rsplit("/", 1)[-1]
        parent = path.rsplit("/", 2)[-2] if "/" in path else ""
        pattern = _boundary(name)
        found = {node_of(source) for source, ref in self._refs_ending(name) if _suffix_of(path, ref)}
        if "/" not in path:  # a file at the root: ``ROOT / "LICENSE"`` names it by its bare name
            found |= {node_of(source_path) for source_path, source in self.sources.items()
                      if source_path.startswith(CONSUMER_DIRS) and path in source.path_refs}
        for directory in self.ancestors(path):
            found |= self.readers_of_dir(directory)
        for source_path, source in self.sources.items():
            if source_path.startswith(CONSUMER_DIRS) and name in source.text and pattern.search(source.text):
                # a generic name counts with its directory; at the root, only as a bare path (above)
                if name not in GENERIC_NAMES or (parent and f"{parent}/{name}" in source.text):
                    found.add(node_of(source_path))
        found.discard(node_of(path))
        return found


def _code_imports(text: str) -> list[ast.stmt]:
    """The import statements of Python code held in a string (``python -c`` or a script written for a subprocess)."""
    if "import" not in text or ("\n" not in text and ";" not in text):
        return []
    statements = []
    for match in CODE_IMPORT.finditer(text):
        try:
            statements += [n for n in ast.parse(match[1].strip()).body if isinstance(n, (ast.Import, ast.ImportFrom))]
        except SyntaxError:
            continue
    return statements


def _common_marks(module: ast.Module) -> set[str]:
    """The ``pytest.mark`` names that decorate every top-level test function and test class (none without tests)."""
    common: set[str] | None = None
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test") or (
                isinstance(node, ast.ClassDef) and node.name.startswith("Test")):
            marks = set()
            for decorator in node.decorator_list:
                target = decorator.func if isinstance(decorator, ast.Call) else decorator
                if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Attribute)
                        and target.value.attr == "mark"):
                    marks.add(target.attr)
            common = marks if common is None else common & marks
    return common or set()


def _div_runs(node: ast.BinOp) -> list[str]:
    """The runs of string constants in a ``a / "b" / "c"`` chain, joined with ``/``."""
    operands: list[ast.AST] = []
    stack: list[ast.AST] = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, ast.BinOp) and isinstance(item.op, ast.Div):
            stack.extend((item.right, item.left))
        else:
            operands.append(item)
    runs, current = [], []
    for operand in operands:
        if isinstance(operand, ast.Constant) and isinstance(operand.value, str):
            current.append(_norm(operand.value))
        elif current:
            runs.append("/".join(c for c in current if c))
            current = []
    if current:
        runs.append("/".join(c for c in current if c))
    return [run for run in runs if run]


# ---------------------------------------------------------------------------------------------------------- the plan


@dataclass
class Selection:
    """What the changes select so far, and why."""

    jobs: set[str] = field(default_factory=set)
    full_legs: set[str] = field(default_factory=set)
    focused: set[str] = field(default_factory=set)
    floor: set[str] = field(default_factory=set)  # the tests of the floor leg besides the quick files
    package: bool = False  # the package changed: the baseline runs
    pyodide_full: bool = False
    install: bool = False
    reasons: dict[str, list[str]] = field(default_factory=dict)
    windows_tests: set[str] = field(default_factory=set)  # changed harness tests beyond WINDOWS_TESTS

    def add(self, path: str, reason: str, *jobs: str, full: Iterable[str] = (), focused: Iterable[str] = (),
            install: bool = False) -> None:
        self.jobs.update(jobs)
        self.full_legs.update(full)
        self.focused.update(focused)
        self.install |= install
        self.pyodide_full |= "engine-pyodide" in jobs  # the reduced parity is selected with ``reduced_parity``
        self.reasons.setdefault(path, [])
        if reason not in self.reasons[path]:
            self.reasons[path].append(reason)

    def reduced_parity(self, path: str, reason: str) -> None:
        self.add(path, reason)
        self.jobs.add("engine-pyodide")

    def everything(self, path: str, reason: str, browser: bool = True) -> None:
        jobs = {"engine-pyodide", "candidate", "evaluation", "repository", "docs"}
        jobs |= {"engine-browser"} if browser else set()
        self.add(path, reason, *jobs, full=LEGS, install=True)


@dataclass
class Plan:
    selected: list[str]
    legs: dict[str, dict]
    focused: list[str]
    focused_seconds: float
    suite_seconds: float
    markers: str
    reasons: list[tuple[str, str]]
    everything: bool = False
    windows_tests: list[str] = field(default_factory=lambda: list(WINDOWS_TESTS))
    floor: list[str] = field(default_factory=list)
    pyodide_reduced: bool = False

    def outputs(self) -> dict[str, str]:
        include = []
        for leg in LEGS:
            mode, shards = self.legs[leg]["mode"], self.legs[leg]["shards"]
            include += [{"python": leg, "shard": k, "total": shards, "scope": mode} for k in range(1, shards + 1)]
        shards = 1 if self.pyodide_reduced else PYODIDE_SHARDS
        parity = [{"shard": k, "total": shards} for k in range(1, shards + 1)]
        flags = {"public_catalog": "public-catalog", "engine": "engine", "pyodide": "engine-pyodide",
                 "browser": "engine-browser", "repository": "repository", "candidate": "candidate",
                 "evaluation": "evaluation", "windows": "windows", "docs": "docs"}
        result = {"selected": json.dumps(self.selected, separators=(",", ":"))}
        result.update({key: "true" if job in self.selected else "false" for key, job in flags.items()})
        result["engine_matrix"] = json.dumps({"include": include}, separators=(",", ":"))
        result["engine_tests"] = " ".join(self.focused)
        result["engine_floor_tests"] = " ".join(self.floor)
        result["pyodide_matrix"] = json.dumps({"include": parity}, separators=(",", ":"))
        result["pyodide_tests"] = PYODIDE_REDUCED if self.pyodide_reduced else ""
        result["engine_markers"] = self.markers
        result["windows_tests"] = " ".join(self.windows_tests) if "windows" in self.selected else ""
        return result

    def as_json(self) -> dict:
        return {"selected": self.selected, "everything": self.everything, "legs": self.legs, "focused": self.focused,
                "floor": self.floor, "pyodide_reduced": self.pyodide_reduced,
                "focused_seconds": round(self.focused_seconds, 1), "suite_seconds": round(self.suite_seconds, 1),
                "engine_markers": self.markers, "outputs": self.outputs(),
                "reasons": [{"path": p, "reason": r} for p, r in self.reasons]}

    def summary(self) -> str:
        lines = ["## CI plan", "", "Selected jobs: " + ", ".join(f"`{job}`" for job in self.selected), ""]
        for leg in LEGS:
            info = self.legs[leg]
            shards = f", {info['shards']} shard(s)" if info["shards"] else ""
            lines.append(f"- Engine Python {leg}: {info['mode']}{shards}")
        if self.focused:
            lines.append(f"- Focused: {len(self.focused)} test file(s), estimated {self.focused_seconds:.0f} s of "
                         f"{self.suite_seconds:.0f} s; markers `{self.markers}`")
        if self.floor:
            lines.append(f"- Python {FLOOR}: {len(self.floor)} test file(s)")
        if "engine-pyodide" in self.selected:
            lines.append(f"- Pyodide parity: {'reduced' if self.pyodide_reduced else 'whole'}")
        lines += ["", "| path | selection |", "| --- | --- |"]
        rows = [f"| `{path}` | {reason} |" for path, reason in self.reasons]
        if len(rows) > SUMMARY_LINES:
            rows = rows[:SUMMARY_LINES] + [f"| ... | {len(rows) - SUMMARY_LINES} more path(s) not shown |"]
        return "\n".join(lines + rows) + "\n"


def _evaluation_allowed(event: str) -> bool:
    # Pull requests only: the comparison times the trial merge against its first parent.
    return event == "pull_request"


def plan_everything(reason: str, event: str = "pull_request") -> Plan:
    jobs = set(JOBS) - (set() if _evaluation_allowed(event) else {"evaluation"})
    legs = {leg: {"mode": "full", "shards": FULL_SHARDS} for leg in LEGS}
    return Plan([job for job in JOBS if job in jobs], legs, [], 0.0, 0.0, "not pyodide", [("*", reason)], True)


def _under(path: str, prefixes: Iterable[str]) -> bool:
    return any(path == p or (p.endswith("/") and path.startswith(p)) for p in prefixes)


def fenced_blocks(text: str | None) -> list[str]:
    blocks, current = [], None
    for line in (text or "").splitlines():
        if FENCE.match(line):
            if current is None:
                current = [line.strip()]
            else:
                blocks.append("\n".join(current))
                current = None
        elif current is not None:
            current.append(line)
    if current is not None:
        blocks.append("\n".join(current))
    return blocks


MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s")
#: A link target: inline (``](target)``), an HTML attribute, or a bare or autolinked URL (check_dist.py reads the
#: repositories a shipped page names).
MD_LINK = re.compile(r"\]\(\s*<?([^)\s>]+)|(?:href|src)=[\"']([^\"']+)|(https?://[^\s)>\]\"'`]+)")
#: A code span, with a version number that follows it (``opensci.local_json_api`` 1.9: a test checks the version).
MD_CODE = re.compile(r"(`+)(.+?)\1((?:\s+v?\d+(?:\.\d+)+)?)")
#: An HTML comment, or a generated region from its BEGIN marker through its END marker (a test regenerates it).
MD_COMMENT = re.compile(r"<!--\s*BEGIN\b.*?<!--\s*END\b.*?-->|<!--.*?-->", re.S)


@dataclass
class MarkdownParts:
    """What a program can read in a Markdown page, apart from its prose: headings (anchors), link targets, table rows,
    HTML comments and generated regions, inline code spans and fenced blocks (language, text)."""
    headings: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    comments: list[str] = field(default_factory=list)
    spans: list[str] = field(default_factory=list)
    blocks: list[tuple[str, str]] = field(default_factory=list)


def markdown_parts(text: str | None) -> MarkdownParts:
    parts, block, language = MarkdownParts(), None, ""
    for line in (text or "").splitlines():
        if FENCE.match(line):
            if block is None:
                block, language = [], line.strip().lstrip("`~").strip().split(" ")[0].lower()
            else:
                parts.blocks.append((language, "\n".join(block)))
                block = None
            continue
        if block is not None:
            block.append(line)
            continue
        if MD_HEADING.match(line):
            parts.headings.append(line.strip())
        if line.lstrip().startswith("|"):
            parts.tables.append(line.strip())
        parts.links += ["".join(target) for target in MD_LINK.findall(line)]
        parts.spans += [code.strip() + version for _, code, version in MD_CODE.findall(line)]
    if block is not None:
        parts.blocks.append((language, "\n".join(block)))
    parts.comments = MD_COMMENT.findall(text or "")
    return parts


def _new(head: list, base: list) -> list:
    """The entries of ``head`` that ``base`` does not hold (as many times)."""
    left = list(base)
    out = []
    for item in head:
        if item in left:
            left.remove(item)
        else:
            out.append(item)
    return out


def command_lines(text: str) -> list[list[str]]:
    """The command lines in ``text`` a reader would copy: a continued line (``\\``, PowerShell's backtick, cmd's ``^``)
    is joined to the next, a prompt (``$``, ``>``, ``PS>``) is dropped, a line that does not start with one of
    ``COMMAND_PROGRAMS`` is not a command."""
    commands = []
    for raw in re.sub(r"[\\`^][ \t]*\r?\n", " ", text).splitlines():
        line = re.sub(r"^\s*(?:\$|>|PS>|PS [^>]*>)\s*", "", raw).strip()
        words = line.split()
        if words and words[0] in COMMAND_PROGRAMS:
            commands.append(words)
    return commands


def _first_python(parts: MarkdownParts) -> str | None:
    """The first Python block: the one ``scripts/check_quickstart.py`` runs."""
    return next((text for language, text in parts.blocks if language == "python"), None)


def _commands(parts: MarkdownParts) -> list[list[str]]:
    return [c for span in parts.spans for c in command_lines(span)] + \
        [c for _, text in parts.blocks for c in command_lines(text)]


def _flatten_toml(data: Mapping, prefix: str = "") -> dict[str, object]:
    flat = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping) and name in {"project", "tool"}:
            flat.update(_flatten_toml(value, name + "."))
        else:
            flat[name] = value
    return flat


class _Planner:
    def __init__(self, changes: Sequence[tuple[str, str]], tree: Tree, event: str):
        self.changes = [(status, path) for status, path in changes]
        self.tree, self.event = tree, event
        self.index = Index(tree, [path for status, path in self.changes if status == "D"])
        self.sel = Selection()
        self._helpers: set[str] | None = None

    # -- shared pieces

    def _seconds(self, files: Iterable[str]) -> float:
        return sum(self.index.weights.get(f, MIN_FILE_SECONDS) for f in files)

    def _modules(self, path: str, nodes: Iterable[str], why: str, *, packaged: bool = False) -> None:
        """Rule 2: the tests that import any of ``nodes`` (transitively) or read them, and the jobs that run them."""
        index, nodes = self.index, sorted(nodes)
        core = [n for n in nodes if _under(index.node_paths.get(n, n), SHARED_CORE)
                or index.node_paths.get(n) in index.conftest_helpers]
        if core:
            where = "" if core == [node_of(path)] else f" ({index.node_paths.get(core[0], core[0])})"
            self.sel.add(path, f"shared core{where}: both legs full, Pyodide, evaluation", "engine-pyodide",
                         "evaluation", full=LEGS)
            if any(_under(index.node_paths.get(n, n), SHARED_CORE_IN_WHEEL_IDENTITY) for n in core):
                self.sel.add(path, "version and package identity: candidate", "candidate")
            if any(index.node_paths.get(n, n).startswith("tests/") for n in core):
                self.sel.add(path, "the suite's own setup, which the real-browser tests run under too: browser",
                             "engine-browser")
            return
        seeds = set(nodes).union(*(index.direct.get(n, set()) for n in nodes))
        scanning: set[str] = set()
        if packaged:  # a file of the package: the tests that read every packaged file or a directory holding it
            scanning = index.tests_of(index.dependents(index.scanners))
            for directory in index.ancestors(path):
                seeds |= index.readers_of_dir(directory)
        reached = index.dependents(seeds)
        tests = self._near(path, seeds)
        more = len(index.tests_of(reached) - tests - scanning)
        if packaged or any(node.startswith("scripts/tests/") for node in reached):
            self.sel.add(path, "read by the repository tooling tests", "repository")
        seconds = self._seconds(tests)
        if tests and seconds >= FULL_SHARE * index.suite_seconds:
            self.sel.add(path, f"{why}: {len(tests)} test files, {seconds:.0f} s, half the suite or more: "
                         f"{PRIMARY} full", full=(PRIMARY,))
        elif tests:
            self.sel.add(path, f"{why}: {len(tests)} test file(s) focused, {seconds:.0f} s", focused=tests)
        if more and seconds < FULL_SHARE * index.suite_seconds:
            self.sel.add(path, f"{more} test file(s) that reach it from further away are not selected for it")
        if scanning:
            self.sel.add(path, f"{len(scanning)} test file(s) read every packaged file", focused=scanning)
        if _under(path, BROWSER_INTERFACE):
            self.sel.add(path, "the browser JSON interface: Pyodide", "engine-pyodide")
        elif any(n in index.pyodide_closure for n in nodes):
            self.sel.reduced_parity(path, "in the Pyodide parity closure: reduced parity")
        if (not path.startswith("src/") or _under(path, EVALUATION_INPUTS)) and any(
                n in index.evaluation_closure for n in nodes):
            self.sel.add(path, "in the evaluation benchmark closure", "evaluation")
        if not path.startswith("src/") and any(n in index.browser_closure for n in nodes):
            self.sel.add(path, "used by the real-browser tests", "engine-browser")

    def _near(self, path: str, seeds: Iterable[str]) -> set[str]:
        """The tests to run for ``path`` among those that reach ``seeds``: the tests that read or import them directly,
        always, and each further import distance while all its tests fit ``NEAR_SECONDS``. What is left of that time goes
        to the tests named after the file and then to the first distance that did not fit, cheapest first: behind a hub
        the nearest tests come all at once."""
        index, reached, layer, distance = self.index, set(seeds), set(seeds), 0
        tests, beyond = index.tests_of(reached), set()
        while layer := set().union(*(index.reverse.get(n, ()) for n in layer)) - reached:
            reached |= layer
            found = index.tests_of(layer) - tests
            if distance and self._extra_seconds(tests | found) > NEAR_SECONDS:
                beyond = found
                break
            tests, distance = tests | found, distance + 1
        stem = path.rpartition("/")[2].split(".")[0].removeprefix("cli_").strip("_")
        named = {t for t in index.tests_of(index.dependents(seeds)) - tests if re.search(rf"_{re.escape(stem)}[_.]", t)}
        for candidates in (named, beyond - named):
            for test in sorted(candidates, key=lambda t: (index.weights[t], t)):
                if self._extra_seconds(tests | {test}) > NEAR_SECONDS:
                    break
                tests.add(test)
        return tests

    def _extra_seconds(self, tests: Iterable[str]) -> float:
        """The measured seconds of ``tests`` beyond the baseline, which runs anyway."""
        return self._seconds(t for t in tests if self.index.weights.get(t, 0) > QUICK_FILE_SECONDS
                             and t not in ANCHOR_TESTS)

    def _package(self, path: str) -> None:
        """What any change to the package runs besides the tests that reach it: the baseline and its physics domain."""
        self.sel.package = True
        for name, prefixes, pattern in DOMAINS:
            if path.startswith(prefixes):
                tests = {t for t in self.index.tests if re.search(pattern, t.rpartition("/")[2])}
                self.sel.add(path, f"{name}: {len(tests)} test file(s) of the domain", focused=tests)

    def _module(self, path: str, node: str, *, packaged: bool = False, why: str = "imported by") -> None:
        self._modules(path, [node], why, packaged=packaged)

    def _file(self, path: str, *, fallback_full: bool, why: str = "named by") -> bool:
        """Rule 5: the modules that name a non-Python file, mapped to tests by rule 2. ``False`` if none does. Outside
        ``src/`` the package's own modules are not readers: the installed package has no repository files, so a
        mention there is a docstring or comment."""
        consumers = self.index.consumers(path)
        if not path.startswith("src/"):
            consumers = {c for c in consumers if not self.index.node_paths.get(c, c).startswith("src/")}
        consumers = sorted(consumers)
        listers = sorted(self.index.listers_of(path) - set(consumers))
        if consumers:
            shown = ", ".join(self.index.node_paths.get(c, c) for c in consumers[:3])
            more = f" and {len(consumers) - 3} more" if len(consumers) > 3 else ""
            self._modules(path, consumers, f"{why} {shown}{more}")
        elif fallback_full:  # a directory listing does not stand in for a reader by name: the name may be built
            self.sel.add(path, "no consumer found by name: both legs full, Pyodide", "engine-pyodide", full=LEGS)
        if listers:
            self._modules(path, listers, f"a directory holding it is listed by {self.index.node_paths.get(listers[0])}")
        return bool(consumers)

    def _install_tests(self, path: str, why: str) -> None:
        self.sel.add(path, f"{why}: install tests focused", focused=self.index.install_tests, install=True)
        self.sel.floor |= self.index.install_tests  # on both legs: what installs is what each Python resolves

    # -- the rules

    def run(self) -> Plan:
        changed = {path for _, path in self.changes}
        for path in self.index.unparsed:
            if path in changed:
                self.sel.add(path, "does not parse, so its imports are unknown: both legs full", full=LEGS)
        if unchanged := [path for path in self.index.unparsed if path not in changed]:
            self.sel.add("*", f"{len(unchanged)} unchanged Python file(s) do not parse with this Python; their imports "
                         f"are not followed (first: {unchanged[0]})")
        for status, path in self.changes:
            self.sel.reasons.setdefault(path, [])
            self._rule(status, path)
            self._windows(status, path)
        return self._finish()

    def _rule(self, status: str, path: str) -> None:
        sel, index = self.sel, self.index
        deleted = status == "D"
        if path.endswith(".py"):
            sel.add(path, "Python file: changed-line lint", "repository")
        if deleted:
            sel.add(path, "deleted or renamed: links may point at it", "docs")
            engine_docs = [p for p in index.paths if p.startswith("docs/engine/") and p.endswith(".md")]
            if any(path in (text or "") for text in self.tree.read_heads(engine_docs).values()):
                self._modules(path, index.readers_of_dir("docs/engine"), "named in docs/engine, whose readers")
        if path.startswith(".github/"):  # 1. (ci.yml and this planner select everything: plan_changes)
            self._github(path)
        elif path.endswith(".md"):
            self._markdown(path, status)
        elif path == "uv.lock":  # every job that runs ``uv sync --locked``; the oldest leg then lowers the floors only
            sel.add(path, "lock: both legs full, Pyodide (its native side), browser, evaluation, lint environment",
                    "engine-pyodide", "engine-browser", "evaluation", "repository", full=LEGS)
        elif path == "pyproject.toml":
            self._pyproject(path)
        elif path.startswith("scripts/"):
            self._scripts(path)
        elif path.startswith("benchmarks/"):
            sel.add(path, "benchmark input", "evaluation")
            if path.endswith(".py"):
                self._module(path, node_of(path))
            else:
                self._file(path, fallback_full=False)
        elif path.startswith(("src/", "tests/")):
            self._source(status, path)
        elif path.endswith(".py"):
            self._module(path, node_of(path), why="importers of the deleted module" if deleted else "imported by")
        else:
            self._other(path)

    def _windows(self, status: str, path: str) -> None:
        """The Windows job: the printed-command module and the package modules that import it, the review output
        modules, the shell harness and the test files that import it, and the test files it runs. Nothing else."""
        if not path.endswith(".py"):
            return
        if path == SHELL_WORDS:
            reason = "the printed-command module: Windows shells"
        elif path in REVIEW_OUTPUT:
            reason = "writes the review output: Windows shells"
        elif path == SHELL_HARNESS:
            reason = "the executed-shell harness: Windows shells"
        elif path in {test.split("::", 1)[0] for test in WINDOWS_TESTS}:
            reason = "a test the Windows job runs: Windows shells"
        elif path.startswith("src/") and node_of(SHELL_WORDS) in self._direct_imports(status, path):
            reason = "prints commands (imports shell_words): Windows shells"
        elif TEST_FILE.match(path) and SHELL_HARNESS in self._direct_imports(status, path):
            reason = "runs commands through the shell harness: Windows shells (and runs there)"
            if status != "D":
                self.sel.windows_tests.add(path)
        elif path in self._windows_helpers():
            reason = "a helper the Windows tests import: Windows shells"
        else:
            return
        self.sel.add(path, reason, "windows")

    def _windows_helpers(self) -> set[str]:
        """The modules under ``tests/`` that are not test files and that the Windows tests import (directly or through
        other modules), and ``tests/conftest.py``, which pytest loads for them."""
        if self._helpers is None:
            index = self.index
            files = {test.split("::", 1)[0] for test in WINDOWS_TESTS} | {SHELL_HARNESS}
            reached = index.closure(node_of(path) for path in files if path in index.paths)
            paths = {index.node_paths.get(node, node) for node in reached}
            self._helpers = {path for path in paths if path.startswith("tests/") and path.endswith(".py")
                             and not TEST_FILE.match(path)} | {"tests/conftest.py"}
        return self._helpers

    def _direct_imports(self, status: str, path: str) -> set[str]:
        """What a file imports itself, at the head and at the base: a modified file that stops importing a module
        still selects what that module selected."""
        index = self.index
        imports = set() if status == "D" else set(index.edges.get(node_of(path), set()))
        text = None if status == "A" else self.tree.read_base(path)
        if text is not None:
            source, readers = index._read(path, text), set()
            imports |= source.imports.union(*(index._resolve(package, name, readers) for package, name in source.names))
        return imports

    def _other(self, path: str) -> None:
        sel, name = self.sel, path.rsplit("/", 1)[-1]
        if "/" not in path and (name.startswith(("LICENSE", "NOTICE")) or name in {"MANIFEST.in", ".gitattributes"}):
            sel.add(path, "distribution contents: candidate", "candidate")
            self._install_tests(path, "distribution contents")  # the wheel's licence files
            self._file(path, fallback_full=False, why="read by")
        elif path in {".editorconfig", ".gitignore"} or path.startswith("openspec/"):
            sel.add(path, "editor, ignore or proposal file: nothing to run")
        elif not self._file(path, fallback_full=False, why="read by"):
            # Not in a distribution (the sdist holds src/os_optics, docs/engine/README.md and LICENSE) and named by
            # no code: an image or a data file the guides link to, which the link check covers.
            sel.add(path, "no code names it and no distribution holds it: links only", "docs")

    def _github(self, path: str) -> None:
        sel = self.sel
        if path.startswith(".github/workflows/"):
            sel.add(path, "other workflow (not run on pull requests): repository", "repository")
        elif path == ".github/scripts/ci_pytest_shard.py":
            sel.add(path, "shard runner: both legs full, Pyodide", "repository", "engine-pyodide", full=LEGS)
        elif path == WEIGHTS:
            sel.add(path, "Engine shard weights: both legs full", "repository", full=LEGS)
        elif path == ".github/ci-shard-weights/engine-pyodide.json":
            sel.add(path, "Pyodide shard weights", "repository", "engine-pyodide")
        elif path == ".github/scripts/ci_evaluation_comparison.sh":
            sel.add(path, "evaluation comparison script", "repository", "evaluation")
        elif path.startswith(".github/scripts/tests/"):
            sel.add(path, "CI tooling tests", "repository")
        elif path.endswith(".md"):
            sel.add(path, "Markdown", "docs")
        elif path.startswith(".github/ISSUE_TEMPLATE/"):
            sel.add(path, "issue template: nothing to run")
        else:
            sel.add(path, "repository configuration", "repository")

    def _markdown(self, path: str, status: str) -> None:
        """Markdown runs nothing for prose. What a program reads in it selects the check that reads it: changed headings
        or link targets (and an added or removed page) the link check; changed tables, generated-region markers, code
        spans or blocks the tests that read this page; a changed command or Python example the check that runs it."""
        sel = self.sel
        base = markdown_parts(None if status == "A" else self.tree.read_base(path))
        head = markdown_parts(None if status == "D" else self.tree.read_head(path))
        if status in ("A", "D") or base.headings != head.headings or sorted(base.links) != sorted(head.links):
            sel.add(path, "a page, heading or link target changed: links and anchors", "docs")
        if path.startswith("src/"):  # package data: what the package reads, prose included
            sel.add(path, "package data: candidate", "candidate")
            self._file(path, fallback_full=False, why="read by")
        markup = sorted(base.tables) != sorted(head.tables) or base.comments != head.comments
        code = sorted(base.spans) != sorted(head.spans) or sorted(base.blocks) != sorted(head.blocks)
        if status == "D" or markup or code:  # what a test checks in a page: paths, names, versions, tables, examples
            self._page_readers(path)
        if status == "D":
            return
        if path == "docs/engine/README.md" and (markup or base.headings != head.headings
                                                or sorted(base.links) != sorted(head.links)):
            sel.add(path, "the PyPI description's structure changed: candidate (twine --strict)", "candidate")
        if path == QUICKSTART_PAGE and _first_python(base) != _first_python(head):
            sel.add(path, "the Python example check_quickstart.py runs in the clean install: candidate", "candidate")
        before = _commands(base)
        if status == "A":  # a page moved here: the commands of a page deleted in the same change are not new
            before += [c for s, p in self.changes if s == "D" and p.endswith(".md")
                       for c in _commands(markdown_parts(self.tree.read_base(p)))]
        for words in _new(_commands(head), before):  # a command line that is new or changed
            self._command(path, words)
        if not sel.reasons.get(path):
            sel.add(path, "prose only: nothing to run")

    def _page_readers(self, path: str) -> None:
        """The tests that read a page by name. Scripts that name a page are their jobs' business (check_docs.py,
        check_quickstart.py and check_dist.py have rules of their own), and a package docstring is not a reader."""
        readers = sorted(c for c in self.index.consumers(path) if self.index.node_paths.get(c, c).startswith("tests/"))
        if readers:
            shown = ", ".join(self.index.node_paths.get(c, c) for c in readers[:3])
            self._modules(path, readers, f"read by {shown}" + (f" and {len(readers) - 3} more" if len(readers) > 3
                                                                else ""))

    def _command(self, path: str, words: list[str]) -> None:
        """A documented command line: the existing check that runs it."""
        sel, shown = self.sel, " ".join(words)[:80]
        if words[:2] == ["uv", "run"] or words[0] == "uvx":  # ``uv run [options] <program>``: the program's command
            start = 2 if words[0] == "uv" else 1
            words = next((words[i:] for i in range(start, len(words)) if words[i] in COMMAND_PROGRAMS), words)
        if "install" in words and words[0] in {"pip", "pip3", "pipx", "uv", "uvx", "python", "python3", "py"}:
            # the candidate installs this package: ``pip install`` alone names a step, and another package (the kit,
            # os-optics-lc) is not what the candidate builds
            targets = [w.strip("\"'") for w in words[words.index("install") + 1:] if not w.startswith("-")]
            if any(re.fullmatch(r"os[-_]optics(\[[^\]]*\])?([<>=!~].*)?", t) or t.endswith(".whl") for t in targets):
                sel.add(path, f"install command `{shown}`: candidate clean install", "candidate")
            return
        if words[0] in {"python", "python3", "py"} and words[1:3] == ["-m", "os_optics"]:
            words = ["os-optics", *words[3:]]
        if words[0] == "os-optics":
            self._cli_command(path, [w for w in words[1:3] if re.fullmatch(r"[a-z][a-z0-9-]*", w)], shown)
            return
        for word in words:
            name = word.split("::", 1)[0]
            if TEST_FILE.match(name) and name in self.index.paths:
                sel.add(path, f"`{shown}` runs {name}", focused=[name])
            elif name in SCRIPT_JOBS:
                sel.add(path, f"`{shown}` runs {name}: {SCRIPT_JOBS[name]}", SCRIPT_JOBS[name])
            elif name.endswith(".py") and name in self.index.paths and not name.startswith("tests/"):
                self._module(path, node_of(name), why=f"`{shown}` runs {name}, reached by")

    def _cli_command(self, path: str, sub: list[str], shown: str) -> None:
        """The tests that run ``os-optics`` with these subcommand words (an argument list ``"project", "run"``), and the
        candidate when the clean-install quickstart runs it."""
        if not sub:
            return
        quoted = r"\s*,\s*".join(rf"[\"']{re.escape(w)}[\"']" for w in sub)
        pattern = re.compile(quoted + (r"\s*[,\])]" if len(sub) == 1 else ""))
        runners = sorted(p for p, src in self.index.sources.items() if pattern.search(src.text)
                         and (TEST_FILE.match(p) or p in SCRIPT_JOBS))
        tests = [p for p in runners if TEST_FILE.match(p)]
        if tests:
            self.sel.add(path, f"`{shown}`: {len(tests)} test file(s) run it", focused=tests)
        for script in (p for p in runners if p in SCRIPT_JOBS):
            self.sel.add(path, f"`{shown}`: run by {script}", SCRIPT_JOBS[script])
        if not runners:
            self.sel.add(path, f"`{shown}`: no check runs it (run it from the checkout)")

    def _pyproject(self, path: str) -> None:
        sel = self.sel
        try:
            head = _flatten_toml(tomllib.loads(self.tree.read_head(path) or ""))
            base = _flatten_toml(tomllib.loads(self.tree.read_base(path) or ""))
        except tomllib.TOMLDecodeError:
            sel.everything(path, "pyproject.toml does not parse: everything but the browser", browser=False)
            return
        for key in sorted(set(head) | set(base)):
            if head.get(key) == base.get(key):
                continue
            if key == "project.dependencies":
                sel.add(path, f"{key}: both legs full, Pyodide, candidate, evaluation", "engine-pyodide", "candidate",
                        "evaluation", full=LEGS)
            elif key == "project.requires-python":
                sel.add(path, f"{key}: both legs full, Pyodide, candidate, evaluation", "engine-pyodide", "candidate",
                        "evaluation", full=LEGS)
            elif key in DESCRIPTIVE_METADATA:  # what an index shows: the built metadata and what reads the file
                sel.add(path, f"{key}: descriptive metadata: candidate", "candidate")
                self._file(path, fallback_full=False, why="read by")
            elif key == "project.optional-dependencies":
                sel.add(path, f"{key}: both legs full, candidate", "candidate", full=LEGS)
            elif key.startswith("tool.pytest"):  # every job that runs pytest on the suite reads it
                sel.add(path, f"{key}: both legs full, Pyodide, browser, evaluation", "engine-pyodide",
                        "engine-browser", "evaluation", full=LEGS)
            elif key == "dependency-groups" or key.startswith(("tool.ruff", "tool.coverage")):
                sel.add(path, f"{key}: repository", "repository")
            elif key == "build-system" or key.startswith(("tool.hatch", "project.")):
                sel.add(path, f"{key}: packaging metadata: candidate", "candidate")
                self._install_tests(path, key)
                self._file(path, fallback_full=False, why="read by")
            else:
                sel.add(path, f"{key}: no rule for this key: both legs full", full=LEGS)

    def _scripts(self, path: str) -> None:
        sel = self.sel
        sel.add(path, "repository script", "repository")
        name = path.rsplit("/", 1)[-1]
        if path.startswith("scripts/tests/"):
            return
        if "requirements" in name and path.count("/") == 1:
            sel.add(path, "pinned build or check tools: candidate", "candidate")
            self._install_tests(path, "pinned build tools")
        if path in SCRIPT_JOBS:
            sel.add(path, f"run by {SCRIPT_JOBS[path]}", SCRIPT_JOBS[path])
        if path.startswith("scripts/viewer-bundle/"):
            sel.add(path, "viewer bundle input: browser", "engine-browser")
            readers = {s for s, src in self.index.sources.items() if "viewer-bundle" in src.text}
            if readers:
                self._modules(path, [node_of(r) for r in readers], "viewer-bundle named by tests and sources")
        if path.endswith(".py"):
            self._module(path, node_of(path))
        else:
            self._file(path, fallback_full=False)

    def _source(self, status: str, path: str) -> None:
        sel, index = self.sel, self.index
        deleted = status == "D"
        node = node_of(path)
        if path.startswith("src/"):
            self._package(path)
        if path.endswith(".py"):
            in_src = path.startswith("src/")
            why = "importers of the deleted module" if deleted else "imported by"
            self._module(path, node, packaged=in_src, why=why)
            if in_src:
                if status in "AD":
                    sel.add(path, "module added or removed: wheel contents: candidate", "candidate")
                    parent = node.rsplit(".", 1)[0]
                    if listers := sorted(index.listers.get(parent, ())):  # pkgutil.iter_modules(package.__path__)
                        self._modules(path, listers, f"the modules of {parent} are listed by")
                if node in index.entry_modules:
                    sel.add(path, "command entry point: candidate", "candidate")
                    self._install_tests(path, "command entry point")
                if path.startswith(("src/os_optics/viewer/", "src/os_optics/optical_view/")):
                    sel.add(path, "viewer or optical view: browser", "engine-browser")
            elif TEST_FILE.match(path) and not deleted:
                sel.add(path, "changed test file", focused={path})
                sel.floor.add(path)
                if path in index.pyodide_tests:
                    sel.add(path, "has Pyodide tests", "engine-pyodide")
                if path in index.install_tests:
                    sel.add(path, "has install tests", install=True)
                if path in index.browser_tests:
                    sel.add(path, "real-browser test", "engine-browser")
            return
        # 5. non-Python files under src/ and tests/
        self._file(path, fallback_full=True)
        if path.startswith("src/"):
            sel.add(path, "package data: candidate", "candidate")
            self._modules(path, [], "packaged with every source file read by", packaged=True)
            if path.startswith("src/os_optics/viewer/"):
                sel.add(path, "viewer asset: browser", "engine-browser")
        if path.startswith("tests/pyodide/"):
            sel.add(path, "Pyodide harness", "engine-pyodide")
        workflow = self.tree.read_head(".github/workflows/ci.yml") or ""
        if path.startswith("tests/fixtures/") and path in workflow:
            sel.add(path, "fixture of the candidate assembly smoke", "candidate")

    # -- the result

    def _finish(self) -> Plan:
        sel, index = self.sel, self.index
        jobs = set(sel.jobs)
        if not _evaluation_allowed(self.event):
            jobs.discard("evaluation")
        install = sel.install or FLOOR in sel.full_legs  # a full leg runs the install tests whatever the markers
        excluded = set(index.browser_tests) | index.pyodide_only | (set() if install else index.install_only)
        quick = {t for t in index.tests if index.weights[t] <= QUICK_FILE_SECONDS} if sel.package else set()
        anchors = set(ANCHOR_TESTS) if sel.package else set()
        wanted = {PRIMARY: sel.focused | quick | anchors, FLOOR: sel.floor | quick}
        legs, files = {}, {}
        for leg in LEGS:
            chosen = sorted(f for f in wanted[leg] if f in index.paths and TEST_FILE.match(f) and f not in excluded)
            seconds = self._seconds(chosen)
            too_big = leg == PRIMARY and bool(chosen) and seconds >= FULL_SHARE * index.suite_seconds
            if too_big and leg not in sel.full_legs:
                sel.reasons.setdefault("*", []).append(f"the focused set is half the suite or more ({seconds:.0f} s): "
                                                       f"{leg} full")
            files[leg] = []
            if leg in sel.full_legs or too_big:
                legs[leg] = {"mode": "full", "shards": FULL_SHARDS}
            elif chosen:
                files[leg] = chosen
                shards = min(max(math.ceil(seconds / SECONDS_PER_SHARD), 1), FULL_SHARDS, len(chosen))
                legs[leg] = {"mode": "focused", "shards": shards}
            else:
                legs[leg] = {"mode": "none", "shards": 0}
        if any(legs[leg]["mode"] != "none" for leg in LEGS):
            jobs.add("engine")
        if jobs & {"engine", "engine-pyodide", "engine-browser"}:
            jobs.add("public-catalog")
        jobs.add("plan")
        markers = "not pyodide" if install else "not pyodide and not install"
        reasons = [(path, "; ".join(why) if why else "no job") for path, why in sel.reasons.items()]
        covered = {test.split("::", 1)[0] for test in WINDOWS_TESTS}
        windows = [*WINDOWS_TESTS, *sorted(t for t in sel.windows_tests if t in index.paths and t not in covered)]
        return Plan([job for job in JOBS if job in jobs], legs, files[PRIMARY], self._seconds(files[PRIMARY]),
                    index.suite_seconds, markers, reasons, windows_tests=windows, floor=files[FLOOR],
                    pyodide_reduced="engine-pyodide" in jobs and not sel.pyodide_full)


def plan_changes(changes: Sequence[tuple[str, str]], tree: Tree, event: str = "pull_request") -> Plan:
    """The plan for ``(status, path)`` changes of ``tree`` (status ``A``/``M``/``D``; a rename as ``D`` old + ``A``
    new)."""
    planner = _Planner(changes, tree, event)
    for status, path in planner.changes:
        if path in (".github/workflows/ci.yml", ".github/scripts/ci_plan.py"):
            plan = plan_everything(f"{path}: defines or plans every CI job", event)
            plan.reasons = [(path, "defines or plans every CI job: everything")]
            return plan
    return planner.run()


# ------------------------------------------------------------------------------------------------------------ landing


def passed_suites(commit: str) -> set[int]:
    """The check suites of ``commit`` in which this workflow's ``plan`` (named so only for a pull request against main)
    and ``CI result`` both succeeded, from the checks API. Raises when it cannot be read."""
    names: dict[int, set[str]] = defaultdict(set)
    for name in ("plan", "CI result"):
        query = urllib.parse.urlencode({"check_name": name, "per_page": 100})
        request = urllib.request.Request(
            f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/commits/{commit}/check-runs?{query}",
            headers={"Accept": "application/vnd.github+json", "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"})
        with urllib.request.urlopen(request, timeout=20) as response:
            runs = json.load(response)["check_runs"]
        for run in runs:
            if run["name"] == name and run["conclusion"] == "success" and run["app"]["slug"] == "github-actions":
                names[run["check_suite"]["id"]].add(name)
    return {suite for suite, found in names.items() if len(found) == 2}


def landing_proof(base: str, head: str, suites: Callable[[str], set[int]] = passed_suites,
                  cwd: str | None = None) -> str | None:
    """The pull-request head whose passed ``CI result`` covers the pushed merge ``head``, or ``None``.

    The merge must have ``base`` (main before the push) and that head as its parents, the head must already contain
    ``base`` and the two trees must be equal: then the pull request's trial merge had this same tree and base, so its
    run made this same selection on these same files. Anything else, or an unreadable answer, is no proof."""
    try:
        parents = _git(["rev-list", "--parents", "-n", "1", head], cwd).decode().split()[1:]
        if len(parents) != 2 or parents[0] != base:
            return None
        topic = parents[1]
        if _git(["merge-base", base, topic], cwd).decode().strip() != base:
            return None
        if _git(["rev-parse", f"{head}^{{tree}}"], cwd) != _git(["rev-parse", f"{topic}^{{tree}}"], cwd):
            return None
        return topic if suites(topic) else None
    except (subprocess.CalledProcessError, http.client.HTTPException, OSError, LookupError, TypeError,
            ValueError) as error:
        print(f"no landing proof: {type(error).__name__}: {error}", file=sys.stderr)
        return None


def landing_smoke(plan: Plan, tree: Tree, topic: str) -> Plan:
    """What a proven landing still runs of ``plan``: the link check and tooling as selected and, when anything else was
    selected, the distribution of the landed commit and the baseline on the primary leg."""
    jobs = {"plan"} | ({"docs", "repository"} & set(plan.selected))
    legs = {leg: {"mode": "none", "shards": 0} for leg in LEGS}
    tests: list[str] = []
    seconds = 0.0
    if set(plan.selected) - {"plan", "docs", "repository"}:
        index = Index(tree)
        excluded = set(index.browser_tests) | index.pyodide_only | index.install_only
        tests = sorted(t for t in index.tests if t not in excluded
                       and (t in ANCHOR_TESTS or index.weights[t] <= QUICK_FILE_SECONDS))
        seconds = sum(index.weights[t] for t in tests)
        jobs.add("candidate")
        if tests:
            jobs |= {"engine", "public-catalog"}
            legs[PRIMARY] = {"mode": "focused", "shards": max(math.ceil(seconds / SECONDS_PER_SHARD), 1)}
    reason = f"this tree passed CI result at the pull request's head {topic}: landing smoke"
    return Plan([job for job in JOBS if job in jobs], legs, tests, seconds, plan.suite_seconds,
                "not pyodide and not install", [("*", reason)])


# ------------------------------------------------------------------------------------------------------------- verify


def verify(selected_text: str | None, needs_text: str | None) -> tuple[bool, list[str]]:
    """Every selected job succeeded and every other job was skipped. Returns (passed, report lines)."""
    try:
        selected = json.loads(selected_text or "")
        if (not isinstance(selected, list) or "plan" not in selected
                or not all(isinstance(job, str) for job in selected)):
            raise ValueError
    except ValueError:
        return False, [f"the plan gave no job selection ({selected_text!r}): the plan job failed or did not run"]
    try:
        needs = json.loads(needs_text or "")
        if not isinstance(needs, dict):
            raise ValueError
    except ValueError:
        return False, [f"the needs context is not a JSON object ({needs_text!r})"]
    ok, lines = True, [f"{'job':<16} {'selected':<9} {'result':<10} verdict"]
    for job in sorted(set(needs) | set(selected), key=lambda j: (JOBS.index(j) if j in JOBS else len(JOBS), j)):
        wanted = job in selected
        result = str((needs[job].get("result") if isinstance(needs.get(job), dict) else None) or "missing")
        good = result == "success" if wanted else result == "skipped"
        ok &= good
        lines.append(f"{job:<16} {'yes' if wanted else 'no':<9} {result:<10} {'ok' if good else 'NOT ACCEPTED'}")
    return ok, lines


# ---------------------------------------------------------------------------------------------------------------- CLI


def github_outputs(outputs: Mapping[str, str]) -> str:
    """``$GITHUB_OUTPUT`` lines: ``key=value``, or the delimited form for a value that holds a line break."""
    lines = []
    for key, value in outputs.items():
        if "\n" in value or "\r" in value:
            delimiter = "CI_PLAN_EOF"
            while delimiter in value:
                delimiter += "_"
            lines.append(f"{key}<<{delimiter}\n{value}\n{delimiter}\n")
        else:
            lines.append(f"{key}={value}\n")
    return "".join(lines)


def _write(name: str | None, text: str) -> None:
    if name:
        with open(name, "a", encoding="utf-8") as handle:
            handle.write(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    plan_parser = commands.add_parser("plan", help="select the jobs for a change")
    plan_parser.add_argument("--base", help="base commit (default: env PLAN_BASE; none = everything)")
    plan_parser.add_argument("--head", default="HEAD", help="head commit (default HEAD)")
    plan_parser.add_argument("--all", action="store_true", help="select everything")
    plan_parser.add_argument("--event", help="event name (default: env GITHUB_EVENT_NAME, else pull_request)")
    plan_parser.add_argument("--json", action="store_true", help="print the plan as JSON")
    commands.add_parser("verify", help="check the results of the selected jobs (env SELECTED, NEEDS)")
    args = parser.parse_args(argv)

    if args.command == "verify":
        ok, lines = verify(os.environ.get("SELECTED"), os.environ.get("NEEDS"))
        print("\n".join(lines))
        print("CI result: " + ("every selected job passed" if ok else "FAILED"))
        _write(os.environ.get("GITHUB_STEP_SUMMARY"), "## CI result\n\n```\n" + "\n".join(lines) + "\n```\n")
        return 0 if ok else 1

    event = args.event or os.environ.get("GITHUB_EVENT_NAME") or "pull_request"
    base = (args.base if args.base is not None else os.environ.get("PLAN_BASE", "")).strip()
    head = resolve(args.head, fetch=False)
    if head is None:
        print(f"cannot resolve the head commit {args.head!r}", file=sys.stderr)
        return 2
    if args.all:
        plan = plan_everything("--all: everything", event)
    elif not base or ZERO.match(base):
        plan = plan_everything("no base commit: everything", event)
    elif (resolved := resolve(base)) is None:
        plan = plan_everything(f"base {base} cannot be resolved: everything", event)
    else:
        try:
            tree = git_tree(resolved, head)
            plan = plan_changes(git_changes(resolved, head), tree, event)
            if event == "push" and (topic := landing_proof(resolved, head)):
                plan = landing_smoke(plan, tree, topic)
        except subprocess.CalledProcessError as error:  # the diff or a blob of the commits cannot be read
            plan = plan_everything(f"git failed ({' '.join(map(str, error.cmd[:3]))}): everything", event)
    _write(os.environ.get("GITHUB_OUTPUT"), github_outputs(plan.outputs()))
    _write(os.environ.get("GITHUB_STEP_SUMMARY"), plan.summary())
    print(json.dumps(plan.as_json(), indent=1) if args.json else plan.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
