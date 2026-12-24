"""Build a development wheel of a chosen commit, or of the checkout with its local edits, without a tracked version edit.

    python scripts/dev_wheel.py --out DIR                     # HEAD (refused when the checkout has local edits)
    python scripts/dev_wheel.py --out DIR --revision REV      # any commit this clone has, whatever is checked out
    python scripts/dev_wheel.py --out DIR --working-tree      # the checkout: edits, deletions and new unignored files
    python scripts/dev_wheel.py --out DIR --version V         # exactly this version instead of the generated one

The sources are staged in a temporary folder, and only ``__version__`` is rewritten there: ``<stated>+git.<commit[:7]>``,
with ``.d<tree[:7]>`` for local edits. The wheel is built with pip (or uv, in an environment without pip) in an isolated
build environment, so it needs none of the pinned release tools. ``scripts/build_dist.py`` stays the build of a release.

Prints one JSON document and writes it to ``DIR/os-optics.build.json``: ``commits`` says which sources were used,
``builds`` which file they gave (version, SHA-256, Engine build id, build backend). Exit 0 on success, 1 on a failure, which
leaves no record of an earlier run in ``DIR``.

What the version changes: the Engine build id (``os_optics.manifest.build``) starts with the version and hashes every
``.py`` file, ``_version.py`` included, so two wheels of one commit with different versions have different build ids, and
the documents that name their Engine (run manifests, scenes, drawings, assembly validations) differ in those fields and in
their own content hashes. The schema, model and numerical-config versions, the packaged data and the calculation are the
commit's own, so the Project, input and result hashes of a simulation do not change.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import Parser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dist  # noqa: E402
from build_dist import DISTRIBUTION, PACKAGE, BuildError  # noqa: E402

ROOT = build_dist.ROOT
REPOSITORY = "https://github.com/JunLin615/os-optics.git"
VERSION_FILE = build_dist.VERSION_FILE.relative_to(build_dist.ROOT).as_posix()
RECORD = f"{DISTRIBUTION}.build.json"


def git(*args: str, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(["git", *args], cwd=ROOT, env={**os.environ, **(env or {})}, capture_output=True,
                          text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise BuildError(f"git {args[0]} failed: {proc.stderr.strip()[-1000:]}")
    return proc.stdout


def commit_source(revision: str) -> dict:
    """The ``commits`` entry of a commit in this clone."""
    try:
        commit = git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}").strip()
    except BuildError:
        raise BuildError(f"{revision!r} is no commit of {ROOT}; fetch it first (git fetch origin)") from None
    return {"repo": REPOSITORY, "commit": commit, "from": revision, "path": str(ROOT),
            "tree": git("rev-parse", commit + "^{tree}").strip()}


def checkout_source() -> dict:
    """HEAD of a checkout without local edits."""
    if git("status", "--porcelain"):
        raise BuildError("the checkout has local edits or new files: pass --working-tree to build them, or "
                         "--revision HEAD to build the commit without them")
    return {**commit_source("HEAD"), "from": "checkout"}


def working_tree_source(objects: Path) -> tuple[dict, dict[str, str]]:
    """The checkout as it is now, and the git environment that can read its tree. The tree is recorded through a copy of
    the index and an object store of its own (``objects``), so the clone's index and objects stay as they are."""
    source = {**commit_source("HEAD"), "from": "checkout"}
    objects.mkdir()
    index = objects.parent / "index"
    # With its time: Git compares it with the times of the files to find an edit made right after the index was written.
    shutil.copy2(ROOT / git("rev-parse", "--git-path", "index").strip(), index)
    env = {"GIT_INDEX_FILE": str(index), "GIT_OBJECT_DIRECTORY": str(objects),
           "GIT_ALTERNATE_OBJECT_DIRECTORIES": str((ROOT / git("rev-parse", "--git-path", "objects").strip()).resolve())}
    git("add", "--all", env=env)
    source["tree"] = git("write-tree", env=env).strip()
    edits = git("diff", "--cached", "--name-only", "--no-renames", "-z", "HEAD", env=env).split("\0")
    if any(edits):
        source["local_edits"] = [name for name in edits if name]
    return source, env


def dev_version(stated: str, source: dict) -> str:
    """The generated version of ``source``, in the normal form a wheel is named with: PEP 440 reads an all-digit part
    of a local version as a number, without leading zeros."""
    commit = source["commit"][:7]
    local = f"git.{int(commit) if commit.isdecimal() else commit}"
    return f"{stated}+{local}" + (f".d{source['tree'][:7]}" if source.get("local_edits") else "")


def stage(source: dict, folder: Path, version: str | None, env: dict[str, str] | None = None) -> tuple[str, str]:
    """Unpack the tree of ``source`` into ``folder`` and write the version there; the stated and the written version."""
    archive = folder.with_suffix(".tar")
    git("archive", "--format=tar", f"--output={archive}", source["tree"], env=env)
    with tarfile.open(archive) as tar:
        tar.extractall(folder, filter="data")
    path = folder / VERSION_FILE
    if not path.is_file():
        raise BuildError(f"{source['commit']} has no {VERSION_FILE}")
    text = path.read_bytes().decode("utf-8")
    stated = build_dist.source_version(text)
    version = version or dev_version(stated, source)
    text = re.sub(r'^(__version__\s*=\s*)"[^"]+"', lambda match: f'{match.group(1)}"{version}"', text, count=1, flags=re.M)
    path.write_bytes(text.encode("utf-8"))
    return stated, version


def build_wheel(folder: Path, outdir: Path, epoch: str) -> Path:
    outdir.mkdir()
    if importlib.util.find_spec("pip"):
        command = [sys.executable, "-m", "pip", "wheel", "--disable-pip-version-check", "--no-deps",
                   "--wheel-dir", str(outdir), str(folder)]
    elif uv := shutil.which("uv"):
        command = [uv, "build", "--wheel", "--python", sys.executable, "--out-dir", str(outdir), str(folder)]
    else:
        raise BuildError("neither pip in this Python nor uv on PATH: one of them builds the wheel")
    proc = subprocess.run(command, cwd=outdir, env={**os.environ, "SOURCE_DATE_EPOCH": epoch}, capture_output=True,
                          text=True)
    wheels = sorted(outdir.glob("*.whl"))
    if proc.returncode != 0 or len(wheels) != 1:
        raise BuildError("the wheel build failed:\n" + proc.stdout[-3000:] + proc.stderr[-3000:])
    return wheels[0]


def check_wheel(wheel: Path, folder: Path, version: str) -> str:
    """Refuse a wheel that is not the staged package under ``version``; the build backend that wrote it."""
    package = folder / "src" / PACKAGE
    staged = {f"{PACKAGE}/{p.relative_to(package).as_posix()}": p.read_bytes() for p in package.rglob("*") if p.is_file()}
    with zipfile.ZipFile(wheel) as archive:
        packed = {name: archive.read(name) for name in archive.namelist() if name.startswith(PACKAGE + "/")}
        info = {name.rpartition("/")[2]: Parser().parsestr(archive.read(name).decode("utf-8"))
                for name in archive.namelist() if name.endswith((".dist-info/METADATA", ".dist-info/WHEEL"))}
    differing = sorted(name for name in staged.keys() | packed.keys() if staged.get(name) != packed.get(name))
    if differing:
        raise BuildError(f"{wheel.name} differs from its sources in {differing[:10]}")
    named = wheel.name.split("-")[1]  # in normal form, whatever --version was
    if not named == info["METADATA"]["Version"] == version:
        raise BuildError(f"the wheel is named version {named}, its sources state {version}: pass --version {named}")
    return info["WHEEL"]["Generator"]


def build(outdir: Path, *, revision: str | None = None, working_tree: bool = False, version: str | None = None) -> dict:
    (outdir / RECORD).unlink(missing_ok=True)  # a run that fails leaves no earlier record
    if version is not None and not re.fullmatch(r"[A-Za-z0-9.!+_-]+", version):
        raise BuildError(f"{version!r} is no version")
    with tempfile.TemporaryDirectory(prefix="os-optics-dev-") as temporary:
        scratch = Path(temporary)
        env = None
        if working_tree:
            source, env = working_tree_source(scratch / "objects")
        else:
            source = checkout_source() if revision is None else commit_source(revision)
        stated, version = stage(source, scratch / "source", version, env)
        epoch = git("log", "-1", "--format=%ct", source["commit"]).strip()
        built = build_wheel(scratch / "source", scratch / "dist", epoch)
        backend = check_wheel(built, scratch / "source", version)
        outdir.mkdir(parents=True, exist_ok=True)
        wheel = outdir / built.name
        shutil.copyfile(built, wheel)
    record = {"commits": {DISTRIBUTION: source},
              "builds": {DISTRIBUTION: {
                  "commit": source["commit"], "tree": source["tree"], "version": version, "source_version": stated,
                  "wheel": wheel.name, "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(), "path": str(wheel),
                  "engine_build_id": build_dist.engine_build_id(wheel), "backend": backend}}}
    (outdir / RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, metavar="DIR", help="folder for the wheel and its record")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--revision", metavar="REV", help="commit, branch or tag of this clone to build")
    source.add_argument("--working-tree", action="store_true", help="build the checkout with its local edits")
    parser.add_argument("--version", metavar="V", help="the whole version of the wheel (default: generated)")
    args = parser.parse_args(argv)
    try:
        record = build(args.out.resolve(), revision=args.revision, working_tree=args.working_tree, version=args.version)
    except (BuildError, OSError) as exc:
        print(f"dev_wheel: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
