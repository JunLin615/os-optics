"""Offline documentation checks for this repository.

Checks that relative links and anchors in Markdown files resolve inside the repository, and
that there is a page for each supported language: both READMEs exist, and every page in
docs/en has a docs/zh-CN page of the same name and the reverse. Wording, heading depth and the
position of content within a page are editorial and not checked (CONTRIBUTING.md, "What a
check asserts"). Prints one compact JSON line; exit 0 = clean, 1 = problems.

    python scripts/check_docs.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules"}
PAIRS = (("README.md", "README.zh-CN.md"),)

FENCE = re.compile(r"^\s*(```|~~~)")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
HTML_REF = re.compile(r"""(?:href|src)=["']([^"']+)["']""")


def markdown_files() -> list[Path]:
    files = []
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts[:-1]) or not path.is_file():
            continue
        if rel.parts[0].startswith(".") and rel.parts[0] != ".github":
            continue
        if path.suffix == ".md":
            files.append(path)
    return files


def prose_lines(text: str) -> list[tuple[int, str]]:
    """Lines outside fenced code blocks, with 1-based numbers."""
    lines, fenced = [], False
    for number, line in enumerate(text.splitlines(), 1):
        if FENCE.match(line):
            fenced = not fenced
            continue
        if not fenced:
            lines.append((number, line))
    return lines


def headings(text: str) -> list[tuple[int, str]]:
    return [(len(m.group(1)), m.group(2)) for _, line in prose_lines(text) if (m := HEADING.match(line))]


def slug(title: str) -> str:
    title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title)
    return re.sub(r"[^\w\- ]", "", title.strip().lower()).replace(" ", "-")


def anchors(path: Path) -> set[str]:
    seen: dict[str, int] = {}
    result = set()
    for _, title in headings(path.read_text(encoding="utf-8")):
        base = slug(title)
        count = seen.get(base, 0)
        seen[base] = count + 1
        result.add(base if count == 0 else f"{base}-{count}")
    return result


def check_links(path: Path, problems: list[str]) -> None:
    text = path.read_text(encoding="utf-8")
    rel = path.relative_to(ROOT).as_posix()
    for number, line in prose_lines(text):
        for target in LINK.findall(line) + HTML_REF.findall(line):
            if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I):
                continue
            file_part, _, anchor = target.partition("#")
            destination = (path.parent / file_part).resolve() if file_part else path
            if not destination.exists():
                problems.append(f"{rel}:{number}: link target not found: {target}")
                continue
            try:
                destination.relative_to(ROOT)
            except ValueError:
                problems.append(f"{rel}:{number}: link leaves the repository: {target}")
                continue
            if anchor and destination.suffix == ".md" and anchor not in anchors(destination):
                problems.append(f"{rel}:{number}: anchor not found: {target}")


def check_pairs(problems: list[str]) -> None:
    pairs = list(PAIRS)
    english, chinese = ROOT / "docs" / "en", ROOT / "docs" / "zh-CN"
    names = {p.name for p in english.glob("*.md")} | {p.name for p in chinese.glob("*.md")}
    pairs += [(f"docs/en/{name}", f"docs/zh-CN/{name}") for name in sorted(names)]
    for first, second in pairs:
        a, b = ROOT / first, ROOT / second
        if not (a.exists() and b.exists()):
            problems.append(f"missing language pair: {first} / {second}")


def main() -> int:
    problems: list[str] = []
    files = markdown_files()
    for path in files:
        check_links(path, problems)
    check_pairs(problems)
    print(json.dumps({"status": "FAIL" if problems else "OK", "files": len(files), "problems": problems},
                     ensure_ascii=False, separators=(",", ":")))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
