"""The text contract of ``ValidationIssue`` (``errors/issues.py``): ``message`` states the finding, ``suggested_action`` is a
step inside the tool that obtains the missing value or decision, absent where none exists, and the action is never part of
the message. Checked structurally over the fixture scenes and over scenes that raise the notices whose message once ended
with their action (withheld bounds: ``test_closed_return_search.py``; a detector's measured facts:
``test_diagnostic_outcomes.py``)."""

from __future__ import annotations

import pytest
from fixture_scenes import FIXTURES

from os_optics import validate


def _violations(issues) -> list[tuple[str, str | None]]:
    return [(i.code.value, i.location) for i in issues if i.suggested_action and i.suggested_action in i.message]


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_no_fixture_issue_repeats_its_action_in_its_message(fixture):
    result = validate(FIXTURES[fixture]())
    assert not _violations(result.issues)


def test_action_literals_across_all_codes_do_not_prescribe_optical_design_changes():
    """Cover producers beyond the fixtures, including conditional actions and module constants."""
    import ast
    from pathlib import Path
    import re

    import os_optics

    design_change = re.compile(
        r"\b(?:move|turn|flip|enlarge|realign|recentre|narrow|rotate|lengthen|tilt|open|aim|place|align|reduce) "
        r"(?:the |a |an |your )?(?:element|beam|mirror|grating|grooves|light|sensor|detector|rod|source|plane|crystal|"
        r"modulator|aperture|clear aperture|observation plane|phase gradient|optic axis|power)\b"
        r"|\b(?:add a sensor|use a smaller beam|use a larger active area|send purely TE|change the geometry)\b", re.I)
    offenders = []
    root = Path(os_optics.__file__).parent
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "action" not in text.lower():
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.keyword) and node.arg == "suggested_action":
                expression = node.value
            elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id.lower().endswith("action")
                                                       for t in node.targets):
                expression = node.value
            else:
                continue
            for term in ast.walk(expression):
                if isinstance(term, ast.Constant) and isinstance(term.value, str) and design_change.search(term.value):
                    offenders.append((str(path.relative_to(root)), term.lineno, term.value))
    assert not offenders
