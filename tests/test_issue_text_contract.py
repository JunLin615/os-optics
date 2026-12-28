"""The text contract of ``ValidationIssue`` (``errors/issues.py``): ``message`` states the finding, ``suggested_action`` is a
step inside the tool that obtains the missing value or decision, absent where none exists, and the action is never part of
the message. Checked structurally over the fixture scenes and over scenes that raise the notices whose message once ended
with their action (withheld bounds: ``test_closed_return_search.py``; a detector's measured facts:
``test_diagnostic_outcomes.py``)."""

from __future__ import annotations

import re

import pytest
from fixture_scenes import FIXTURES

from os_optics import validate
from os_optics.errors.issue_facts import issue_fact_keys


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_fixture_issues_keep_facts_separate_from_actions(fixture):
    for issue in validate(FIXTURES[fixture]()).issues:
        missing = set(issue_fact_keys(issue.code)).difference(issue.numerical_context)
        assert not missing, (issue.code, issue.location, missing)
        assert not issue.suggested_action or issue.suggested_action not in issue.message
        assert 0 < len(issue.message) <= 220, issue
        assert not re.search(r"[.!?]\s+[A-Z]", issue.message), issue


def test_action_literals_across_all_codes_do_not_prescribe_optical_design_changes():
    """Cover producers beyond the fixtures, including conditional actions and module constants."""
    import ast
    from pathlib import Path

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
