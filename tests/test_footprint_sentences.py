"""Footprint notices keep ray counts and powers in context even with long component identifiers."""

from helpers import run
from test_central_obstruction import _project as obstructed, _stop
from test_geometric_power_basis import _run as geometric_run, _two_stops
from test_light_beside_lens import _project as beside, _thin
from test_notice_sentences import _follows_the_rule, _issues


def test_geometric_and_annular_power_findings_follow_the_sentence_rule():
    for issue in _issues(geometric_run(_two_stops(1.0, 0.5)), "GEOMETRIC_POWER_BASIS"):
        _follows_the_rule(issue)
    result = run(obstructed(0.5, extra=(_stop("S" * 128, 20.0, 0.6),)))
    for issue in _issues(result, "GAUSSIAN_CENTRAL_OBSTRUCTION", "ANNULAR_BEAM_NOT_FOLLOWED"):
        _follows_the_rule(issue)
    name = "L" * 128
    for issue in _issues(run(beside(_thin(name))), "GAUSSIAN_CENTRAL_OBSTRUCTION"):
        assert issue.numerical_context["owner_id"] == name
        _follows_the_rule(issue)
