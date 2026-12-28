"""Check all declared facts against references from the optical fixture."""

from os_optics.errors.issue_facts import issue_fact_keys


def assert_facts(issue, **expected):
    assert set(issue_fact_keys(issue.code)) == set(expected)
    for key, reference in expected.items():
        assert issue.numerical_context[key] == reference, (issue.code, key)
