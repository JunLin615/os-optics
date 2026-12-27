"""Explicit alternative assemblies with unverified mating geometry.

These are separate choices in a pinned library. An input cannot supply measurements,
change the grade of a dimension, or relax an existing catalog assembly.
"""

from copy import deepcopy

from .component_trials import TrialError

SCOPE = "ASSUMED_REFERENCE"
ACTION = "REFERENCE_ASSEMBLY"
_BASES = {"DOCUMENTED", "MEASURED", "SELECTED", "DERIVED", "INFERRED", "ASSUMED"}
_KINDS = {"reference_screen", "reference_post", "reference_ring", "reference_mirror"}


def _labels(values):
    return isinstance(values, list) and bool(values) and all(isinstance(x, str) and x.strip() for x in values)


def validate(spec):
    evidence = spec.get("reference")
    if (
        spec["kind"] not in _KINDS
        or not _labels(spec.get("requires"))
        or ACTION not in spec["requires"]
        or not _labels(spec.get("missing"))
        or not isinstance(evidence, dict)
        or evidence.keys() != {"parameters", "warnings"}
        or not _labels(evidence["warnings"])
        or not isinstance(evidence["parameters"], dict)
    ):
        raise TrialError("INVALID_REFERENCE_RECIPE")
    assumed = False
    for key, fact in evidence["parameters"].items():
        if (
            not key.strip()
            or not isinstance(fact, dict)
            or fact.get("value") is None
            or not isinstance(fact.get("basis"), str)
            or fact["basis"] not in _BASES
            or not isinstance(fact.get("source"), str)
            or not fact["source"].strip()
            or type(fact.get("uses_assumptions", False)) is not bool
            or (fact.get("uses_assumptions") and fact["basis"] in {"MEASURED", "DOCUMENTED"})
        ):
            raise TrialError("INVALID_REFERENCE_PARAMETER", parameter=key)
        assumed |= fact["basis"] == "ASSUMED"
    if not assumed:
        raise TrialError("REFERENCE_ASSUMPTION_REQUIRED")


def _mark(state, sku):
    """Mark only this group's placements and hardware, never the pinned identities or ordinary plan."""
    rows = [p for p in state.rows.values() if p["group"] == state.group]
    target = [p for p in rows if p["sku"] == sku]
    if len(target) != 1 or state.group not in state.holes.values():
        raise TrialError("REFERENCE_ATTACHMENT_REQUIRED")
    (node,) = target
    seen = set()
    while node["id"] != state.board_id:
        if node["group"] != state.group or node["id"] in seen or node["parent"] not in state.rows:
            raise TrialError("REFERENCE_ATTACHMENT_REQUIRED")
        seen.add(node["id"])
        node = state.rows[node["parent"]]
    for row in [*rows, *state.extras, *state.removed, *state.joints]:
        if row.get("group") == state.group:
            row["placement_basis"] = SCOPE


def place(planner, state, spec, choice):
    from .composition_parts import fields, stage_fields

    validate(spec)
    if ACTION not in choice.get("approve", []):
        raise TrialError("APPROVAL_REQUIRED", actions=[ACTION])
    if spec["kind"] == "reference_ring":
        from .reference_ring import place as solve

        stage_fields(choice)
    elif spec["kind"] == "reference_screen" and "observation" in choice:
        from .project_screen import place as solve

        fields(choice, "observation", "grid", "spot_yz_mm")
    elif spec["kind"] == "reference_screen":
        from .reference_screen import place as solve

        fields(choice, "grid", "target_endpoint_mm")
    elif spec["kind"] == "reference_post":
        from .reference_post import place as solve

        fields(choice, "grid")
    else:
        from .reference_mirror import place as solve

        fields(choice, "grid")
    detail = solve(planner, state, spec, choice)
    _mark(state, spec["sku"])
    if "receiver" in detail:
        # The spot, stand height and selected rod in the standalone example are not this placement.
        original = spec["reference"]
        return dict(**detail, scope=SCOPE, missing=spec["missing"], reference=dict(
            parameters={k: v for k, v in original["parameters"].items()
                        if k not in {"panel_height_mm", "post_insertion_mm", "replacement_post_mm", "direction"}},
            warnings=["Substitute screen fixture. Support fit and clamping are assumed."],
        ))
    # Users who need real fit must still resolve missing evidence, even when a pose is available.
    return dict(**detail, scope=SCOPE, missing=spec["missing"], reference=deepcopy(spec["reference"]))
