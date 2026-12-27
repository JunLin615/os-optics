"""Fit a reviewed support to a stationary Project optic on the imported board."""

from copy import deepcopy
from itertools import product
from math import dist

from .component_trials import TrialError
from .composition_layout import Layout
from .kernel.geometry import AXIS_NORM_TOL, PREVIEW_POSITION_TOL_MM, Pose, q_conj, q_mul, rotate, sub, yaw_quaternion


def align(local_optic: Pose, target: Pose) -> Pose:
    """Map the signed axis of a round optic to the target with a vertical post. Preserve the target's roll."""
    def direction(pose):
        axis = rotate(pose.rotation, (0.0, 0.0, 1.0))
        if abs(axis[2]) > AXIS_NORM_TOL:
            raise TrialError("HORIZONTAL_OPTICAL_AXIS_REQUIRED")
        return yaw_quaternion(axis[:2])

    yaw = q_mul(direction(target), q_conj(direction(local_optic)))
    return Pose(sub(target.position, rotate(yaw, local_optic.position)), yaw)


def land(planner, state, choice, parts, position, place):
    """Try the reachable grid points independently. A specified hole is a lock, never a preference."""
    if "grid" in choice:
        return place(state, choice["grid"])
    fork = planner.catalog.member(parts["fork_sku"]).fork
    lo, hi = fork.slot_start_mm, fork.slot_end_mm
    holes = []
    for ij in product(*map(range, state.board.hole_count)):
        offset = dist(state.grid(ij), position)
        if lo - PREVIEW_POSITION_TOL_MM <= offset <= hi + PREVIEW_POSITION_TOL_MM:
            holes.append((abs(offset - (lo + hi) / 2), ij))
    failures = []
    best = None
    for _, ij in sorted(holes):
        draft = deepcopy(state, {id(x): x for x in (state.identities, state.board, state.project)})
        try:
            result = place(draft, list(ij))
        except TrialError as exc:
            failures.append(dict(grid=list(ij), reason=exc.code, details=exc.details))
            continue
        if best is None or len(draft.risks) < len(best[0].risks):
            best = draft, result
        if len(draft.risks) == len(state.risks):
            break
    if best is None:
        raise TrialError("NO_REACHABLE_SUPPORT", position_mm=position, failures=failures)
    state.__dict__.update(best[0].__dict__)
    return best[1]


def screen(planner, rows, instance, *, geometry_only=False, sku=None):
    """Probe one free target on an isolated board per candidate. Never persist an approval or an edit."""
    from .composition_feedback import blockers

    if not planner.native:
        raise TrialError("BASE_PLAN_REQUIRED")
    revision = planner.native[0]
    board = planner.catalog.member(revision.item(revision.board_item_id).identity.opensci_sku)
    base = Layout(planner, board, {})
    item = base.targets.get(instance) if isinstance(instance, str) else None
    if item is None:
        raise TrialError("PROJECT_TARGET_REQUIRED", instance=instance)
    if item not in base.anchors or base.rows[item]["parent"] is not None:
        raise TrialError("PROJECT_TARGET_UNAVAILABLE", instance=instance)
    component = next(part for part in base.project["components"] if part["instance_id"] == instance)
    role = component["optical_role"]
    matches, rejected = {}, {}
    for name, row in rows.items():
        target = row.get("project_target")
        seat = row.get("project_seat")
        loaded = bool(seat and role == ("mirror" if seat["kind"] == "front_mirror" else "lens"))
        if not loaded and target != role and not (target == "optic" and base.rows[item]["role"] == "OPTIC"):
            continue
        actions = list(row.get("requires", []))
        proposal = dict(recipe=name, instance=instance)
        if loaded:
            from .project_seat import actions as seat_actions

            actions = seat_actions(row)
            proposal["project_seat"] = True
        elif geometry_only:
            if row["kind"] not in ("fixed_lens", "post"):
                continue
            actions.append("GEOMETRY_ONLY")
        options = [actions]
        if loaded or row["kind"] in ("post", "fixed_lens", "iris", "lens_tube", "tube_clamp"):
            options.append([*actions, "RESELECT_SUPPORT"])
        if loaded or row["kind"] in ("post", "fixed_lens"):
            options.extend(([*actions, "RESELECT_POST"], [*actions, "RESELECT_SUPPORT", "RESELECT_POST"]))
        for required in options:
            probe = Layout(planner, board, {"check_openings": True} if loaded else {})
            probe.group = "candidate"
            try:
                planner._place(probe, dict(proposal, approve=required))
                result = probe.results[probe.group]
                if result["scope"] in ("LOCAL_ONLY", "ALIGN_ONLY", "VIRTUAL_ONLY"):
                    raise TrialError("MISSING_CONNECTION_INPUT", scope=result["scope"])
            except ValueError as error:
                rejected[name] = dict(sku=row["sku"], reason=str(error), details=getattr(error, "details", {}))
                # A different post cannot repair a refused optic, an unreviewed jaw position or a bad datum.
                if ((loaded or row["kind"] in ("post", "fixed_lens")) and "RESELECT_SUPPORT" in required
                        and str(error) != "NO_COMPATIBLE_HOLDER"):
                    break
                continue
            rejected.pop(name, None)
            matches[name] = dict(
                sku=row["sku"], kind=seat["kind"] if loaded else row["kind"], requires=required, scope=result["scope"],
                choice=proposal, risks=probe.risks,
                **({"refinements": probe.refinements} if probe.refinements else {}),
                **({"part_settings": row["part_settings"]} if "part_settings" in row else {}),
                **({"conditions": result["conditions"], "project_seat": row["project_seat"]} if loaded else {}),
                holes=[list(h) for h, owner in probe.holes.items() if owner == probe.group],
                **{k: result[k] for k in ("seat", "fit", "placement", "limits", "unverified", "holder_sku",
                                         "holder_reselected", "insertion_mm", "post_sku", "reference_post_sku",
                                         "post_reselected", "post_fit") if k in result},
            )
            break
    if geometry_only and base.rows[item]["role"] == "OPTIC":
        from .centering_sleeve import suggest

        suggest(planner, base, item, sku, matches, rejected)
    for failure in rejected.values():
        failure["diagnosis"] = blockers(failure["reason"], failure["details"], revision)
    geometry = planner.native[1].optic_mechanics(revision.item(item))
    dimensions = {} if geometry is None else dict(
        category=geometry.category, shape=geometry.shape.value, size_mm=geometry.size_mm,
        thickness_mm=geometry.thickness_mm, axial_extent_mm=[geometry.axial_min_mm, geometry.axial_max_mm],
    )
    return dict(
        bindings=dict(planner.pins), board_sku=board.identity, instance=instance, optical_sku=base.rows[item]["sku"],
        optic_dimensions=dimensions,
        scope="CANDIDATE_SCREENING_ONLY", geometry_only=geometry_only, recipes=matches, rejected=rejected,
    )
