"""Trace nested placement refusals back to the affected support without authorizing a change."""

from collections import Counter

from .interfaces import chain_items


def leaves(reason, details):
    """Wrappers such as NO_COMPATIBLE_SUPPORT can contain successful fits with only grid conflicts."""
    failures = details.get("failures") or []
    if failures:
        for failure in failures:
            yield from leaves(failure["reason"], failure.get("details", {}))
    else:
        yield reason, details


def blockers(reason, details, revision=None):
    """Group repeat trials by cause, retaining the full distances and rejected grids in the original details."""
    counts = Counter()
    hits = Counter()
    for code, cause in leaves(reason, details):
        counts[code] += 1
        if code == "INTER_GROUP_COLLISION":
            hits.update(cause["items"])
        if "obstacle_group" in cause:
            hits[cause["obstacle"]] += 1
        if code == "BOARD_HOLE_OCCUPIED" and "owner" in cause:
            hits[cause["owner"]] += 1
    result = dict(causes=dict(counts))
    if hits:
        result["conflicting_items"] = dict(hits.most_common())
        result["retry"] = "REVIEW_FREE_FIXATIONS_OR_GROUP_ORDER"
    elif "SIZE_MISMATCH" in counts or "BARE_PARALLEL_PLATE_REQUIRED" in counts or "LENS_TUBE_NO_RADIAL_OVERLAP" in counts:
        result["retry"] = "CHECK_CONTACT_GEOMETRY"
    elif reason in ("NO_COMPATIBLE_SUPPORT", "NO_COMPATIBLE_HOLDER", "INCOMPATIBLE_SUPPORT"):
        result["retry"] = "CHECK_POST_HOLDER_AND_HEIGHT"
    if hits and revision:
        hardware = []
        for item in revision.items:
            if not item.mounting or not item.design_instance_id:
                continue
            chain = chain_items(revision, item.item_id)
            owners = [h for h in chain.values() if h.item_id in hits]
            if not owners:
                continue
            fixing = next((h for h in chain.values() if h.placement and h.placement.fixation), None)
            hardware.append(dict(instance=item.design_instance_id, items=[h.item_id for h in owners],
                                 fixing_id=fixing.item_id if fixing else None,
                                 holes=list(fixing.placement.fixation.board_holes) if fixing else [],
                                 pinned_hardware=[h.item_id for h in chain.values() if h.pinned]))
        if hardware:
            result["base_supports"] = hardware
            result["inspect"] = "os-optics assembly plan alternatives PLAN --instance ID --fixations"
    return result


def _conflicts(failures):
    """Only a prior group can be displaced. A base part or a reservation needs an agent decision."""
    for failure in failures:
        for code, cause in leaves(failure["reason"], failure["details"]):
            if code == "INTER_GROUP_COLLISION":
                other = cause["items"][1]
                if "." in other:
                    yield failure["group"], other.partition(".")[0]
            elif code == "BOARD_HOLE_OCCUPIED" and "owner" in cause:
                yield failure["group"], cause["owner"]
            elif cause.get("obstacle_group"):
                yield failure["group"], cause["obstacle_group"]


def retry_orders(request, groups, solve):
    """Promote a blocked group ahead of a conflicting unlocked peer. Each attempt gets a fresh ledger."""
    from .component_trials import TrialError

    by_id = {g["id"]: g for g in groups}
    first = tuple(by_id)
    queue, seen = [first], {first}
    history, failures = [], []
    tried = 0
    prior_skipped = 0
    coverage = {}
    remaining = request.get("budget")
    while queue and len(history) < request["order_budget"] and remaining != 0:
        order = queue.pop(0)
        try:
            result = solve([by_id[name] for name in order], remaining)
        except TrialError as exc:
            if exc.code not in ("FIXED_LAYOUT_REJECTED", "NO_ALLOWED_LAYOUT", "SEARCH_BUDGET_EXHAUSTED"):
                raise
            count = exc.details["attempts"]
            tried += count
            if remaining is not None:
                remaining -= count
            history.append(dict(order=list(order), attempts=count, reason=exc.code))
            if "skipped" in exc.details:
                prior_skipped += exc.details["skipped"]
                history[-1].update(skipped=exc.details["skipped"], untested=exc.details["untested"])
                coverage = dict(allowed=tried + prior_skipped + exc.details["untested"],
                                skipped=prior_skipped, untested=exc.details["untested"],
                                stop_reason=exc.details["stop_reason"], budget_exhausted=exc.details["budget_exhausted"])
            failures.extend(exc.details["failures"])
            if exc.code == "SEARCH_BUDGET_EXHAUSTED":
                raise TrialError(exc.code, attempts=tried, orders=history, failures=failures, **coverage) from exc
            for blocked, owner in _conflicts(exc.details["failures"]):
                if owner not in by_id or by_id[blocked].get("locked") or by_id[owner].get("locked"):
                    continue
                i, j = order.index(owner), order.index(blocked)
                if i >= j:
                    continue
                nxt = (*order[:i], blocked, *order[i:j], *order[j + 1:])
                if nxt not in seen:
                    queue.append(nxt)
                    seen.add(nxt)
            continue
        search = result["search"]
        history.append(dict(order=list(order), attempts=search["attempts"]))
        if "skipped" in search:
            history[-1].update(skipped=search["skipped"], untested=search["untested"])
            search["skipped"] += prior_skipped
        search.update(orders=history, attempts=tried + search["attempts"],
                      allowed=tried + prior_skipped + search["allowed"],
                      failures=failures + search["failures"])
        return result
    reason = "SEARCH_BUDGET_EXHAUSTED" if queue else history[-1]["reason"]
    if coverage and queue:
        coverage.update(stop_reason="ATTEMPT_LIMIT" if remaining == 0 else "ORDER_LIMIT",
                        budget_exhausted=True, pending_orders=len(queue))
    raise TrialError(reason, attempts=tried, orders=history, failures=failures, **coverage)
