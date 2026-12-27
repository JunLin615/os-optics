"""Offline assembly overlays. The ordinary plan, component trials and local evidence stay independently bound."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from itertools import product
from math import prod
import re

from ..local import load_public_catalog
from .component_trials import ComponentTrials, TrialError, encode, parse_object, trial_document
from .composition_layout import Layout
from .kernel.catalog import KBoard, KernelCatalog, KMount, KPost
from .mechanical import MechanicalSources
from .part_settings import read_settings
from .placement_search import PlacementSearch, progress
from .workflow import open_plan

LIBRARY = "opensci.assembly_plan.composition_inputs"
SCHEMA = "opensci.assembly_plan.composition"


def digest(value):
    return sha256(encode(value)).hexdigest()


def _validate(request):
    if not isinstance(request, dict) or request.keys() - {
        "board_sku",
        "groups",
        "occupied",
        "obstacles_mm",
        "budget",
        "order_budget",
        "base_digest",
        "check_openings",
        "stage_targets",
        "check_receivers",
    }:
        raise TrialError("INVALID_COMPOSITION_REQUEST")
    if type(request.get("check_openings", False)) is not bool:
        raise TrialError("INVALID_OPENING_CHECK")
    if type(request.get("check_receivers", False)) is not bool:
        raise TrialError("INVALID_RECEIVER_CHECK")
    groups = request.get("groups")
    if not isinstance(groups, list) or not isinstance(request.get("board_sku"), str):
        raise TrialError("BOARD_AND_GROUPS_REQUIRED")
    if type(request.get("budget", 1)) is not int or request.get("budget", 1) < 1:
        raise TrialError("INVALID_SEARCH_BUDGET")
    if type(request.get("order_budget", 1)) is not int or request.get("order_budget", 1) < 1:
        raise TrialError("INVALID_ORDER_BUDGET")
    if any(not isinstance(request.get(key, []), list) for key in ("occupied", "obstacles_mm")):
        raise TrialError("INVALID_RESERVATIONS")
    for box in request.get("obstacles_mm", []):
        if (
            not isinstance(box, list)
            or len(box) != 6
            or not all(type(x) in (int, float) for x in box)
            or not all(lo < hi for lo, hi in zip(box[:3], box[3:]))
        ):
            raise TrialError("INVALID_KEEPOUT")
    names = set()
    for group in groups:
        if (
            not isinstance(group, dict)
            or group.keys() - {"id", "choices", "locked", "require_board"}
            or not isinstance(group.get("id"), str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]+", group["id"])
            or group["id"] in names
            or type(group.get("locked", False)) is not bool
            or type(group.get("require_board", False)) is not bool
            or not isinstance(group.get("choices"), list)
            or not group["choices"]
        ):
            raise TrialError("INVALID_GROUP")
        names.add(group["id"])
        for c in group["choices"]:
            if (
                not isinstance(c, dict)
                or not isinstance(c.get("recipe"), str)
                or not isinstance(c.get("approve", []), list)
                or any(not isinstance(a, str) for a in c.get("approve", []))
            ):
                raise TrialError("INVALID_CHOICE")
    targets = request.get("stage_targets", {})
    if (not isinstance(targets, dict) or targets.keys() - names
            or any(not isinstance(v, str) or not v for v in targets.values())):
        raise TrialError("INVALID_STAGE_TARGETS")
    for group in groups:
        name = group["id"]
        # None means no receiver. Never silently substitute an empty plate or a different terminal.
        assigned = set()
        for choice in group["choices"]:
            observation = choice.get("observation")
            if "observation" in choice and (name in targets or not isinstance(observation, str) or not observation):
                raise TrialError("INVALID_OBSERVATION_TARGET", group=name)
            if "receiver" in choice and name not in targets:
                raise TrialError("STAGE_TARGET_REQUIRED", group=name)
            assigned.add(targets[name] if "receiver" in choice else observation)
        if len(assigned) > 1:
            raise TrialError("MIXED_RECEIVER_CHOICES", group=name)
    return sorted(groups, key=lambda g: (not g.get("locked"), len(g["choices"])))


class CompositionPlanner:
    """Only reviewed recipes can contribute facts. Each trial starts with a fresh resource ledger."""

    def __init__(self, mechanical: bytes, optical: bytes, library: bytes, *, trusted_sha256: str, plan=None):
        if sha256(library).hexdigest() != trusted_sha256:
            raise TrialError("COMPOSITION_LIBRARY_DIGEST_MISMATCH")
        doc = parse_object(library)
        if doc.get("schema") != LIBRARY or doc.get("schema_version") != "1.0":
            raise TrialError("INVALID_COMPOSITION_LIBRARY")
        self.pins = dict(mechanical_sha256=sha256(mechanical).hexdigest(), optical_sha256=sha256(optical).hexdigest())
        if doc.get("bindings") != self.pins:
            raise TrialError("STALE_COMPOSITION_INPUTS")
        self.pins["library_sha256"] = trusted_sha256
        self.mechanical = mechanical
        self.optical = optical
        self.sources = MechanicalSources.of(mechanical)
        if self.sources.documents[0].document.schema_version != "1.3":
            raise TrialError("EMBEDDED_COMPONENT_INPUT_REQUIRED")
        self.catalog = KernelCatalog.from_sources(self.sources)
        self.identities = {r["opensci_sku"]: r for r in parse_object(mechanical)["identities"]}
        self.trials = {}
        if not isinstance(doc.get("libraries", {}), dict):
            raise TrialError("INVALID_COMPOSITION_LIBRARY")
        for pin, subdoc in doc.get("libraries", {}).items():
            if not isinstance(subdoc, str):
                raise TrialError("INVALID_COMPOSITION_LIBRARY")
            # Validate each file on its own. Never turn interface-only entries into release candidates.
            engine = ComponentTrials(mechanical, optical, subdoc.encode(), trusted_sha256=pin)
            for row in engine.candidates()["candidates"]:
                sku = row["sku"]
                if sku in self.identities:
                    raise TrialError("COMPONENT_IDENTITY_CONFLICT", sku=sku)
                self.trials[sku] = engine
                self.identities[sku] = engine.inspect(sku)["identity"]
        self.recipes = doc.get("recipes")
        if (
            not isinstance(self.recipes, dict)
            or not self.recipes
            or any(
                not isinstance(s, dict) or not isinstance(s.get("sku"), str) or not isinstance(s.get("kind"), str)
                for s in self.recipes.values()
            )
        ):
            raise TrialError("INVALID_COMPOSITION_LIBRARY")
        empty = {}
        for spec in self.recipes.values():
            if spec["kind"] == "empty" and "identity" not in spec:
                # An unloaded trial of an existing mount must use its own catalog identity.
                # A candidate cannot replace the seat, thread, post restrictions or collision profile.
                mount = self.catalog.member(spec["sku"])
                post = self.catalog.member(spec["support"]["post_sku"])
                if (
                    not isinstance(mount, KMount)
                    or not isinstance(post, KPost)
                    or spec["adapter"] is not None
                    or "PLAIN_STUD" not in mount.fastening_options
                    or not mount.accepts_post(post)
                    or mount.centre_height_mm != spec["centre_height_mm"]
                    or "EMPTY_MOUNT" not in spec["requires"]
                ):
                    raise TrialError("INCOMPATIBLE_EMPTY_MOUNT")
            if "identity" in spec:
                part = spec["identity"]
                sku = spec["sku"]
                if (
                    spec["kind"] != "empty" or not isinstance(part, dict)
                    or part.get("opensci_sku") != sku or part.get("kind") != "MOUNT"
                    or sku in self.identities or (sku in empty and empty[sku] != part)
                ):
                    raise TrialError("COMPONENT_IDENTITY_CONFLICT", sku=sku)
                empty[sku] = part
            if spec["kind"].startswith("reference_"):
                from .composition_reference import validate

                validate(spec)
                if spec["kind"] == "reference_screen" and "parameters" in spec:
                    request, _ = self.component(spec["sku"]).inputs(spec["sku"], spec["case"])
                    for key in ("beam_mm", "direction", "spot_yz_mm"):
                        if spec["parameters"].get(key) != request.get(key):
                            raise TrialError("INCONSISTENT_SCREEN_INPUT", parameter=key)
        if empty:
            # Empty mounts have no optical case. Validate their public geometry just as for
            # components, but never put a preview identity into the ordinary support solver.
            trial_document(mechanical, list(empty.values()))
            self.identities.update(empty)
        self.part_settings = read_settings(doc, self.identities)
        for spec in self.recipes.values():
            if "project_seat" in spec:
                from .project_seat import validate

                validate(spec, self.identities.get(spec["sku"], {}))
        self.native = None
        self.path = plan
        if plan is not None:
            # Parse the same pinned bytes once for the native plan and every candidate on its board.
            self.optical = load_public_catalog(optical)
            for trial in dict.fromkeys(self.trials.values()):
                trial._optical = self.optical
            self._bind()

    def _bind(self):
        base = open_plan(self.path, catalog=load_public_catalog(self.optical), mechanical=self.sources)
        revision = base.head
        checked = base.check(revision.revision)
        if base.verify() or checked.validation.status.value != "PASS" or revision.status.counts.error:
            raise TrialError("INVALID_BASE_PLAN")
        self.native = revision, base.context(revision), checked.findings
        self.pins["base_digest"] = revision.content_digest

    def component_candidates(self, *, kind=None, match=None):
        """Expose the cases from all synchronized subcatalogs with each one's scope intact."""
        rows = []
        for trial in dict.fromkeys(self.trials.values()):
            result = trial.candidates(kind=kind, match=match)
            rows.extend(dict(row, scope=result["scope"]) for row in result["candidates"])
        rows.sort(key=lambda row: row["sku"])
        return dict(scope="ASSEMBLY_CATALOG", bindings=dict(self.pins), count=len(rows), candidates=rows)

    def component(self, sku):
        if not isinstance(sku, str) or sku not in self.trials:
            raise TrialError("COMPONENT_NOT_LISTED", sku=sku, remedy="Check assembly plan compose list --sku SKU.")
        return self.trials[sku]

    def candidates(self, sku=None, *, instance=None, geometry_only=False, observation=None):
        from .composition_target import screen

        if observation is not None:
            from .composition_receivers import candidates

            if instance is not None or geometry_only:
                raise TrialError("CONFLICTING_COMPOSITION_TARGETS")
            return candidates(self, observation, sku)
        rows = {}
        for name, spec in self.recipes.items():
            if sku is not None and sku not in (spec["sku"], spec.get("payload")):
                continue
            rows[name] = {
                k: deepcopy(spec[k])
                for k in (
                    "sku",
                    "kind",
                    "case",
                    "requires",
                    "limits",
                    "payload",
                    "stage",
                    "missing",
                    "support",
                    "conditions",
                    "parameters",
                    "collision",
                    "mounting",
                    "host_recipe",
                    "project_seat",
                    "grid",
                )
                if k in spec
            }
            if spec["sku"] in self.part_settings:
                rows[name]["part_settings"] = deepcopy(self.part_settings[spec["sku"]])
            if spec["kind"].startswith("reference_"):
                from .composition_reference import SCOPE

                rows[name].update(scope=SCOPE, reference=deepcopy(spec["reference"]))
            elif spec["kind"] in ("post", "fixed_lens", "iris", "laser_clamp", "lens_tube", "tube_clamp"):
                engine = self.trials.get(spec["sku"])
                try:
                    target = engine.project_target(spec["sku"], spec["case"]) if engine and "case" in spec else None
                except TrialError as exc:
                    if exc.code not in ("BLOCKED_OPTICAL_PATH", "OUTSIDE_CLAMP_DIAMETER_RANGE"):
                        raise
                    continue
                if target and target["role"] != "observation":
                    rows[name]["project_target"] = target["role"]
        if instance is not None:
            return screen(self, rows, instance, geometry_only=geometry_only, sku=sku)
        if geometry_only:
            raise TrialError("PROJECT_INSTANCE_REQUIRED")
        result = dict(bindings=dict(self.pins), recipes=rows)
        if self.part_settings:
            result["part_settings"] = deepcopy({k: v for k, v in self.part_settings.items() if sku is None or k == sku})
        return result

    def _place(self, state, choice):
        name = choice["recipe"]
        spec = self.recipes.get(name)
        if spec is None and name.startswith("centering-sleeve:"):
            from .centering_sleeve import specification

            spec = specification(self, name)
        if not spec:
            raise TrialError("UNKNOWN_RECIPE", recipe=name)
        loaded = "project_seat" in choice
        required = spec.get("requires", [])
        project_screen = spec["kind"] == "reference_screen" and "observation" in choice
        if project_screen:
            from .composition_receivers import screen_actions

            required = screen_actions(spec)
        if loaded:
            from .project_seat import actions

            if choice["project_seat"] is not True or "project_seat" not in spec or not self.native:
                raise TrialError("PROJECT_SEAT_UNAVAILABLE")
            required = actions(spec)
        missing = sorted(set(required) - set(choice.get("approve", [])))
        if missing:
            raise TrialError("APPROVAL_REQUIRED", actions=missing)
        if not loaded and "GEOMETRY_ONLY" in choice.get("approve", []) and (
            "instance" not in choice or spec["kind"] not in ("post", "fixed_lens", "centering_sleeve")
        ):
            raise TrialError("GEOMETRY_PREVIEW_REQUIRES_PROJECT_OPTIC")
        try:
            if loaded:
                from .project_seat import place
            else:
                from .composition_parts import place

            result = place(self, state, deepcopy(spec), choice)
        except (TypeError, KeyError, AttributeError, StopIteration) as exc:
            raise TrialError("INVALID_RECIPE_INPUT", recipe=name) from exc
        metadata = dict(conditions=spec.get("conditions", []))
        if project_screen:
            metadata = dict(conditions=["PROJECT_OBSERVATION", "ASSUMED_FIXTURE"])
        if loaded:
            metadata = dict(reference=dict(project_seat=spec["project_seat"], support=spec["support"]))
        elif "instance" in choice and spec["kind"] in ("post", "fixed_lens", "iris", "lens_tube", "tube_clamp"):
            metadata = dict(reference={k: spec[k] for k in ("conditions", "parameters", "support") if k in spec})
        state.results[state.group] = dict(
            choice=choice,
            sku=spec["sku"],
            limits=(["STATIC_PREVIEW_ONLY", "NO_OPTICAL_REVALIDATION"] if project_screen
                    else spec["project_seat"]["limits"] if loaded else spec.get("limits", [])),
            **metadata,
            **result,
        )

    def _solve(self, request, locks, *, legacy=False):
        request = parse_object(encode(request))
        groups = _validate(request)
        if request.get("base_digest") != self.pins.get("base_digest"):
            raise TrialError("STALE_BASE_PLAN")
        if request.get("check_receivers") and not self.native:
            raise TrialError("BASE_PLAN_REQUIRED")
        board = self.catalog.member(request["board_sku"])
        if not isinstance(board, KBoard):
            raise TrialError("UNKNOWN_BOARD")
        if not groups and not locks and not self.native:
            raise TrialError("BOARD_AND_GROUPS_REQUIRED")
        if not locks.keys() <= {g["id"] for g in groups}:
            raise TrialError("LOCKED_GROUP_REMOVED")

        def attempt(order, budget):
            return self._try_order(request, locks, board, order, budget, legacy=legacy)

        if "order_budget" in request:
            from .composition_feedback import retry_orders

            return retry_orders(request, groups, attempt)
        return attempt(groups, request.get("budget"))

    def _try_order(self, request, locks, board, groups, budget, *, legacy=False):
        from .composition_stage import detector_offsets

        options = []
        for g in groups:
            choices = g["choices"]
            if g["id"] in locks:
                if not g.get("locked"):
                    raise TrialError("LOCKED_GROUP_CHANGED", group=g["id"])
                choices = [c for c in choices if encode(c) == encode(locks[g["id"]]["choice"])]
                if not choices:
                    raise TrialError("LOCKED_GROUP_CHANGED", group=g["id"])
            options.append(choices)
        total = prod(map(len, options))
        targets = request.get("stage_targets")
        # Reuse only the invariant leading groups. Every alternative receives a private ledger.
        prefix = next((i for i, choices in enumerate(options) if len(choices) > 1), 0)
        cached = None
        best_score = None
        best = None
        failures = []
        tried = 0
        trials = None if legacy else PlacementSearch(options)
        choice_indices = {id(c): i for group in groups for i, c in enumerate(group["choices"])}
        for sequence in (product(*options) if legacy else trials):
            if tried == budget:
                break
            tried += 1
            start = prefix if cached else 0
            state = (deepcopy(cached, {id(x): x for x in (cached.identities, cached.board, cached.project)})
                     if cached else Layout(self, board, request, legacy=legacy))
            try:
                for i, (g, c) in enumerate(zip(groups[start:], sequence[start:], strict=True), start):
                    if i == prefix and prefix and cached is None:
                        cached = deepcopy(state, {id(x): x for x in (state.identities, state.board, state.project)})
                    state.group = g["id"]
                    self._place(state, c)
                    solved = state.results[state.group]
                    if g.get("require_board") and solved["scope"] in {"LOCAL_ONLY", "ALIGN_ONLY", "VIRTUAL_ONLY"}:
                        raise TrialError("MISSING_CONNECTION_INPUT", scope=solved["scope"], missing=solved["missing"])
                    if state.group in locks and digest(state.results[state.group]) != digest(locks[state.group]):
                        raise TrialError("LOCKED_PLACEMENT_CHANGED")
                    if targets and state.group in targets:
                        detector_offsets(state, {state.group: targets[state.group]})
            except (TrialError, ValueError) as error:
                failure = dict(group=state.group, recipe=c["recipe"], reason=str(error),
                               details=getattr(error, "details", {}))
                if trials is not None:
                    trials.reject(i)
                    failure.update(choice_index=choice_indices[id(c)], skipped=trials.span - 1)
                failures.append(failure)
                continue
            distances = [row["distance_mm"] for row in detector_offsets(state, targets).values()]
            score = (len(state.risks), max(distances, default=0), sum(distances))
            if best is None or score < best_score:
                best, best_score = state, score
            if not any(score):
                break
        optimal = best is not None and not any(best_score)
        if legacy:
            stats = dict(attempts=tried, allowed=total, budget_exhausted=not optimal and tried < total)
        else:
            stats = progress(total, tried, trials.skipped, optimal=optimal)
        if not best:
            reason = (
                "SEARCH_BUDGET_EXHAUSTED"
                if stats["budget_exhausted"]
                else ("FIXED_LAYOUT_REJECTED" if total == 1 else "NO_ALLOWED_LAYOUT")
            )
            raise TrialError(reason, failures=failures, **(dict(attempts=tried) if legacy else stats))
        output = best.export()
        if targets:
            output["screening"]["detector_offsets"] = detector_offsets(best, targets)
        if best.check_receivers:
            from .composition_receivers import report

            output["screening"]["receivers"] = report(best)
        return dict(
            request=request,
            search=dict(failures=failures, **stats),
            **output,
        )

    def _replay(self, requests, *, legacy_count=0):
        if self.path is not None:
            self._bind()
        history, locks = [], {}
        for index, request in enumerate(requests, 1):
            if not isinstance(request, dict):
                raise TrialError("INVALID_COMPOSITION_REQUEST")
            if locks and history and request.get("board_sku") != history[-1]["request"]["board_sku"]:
                raise TrialError("BOARD_LOCKED")
            legacy = index <= legacy_count
            result = self._solve(request, locks, legacy=legacy)
            locks = {g["id"]: result["groups"][g["id"]] for g in request["groups"] if g.get("locked")}
            snapshot = dict(
                schema=SCHEMA,
                schema_version="1.0" if legacy else "1.1",
                status="INCOMPLETE",
                physical_fit="UNVERIFIED",
                bindings=dict(self.pins),
                revision=index,
                history=list(history),
                **result,
            )
            if legacy_count and not legacy:
                snapshot["legacy_revisions"] = legacy_count
            snapshot["digest"] = digest(snapshot)
            history.append(dict(request=result["request"], digest=snapshot["digest"]))
        return parse_object(encode(snapshot))

    def solve(self, request):
        return self._replay([request])

    @staticmethod
    def _legacy_count(snapshot):
        # Old snapshots seal the exact product traversal, failed attempts and box geometry.
        # New edits retain the original chain of digests and switch only the new step.
        if snapshot["schema_version"] == "1.0":
            return len(snapshot["history"]) + 1
        count = snapshot.get("legacy_revisions", 0)
        if type(count) is not int or not 0 <= count <= len(snapshot["history"]):
            raise TrialError("STALE_OR_INCONSISTENT_COMPOSITION")
        return count

    def reopen(self, snapshot):
        try:
            sources = [row["request"] for row in snapshot["history"]] + [snapshot["request"]]
            checked = self._replay(sources, legacy_count=self._legacy_count(snapshot))
            if encode(checked) == encode(snapshot):
                return checked
        except (ValueError, TypeError, KeyError):
            pass
        raise TrialError("STALE_OR_INCONSISTENT_COMPOSITION")

    def edit(self, snapshot, request, *, expected_base):
        if self.reopen(snapshot)["digest"] != expected_base:
            raise TrialError("STALE_COMPOSITION_REVISION")
        return self._replay([row["request"] for row in snapshot["history"]] + [snapshot["request"], request],
                            legacy_count=self._legacy_count(snapshot))

    def scene(self, snapshot, *, display=None):
        from ..viewer.composition import composition_scene

        return composition_scene(self, self.reopen(snapshot), display=display)

    def purchase_bom(self, snapshot):
        raise TrialError("COMPOSITION_PURCHASE_FORBIDDEN")
