"""Select and recompute reviewed component configurations without activating a mechanical release."""

from __future__ import annotations

import json
from copy import deepcopy
from hashlib import sha256
from math import dist

from . import component_interface
from .mechanical import canonical_mechanical_bytes, load_mechanical_catalog, seal_mechanical_document

LIBRARY = "opensci.component_trials"
SNAPSHOT = "opensci.assembly_plan.component_trial"
_VERSION_DIGEST_DIGITS = 12
MOUNTS = ("gimbal", "clear_edge", "three_point", "self_centering", "rectangular_filter")
ACCESSORIES = {
    "iris": "IRIS_DIAPHRAGM",
    "laser_clamp": "LASER_CLAMP",
    "lens_tube": "LENS_TUBE",
    "tube_clamp": "TUBE_CLAMP",
}
KINDS = (*MOUNTS, *ACCESSORIES, "fixed_lens", *component_interface.KINDS)
_PROJECT_LENS = ("fixed_lens", "lens_tube", "tube_clamp")


class TrialError(ValueError):
    def __init__(self, code: str, **details):
        super().__init__(code)
        self.code = code
        self.details = details


def encode(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def parse_object(raw: bytes | str) -> dict:
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise TrialError("DUPLICATE_FIELD")
        return obj

    doc = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(doc, dict):
        raise TrialError("EXPECTED_OBJECT")
    encode(doc)  # Reject non-finite numbers, including a float overflow.
    return doc


def trial_document(base: bytes, additions: list[dict]) -> bytes:
    """Bind disjoint, typed trial identities to a validated base. Never write this view to a catalog store."""
    source = load_mechanical_catalog(base, publisher="OPENSCI")
    if source.schema_version != "1.3" or not additions:
        raise TrialError("EMBEDDED_COMPONENT_INPUT_REQUIRED")
    doc = json.loads(base)
    seen = {row["opensci_sku"] for row in doc["identities"]}
    for row in additions:
        key = row["opensci_sku"]
        if key in seen:
            raise TrialError("COMPONENT_IDENTITY_CONFLICT", sku=key)
        seen.add(key)
    doc["identities"] = sorted(doc["identities"] + additions, key=lambda i: i["opensci_sku"])
    # Derive a distinct local binding before rebinding any observations to it.
    revision = source.mechanical_version.split(".")[0]
    digest = sha256(canonical_mechanical_bytes(doc)).hexdigest()
    doc["mechanical_version"] = revision + "." + digest[:_VERSION_DIGEST_DIGITS]
    trial = canonical_mechanical_bytes(seal_mechanical_document(doc))
    load_mechanical_catalog(trial, publisher="OPENSCI")
    return trial


def _check_entry(entry):
    key, kind, part, cases = (entry[k] for k in ("sku", "kind", "identity", "cases"))
    valid = (
        kind in MOUNTS
        and part["kind"] == "MOUNT"
        and part.get(kind) is not None
        or kind == "fixed_lens"
        and part["kind"] == "MOUNT"
        and part.get("lens_seat") is not None
        or kind in ACCESSORIES
        and part["kind"] == ACCESSORIES[kind]
    )
    mode = "solid" if kind == "fixed_lens" else "screen"
    local = kind in component_interface.KINDS
    if key != part["opensci_sku"] or (not local and (not valid or part["collision"]["mode"] != mode)):
        raise TrialError("COMPONENT_PROFILE_MISMATCH", sku=key)
    if not isinstance(cases, list) or not cases:
        raise TrialError("COMPONENT_CASE_REQUIRED", sku=key)
    seen = set()
    for case in cases:
        tag = case["id"]
        if (
            not isinstance(tag, str)
            or not tag.strip()
            or tag in seen
            or not isinstance(case["request"], dict)
            or not case["request"]
            or case["request"].get("sku", key) != key
            or case.get("optical_path_status") not in ("UNVERIFIED", "BLOCKED")
        ):
            raise TrialError("INVALID_COMPONENT_CASE", sku=key)
        seen.add(tag)


def _matches(value, wanted):
    """Subset comparison for named facts. Numbers compare by value. A boolean is never a length."""
    if isinstance(wanted, dict):
        return isinstance(value, dict) and all(k in value and _matches(value[k], v) for k, v in wanted.items())
    if isinstance(wanted, list):
        return (
            isinstance(value, list) and len(value) == len(wanted) and all(_matches(v, w) for v, w in zip(value, wanted))
        )
    return isinstance(value, bool) == isinstance(wanted, bool) and value == wanted


def _same(left, right):
    return _matches(left, right) and _matches(right, left)


def _same_beam(reference, design, delta, yaw=None):
    """Clear-edge exclusions depend on the source, incidence and coupon relative to the free plane."""
    from ..local.catalog import load_project
    from .kernel.geometry import AXIS_NORM_TOL, PREVIEW_POSITION_TOL_MM, q_mul, rotate

    a, b = load_project(reference).payload(), design.payload()
    for doc in (a, b):
        doc.pop("observations", None)
        doc.pop("targets", None)
    if len(a["components"]) != len(b["components"]):
        return False
    for left, right in zip(a["components"], b["components"], strict=True):
        origin = left["nominal_pose"].pop("position_mm")
        shifted = right["nominal_pose"].pop("position_mm")
        if yaw is not None:
            origin = rotate(yaw, origin)
            a_q = q_mul(yaw, left["nominal_pose"].pop("quaternion_wxyz"))
            b_q = right["nominal_pose"].pop("quaternion_wxyz")
            if min(dist(a_q, b_q), dist(a_q, [-v for v in b_q])) > AXIS_NORM_TOL:
                return False
        if dist([x + dx for x, dx in zip(origin, delta, strict=True)], shifted) > PREVIEW_POSITION_TOL_MM:
            return False
    return _same(a, b)


def _summary(case):
    return {
        k: case[k]
        for k in (
            "id",
            "geometry_status",
            "optical_path_status",
            "conditions",
            "exclusions",
            "required_accessories",
            "request",
        )
        if k in case
    }


def _refusal(entry, case):
    if case.get("optical_path_status") == "BLOCKED":
        return "BLOCKED_OPTICAL_PATH"
    if entry["kind"] == "self_centering":
        jaw = entry["identity"]["self_centering"]
        if not jaw["diameter_min_mm"] <= case["request"]["diameter_mm"] <= jaw["diameter_max_mm"]:
            return "OUTSIDE_CLAMP_DIAMETER_RANGE"
    return None


def _target(kind, case):
    """Show the datum an external Project must supply without including the rest of the model."""
    if kind in _PROJECT_LENS:
        return dict(role="lens", instance_required=True, source="catalog")
    if kind in component_interface.PROJECT_KINDS:
        return dict(role="optic", instance_required=True, source="catalog")
    if kind == "screen_spot":
        return dict(role="observation", instance_required=True, beam_mm_required=True, place_required=True)
    if kind in MOUNTS:
        key = case["request"]["instance_id"]
        obs = next(o for o in case["project"]["observations"] if o["observation_id"] == key)
        return dict(role="observation", instance=key, pose=obs["pose"])
    if kind in ("iris", "laser_clamp"):
        key = case["project_component_id"]
        part = next(p for p in case["project"]["components"] if p["instance_id"] == key)
        return dict(role=part["optical_role"], instance=key, pose=part["nominal_pose"])
    return None


def _bind_project(entry, case, project, instance, optical=None, *, geometry_only=False):
    """Resolve the selected Project datum while keeping the reviewed hardware fixed."""
    from ..local.catalog import load_project
    from .translation_stage_plan import _digest

    if entry["kind"] == "fixed_lens":
        from .component_micro import bind_project

        return bind_project(case, project, instance, optical, geometry_only=geometry_only)
    if entry["kind"] in ("iris", "lens_tube", "tube_clamp"):
        from .component_accessory import bind_project

        return bind_project(entry, case, project, instance, optical)
    if entry["kind"] in component_interface.PROJECT_KINDS:
        from .project_fit import bind_project

        return bind_project(entry, case, project, instance, optical, geometry_only=geometry_only)
    target = _target(entry["kind"], case)
    if target is None:
        raise TrialError("COMPONENT_HAS_NO_PROJECT_TARGET")
    design = load_project(project)
    bound = deepcopy(case)
    bound["project"] = project
    key = target["instance"] if instance is None else instance
    pin = {"project_sha256": _digest(project), "instance": key}
    if entry["kind"] in MOUNTS:
        if _digest(case["project"]) != case["project_sha256"]:
            raise TrialError("MOUNT_PROJECT_DIGEST_MISMATCH")
        obs = next((o for o in design.observations if o.observation_id == key), None)
        if obs is None or obs.device_instance_id is not None:
            raise TrialError("FREE_OBSERVATION_REQUIRED", instance=key)
        from .kernel.geometry import AXIS_NORM_TOL, IDENTITY, is_yaw_only, q_conj, q_mul, q_normalize, rotate

        request = bound["request"]
        request["instance_id"] = key
        prior = target["pose"]
        origin = prior["position_mm"]
        yaw = q_normalize(q_mul(obs.pose.unit_quaternion(), q_conj(prior["quaternion_wxyz"])))
        if is_yaw_only(yaw) and abs(yaw[3]) > AXIS_NORM_TOL:
            # Rotate the entire reviewed fixture. All internal yaw/pitch and evidence remain unchanged.
            origin = rotate(yaw, origin)
            request["position_mm"] = list(rotate(yaw, request.get("position_mm", [0, 0, 0])))
            request["quaternion_wxyz"] = list(q_normalize(q_mul(yaw, request.get("quaternion_wxyz", IDENTITY))))
            pin["yaw_quaternion_wxyz"] = list(yaw)
        else:
            yaw = None
        delta = [a - b for a, b in zip(obs.pose.position_mm, origin, strict=True)]
        if entry["kind"] == "clear_edge" and not _same_beam(case["project"], design, delta, yaw):
            raise TrialError("CLEAR_EDGE_REFERENCE_BEAM_MISMATCH", case_id=case["id"])
        request["position_mm"] = [a + b for a, b in zip(request.get("position_mm", [0, 0, 0]), delta, strict=True)]
        bound["project_sha256"] = pin["project_sha256"]
        pin["translation_mm"] = delta
    else:
        bound["project_component_id"] = key
    return bound, pin


def _dispatch(mechanical, optical, entry, case):
    if entry["kind"] in MOUNTS:
        from .component_mount import solve
    elif entry["kind"] in ACCESSORIES:
        from .component_accessory import solve
    else:
        from .component_micro import solve
    return solve(mechanical, optical, entry, case, deepcopy(case["request"]))


class ComponentTrials:
    """A local operator pins a reviewed file. Agent choices cannot replace evidence, roles or inputs."""

    def __init__(self, base: bytes, optical: bytes, library: bytes, *, trusted_sha256: str):
        if sha256(library).hexdigest() != trusted_sha256:
            raise TrialError("COMPONENT_LIBRARY_DIGEST_MISMATCH")
        doc = parse_object(library)
        if doc.get("schema") != LIBRARY or doc.get("schema_version") != "1.0":
            raise TrialError("UNSUPPORTED_COMPONENT_LIBRARY")
        self._pins = {"mechanical_sha256": sha256(base).hexdigest(), "optical_sha256": sha256(optical).hexdigest()}
        for k, digest in self._pins.items():
            if doc.get(k) != digest:
                raise TrialError("STALE_COMPONENT_LIBRARY", changed=k)
        self._pins["library_sha256"] = trusted_sha256
        self._optical = optical
        try:
            entries = doc["entries"]
            for entry in entries:
                _check_entry(entry)
                for case in entry["cases"]:
                    _refusal(entry, case)
                    _target(entry["kind"], case)
            self._mechanical = trial_document(base, [e["identity"] for e in entries])
            self._entries = {e["sku"]: e for e in entries}
            self._scope = "COMPONENT_PREVIEW_ONLY"
            if any(e["kind"] in component_interface.KINDS for e in entries):
                if not all(e["kind"] in component_interface.KINDS for e in entries):
                    raise TrialError("MIXED_TRIAL_SCOPES")
                self._scope = component_interface.SCOPE
                self._stages = {
                    r["opensci_sku"]: r for r in json.loads(base)["identities"] if r["kind"] == "TRANSLATION_STAGE"
                }
                # A budget can use an unscreened part. Require a valid local computation
                # before listing it and never dispatch it to a support planner.
                for entry in entries:
                    for case in entry["cases"]:
                        component_interface.solve(entry, case, self._stages)
        except (TypeError, KeyError, AttributeError, StopIteration) as exc:
            raise TrialError("INVALID_COMPONENT_LIBRARY") from exc
        self._pins["trial_digest"] = json.loads(self._mechanical)["content_digest"]

    def _get(self, sku):
        if sku not in self._entries:
            raise TrialError("COMPONENT_NOT_LISTED", sku=sku)
        return self._entries[sku]

    def candidates(self, *, kind=None, match=None):
        """Keep evidence-only counterexamples visible in inspection, out of recommendations."""
        if match is None:
            match = {}
        if (
            not isinstance(match, dict)
            or match.keys() - {"identity", "request"}
            or any(not isinstance(part, dict) for part in match.values())
        ):
            raise TrialError("EXPECTED_IDENTITY_OR_REQUEST_FILTER")
        rows = []
        for sku, entry in sorted(self._entries.items()):
            part = entry["identity"]
            if kind is not None and entry["kind"] != kind or not _matches(part, match.get("identity", {})):
                continue
            cases = [
                c for c in entry["cases"] if not _refusal(entry, c) and _matches(c["request"], match.get("request", {}))
            ]
            if cases:
                row = dict(
                    sku=sku,
                    kind=entry["kind"],
                    name=part["display_name"],
                    name_zh_cn=part.get("display_name_zh_cn"),
                    collision=part["collision"]["mode"],
                    case_ids=[c["id"] for c in cases],
                )
                if target := _target(entry["kind"], cases[0]):
                    # Reference poses and default IDs can vary per case. Show those in inspect().
                    row["project_target"] = {k: v for k, v in target.items() if k not in ("instance", "pose")}
                rows.append(row)
        return {"scope": self._scope, "bindings": dict(self._pins), "count": len(rows), "candidates": rows}

    def inspect(self, sku, case_id=None):
        entry = self._get(sku)
        if case_id is not None and not any(c["id"] == case_id for c in entry["cases"]):
            raise TrialError("UNKNOWN_COMPONENT_CASE", sku=sku, case_id=case_id)
        options = {}
        if self._scope == component_interface.SCOPE:
            options["local_placement"] = {
                "scope": component_interface.PLACED,
                "thickness_override": entry["kind"] in component_interface.VARIABLE_THICKNESS,
            }
            if entry["kind"] == "screen_spot":
                options["local_placement"]["screen_inputs"] = ["endpoint_mm", "spot_yz_mm", "beam_mm"]
        return deepcopy(
            {
                **options,
                "scope": self._scope,
                "bindings": self._pins,
                "sku": sku,
                "kind": entry["kind"],
                "identity": entry["identity"],
                "cases": [
                    dict(_summary(c), refusal=_refusal(entry, c), project_target=_target(entry["kind"], c))
                    for c in entry["cases"]
                    if case_id is None or case_id == c["id"]
                ],
            }
        )

    def _select(self, sku, case_id):
        entry = self._get(sku)
        case = next((c for c in entry["cases"] if c["id"] == case_id), None)
        refusal = "UNKNOWN_COMPONENT_CASE" if case is None else _refusal(entry, case)
        if refusal:
            options = [c["id"] for c in entry["cases"] if not _refusal(entry, c)]
            raise TrialError(
                refusal,
                sku=sku,
                case_id=case_id,
                alternatives=options,
                exclusions=case.get("exclusions", []) if case else [],
            )
        return entry, case

    def inputs(self, sku, case_id):
        _, case = self._select(sku, case_id)
        return deepcopy((case["request"], case.get("project")))

    def project_target(self, sku, case_id):
        """Describe the required Project datum, if supported by this selectable case."""
        entry, case = self._select(sku, case_id)
        return deepcopy(_target(entry["kind"], case))

    def solve(
        self, sku: str, case_id: str, *, request: dict | None = None, project=None, instance=None,
        place: bool = False, thickness_mm: float | None = None, geometry_only: bool = False,
        endpoint_mm=None, spot_yz_mm=None, beam_mm: float | None = None,
    ):
        entry, case = self._select(sku, case_id)
        original = case
        if type(geometry_only) is not bool or (
            geometry_only and (project is None or entry["kind"] not in ("fixed_lens", *component_interface.PROJECT_KINDS))
        ):
            raise TrialError("GEOMETRY_PREVIEW_REQUIRES_PROJECT_OPTIC")
        if type(place) is not bool or (place and self._scope != component_interface.SCOPE):
            raise TrialError("INTERFACE_LIBRARY_REQUIRED")
        if thickness_mm is not None:
            if project is not None:
                raise TrialError("PROJECT_THICKNESS_CONFLICT")
            if not place:
                raise TrialError("LOCAL_PLACEMENT_REQUIRED")
            case = component_interface.with_thickness(entry["kind"], case, thickness_mm)
        if any(v is not None for v in (endpoint_mm, spot_yz_mm, beam_mm)):
            if not place:
                raise TrialError("LOCAL_PLACEMENT_REQUIRED")
            if entry["kind"] != "screen_spot":
                raise TrialError("SCREEN_REQUIRED")
            spot = dict(endpoint_mm=endpoint_mm, spot_yz_mm=spot_yz_mm, beam_mm=beam_mm)
            effective = {k: v for k, v in spot.items() if v is not None}
            case = dict(case, request={**case["request"], **effective})
        if request is not None and not isinstance(request, dict):
            raise TrialError("EXPECTED_OBJECT")
        bound, target = case, None
        if project is not None and entry["kind"] == "screen_spot":
            from .component_screen import bind_screen

            if not place or beam_mm is None or endpoint_mm is not None:
                raise TrialError("PROJECT_SCREEN_REQUIRES_BEAM_AND_DERIVED_ENDPOINT")
            bound, target = bind_screen(case, project, instance, spot_yz_mm)
            case = bound
        elif project is not None:
            bound, target = _bind_project(entry, case, project, instance, self._optical, geometry_only=geometry_only)
            if entry["kind"] in (*_PROJECT_LENS, "iris", *component_interface.PROJECT_KINDS):
                case = bound
        elif instance is not None:
            raise TrialError("PROJECT_REQUIRED")
        if request is not None and not _same(request, case["request"]):
            changed = sorted(
                k
                for k in request.keys() | case["request"].keys()
                if k not in request or k not in case["request"] or not _same(request[k], case["request"][k])
            )
            raise TrialError("COMPONENT_REQUEST_CONFLICT", sku=sku, case_id=case_id, fields=changed)
        if self._scope == component_interface.SCOPE:
            optic = target if entry["kind"] in component_interface.PROJECT_KINDS else None
            result = component_interface.solve(entry, bound, self._stages, place=place, optic=optic)
            if target and entry["kind"] == "screen_spot":
                from .component_screen import project_screen

                project_screen(result, target)
        else:
            result = _dispatch(self._mechanical, self._optical, entry, bound)
        if target and entry["kind"] == "laser_clamp":
            prior = _dispatch(self._mechanical, self._optical, entry, case)
            if not _same(result["placement"], prior["placement"]):
                raise TrialError("PROJECT_CHANGES_REVIEWED_PLACEMENT")
        if (
            result.get("purchase_bom") != []
            or not result.get("design_bom")
            or result.get("status", "INCOMPLETE") != "INCOMPLETE"
            or result.get("optical_path_status") == "BLOCKED"
        ):
            raise TrialError("INVALID_COMPONENT_RESULT")
        snapshot = {
            "schema": SNAPSHOT,
            "schema_version": "1.0",
            "scope": component_interface.PLACED if place else self._scope,
            "status": "INCOMPLETE",
            "bindings": self._pins,
            "sku": sku,
            "kind": entry["kind"],
            "case": _summary(case),
            "external_project": target,
            "result": result,
            "purchase_bom": [],
        }
        if case is not original:
            snapshot["case"]["reference"] = dict(request=original["request"], conditions=original.get("conditions", []))
        if geometry_only:
            snapshot["geometry_only"] = True
            result.update(geometry_only=True, opensci_mounting=target["opensci_mounting"])
        return deepcopy({**snapshot, "digest": sha256(encode(snapshot)).hexdigest()})

    def reopen(self, saved: dict, *, project=None):
        if saved.get("schema") != SNAPSHOT or saved.get("bindings") != self._pins:
            raise TrialError("STALE_COMPONENT_TRIAL")
        if not isinstance(saved.get("sku"), str) or not isinstance(saved.get("case"), dict):
            raise TrialError("INVALID_COMPONENT_SNAPSHOT")
        binding = saved.get("external_project")
        if binding is not None and project is None:
            raise TrialError("ORIGINAL_PROJECT_REQUIRED")
        if binding is not None and not isinstance(binding, dict):
            raise TrialError("INVALID_COMPONENT_SNAPSHOT")
        place = saved.get("scope") == component_interface.PLACED
        request = saved["case"].get("request")
        if place and not isinstance(request, dict):
            raise TrialError("INVALID_COMPONENT_SNAPSHOT")
        thickness = None
        screen = {}
        if place:
            kind = self._get(saved["sku"])["kind"]
            if kind in component_interface.VARIABLE_THICKNESS and binding is None:
                thickness = request.get("thickness_mm")
            if kind == "screen_spot" and "reference" in saved["case"]:
                screen = {key: request.get(key) for key in ("endpoint_mm", "spot_yz_mm", "beam_mm")}
                if binding:
                    screen.pop("endpoint_mm")
        fresh = self.solve(
            saved["sku"],
            saved["case"].get("id"),
            project=project,
            instance=binding.get("instance") if binding else None,
            place=place,
            geometry_only=saved.get("geometry_only", False),
            thickness_mm=thickness,
            **screen,
        )
        if encode(fresh) != encode(saved):
            raise TrialError("STALE_COMPONENT_TRIAL")
        return fresh
