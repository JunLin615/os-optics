"""Local, reproducible manual stage placements and observation-only optical trials."""

from copy import deepcopy
from hashlib import sha256
import json
from math import dist

from ..local.catalog import load_project
from .kernel.catalog import KernelCatalog
from .kernel.geometry import PREVIEW_POSITION_TOL_MM
from .kernel.stage_selection import select_stage_payload
from .kernel.translation_stage import EMPTY_STAGE, VIRTUAL_PLATE, StagePayload, place_stage_payload
from .mechanical.model import MechanicalSources


def _encode(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def parse_stage_json(raw: bytes) -> dict:
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("DUPLICATE_JSON_KEY")
        return obj

    doc = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(doc, dict):
        raise ValueError("EXPECTED_JSON_OBJECT")
    _encode(doc)
    return doc


def _digest(value):
    return sha256(_encode(value)).hexdigest()


def _bom(placement, load):
    parts = [
        dict(role="BREADBOARD", sku=placement["board_sku"], quantity=1),
        dict(role="TRANSLATION_STAGE", sku=placement["stage_sku"], quantity=1),
    ]
    accessories = [dict(purpose="M6_BASE_CONNECTION", locations=4, supply_status="UNKNOWN")]
    if load is VIRTUAL_PLATE:
        accessories.insert(0, dict(purpose=load.sku, quantity=1, basis="PREVIEW_ASSUMPTION"))
    elif load is not EMPTY_STAGE:
        parts.append(dict(role="DETECTOR_ADAPTER", sku=load.sku, quantity=1))
    if load.holes_uv_mm:
        accessories.append(dict(purpose="M6_PAYLOAD_CONNECTION", locations=len(load.holes_uv_mm), supply_status="UNKNOWN"))
    return dict(parts=parts, accessories=accessories)


class TranslationStagePlanner:
    """Recompute against external choices. A saved plan alone cannot authenticate its inputs."""

    def __init__(self, mechanical: bytes, project: bytes | None = None, observation: str | None = None):
        sources = MechanicalSources.of(mechanical)
        document = sources.documents[0].document
        if document.schema_version not in ("1.2", "1.3"):
            raise ValueError("STAGE_REQUIRES_MECHANICAL_1_2")
        self.catalog = KernelCatalog.for_component_planning(sources)
        self.document = document
        self._mechanical_digest = document.content_digest
        self._project = None
        self._index = None
        if (project is None) != (observation is None):
            raise ValueError("PROJECT_AND_OBSERVATION_REQUIRED_TOGETHER")
        if project is not None:
            design = load_project(parse_stage_json(project))
            if design.configurations:
                raise ValueError("SELECT_A_PROJECT_CONFIGURATION_FIRST")
            self._project = design.payload()
            self._index = next((i for i, obs in enumerate(design.observations)
                                if obs.observation_id == observation), None)
            if self._index is None:
                raise ValueError("UNKNOWN_OBSERVATION")

    def _binding(self, placement):
        if self._project is None:
            return None
        obs = self._project["observations"][self._index]
        displacement = placement["body_offsets_mm"][placement["axis_keys"][-1]]
        anchor = placement["anchor_mm"]
        reference = [x - d for x, d in zip(anchor, displacement, strict=True)]
        if dist(obs["pose"]["position_mm"], reference) > PREVIEW_POSITION_TOL_MM:
            raise ValueError("OBSERVATION_NOT_AT_REFERENCE_ANCHOR")
        return dict(
            observation_id=obs["observation_id"], project_digest=_digest(self._project),
            reference_mm=reference, position_mm=list(anchor), displacement_mm=list(displacement),
            orientation="FIXED_IN_PROJECT", optical_results="RECOMPUTE_REQUIRED",
        )

    def plan(self, request: dict) -> dict:
        payload = self._snapshot(request, VIRTUAL_PLATE)
        return {**payload, "digest": _digest(payload)}

    def _snapshot(self, request: dict, load: StagePayload) -> dict:
        """Recompute the shared fields before the caller binds any additional component evidence."""
        if not isinstance(request, dict) or not all(isinstance(key, str) for key in request):
            raise ValueError("INVALID_REQUEST")
        choices = parse_stage_json(_encode(request))
        if choices.keys() == {"select"}:
            if not isinstance(choices["select"], dict):
                raise ValueError("INVALID_REQUEST")
            placement = select_stage_payload(self.catalog, load, **deepcopy(choices["select"]))
        else:
            placement = place_stage_payload(self.catalog, load, **deepcopy(choices))
        assumptions = ["NOMINAL_FACE_CONTACT", "SIMPLIFIED_STAGE_GEOMETRY"]
        if load is VIRTUAL_PLATE:
            assumptions.insert(0, load.sku)
        if placement["reference_from_min_mm"]:
            assumptions.append("POSITIVE_BASE_GUIDES_AND_ASSUMED_STROKE_REFERENCE")
        return dict(
            schema="opensci.assembly_plan.translation_stage", schema_version="1.0", scope="PREVIEW_ONLY",
            mechanical_digest=self._mechanical_digest, request=choices, placement=placement,
            binding=self._binding(placement), assumptions=assumptions,
            stroke_basis=dict.fromkeys(placement["reference_from_min_mm"], "PREVIEW_ASSUMPTION"),
            unverified=["MECHANICAL_ZERO_AND_DRIVE_SIGN", "TOOL_ACCESS", "SCREW_LENGTH_AND_ENGAGEMENT",
                        "LOCK_AND_LOAD", "FULL_BODY_INTERFERENCE"],
            design_bom=_bom(placement, load), purchase_bom=[],
        )

    def reopen(self, snapshot: dict, request: dict) -> dict:
        plan = self.plan(request)
        if _encode(snapshot) != _encode(plan):
            raise ValueError("STALE_OR_INCONSISTENT_STAGE_PLAN")
        return plan

    def optical_project(self, snapshot: dict, request: dict) -> dict:
        binding = self.reopen(snapshot, request)["binding"]
        if binding is None:
            raise ValueError("OBSERVATION_BINDING_REQUIRED")
        # Keep the original sample plane orientation. A linear joint only translates.
        project = deepcopy(self._project)
        project["observations"][self._index]["pose"]["position_mm"] = binding["position_mm"]
        return load_project(project).payload()

    def scene(self, snapshot: dict, request: dict):
        from ..viewer.translation_stage import translation_stage_scene

        plan = self.reopen(snapshot, request)
        choices = plan["request"]
        return translation_stage_scene(self.catalog, {
            **plan["placement"], "obstacles": choices.get("select", choices).get("obstacles", []),
        })
