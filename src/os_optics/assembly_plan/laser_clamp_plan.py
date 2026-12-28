"""Snapshot a nominal dual-ring clamp placement bound to a Project source."""

from copy import deepcopy
from hashlib import sha256
import json

from ..local.catalog import load_project
from .kernel.catalog import KernelCatalog
from .kernel.geometry import rotate
from .mechanical.model import MechanicalSources

_SCHEMA = "opensci.assembly_plan.laser_clamp"
_VERSION = "1.0"
_CHOICES = {
    "clamp_sku", "board_sku", "sections", "emission_depth_mm", "spacer_height_mm",
    "spacer_diameter_mm", "holes", "occupied", "insertion_end", "tilt_deg", "ring_spacing_mm",
}


def parse_laser_clamp_json(raw: bytes) -> dict:
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("DUPLICATE_JSON_KEY")
        return result

    data = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError("EXPECTED_JSON_OBJECT")
    return data


def _encode(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _digest(value) -> str:
    return sha256(_encode(value)).hexdigest()


class LaserClampPlanner:
    """Bind a catalog and one existing Project source for plan and reopen."""

    def __init__(self, mechanical: bytes, project: bytes, instance: str):
        sources = MechanicalSources.of(mechanical)
        document = sources.documents[0].document
        if document.schema_version not in ("1.2", "1.3"):
            raise ValueError("LASER_CLAMP_REQUIRES_MECHANICAL_1_2")
        design = load_project(parse_laser_clamp_json(project))
        if design.configurations:
            raise ValueError("SELECT_A_PROJECT_CONFIGURATION_FIRST")
        source = next((c for c in design.components if c.instance_id == instance), None)
        if source is None or source.optical_role != "source" or source.source_model is None:
            raise ValueError("PROJECT_SOURCE_INSTANCE_REQUIRED")
        pose = source.nominal_pose
        self._origin = tuple(float(value) for value in pose.position_mm)
        self._axis = rotate(pose.quaternion_wxyz, (0.0, 0.0, 1.0))
        self._project = dict(instance=instance, project_digest=_digest(design.payload()))
        self._mechanical_digest = document.content_digest
        self.catalog = KernelCatalog.for_component_planning(sources)

    def plan(self, request: dict) -> dict:
        if not isinstance(request, dict) or request.keys() - _CHOICES:
            raise ValueError("EXPECTED_MECHANICAL_CHOICES_ONLY")
        if request.get("sections") is None or request.get("sections") == []:
            raise ValueError("HOUSING_REQUIRED")
        if any(not isinstance(request.get(key), str) or not request[key] for key in ("clamp_sku", "board_sku")):
            raise ValueError("CLAMP_AND_BOARD_SKUS_REQUIRED")
        # Keep a JSON copy of the caller's choices, including any explicitly pinned defaults.
        try:
            choices = json.loads(_encode(request))
        except (TypeError, ValueError) as error:
            raise ValueError("INVALID_LASER_CLAMP_REQUEST") from error

        from .kernel.laser_clamp import place_laser_clamp

        placement = place_laser_clamp(
            self.catalog, origin_mm=self._origin, axis=self._axis, **deepcopy(choices)
        )
        payload = {
            "schema": _SCHEMA,
            "schema_version": _VERSION,
            "scope": "NOMINAL_ONLY",
            "project": self._project.copy(),
            "mechanical_digest": self._mechanical_digest,
            "request": choices,
            "placement": placement,
            "assumptions": ["COAXIAL_HOUSING", "ZERO_TILT", "USER_SUPPLIED_SPACERS"],
            "unverified": [
                "SCREW_TRAVEL_AND_ENGAGEMENT", "FASTENER_LENGTH_AND_SUPPLY",
                "TOOL_ACCESS", "LOAD_AND_SLIP", "FULL_BODY_INTERFERENCE",
            ],
            "design_bom": {
                "parts": [
                    dict(instance_id=self._project["instance"], role="CUSTOMER_LIGHT_SOURCE",
                         quantity=1, supply_status="CUSTOMER_OWNED"),
                    dict(role="LASER_CLAMP", sku=placement["clamp_sku"], quantity=1),
                    dict(role="BREADBOARD", sku=placement["board_sku"], quantity=1),
                ],
                "accessories": [
                    dict(purpose="SUPPORT_SPACER", quantity=2, height_mm=placement["spacer_height_mm"],
                         diameter_mm=placement["spacer_diameter_mm"], basis="ASSEMBLY_ASSUMPTION"),
                    dict(purpose="M6_SUPPORT_CONNECTION", locations=2, supply_status="UNKNOWN"),
                ],
            },
            "purchase_bom": [],
        }
        return {**payload, "digest": _digest(payload)}

    def reopen(self, snapshot: dict) -> dict:
        if (not isinstance(snapshot, dict) or snapshot.get("schema") != _SCHEMA
                or snapshot.get("schema_version") != _VERSION):
            raise ValueError("INVALID_LASER_CLAMP_PLAN_VERSION")
        try:
            if (snapshot.get("project") != self._project
                    or snapshot.get("mechanical_digest") != self._mechanical_digest
                    or snapshot.get("digest") != _digest({k: v for k, v in snapshot.items() if k != "digest"})):
                raise ValueError
            plan = self.plan(snapshot.get("request"))
            if _encode(snapshot) != _encode(plan):
                raise ValueError
        except (TypeError, ValueError) as error:
            raise ValueError("STALE_OR_INCONSISTENT_LASER_CLAMP_PLAN") from error
        return plan

    def scene(self, snapshot: dict, section: bool = False):
        """Build a preview from a verified and recomputed placement."""
        from ..viewer.laser_clamp import laser_clamp_scene

        return laser_clamp_scene(self.catalog, self.reopen(snapshot)["placement"], section=section)
