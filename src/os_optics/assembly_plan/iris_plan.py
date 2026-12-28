"""Local nominal assembly of one explicitly bound Project aperture stop."""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, InvalidOperation, localcontext
from hashlib import sha256
import json
import math

from ..local.catalog import load_project
from .kernel.catalog import KernelCatalog
from .kernel.geometry import rotate
from .kernel.iris import IrisPlacement, IrisRequest, place_iris_chain
from .mechanical.model import MechanicalSources

_AXIS_Z_ROUNDOFF = 1e-14
_FRAME = {"opening_diameter_mm", "origin_mm", "axis"}
_MATES = (
    ("IRIS_ON_POST", "iris.support.bottom.center", "post.top.tapped"),
    ("POST_IN_HOLDER", "post.bottom", "holder.bore_top"),
    ("HOLDER_ON_BOARD", "holder.bottom", "board.board_top"),
    ("HOLDER_IN_CLAMP", "holder.shoulder", "fork_clamp.fork"),
    ("CLAMP_ON_BOARD", "fork_clamp.slot", "board.grid"),
)


def _encode(data) -> bytes:
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def parse_iris_json(raw: bytes) -> dict:
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("DUPLICATE_JSON_KEY")
        return result

    data = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError("EXPECTED_JSON_OBJECT")
    return data


def _bom(p: IrisPlacement, catalog: KernelCatalog) -> dict:
    rows = [("iris", "IRIS_DIAPHRAGM", p.iris_sku), ("post", "POST", p.post_sku),
            ("holder", "POST_HOLDER", p.holder_sku), ("fork_clamp", "FORK_CLAMP", p.fork_sku),
            ("board", "BREADBOARD", p.board_sku)]
    fork = catalog.member(p.fork_sku).fork
    return {
        "parts": [dict(instance_id=key, role=role, sku=sku, quantity=1) for key, role, sku in rows],
        "accessories": [
            dict(instance_id="post", purpose="REPLACEMENT_STUD", spec="M4", length_mm=p.stud_length_mm,
                 projection_mm=p.stud_projection_mm, quantity=1, basis="ASSEMBLY_ASSUMPTION",
                 supply_status="UNKNOWN", purchase_quantity=None),
            dict(instance_id="fork_clamp", purpose="BOARD_FASTENING_SCREW", spec=fork.thread, quantity=1,
                 supply_status="INCLUDED" if fork.included else "UNKNOWN", purchase_quantity=None),
        ],
    }


def _diameter(value) -> Decimal:
    try:
        d = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("INVALID_DIAMETER") from exc
    # A boundary just outside the interval must not round onto it in the float kernel.
    if not d.is_finite() or not 0 < float(d) < math.inf or Decimal(str(float(d))) != d:
        raise ValueError("INVALID_DIAMETER")
    return d


class IrisPlanner:
    def __init__(self, mechanical: bytes, project: bytes, instance: str):
        sources = MechanicalSources.of(mechanical)
        document = sources.documents[0].document
        if document.schema_version not in ("1.2", "1.3"):
            raise ValueError("IRIS_REQUIRES_MECHANICAL_1_2")
        self._mechanical = mechanical
        self.digest = document.content_digest
        self.catalog = KernelCatalog.for_component_planning(sources)
        design = load_project(parse_iris_json(project))
        if design.configurations:
            raise ValueError("SELECT_A_PROJECT_CONFIGURATION_FIRST")
        component = next((c for c in design.components if c.instance_id == instance), None)
        if component is None or not component.optical_model_id or component.optical_role != "aperture":
            raise ValueError("PROJECT_APERTURE_INSTANCE_REQUIRED")
        model = design.optical_model(component.optical_model_id).model
        if (model.model_kind != "APERTURE_STOP" or model.opening_radius_mm is None
                or model.opening_shape is not None or model.obstruction_radius_mm is not None
                or model.sample is not None or any(Decimal(v) for v in model.opening_center_mm or ())):
            raise ValueError("CENTERED_CIRCULAR_STOP_REQUIRED")
        self._project = design.payload()
        self.instance = instance
        self.model_id = component.optical_model_id
        pose = component.nominal_pose
        axis = rotate(pose.quaternion_wxyz, (0., 0., 1.))
        if abs(axis[2]) < _AXIS_Z_ROUNDOFF:
            axis = (*axis[:2], 0.)
        with localcontext() as ctx:
            ctx.prec = len(model.opening_radius_mm) + 2
            diameter = _diameter(Decimal(model.opening_radius_mm) * 2)
        self._frame = dict(origin_mm=pose.position_mm, axis=axis, opening_diameter_mm=float(diameter))

    def derive(self, fields: dict) -> dict:
        if not isinstance(fields, dict) or _FRAME.intersection(fields):
            raise ValueError("EXPECTED_MECHANICAL_CHOICES_ONLY")
        req = IrisRequest.model_validate_json(_encode({**fields, **self._frame}))
        placed = place_iris_chain(req, self.catalog)
        payload = {
            "schema": "opensci.assembly_plan.iris", "schema_version": "1.0", "scope": "NOMINAL_ONLY",
            "project": dict(instance=self.instance, model_id=self.model_id,
                            project_digest=sha256(_encode(self._project)).hexdigest()),
            "mechanical_digest": self.digest,
            "request": req.model_dump(mode="json", exclude=_FRAME),
            "placement": placed.model_dump(mode="json"),
            "mates": [dict(kind=kind, a=a, b=b) for kind, a, b in _MATES],
            "assumptions": ["BARE_IRIS", "STOP_AT_BODY_MIDPLANE", "REPLACE_POST_STUD", "ASSEMBLY_ASSUMPTION"],
            "unverified": [*placed.contact_uncertainties, "THREAD_ENGAGEMENT_AND_LOCKING", "TOOL_ACCESS",
                           "FULL_BODY_INTERFERENCE", "OFF_AXIS_AND_BODY_EDGE_OCCLUSION", "LEVER_AND_BLADE_SWEEP",
                           "SCREW_HEAD_RETENTION_AND_REACH", "FASTENER_LENGTH_AND_SUPPLY"],
            "design_bom": _bom(placed, self.catalog), "purchase_bom": [],
        }
        return {**payload, "digest": sha256(_encode(payload)).hexdigest()}

    def reopen(self, saved: dict) -> dict:
        if not isinstance(saved, dict) or saved.get("schema_version") != "1.0":
            raise ValueError("INVALID_IRIS_PLAN_VERSION")
        plan = self.derive(saved.get("request"))
        if _encode(saved) != _encode(plan):
            raise ValueError("STALE_OR_INCONSISTENT_IRIS_PLAN")
        return plan

    def edit(self, saved: dict, patch: dict) -> dict:
        previous = self.reopen(saved)
        if not isinstance(patch, dict):
            raise ValueError("EXPECTED_IRIS_REQUEST_PATCH")
        return self.derive({**previous["request"], **patch})

    def resize(self, saved: dict, diameter_mm: str) -> tuple[bytes, dict]:
        """Return a new Project and a plan bound to it, keeping the optical plate edge."""
        request = self.reopen(saved)["request"]
        diameter = _diameter(diameter_mm)
        project = deepcopy(self._project)
        models = project["optical_models"]
        entry = next(m for m in models if m["model_id"] == self.model_id)
        shared = any(c["instance_id"] != self.instance and c.get("optical_model_id") == self.model_id
                     for c in project["components"])
        if shared or any(member["model_id"] == self.model_id for m in models
                         for member in m["model"].get("members", ())):
            ids = {m["model_id"] for m in models}
            key = next(f"iris-{i}" for i in range(len(ids) + 1) if f"iris-{i}" not in ids)
            entry = deepcopy(entry)
            entry["model_id"] = key
            models.append(entry)
            component = next(c for c in project["components"] if c["instance_id"] == self.instance)
            component["optical_model_id"] = key
        with localcontext() as ctx:
            ctx.prec = len(diameter.as_tuple().digits) + 2
            entry["model"]["opening_radius_mm"] = format(diameter / 2, "f")
        raw = _encode(project)
        return raw, IrisPlanner(self._mechanical, raw, self.instance).derive(request)

    def scene(self, saved: dict, *, section: bool = False):
        from ..viewer.iris import iris_scene

        placement = self.reopen(saved)["placement"]
        return iris_scene(IrisPlacement.model_validate_json(_encode(placement)), self.catalog, section=section)
