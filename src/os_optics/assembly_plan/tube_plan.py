"""Local 1.1 single-tube plan. Recompute the placement and its two projections before trusting a saved file."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from typing import Any

from ..local.catalog import load_project, load_public_catalog, pinned_catalog_version
from .chain import place_tube_chain
from .kernel.geometry import rotate
from .kernel.catalog import KernelCatalog
from .kernel.lens_seat import LensProfile, lens_profile_of
from .kernel.tube_clamp import TubePlacement, TubeRequest
from .mechanical.model import MechanicalSources

# Both feet stand on the board. Only the separate fork uses the grid.
_MATES = (
    ("OPTIC_IN_TUBE", "optic.origin", "tube.optic.seat"),
    ("TUBE_IN_CLAMP", "tube.barrel", "tube_clamp.bore"),
    ("TUBE_CLAMP_ON_POST", "tube_clamp.support.bottom.center", "post.top.tapped"),
    ("POST_IN_HOLDER", "post.bottom", "holder.bore_top"),
    ("HOLDER_ON_BOARD", "holder.bottom", "board.board_top"),
    ("HOLDER_IN_CLAMP", "holder.shoulder", "fork_clamp.fork"),
    ("CLAMP_ON_BOARD", "fork_clamp.slot", "board.grid"),
)


def _encode(doc: Any) -> bytes:
    return json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _bom(p: TubePlacement, catalog: KernelCatalog) -> dict:
    items = (("optic", "OPTIC", p.optical_sku), ("tube", "LENS_TUBE", p.tube_sku),
             ("tube_clamp", "TUBE_CLAMP", p.clamp_sku), ("post", "POST", p.post_sku),
             ("holder", "POST_HOLDER", p.holder_sku), ("fork_clamp", "FORK_CLAMP", p.fork_sku),
             ("board", "BREADBOARD", p.board_sku))
    parts = [dict(instance_id=key, role=role, sku=sku, quantity=1) for key, role, sku in items]
    for part in parts:
        if part["role"] == "TUBE_CLAMP":
            part.update(supply="UNRESOLVED", reason="NOT_ORDERABLE")

    def accessory(owner, purpose, spec, status, basis):
        return dict(instance_id=owner, purpose=purpose, spec=spec, supply_status=status,
                    quantity=1, purchase_quantity=None, basis=basis)

    board = next(b for b in catalog.boards if b.identity == p.board_sku)
    tube = next(t.tube for t in catalog.lens_tubes if t.identity == p.tube_sku)
    accessories = [
        accessory("tube_clamp", "MOUNTING_THROUGH_SCREW", "M4", "UNKNOWN", "COUNTERBORE_AND_POST_TAPPED_HOLE"),
        accessory("fork_clamp", "BOARD_FASTENING_SCREW", board.thread, "INCLUDED", "CATALOG_INCLUDED_FASTENER"),
        accessory("tube", "MINUS_RETAINING_RING", tube.ring_thread, "UNKNOWN", "CAD_RING_GEOMETRY"),
        accessory("tube", "PLUS_RETAINING_RING", tube.ring_thread, "UNKNOWN",
                  "SECOND_RING_ADDED_FOR_TRIAL" if p.fit.assumed_added_ring_count else "CAD_RING_GEOMETRY"),
    ]
    return {"parts": parts, "accessories": accessories}


class TubePlanner:
    """Bind one local mechanical snapshot and optical catalog. An edit always produces a new plan."""

    def __init__(self, mechanical: bytes, optical: bytes | None, *, project: bytes | None = None, instance: str | None = None):
        sources = MechanicalSources.of(mechanical)
        document = sources.documents[0].document
        if document.schema_version not in ("1.2", "1.3"):
            raise ValueError("TUBE_SUPPORT_REQUIRES_MECHANICAL_1_2")
        self.digest = document.content_digest
        self.catalog = KernelCatalog.for_component_planning(sources)
        if (project is None) != (instance is None):
            raise ValueError("PROJECT_AND_INSTANCE_REQUIRED_TOGETHER")
        self.binding = None
        self.component = None
        version = None
        if project is not None:
            design = load_project(project)
            if design.configurations:
                raise ValueError("SELECT_A_PROJECT_CONFIGURATION_FIRST")
            version = pinned_catalog_version(design)
            self.component = next((c for c in design.components if c.instance_id == instance), None)
            if self.component is None or self.component.product is None:
                raise ValueError("PROJECT_LENS_INSTANCE_REQUIRED")
            self.binding = {"instance": instance, "project_digest": sha256(_encode(design.payload())).hexdigest()}
        self.optics = load_public_catalog(optical, catalog_version=version)
        if version is not None and version != self.optics.catalog_version:
            raise ValueError("PROJECT_OPTICAL_CATALOG_MISMATCH")

    def request(self, fields: dict) -> TubeRequest:
        """A project supplies the prescription frame. Free trials supply the frame directly."""
        if not isinstance(fields, dict):
            raise ValueError("EXPECTED_TUBE_REQUEST")
        if self.component is None:
            return TubeRequest.model_validate(fields)
        pose = self.component.nominal_pose
        axis = rotate(pose.quaternion_wxyz, (0., 0., 1.))
        if fields.get("flipped"):
            axis = tuple(-v for v in axis)
        required = dict(origin_mm=tuple(pose.position_mm), axis=axis, optical_sku=self.component.product.optical_sku)
        req = TubeRequest.model_validate({**required, **fields})
        if any(getattr(req, key) != value for key, value in required.items()):
            raise ValueError("PROJECT_PRESCRIPTION_MISMATCH")
        return req

    def profile(self, sku: str) -> LensProfile:
        profile = lens_profile_of(self.optics.get(sku))
        if profile is None:
            raise ValueError("UNIQUE_CATALOG_LENS_REQUIRED")
        return profile

    def derive(self, request: TubeRequest) -> dict:
        request = self.request(request.model_dump())
        profile = self.profile(request.optical_sku)
        placed = place_tube_chain(request, self.catalog, profile)
        assumptions = [*placed.fit.assumptions, "M4_FLAT_BEARING_NO_WASHER", "CAD_SIMPLIFIED_BORE",
                       "POST_STUD_REMOVED", "NOMINAL_CLAMP_DIAMETER"]
        unverified = [*placed.fit.unverified, *placed.contact_uncertainties, "CLAMP_TOLERANCE_AND_RETENTION", "TOOL_ACCESS_AND_OPENING_SWEEP",
                      "M4_PASSAGE_AND_THREAD_ENGAGEMENT", "FULL_BODY_INTERFERENCE", "ACCESSORY_SUPPLY"]
        clamp = next(c.clamp for c in self.catalog.tube_clamps if c.identity == placed.clamp_sku)
        if None in (clamp.overall_width_mm, clamp.overall_height_mm, clamp.outer_diameter_mm):
            unverified.append("CLAMP_ENVELOPE_UNKNOWN")
        payload = {
            "schema": "opensci.assembly_plan.tube", "schema_version": "1.1", "scope": "NOMINAL_ONLY",
            "project": self.binding, "catalog_version": self.optics.catalog_version,
            "mechanical_digest": self.digest, "lens_profile": asdict(profile),
            "request": request.model_dump(mode="json"), "placement": placed.model_dump(mode="json"),
            "mates": [dict(kind=kind, a=a, b=b) for kind, a, b in _MATES],
            "assumptions": assumptions, "unverified": unverified,
            "design_bom": _bom(placed, self.catalog), "purchase_bom": [],
        }
        return {**payload, "digest": sha256(_encode(payload)).hexdigest()}

    def reopen(self, saved: dict) -> dict:
        if not isinstance(saved, dict) or saved.get("schema_version") != "1.1":
            raise ValueError("INVALID_TUBE_PLAN_VERSION")
        plan = self.derive(TubeRequest.model_validate(saved.get("request")))
        if _encode(saved) != _encode(plan):
            raise ValueError("STALE_OR_INCONSISTENT_TUBE_PLAN")
        return plan

    def edit(self, saved: dict, patch: dict) -> dict:
        previous = self.reopen(saved)
        if not isinstance(patch, dict):
            raise ValueError("EXPECTED_TUBE_REQUEST_PATCH")
        fields = previous["request"]
        if self.component is not None:
            fields.pop("axis")
        return self.derive(self.request({**fields, **patch}))

    def scene(self, saved: dict, *, section: bool = False):
        from ..viewer.tube_clamp import tube_clamp_scene

        plan = self.reopen(saved)
        p = TubePlacement.model_validate(plan["placement"])
        return tube_clamp_scene(p, self.catalog, self.profile(p.optical_sku), section=section)
