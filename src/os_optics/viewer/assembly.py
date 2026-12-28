"""The Experimental Lab Assembly of a verified Assembly Preview Package as a ``ViewerScene`` (in memory only).

A part uses its package GLB or a verified static display asset, placed in millimetres at ``pose_in_world``.
The beam is the package's beam reference axis; the customer's own hardware and the design observation planes are
markers at their design anchors. Nothing is re-posed, snapped or spaced here, and nothing is written anywhere.

Coloured by its checks (``validation``: the package's layout check; ``findings``: a local assembly plan's findings,
named by the plan's item ids, which are the package's part refs): a part whose worst status is not PASS takes the status
colour (``palette.CHECK_STATUS_RGB``: WARNING amber, FAIL / ERROR red, UNKNOWN grey), and its facts carry
``check_status`` and its ``findings`` (ids and codes). ``focus_items``: the parts of one finding (``view --finding``),
highlighted and framed. ``supply``: who supplies each part (a local plan's design BOM), carried in the facts.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from typing import TYPE_CHECKING, Any

import numpy as np

from .._vendor.shared_contracts.assembly_preview import AssemblyPreviewPackageV1, parse_glb
from .._vendor.shared_contracts.assembly_preview.scene import BreadboardV1, FinishV1, FixationV1, PreviewPartV1
from ..assembly_plan.mechanical.model import ForkClampIdentityV1
from ..optical_view.colors import wavelength_display_rgb
from ..optical_view.glb import POLISHED_GLASS
from .model import ASSEMBLY_VIEW, ViewBeam, ViewerScene, ViewMarker, ViewMesh, ViewPart, place, quat_matrix
from .palette import ASSEMBLY_CLASS_BY_CATEGORY, CHECK_STATUS_RGB, HIGHLIGHT_RGB, class_table

if TYPE_CHECKING:
    from ..assembly_plan.mechanical.model import LoadedMechanicalDocument
    from .display_geometry import DisplayAssets, StaticDisplay

MM_PER_M = 1000.0
FLOAT32 = 5126
_NORMAL_LENGTH_ATOL = 1e-4
INDEX_TYPES = {5121: "<u1", 5123: "<u2", 5125: "<u4"}
TRIANGLES = 4
# Screw head dimensions are multiples of the nominal thread diameter. Recognition
# allows a wider range than the preview estimate used when dimensions are missing.
_MAX_HEAD_DIAMETER_RATIO = 2.5
_MAX_HEAD_HEIGHT_RATIO = 1.5
_HEAD_TOLERANCE_FRACTION_OF_DIAMETER = 0.005
_MIN_CAP_RIM_VERTICES = 12
_ESTIMATED_HEAD_DIAMETER_RATIO = 1.65
_ESTIMATED_HEAD_HEIGHT_RATIO = 0.97
_ESTIMATED_HEAD_METALLIC = 0.8
#: A design axis without one wavelength (a multi-line source): neutral grey, unlike every wavelength's display colour.
DEFAULT_BEAM_RGB = (0.55, 0.58, 0.62)
#: Worst-first order of a part's check status, and what a validation status / finding severity counts as.
CHECK_STATUS_ORDER = ("PASS", "WARNING", "UNKNOWN", "FAIL")
VALIDATION_STATUS = {"PASS": "PASS", "NOT_APPLICABLE": "PASS", "WARNING": "WARNING", "UNKNOWN": "UNKNOWN",
                     "OUT_OF_MODEL_SCOPE": "UNKNOWN", "FAIL": "FAIL"}
FINDING_STATUS = {"INFO": "PASS", "WARNING": "WARNING", "UNKNOWN": "UNKNOWN", "ERROR": "FAIL"}


class AssemblyViewError(ValueError):
    """The package cannot be shown (it is verified first; a part geometry that cannot be decoded is refused)."""


def _axis_runs(axis: Any) -> tuple[tuple[str, np.ndarray], ...]:
    """A beam axis as runs of one display role: ``DESIGN_AXIS`` for its main-beam stretches, ``SECONDARY`` for the
    stretches only weak light reaches (``segment_roles``), in path order."""

    points = np.asarray(axis.points_mm, dtype=float)
    roles = [r.value for r in axis.segment_roles] if axis.segment_roles else None
    if not roles:
        return (("DESIGN_AXIS", points),)
    runs, start = [], 0
    for k in range(1, len(roles) + 1):
        if k == len(roles) or roles[k] != roles[start]:
            runs.append(("SECONDARY" if roles[start] == "SECONDARY" else "DESIGN_AXIS", points[start:k + 1]))
            start = k
    return tuple(runs)


def _index(entries: list, index: int) -> Any:
    if type(index) is not int or not 0 <= index < len(entries):
        raise ValueError("invalid GLB index")
    return entries[index]


def _check_accessor(document: dict, index: int, kind: str, components: tuple[int, ...], width: int) -> None:
    accessor = _index(document["accessors"], index)
    view = _index(document["bufferViews"], accessor["bufferView"])
    component = accessor["componentType"]
    if accessor["type"] != kind or component not in components or "sparse" in accessor or accessor.get("normalized", False):
        raise ValueError("unsupported GLB accessor")
    count = accessor["count"]
    start = view.get("byteOffset", 0)
    length = view["byteLength"]
    offset = accessor.get("byteOffset", 0)
    if any(type(n) is not int or n < 0 for n in (count, start, length, offset)):
        raise ValueError("invalid GLB buffer range")
    size = np.dtype("<f4" if component == FLOAT32 else INDEX_TYPES[component]).itemsize
    if (view["buffer"] != 0 or "byteStride" in view or not count or (start + offset) % size
            or offset + count * width * size > length or start + length > document["buffers"][0]["byteLength"]):
        raise ValueError("GLB accessor exceeds its buffer view or uses an unsupported layout")


def _accessor(document: dict[str, Any], binary: bytes, index: int, dtype: str, width: int) -> np.ndarray:
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    count = accessor["count"] * width
    return np.frombuffer(binary, dtype=dtype, count=count, offset=offset).astype(np.float64 if dtype == "<f4" else np.int64)


def part_meshes(data: bytes) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(positions mm, triangles)`` of every triangle primitive of one part GLB (part frame)."""

    document, binary = parse_glb(data)
    return _part_primitives(document, binary)


def _package_surfaces(document, binary, rotation):
    """Use authored normals where available. Never propagate free-form material labels."""
    materials = document.get("materials")
    if not isinstance(materials, list):
        materials = []
    allowed = {f.value.lower() for f in FinishV1}
    for mesh in document.get("meshes", ()):
        for primitive in mesh["primitives"]:
            index = primitive.get("material")
            material = materials[index] if type(index) is int and 0 <= index < len(materials) else None
            name = material.get("name") if isinstance(material, dict) else None
            normal = primitive["attributes"].get("NORMAL")
            normals = None
            positions, triangles = _primitive_geometry(document, binary, primitive)
            if normal is not None:
                try:
                    _check_accessor(document, normal, "VEC3", (FLOAT32,), 3)
                    candidate = _accessor(document, binary, normal, "<f4", 3).reshape(-1, 3)
                except (KeyError, IndexError, ValueError, TypeError, OverflowError, AttributeError):
                    pass  # Normals are optional in a preview package. Keep its validated triangles.
                else:
                    if (candidate.shape == positions.shape
                            and np.allclose(np.linalg.norm(candidate, axis=1), 1., atol=_NORMAL_LENGTH_ATOL)):
                        normals = candidate @ rotation
            yield positions, triangles, normals, name if isinstance(name, str) and name in allowed else None


def _part_primitives(document: dict[str, Any], binary: bytes) -> list[tuple[np.ndarray, np.ndarray]]:
    return [_primitive_geometry(document, binary, primitive)
            for mesh in document.get("meshes", ()) for primitive in mesh["primitives"]]


def _primitive_geometry(document: dict[str, Any], binary: bytes, primitive: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if primitive.get("mode", TRIANGLES) != TRIANGLES:
        raise AssemblyViewError("a part geometry holds a non-triangle primitive")
    positions = _accessor(document, binary, primitive["attributes"]["POSITION"], "<f4", 3).reshape(-1, 3) * MM_PER_M
    if "indices" in primitive:
        accessor = document["accessors"][primitive["indices"]]
        dtype = INDEX_TYPES.get(accessor["componentType"])
        if dtype is None:
            raise AssemblyViewError("a part geometry uses an unsupported index type")
        triangles = _accessor(document, binary, primitive["indices"], dtype, 1).reshape(-1, 3)
    else:
        triangles = np.arange(len(positions), dtype=np.int64).reshape(-1, 3)
    if len(triangles) and (triangles.max() >= len(positions) or triangles.min() < 0):
        raise AssemblyViewError("a part geometry indexes past its vertices")
    return positions, triangles


def _metric_thread_diameter(thread: str | None) -> float:
    match = re.fullmatch(r"M([0-9]+(?:\.[0-9]+)?)(?:x[0-9]+(?:\.[0-9]+)?)?", thread or "")
    return float(match[1]) if match else 0.0


def _screw_head_geometry(positions: np.ndarray, triangles: np.ndarray, nominal: float) -> bool:
    """Recognize the package's capped cylindrical screw-head primitive in fork-local mm."""

    if not (math.isfinite(nominal) and nominal > 0 and len(triangles)):
        return False
    points = positions[np.unique(triangles)]
    if not np.isfinite(points).all():
        return False
    lo, hi = points.min(axis=0), points.max(axis=0)
    diameter_x, diameter_y, height = hi - lo
    if not (nominal <= diameter_x <= _MAX_HEAD_DIAMETER_RATIO * nominal
            and 0 < height <= _MAX_HEAD_HEIGHT_RATIO * nominal):
        return False
    tolerance = diameter_x * _HEAD_TOLERANCE_FRACTION_OF_DIAMETER
    if abs(diameter_x - diameter_y) > tolerance:
        return False
    radii = np.linalg.norm(points[:, :2] - (lo[:2] + hi[:2]) / 2, axis=1)
    rim = np.abs(radii - diameter_x / 2) <= tolerance
    axis = radii <= tolerance
    bottom = np.abs(points[:, 2] - lo[2]) <= min(tolerance, height / 4)
    top = np.abs(points[:, 2] - hi[2]) <= min(tolerance, height / 4)
    if not np.all((rim | axis) & (bottom | top)):
        return False
    # Require both cap centres and a curved perimeter on each end. A square metal block or a round open tube is a body.
    return all(np.any(end & axis) and len(np.unique(points[end & rim, :2], axis=0)) >= _MIN_CAP_RIM_VERTICES
               for end in (bottom, top))


def _fork_fastener_marker(
    data: bytes, part: PreviewPartV1, board: BreadboardV1, fixation: FixationV1, rgb: tuple[float, float, float] | None,
    fork: ForkClampIdentityV1 | None,
) -> tuple[ViewMesh | None, dict[str, Any]]:
    """Retain a verified head primitive or render the included head at the verified seat."""

    grid = board.hole_grid
    if (grid is None or fixation.mode.value != "SLOT" or len(fixation.board_holes) != 1
            or fixation.fastener is None or fixation.fastener.on_commercial_bom
            or not any(datum.datum_key == "fork" for datum in part.datums)):
        return None, {}
    hole = fixation.board_holes[0]
    if not all(0 <= i < n for i, n in zip(hole, grid.count, strict=True)):
        return None, {}

    xy = np.asarray(grid.origin_xy_mm) + np.asarray(hole) * grid.pitch_mm
    pose = part.pose_in_world
    rotation = quat_matrix(pose.quaternion_wxyz).T
    document, binary = parse_glb(data)
    primitives = document["meshes"][0]["primitives"]
    materials = document.get("materials", ())
    metal = [p for p in primitives if "material" in p and materials[p["material"]].get("name") == "metal"]
    candidate = metal[0] if len(metal) == 1 and len(primitives) > 1 else None
    nominal = _metric_thread_diameter(fixation.fastener.thread_designation)
    if candidate is not None:
        positions, triangles = _primitive_geometry(document, binary, candidate)
    if candidate is not None and _screw_head_geometry(positions, triangles, nominal):
        primitive = candidate
        world = positions @ rotation + pose.position_mm
        centre_xy = (world.min(axis=0)[:2] + world.max(axis=0)[:2]) / 2
        shift_xy = xy - centre_xy
        world[:, :2] += shift_xy
        lo, hi = positions.min(axis=0), positions.max(axis=0)
        base = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]) @ rotation + pose.position_mm
        base[:2] += shift_xy
        normal = primitive["attributes"].get("NORMAL")
        normals = None if normal is None else _accessor(document, binary, normal, "<f4", 3).reshape(-1, 3) @ rotation
        pbr = materials[primitive["material"]].get("pbrMetallicRoughness", {})
        marker_rgb = tuple(pbr.get("baseColorFactor", (*part.appearance.base_color_rgb, 1.0))[:3])
        return ViewMesh(world, triangles, rgb if rgb is not None else marker_rgb, 1.0, "metal", normals=normals,
                        metallic=pbr.get("metallicFactor", 1.0), roughness=pbr.get("roughnessFactor", 1.0)), {
            "display_marker_source": "package", "display_marker_base_mm": base.tolist(),
        }
    if fork is None or fork.screw_seat_height_mm is None or len(metal) > 1:
        return None, {}
    return fork_head_estimate(fork, xy, pose.position_mm, rotation, rgb if rgb is not None else part.appearance.base_color_rgb)


def fork_head_estimate(fork, xy, origin, rotation, color):
    """Place a display-only cap at the verified slot fixation using the fork's seat."""
    diameter, height = fork.screw_head_diameter_mm, fork.screw_head_height_mm
    if diameter is None or height is None:
        nominal = _metric_thread_diameter(fork.thread)
        if not math.isfinite(nominal) or nominal <= 0:
            return None, {}
        diameter, height = _ESTIMATED_HEAD_DIAMETER_RATIO * nominal, _ESTIMATED_HEAD_HEIGHT_RATIO * nominal

    from ..assembly_plan.glb import Primitive, tessellate

    # Solve for local X/Y on the specified seat plane whose world X/Y is the fixed board hole.
    seat = fork.screw_seat_height_mm
    try:
        local_xy = np.linalg.solve(rotation[:2, :2].T, xy - origin[:2] - seat * rotation[2, :2])
    except np.linalg.LinAlgError:
        return None, {}
    local_base = np.array([*local_xy, seat])
    base = local_base @ rotation + origin
    primitive = Primitive("CYLINDER", "METAL", base_mm=tuple(local_base), axis="z", length_mm=height, radius_mm=diameter / 2)
    group = tessellate((primitive,)).groups[FinishV1.METAL]
    return ViewMesh(np.asarray(group.positions) @ rotation + origin, np.asarray(group.indices).reshape(-1, 3),
                    color, 1.0, "metal", normals=np.asarray(group.normals) @ rotation,
                    metallic=_ESTIMATED_HEAD_METALLIC), {
        "display_marker_source": "preview_estimate", "display_marker_base_mm": base.tolist(),
    }


def _chain_root(scene, part) -> str | None:
    """The part directly on the breadboard that (indirectly) carries ``part``: its support chain."""

    parts = {p.part_ref: p for p in scene.parts}
    ref, board = part.part_ref, scene.breadboard.part_ref
    while ref in parts and parts[ref].support is not None and parts[ref].support.parent_ref != board:
        ref = parts[ref].support.parent_ref
    return None if ref == board else ref


def _worst(statuses) -> str:  # noqa: ANN001 - an iterable of CHECK_STATUS_ORDER values
    return max(statuses, key=CHECK_STATUS_ORDER.index, default="PASS")


def part_check_status(package: AssemblyPreviewPackageV1, *, validation: Any = None, findings: Any = ()) -> dict[str, dict[str, Any]]:
    """``{part_ref: {"check_status", "findings": [{finding_id, code, severity}]}}`` of every part: the worst of its layout
    check status (``validation.parts``) and the severities of the plan findings naming it."""

    out: dict[str, dict[str, Any]] = {p.part_ref: {"check_status": "PASS", "findings": []} for p in package.scene.parts}
    if validation is not None:
        for row in validation.parts:
            if row.part_ref in out:
                out[row.part_ref]["check_status"] = VALIDATION_STATUS.get(row.status.value, "UNKNOWN")
    for finding in findings or ():
        for ref in finding.item_ids:
            if ref in out:
                entry = out[ref]
                entry["findings"].append({"finding_id": finding.finding_id, "code": finding.code.value,
                                          "severity": finding.severity.value})
                entry["check_status"] = _worst((entry["check_status"], FINDING_STATUS[finding.severity.value]))
    return out


def assembly_view_scene(package: AssemblyPreviewPackageV1, *, validation: Any = None, findings: Any = (),
                        focus_items: Any = None, supply: Any = None, display: DisplayAssets | StaticDisplay | None = None,
                        mechanical_binding: tuple[str, str] | None = None,
                        display_skus: frozenset[str] | None = None,
                        seat_fits: Mapping[str, dict[str, Any]] | None = None,
                        mechanical_source: LoadedMechanicalDocument | None = None) -> ViewerScene:
    """The view of a verified package (``os_optics.assembly.load_assembly_preview`` or the client helper's
    in-memory preview). Reads only ``package.scene`` and ``package.files`` -- and, to colour the parts by their checks,
    ``validation`` (the package's ``AssemblyLocalValidationV1``) and ``findings`` (a plan's ``FindingV1`` list);
    ``focus_items`` (part refs) are highlighted and framed; ``supply`` (``{part_ref: supply}``) goes into the facts.
    For optional display replacement, the caller supplies the package's trusted (version, raw SHA-256) binding.
    ``display_skus`` can restrict lookup to the identities belonging to that document.
    A matching ``mechanical_source`` supplies the fork screw seat and allows moving a unique retainer
    to the contact in the source plan's ``seat_fits``."""

    if not isinstance(package, AssemblyPreviewPackageV1):
        raise AssemblyViewError("view_assembly needs a verified AssemblyPreviewPackageV1 (os_optics.assembly.load_assembly_preview)")
    scene = package.scene
    classes = class_table(ASSEMBLY_VIEW)
    checked = validation is not None or bool(findings)
    status = part_check_status(package, validation=validation, findings=findings) if checked else {}
    focus = set(focus_items or ())
    if unknown := sorted(focus - {p.part_ref for p in scene.parts}):
        raise AssemblyViewError(f"no part {', '.join(unknown)} in this assembly")
    assets = None
    if display is not None:
        from .display_geometry import StaticDisplay

        # A composition shares one selection and decode per SKU with the ordinary plan.
        assets = StaticDisplay.bound(display, mechanical_binding)
    if mechanical_source is not None and (mechanical_source.document.mechanical_version, mechanical_source.sha256) != mechanical_binding:
        mechanical_source = None
    fixations = {fixation.part_ref: fixation for fixation in scene.fixations} if assets is not None else {}
    replaced = False
    parts = []
    for part in sorted(scene.parts, key=lambda p: (p.assembly_order, p.part_ref)):
        part_class = ASSEMBLY_CLASS_BY_CATEGORY.get(part.category.value, "OTHER_SUPPORT")
        style = classes[part_class]
        pose = part.pose_in_world
        color_override = None
        if part.part_ref in focus:
            color_override = HIGHLIGHT_RGB
        elif part.part_ref in status:
            color_override = CHECK_STATUS_RGB.get(status[part.part_ref]["check_status"])
        facts: dict[str, Any] = {"category": part.category.value, "assembly_order": part.assembly_order,
                                 "position_mm": list(pose.position_mm), "quaternion_wxyz": list(pose.quaternion_wxyz)}
        sku = part.identity.opensci_sku
        local_meshes = ()
        if assets is not None and sku is not None:
            if display_skus is None or sku in display_skus:
                local_meshes, display_facts = assets.select(sku)
                if local_meshes and seat_fits is not None and part.part_ref in seat_fits and mechanical_source is not None:
                    from .display_fittings import fit_ring

                    mount = mechanical_source.document.identity(sku)
                    local_meshes, changes = fit_ring(local_meshes, mount.model_dump(mode="json", exclude_none=True),
                                                     seat_fits[part.part_ref])
                    display_facts = dict(display_facts, **changes) if local_meshes else changes
                facts.update(display_facts)
            else:
                facts["display_fallback"] = "part is outside the bound mechanical document"
        if local_meshes:
            rotation = quat_matrix(pose.quaternion_wxyz).T
            meshes = tuple(replace(mesh, positions=mesh.positions @ rotation + pose.position_mm,
                                   normals=None if mesh.normals is None else mesh.normals @ rotation,
                                   preview_ranges=mesh.preview_ranges if color_override is None else (),
                                   rgb=color_override if color_override is not None else mesh.rgb)
                           for mesh in local_meshes)
            fixation = fixations.get(part.part_ref)
            if fixation is not None:
                fork = mechanical_source.document.identity(sku) if mechanical_source is not None and sku is not None else None
                marker, marker_facts = _fork_fastener_marker(
                    package.files[part.geometry.asset_path], part, scene.breadboard, fixation, color_override,
                    fork if isinstance(fork, ForkClampIdentityV1) else None,
                )
                if marker is not None:
                    meshes += (marker,)
                    facts["display_package_marker"] = "screw_head"
                    facts.update(marker_facts)
                    facts["display_marker_hole"] = list(fixation.board_holes[0])
            replaced = True
        else:
            try:
                data = package.files[part.geometry.asset_path]
                document, binary = parse_glb(data)
                raw = list(_package_surfaces(document, binary, quat_matrix(pose.quaternion_wxyz).T))
                facts["display_finishes"] = [surface for _, _, _, surface in raw]
                if part.part_ref == scene.breadboard.part_ref:
                    facts["board_top_z_mm"] = scene.breadboard.top_z_mm
            except (KeyError, ValueError) as exc:
                raise AssemblyViewError(f"part {part.part_ref}: its geometry cannot be read ({type(exc).__name__})") from None
            finish = {"transmission": POLISHED_GLASS.transmission, "roughness": POLISHED_GLASS.roughness} if style.alpha < 1.0 else {}
            rgb = color_override if color_override is not None else style.rgb
            meshes = tuple(ViewMesh(positions=place(pos, pose.position_mm, pose.quaternion_wxyz), triangles=tri, rgb=rgb,
                                    alpha=style.alpha, material=part_class, normals=normals, **finish)
                           for pos, tri, normals, _ in raw)
            if assets is not None:
                facts.update(display_source="package", display_sha256=sha256(data).hexdigest())
        line = getattr(part, "commercial_line_ref", None)
        if line is not None:
            facts["line_ref"] = line
        if part.part_ref == scene.breadboard.part_ref and getattr(scene.breadboard, "supplied_by", None) is not None:
            facts["supplied_by"] = scene.breadboard.supplied_by  # the customer's own optical table: not supplied
        if part.design_binding is not None:
            facts["design_instance_id"] = part.design_binding.instance_id
        if part.support is not None:
            facts["carried_by"] = part.support.parent_ref
            facts["support_relation"] = part.support.relation.value
        chain = _chain_root(scene, part)
        if chain is not None:
            facts["chain"] = chain
        if checked:
            facts["check_status"] = status[part.part_ref]["check_status"]
            facts["findings"] = status[part.part_ref]["findings"]
        if package.manifest.binding.local and line is not None:
            facts["design_bom_line"] = line
        if supply and part.part_ref in supply:
            facts["supply"] = supply[part.part_ref]
        if part.part_ref in focus:
            facts["highlighted"] = True
        parts.append(ViewPart(part_id=part.part_ref, part_class=part_class, label=part.identity.display_name,
                              sku=part.identity.opensci_sku, meshes=meshes, facts=facts))
    reference = scene.beam_reference
    beams = []
    for axis in reference.beam_axes:
        rgb = wavelength_display_rgb(axis.wavelength_nm) if axis.wavelength_nm is not None else DEFAULT_BEAM_RGB
        facts: dict[str, Any] = {"basis": axis.basis.value}
        if axis.notes:
            facts["notes"] = [n.value for n in axis.notes]
        beams.append(ViewBeam(beam_id=axis.path_key, rgb=rgb, wavelength_nm=axis.wavelength_nm, runs=_axis_runs(axis), facts=facts))
    markers = []
    for anchor in reference.design_anchors:
        if getattr(anchor, "customer_supplied", False):
            markers.append(ViewMarker(marker_id=anchor.instance_id, marker_class="CUSTOMER_SUPPLIED",
                                      label=f"{anchor.instance_id} (your own hardware)", position=np.asarray(anchor.position_mm, dtype=float),
                                      facts={"design_instance_id": anchor.instance_id, "anchor_kind": anchor.anchor_kind.value,
                                             **_supply_facts(anchor)}))
        elif anchor.anchor_kind.value == "OBSERVATION":
            markers.append(ViewMarker(marker_id=anchor.instance_id, marker_class="OBSERVATION", label=f"{anchor.instance_id} (observation plane)",
                                      position=np.asarray(anchor.position_mm, dtype=float),
                                      facts={"design_instance_id": anchor.instance_id, "anchor_kind": anchor.anchor_kind.value}))
    lo = np.asarray(scene.bounds.min_mm, dtype=float)
    hi = np.asarray(scene.bounds.max_mm, dtype=float)
    if replaced:
        boxes = [p.bounds for p in parts]
        points = [points for beam in beams for _, points in beam.runs]
        points.extend(marker.position.reshape(1, 3) for marker in markers)
        boxes.extend((p.min(axis=0), p.max(axis=0)) for p in points if len(p))
        lo = np.min(np.stack([box[0] for box in boxes]), axis=0)
        hi = np.max(np.stack([box[1] for box in boxes]), axis=0)
    focus_lo, focus_hi = lo, hi
    if focus:
        boxes = [p.bounds for p in parts if p.part_id in focus]
        focus_lo = np.min(np.stack([b[0] for b in boxes]), axis=0)
        focus_hi = np.max(np.stack([b[1] for b in boxes]), axis=0)
    board = scene.breadboard
    identity = {"package_content_hash": package.content_hash, "breadboard": board.part_ref,
                "breadboard_outline_mm": [list(board.outline_min_xy_mm), list(board.outline_max_xy_mm)],
                "breadboard_top_z_mm": board.top_z_mm,
                "optical_axis_height_mm": reference.optical_axis_height_mm}
    if assets is not None:
        identity["display_geometry"] = assets.identity()
    plan = package.manifest.binding.local_plan
    if plan is not None:
        identity.update({"plan_id": plan.plan_id, "plan_revision": plan.revision, "plan_digest": plan.plan_digest.digest})
    if validation is not None:
        identity["layout_validation"] = {"status": validation.status.value, "result_hash": validation.result_hash}
    if focus:
        identity["focus_items"] = sorted(focus)
    return ViewerScene(
        view_kind=ASSEMBLY_VIEW, frame=scene.frame, title="Experimental Lab Assembly", parts=tuple(parts), beams=tuple(beams),
        markers=tuple(markers), focus_min=focus_lo, focus_max=focus_hi, bounds_min=lo, bounds_max=hi, identity=identity,
    )


def _supply_facts(anchor) -> dict[str, str]:  # noqa: ANN001 - the vendored DesignAnchorV1
    """What the customer supplies at a customer-supplied anchor: role, reason, OpenSci product."""

    supply = getattr(anchor, "customer_supply", None)
    if supply is None:
        return {}
    facts = {"optical_role": supply.optical_role, "reason": supply.reason.value}
    if supply.opensci_sku:
        facts["opensci_sku"] = supply.opensci_sku
    if supply.reserved_envelope is not None:
        facts["reserved_envelope"] = supply.reserved_envelope.shape
    return facts
