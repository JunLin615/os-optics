"""World-space mechanical preview of an already placed manual translation stage."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from ..assembly_plan import glb
from ..assembly_plan.contract import ItemRoleV1
from ..assembly_plan.kernel.catalog import KernelCatalog
from ..assembly_plan.kernel.translation_stage import _PAYLOAD_HALF_WIDTH_MM, _PAYLOAD_THICKNESS_MM, _preview_envelopes
from ..assembly_plan.projection import design_bom_lines
from ..layout.sections import Polygon, drill
from .display_geometry import StaticDisplay, plan_display_binding
from .model import ASSEMBLY_VIEW, ViewerScene, ViewMarker, ViewPart, quat_matrix
from .optical import ViewerInputError
from .palette import class_table
from .tube_clamp import _IDENTITY, _UP, _bounds, _extrude, _member, _place, _primitives

if TYPE_CHECKING:
    from .._vendor.shared_contracts.common.geometry import PoseV1
    from ..assembly_plan.contract import AssemblyPlanRevisionV1
    from ..assembly_plan.projection import ProjectionContext
    from .display_geometry import DisplayAssets

_BASE = (.24, .28, .34)
_SLIDES = ((.32, .43, .55), (.25, .42, .49), (.37, .42, .57))
_STEEL = (.64, .70, .76)
_PAYLOAD = (.24, .63, .62)
_OBSTACLE_RGB = (.77, .20, .22)
_PAYLOAD_SIZE_MM = (2 * _PAYLOAD_HALF_WIDTH_MM, 2 * _PAYLOAD_HALF_WIDTH_MM)
_CLEARANCE_RADIUS_MM = 3.3
_HOLE_QUADRANT_SEGMENTS = 12

# Schematic dimensions for the base and the guide stack.
_BASE_SIZE_MM = (66., 66.)
_BASE_THICKNESS_MM = 8.
_COUNTERBORE_RADIUS_MM = 5.4
_DECK_SIZE_MM = (62., 62.)
_GUIDE_HALF_LENGTH_MM = 29.
_GUIDE_CENTRES_MM = (-20., 20.)
_MICROMETER_STEM_BASE_MM = (-35., 0., 3.)
_MICROMETER_STEM_LENGTH_MM = 10.
_MICROMETER_BARREL_BASE_MM = (-48., 0., 3.)
_MICROMETER_BARREL_LENGTH_MM = 13.
_MICROMETER_BARREL_RADIUS_MM = 5.

# Offsets from the vertical output face and dimensions of its support.
_UPRIGHT_BACK_OFFSET_MM = 19.
_UPRIGHT_GUIDE_OFFSET_MM = 14.
_UPRIGHT_FOOT_DROP_MM = 38.
_FOOT_EXTENSION_MM = 24.
_BRACE_LENGTH_MM = 23.
_BRACE_TOP_INSET_MM = 8.
_BRACE_SIDE_INSET_MM = 5.
_TAP_RADIUS_MM = 2.6
_OUTPUT_THICKNESS_MM = 9.
_VERTICAL_SHOE_DEPTH_MM = 10.
_SHOE_HALF_LENGTH_MM = 15.
_PREVIEW = "PREVIEW_SIMPLIFIED"
STAGE_ONLY_NOTE = "PLAN_TRANSLATION_STAGE_ONLY"
_MOTION_NOTE = "TRANSLATION_STAGE_MOTION_ESTIMATE"
_MOTION_ESTIMATE = "stage_motion_preview_estimate"
_MOTION_TEXT = (
    "Motion is a preview estimate. Retainers, springs and micrometer components follow their assigned rigid bodies. "
    "Their individual motion and spring deformation have not been measured in this preview."
)
_YAW_XY = ((1., 0.), (0., 1.), (-1., 0.), (0., -1.))
_QUARTER_TURN_DEG = 90


def _block(lo, hi):
    return glb.Primitive("BOX", "BODY", min_mm=lo, max_mm=hi)


def _plate(size, holes, radius, lo, hi, rgb):
    u, v = np.asarray(size) / 2
    # Chamfer the plan corners while retaining the catalogue's full face spans.
    c = 2.
    profile = Polygon([(-u + c, -v), (u - c, -v), (u, -v + c), (u, v - c),
                       (u - c, v), (-u + c, v), (-u, v - c), (-u, -v + c)])
    profile = drill(profile, holes, radius, _HOLE_QUADRANT_SEGMENTS)
    return _extrude(profile, lo, hi, rgb)


def _boxes(blocks, origin, rotation, rgb):
    return tuple(_place(mesh, origin, rotation) for mesh in _primitives(blocks, rgb))


def _guide_meshes(direction, origin, rotation):
    """Two exposed steel ways, with the micrometer barrel on the guide carrier."""
    # Local guide V is vertical on the standing bracket.
    along = rotation[:, 0] if direction == "X" else rotation[:, 1]
    transverse = np.cross(rotation[:, 2], along)
    frame = np.column_stack((along, transverse, rotation[:, 2]))
    blocks = [
        glb.Primitive("BOX", "METAL", min_mm=(-_GUIDE_HALF_LENGTH_MM, side - 2., 0.),
                      max_mm=(_GUIDE_HALF_LENGTH_MM, side + 2., 4.))
        for side in _GUIDE_CENTRES_MM
    ]
    blocks.extend((
        glb.Primitive("CYLINDER", "METAL", axis="x", base_mm=_MICROMETER_STEM_BASE_MM,
                      length_mm=_MICROMETER_STEM_LENGTH_MM, radius_mm=3.),
        glb.Primitive("CYLINDER", "METAL", axis="x", base_mm=_MICROMETER_BARREL_BASE_MM,
                      length_mm=_MICROMETER_BARREL_LENGTH_MM, radius_mm=_MICROMETER_BARREL_RADIUS_MM),
    ))
    return _boxes(blocks, origin, frame, _STEEL)


def _upright_meshes(origin, rotation, top, foot_z, size):
    """An L bracket under the vertical guide and two triangular side gussets."""
    width, height = size
    x, y, z = top
    back_y = y - _UPRIGHT_BACK_OFFSET_MM
    front_y = y - _UPRIGHT_GUIDE_OFFSET_MM
    bracket_top = z + height / 2
    bracket = [
        _block((x - width / 2, back_y, foot_z), (x + width / 2, front_y, bracket_top)),
        _block((x - width / 2, back_y - _FOOT_EXTENSION_MM, foot_z), (x + width / 2, front_y, foot_z + 4.)),
    ]
    # Extrude a profile in local YZ across X.
    brace = _extrude(Polygon([(back_y - _BRACE_LENGTH_MM, foot_z + 4.), (back_y, foot_z + 4.),
                              (back_y, bracket_top - _BRACE_TOP_INSET_MM)]), -2., 2., _BASE)
    brace_frame = rotation[:, [1, 2, 0]]
    braces = tuple(_place(brace, origin + (x + side) * rotation[:, 0], brace_frame)
                   for side in (-width / 2 + _BRACE_SIDE_INSET_MM, width / 2 - _BRACE_SIDE_INSET_MM))
    return _boxes(bracket, origin, rotation, _BASE) + braces


def translation_stage_scene(
    catalog: KernelCatalog, placement: dict, *, display: StaticDisplay | None = None,
    base_pose: PoseV1 | None = None,
) -> ViewerScene:
    """Draw an already solved component, optionally using a bound display resolver.

    Standalone components use the supplied base point and yaw. Plan callers pass
    the revision's authoritative base pose for asset placement.
    """
    p = placement
    stage = _member(catalog, p["stage_sku"], "TRANSLATION_STAGE").translation_stage
    board = _member(catalog, p["board_sku"], "BREADBOARD")
    base = np.asarray(p["base_mm"], dtype=float)
    output = np.asarray(p["output_mm"], dtype=float)
    anchor = np.asarray(p["anchor_mm"], dtype=float)
    normal = np.asarray(p["normal"], dtype=float)
    dx, dy = _YAW_XY[p["yaw_deg"] // _QUARTER_TURN_DEG]
    u = np.array([dx, dy, 0.])
    rotation = np.column_stack((u, np.cross(_UP, u), _UP))
    face = np.column_stack((u, np.cross(normal, u), normal))
    offsets = p["body_offsets_mm"]
    keys = p["axis_keys"]
    reference = np.asarray(stage.output_origin_mm, dtype=float)
    vertical = stage.output_normal == "+Y"

    chain = ("base", *stage.axis_keys)
    bodies, fallback = ({}, {}) if display is None else display.select_bodies(p["stage_sku"], chain)
    if bodies:
        asset_origin = base if base_pose is None else np.asarray(base_pose.position_mm)
        asset_rotation = rotation if base_pose is None else quat_matrix(base_pose.quaternion_wxyz)
        parts = []
        for i, key in enumerate(chain):
            meshes, facts = bodies[key]
            # The kernel supplies cumulative world-space translations, including yaw.
            origin = asset_origin + np.asarray(offsets[key], dtype=float)
            body_facts = {"body_key": key, "display_motion_basis": _MOTION_ESTIMATE, **facts}
            if i:
                body_facts["parent_body_key"] = chain[i - 1]
            else:
                body_facts["mounting_holes"] = p["holes"]
            if key == chain[-1]:
                body_facts.update(taps_mm=p["taps_mm"], output_mm=p["output_mm"])
            parts.append(ViewPart(
                f"slide.{key}" if i else "base", "OTHER_SUPPORT", f"{key} 活动滑台" if i else "固定位移台底座",
                p["stage_sku"], tuple(_place(mesh, origin, asset_rotation) for mesh in meshes), body_facts,
            ))
    elif stage.guide_axes == ("Z",):
        parts = []
        for part_id, body, (lo, hi) in _preview_envelopes(stage):
            rgb = _BASE if body == "base" else _SLIDES[0]
            position = base + np.asarray(offsets[body], dtype=float)
            facts = {"body_key": body, "geometry": _PREVIEW, **fallback}
            if body == "base":
                facts["mounting_holes"] = p["holes"]
            else:
                facts.update(parent_body_key="base", taps_mm=p["taps_mm"], output_mm=p["output_mm"])
            if fallback:
                facts["display_source"] = "preview"
            label = "固定安装面" if body == "base" else "升降工作面"
            parts.append(ViewPart(part_id, "OTHER_SUPPORT", label, p["stage_sku"],
                                  _boxes((_block(lo, hi),), position, rotation, rgb), facts))
    else:
        base_holes = stage.base_counterbores_uv_mm
        base_meshes = (
            _plate(_BASE_SIZE_MM, base_holes, _CLEARANCE_RADIUS_MM, 0., 4., _BASE),
            _plate(_BASE_SIZE_MM, base_holes, _COUNTERBORE_RADIUS_MM, 4., _BASE_THICKNESS_MM, _BASE),
        )
        parts = [
            ViewPart("base", "OTHER_SUPPORT", "固定位移台底座", p["stage_sku"],
                     tuple(_place(mesh, base, rotation) for mesh in base_meshes),
                     {"body_key": "base", "geometry": _PREVIEW, "mounting_holes": p["holes"]}),
        ]

        horizontal_count = len(keys) - int(vertical)
        # When only the endpoints were surveyed, space the intermediate decks
        # between the base and the output (or the upright's foot) for this preview.
        stack_top = reference[2] - _UPRIGHT_FOOT_DROP_MM if vertical else reference[2]
        step = (stack_top - _BASE_THICKNESS_MM) / horizontal_count
        parent = "base"
        for i, (key, direction) in enumerate(zip(keys, stage.guide_axes, strict=True)):
            carrier = base + np.asarray(offsets[parent], dtype=float)
            moving = base + np.asarray(offsets[key], dtype=float)
            last = i == len(keys) - 1
            if direction == "Z":
                parts.append(ViewPart("upright", "OTHER_SUPPORT", "立式承板及斜撑", None,
                                      _upright_meshes(carrier, rotation, reference, stack_top, stage.output_size_mm),
                                      {"body_key": parent, "geometry": _PREVIEW}))
                rail_origin = carrier + rotation @ reference - _UPRIGHT_GUIDE_OFFSET_MM * normal
                rail_frame = face
            else:
                deck_z = _BASE_THICKNESS_MM + i * step
                rail_origin = carrier + deck_z * _UP
                rail_frame = rotation
            parts.append(ViewPart(f"rail.{key}", "OTHER_SUPPORT", f"{key} 导轨与微分头", None,
                                  _guide_meshes(direction, rail_origin, rail_frame),
                                  {"body_key": parent, "guide_axis": direction, "geometry": _PREVIEW}))

            rgb = _SLIDES[i]
            facts = {"body_key": key, "parent_body_key": parent, "geometry": _PREVIEW}
            if last:
                # Project the supplied contact centres back into the output face
                # for tessellation. The shallow recesses depict nominal taps.
                taps_uv = (np.asarray(p["taps_mm"]) - output) @ face[:, :2]
                size = stage.output_size_mm
                skin = _plate(size, taps_uv, _TAP_RADIUS_MM, -3., 0., rgb)
                back = _plate(size, (), 0., -_OUTPUT_THICKNESS_MM, -3., rgb)
                shoe_depth = _VERTICAL_SHOE_DEPTH_MM if vertical else reference[2] - deck_z - 4.
                shoes = (
                    _block((-_SHOE_HALF_LENGTH_MM, side - 4., -shoe_depth),
                           (_SHOE_HALF_LENGTH_MM, side + 4., -_OUTPUT_THICKNESS_MM))
                    if direction == "X" else
                    _block((side - 4., -_SHOE_HALF_LENGTH_MM, -shoe_depth),
                           (side + 4., _SHOE_HALF_LENGTH_MM, -_OUTPUT_THICKNESS_MM))
                    for side in _GUIDE_CENTRES_MM
                )
                meshes = (tuple(_place(mesh, output, face) for mesh in (back, skin))
                          + _boxes(shoes, output, face, _BASE))
                facts["taps_mm"] = p["taps_mm"]
                facts["output_mm"] = p["output_mm"]
            else:
                deck = _plate(_DECK_SIZE_MM, (), 0., deck_z + 4., deck_z + step, rgb)
                meshes = (_place(deck, moving, rotation),)
            parts.append(ViewPart(f"slide.{key}", "OTHER_SUPPORT", f"{key} 活动滑台", None, meshes, facts))
            parent = key

        if fallback:
            parts = [replace(part, facts={**part.facts, "display_source": "preview", **fallback}) for part in parts]
    parent = keys[-1]

    holes_uv = (np.asarray(p["payload_holes_mm"]) - anchor) @ face[:, :2]
    plate = _plate(_PAYLOAD_SIZE_MM, holes_uv, _CLEARANCE_RADIUS_MM, -_PAYLOAD_THICKNESS_MM, 0., _PAYLOAD)
    parts.append(ViewPart("payload", "OTHER_SUPPORT", "虚拟载荷板 · 50 × 50 × 8 mm", None,
                          (_place(plate, anchor, face),),
                          {"body_key": parent, "geometry": "PREVIEW_ASSUMPTION",
                           "anchor_mm": p["anchor_mm"], "holes_mm": p["payload_holes_mm"]}))
    for i, obstacle in enumerate(p.get("obstacles", ()), 1):
        lo, hi = obstacle["min_mm"], obstacle["max_mm"]
        meshes = _boxes((_block(tuple(lo), tuple(hi)),), np.zeros(3), _IDENTITY, _OBSTACLE_RGB)
        parts.append(ViewPart(f"obstacle.{i}", "OTHER_SUPPORT", f"固定障碍 {i}", None, meshes, dict(obstacle)))

    focus = _bounds(parts)
    grid = glb.board_hole_markers((board.edge_offset_mm,) * 2, (board.pitch_mm,) * 2,
                                 board.hole_count, board.thickness_mm, 3.)
    slab = _block((0., 0., 0.), (board.size_x_mm, board.size_y_mm, board.thickness_mm))
    rgb = class_table(ASSEMBLY_VIEW)["BREADBOARD"].rgb
    board_meshes = _primitives((slab, *grid), rgb, len(grid))
    parts.append(ViewPart("board", "BREADBOARD", "面包板", p["board_sku"],
                          tuple(_place(mesh, -board.thickness_mm * _UP, _IDENTITY) for mesh in board_meshes),
                          {"occupied_holes": p["holes"]}))

    marker = ViewMarker("payload.anchor", "OTHER_SUPPORT", "载荷外表面中心", anchor,
                        {"part_id": "payload", "normal": p["normal"]})
    warnings = list(p["warnings"])
    messages = {
        "FULL_BODY_INTERFERENCE_UNVERIFIED": "未验证整机的精确干涉和工具空间。",
        "FASTENERS_UNVERIFIED": "紧固件规格和有效旋入长度待核。",
        "LOCK_AND_LOAD_UNVERIFIED": "锁紧与承载待核。",
        "PREVIEW_ASSUMPTION": "行程参考点和移动正向采用试摆假设。",
        "SERIES_THREAD_ONLY": "工作面 M6 螺纹仅有系列标称。",
        "PREVIEW_ENVELOPE_RISK": "简模外包框可能干涉，请核对对应部件。",
    }
    geometry_note = (
        {"code": "TRANSLATION_STAGE_DISPLAY_GEOMETRY", "text": "位移台按完整体链加载，面包板孔为位置标记。"}
        if bodies else
        {"code": "TRANSLATION_STAGE_PREVIEW_GEOMETRY", "text": "按目录尺寸和放置结果绘制台面及接口。"
         "导轨、微分头、斜撑、底座外廓与孔深为简模，面包板孔为位置标记。"}
    )
    notes = (
        geometry_note,
        {"code": "PREVIEW_ASSUMPTION", "text": "载荷为虚拟板。预览网格仅用于查看运动归属和位姿。"},
    ) + tuple({"code": "TRANSLATION_STAGE_PLACEMENT_WARNING", "text": messages.get(w, w)} for w in warnings)
    for risk in p.get("preview_risks", ()):
        scope, _, part = risk.partition(":")
        message = "可能与邻件干涉" if scope == "OBSTACLE" else "可能超出面包板范围"
        notes += ({"code": "PREVIEW_ENVELOPE_RISK", "text": f"{part} {message}。"},)
    if bodies:
        notes += ({"code": _MOTION_NOTE, "text": _MOTION_TEXT, "motion_basis": _MOTION_ESTIMATE},)
    if fallback:
        notes += ({"code": "TRANSLATION_STAGE_DISPLAY_FALLBACK", "text": fallback["display_fallback"]},)
    if p.get("diagnostic"):
        notes += ({"code": "PATH_COLLISION", "text": "路径受阻时的示意位置，不能作为装配计划。"},)
    return ViewerScene(ASSEMBLY_VIEW, "BOARD", ("路径受阻示意" if p.get("diagnostic") else "手动位移台试装"), tuple(parts), (), (marker,),
                       *focus, *_bounds(parts),
                       identity={"stage_sku": p["stage_sku"], "board_sku": p["board_sku"],
                                 "positions_mm": p["positions_mm"],
                                 "reference_from_min_mm": p["reference_from_min_mm"],
                                 "trial_geometry": True, "warnings": warnings,
                                 **({"display_geometry": display.identity()} if display is not None else {})},
                       notes=notes, camera_axis=tuple(-u if vertical else u))


def plan_translation_stage_scene(
    revision: AssemblyPlanRevisionV1, context: ProjectionContext, *, display: DisplayAssets | None = None,
) -> ViewerScene:
    """Render the stage, its board and its observation binding at the revision's saved position.

    The native viewer consumes this scene directly. The placement is already in board/world coordinates.
    """
    stages = [item for item in revision.items if item.role is ItemRoleV1.TRANSLATION_STAGE]
    if len(stages) != 1:
        raise ViewerInputError("the native stage view requires exactly one translation stage")
    stage = stages[0]
    options = revision.derive_options.translation_stage
    if stage.stage is None or options is None:
        raise ViewerInputError("the plan is missing the translation stage placement or observation binding")
    if context.project.content_hash() != revision.bindings.project.project_hash.digest:
        raise ViewerInputError("the Project is not the one the plan revision binds")
    if not any(obs.observation_id == options.observation_id for obs in context.project.observations):
        raise ViewerInputError(f"the bound Project has no observation {options.observation_id}")

    placement = stage.stage.model_dump(mode="json", exclude_none=True)
    placement["obstacles"] = [obstacle.model_dump(mode="json") for obstacle in options.obstacles]
    catalog = KernelCatalog.from_sources(context.mechanical)
    assets = None
    if display is not None:
        binding, skus = plan_display_binding(revision, context)
        # An eligible asset must belong to the verified OpenSci document.
        if skus is not None and stage.stage.stage_sku not in skus:
            binding = None
        assets = StaticDisplay(display, binding)
    scene = translation_stage_scene(catalog, placement, display=assets, base_pose=stage.placement.pose_in_lab)
    lines, supply, _ = design_bom_lines(context.design_bom)
    stage_facts = {"item_id": stage.item_id}
    if stage.item_id in supply:
        stage_facts.update(design_bom_line=lines[stage.item_id], supply=supply[stage.item_id])
    part_ids = {"base": stage.item_id, "board": revision.board_item_id}
    parts = tuple(
        replace(
            part, part_id=part_ids.get(part.part_id, f"{stage.item_id}.{part.part_id}"),
            facts={**part.facts, **stage_facts} if "body_key" in part.facts and part.part_id != "payload"
            else part.facts,
        )
        for part in scene.parts
    )
    marker, = scene.markers
    marker = replace(
        marker, marker_id=options.observation_id, marker_class="OBSERVATION",
        label=f"{options.observation_id}（绑定观察点）",
        facts={**marker.facts, "part_id": f"{stage.item_id}.payload", "observation_id": options.observation_id},
    )
    notes = scene.notes
    if any(item.item_id not in (revision.board_item_id, stage.item_id) for item in revision.items):
        notes = ({
            "code": STAGE_ONLY_NOTE,
            "text": "Stage component view only. Other plan items and their layout checks are omitted.",
        }, *notes)
    return replace(
        scene, title=f"{stage.stage.stage_sku} / r{revision.revision}", parts=parts, markers=(marker,), notes=notes,
        identity={**scene.identity, "plan_id": revision.plan_id, "plan_revision": revision.revision,
                  "plan_digest": revision.content_digest, "observation_id": options.observation_id,
                  "plan_state": revision.status.state.value, "view_scope": "stage_component"},
    )
