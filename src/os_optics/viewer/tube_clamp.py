"""Local Viewer for the assembled SM1 tube and its stepped support chain."""
from __future__ import annotations

from dataclasses import replace
from math import cos, radians, sin

import numpy as np

from ..assembly_plan import glb
from ..assembly_plan.kernel.catalog import KernelCatalog
from ..assembly_plan.kernel.lens_seat import LensProfile
from ..layout.sections import Polygon, box, right_edge_at, triangulated_sections
from .lens_tube import _HARDWARE_METALLIC, _annulus, lens_tube_scene
from .model import ASSEMBLY_VIEW, ViewerScene, ViewMesh, ViewPart
from .palette import class_table

_COLORS = class_table(ASSEMBLY_VIEW)
_HOLE_MARKER_RGB = (.08, .09, .11)
_LID_RGB_SCALE = 1.17
_INSERTION_MM_DECIMALS = 9
# Both the tube clamp and the iris use this fork screw symbol when head dimensions are unknown.
_SYMBOLIC_HEAD_DIAMETER_RATIO = 1.5
_SYMBOLIC_HEAD_RADIUS_RATIO = _SYMBOLIC_HEAD_DIAMETER_RATIO / 2
_UP = np.array([0., 0., 1.])
# Cylinder x (axial) becomes z, y remains transverse, z becomes -x.
_VERTICAL = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
_IDENTITY = np.eye(3)


def _place(mesh, origin, rotation):
    return replace(mesh, positions=mesh.positions @ rotation.T + origin,
                   normals=None if mesh.normals is None else mesh.normals @ rotation.T)


def _member(catalog, sku, role):
    member = catalog.member(sku)
    if member is None or member.role != role:
        raise ValueError(f"Expected {role} for {sku}")
    return member


def _primitives(primitives, rgb, marker_count=0):
    shape = glb.tessellate(tuple(primitives), marker_primitives=marker_count)
    return tuple(
        ViewMesh(np.asarray(group.positions), np.asarray(group.indices).reshape(-1, 3),
                 _HOLE_MARKER_RGB if finish is glb.FinishV1.DARK and marker_count else rgb,
                 1., finish.value, normals=np.asarray(group.normals),
                 metallic=_HARDWARE_METALLIC if finish is glb.FinishV1.METAL else 0.)
        for finish, group in shape.groups.items()
    )


def _extrude(profile, lo, hi, rgb):
    """Extrude a planar profile (including holes) along the third coordinate."""
    points, faces = [], []
    for caps, rings in triangulated_sections(profile):
        for rim in caps:
            i = len(points)
            points.extend((x, y, z) for z in (lo, hi) for x, y in rim)
            faces.extend(((i, i + 2, i + 1), (i + 3, i + 4, i + 5)))
        for ring in rings:
            for (ax, ay), (bx, by) in zip(ring.coords, ring.coords[1:]):
                i = len(points)
                points.extend(((ax, ay, lo), (bx, by, lo), (bx, by, hi), (ax, ay, hi)))
                faces.extend(((i, i + 1, i + 2), (i, i + 2, i + 3)))
    return ViewMesh(np.asarray(points), np.asarray(faces), rgb, 1., "BODY", metallic=_HARDWARE_METALLIC)


def _clamp_meshes(clamp, section):
    """Closed clamp with a simplified flat seat and stepped vertical CAD hole."""
    if any(value is None for value in (clamp.body_thickness_mm, clamp.overall_width_mm,
                                       clamp.overall_height_mm, clamp.outer_diameter_mm)):
        raise ValueError("Tube clamp Viewer requires the closed body dimensions")
    half_x = clamp.body_thickness_mm / 2
    half_y = clamp.overall_width_mm / 2
    centre = clamp.centre_height_mm
    outer = clamp.outer_diameter_mm / 2
    top = clamp.overall_height_mm
    inner = clamp.clamp_inner_diameter_mm / 2
    lip = centre - inner
    seat = clamp.mounting_lower_cylinder_span_cad_mm
    kinds = {(hole.kind, hole.spec) for hole in (clamp.mounting_holes or ())}
    if clamp.mounting_counterbore_diameter_cad_mm is None or clamp.mounting_clearance_diameter_cad_mm is None:
        raise ValueError("The stepped mounting hole needs both CAD diameters")
    recess = clamp.mounting_counterbore_diameter_cad_mm / 2
    clearance = clamp.mounting_clearance_diameter_cad_mm / 2
    if not (("counterbore", "M4") in kinds and ("tapped", "M6-6H") in kinds
            and 0 < (seat or 0) < lip and half_x > recess):
        raise ValueError("Tube clamp Viewer requires the M4/M6 stepped CAD mounting hole")

    outline = Polygon([
        (y * half_y, centre + z * (top - centre if z >= 0 else outer))
        for y, z in glb.UNIT_CIRCLE
    ])
    bore = Polygon([(y * inner, centre + z * inner) for y, z in glb.UNIT_CIRCLE])
    # Flatten the very bottom of the bore across the counterbore mouth at its
    # intersection with the transverse arc. This keeps the schematic hole open.
    mouth = box(-recess, lip, recess, centre)
    arch = outline.difference(bore.union(mouth))
    side_min = 0. if section else -half_y
    # Map profile (y, z) extruded along x back into clamp-local (x, y, z).
    axial = np.roll(_IDENTITY, 1, axis=0)
    cover = arch.intersection(box(side_min, centre, half_y, top))
    lower = arch.intersection(box(side_min, lip, half_y, centre))
    rgb = _COLORS["TUBE_CLAMP"].rgb
    lid_rgb = tuple(channel * _LID_RGB_SCALE for channel in rgb)
    meshes = [
        _place(_extrude(cover, -half_x, half_x, lid_rgb), (0., 0., 0.), axial),
        _place(_extrude(lower, -half_x, half_x, rgb), (0., 0., 0.), axial),
    ]
    half_foot = right_edge_at(outline, -half_y, half_y, lip)
    footprint = box(-half_x, 0. if section else -half_foot, half_x, half_foot)
    for z0, z1, radius in ((0., seat, clearance), (seat, lip, recess)):
        hole = Polygon([(radius * x, radius * y) for x, y in glb.UNIT_CIRCLE])
        meshes.append(_extrude(footprint.difference(hole), z0, z1, rgb))
    return tuple(meshes)


def _vertical_cylinder(key, low, high, inner, outer, rgb, section, origin, rotation):
    return tuple(_place(mesh, origin, rotation @ _VERTICAL)
                 for mesh in _annulus(key, low, high, inner, outer, rgb, section))


def _bounds(parts):
    lows, highs = zip(*(part.bounds for part in parts), strict=True)
    return np.min(lows, axis=0), np.max(highs, axis=0)


def tube_clamp_scene(plan, catalog: KernelCatalog, profile: LensProfile, *, section: bool = False) -> ViewerScene:
    """Draw a solved board-coordinate plan. A section cuts the tube and upright hardware through their common axes."""
    tube = _member(catalog, plan.tube_sku, "LENS_TUBE").tube
    jaw = _member(catalog, plan.clamp_sku, "TUBE_CLAMP")
    clamp = jaw.clamp
    post = _member(catalog, plan.post_sku, "POST")
    holder = _member(catalog, plan.holder_sku, "POST_HOLDER")
    fork = _member(catalog, plan.fork_sku, "FORK_CLAMP")
    board = _member(catalog, plan.board_sku, "BREADBOARD")

    axis = np.asarray(plan.axis, dtype=float)
    rotation = np.column_stack((axis, np.cross(_UP, axis), _UP))
    start = np.asarray(plan.tube_start_mm, dtype=float)
    centre = np.asarray(plan.clamp_center_mm, dtype=float)
    post_top = np.asarray(plan.post_top_mm, dtype=float)
    clamp_base = centre - clamp.centre_height_mm * _UP
    holder_base = np.array([*post_top[:2], 0.])
    local = lens_tube_scene(tube, profile, optical_sku=plan.optical_sku, mode="DUAL_RING",
                            a_mm=plan.a_mm, flipped=plan.flipped, section=section)
    parts = []
    for part in local.parts:
        facts = dict(part.facts)
        if part.part_id == "tube":
            facts["support"] = "TUBE_CLAMP"
        elif part.part_id == "optic":
            facts["origin_board_mm"] = (start + facts["origin_s_mm"] * axis).tolist()
        parts.append(replace(part, meshes=tuple(_place(m, start, rotation) for m in part.meshes), facts=facts))

    partial = any(v is None for v in (clamp.overall_width_mm, clamp.overall_height_mm, clamp.outer_diameter_mm))
    if partial:
        # Draw the known cylindrical interface, never invent the missing external dimensions.
        cylinder = next((v for v in jaw.visual if v.kind == "CYLINDER" and v.axis == "x" and v.inner_radius_mm), None)
        if cylinder is None:
            raise ValueError("Missing tube clamp preview interface")
        half = clamp.body_thickness_mm / 2
        meshes = _annulus("clamp", -half, half, clamp.clamp_inner_diameter_mm / 2, cylinder.radius_mm,
                          _COLORS["TUBE_CLAMP"].rgb, section)
        meshes = tuple(_place(m, centre, rotation) for m in meshes)
    else:
        meshes = tuple(_place(m, clamp_base, rotation) for m in _clamp_meshes(clamp, section))
    parts.append(ViewPart("clamp", "TUBE_CLAMP", "夹持环 · 外廓未核" if partial else "闭合套筒安装夹",
                          plan.clamp_sku, meshes, {"centre_height_mm": clamp.centre_height_mm,
                                                  "geometry": "INTERFACE_ONLY" if partial else "SIMPLIFIED"}))

    seat = clamp.mounting_lower_cylinder_span_cad_mm
    engagement = plan.screw_length_mm - seat
    post_rgb = _COLORS["POST"].rgb
    # The shallow void in the rod represents the fastener envelope only.
    post_meshes = (
        *_vertical_cylinder("post", -post.length_mm, -engagement, 0., post.diameter_mm / 2,
                            post_rgb, section, post_top, rotation),
        *_vertical_cylinder("post bore", -engagement, 0., 2., post.diameter_mm / 2,
                            post_rgb, section, post_top, rotation),
    )
    insertion = holder.height_mm - (post_top[2] - post.length_mm)
    parts.append(ViewPart("post", "POST", "支杆 · 顶柱已拆", plan.post_sku, post_meshes,
                          {"top_stud": "REMOVED", "insertion_mm": round(float(insertion), _INSERTION_MM_DECIMALS)}))

    screw_rgb = _COLORS["TRIAL_FASTENER"].rgb
    screw = (
        *_vertical_cylinder("M4 shaft", -engagement, seat, 0., 2., screw_rgb, section, clamp_base, rotation),
        *_vertical_cylinder("M4 head", seat, seat + plan.head_height_mm, 0., plan.head_diameter_mm / 2,
                            screw_rgb, section, clamp_base, rotation),
    )
    parts.append(ViewPart("clamp.screw", "TRIAL_FASTENER", "M4 穿钉 · 装配假设", None, screw,
                          {"thread": "M4", "under_head_length_mm": plan.screw_length_mm,
                           "head_height_mm": plan.head_height_mm, "head_diameter_mm": plan.head_diameter_mm,
                           "nominal_insertion_mm": engagement, "supply": "UNVERIFIED"}))

    holder_rgb = _COLORS["POST_HOLDER"].rgb
    # Use the existing stepped primitives. The base also needs a relief where
    # the solved rod reaches below the shoulder (including the board boundary).
    holder_meshes = []
    rod_bottom = post_top[2] - post.length_mm
    for primitive in holder.visual:
        z0 = primitive.base_mm[2]
        z1 = z0 + primitive.length_mm
        if primitive.inner_radius_mm == 0. and rod_bottom < z1:
            split = max(z0, rod_bottom)
            if split > z0:
                holder_meshes.extend(_vertical_cylinder("holder base", z0, split, 0., primitive.radius_mm,
                                                        holder_rgb, section, holder_base, rotation))
            z0, inner = split, holder.post_diameter_mm / 2
        else:
            inner = primitive.inner_radius_mm
        holder_meshes.extend(_vertical_cylinder("holder", z0, z1, inner, primitive.radius_mm,
                                                holder_rgb, section, holder_base, rotation))
    parts.append(ViewPart("holder", "POST_HOLDER", "台阶接杆筒", plan.holder_sku, tuple(holder_meshes)))

    yaw = radians(plan.yaw_deg)
    fork_rotation = np.array([[cos(yaw), -sin(yaw), 0.], [sin(yaw), cos(yaw), 0.], [0., 0., 1.]])
    fork_rgb = _COLORS["OTHER_SUPPORT"].rgb
    parts.append(ViewPart("fork", "OTHER_SUPPORT", "叉形压板", plan.fork_sku,
                          tuple(_place(m, holder_base, fork_rotation) for m in _primitives(fork.visual, fork_rgb)),
                          {"yaw_deg": plan.yaw_deg, "hole_xy_mm": list(plan.hole_xy_mm)}))
    hole = np.array([*plan.hole_xy_mm, 0.])
    # The included board fastener is a locating symbol. Its head envelope and
    # under-head length are not needed for placing the fork.
    board_thread = float(fork.fork.thread[1:])
    head_z = fork.fork.body.max_mm[2]
    m6 = (
        *_vertical_cylinder("board screw shaft", 0., head_z, 0., board_thread / 2, fork_rgb, False, hole, _IDENTITY),
        *_vertical_cylinder("board screw head", head_z, head_z + board_thread / 2, 0.,
                            board_thread * _SYMBOLIC_HEAD_RADIUS_RATIO, fork_rgb, False, hole, _IDENTITY),
    )
    parts.append(ViewPart("fork.screw", "OTHER_SUPPORT", f"{fork.fork.thread} 随附板孔螺钉 · 简模", None, m6,
                          {"hole_xy_mm": list(plan.hole_xy_mm), "head": "SYMBOLIC", "included": True}))

    board_size = (board.size_x_mm, board.size_y_mm, board.thickness_mm)
    slab = glb.Primitive("BOX", "BODY", min_mm=(0., 0., 0.), max_mm=board_size)
    grid = glb.board_hole_markers((board.edge_offset_mm,) * 2, (board.pitch_mm,) * 2, board.hole_count,
                                  board.thickness_mm, 3.)
    board_meshes = _primitives((slab, *grid), _COLORS["BREADBOARD"].rgb, len(grid))
    focus_min, focus_max = _bounds(parts)
    parts.append(ViewPart("board", "BREADBOARD", "面包板", plan.board_sku,
                          tuple(_place(m, -board.thickness_mm * _UP, _IDENTITY) for m in board_meshes),
                          {"occupied_hole_xy_mm": list(plan.hole_xy_mm)}))
    bounds_min, bounds_max = _bounds(parts)
    notes = (*local.notes, {"code": "TRIAL_M4_FASTENER",
                            "text": "M4 穿钉为装配假设。杆顶孔仅示意螺钉伸入，供货、有效牙深及工具净空待核。"})
    if partial:
        notes += ({"code": "CLAMP_ENVELOPE_UNKNOWN", "text": "夹体外廓未核，仅显示夹持环，不能据此判断外部净空。"},)
    if section:
        notes += ({"code": "AXIAL_SECTION", "text": "沿筒轴与杆轴剖开支撑件，保留镜片、压板及面包板。"},)
    title = "SM1 / Tube clamp assembly" + (" / AXIAL SECTION" if section else "")
    return ViewerScene(ASSEMBLY_VIEW, "BOARD", title, tuple(parts), (), (),
                       focus_min, focus_max, bounds_min, bounds_max,
                       identity={**local.identity, "axis": axis.tolist(), "trial_geometry": True}, notes=notes,
                       camera_axis=tuple(axis.tolist()))
