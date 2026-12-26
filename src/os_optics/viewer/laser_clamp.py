"""Board-space preview of a solved dual-ring laser clamp trial assembly."""
from __future__ import annotations

import numpy as np

from ..assembly_plan import glb
from ..assembly_plan.kernel.catalog import KernelCatalog
from ..layout.sections import Polygon, box, cut_openings
from .lens_tube import _annulus
from .model import ASSEMBLY_VIEW, ViewerScene, ViewMarker, ViewPart
from .palette import class_table
from .tube_clamp import (
    _IDENTITY,
    _UP,
    _bounds,
    _extrude,
    _member,
    _place,
    _primitives,
    _vertical_cylinder,
)

_BODY = (.25, .26, .28)
_UPPER = (.34, .35, .37)
_METAL = (.56, .58, .62)
_NYLON = (.94, .83, .61)
_SOURCE = (.29, .52, .59)
_NON_GRIPPABLE_SOURCE_RGB = (.39, .64, .71)
_SPACER = (.62, .52, .76)
_AXIAL_EXTRUSION = np.roll(_IDENTITY, 1, axis=0)
_SHAFT_RADIUS = 2.4
_NYLON_TIP_RADIUS_MM = 1.65
_THUMB_HEAD_RADIUS_MM = 4.8
# Schematic proportions of the ring, its foot and the radial screws.
_RING_WALL_TO_BASE_THICKNESS = .8
_CROWN_FLAT_DEPTH_TO_BASE_THICKNESS = .05
_FOOT_HALF_WIDTH_TO_BASE_WIDTH = .3
_FOOT_TOP_DROP_TO_BORE_RADIUS = .8
_HEAD_LENGTH_TO_BASE_THICKNESS = .75
# The adjuster bushing and the opening in the lower plate share one radius.
_BUSHING_TO_KNOB_RADIUS = .72
_BUSHING_DROP_TO_BASE_THICKNESS = .05
_KNOB_RIM_HEIGHT_TO_RADIUS = .7
_SHAFT_END_TO_SHAFT_RADIUS = .8
_COLLAR_HEIGHT_TO_BASE_THICKNESS = .7


def _disk(y, z, radius):
    return Polygon([(y + radius * u, z + radius * v) for u, v in glb.UNIT_CIRCLE])


def _half(profile, section):
    if section:
        x0, _, x1, y1 = profile.bounds
        return profile.intersection(box(x0, 0., x1, y1))
    return profile


def _base_meshes(clamp, base, rotation, section):
    half_l = clamp.base_length_mm / 2
    half_w = clamp.base_width_mm / 2
    footprint = box(-half_l, -half_w, half_l, half_w)
    passage_centres = [(x, sign * clamp.ring_hole_offset_y_mm)
                       for x in clamp.ring_station_x_mm for sign in (-1, 1)]
    lower_holes = [*(_disk(x, 0., clamp.support_pilot_diameter_mm / 2)
                     for x in clamp.support_hole_x_mm),
                   _disk(clamp.centre_hole_x_mm, 0., clamp.lower_centre_bore_mm / 2),
                   _disk(clamp.knob_x_mm, 0., _BUSHING_TO_KNOB_RADIUS * clamp.knob_radius_mm)]
    upper_holes = [_disk(clamp.centre_hole_x_mm, 0., clamp.upper_centre_bore_mm / 2)]
    thickness = clamp.base_thickness_mm
    stack = clamp.base_stack_height_mm
    upper_bottom = stack - thickness
    shoulder = upper_bottom + clamp.upper_recess_depth_mm
    meshes = []
    for lo, hi, diameter, fixed, rgb in (
        (0., .5, clamp.lower_entry_diameter_mm, lower_holes, _BODY),
        (.5, thickness, clamp.lower_passage_diameter_mm, lower_holes, _BODY),
        (upper_bottom, shoulder, clamp.upper_recess_diameter_mm, upper_holes, _UPPER),
        (shoulder, stack, clamp.upper_passage_diameter_mm, upper_holes, _UPPER),
    ):
        holes = [*fixed, *(_disk(x, y, diameter / 2) for x, y in passage_centres)]
        profile = _half(cut_openings(footprint, holes), section)
        meshes.append(_place(_extrude(profile, lo, hi, rgb), base, rotation))
    end = box(-half_l - clamp.end_plate_thickness_mm, -half_w, -half_l, half_w)
    meshes.append(_place(_extrude(_half(end, section), 0., stack, _BODY), base, rotation))
    return tuple(meshes)


def _ring_meshes(clamp, centre, rotation, section):
    # Proportional outer arc, flattened crown and foot. The working bore
    # and axial band use the public dimensions.
    height = clamp.ring_axis_height_mm
    inner = clamp.ring_bore_diameter_mm / 2
    outer = inner + _RING_WALL_TO_BASE_THICKNESS * clamp.base_thickness_mm
    crown = outer - _CROWN_FLAT_DEPTH_TO_BASE_THICKNESS * clamp.base_thickness_mm
    foot_half = _FOOT_HALF_WIDTH_TO_BASE_WIDTH * clamp.base_width_mm
    foot = box(-foot_half, clamp.base_stack_height_mm - height, foot_half, -_FOOT_TOP_DROP_TO_BORE_RADIUS * inner)
    outline = _disk(0., 0., outer).intersection(box(-outer, -outer, outer, crown)).union(foot)
    bore = _disk(0., 0., inner)
    shell = outline.difference(bore)
    slots = []
    for y, z in clamp.contact_directions_yz:
        radial = np.array([y, z])
        tangent = np.array([-z, y]) * _SHAFT_RADIUS
        slots.append(Polygon([tangent, (outer + _SHAFT_RADIUS) * radial + tangent, (outer + _SHAFT_RADIUS) * radial - tangent, -tangent]))
    drilled = cut_openings(shell, slots)
    if section:
        visible = box(0., clamp.base_stack_height_mm - height, outer, crown)
        shell = shell.intersection(visible)
        drilled = drilled.intersection(visible)
    half_w = clamp.ring_width_mm / 2
    return tuple(
        _place(_extrude(profile, lo, hi, _BODY), centre, rotation @ _AXIAL_EXTRUSION)
        for lo, hi, profile in ((-half_w, -_SHAFT_RADIUS, shell),
                                (-_SHAFT_RADIUS, _SHAFT_RADIUS, drilled),
                                (_SHAFT_RADIUS, half_w, shell))
    )


def _adjuster_meshes(clamp, base, rotation, section):
    origin = base + clamp.knob_x_mm * rotation[:, 0]
    drop = clamp.knob_drop_mm
    radius = clamp.knob_radius_mm
    floor = clamp.base_thickness_mm
    shaft_r = radius / 2
    end = -drop + radius / 2
    shoulder = end + .1 * radius
    bushing_top = -_BUSHING_DROP_TO_BASE_THICKNESS * floor
    # Split the knob and shaft where they share an axis. The lock collar
    # surrounds the shaft, with its outer radius and drop from the STEP.
    return tuple(mesh for key, low, high, inner, outer, rgb in (
        ("knob", -drop, end, 0., radius, _BODY),
        ("knob rim", end, end + _KNOB_RIM_HEIGHT_TO_RADIUS * radius, shaft_r, radius, _BODY),
        ("shaft end", end, shoulder, 0., _SHAFT_END_TO_SHAFT_RADIUS * shaft_r, _METAL),
        ("shaft", shoulder, clamp.base_stack_height_mm - floor, 0., shaft_r, _METAL),
        ("lock collar", bushing_top - _COLLAR_HEIGHT_TO_BASE_THICKNESS * floor, bushing_top, shaft_r, radius, _UPPER),
        ("bushing", bushing_top, floor, shaft_r, _BUSHING_TO_KNOB_RADIUS * radius, _METAL),
    ) for mesh in _vertical_cylinder(key, low, high, inner, outer, rgb, section, origin, rotation))


def _screw_meshes(contact, radial, axis, retraction, radius, base_head_radius, head_length, section):
    # Translate the complete schematic screw outwards. Start its nylon end
    # exactly on the solved tangent plane.
    screw_rotation = np.column_stack((radial, np.cross(radial, axis), -axis))
    head = base_head_radius + retraction - radius
    neck = head - head_length
    return tuple(_place(mesh, contact, screw_rotation)
                 for key, lo, hi, r, rgb in (
                     ("nylon contact", 0., 2., _NYLON_TIP_RADIUS_MM, _NYLON),
                     ("screw shaft", 2., neck, _SHAFT_RADIUS, _METAL),
                     ("thumb head", neck, head, _THUMB_HEAD_RADIUS_MM, _BODY),
                 )
                 for mesh in _annulus(key, lo, hi, 0., r, rgb, section))


def laser_clamp_scene(catalog: KernelCatalog, placement: dict, *, section: bool = False) -> ViewerScene:
    """Draw the solver's placement, with a longitudinal half section on request."""
    p = placement
    clamp = _member(catalog, p["clamp_sku"], "LASER_CLAMP").laser_clamp
    board = _member(catalog, p["board_sku"], "BREADBOARD")
    axis = np.asarray(p["axis"], dtype=float)
    across = np.cross(_UP, axis)
    rotation = np.column_stack((axis, across, _UP))
    emission = np.asarray(p["origin_mm"], dtype=float)
    front = emission + p["emission_depth_mm"] * axis
    base = np.asarray(p["base_origin_mm"], dtype=float)
    sections = p["sections"]

    housing = []
    for segment in sections:
        rgb = _SOURCE if segment["grippable"] else _NON_GRIPPABLE_SOURCE_RGB
        meshes = _annulus("housing", -segment["end_mm"], -segment["start_mm"], 0.,
                          segment["diameter_mm"] / 2, rgb, section)
        housing.extend(_place(mesh, front, rotation) for mesh in meshes)
    parts = [
        ViewPart("source", "OTHER_SUPPORT", "自备激光光源 · 分段壳体", None, tuple(housing),
                 {"supply": "CUSTOMER_OWNED", "sections": list(sections),
                  "front_mm": front.tolist(), "emission_mm": emission.tolist(),
                  "emission_depth_mm": p["emission_depth_mm"]}),
        ViewPart("base", "OTHER_SUPPORT", "俯仰底座 · 上下板与端片", p["clamp_sku"],
                 _base_meshes(clamp, base, rotation, section),
                 {"base_origin_mm": base.tolist(), "depth_mm": p["depth_mm"], "tilt_deg": 0.}),
        ViewPart("base.adjuster", "OTHER_SUPPORT", "下置俯仰旋钮、锁紧环与螺杆", None,
                 _adjuster_meshes(clamp, base, rotation, section),
                 {"parent": "base", "thread": clamp.adjuster_thread, "drop_mm": clamp.knob_drop_mm,
                  "board_clearance_mm": p["board_clearance_mm"],
                  "spacer_clearance_mm": p["spacer_clearance_mm"]}),
    ]

    head_radius = clamp.pose_max_mm[2] - clamp.ring_axis_height_mm
    head_length = _HEAD_LENGTH_TO_BASE_THICKNESS * clamp.base_thickness_mm
    contacts = np.asarray(p["contacts_mm"], dtype=float).reshape(2, 3, 3)
    for i, position in enumerate(p["ring_centres_mm"]):
        centre = np.asarray(position, dtype=float)
        ring_id = f"ring.{i + 1}"
        diameter = p["ring_diameters_mm"][i]
        retraction = p["tip_retraction_mm"][i]
        parts.append(ViewPart(ring_id, "OTHER_SUPPORT", f"闭环 {i + 1} · Ø{diameter:g} 接触截面",
                              None, _ring_meshes(clamp, centre, rotation, section),
                              {"parent": "base", "centre_mm": centre.tolist(),
                               "contact_diameter_mm": diameter, "contacts_mm": contacts[i].tolist(),
                               "tip_retraction_mm": retraction}))
        for j, ((y, z), contact) in enumerate(zip(clamp.contact_directions_yz, contacts[i], strict=True), 1):
            # The axial cut retains +y. Its top screw is halved and the
            # negative-y lower screw is removed with that side of the ring.
            if section and y < 0:
                continue
            radial = y * across + z * _UP
            tip_meshes = _screw_meshes(contact, radial, axis, retraction, diameter / 2,
                                       head_radius, head_length, section and y == 0)
            parts.append(ViewPart(f"{ring_id}.screw.{j}", "OTHER_SUPPORT", f"径向顶丝 {i + 1}.{j} · 接触简模",
                                  None, tip_meshes, {"parent": ring_id, "contact_mm": contact.tolist(),
                                                     "geometry": "CONTACT_ASSUMPTION", "engagement": "UNVERIFIED"}))

    for i, (x, hole) in enumerate(zip(clamp.support_hole_x_mm, p["holes"], strict=True), 1):
        top = base + x * axis
        radius = p["spacer_diameter_mm"] / 2
        spacer = _vertical_cylinder("spacer", -p["spacer_height_mm"], 0., 0., radius,
                                    _SPACER, section, top, rotation)
        parts.append(ViewPart(f"spacer.{i}", "OTHER_SUPPORT", f"自备隔柱 {i} · 外廓", None, spacer,
                              {"supply": "CUSTOMER_OWNED_ASSUMPTION", "hole": list(hole),
                               "top_mm": top.tolist(), "fastener": "UNVERIFIED"}))

    focus = _bounds(parts)
    grid = glb.board_hole_markers((board.edge_offset_mm,) * 2, (board.pitch_mm,) * 2,
                                 board.hole_count, board.thickness_mm, 3.)
    slab = glb.Primitive("BOX", "BODY", min_mm=(0., 0., 0.),
                         max_mm=(board.size_x_mm, board.size_y_mm, board.thickness_mm))
    board_meshes = _primitives((slab, *grid), class_table(ASSEMBLY_VIEW)["BREADBOARD"].rgb, len(grid))
    parts.append(ViewPart("board", "BREADBOARD", "面包板", p["board_sku"],
                          tuple(_place(m, -board.thickness_mm * _UP, _IDENTITY) for m in board_meshes),
                          {"occupied_holes": [list(hole) for hole in p["holes"]]}))

    marker = ViewMarker("source.emission", "OTHER_SUPPORT", "出光点", emission,
                        {"axis": axis.tolist(), "source_part": "source"})
    notes = (
        {"code": "LASER_CLAMP_TRIAL_GEOMETRY", "text": "按公用工程尺寸定位，环外廓、环脚、板孔细节及调节副采用比例简模。"
         "顶丝端面定位到壳体接触点，杆头及导孔为简模，行程、啮合和锁紧待核。"},
        {"code": "LASER_CLAMP_SPACER_ENVELOPE", "text": "隔柱仅画自备试装外廓。通孔、M6 连接件、"
         "有效牙深和承载待核。板孔为位置标记。"},
    )
    if section:
        notes += ({"code": "AXIAL_SECTION", "text": "沿光轴和两隔柱轴剖开，"
                   "保留远侧斜顶丝、顶部顶丝的半剖及整张面包板。"},)
    warnings = list(p["warnings"])
    notes += tuple({"code": "LASER_CLAMP_PLACEMENT_WARNING", "text": str(warning)} for warning in warnings)
    title = "双环激光头夹试装" + (" / 轴向剖视" if section else "")
    return ViewerScene(ASSEMBLY_VIEW, "BOARD", title, tuple(parts), (), (marker,),
                       *focus, *_bounds(parts),
                       identity={"axis": axis.tolist(), "section": section, "trial_geometry": True,
                                 "warnings": warnings, "insertion_clearance_mm": p["insertion_clearance_mm"],
                                 "opening_clearance_mm": p["opening_clearance_mm"]},
                       notes=notes, camera_axis=tuple(axis))
