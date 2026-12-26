"""Board-space preview of a solved variable iris and its support chain."""

from __future__ import annotations

from dataclasses import replace
from math import cos, pi, radians, sin
from typing import TYPE_CHECKING

import numpy as np

from ..assembly_plan import glb
from ..assembly_plan.kernel.catalog import KernelCatalog
from ..layout.sections import Polygon, box
from .model import ASSEMBLY_VIEW, ViewerScene, ViewPart
from .tube_clamp import (
    _COLORS,
    _IDENTITY,
    _SYMBOLIC_HEAD_DIAMETER_RATIO,
    _UP,
    _bounds,
    _extrude,
    _member,
    _place,
    _primitives,
    _vertical_cylinder,
)

if TYPE_CHECKING:
    from ..assembly_plan.kernel.iris import IrisPlacement


_M4_RADIUS = 2.
_CIRCLE_SEGMENTS = 128
_HOUSING_RGB = (.24, .25, .27)
_STOP_RGB = (.13, .14, .15)
_STOP_METALLIC = .16
_STUD_RGB = (.49, .51, .54)
# The sketch uses one thin annular stop at the nominal optical plane.
_STOP_HALF_THICKNESS_MM = .15


def _disk(radius, height=0., *, clear=False):
    # Put the edge midpoints on the nominal clear circle so faceting never
    # clips a ray inside the requested radius.
    step = 2 * pi / _CIRCLE_SEGMENTS
    if clear:
        radius /= cos(step / 2)
    return Polygon([
        (radius * cos(i * step), height + radius * sin(i * step))
        for i in range(_CIRCLE_SEGMENTS)
    ])


def _iris_meshes(iris, p, optic, rotation, section):
    # Work in transverse y/z, with the optical centre at (0, 0).
    outer = iris.body_diameter_mm / 2
    half = iris.body_thickness_mm / 2
    bottom = -iris.centre_height_mm
    limit = box(0. if section else -outer, bottom, outer, outer)
    core = _disk(iris.core_radius_mm)
    housing = _disk(outer, -iris.axis_offset_mm).difference(core).intersection(limit)
    clear = _disk(p.opening_diameter_mm / 2, clear=True)
    stop = core.difference(clear).intersection(limit)

    # Model the mounting pocket as a clearance envelope around the visible
    # M4 stud. Its shape carries no claim about the internal thread geometry.
    pocket_top = bottom + p.stud_projection_mm + p.core_clearance_mm
    pocket = box(-_M4_RADIUS, bottom - 1., _M4_RADIUS, pocket_top)
    centre_half = min(half, _M4_RADIUS)
    profiles = [
        (housing.difference(pocket), -centre_half, centre_half),
    ]
    if centre_half < half:
        profiles.extend(((housing, -half, -centre_half), (housing, centre_half, half)))

    # Map extruded (y, z, x) to (x, y, z) before applying board rotation.
    axial = rotation @ np.roll(_IDENTITY, 1, axis=0)
    shell = tuple(
        _place(_extrude(profile, lo, hi, _HOUSING_RGB), optic, axial)
        for profile, lo, hi in profiles
    )
    stop_mesh = _place(_extrude(stop, -_STOP_HALF_THICKNESS_MM, _STOP_HALF_THICKNESS_MM, _STOP_RGB), optic, axial)
    return (*shell, replace(stop_mesh, material="DARK", metallic=_STOP_METALLIC))


def iris_scene(p: IrisPlacement, catalog: KernelCatalog, *, section: bool = False) -> ViewerScene:
    """Draw resolved geometry in board coordinates, with an optional axial half section."""
    iris = _member(catalog, p.iris_sku, "IRIS_DIAPHRAGM").iris
    post = _member(catalog, p.post_sku, "POST")
    holder = _member(catalog, p.holder_sku, "POST_HOLDER")
    fork = _member(catalog, p.fork_sku, "FORK_CLAMP")
    board = _member(catalog, p.board_sku, "BREADBOARD")

    axis = np.asarray(p.axis, dtype=float)
    rotation = np.column_stack((axis, np.cross(_UP, axis), _UP))
    optic = np.asarray(p.optic_mm, dtype=float)
    post_top = np.asarray(p.post_top_mm, dtype=float)
    holder_base = np.array([*post_top[:2], 0.])
    hole = np.array([*p.hole_xy_mm, 0.])
    yaw = radians(p.yaw_deg)
    fork_rotation = np.array([[cos(yaw), -sin(yaw), 0.], [sin(yaw), cos(yaw), 0.], [0., 0., 1.]])

    iris_part = ViewPart(
        "iris", "OPTIC", "可变光阑", p.iris_sku, _iris_meshes(iris, p, optic, rotation, section),
        {"optic_mm": optic.tolist(), "opening_diameter_mm": p.opening_diameter_mm,
         "geometry": "STATIC_ANNULAR_STOP", "core_clearance_mm": p.core_clearance_mm},
    )

    post_rgb = _COLORS["POST"].rgb
    bore_start = -p.post_engagement_mm
    post_meshes = (
        *_vertical_cylinder("post", -post.length_mm, bore_start, 0., post.diameter_mm / 2,
                            post_rgb, section, post_top, rotation),
        *_vertical_cylinder("post bore", bore_start, 0., _M4_RADIUS, post.diameter_mm / 2,
                            post_rgb, section, post_top, rotation),
    )
    post_part = ViewPart(
        "post", "POST", "支杆", p.post_sku, post_meshes,
        {"post_top_mm": post_top.tolist(), "insertion_mm": p.insertion_mm,
         "insertion_range_mm": list(p.insertion_range_mm)},
    )
    stud = _vertical_cylinder("M4 stud", bore_start, p.stud_projection_mm, 0., _M4_RADIUS,
                              _STUD_RGB, section, post_top, rotation)
    stud_part = ViewPart(
        "iris.stud", "TRIAL_FASTENER", "M4 短顶柱 · 装配假设", None, stud,
        {"thread": "M4", "length_mm": p.stud_length_mm, "projection_mm": p.stud_projection_mm,
         "post_engagement_mm": p.post_engagement_mm, "supply": "UNVERIFIED"},
    )

    holder_rgb = _COLORS["POST_HOLDER"].rgb
    holder_meshes = []
    rod_bottom = post_top[2] - post.length_mm
    for primitive in holder.visual:
        z0 = primitive.base_mm[2]
        z1 = z0 + primitive.length_mm
        inner = primitive.inner_radius_mm
        if inner == 0. and rod_bottom < z1:
            split = max(z0, rod_bottom)
            if split > z0:
                holder_meshes.extend(_vertical_cylinder("holder base", z0, split, 0., primitive.radius_mm,
                                                        holder_rgb, section, holder_base, rotation))
            z0, inner = split, holder.post_diameter_mm / 2
        holder_meshes.extend(_vertical_cylinder("holder", z0, z1, inner, primitive.radius_mm,
                                                holder_rgb, section, holder_base, rotation))
    holder_part = ViewPart("holder", "POST_HOLDER", "台阶接杆筒", p.holder_sku, tuple(holder_meshes))

    fork_rgb = _COLORS["OTHER_SUPPORT"].rgb
    fork_part = ViewPart(
        "fork", "OTHER_SUPPORT", "叉形压板", p.fork_sku,
        tuple(_place(m, holder_base, fork_rotation) for m in _primitives(fork.visual, fork_rgb)),
        {"yaw_deg": p.yaw_deg, "hole_xy_mm": list(p.hole_xy_mm)},
    )
    # Match the existing locating symbol for the included screw. No board-side
    # penetration is inferred from its thread designation.
    thread = float(fork.fork.thread[1:])
    head_z = fork.fork.screw_seat_height_mm or fork.fork.body.max_mm[2]
    head_height = fork.fork.screw_head_height_mm or thread / 2
    head_radius = (fork.fork.screw_head_diameter_mm or thread * _SYMBOLIC_HEAD_DIAMETER_RATIO) / 2
    screw = (
        *_vertical_cylinder("board screw shaft", 0., head_z, 0., thread / 2, fork_rgb, False, hole, _IDENTITY),
        *_vertical_cylinder("board screw head", head_z, head_z + head_height, 0., head_radius,
                            fork_rgb, False, hole, _IDENTITY),
    )
    screw_part = ViewPart(
        "fork.screw", "OTHER_SUPPORT", f"{fork.fork.thread} 随附板孔螺钉 · 简模", None, screw,
        {"hole_xy_mm": list(p.hole_xy_mm), "head": "CATALOG" if fork.fork.screw_head_diameter_mm else "SYMBOLIC",
         "included": True},
    )

    support = (iris_part, stud_part, post_part, holder_part, fork_part, screw_part)
    size = (board.size_x_mm, board.size_y_mm, board.thickness_mm)
    slab = glb.Primitive("BOX", "BODY", min_mm=(0., 0., 0.), max_mm=size)
    grid = glb.board_hole_markers((board.edge_offset_mm,) * 2, (board.pitch_mm,) * 2, board.hole_count,
                                  board.thickness_mm, 3.)
    board_part = ViewPart(
        "board", "BREADBOARD", "面包板", p.board_sku,
        tuple(_place(m, -board.thickness_mm * _UP, _IDENTITY)
              for m in _primitives((slab, *grid), _COLORS["BREADBOARD"].rgb, len(grid))),
        {"occupied_hole": list(p.hole), "occupied_hole_xy_mm": list(p.hole_xy_mm)},
    )
    parts = (*support, board_part)
    notes = (
        {"code": "STATIC_IRIS_PREVIEW", "text": "以名义光阑平面上的静态薄环表示当前净孔。外壳、底孔及芯体为简模。"},
        {"code": "TRIAL_M4_STUD", "text": "短顶柱为装配假设。牙深、啮合与锁紧待核。",
         "contact_uncertainties": list(p.contact_uncertainties)},
    )
    if section:
        notes += ({"code": "AXIAL_SECTION", "text": "沿光轴与支杆轴剖开光阑、顶柱和杆筒，保留压板及面包板。"},)
    title = "Variable iris assembly" + (" / AXIAL SECTION" if section else "")
    return ViewerScene(ASSEMBLY_VIEW, "BOARD", title, parts, (), (),
                       *_bounds(support), *_bounds(parts),
                       identity={"axis": axis.tolist(), "section": section, "trial_geometry": True},
                       notes=notes, camera_axis=tuple(axis.tolist()))
