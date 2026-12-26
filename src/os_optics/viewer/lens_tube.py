"""Native local lens-tube view. Does not create an assembly plan or a support relation."""
from __future__ import annotations

import numpy as np

from ..assembly_plan import glb
from ..assembly_plan.kernel.lens_seat import LensProfile
from ..assembly_plan.kernel.lens_tube import Mode, ThreadInsert, solve_lens_tube
from ..assembly_plan.mechanical.model import LensTubeIdentityV1
from .assembly import part_meshes
from .model import ASSEMBLY_VIEW, ViewerScene, ViewMesh, ViewPart
from .palette import class_table

_GLASS_ALPHA = .55
_GLASS_RGB = (.34, .72, .97)
_HARDWARE_METALLIC = .32
_SURFACE_ROUGHNESS = .32
_SECTION_PLANE_TOLERANCE_MM = 1e-9
_LENS_RADIAL_INTERVALS = 32


def _mesh(key, shape, finish, rgb):
    appearance = glb.AppearanceV1(base_color_rgb=rgb, finish=finish)
    (points, triangles), = part_meshes(glb.part_glb_bytes(key, shape, appearance))
    glass = finish == glb.FinishV1.GLASS
    return ViewMesh(points, triangles, rgb, _GLASS_ALPHA if glass else 1., finish.value,
                    metallic=0. if glass else _HARDWARE_METALLIC, roughness=_SURFACE_ROUGHNESS,
                    transmission=float(glass))


def _annulus(key, x0, x1, inner, outer, rgb, section):
    cylinder = glb.Primitive("CYLINDER", "BODY", base_mm=(x0, 0., 0.), axis="x",
                             length_mm=x1 - x0, radius_mm=outer, inner_radius_mm=inner)
    shell = _mesh(key, glb.tessellate((cylinder,)), glb.FinishV1.BODY, rgb)
    if not section:
        return (shell,)
    # The native tessellation contains both meridians of the y=0 plane. Cut there only.
    faces = shell.triangles[(shell.positions[shell.triangles, 1] >= -_SECTION_PLANE_TOLERANCE_MM).all(axis=1)]
    indices, remap = np.unique(faces.ravel(), return_inverse=True)
    half = ViewMesh(shell.positions[indices], remap.reshape(-1, 3), rgb, 1., "BODY", metallic=_HARDWARE_METALLIC)
    caps = []
    for lo, hi in ((inner, outer), (-outer, -inner)):
        points = np.array([(x0, 0., lo), (x1, 0., lo), (x1, 0., hi), (x0, 0., hi)])
        caps.append(ViewMesh(points, np.array([(0, 1, 2), (0, 2, 3)]), rgb, 1., "BODY"))
    return (half, *caps)


def lens_tube_scene(tube: LensTubeIdentityV1, profile: LensProfile, *, optical_sku: str,
                    mode: Mode = "CAD", a_mm: float | None = None, flipped: bool = False,
                    minus: ThreadInsert | None = None, plus: ThreadInsert | None = None,
                    section: bool = False) -> ViewerScene:
    """Solve and draw the same local request. The axial section removes half of the hardware only."""
    fit = solve_lens_tube(tube, profile, mode=mode, a_mm=a_mm, flipped=flipped, minus=minus, plus=plus)
    lens = profile.flipped() if flipped else profile
    outer, bore = tube.outer_diameter_mm / 2, tube.cad_bore_mm / 2
    colors = class_table(ASSEMBLY_VIEW)
    body = _annulus("tube", 0., tube.length_mm, bore, outer, colors["LENS_TUBE"].rgb, section)
    parts = [ViewPart("tube", "LENS_TUBE", "SM1 · 透镜套筒", tube.opensci_sku, body,
                      {"length_mm": tube.length_mm, "mode": mode, "support": "NOT_INSTALLED"})]
    for i, (lo, hi) in enumerate(fit.ring_intervals_mm):
        name = ("minus", "plus")[i]
        added = i >= len(tube.ring_starts_mm)
        category = "TRIAL_RING" if added else "RETAINING_RING"
        ring = _annulus(name, lo, hi, tube.ring_opening_mm / 2, bore, colors[category].rgb, section)
        label = ("负端压圈", "正端压圈")[i] + (" · 装配假设" if added else "")
        parts.append(ViewPart(name, category, label, None, ring,
                              {"start_mm": lo, "end_mm": hi, "added": added, "supply": "UNVERIFIED"}))
    notes = [{"code": "TUBE_TRIAL", "text": "装配假设 · 无垫同轴试摆。供货、啮合和锁紧未验证。"}]
    if "OPTICAL_PATH_BLOCKED" in fit.signals:
        notes.append({"code": "OPTICAL_PATH_BLOCKED", "text": "实心端件遮挡光路。"})
    else:
        notes.append({"code": "OPTICAL_CLEARANCE", "text": "实际通光未验证。"})
    for end, insert, interval in (("end.minus", minus, fit.minus_insert_interval_mm),
                                  ("end.plus", plus, fit.plus_insert_interval_mm)):
        if insert is None:
            continue
        if interval is None or insert.inner_diameter_mm is None:
            notes.append({"code": "INSERT_SHAPE_UNKNOWN", "text": f"{end} 进给或孔径未知，未绘制端件。"})
            continue
        if interval[1] > interval[0]:
            meshes = _annulus(end, *interval, insert.inner_diameter_mm / 2, bore, colors["ADAPTER"].rgb, section)
            parts.append(ViewPart(end, "ADAPTER", "端件占位", None, meshes,
                                  {"depth_mm": insert.depth_mm, "inner_diameter_mm": insert.inner_diameter_mm}))
    radii = sorted({i * lens.diameter_mm / (2 * _LENS_RADIAL_INTERVALS) for i in range(_LENS_RADIAL_INTERVALS + 1)}
                   | {tube.ring_opening_mm / 2})
    contour = tuple((r, fit.origin_s_mm + surface.z_at(r))
                    for surface, rs in ((lens.front, radii), (lens.rear, reversed(radii))) for r in rs)
    glass = glb.FinishV1.GLASS
    mesh = _mesh("optic", glb.tessellate_revolved((contour,), axis="x", finish=glass), glass, _GLASS_RGB)
    parts.append(ViewPart("optic", "OPTIC", "透镜", optical_sku, (mesh,),
                          {"origin_s_mm": fit.origin_s_mm, "contact": fit.contact_status, "flipped": flipped}))
    low = np.array([0., -outer, -outer])
    high = np.array([tube.length_mm, outer, outer])
    title = f"SM1 / {tube.length_mm:g} mm / {mode.replace('_', ' ')}" + (" / SECTION" if section else "")
    return ViewerScene(ASSEMBLY_VIEW, "TUBE_LOCAL", title, tuple(parts), (), (),
                       low, high, low, high, identity={"mode": mode, "section": section,
                                                     "trial_clear_aperture_mm": fit.trial_clear_aperture_mm},
                       notes=tuple(notes))
