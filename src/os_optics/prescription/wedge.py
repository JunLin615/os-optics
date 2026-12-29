"""Two plane faces in different frames, with an optional silvered rear face."""
from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, localcontext

from .._vendor.shared_contracts.common.decimal_string import decimal_to_string
from .._vendor.shared_contracts.design_catalog import AIR, BoxGeometryV1, SurfaceSetModelV1
from .._vendor.shared_contracts.design_catalog.enums import FactStatus, ModelFidelity
from .._vendor.shared_contracts.design_catalog.optical_catalog import DECIMAL_CONTEXT
from ..composition.rotation import conjugate, norm, rotate, sub
from .profile_bounds import ENVELOPE_QUANTUM

_VERTEX_TOLERANCE_MM = 1e-9
_AXIS_TOLERANCE = 1e-12


def _vector(v):
    return tuple(decimal_to_string(Decimal(repr(x))) for x in v)


def same_plane(first, last, a, b):
    """Whether the return row is the same physical entrance window, seen from inside."""
    return (last.is_plane and not last.is_section and not last.is_mirror and not last.material and not last.diffractive
            and first.clear_semi_diameter_mm == last.clear_semi_diameter_mm
            and first.mechanical_semi_diameter_mm == last.mechanical_semi_diameter_mm
            and (first.coating.coating_id if first.coating else None) == (last.coating.coating_id if last.coating else None)
            and norm(sub(a.vertex_mm, b.vertex_mm)) <= _VERTEX_TOLERANCE_MM and norm(sub(a.frame.axis, b.frame.axis)) <= _AXIS_TOLERANCE)


def make_body(group, rear, band, approximations):
    """The member frame is the entrance frame. Body normals face out, a silvered face reflects from inside."""
    front, back = group.surfaces
    medium, = group.media
    inverse = conjugate(group.frame.quaternion)
    point = rotate(inverse, sub(rear.vertex_mm, group.pose.position_mm))
    axis = rotate(inverse, rear.frame.axis)
    ux = rotate(inverse, rotate(rear.frame.quaternion, (1., 0., 0.)))
    if axis[2] <= 0:
        raise ValueError("a wedge needs a rear face with positive axial normal")
    with localcontext(DECIMAL_CONTEXT):
        x, y, z = map(Decimal, _vector(point))
        nx, ny, nz = map(Decimal, _vector(axis))
        offset = (x * x + y * y).sqrt()
        clear = max(front.clear_semi_diameter_mm, offset + back.clear_semi_diameter_mm)
        stated = {s.mechanical_semi_diameter_mm for s in (front, back) if s.mechanical_semi_diameter_mm}
        if len(stated) > 1 or stated and min(stated) < clear:
            raise ValueError("a wedge needs a common round outline covering both clear apertures")
        radius = next(iter(stated)) if stated else clear.quantize(ENVELOPE_QUANTUM, rounding=ROUND_CEILING)
        top = (z + (nx * x + ny * y + radius * (nx * nx + ny * ny).sqrt()) / nz).quantize(ENVELOPE_QUANTUM, rounding=ROUND_CEILING)
        if top <= 0:
            raise ValueError("the wedge rear face is behind the entrance")
        group.edge = radius
        group.edge_basis = "round body enclosing both clear apertures"
        half = decimal_to_string(top / 2)
        edge = decimal_to_string(radius)
        group.box = BoxGeometryV1(center_mm=("0", "0", half), half_extents_mm=(edge, edge, half), status=FactStatus.DERIVED)
    faces = [{"point_mm": _vector(point), "outward_normal": _vector(axis)},
             {"point_mm": ("0", "0", "0"), "outward_normal": ("0", "0", "-1")}]
    surfaces = []
    for i, (s, face) in enumerate(zip((front, back), reversed(faces)), 1):
        normal = _vector([-a for a in axis]) if s.is_mirror else face["outward_normal"]
        surfaces.append(dict(surface_id=f"S{i}", origin_mm=face["point_mm"], normal=normal,
                             u_axis=_vector(ux) if i == 2 else ("1", "0", "0"),
                             medium_front=medium if s.is_mirror else AIR, medium_back=AIR if s.is_mirror else medium,
                             clear_radius_mm=decimal_to_string(s.clear_semi_diameter_mm),
                             coating_id=s.coating.coating_id if s.coating else None,
                             traced="REFLECTED" if s.is_mirror else "TRANSMITTED", status=FactStatus.SPECIFIED))
    group.model = SurfaceSetModelV1(fidelity=ModelFidelity.SURFACE_PRESCRIPTION, surfaces=surfaces,
                                    body=dict(medium=medium, faces=faces, side_radius_mm=edge),
                                    valid_band_nm=band, approximations=tuple(sorted(approximations)), status=FactStatus.SPECIFIED)
