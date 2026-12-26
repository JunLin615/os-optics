"""Planar sections for stepped mechanical previews. All coordinates use the section's local frame in mm."""

from shapely import constrained_delaunay_triangles
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

__all__ = ["Polygon", "box", "cut_openings", "drill", "right_edge_at", "triangulated_sections"]


def cut_openings(profile, openings):
    """Cut an entire set of slots at once, allowing adjacent or overlapping openings."""
    return profile.difference(unary_union(openings))


def drill(profile, centres, radius, quadrant_segments):
    """Preserve the supplied hole order and circular approximation for reproducible meshes."""
    for centre in centres:
        profile = profile.difference(Point(*centre).buffer(radius, quad_segs=quadrant_segments))
    return profile


def right_edge_at(profile, left, right, height):
    return profile.intersection(LineString([(left, height), (right, height)])).bounds[2]


def triangulated_sections(profile):
    """Yield counterclockwise caps and oriented boundary rings, retaining holes and disconnected shells."""
    for polygon in getattr(profile, "geoms", (profile,)):
        if polygon.is_empty or polygon.geom_type != "Polygon":
            continue
        polygon = orient(polygon)
        triangles = constrained_delaunay_triangles(polygon)
        caps = (list(orient(triangle).exterior.coords)[:3] for triangle in triangles.geoms)
        yield caps, (polygon.exterior, *polygon.interiors)
