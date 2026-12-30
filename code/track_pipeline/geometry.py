"""Small, dependency-free 2D/3D geometry helpers.

The checkpoint corridor is a vertical prism: clipping is done in XZ while all
Y coordinates are retained.  Polygons are triangulated when they are concave;
this lets the clipper use convex prisms without requiring Shapely.
"""

from __future__ import annotations

import warnings as warning_module
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from . import geometry_backend
from .geometry_backend import (
    cross_2d,
    polygon_is_convex,
    remove_close_points_2d,
    signed_area_2d,
)
from .models import CheckpointGraph, Slice

EPS = 1e-9


def slice_length_m(graph: CheckpointGraph, slice_: Slice) -> float:
    """Return the physical length of one checkpoint-edge interval.

    Keeping this small geometric primitive here avoids making race analysis
    depend on graph feature or route-analysis implementation modules.
    """
    return edge_length_m(graph, slice_.edge) * max(
        0.0, float(slice_.t_end - slice_.t_start)
    )


def convex_hull_2d(points: Sequence[Sequence[float]]) -> List[np.ndarray]:
    """Monotone-chain convex hull, returned counter-clockwise."""
    pts = sorted({(float(p[0]), float(p[1])) for p in points})
    if len(pts) <= 1:
        return [np.asarray(p, dtype=np.float64) for p in pts]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[Tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return [np.asarray(p, dtype=np.float64) for p in hull]


def _point_in_triangle_2d(
    p: Sequence[float], a: Sequence[float], b: Sequence[float], c: Sequence[float], eps: float
) -> bool:
    c1 = cross_2d(a, b, p)
    c2 = cross_2d(b, c, p)
    c3 = cross_2d(c, a, p)
    return (c1 >= -eps and c2 >= -eps and c3 >= -eps) or (
        c1 <= eps and c2 <= eps and c3 <= eps
    )


def triangulate_polygon_2d(
    points: Sequence[Sequence[float]], eps: float = 1e-8
) -> Tuple[List[np.ndarray], List[str]]:
    """Triangulate a simple polygon, including concave polygons.

    Returns a list of CCW triangles and non-fatal warnings.  Invalid or
    degenerate polygons return no cells rather than inventing area with a
    convex hull; use polygon_cells_2d() for optional Shapely repair.
    """
    warnings: List[str] = []
    p = remove_close_points_2d(points, eps)
    if len(p) < 3:
        return [], ["polygon has fewer than three distinct vertices"]

    area = signed_area_2d(p)
    # A bow-tie can have zero signed area while still enclosing two real
    # faces.  Defer degeneracy handling until after self-intersection checks.
    if abs(area) <= eps and len(p) != 4:
        return [], ["polygon is degenerate"]

    # Ear clipping expects CCW input.
    if area < 0:
        p = list(reversed(p))

    # Detect self-intersection.  This is intentionally conservative; normal
    # checkpoint quads do not pay a large cost because they have only 4 points.
    def orient(a, b, c):
        return cross_2d(a, b, c)

    def on_segment(a, b, p):
        return (
            min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
        )

    def segments_intersect(a, b, c, d):
        o1, o2 = orient(a, b, c), orient(a, b, d)
        o3, o4 = orient(c, d, a), orient(c, d, b)
        if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
            (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
        ):
            return True
        return (
            (abs(o1) <= eps and on_segment(a, b, c))
            or (abs(o2) <= eps and on_segment(a, b, d))
            or (abs(o3) <= eps and on_segment(c, d, a))
            or (abs(o4) <= eps and on_segment(c, d, b))
        )

    n = len(p)
    self_intersects = False
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue
            c, d = p[j], p[(j + 1) % n]
            if segments_intersect(a, b, c, d):
                self_intersects = True
                break
        if self_intersects:
            break
    if self_intersects:
        # A bow-tie checkpoint quad has exactly two bounded faces after its
        # opposite edges are split at their intersection.  Handle that common
        # KMP case without requiring a geometry library.  Never substitute a
        # convex hull: it would add area outside the actual checkpoint window.
        if len(p) == 4:
            for i in (0, 1):
                j = (i + 2) % 4
                a, b = p[i], p[(i + 1) % 4]
                c, d = p[j], p[(j + 1) % 4]
                r, s = b - a, d - c
                denominator = float(r[0] * s[1] - r[1] * s[0])
                if abs(denominator) <= 1e-15:
                    continue
                ca = c - a
                t = float(ca[0] * s[1] - ca[1] * s[0]) / denominator
                u = float(ca[0] * r[1] - ca[1] * r[0]) / denominator
                if not (1e-10 < t < 1.0 - 1e-10 and 1e-10 < u < 1.0 - 1e-10):
                    continue
                intersection = a + t * r
                faces = [
                    np.asarray([a, d, intersection], dtype=np.float64),
                    np.asarray([b, c, intersection], dtype=np.float64),
                ]
                if all(abs(signed_area_2d(face)) > 1e-12 for face in faces):
                    return faces, ["self-intersecting quadrilateral repaired by intersection split"]
        return [], ["self-intersecting polygon requires polygon repair"]

    if abs(area) <= eps:
        return [], ["polygon is degenerate"]

    if polygon_is_convex(p, eps):
        return [np.asarray([p[0], p[i], p[i + 1]], dtype=np.float64) for i in range(1, len(p) - 1)], warnings

    # Ear clipping for concave simple polygons.
    remaining = list(range(len(p)))
    triangles: List[np.ndarray] = []
    guard = 0
    while len(remaining) > 3 and guard < len(p) * len(p) * 4:
        guard += 1
        ear_found = False
        for pos, current in enumerate(remaining):
            prev = remaining[pos - 1]
            nxt = remaining[(pos + 1) % len(remaining)]
            a, b, c = p[prev], p[current], p[nxt]
            if cross_2d(a, b, c) <= eps:
                continue
            # No other remaining vertex may lie inside the candidate ear.
            contains = False
            for other in remaining:
                if other in (prev, current, nxt):
                    continue
                if _point_in_triangle_2d(p[other], a, b, c, eps):
                    contains = True
                    break
            if contains:
                continue
            triangles.append(np.asarray([a, b, c], dtype=np.float64))
            remaining.pop(pos)
            ear_found = True
            break
        if not ear_found:
            break
    if len(remaining) == 3:
        a, b, c = [p[i] for i in remaining]
        if abs(cross_2d(a, b, c)) > eps:
            tri = np.asarray([a, b, c], dtype=np.float64)
            if signed_area_2d(tri) < 0:
                tri = tri[[0, 2, 1]]
            triangles.append(tri)
    elif len(remaining) > 3:
        # Do not fill a concave polygon with its convex hull: that can add
        # collision area outside the checkpoint corridor.
        warnings.append("ear clipping failed; no polygon cells returned")
        return [], warnings
    return triangles, warnings


def polygon_cells_2d(
    points: Sequence[Sequence[float]], eps: float = 1e-8
) -> Tuple[List[np.ndarray], List[str]]:
    """Return convex cells covering a checkpoint slice without over-inclusion.

    Shapely's polygonizer is used for self-intersecting quads: it preserves the
    enclosed faces of a bow-tie instead of replacing them with a convex hull.
    Constrained Delaunay triangulation then handles concave valid polygons.
    The pure-Python path remains useful for ordinary simple polygons when
    Shapely is not installed.
    """
    p = remove_close_points_2d(points, eps)
    if len(p) < 3:
        return [], ["polygon has fewer than three distinct vertices"]
    warnings: List[str] = []
    if geometry_backend.shapely is not None:
        try:
            cells, repair_warnings = geometry_backend.polygon_cells_shapely(p, eps)
            if cells or not any("self-intersecting" in warning for warning in repair_warnings):
                return cells, repair_warnings
            # A failed bounded-face repair may still be handled by the
            # dependency-free intersection split for a quad.
            warnings.extend(repair_warnings)
        except Exception as exc:
            warnings.append(f"Shapely polygon repair failed ({type(exc).__name__}: {exc}); using fallback")

    # Fallback for simple polygons.  Ear clipping decomposes a concave simple
    # polygon into convex cells, which is valid for the subsequent convex-prism
    # clipper.  A self-intersecting window is different: silently returning no
    # cells would lose geometry, so reject unsupported repairs explicitly.
    cells, fallback_warnings = triangulate_polygon_2d(p, eps)
    warnings.extend(fallback_warnings)
    if not cells and any("self-intersecting" in warning for warning in fallback_warnings):
        message = (
            "unsupported self-intersecting checkpoint polygon rejected; "
            "bounded-face repair failed and buffer(0) repair is disabled"
        )
        warning_module.warn(message, RuntimeWarning, stacklevel=2)
        raise ValueError(message)
    return cells, warnings


def edge_midline(graph: CheckpointGraph, edge) -> Tuple[np.ndarray, np.ndarray]:
    a = graph.checkpoints[edge.from_cp].center
    b = graph.checkpoints[edge.to_cp].center
    return a, b


def edge_length_m(graph: CheckpointGraph, edge) -> float:
    a, b = edge_midline(graph, edge)
    return float(np.linalg.norm(b - a))


def point_on_midline(graph: CheckpointGraph, edge, t: float) -> np.ndarray:
    a, b = edge_midline(graph, edge)
    return a + (b - a) * float(t)


def cut_line(graph: CheckpointGraph, edge, t: float) -> Tuple[np.ndarray, np.ndarray]:
    a = graph.checkpoints[edge.from_cp]
    b = graph.checkpoints[edge.to_cp]
    t = float(t)
    left = a.left + (b.left - a.left) * t
    right = a.right + (b.right - a.right) * t
    return left, right


def slice_polygon(graph: CheckpointGraph, slice_: Slice) -> List[np.ndarray]:
    """Return the XZ polygon for a slice, in a consistent orientation."""
    left0, right0 = cut_line(graph, slice_.edge, slice_.t_start)
    left1, right1 = cut_line(graph, slice_.edge, slice_.t_end)
    polygon = [left0, right0, right1, left1]
    polygon = remove_close_points_2d(polygon)
    if signed_area_2d(polygon) < 0:
        polygon.reverse()
    return polygon


def polygon_bbox_2d(points: Sequence[Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
    p = np.asarray(points, dtype=np.float64)
    return p.min(axis=0), p.max(axis=0)


def slice_bbox(graph: CheckpointGraph, slice_: Slice) -> Tuple[np.ndarray, np.ndarray]:
    return polygon_bbox_2d(slice_polygon(graph, slice_))


def closest_point_on_segment_2d(point: Sequence[float], a: Sequence[float], b: Sequence[float]):
    """Return (distance, parameter, closest_point) for a 2D segment."""
    p = np.asarray(point, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = b - a
    denom = float(np.dot(d, d))
    if denom <= EPS:
        closest = a.copy()
        t = 0.0
    else:
        t = float(np.clip(np.dot(p - a, d) / denom, 0.0, 1.0))
        closest = a + t * d
    return float(np.linalg.norm(p - closest)), t, closest


def triangle_areas_3d(triangles: np.ndarray) -> np.ndarray:
    """Areas of an (N,3,3) array of triangles."""
    t = np.asarray(triangles, dtype=np.float64)
    if t.size == 0:
        return np.zeros(0, dtype=np.float64)
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


def triangulate_convex_polygon_3d(polygon: Sequence[Sequence[float]]) -> List[np.ndarray]:
    """Fan-triangulate a convex 3D polygon and omit degenerate faces."""
    p = [np.asarray(v, dtype=np.float64) for v in polygon]
    if len(p) < 3:
        return []
    triangles = []
    for i in range(1, len(p) - 1):
        tri = np.asarray([p[0], p[i], p[i + 1]], dtype=np.float64)
        if float(triangle_areas_3d(tri[None, ...])[0]) > EPS:
            triangles.append(tri)
    return triangles
