"""Shared 2D primitives and the optional Shapely geometry backend.

The pure-Python triangulation remains in :mod:`track_pipeline.geometry`.
This module owns the optional Shapely import and its polygon repair/triangulation
path so the backend can be tested and replaced independently.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

try:  # Optional robustness layer for concave/self-intersecting KMP quads.
    import shapely
    from shapely.geometry import LineString, Polygon
    from shapely.ops import polygonize, unary_union
except Exception:  # pragma: no cover - pure-Python fallback remains available
    shapely = None
    LineString = Polygon = polygonize = unary_union = None


def signed_area_2d(points: Sequence[Sequence[float]]) -> float:
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 3:
        return 0.0
    q = np.roll(p, -1, axis=0)
    return float(0.5 * np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]))


def cross_2d(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Cross product of AB and AC in the XZ plane."""
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def remove_close_points_2d(points: Sequence[Sequence[float]], eps: float = 1e-8) -> List[np.ndarray]:
    result: List[np.ndarray] = []
    for point in points:
        p = np.asarray(point, dtype=np.float64)
        if not result or np.linalg.norm(p - result[-1]) > eps:
            result.append(p)
    if len(result) > 1 and np.linalg.norm(result[0] - result[-1]) <= eps:
        result.pop()
    return result


def polygon_is_convex(points: Sequence[Sequence[float]], eps: float = 1e-8) -> bool:
    p = remove_close_points_2d(points, eps)
    if len(p) < 3:
        return False
    area = signed_area_2d(p)
    if abs(area) <= eps:
        return False
    orientation = 1.0 if area > 0 else -1.0
    signs = []
    for i in range(len(p)):
        c = orientation * cross_2d(p[i - 1], p[i], p[(i + 1) % len(p)])
        if abs(c) > eps:
            signs.append(c)
    return not signs or all(c >= -eps for c in signs)


def polygon_cells_shapely(
    points: Sequence[Sequence[float]], eps: float = 1e-8
) -> Tuple[List[np.ndarray], List[str]]:
    """Return convex cells using Shapely polygon repair and triangulation.

    The caller checks ``shapely`` availability and handles exceptions by using
    the dependency-free fallback.  No convex hull is substituted for invalid
    geometry.
    """
    p = remove_close_points_2d(points, eps)
    warnings: List[str] = []
    polygon = Polygon(p)
    if polygon.is_valid and polygon_is_convex(p, eps):
        # Keep the winding canonical: some GEOS overlay operations are
        # surprisingly sensitive for nearly degenerate CW quads.
        return [p if signed_area_2d(p) >= 0 else p[::-1]], warnings
    if polygon.is_valid:
        faces = [polygon]
    else:
        lines = [LineString([p[i], p[(i + 1) % len(p)]]) for i in range(len(p))]
        faces = list(polygonize(unary_union(lines)))
        if not faces:
            # buffer(0) can drop bounded lobes or otherwise change the intended
            # geometry.  Reject unsupported repairs instead of silently using it.
            warnings.append(
                "self-intersecting polygon rejected: no bounded faces; buffer(0) repair disabled"
            )
        else:
            warnings.append("self-intersecting polygon repaired by polygonize")
    cells: List[np.ndarray] = []
    for face in faces:
        if face.is_empty or face.area <= eps:
            continue
        if face.geom_type == "MultiPolygon":
            face_parts = list(face.geoms)
        else:
            face_parts = [face]
        for part in face_parts:
            if part.geom_type != "Polygon" or part.is_empty or part.area <= eps:
                continue
            triangles = shapely.constrained_delaunay_triangles(part)
            for triangle in triangles.geoms:
                coords = np.asarray(triangle.exterior.coords, dtype=np.float64)[:-1]
                if len(coords) < 3:
                    continue
                if signed_area_2d(coords) < 0:
                    coords = coords[::-1]
                cells.append(coords)
    if not cells:
        warnings.append("polygon repair produced no usable faces")
    return cells, warnings
