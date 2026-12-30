"""Triangle clipping against vertical checkpoint-corridor prisms."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import PipelineConfig
from .geometry import (
    polygon_bbox_2d,
    polygon_cells_2d,
    signed_area_2d,
    slice_polygon,
    triangulate_convex_polygon_3d,
    triangle_areas_3d,
)
from .assembly import ClippingResult
from .models import ClippedTriangle, CheckpointGraph, Slice, TriangleMesh


def _cross_xz(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
    return float((b[0] - a[0]) * (p[2] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


def _clip_halfplane(
    polygon: Sequence[np.ndarray], a: np.ndarray, b: np.ndarray, eps: float
) -> List[np.ndarray]:
    """Clip a 3D polygon against the left side of an XZ directed edge.

    The edge is extruded infinitely along Y, so this operation works for both
    road-like and vertical/wall triangles.  Intersection points are interpolated
    in 3D, preserving the original triangle's height.
    """
    if len(polygon) == 0:
        return []
    # Cross products have units of length².  Convert them to signed
    # perpendicular distances so ``eps`` remains a distance in metres for
    # both short and long clipping-window edges.
    edge = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    edge_length = float(np.linalg.norm(edge))
    if edge_length <= 1e-15:
        return list(polygon)
    result: List[np.ndarray] = []
    count = len(polygon)
    for i, p in enumerate(polygon):
        q = polygon[(i + 1) % count]
        dp = _cross_xz(a, b, p) / edge_length
        dq = _cross_xz(a, b, q) / edge_length
        p_inside = dp >= -eps
        q_inside = dq >= -eps
        if p_inside:
            result.append(p)
        if p_inside != q_inside:
            denom = dp - dq
            if abs(denom) > 1e-15:
                t = float(np.clip(dp / denom, 0.0, 1.0))
                result.append(p + (q - p) * t)
    # Remove consecutive duplicates introduced at clip-plane corners, but do
    # not use the (possibly larger) clipping tolerance to erase a short edge's
    # legitimate vertices.  The dedup tolerance is bounded by edge scale.
    dedup_eps = min(max(float(eps), 0.0), max(edge_length * 1e-6, 1e-12))
    cleaned: List[np.ndarray] = []
    for p in result:
        if not cleaned or np.linalg.norm(p - cleaned[-1]) > dedup_eps:
            cleaned.append(p)
    if len(cleaned) > 1 and np.linalg.norm(cleaned[0] - cleaned[-1]) <= dedup_eps:
        cleaned.pop()
    return cleaned


def clip_triangle_to_prism(
    triangle: np.ndarray, base_polygon: np.ndarray, eps: float = 1e-7
) -> List[np.ndarray]:
    """Clip one 3D triangle to a convex vertical prism.

    ``base_polygon`` is an CCW XZ polygon.  The returned list contains zero or
    one convex 3D polygon (the caller fan-triangulates it for sampling).
    """
    base = np.asarray(base_polygon, dtype=np.float64)
    if len(base) < 3:
        return []
    if signed_area_2d(base) < 0:
        base = base[::-1]
    polygon = [np.asarray(v, dtype=np.float64) for v in triangle]
    for i in range(len(base)):
        polygon = _clip_halfplane(polygon, base[i], base[(i + 1) % len(base)], eps)
        if len(polygon) < 3:
            return []
    return [polygon] if len(polygon) >= 3 else []


def clip_triangle_to_polygon(
    triangle: np.ndarray,
    base_polygon: np.ndarray,
    eps: float = 1e-7,
) -> List[np.ndarray]:
    """Clip a 3D triangle to a possibly concave XZ clipping window.

    Sutherland–Hodgman itself requires convex clipping windows.  This wrapper
    first decomposes the window into non-overlapping convex cells (using the
    same polygon repair/triangulation path as the pipeline), then clips against
    each cell.  Returned pieces are triangles suitable for area sampling.
    """
    cells, _ = polygon_cells_2d(base_polygon, eps)
    pieces: List[np.ndarray] = []
    for cell in cells:
        oriented = cell[::-1] if signed_area_2d(cell) < 0 else cell
        for clipped in clip_triangle_to_prism(triangle, oriented, eps):
            pieces.extend(triangulate_convex_polygon_3d(clipped))
    return pieces


class TriangleSpatialIndex:
    """A small XZ bounding-box grid for candidate triangle lookup."""

    def __init__(self, mesh: TriangleMesh, cell_size_m: float, max_span_cells: int):
        self.mesh = mesh
        self.cell_size = float(cell_size_m)
        self.max_span_cells = int(max_span_cells)
        self.grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        self.large: set[int] = set()
        if len(mesh) == 0:
            self.bbox_min = np.zeros((0, 2))
            self.bbox_max = np.zeros((0, 2))
            return
        xz = mesh.vertices[:, :, [0, 2]]
        self.bbox_min = xz.min(axis=1)
        self.bbox_max = xz.max(axis=1)
        for i in range(len(mesh)):
            lo, hi = self.bbox_min[i], self.bbox_max[i]
            lo_cell = np.floor(lo / self.cell_size).astype(int)
            hi_cell = np.floor(hi / self.cell_size).astype(int)
            span = hi_cell - lo_cell + 1
            if int(np.prod(span)) > 256 or max(span) > self.max_span_cells:
                self.large.add(i)
                continue
            for ix in range(int(lo_cell[0]), int(hi_cell[0]) + 1):
                for iz in range(int(lo_cell[1]), int(hi_cell[1]) + 1):
                    self.grid[(ix, iz)].append(i)

    def _cell_bbox(self, cell: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(cell, dtype=np.float64) * self.cell_size,
            (np.asarray(cell, dtype=np.float64) + 1.0) * self.cell_size,
        )

    def query(self, lo: np.ndarray, hi: np.ndarray, eps: float = 1e-7) -> List[int]:
        if len(self.mesh) == 0:
            return []
        lo_cell = np.floor((lo - eps) / self.cell_size).astype(int)
        hi_cell = np.floor((hi + eps) / self.cell_size).astype(int)
        span = hi_cell - lo_cell + 1
        candidates: set[int] = set(self.large)
        if int(np.prod(span)) <= 4096 and max(span) <= 256:
            for ix in range(int(lo_cell[0]), int(hi_cell[0]) + 1):
                for iz in range(int(lo_cell[1]), int(hi_cell[1]) + 1):
                    candidates.update(self.grid.get((ix, iz), ()))
        else:
            # Avoid iterating a huge empty coordinate range for unusually wide
            # checkpoints; inspect occupied cells instead.
            for cell, indices in self.grid.items():
                cell_lo, cell_hi = self._cell_bbox(cell)
                if np.all(cell_hi >= lo - eps) and np.all(cell_lo <= hi + eps):
                    candidates.update(indices)
        result = []
        for i in candidates:
            if np.all(self.bbox_max[i] >= lo - eps) and np.all(self.bbox_min[i] <= hi + eps):
                result.append(i)
        return sorted(result)


class SliceClipper:
    """Clip and cache triangle pieces for each geometric quad slice."""

    def __init__(self, mesh: TriangleMesh, graph: CheckpointGraph, config: PipelineConfig):
        self.mesh = mesh
        self.graph = graph
        self.config = config
        self.index = TriangleSpatialIndex(
            mesh, config.index_cell_size_m, config.max_grid_span_cells
        )
        self.cache: Dict[tuple, ClippingResult] = {}
        self.warnings: List[str] = []
        self.stats = {
            "slices_clipped": 0,
            "cache_hits": 0,
            "candidate_triangles": 0,
            "clipped_triangles": 0,
        }

    @staticmethod
    def _piece_key(piece: np.ndarray, source_index: int) -> tuple:
        # Sorting vertices makes the key independent of fan/edge orientation.
        vertices = tuple(sorted(tuple(round(float(x), 6) for x in v) for v in piece))
        return (int(source_index), vertices)

    def get_result(self, slice_: Slice) -> ClippingResult:
        """Return pieces, cells, and warnings for one slice, with caching."""
        key = slice_.key
        if key in self.cache:
            self.stats["cache_hits"] += 1
            return self.cache[key]
        self.stats["slices_clipped"] += 1
        polygon = slice_polygon(self.graph, slice_)

        # Compute cells for the structured result even when the polygon is
        # degenerate for clipping.  The writer historically serialized these
        # cells independently, so retaining them preserves saved output.
        cells, warnings = polygon_cells_2d(polygon, self.config.clip_epsilon_m)
        # ``clip_epsilon_m`` is a distance; convert it to an area-scale
        # threshold before comparing it with signed area (m²).
        area_epsilon_m2 = self.config.clip_epsilon_m ** 2
        degenerate = len(polygon) < 3 or abs(signed_area_2d(polygon)) <= area_epsilon_m2
        if not degenerate:
            self.warnings.extend(f"slice {key}: {warning}" for warning in warnings)
        if degenerate:
            result = ClippingResult(pieces=[], cells=cells, warnings=warnings)
            self.cache[key] = result
            return result
        if not cells:
            result = ClippingResult(pieces=[], cells=cells, warnings=warnings)
            self.cache[key] = result
            return result

        lo, hi = polygon_bbox_2d(polygon)
        candidates = self.index.query(lo, hi, self.config.clip_epsilon_m)
        self.stats["candidate_triangles"] += len(candidates)
        pieces: List[ClippedTriangle] = []
        seen = set()
        for triangle_index in candidates:
            triangle = self.mesh.vertices[triangle_index]
            source_index = int(self.mesh.source_indices[triangle_index])
            collision_type = int(self.mesh.collision_types[triangle_index])
            for cell in cells:
                if signed_area_2d(cell) < 0:
                    cell = cell[::-1]
                for clipped in clip_triangle_to_prism(
                    triangle, cell, self.config.clip_epsilon_m
                ):
                    for piece in triangulate_convex_polygon_3d(clipped):
                        area = float(triangle_areas_3d(piece[None, ...])[0])
                        if area <= self.config.min_triangle_area_m2:
                            continue
                        piece_key = self._piece_key(piece, source_index)
                        if piece_key in seen:
                            continue
                        seen.add(piece_key)
                        pieces.append(
                            ClippedTriangle(
                                vertices=np.asarray(piece, dtype=np.float64),
                                collision_type=collision_type,
                                source_index=source_index,
                            )
                        )
        self.stats["clipped_triangles"] += len(pieces)
        result = ClippingResult(pieces=pieces, cells=cells, warnings=warnings)
        self.cache[key] = result
        return result
