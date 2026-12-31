"""Triangle clipping against vertical checkpoint-corridor prisms."""

from __future__ import annotations

import math
import os
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:  # Optional acceleration; scalar-float fallback needs only NumPy.
    from numba import njit
except Exception:  # pragma: no cover
    njit = None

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


# ---------------------------------------------------------------------------
# Optimized slice clipping.
#
# ``get_result_legacy`` is the original implementation, preserved verbatim as
# the reference for equivalence checks.  The optimized path precomputes the
# oriented convex cell edges once per slice (the legacy code recomputes their
# signed area for every candidate triangle and again inside
# ``clip_triangle_to_prism``), then executes Sutherland–Hodgman clipping with
# scalar float arithmetic in a Numba kernel (or a scalar-float Python loop when
# Numba is unavailable).  Deduplication still uses the original ``_piece_key``
# so piece ordering and set are identical to the legacy path.
#
# Set TRACK_PIPELINE_CLIP=legacy|scalar|numba|auto to select the implementation.
# ---------------------------------------------------------------------------

CLIP_IMPLEMENTATIONS = ("auto", "numba", "scalar", "legacy")
_CLIP_EPS_AREA = 1e-9
_MAX_CLIP_POLY_VERTICES = 24


def _clip_implementation(explicit: str | None = None) -> str:
    # Match the FPS selector: explicit ``auto`` and an omitted argument both
    # honour the environment, while an explicit kernel name wins.
    value = explicit
    if value is None or value == "auto":
        value = os.environ.get("TRACK_PIPELINE_CLIP", "auto")
    if value not in CLIP_IMPLEMENTATIONS:
        raise ValueError(
            f"unknown clipping implementation {value!r}; expected one of {CLIP_IMPLEMENTATIONS}"
        )
    return value


def _prepare_clip_cells(cells: Sequence[np.ndarray]):
    """Orient cells once and precompute their XZ half-plane coefficients."""
    ax: List[float] = []
    az: List[float] = []
    ex: List[float] = []
    ez: List[float] = []
    elen: List[float] = []
    starts: List[int] = []
    counts: List[int] = []
    for cell in cells:
        pts = [(float(v[0]), float(v[1])) for v in (cell[::-1] if signed_area_2d(cell) < 0 else cell)]
        starts.append(len(ax))
        counts.append(len(pts))
        for i in range(len(pts)):
            a = pts[i]
            b = pts[(i + 1) % len(pts)]
            dx = b[0] - a[0]
            dz = b[1] - a[1]
            # Legacy clip_triangle_to_prism computes np.linalg.norm(edge)
            # (BLAS dot under sqrt) for each triangle x cell.  Precompute that
            # exact value once per cell edge so all downstream arithmetic is
            # bit-for-bit identical to the legacy path.
            length = float(np.linalg.norm(np.asarray([dx, dz], dtype=np.float64)))
            ax.append(a[0])
            az.append(a[1])
            ex.append(dx)
            ez.append(dz)
            elen.append(length)
    return (
        np.asarray(ax, dtype=np.float64),
        np.asarray(az, dtype=np.float64),
        np.asarray(ex, dtype=np.float64),
        np.asarray(ez, dtype=np.float64),
        np.asarray(elen, dtype=np.float64),
        np.asarray(starts, dtype=np.int64),
        np.asarray(counts, dtype=np.int64),
    )


def _triangle_area_scalar(p0, p1, p2) -> float:
    ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    cx = uy * vz - uz * vy
    cy = uz * vx - ux * vz
    cz = ux * vy - uy * vx
    return 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)


def _clip_halfplane_scalar(poly, eax, eaz, eex, eez, edge_len, eps):
    # Division by edge_len (not multiplication by its reciprocal) reproduces
    # the legacy signed-distance arithmetic bit for bit.
    result = []
    count = len(poly)
    for i in range(count):
        p = poly[i]
        q = poly[(i + 1) % count]
        dp = (eex * (p[2] - eaz) - eez * (p[0] - eax)) / edge_len
        dq = (eex * (q[2] - eaz) - eez * (q[0] - eax)) / edge_len
        p_inside = dp >= -eps
        q_inside = dq >= -eps
        if p_inside:
            result.append(p)
        if p_inside != q_inside:
            denom = dp - dq
            if abs(denom) > 1e-15:
                t = float(np.clip(dp / denom, 0.0, 1.0))
                result.append((p[0] + (q[0] - p[0]) * t,
                               p[1] + (q[1] - p[1]) * t,
                               p[2] + (q[2] - p[2]) * t))
    dedup_eps = min(max(eps, 0.0), max(edge_len * 1e-6, 1e-12))
    # math.dist uses hypot (last-bit differences vs np.linalg.norm); use the
    # same sqrt(dx^2+dy^2+dz^2) as the legacy _clip_halfplane.
    def _dist(p, q):
        dx, dy, dz = p[0] - q[0], p[1] - q[1], p[2] - q[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    cleaned = []
    for p in result:
        if not cleaned or _dist(p, cleaned[-1]) > dedup_eps:
            cleaned.append(p)
    if len(cleaned) > 1 and _dist(cleaned[0], cleaned[-1]) <= dedup_eps:
        cleaned.pop()
    return cleaned


def _clip_slice_scalar(
    tri_verts, source_indices, collision_types,
    ax, az, ex, ez, elen, cell_start, cell_count, eps, min_area,
):
    """Scalar-float clipping fallback (no Numba required), legacy-equivalent."""
    pieces = []
    srcs = []
    cols = []
    for ci in range(len(tri_verts)):
        tri = [tuple(float(v) for v in vertex) for vertex in tri_verts[ci]]
        src = int(source_indices[ci])
        col = int(collision_types[ci])
        for m in range(len(cell_start)):
            s = int(cell_start[m])
            e = s + int(cell_count[m])
            poly = tri
            for ei in range(s, e):
                if elen[ei] <= 1e-15:
                    continue
                poly = _clip_halfplane_scalar(
                    poly, ax[ei], az[ei], ex[ei], ez[ei], elen[ei], eps,
                )
                if len(poly) < 3:
                    break
            if len(poly) < 3:
                continue
            for k in range(1, len(poly) - 1):
                piece = (poly[0], poly[k], poly[k + 1])
                area = _triangle_area_scalar(*piece)
                if area > _CLIP_EPS_AREA and area > min_area:
                    pieces.append(piece)
                    srcs.append(src)
                    cols.append(col)
    return pieces, srcs, cols


if njit is not None:

    @njit(cache=True)
    def _clip_slice_kernel(
        tri_verts, source_indices, collision_types,
        ax, az, ex, ez, elen,
        cell_start, cell_count, eps, min_area,
    ):
        nc = tri_verts.shape[0]
        nm = cell_start.shape[0]
        pieces = np.empty((nc * nm * 12, 3, 3), dtype=np.float64)
        p_src = np.empty(nc * nm * 12, dtype=np.int64)
        p_col = np.empty(nc * nm * 12, dtype=np.uint8)
        np_out = 0
        poly = np.empty((_MAX_CLIP_POLY_VERTICES, 3), dtype=np.float64)
        out = np.empty((_MAX_CLIP_POLY_VERTICES, 3), dtype=np.float64)
        for ci in range(nc):
            for m in range(nm):
                for v in range(3):
                    poly[v, 0] = tri_verts[ci, v, 0]
                    poly[v, 1] = tri_verts[ci, v, 1]
                    poly[v, 2] = tri_verts[ci, v, 2]
                n_poly = 3
                start = cell_start[m]
                n_edges = cell_count[m]
                alive = True
                for ei in range(start, start + n_edges):
                    el = elen[ei]
                    if el <= 1e-15:
                        continue
                    eax = ax[ei]
                    eaz = az[ei]
                    eex = ex[ei]
                    eez = ez[ei]
                    # min(max(eps, 0), max(el*1e-6, 1e-12)), matching legacy.
                    dedup_eps = el * 1e-6
                    if dedup_eps < 1e-12:
                        dedup_eps = 1e-12
                    if eps < dedup_eps:
                        dedup_eps = eps
                    if dedup_eps < 0.0:
                        dedup_eps = 0.0
                    n_out = 0
                    for k in range(n_poly):
                        p0 = poly[k, 0]; p1 = poly[k, 1]; p2 = poly[k, 2]
                        kq = k + 1
                        if kq == n_poly:
                            kq = 0
                        q0 = poly[kq, 0]; q1 = poly[kq, 1]; q2 = poly[kq, 2]
                        dp = (eex * (p2 - eaz) - eez * (p0 - eax)) / el
                        dq = (eex * (q2 - eaz) - eez * (q0 - eax)) / el
                        pin = dp >= -eps
                        qin = dq >= -eps
                        if pin:
                            out[n_out, 0] = p0; out[n_out, 1] = p1; out[n_out, 2] = p2
                            n_out += 1
                        if pin != qin:
                            denom = dp - dq
                            if abs(denom) > 1e-15:
                                t = dp / denom
                                if t < 0.0:
                                    t = 0.0
                                elif t > 1.0:
                                    t = 1.0
                                out[n_out, 0] = p0 + (q0 - p0) * t
                                out[n_out, 1] = p1 + (q1 - p1) * t
                                out[n_out, 2] = p2 + (q2 - p2) * t
                                n_out += 1
                    n_clean = 0
                    for k in range(n_out):
                        if n_clean == 0:
                            out[0, 0] = out[k, 0]; out[0, 1] = out[k, 1]; out[0, 2] = out[k, 2]
                            n_clean = 1
                        else:
                            dx = out[k, 0] - out[n_clean - 1, 0]
                            dy = out[k, 1] - out[n_clean - 1, 1]
                            dz = out[k, 2] - out[n_clean - 1, 2]
                            if math.sqrt(dx * dx + dy * dy + dz * dz) > dedup_eps:
                                out[n_clean, 0] = out[k, 0]
                                out[n_clean, 1] = out[k, 1]
                                out[n_clean, 2] = out[k, 2]
                                n_clean += 1
                    if n_clean > 1:
                        dx = out[0, 0] - out[n_clean - 1, 0]
                        dy = out[0, 1] - out[n_clean - 1, 1]
                        dz = out[0, 2] - out[n_clean - 1, 2]
                        if math.sqrt(dx * dx + dy * dy + dz * dz) <= dedup_eps:
                            n_clean -= 1
                    n_poly = n_clean
                    if n_poly < 3:
                        alive = False
                        break
                    for k in range(n_poly):
                        poly[k, 0] = out[k, 0]
                        poly[k, 1] = out[k, 1]
                        poly[k, 2] = out[k, 2]
                if not alive:
                    continue
                for k in range(1, n_poly - 1):
                    p0x = poly[0, 0]; p0y = poly[0, 1]; p0z = poly[0, 2]
                    p1x = poly[k, 0]; p1y = poly[k, 1]; p1z = poly[k, 2]
                    p2x = poly[k + 1, 0]; p2y = poly[k + 1, 1]; p2z = poly[k + 1, 2]
                    ux = p1x - p0x; uy = p1y - p0y; uz = p1z - p0z
                    vx = p2x - p0x; vy = p2y - p0y; vz = p2z - p0z
                    cx = uy * vz - uz * vy
                    cy = uz * vx - ux * vz
                    cz = ux * vy - uy * vx
                    area = 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)
                    if area > _CLIP_EPS_AREA and area > min_area:
                        pieces[np_out, 0, 0] = p0x; pieces[np_out, 0, 1] = p0y; pieces[np_out, 0, 2] = p0z
                        pieces[np_out, 1, 0] = p1x; pieces[np_out, 1, 1] = p1y; pieces[np_out, 1, 2] = p1z
                        pieces[np_out, 2, 0] = p2x; pieces[np_out, 2, 1] = p2y; pieces[np_out, 2, 2] = p2z
                        p_src[np_out] = source_indices[ci]
                        p_col[np_out] = collision_types[ci]
                        np_out += 1
        return pieces[:np_out], p_src[:np_out], p_col[:np_out]

else:  # pragma: no cover
    _clip_slice_kernel = None


def _build_clipped_pieces(self: "SliceClipper", piece_arrays, srcs, cols) -> List[ClippedTriangle]:
    pieces: List[ClippedTriangle] = []
    seen = set()
    for i in range(len(piece_arrays)):
        piece = np.asarray(piece_arrays[i], dtype=np.float64)
        source_index = int(srcs[i])
        key = self._piece_key(piece, source_index)
        if key in seen:
            continue
        seen.add(key)
        pieces.append(ClippedTriangle(
            vertices=np.ascontiguousarray(piece, dtype=np.float64),
            collision_type=int(cols[i]),
            source_index=source_index,
        ))
    return pieces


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

    def get_result_legacy(self, slice_: Slice) -> ClippingResult:
        """Original reference implementation (kept for equivalence checks)."""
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

    def get_result(
        self, slice_: Slice, implementation: str | None = None
    ) -> ClippingResult:
        """Return pieces, cells, and warnings for one slice, with caching.

        ``implementation`` selects ``"numba"`` (default), ``"scalar"`` (pure
        Python floats), ``"legacy"`` (reference), or ``"auto"`` (honours the
        ``TRACK_PIPELINE_CLIP`` environment variable).  All implementations
        produce the same deduplicated pieces and warnings.
        """
        impl = _clip_implementation(implementation)
        if impl == "auto":
            impl = "numba" if _clip_slice_kernel is not None else "scalar"
        if impl == "legacy":
            return self.get_result_legacy(slice_)
        key = slice_.key
        if key in self.cache:
            self.stats["cache_hits"] += 1
            return self.cache[key]
        self.stats["slices_clipped"] += 1
        polygon = slice_polygon(self.graph, slice_)
        eps = self.config.clip_epsilon_m
        cells, warnings = polygon_cells_2d(polygon, eps)
        area_epsilon_m2 = eps ** 2
        degenerate = len(polygon) < 3 or abs(signed_area_2d(polygon)) <= area_epsilon_m2
        if degenerate or not cells:
            if not degenerate:
                self.warnings.extend(f"slice {key}: {warning}" for warning in warnings)
            result = ClippingResult(pieces=[], cells=cells, warnings=warnings)
            self.cache[key] = result
            return result
        self.warnings.extend(f"slice {key}: {warning}" for warning in warnings)
        cell_arrays = _prepare_clip_cells(cells)
        lo, hi = polygon_bbox_2d(polygon)
        candidates = self.index.query(lo, hi, eps)
        self.stats["candidate_triangles"] += len(candidates)
        if not candidates:
            result = ClippingResult(pieces=[], cells=cells, warnings=warnings)
            self.cache[key] = result
            return result
        verts = np.ascontiguousarray(self.mesh.vertices[candidates], dtype=np.float64)
        src = np.ascontiguousarray(self.mesh.source_indices[candidates], dtype=np.int64)
        col = np.ascontiguousarray(self.mesh.collision_types[candidates], dtype=np.uint8)
        args = (verts, src, col, *cell_arrays, eps, self.config.min_triangle_area_m2)
        if impl == "numba":
            if _clip_slice_kernel is None:  # pragma: no cover
                raise RuntimeError("Numba is not available for the 'numba' clipping path")
            piece_verts, piece_src, piece_col = _clip_slice_kernel(*args)
        else:
            piece_verts, piece_src, piece_col = _clip_slice_scalar(*args)
        pieces = _build_clipped_pieces(self, piece_verts, piece_src, piece_col)
        self.stats["clipped_triangles"] += len(pieces)
        result = ClippingResult(pieces=pieces, cells=cells, warnings=warnings)
        self.cache[key] = result
        return result
