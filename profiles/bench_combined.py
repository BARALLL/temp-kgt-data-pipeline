"""Prototype fast clipping using scalar float math + precomputed cell edges."""
import sys, time, math, json
from pathlib import Path
sys.path.insert(0, '/home/user/code')
from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline
from track_pipeline.clipping import SliceClipper, TriangleSpatialIndex, clip_triangle_to_prism
from track_pipeline.geometry import (polygon_cells_2d, signed_area_2d, slice_polygon,
                                     polygon_bbox_2d, triangulate_convex_polygon_3d, triangle_areas_3d)
from track_pipeline.assembly import ClippingResult
from track_pipeline.models import ClippedTriangle
import numpy as np

EPS_AREA = 1e-9

def _area_tri(p0, p1, p2):
    ax, ay, az = p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]
    bx, by, bz = p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2]
    cx, cy, cz = ay*bz - az*by, az*bx - ax*bz, ax*by - ay*bx
    return 0.5 * math.sqrt(cx*cx + cy*cy + cz*cz)

def _clip_halfplane_fast(poly, ax, az, ex, ez, inv_len, eps):
    if not poly: return []
    result = []
    n = len(poly)
    for i in range(n):
        p = poly[i]; q = poly[(i+1) % n]
        dp = (ex * (p[2] - az) - ez * (p[0] - ax)) * inv_len
        dq = (ex * (q[2] - az) - ez * (q[0] - ax)) * inv_len
        pin = dp >= -eps
        qin = dq >= -eps
        if pin: result.append(p)
        if pin != qin:
            denom = dp - dq
            if abs(denom) > 1e-15:
                t = dp / denom
                if t < 0.0: t = 0.0
                elif t > 1.0: t = 1.0
                result.append((p[0]+(q[0]-p[0])*t, p[1]+(q[1]-p[1])*t, p[2]+(q[2]-p[2])*t))
    dedup_eps = min(max(eps, 0.0), max(1.0/inv_len * 1e-6, 1e-12))
    cleaned = []
    for p in result:
        if not cleaned or math.dist(p, cleaned[-1]) > dedup_eps:
            cleaned.append(p)
    if len(cleaned) > 1 and math.dist(cleaned[0], cleaned[-1]) <= dedup_eps:
        cleaned.pop()
    return cleaned

def _cell_edges(cell, eps):
    pts = [(float(v[0]), float(v[1])) for v in cell]
    s = 0.0
    for i in range(len(pts)):
        x0,z0 = pts[i]; x1,z1 = pts[(i+1)%len(pts)]
        s += x0*z1 - x1*z0
    if s < 0: pts = pts[::-1]
    edges = []
    for i in range(len(pts)):
        a = pts[i]; b = pts[(i+1)%len(pts)]
        ex, ez = b[0]-a[0], b[1]-a[1]
        elen = math.hypot(ex, ez)
        edges.append((a[0], a[1], ex, ez, 1.0/elen if elen > 1e-15 else 0.0, elen))
    return edges

def get_result_fast(self, slice_):
    key = slice_.key
    if key in self.cache:
        self.stats["cache_hits"] += 1
        return self.cache[key]
    self.stats["slices_clipped"] += 1
    polygon = slice_polygon(self.graph, slice_)
    cells, warnings = polygon_cells_2d(polygon, self.config.clip_epsilon_m)
    eps = self.config.clip_epsilon_m
    area_epsilon_m2 = eps ** 2
    degenerate = len(polygon) < 3 or abs(signed_area_2d(polygon)) <= area_epsilon_m2
    if degenerate or not cells:
        if not degenerate: self.warnings.extend(f"slice {key}: {w}" for w in warnings)
        result = ClippingResult(pieces=[], cells=cells, warnings=warnings)
        self.cache[key] = result
        return result
    self.warnings.extend(f"slice {key}: {w}" for w in warnings)
    cell_edges = [(_cell_edges(c, eps), c) for c in cells]
    lo, hi = polygon_bbox_2d(polygon)
    candidates = self.index.query(lo, hi, eps)
    self.stats["candidate_triangles"] += len(candidates)
    verts = self.mesh.vertices
    src_idx = self.mesh.source_indices
    col_ty = self.mesh.collision_types
    min_area = self.config.min_triangle_area_m2
    pieces = []
    seen = set()
    for ti in candidates:
        tri = [(float(v[0]), float(v[1]), float(v[2])) for v in verts[ti]]
        source_index = int(src_idx[ti])
        collision_type = int(col_ty[ti])
        for edges, cell in cell_edges:
            poly = tri
            for ax, az, ex, ez, inv_len, elen in edges:
                if elen <= 1e-15:
                    continue
                poly = _clip_halfplane_fast(poly, ax, az, ex, ez, inv_len, eps)
                if len(poly) < 3:
                    break
            if len(poly) < 3:
                continue
            for i in range(1, len(poly) - 1):
                piece = (poly[0], poly[i], poly[i+1])
                area = _area_tri(*piece)
                if area <= EPS_AREA:
                    continue
                if area <= min_area:
                    continue
                k = (source_index, tuple(sorted((round(v[0],6), round(v[1],6), round(v[2],6)) for v in piece)))
                if k in seen:
                    continue
                seen.add(k)
                pieces.append(ClippedTriangle(vertices=np.asarray(piece, dtype=np.float64),
                                              collision_type=collision_type, source_index=source_index))
    self.stats["clipped_triangles"] += len(pieces)
    result = ClippingResult(pieces=pieces, cells=cells, warnings=warnings)
    self.cache[key] = result
    return result


import numba
@numba.njit(cache=True, fastmath=True)
def _fps_fused_fast(work, k):
    n = work.shape[0]
    selected = np.empty(k, dtype=np.int64)
    min_dist = np.empty(n, dtype=np.float64)
    c0 = c1 = c2 = 0.0
    for i in range(n):
        c0 += work[i, 0]; c1 += work[i, 1]; c2 += work[i, 2]
    c0 /= n; c1 /= n; c2 /= n
    first = 0; best = -1.0
    for i in range(n):
        v0 = work[i,0]-c0; v1 = work[i,1]-c1; v2 = work[i,2]-c2
        dist = v0*v0+v1*v1+v2*v2
        if dist > best:
            best = dist; first = i
    selected[0] = first
    for i in range(n):
        v0 = work[i,0]-work[first,0]; v1 = work[i,1]-work[first,1]; v2 = work[i,2]-work[first,2]
        min_dist[i] = v0*v0+v1*v1+v2*v2
    min_dist[first] = -np.inf
    prev = first; count = 1
    while count < k:
        next_index = -1; best_distance = -np.inf
        p0 = work[prev,0]; p1 = work[prev,1]; p2 = work[prev,2]
        for i in range(n):
            d0 = work[i,0]-p0; d1 = work[i,1]-p1; d2 = work[i,2]-p2
            dist = d0*d0+d1*d1+d2*d2
            md = min_dist[i]
            if dist < md:
                md = dist; min_dist[i] = md
            if md > best_distance:
                best_distance = md; next_index = i
        if next_index < 0 or best_distance < 0.0: break
        selected[count] = next_index
        min_dist[next_index] = -np.inf
        prev = next_index; count += 1
    return selected[:count]

import track_pipeline.sampling as m_sampling
def fps_fast(points, k, metric='xyz'):
    n = len(points)
    if n <= k or k <= 0: return np.arange(n, dtype=np.int64)
    work = np.asarray(points, dtype=np.float64)
    if metric == 'xz': work = work[:, [0,2]]
    return _fps_fused_fast(np.ascontiguousarray(work), int(k))
m_sampling.farthest_point_sample_indices = fps_fast

records = {Path(json.loads(l)['source']).stem: json.loads(l)
           for l in open('/home/user/inputs/out_26.jsonl') if l.strip()}
kcl_dir = Path('/home/user/inputs/kcl_output_26')
config = PipelineConfig()
_orig_fps = __import__('track_pipeline.sampling', fromlist=['farthest_point_sample_indices']).farthest_point_sample_indices
pipe = TrackPipeline(config)
orig = SliceClipper.get_result

orig = SliceClipper.get_result
for track in sys.argv[1:]:
    SliceClipper.get_result = orig
    m_sampling.farthest_point_sample_indices = _orig_fps
    t0 = time.perf_counter(); r0 = pipe.compute_track(track, kcl_dir / f'{track}__course.npz', records[track]); t0dt = time.perf_counter()-t0
    SliceClipper.get_result = get_result_fast
    m_sampling.farthest_point_sample_indices = fps_fast
    t1 = time.perf_counter(); r1 = pipe.compute_track(track, kcl_dir / f'{track}__course.npz', records[track]); t1dt = time.perf_counter()-t1
    maxdiff = max((float(np.max(np.abs(a.positions-b.positions))) if a.positions.shape==b.positions.shape else 999.0)
                  for a,b in zip(r0.point_clouds, r1.point_clouds))
    print(f'{track:22s} original={t0dt:6.2f}s combined={t1dt:6.2f}s speedup={t0dt/t1dt:5.2f}x maxdiff={maxdiff:.2e}', flush=True)
    del r0, r1
