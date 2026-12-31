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

records = {Path(json.loads(l)['source']).stem: json.loads(l)
           for l in open('/home/user/inputs/out_26.jsonl') if l.strip()}
kcl_dir = Path('/home/user/inputs/kcl_output_26')
config = PipelineConfig()
pipe = TrackPipeline(config)
orig = SliceClipper.get_result
for track in sys.argv[1:]:
    SliceClipper.get_result = orig
    t0 = time.perf_counter(); r0 = pipe.compute_track(track, kcl_dir / f'{track}__course.npz', records[track]); t0dt = time.perf_counter()-t0
    SliceClipper.get_result = get_result_fast
    t1 = time.perf_counter(); r1 = pipe.compute_track(track, kcl_dir / f'{track}__course.npz', records[track]); t1dt = time.perf_counter()-t1
    diffs = []
    for a, b in zip(r0.point_clouds, r1.point_clouds):
        if a.positions.shape != b.positions.shape:
            diffs.append(('shape', a.positions.shape, b.positions.shape))
        elif not np.allclose(a.positions, b.positions, atol=1e-6):
            diffs.append(('values', float(np.max(np.abs(a.positions - b.positions)))))
    print(f'{track:22s} original={t0dt:6.2f}s fast={t1dt:6.2f}s speedup={t0dt/t1dt:5.2f}x '
          f'segments={len(r0.segments)}/{len(r1.segments)} '
          f'p0={sum(len(c) for c in r0.point_clouds)} p1={sum(len(c) for c in r1.point_clouds)} diffs={len(diffs)} {diffs[:3]}', flush=True)
    del r0, r1
