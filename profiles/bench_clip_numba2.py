"""Numba kernel prototype for full slice clipping (legacy-equivalent)."""
import sys, time, math, json
from pathlib import Path
import numpy as np
from numba import njit

EPS_AREA = 1e-9
MAX_POLY = 24

@njit(cache=True)
def _clip_slice_kernel(tri_verts, source_indices, collision_types,
                       ax, az, ex, ez, inv_len, elen,
                       cell_start, cell_count, eps, min_area):
    nc = tri_verts.shape[0]
    nm = cell_start.shape[0]
    max_pieces = nc * nm * 12
    pieces = np.empty((max_pieces, 3, 3), dtype=np.float64)
    p_src = np.empty(max_pieces, dtype=np.int64)
    p_col = np.empty(max_pieces, dtype=np.uint8)
    np_out = 0
    poly = np.empty((MAX_POLY, 3), dtype=np.float64)
    out = np.empty((MAX_POLY, 3), dtype=np.float64)
    for ci in range(nc):
        for m in range(nm):
            # start with source triangle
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
                iev = 1.0 / el  # inv_len precomputed; use passed value for exact match
                iev = inv_len[ei]
                eax = ax[ei]; eaz = az[ei]; eex = ex[ei]; eez = ez[ei]
                dedup_eps = eps
                if el * 1e-6 > dedup_eps:
                    dedup_eps = el * 1e-6
                if dedup_eps < 1e-12:
                    dedup_eps = 1e-12
                if eps > dedup_eps:
                    dedup_eps = eps
                n_out = 0
                for k in range(n_poly):
                    p0 = poly[k, 0]; p1 = poly[k, 1]; p2 = poly[k, 2]
                    kq = k + 1
                    if kq == n_poly:
                        kq = 0
                    q0 = poly[kq, 0]; q1 = poly[kq, 1]; q2 = poly[kq, 2]
                    dp = (eex * (p2 - eaz) - eez * (p0 - eax)) * iev
                    dq = (eex * (q2 - eaz) - eez * (q0 - eax)) * iev
                    pin = dp >= -eps
                    qin = dq >= -eps
                    if pin:
                        out[n_out, 0] = p0; out[n_out, 1] = p1; out[n_out, 2] = p2
                        n_out += 1
                    if pin != qin:
                        denom = dp - dq
                        if abs(denom) > 1e-15:
                            t = dp / denom
                            if t < 0.0: t = 0.0
                            elif t > 1.0: t = 1.0
                            out[n_out, 0] = p0 + (q0 - p0) * t
                            out[n_out, 1] = p1 + (q1 - p1) * t
                            out[n_out, 2] = p2 + (q2 - p2) * t
                            n_out += 1
                # dedup consecutive
                n_clean = 0
                for k in range(n_out):
                    if n_clean == 0:
                        out[n_clean, 0] = out[k, 0]; out[n_clean, 1] = out[k, 1]; out[n_clean, 2] = out[k, 2]
                        n_clean += 1
                    else:
                        dx = out[k,0]-out[n_clean-1,0]; dy = out[k,1]-out[n_clean-1,1]; dz = out[k,2]-out[n_clean-1,2]
                        if math.sqrt(dx*dx+dy*dy+dz*dz) > dedup_eps:
                            out[n_clean, 0] = out[k, 0]; out[n_clean, 1] = out[k, 1]; out[n_clean, 2] = out[k, 2]
                            n_clean += 1
                if n_clean > 1:
                    dx = out[0,0]-out[n_clean-1,0]; dy = out[0,1]-out[n_clean-1,1]; dz = out[0,2]-out[n_clean-1,2]
                    if math.sqrt(dx*dx+dy*dy+dz*dz) <= dedup_eps:
                        n_clean -= 1
                n_poly = n_clean
                if n_poly < 3:
                    alive = False
                    break
                for k in range(n_poly):
                    poly[k, 0] = out[k, 0]; poly[k, 1] = out[k, 1]; poly[k, 2] = out[k, 2]
            if not alive:
                continue
            # fan triangulate
            for k in range(1, n_poly - 1):
                p0x = poly[0,0]; p0y = poly[0,1]; p0z = poly[0,2]
                p1x = poly[k,0]; p1y = poly[k,1]; p1z = poly[k,2]
                p2x = poly[k+1,0]; p2y = poly[k+1,1]; p2z = poly[k+1,2]
                ux = p1x-p0x; uy = p1y-p0y; uz = p1z-p0z
                vx = p2x-p0x; vy = p2y-p0y; vz = p2z-p0z
                cx = uy*vz-uz*vy; cy = uz*vx-ux*vz; cz = ux*vy-uy*vx
                area = 0.5 * math.sqrt(cx*cx+cy*cy+cz*cz)
                if area > EPS_AREA and area > min_area:
                    pieces[np_out, 0, 0] = p0x; pieces[np_out, 0, 1] = p0y; pieces[np_out, 0, 2] = p0z
                    pieces[np_out, 1, 0] = p1x; pieces[np_out, 1, 1] = p1y; pieces[np_out, 1, 2] = p1z
                    pieces[np_out, 2, 0] = p2x; pieces[np_out, 2, 1] = p2y; pieces[np_out, 2, 2] = p2z
                    p_src[np_out] = source_indices[ci]
                    p_col[np_out] = collision_types[ci]
                    np_out += 1
    return pieces[:np_out], p_src[:np_out], p_col[:np_out]

sys.path.insert(0, '/home/user/code')
from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline
from track_pipeline.clipping import SliceClipper
from track_pipeline.geometry import polygon_cells_2d, signed_area_2d, slice_polygon, polygon_bbox_2d
from track_pipeline.assembly import ClippingResult
from track_pipeline.models import ClippedTriangle

def get_result_numba(self, slice_):
    key = slice_.key
    if key in self.cache:
        self.stats["cache_hits"] += 1
        return self.cache[key]
    self.stats["slices_clipped"] += 1
    polygon = slice_polygon(self.graph, slice_)
    eps = self.config.clip_epsilon_m
    cells, warnings = polygon_cells_2d(polygon, eps)
    degenerate = len(polygon) < 3 or abs(signed_area_2d(polygon)) <= eps ** 2
    if degenerate or not cells:
        if not degenerate: self.warnings.extend(f"slice {key}: {w}" for w in warnings)
        result = ClippingResult(pieces=[], cells=cells, warnings=warnings)
        self.cache[key] = result
        return result
    self.warnings.extend(f"slice {key}: {w}" for w in warnings)
    # oriented cell edges
    axl, azl, exl, ezl, invl, ell = [], [], [], [], [], []
    starts, counts = [], []
    for cell in cells:
        pts = [(float(v[0]), float(v[1])) for v in (cell[::-1] if signed_area_2d(cell) < 0 else cell)]
        starts.append(len(axl)); counts.append(len(pts))
        for i in range(len(pts)):
            a = pts[i]; b = pts[(i+1)%len(pts)]
            ex, ez = b[0]-a[0], b[1]-a[1]
            el = math.hypot(ex, ez)
            axl.append(a[0]); azl.append(a[1]); exl.append(ex); ezl.append(ez)
            invl.append(1.0/el if el > 1e-15 else 0.0); ell.append(el)
    lo, hi = polygon_bbox_2d(polygon)
    candidates = np.asarray(self.index.query(lo, hi, eps), dtype=np.int64)
    self.stats["candidate_triangles"] += len(candidates)
    verts = np.ascontiguousarray(self.mesh.vertices[candidates], dtype=np.float64)
    src = np.ascontiguousarray(self.mesh.source_indices[candidates], dtype=np.int64)
    col = np.ascontiguousarray(self.mesh.collision_types[candidates], dtype=np.uint8)
    pverts, psrc, pcol = _clip_slice_kernel(
        verts, src, col,
        np.asarray(axl, dtype=np.float64), np.asarray(azl, dtype=np.float64),
        np.asarray(exl, dtype=np.float64), np.asarray(ezl, dtype=np.float64),
        np.asarray(invl, dtype=np.float64), np.asarray(ell, dtype=np.float64),
        np.asarray(starts, dtype=np.int64), np.asarray(counts, dtype=np.int64),
        eps, self.config.min_triangle_area_m2)
    pieces = []
    seen = set()
    for i in range(len(pverts)):
        piece = pverts[i]
        pk = self._piece_key(piece, int(psrc[i]))
        if pk in seen: continue
        seen.add(pk)
        pieces.append(ClippedTriangle(vertices=np.ascontiguousarray(piece),
                                      collision_type=int(pcol[i]), source_index=int(psrc[i])))
    self.stats["clipped_triangles"] += len(pieces)
    result = ClippingResult(pieces=pieces, cells=cells, warnings=warnings)
    self.cache[key] = result
    return result

records = {Path(json.loads(l)['source']).stem: json.loads(l)
           for l in open('/home/user/inputs/out_26.jsonl') if l.strip()}
kcl_dir = Path('/home/user/inputs/kcl_output_26')
pipe = TrackPipeline(PipelineConfig())
orig = SliceClipper.get_result
# warm up kernel
_dummy = np.zeros((1,3,3), dtype=np.float64); _z = np.zeros(1, dtype=np.int64); _zf = np.zeros(1, dtype=np.float64); _zc = np.zeros(1, dtype=np.uint8)
_clip_slice_kernel(_dummy, _z, _zc, _zf, _zf, _zf, _zf, _zf, _zf, _z, _z, 1e-7, 1e-8)
for track in sys.argv[1:]:
    SliceClipper.get_result = orig
    t0=time.perf_counter(); r0=pipe.compute_track(track, kcl_dir/f'{track}__course.npz', records[track]); t0=time.perf_counter()-t0
    SliceClipper.get_result = get_result_numba
    t1=time.perf_counter(); r1=pipe.compute_track(track, kcl_dir/f'{track}__course.npz', records[track]); t1=time.perf_counter()-t1
    maxdiff=max((float(np.max(np.abs(a.positions-b.positions))) if a.positions.shape==b.positions.shape else 999.0)
                for a,b in zip(r0.point_clouds, r1.point_clouds))
    print(f'{track:22s} original={t0:6.2f}s numba={t1:6.2f}s speedup={t0/t1:5.2f}x '
          f'segs={len(r0.segments)}/{len(r1.segments)} pts={sum(len(c) for c in r0.point_clouds)}/{sum(len(c) for c in r1.point_clouds)} '
          f'maxdiff={maxdiff:.3e}', flush=True)
    del r0, r1
