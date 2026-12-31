"""Exact bucket-pruned FPS prototype (RadiusFPS-style) with deterministic tie rules."""
import sys, time, json
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0, '/home/user/code')
from track_pipeline.sampling import _fps_numba as legacy_numba

@njit(cache=True)
def _fps_pruned_debug(work, k, bucket_id, bmin, bmax, bstart, bcount, binv):
    n = work.shape[0]
    d = work.shape[1]
    B = bmin.shape[0]
    selected = np.empty(k, dtype=np.int64)
    min_dist = np.empty(n, dtype=np.float64)
    # centroid seed (exact legacy order)
    c0 = 0.0; c1 = 0.0; c2 = 0.0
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
    # bucket maxima & smallest original index attaining the max
    bmax_dist = np.full(B, -np.inf, dtype=np.float64)
    bmax_idx = np.full(B, n, dtype=np.int64)
    for b in range(B):
        s = bstart[b]; e = s + bcount[b]
        for p in range(s, e):
            i = bucket_id[p]
            val = min_dist[i]
            if val > bmax_dist[b] or (val == bmax_dist[b] and i < bmax_idx[b]):
                bmax_dist[b] = val; bmax_idx[b] = i
    count = 1
    while count < 3:
        best_b = -1
        best_val = -np.inf
        best_orig = n
        for b in range(B):
            val = bmax_dist[b]
            if val > best_val or (val == best_val and bmax_idx[b] < best_orig):
                best_val = val; best_b = b; best_orig = bmax_idx[b]
        if best_b < 0 or best_val < 0.0:
            break
        # find argmax inside best bucket (original-index order via bmax_idx tie rule)
        s = bstart[best_b]; e = s + bcount[best_b]
        next_pos = -1
        next_val = -np.inf
        next_orig = n
        for p in range(s, e):
            i = bucket_id[p]
            val = min_dist[i]
            if val > next_val or (val == next_val and i < next_orig):
                next_val = val; next_pos = p; next_orig = i
        selected[count] = next_orig
        min_dist[next_orig] = -np.inf
        # recompute best bucket max
        best_val2 = -np.inf; best_idx2 = n
        for p in range(s, e):
            i = bucket_id[p]
            val = min_dist[i]
            if val > best_val2 or (val == best_val2 and i < best_idx2):
                best_val2 = val; best_idx2 = i
        bmax_dist[best_b] = best_val2
        bmax_idx[best_b] = best_idx2
        # prune other buckets using bbox lower bound
        q0 = work[next_orig, 0]; q1 = work[next_orig, 1]; q2 = work[next_orig, 2]
        for b in range(B):
            if bcount[b] == 0:
                continue
            if b == best_b:
                continue
            bound = bmax_dist[b]
            # conservative lower bound on squared distance from q to bucket bbox
            v0 = 0.0
            t = bmin[b, 0] - q0
            if t > v0: v0 = t
            t = q0 - bmax[b, 0]
            if t > v0: v0 = t
            v1 = 0.0
            t = bmin[b, 1] - q1
            if t > v1: v1 = t
            t = q1 - bmax[b, 1]
            if t > v1: v1 = t
            v2 = 0.0
            t = bmin[b, 2] - q2
            if t > v2: v2 = t
            t = q2 - bmax[b, 2]
            if t > v2: v2 = t
            lb = v0*v0+v1*v1+v2*v2
            if lb > bound * (1.0 + 1e-12) + 1e-18:
                continue
            # update distances for points in bucket
            s2 = bstart[b]; e2 = s2 + bcount[b]
            for p in range(s2, e2):
                i = bucket_id[p]
                d0 = work[i, 0] - q0; d1 = work[i, 1] - q1; d2 = work[i, 2] - q2
                dist = d0*d0+d1*d1+d2*d2
                if dist < min_dist[i]:
                    min_dist[i] = dist
            # recompute bucket max
            mx = -np.inf; mi = n
            for p in range(s2, e2):
                i = bucket_id[p]
                val = min_dist[i]
                if val > mx or (val == mx and i < mi):
                    mx = val; mi = i
            bmax_dist[b] = mx
            bmax_idx[b] = mi
        count += 1
    return selected[:count], bmax_dist, bmax_idx, min_dist


def make_buckets(work, grid=6):
    n, d = work.shape
    lo = work.min(axis=0); hi = work.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    idx = np.floor((work - lo) / span * grid).astype(np.int64)
    idx = np.clip(idx, 0, grid - 1)
    bid = idx[:, 0]
    for j in range(1, d):
        bid = bid * grid + idx[:, j]
    B = grid ** d
    order = np.argsort(bid, kind='stable')
    sorted_bid = bid[order]
    counts = np.bincount(sorted_bid, minlength=B)
    starts = np.zeros(B, dtype=np.int64)
    starts[1:] = np.cumsum(counts)[:-1]
    bmin = np.full((B, d), np.inf, dtype=np.float64)
    bmax = np.full((B, d), -np.inf, dtype=np.float64)
    for b in range(B):
        s = starts[b]; e = s + counts[b]
        if counts[b] > 0:
            pts = work[order[s:e]]
            bmin[b] = pts.min(axis=0); bmax[b] = pts.max(axis=0)
    return np.ascontiguousarray(order.astype(np.int64)), np.ascontiguousarray(bmin), np.ascontiguousarray(bmax), starts, counts

def fps_pruned(points, k, metric='xyz', grid=6):
    n = len(points)
    if n <= k or k <= 0: return np.arange(n, dtype=np.int64)
    work = np.asarray(points, dtype=np.float64)
    if metric == 'xz': work = work[:, [0,2]]
    work = np.ascontiguousarray(work)
    order, bmin, bmax, starts, counts = make_buckets(work, grid)
    sel = _fps_pruned_kernel(work, k, order, bmin, bmax, starts, counts, np.zeros(1))
    return sel


if __name__ == '__main__':
    rng=np.random.default_rng(7); w=np.ascontiguousarray(rng.random((4096,3))*100.0)
    order,bmin,bmax,starts,counts=make_buckets(w,4)
    sel,bm,bi,md = _fps_pruned_debug(w, 10, order, bmin, bmax, starts, counts, np.zeros(1))
    from track_pipeline.sampling import _fps_numba
    print('debug sel', sel, 'legacy', _fps_numba(w,10)[:3])
    # compare bm with true max of md per bucket
    for b in range(len(counts)):
        pts=order[starts[b]:starts[b]+counts[b]]
        true_mx = md[pts].max()
        true_mi = pts[np.argmax(md[pts])]
        if bm[b] != true_mx or (true_mx > -1e100 and bi[b] != true_mi):
            print('bucket',b,'bm',bm[b],'true',true_mx,'bi',bi[b],'true_i',true_mi)
            break
