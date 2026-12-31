"""Dimension-generic exact bucket-pruned FPS kernel."""
import sys, time
import numpy as np
from numba import njit
sys.path.insert(0, '/home/user/code')
from track_pipeline.sampling import _fps_numba as legacy_numba

@njit(cache=True)
def _fps_pruned_generic(work, k, order, bmin, bmax, bstart, bcount):
    n = work.shape[0]
    d = work.shape[1]
    B = bmin.shape[0]
    selected = np.empty(k, dtype=np.int64)
    min_dist = np.empty(n, dtype=np.float64)
    bmax_dist = np.full(B, -np.inf, dtype=np.float64)
    bmax_idx = np.full(B, n, dtype=np.int64)
    # centroid seed
    center = np.zeros(d, dtype=np.float64)
    for i in range(n):
        for j in range(d):
            center[j] += work[i, j]
    for j in range(d):
        center[j] /= n
    first = 0
    best = -1.0
    for i in range(n):
        dist = 0.0
        for j in range(d):
            v = work[i, j] - center[j]
            dist += v * v
        if dist > best:
            best = dist
            first = i
    selected[0] = first
    for i in range(n):
        dist = 0.0
        for j in range(d):
            v = work[i, j] - work[first, j]
            dist += v * v
        min_dist[i] = dist
    min_dist[first] = -np.inf
    for b in range(B):
        for p in range(bstart[b], bstart[b] + bcount[b]):
            i = order[p]
            val = min_dist[i]
            if val > bmax_dist[b] or (val == bmax_dist[b] and i < bmax_idx[b]):
                bmax_dist[b] = val
                bmax_idx[b] = i
    count = 1
    while count < k:
        best_b = -1
        best_val = -np.inf
        best_orig = n
        for b in range(B):
            val = bmax_dist[b]
            if val > best_val or (val == best_val and bmax_idx[b] < best_orig):
                best_val = val
                best_b = b
                best_orig = bmax_idx[b]
        if best_b < 0 or best_val < 0.0:
            break
        s = bstart[best_b]
        e = s + bcount[best_b]
        next_pos = -1
        next_val = -np.inf
        next_orig = n
        for p in range(s, e):
            i = order[p]
            val = min_dist[i]
            if val > next_val or (val == next_val and i < next_orig):
                next_val = val
                next_pos = p
                next_orig = i
        selected[count] = next_orig
        min_dist[next_orig] = -np.inf
        q0 = work[next_orig, 0]
        q1 = work[next_orig, 1]
        q2 = 0.0
        if d == 3:
            q2 = work[next_orig, 2]
        for b in range(B):
            if bcount[b] == 0:
                continue
            bound = bmax_dist[b]
            lb = 0.0
            for j in range(d):
                q = q0 if j == 0 else (q1 if j == 1 else q2)
                v = 0.0
                t = bmin[b, j] - q
                if t > v: v = t
                t = q - bmax[b, j]
                if t > v: v = t
                lb += v * v
                if lb > bound * (1.0 + 1e-12) + 1e-18:
                    break
            if lb > bound * (1.0 + 1e-12) + 1e-18:
                continue
            s2 = bstart[b]
            e2 = s2 + bcount[b]
            for p in range(s2, e2):
                i = order[p]
                dist = 0.0
                for j in range(d):
                    v = work[i, j] - (q0 if j == 0 else (q1 if j == 1 else q2))
                    dist += v * v
                if dist < min_dist[i]:
                    min_dist[i] = dist
            mx = -np.inf
            mi = n
            for p in range(s2, e2):
                i = order[p]
                val = min_dist[i]
                if val > mx or (val == mx and i < mi):
                    mx = val
                    mi = i
            bmax_dist[b] = mx
            bmax_idx[b] = mi
        bmax_dist[best_b] = -np.inf  # will be recomputed below if needed
        # recompute best bucket max (it was not updated in the loop above only if pruned;
        # simplest: always recompute now)
        mx = -np.inf
        mi = n
        for p in range(s, e):
            i = order[p]
            val = min_dist[i]
            if val > mx or (val == mx and i < mi):
                mx = val
                mi = i
        bmax_dist[best_b] = mx
        bmax_idx[best_b] = mi
        # IMPORTANT: best_b distances were updated in the main loop above (unless pruned!).
        # If best_b was pruned in the loop, its min_dist is stale; handle by never pruning best_b.
        count += 1
    return selected[:count]

def make_buckets(work, grid=4):
    n, d = work.shape
    lo = work.min(axis=0); hi = work.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    idx = np.floor((work - lo) / span * grid).astype(np.int64)
    idx = np.clip(idx, 0, grid - 1)
    bid = idx[:, 0]
    for j in range(1, d):
        bid = bid * grid + idx[:, j]
    B = grid ** d
    order = np.argsort(bid, kind='stable').astype(np.int64)
    counts = np.bincount(bid[order], minlength=B).astype(np.int64)
    starts = np.zeros(B, dtype=np.int64)
    starts[1:] = np.cumsum(counts)[:-1]
    bmin = np.full((B, d), np.inf, dtype=np.float64)
    bmax = np.full((B, d), -np.inf, dtype=np.float64)
    for b in range(B):
        s = starts[b]; e = s + counts[b]
        if counts[b] > 0:
            pts = work[order[s:e]]
            bmin[b] = pts.min(axis=0)
            bmax[b] = pts.max(axis=0)
    return np.ascontiguousarray(order), np.ascontiguousarray(bmin), np.ascontiguousarray(bmax), starts, counts

def fps(work, k, grid=4):
    order, bmin, bmax, starts, counts = make_buckets(work, grid)
    return _fps_pruned_generic(np.ascontiguousarray(work), k, order, bmin, bmax, starts, counts)

if __name__ == '__main__':
    rng=np.random.default_rng(7); w=np.ascontiguousarray(rng.random((4096,3))*100.0)
    ref=legacy_numba(w,2048)
    t0=time.perf_counter(); got=fps(w,2048); dt=time.perf_counter()-t0
    print('3D exact',np.array_equal(ref,got),'first call (compile)',round(dt,2),'s')
    t0=time.perf_counter()
    for _ in range(20): fps(w,2048)
    print('3D ms/call', round((time.perf_counter()-t0)/20*1000,2))
    w2=np.ascontiguousarray(w[:,[0,2]])
    t0=time.perf_counter(); g2=fps(w2,2048); print('2D first call', round(time.perf_counter()-t0,2),'s')
    t0=time.perf_counter()
    for _ in range(20): fps(w2,2048)
    print('2D ms/call', round((time.perf_counter()-t0)/20*1000,2))
