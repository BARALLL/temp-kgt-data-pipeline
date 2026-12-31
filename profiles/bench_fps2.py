import sys, time
import numpy as np
from numba import njit, prange
sys.path.insert(0, '/home/user/code')
from track_pipeline.sampling import _fps_numba
from bench_fps import _fps_fused_v2

@njit(cache=True, fastmath=True)
def _fps_fused_fastmath(work, k):
    n = work.shape[0]
    d = work.shape[1]
    selected = np.empty(k, dtype=np.int64)
    min_dist = np.empty(n, dtype=np.float64)
    center = np.zeros(d, dtype=np.float64)
    for j in range(d):
        s = 0.0
        for i in range(n):
            s += work[i, j]
        center[j] = s / n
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
    prev = first
    count = 1
    while count < k:
        next_index = -1
        best_distance = -np.inf
        for i in range(n):
            p0 = work[i, 0] - work[prev, 0]
            p1 = work[i, 1] - work[prev, 1]
            p2 = work[i, 2] - work[prev, 2]
            dist = p0*p0 + p1*p1 + p2*p2
            md = min_dist[i]
            if dist < md:
                md = dist
                min_dist[i] = md
            if md > best_distance:
                best_distance = md
                next_index = i
        if next_index < 0 or best_distance < 0.0:
            break
        selected[count] = next_index
        min_dist[next_index] = -np.inf
        prev = next_index
        count += 1
    return selected[:count]

@njit(cache=True, parallel=True, fastmath=True)
def _fps_fused_parallel(work, k):
    n = work.shape[0]
    selected = np.empty(k, dtype=np.int64)
    min_dist = np.empty(n, dtype=np.float64)
    partial_best = np.empty(2, dtype=np.float64)
    partial_idx = np.empty(2, dtype=np.int64)
    # center
    for j in range(3):
        s = 0.0
        for i in range(n):
            s += work[i, j]
        c = s / n
        for i in range(n):
            pass
    center = np.empty(3, dtype=np.float64)
    for j in range(3):
        s = 0.0
        for i in range(n):
            s += work[i, j]
        center[j] = s / n
    first = 0
    best = -1.0
    for i in range(n):
        dist = 0.0
        for j in range(3):
            v = work[i, j] - center[j]
            dist += v * v
        if dist > best:
            best = dist
            first = i
    selected[0] = first
    for i in range(n):
        d0 = work[i,0]-work[first,0]; d1 = work[i,1]-work[first,1]; d2 = work[i,2]-work[first,2]
        min_dist[i] = d0*d0+d1*d1+d2*d2
    min_dist[first] = -np.inf
    prev = first
    count = 1
    while count < k:
        for t in prange(2):
            start = t * (n // 2)
            end = n if t == 1 else (t+1) * (n // 2)
            lb = -np.inf
            li = -1
            for i in range(start, end):
                d0 = work[i,0]-work[prev,0]; d1 = work[i,1]-work[prev,1]; d2 = work[i,2]-work[prev,2]
                dist = d0*d0+d1*d1+d2*d2
                md = min_dist[i]
                if dist < md:
                    md = dist
                    min_dist[i] = md
                if md > lb:
                    lb = md
                    li = i
            partial_best[t] = lb
            partial_idx[t] = li
        bi = 0 if partial_best[0] >= partial_best[1] else 1
        best_distance = partial_best[bi]
        next_index = partial_idx[bi]
        if next_index < 0 or best_distance < 0.0:
            break
        selected[count] = next_index
        min_dist[next_index] = -np.inf
        prev = next_index
        count += 1
    return selected[:count]

rng = np.random.default_rng(7)
points = rng.random((4096, 3)) * 100.0
ref = _fps_numba(points, 2048)
for name, fn in [('fused', _fps_fused_v2), ('fused fastmath', _fps_fused_fastmath), ('fused parallel(2)', _fps_fused_parallel)]:
    got = fn(points, 2048)
    reps = 10
    t0 = time.perf_counter()
    for _ in range(reps): fn(points, 2048)
    dt = (time.perf_counter()-t0)/reps
    print(f'{name:22s} {dt*1000:7.2f} ms/call  identical={np.array_equal(ref, got)}  matches={np.sum(ref==got)}/2048')
