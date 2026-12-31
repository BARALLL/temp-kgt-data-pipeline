import sys, time
import numpy as np
from numba import njit
sys.path.insert(0, '/home/user/code')
from track_pipeline.sampling import _fps_numba

# Proper fused implementation (single pass over i per selected point)
@njit(cache=True)
def _fps_fused_v2(work, k):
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
        next_px = 0.0
        next_py = 0.0
        next_pz = 0.0
        # fused pass: find argmax of min_dist AND update with distances to prev
        for i in range(n):
            p0 = work[i, 0] - work[prev, 0]
            p1 = work[i, 1] - work[prev, 1]
            p2 = work[i, 2] - work[prev, 2]
            dist = p0 * p0 + p1 * p1 + p2 * p2
            md = min_dist[i]
            if dist < md:
                md = dist
                min_dist[i] = md
            if md > best_distance:
                best_distance = md
                next_index = i
                next_px = work[i, 0]
                next_py = work[i, 1]
                next_pz = work[i, 2]
        if next_index < 0 or best_distance < 0.0:
            break
        selected[count] = next_index
        min_dist[next_index] = -np.inf
        prev = next_index
        count += 1
    return selected[:count]

rng = np.random.default_rng(7)
n, k = 4096, 2048
points = rng.random((n, 3)) * 100.0
# warmup
a = _fps_numba(points, k)
b = _fps_fused_v2(points, k)
print('identical selections:', np.array_equal(a, b), 'len', len(a), len(b))
for name, fn in [('current _fps_numba', _fps_numba), ('fused v2', _fps_fused_v2)]:
    reps = 15
    t0 = time.perf_counter()
    for _ in range(reps):
        fn(points, k)
    dt = (time.perf_counter() - t0) / reps
    print(f'{name:22s} {dt*1000:7.2f} ms/call  -> 4131 calls = {dt*4131:6.1f}s')
