"""Capture every real FPS call from the 26-track dataset and compare implementations."""
import sys, time, json
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0, '/home/user/code')
from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline
import track_pipeline.sampling as ms
from track_pipeline.sampling import _fps_numba as legacy_numba

@njit(cache=True)
def _fps_fused(work, k):
    n = work.shape[0]
    selected = np.empty(k, dtype=np.int64)
    min_dist = np.empty(n, dtype=np.float64)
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
        if next_index < 0 or best_distance < 0.0:
            break
        selected[count] = next_index
        min_dist[next_index] = -np.inf
        prev = next_index; count += 1
    return selected[:count]

@njit(cache=True, fastmath=True)
def _fps_fused_fastmath(work, k):
    return _fps_fused(work, k)  # wrapper just to force separate compilation w/ fastmath flag

@njit(cache=True, fastmath=True)
def _fps_fused_fm(work, k):
    n = work.shape[0]
    selected = np.empty(k, dtype=np.int64)
    min_dist = np.empty(n, dtype=np.float64)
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
        if next_index < 0 or best_distance < 0.0:
            break
        selected[count] = next_index
        min_dist[next_index] = -np.inf
        prev = next_index; count += 1
    return selected[:count]

captures = []
_orig_fps = ms.farthest_point_sample_indices
def capture_fps(points, k, metric='xyz'):
    captures.append((np.array(points, copy=True), k, metric))
    return _orig_fps(points, k, metric)
ms.farthest_point_sample_indices = capture_fps

records = {Path(json.loads(l)['source']).stem: json.loads(l)
           for l in open('/home/user/inputs/out_26.jsonl') if l.strip()}
pipe = TrackPipeline(PipelineConfig())
t0=time.perf_counter()
for i, track in enumerate(sorted(records), 1):
    pipe.compute_track(track, Path('inputs/kcl_output_26')/f'{track}__course.npz', records[track])
    if i%5==0: print(f'captured {i}/26 tracks, {len(captures)} calls', flush=True)
print(f'capture done: {len(captures)} FPS calls in {time.perf_counter()-t0:.1f}s', flush=True)

# warm up all kernels
w = np.ascontiguousarray(captures[0][0], dtype=np.float64)
_ = legacy_numba(w, min(captures[0][1], 64))
_ = _fps_fused(w, min(captures[0][1], 64))
_ = _fps_fused_fm(w, min(captures[0][1], 64))

totals = {'legacy':0.0, 'fused':0.0, 'fused_fm':0.0}
mismatches = {'fused':0, 'fused_fm':0}
first_mismatch = {}
for idx, (points, k, metric) in enumerate(captures):
    work = np.asarray(points, dtype=np.float64)
    if metric == 'xz': work = work[:, [0,2]]
    work = np.ascontiguousarray(work)
    t=time.perf_counter(); ref = legacy_numba(work, k); totals['legacy'] += time.perf_counter()-t
    t=time.perf_counter(); a = _fps_fused(work, k); totals['fused'] += time.perf_counter()-t
    t=time.perf_counter(); b = _fps_fused_fm(work, k); totals['fused_fm'] += time.perf_counter()-t
    for name, got in [('fused', a), ('fused_fm', b)]:
        if not np.array_equal(ref, got):
            mismatches[name] += 1
            if name not in first_mismatch:
                diff = np.flatnonzero(ref != got)
                first_mismatch[name] = (idx, len(diff), diff[:5].tolist())
print('timings:', {k: round(v,2) for k,v in totals.items()})
print('mismatches:', mismatches, first_mismatch)
