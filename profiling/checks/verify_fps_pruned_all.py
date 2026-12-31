"""Capture all real FPS inputs (using fast clipper) and verify pruned FPS exactness."""
import sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/user/code')
sys.path.insert(0, '/home/user/profiling/kernels')
from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline
import track_pipeline.sampling as ms
import track_pipeline.clipping as mc
from track_pipeline.sampling import _fps_numba as legacy_numba
from bench_clip_numba2 import get_result_numba
from bench_fps_pruned import fps_pruned

mc.SliceClipper.get_result = get_result_numba
captures = []
_orig_fps = ms.farthest_point_sample_indices
def capture(points, k, metric='xyz'):
    captures.append((np.array(points, copy=True), k, metric))
    return _orig_fps(points, k, metric)
ms.farthest_point_sample_indices = capture

records = {Path(json.loads(l)['source']).stem: json.loads(l)
           for l in open('/home/user/inputs/out_26.jsonl') if l.strip()}
pipe = TrackPipeline(PipelineConfig())
t0=time.perf_counter()
for track in sorted(records):
    pipe.compute_track(track, Path('inputs/kcl_output_26')/f'{track}__course.npz', records[track])
print(f'captured {len(captures)} calls in {time.perf_counter()-t0:.1f}s', flush=True)

w0 = np.ascontiguousarray(captures[0][0], dtype=np.float64)
_ = legacy_numba(w0, min(64, captures[0][1]))
_ = fps_pruned(w0, min(64, captures[0][1]), grid=4)

t_leg = t_pr = 0.0
mismatches = 0
first = None
for idx, (points, k, metric) in enumerate(captures):
    work = np.asarray(points, dtype=np.float64)
    if metric == 'xz': work = work[:, [0,2]]
    work = np.ascontiguousarray(work)
    t=time.perf_counter(); ref = legacy_numba(work, k); t_leg += time.perf_counter()-t
    t=time.perf_counter(); got = fps_pruned(work, k, metric=metric, grid=4); t_pr += time.perf_counter()-t
    if not np.array_equal(ref, got):
        mismatches += 1
        if first is None:
            d=np.flatnonzero(ref!=got); first=(idx, len(d), d[:5].tolist())
    if (idx+1)%1000==0: print(f'checked {idx+1}/{len(captures)} mismatches={mismatches}', flush=True)
print(f'legacy={t_leg:.2f}s pruned={t_pr:.2f}s speedup={t_leg/t_pr:.2f}x mismatches={mismatches} first={first}')
