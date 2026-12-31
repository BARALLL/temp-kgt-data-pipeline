"""All-track optimized clipping/FPS component profile and duplicate census."""
from __future__ import annotations

import inspect
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path('/home/user')
sys.path.insert(0, str(ROOT / 'code'))
os.environ['TRACK_PIPELINE_CLIP'] = 'auto'
os.environ['TRACK_PIPELINE_FPS'] = 'auto'

import track_pipeline.clipping as m_clipping
import track_pipeline.sampling as m_sampling
from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline

OUT = ROOT / 'profiling' / 'results' / 'pass2'
T = defaultdict(lambda: [0, 0.0])
C = defaultdict(int)


def wrap(obj, attr, label):
    raw = inspect.getattr_static(obj, attr)
    is_static = isinstance(raw, staticmethod)
    orig = raw.__func__ if is_static else raw

    def timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            result = orig(*args, **kwargs)
            if label == 'clipping.numba_kernel':
                C['kernel_candidate_triangles'] += int(args[0].shape[0])
                C['kernel_raw_pieces'] += int(len(result[0]))
            return result
        finally:
            T[label][0] += 1
            T[label][1] += time.perf_counter() - start

    setattr(obj, attr, staticmethod(timed) if is_static else timed)


wrap(m_clipping.SliceClipper, 'get_result', 'clipping.get_result')
wrap(m_clipping, '_prepare_clip_cells', 'clipping.prepare_cells')
wrap(m_clipping.TriangleSpatialIndex, 'query', 'clipping.index_query')
wrap(m_clipping, '_clip_slice_kernel', 'clipping.numba_kernel')
wrap(m_sampling.PointCloudSampler, 'sample', 'sampler.sample')
wrap(m_sampling, 'farthest_point_sample_indices', 'sampler.fps')
wrap(m_sampling, '_fps_buckets', 'fps.buckets')
wrap(m_sampling, '_fps_numba_pruned', 'fps.pruned_kernel')

# Wrap build separately to count raw pieces versus retained pieces.  The
# original builder only removes duplicate _piece_key values, so raw-unique is
# an exact duplicate count without recomputing keys in the profiler.
original_build = m_clipping._build_clipped_pieces

def timed_build(self, piece_arrays, srcs, cols):
    start = time.perf_counter()
    try:
        result = original_build(self, piece_arrays, srcs, cols)
        C['raw_pieces'] += len(piece_arrays)
        C['retained_pieces'] += len(result)
        C['duplicate_pieces'] += len(piece_arrays) - len(result)
        return result
    finally:
        T['clipping.build_pieces'][0] += 1
        T['clipping.build_pieces'][1] += time.perf_counter() - start

m_clipping._build_clipped_pieces = timed_build

records = {
    Path(json.loads(line)['source']).stem: json.loads(line)
    for line in (ROOT / 'inputs' / 'out_26.jsonl').read_text().splitlines()
    if line.strip()
}
kcl_dir = ROOT / 'inputs' / 'kcl_output_26'
pipe = TrackPipeline(PipelineConfig())
warm = pipe.compute_track('Lava_Rampage', kcl_dir / 'Lava_Rampage__course.npz', records['Lava_Rampage'])
del warm
# Reset counters after warmup; per-track rows are reset below.
for key in list(T):
    T[key] = [0, 0.0]
for key in list(C):
    C[key] = 0

rows = []
for index, track in enumerate(sorted(records), 1):
    for key in list(T):
        T[key] = [0, 0.0]
    for key in list(C):
        C[key] = 0
    start = time.perf_counter()
    result = pipe.compute_track(track, kcl_dir / f'{track}__course.npz', records[track])
    elapsed = time.perf_counter() - start
    row = {
        'track': track,
        'compute': elapsed,
        'segments': len(result.segments),
        'points': sum(len(cloud) for cloud in result.point_clouds),
        'clipping_stats': result.clipping_stats,
        'counters': dict(C),
        'phases': {key: {'calls': value[0], 'seconds': value[1]} for key, value in T.items()},
    }
    rows.append(row)
    print(f'[{index:02d}/26] {track:30s} compute={elapsed:7.3f}s '
          f'clip={T["clipping.get_result"][1]:7.3f}s build={T["clipping.build_pieces"][1]:7.3f}s '
          f'query={T["clipping.index_query"][1]:7.3f}s kernel={T["clipping.numba_kernel"][1]:7.3f}s '
          f'dup={C["duplicate_pieces"]}', flush=True)
    del result

(OUT / 'clip_all_timings.json').write_text(json.dumps(rows, indent=2) + '\n')
print('\n=== ALL-TRACK COMPONENT TOTALS ===')
for key in ['clipping.get_result', 'clipping.index_query', 'clipping.numba_kernel',
            'clipping.build_pieces', 'clipping.prepare_cells', 'sampler.fps',
            'fps.buckets', 'fps.pruned_kernel']:
    seconds = sum(row['phases'].get(key, {'seconds': 0})['seconds'] for row in rows)
    calls = sum(row['phases'].get(key, {'calls': 0})['calls'] for row in rows)
    print(f'{key:30s} {seconds:10.3f}s calls={calls}')
for key in ['kernel_candidate_triangles', 'kernel_raw_pieces', 'raw_pieces',
            'retained_pieces', 'duplicate_pieces']:
    print(f'{key:30s} {sum(row["counters"].get(key, 0) for row in rows)}')
