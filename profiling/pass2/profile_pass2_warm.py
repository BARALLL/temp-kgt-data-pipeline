"""Warm, compute-only 26-track phase profile (no writer or normalization)."""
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
import track_pipeline.kcl as m_kcl
import track_pipeline.physical_subdivision as m_physsub
import track_pipeline.pipeline as m_pipe
import track_pipeline.sampling as m_sampling
from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline

OUT = ROOT / 'profiling' / 'results' / 'pass2'
OUT.mkdir(parents=True, exist_ok=True)
T = defaultdict(lambda: [0, 0.0])


def wrap(obj, attr, label):
    raw = inspect.getattr_static(obj, attr)
    is_static = isinstance(raw, staticmethod)
    orig = raw.__func__ if is_static else raw

    def timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            return orig(*args, **kwargs)
        finally:
            T[label][0] += 1
            T[label][1] += time.perf_counter() - start

    setattr(obj, attr, staticmethod(timed) if is_static else timed)


wrap(m_pipe, 'load_kcl_npz', 'pipeline.load_kcl')
wrap(m_kcl, '_decode_prisms', 'kcl.decode_prisms')
wrap(m_kcl, 'triangle_areas_3d', 'kcl.triangle_areas')
wrap(m_pipe, 'load_checkpoint_graph', 'pipeline.load_graph')
wrap(m_pipe, 'analyze_race', 'pipeline.analyze_race')
wrap(m_pipe, 'enumerate_race_routes', 'pipeline.routes')
wrap(m_pipe, 'assemble_physical_graph', 'pipeline.assemble')
wrap(m_physsub.PhysicalSubdivider, 'subdivide', 'pipeline.subdivide')
wrap(m_sampling.PointCloudBuilder, 'build', 'builder.build')
wrap(m_clipping.SliceClipper, 'get_result', 'clipping.get_result')
wrap(m_sampling.PointCloudSampler, 'sample', 'sampler.sample')
wrap(m_sampling, 'farthest_point_sample_indices', 'sampling.fps')
wrap(m_sampling, '_sample_triangle_positions', 'sampling.triangle_positions')

records = {
    Path(json.loads(line)['source']).stem: json.loads(line)
    for line in (ROOT / 'inputs' / 'out_26.jsonl').read_text().splitlines()
    if line.strip()
}
kcl_dir = ROOT / 'inputs' / 'kcl_output_26'
pipe = TrackPipeline(PipelineConfig())

# Warm in this process as well as relying on the already-warm Numba cache.
warm = pipe.compute_track('Lava_Rampage', kcl_dir / 'Lava_Rampage__course.npz', records['Lava_Rampage'])
del warm
print('WARMUP complete', flush=True)

rows = []
for index, track in enumerate(sorted(records), 1):
    for key in list(T):
        T[key] = [0, 0.0]
    start = time.perf_counter()
    result = pipe.compute_track(track, kcl_dir / f'{track}__course.npz', records[track])
    elapsed = time.perf_counter() - start
    row = {
        'track': track,
        'compute': elapsed,
        'segments': len(result.segments),
        'slices': sum(len(segment.slices) for segment in result.segments),
        'points': sum(len(cloud) for cloud in result.point_clouds),
        'clipping_stats': result.clipping_stats,
    }
    for label, (calls, seconds) in T.items():
        row[label] = seconds
        row[label + '__calls'] = calls
    rows.append(row)
    print(f'[{index:02d}/26] {track:30s} compute={elapsed:7.3f}s '
          f'clip={T["clipping.get_result"][1]:7.3f}s fps={T["sampling.fps"][1]:7.3f}s '
          f'kcl={T["pipeline.load_kcl"][1]:6.3f}s assemble={T["pipeline.assemble"][1]:6.3f}s', flush=True)
    del result

(OUT / 'warm_phase_timings.json').write_text(json.dumps(rows, indent=2) + '\n')
print('\n=== WARM COMPUTE TOTALS ===')
totals = defaultdict(float)
calls = defaultdict(int)
for row in rows:
    for key, value in row.items():
        if key.endswith('__calls'):
            calls[key[:-7]] += value
        elif isinstance(value, (int, float)) and key not in {'segments', 'slices', 'points'}:
            totals[key] += value
for key, value in sorted(totals.items(), key=lambda item: -item[1]):
    print(f'{key:42s} {value:10.3f}s calls={calls[key]:8d}')
