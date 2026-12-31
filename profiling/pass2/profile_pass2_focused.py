"""Focused per-slice/per-call timings without per-piece instrumentation."""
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


wrap(m_clipping.SliceClipper, 'get_result', 'clipping.get_result')
wrap(m_clipping, 'slice_polygon', 'clipping.slice_polygon')
wrap(m_clipping, 'polygon_cells_2d', 'clipping.polygon_cells')
wrap(m_clipping, '_prepare_clip_cells', 'clipping.prepare_cells')
wrap(m_clipping.TriangleSpatialIndex, 'query', 'clipping.index_query')
wrap(m_clipping, '_clip_slice_kernel', 'clipping.numba_kernel')
wrap(m_clipping, '_build_clipped_pieces', 'clipping.build_pieces')
wrap(m_sampling.PointCloudSampler, 'sample', 'sampler.sample')
wrap(m_sampling, 'farthest_point_sample_indices', 'sampler.fps')
wrap(m_sampling, '_fps_buckets', 'fps.buckets')
wrap(m_sampling, '_fps_numba_pruned', 'fps.pruned_kernel')
wrap(m_sampling, '_fps_numba_fused', 'fps.fused_kernel')

records = {
    Path(json.loads(line)['source']).stem: json.loads(line)
    for line in (ROOT / 'inputs' / 'out_26.jsonl').read_text().splitlines()
    if line.strip()
}
kcl_dir = ROOT / 'inputs' / 'kcl_output_26'
pipe = TrackPipeline(PipelineConfig())
warm = pipe.compute_track('Lava_Rampage', kcl_dir / 'Lava_Rampage__course.npz', records['Lava_Rampage'])
del warm
selected = sys.argv[1:] or ['Starry_Cityscape', 'Sunrise_Slopes', 'Toad_Temple', 'The_Rabbit_Hole', 'Comet_Starway']
results = {}
for track in selected:
    for key in list(T):
        T[key] = [0, 0.0]
    start = time.perf_counter()
    result = pipe.compute_track(track, kcl_dir / f'{track}__course.npz', records[track])
    total = time.perf_counter() - start
    phases = {key: {'calls': value[0], 'seconds': value[1]} for key, value in T.items()}
    results[track] = {
        'total_seconds': total,
        'segments': len(result.segments),
        'points': sum(len(cloud) for cloud in result.point_clouds),
        'clipping_stats': result.clipping_stats,
        'phases': phases,
    }
    print(f'\n=== {track}: total={total:.3f}s ===')
    for key, value in sorted(phases.items(), key=lambda item: -item[1]['seconds']):
        print(f'{key:30s} {value["calls"]:8d} {value["seconds"]:10.4f}s {value["seconds"] / total * 100:7.2f}%')
    del result
(OUT / 'focused_timings.json').write_text(json.dumps(results, indent=2) + '\n')
print(f'Wrote {OUT / "focused_timings.json"}')
