"""Detailed inclusive leaf timings for the optimized pipeline.

Usage: PYTHONPATH=code:. python3 profile_pass2_leaves.py [track ...]
The selected tracks are profiled after one real-track warm-up.  These are
inclusive timers and may overlap; use them for attribution, not as a sum that
must equal compute_track time.
"""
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
import track_pipeline.physical_graph as m_physgraph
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


# Pipeline entry stages (wrap the aliases used by pipeline.py).
wrap(m_pipe, 'load_kcl_npz', 'pipeline.load_kcl')
wrap(m_pipe, 'load_checkpoint_graph', 'pipeline.load_graph')
wrap(m_pipe, 'analyze_race', 'pipeline.analyze_race')
wrap(m_pipe, 'enumerate_race_routes', 'pipeline.routes')
wrap(m_pipe, 'assemble_physical_graph', 'pipeline.assemble')
wrap(m_physsub.PhysicalSubdivider, 'subdivide', 'pipeline.subdivide')

# Optimized clipping path and its Python-side overhead.
wrap(m_sampling.PointCloudBuilder, 'build', 'builder.build')
wrap(m_clipping.SliceClipper, 'get_result', 'clipping.get_result')
wrap(m_clipping, 'slice_polygon', 'clipping.slice_polygon')
wrap(m_clipping, 'polygon_cells_2d', 'clipping.polygon_cells')
wrap(m_clipping, 'signed_area_2d', 'clipping.signed_area')
wrap(m_clipping, '_prepare_clip_cells', 'clipping.prepare_cells')
wrap(m_clipping.TriangleSpatialIndex, 'query', 'clipping.index_query')
wrap(m_clipping, '_clip_slice_kernel', 'clipping.numba_kernel')
wrap(m_clipping, '_clip_slice_scalar', 'clipping.scalar_kernel')
wrap(m_clipping, '_build_clipped_pieces', 'clipping.build_pieces')
wrap(m_clipping.SliceClipper, '_piece_key', 'clipping.piece_key')
wrap(m_clipping, 'triangle_areas_3d', 'clipping.triangle_areas')
wrap(m_clipping, 'triangulate_convex_polygon_3d', 'clipping.triangulate')

# Sampling path and native FPS entry points.
wrap(m_sampling.PointCloudSampler, 'sample', 'sampler.sample')
wrap(m_sampling, 'triangle_areas_3d', 'sampler.triangle_areas')
wrap(m_sampling, '_allocate_counts', 'sampler.allocate_counts')
wrap(m_sampling, '_sample_triangle_positions', 'sampler.triangle_positions')
wrap(m_sampling, 'farthest_point_sample_indices', 'sampler.fps')
wrap(m_sampling, '_fps_buckets', 'fps.buckets')
wrap(m_sampling, '_fps_numba_pruned', 'fps.pruned_kernel')
wrap(m_sampling, '_fps_numba_fused', 'fps.fused_kernel')
wrap(m_sampling, '_fps_numba_legacy', 'fps.legacy_kernel')

# KCL reconstruction is a separate input-stage leaf.
wrap(m_kcl, 'triangle_areas_3d', 'kcl.triangle_areas')

records = {
    Path(json.loads(line)['source']).stem: json.loads(line)
    for line in (ROOT / 'inputs' / 'out_26.jsonl').read_text().splitlines()
    if line.strip()
}
kcl_dir = ROOT / 'inputs' / 'kcl_output_26'
pipe = TrackPipeline(PipelineConfig())
selected = sys.argv[1:] or [
    'Starry_Cityscape', 'Sunrise_Slopes', 'Toad_Temple',
    'The_Rabbit_Hole', 'Comet_Starway',
]

# Warm all active JIT paths before recording any selected-track row.
warm = pipe.compute_track('Lava_Rampage', kcl_dir / 'Lava_Rampage__course.npz', records['Lava_Rampage'])
del warm
print('WARMUP complete; selected:', ', '.join(selected), flush=True)

results = {}
for track in selected:
    for key in list(T):
        T[key] = [0, 0.0]
    start = time.perf_counter()
    result = pipe.compute_track(track, kcl_dir / f'{track}__course.npz', records[track])
    total = time.perf_counter() - start
    phases = {
        key: {'calls': value[0], 'seconds': value[1]}
        for key, value in T.items()
    }
    results[track] = {
        'total_seconds': total,
        'segments': len(result.segments),
        'slices': sum(len(segment.slices) for segment in result.segments),
        'points': sum(len(cloud) for cloud in result.point_clouds),
        'empty_segments': sum(len(cloud) == 0 for cloud in result.point_clouds),
        'clipping_stats': result.clipping_stats,
        'phases': phases,
    }
    print(f'\n=== {track}: total={total:.3f}s segments={len(result.segments)} '
          f'slices={results[track]["slices"]} points={results[track]["points"]:,} ===')
    print(f'{"phase":36s} {"calls":>10s} {"seconds":>10s} {"%total":>8s}')
    for key, value in sorted(phases.items(), key=lambda item: -item[1]['seconds']):
        print(f'{key:36s} {value["calls"]:10d} {value["seconds"]:10.4f} {value["seconds"] / total * 100:8.2f}%')
    del result

(OUT / 'leaf_timings.json').write_text(json.dumps(results, indent=2) + '\n')
print(f'\nWrote {OUT / "leaf_timings.json"}', flush=True)
