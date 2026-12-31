"""Leaf-level timing and operation counts for selected tracks."""
import sys, time, json, inspect
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, '/home/user/code')

import track_pipeline.kcl as m_kcl
import track_pipeline.checkpoints as m_checkpoints
import track_pipeline.race as m_race
import track_pipeline.physical_subdivision as m_physsub
import track_pipeline.sampling as m_sampling
import track_pipeline.clipping as m_clipping
import track_pipeline.physical_graph as m_physgraph
import track_pipeline.geometry as m_geom
import track_pipeline.geometry_backend as m_backend
import track_pipeline.pipeline as m_pipe
from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline

T = defaultdict(lambda: [0, 0.0, 0])  # calls, sec, extra counter

def wrap(obj, attr, label):
    raw = inspect.getattr_static(obj, attr)
    is_static = isinstance(raw, staticmethod)
    orig = raw.__func__ if is_static else raw
    def timed(*a, **kw):
        t0 = time.perf_counter()
        r = orig(*a, **kw)
        e = T[label][1] + time.perf_counter() - t0
        T[label][0] += 1
        T[label][1] = e
        return r
    setattr(obj, attr, staticmethod(timed) if is_static else timed)

for mod, fn, label in [
    (m_pipe, 'load_kcl_npz', 'load_kcl_npz'),
    (m_pipe, 'load_checkpoint_graph', 'load_checkpoint_graph'),
    (m_pipe, 'analyze_race', 'analyze_race'),
    (m_pipe, 'enumerate_race_routes', 'enumerate_race_routes'),
    (m_pipe, 'assemble_physical_graph', 'assemble_physical_graph'),
    (m_physsub.PhysicalSubdivider, 'subdivide', 'subdivide'),
    (m_clipping.SliceClipper, 'get_result', 'get_result'),
    (m_clipping, 'polygon_cells_2d', 'polygon_cells_2d'),
    (m_clipping.TriangleSpatialIndex, 'query', 'index.query'),
    (m_clipping, 'clip_triangle_to_prism', 'clip_triangle_to_prism'),
    (m_clipping, '_clip_halfplane', '_clip_halfplane'),
    (m_clipping.SliceClipper, '_piece_key', '_piece_key'),
    (m_clipping, 'signed_area_2d', 'signed_area_2d(clipping)'),
    (m_clipping, 'triangulate_convex_polygon_3d', 'triangulate(clipping)'),
    (m_clipping, 'triangle_areas_3d', 'triangle_areas(clipping)'),
    (m_sampling.PointCloudSampler, 'sample', 'sampler.sample'),
    (m_sampling, '_allocate_counts', '_allocate_counts'),
    (m_sampling, '_sample_triangle_positions', '_sample_triangle_positions'),
    (m_sampling, 'farthest_point_sample_indices', 'fps'),
    (m_sampling, 'triangle_areas_3d', 'triangle_areas(sampling)'),
]:
    wrap(mod, fn, label)

records = {Path(json.loads(l)['source']).stem: json.loads(l)
           for l in open('/home/user/inputs/out_26.jsonl') if l.strip()}
kcl_dir = Path('/home/user/inputs/kcl_output_26')
pipe = TrackPipeline(PipelineConfig())

out = {}
for track in sys.argv[1:]:
    for k in T: T[k] = [0, 0.0, 0]
    t0 = time.perf_counter()
    result = pipe.compute_track(track, kcl_dir / f'{track}__course.npz', records[track])
    total = time.perf_counter() - t0
    # Recover clipper stats via a fresh call? clipper is local; instead record from result
    cs = result.clipping_stats
    fps_calls = T['fps'][0]
    n_segments = len(result.segments)
    n_slices = sum(len(s.slices) for s in result.segments)
    n_points = sum(len(c) for c in result.point_clouds)
    print(f'=== {track}: total={total:.2f}s segments={n_segments} slices={n_slices} '
          f'points={n_points:,} fps_calls={fps_calls}')
    print(f'    clipper stats: {cs}')
    print(f'    {"phase":42s} {"calls":>10s} {"sec":>9s} {"%total":>7s}')
    for k, (c, s, _) in sorted(T.items(), key=lambda x: -x[1][1]):
        print(f'    {k:42s} {c:10d} {s:9.3f} {s/total*100:6.1f}%')
    out[track] = {'total': total, 'segments': n_segments, 'slices': n_slices,
                  'points': n_points, 'clipper_stats': cs,
                  'phases': {k: {'calls': v[0], 'sec': v[1]} for k, v in T.items()}}
    del result
Path('/home/user/profiling/results/leaf_timings.json').write_text(json.dumps(out, indent=2))
