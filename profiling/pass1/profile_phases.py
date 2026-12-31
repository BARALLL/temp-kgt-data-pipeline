"""Low-overhead phase timing for the 26-track pipeline run."""
import sys, time, json, shutil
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
import track_pipeline.writer as m_writer
from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline
from track_pipeline.writer import DatasetWriter
from track_pipeline.normalization_stats import compute_normalization_stats
from track_pipeline.normalization import apply_normalization

T = defaultdict(lambda: [0, 0.0])  # label -> [calls, seconds]

def wrap(obj, attr, label):
    orig = getattr(obj, attr)
    def timed(*a, **kw):
        t0 = time.perf_counter()
        try:
            return orig(*a, **kw)
        finally:
            T[label][0] += 1
            T[label][1] += time.perf_counter() - t0
    setattr(obj, attr, timed)

wrap(m_kcl, 'load_kcl_npz', 'kcl.load_kcl_npz')
wrap(m_checkpoints, 'load_checkpoint_graph', 'checkpoints.load_checkpoint_graph')
wrap(m_race, 'analyze_race', 'race.analyze_race')
wrap(m_race, 'enumerate_race_routes', 'race.enumerate_race_routes')
wrap(m_physsub.PhysicalSubdivider, 'subdivide', 'physical_subdivision.subdivide')
wrap(m_sampling.PointCloudBuilder, 'build', 'sampling.PointCloudBuilder.build')
wrap(m_clipping.SliceClipper, 'get_result', 'clipping.get_result')
wrap(m_sampling.PointCloudSampler, 'sample', 'sampling.sample')
wrap(m_sampling, 'farthest_point_sample_indices', 'sampling.fps')
wrap(m_sampling, '_sample_triangle_positions', 'sampling.triangle_positions')
wrap(m_physgraph, 'assemble_physical_graph', 'physical_graph.assemble')
wrap(m_writer.DatasetWriter, 'write', 'writer.write')

records = {Path(json.loads(l)['source']).stem: json.loads(l)
           for l in open('/home/user/inputs/out_26.jsonl') if l.strip()}
kcl_dir = Path('/home/user/inputs/kcl_output_26')
config = PipelineConfig()
pipe = TrackPipeline(config)
writer = DatasetWriter()
tmp_out = Path('/home/user/profile_tmp')
tmp_out.mkdir(exist_ok=True)

results = []
for i, track in enumerate(sorted(records), 1):
    for k in T: T[k] = [0, 0.0]
    kcl = kcl_dir / f'{track}__course.npz'
    t0 = time.perf_counter()
    result = pipe.compute_track(track, kcl, records[track])
    t_compute = time.perf_counter() - t0
    t0 = time.perf_counter()
    writer.write(result, tmp_out / track)
    t_write = time.perf_counter() - t0
    del result
    shutil.rmtree(tmp_out / track)
    row = {
        'track': track, 'compute': t_compute, 'write': t_write,
        'segments': len(T and []) or 0,
    }
    row.update({k: v[1] for k, v in T.items()})
    row.update({k + '__calls': v[0] for k, v in T.items()})
    results.append(row)
    print(f"[{i:02d}/26] {track:30s} compute={t_compute:6.2f}s write={t_write:5.2f}s "
          f"clip={T['clipping.get_result'][1]:6.2f}s fps={T['sampling.fps'][1]:6.2f}s "
          f"assemble={T['physical_graph.assemble'][1]:5.2f}s", flush=True)

Path('/home/user/profiling/results/phase_timings.json').write_text(json.dumps(results, indent=2))

# Normalize pass on the existing full certified-equivalent output root
root = Path('/home/user/output/pipeline_output_physical_26_next')
t0 = time.perf_counter()
stats, stat_tracks = compute_normalization_stats(root, mode='uniform')
t_stats = time.perf_counter() - t0
t0 = time.perf_counter()
ndoc = apply_normalization(root, stats, track_names=None, statistics_root=root, statistics_tracks=stat_tracks)
t_norm = time.perf_counter() - t0
summary = {'normalization_stats': t_stats, 'normalization_apply': t_norm}
Path('/home/user/profiling/results/normalization_timings.json').write_text(json.dumps(summary, indent=2))
print('NORMALIZATION', summary, flush=True)

# Totals
print('\n=== TOTALS (26 tracks, sequential, no profiler) ===')
tot = defaultdict(float)
for r in results:
    for k, v in r.items():
        if '__calls' not in k and k not in ('track',):
            tot[k] += v
for k, v in sorted(tot.items(), key=lambda x: -x[1]):
    print(f'{k:48s} {v:8.2f}s  ({v/tot["compute"]*100 if tot["compute"] else 0:5.1f}% of compute)')
