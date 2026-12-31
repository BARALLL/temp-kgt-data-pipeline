"""Low-overhead second-pass phase profile for the optimized 26-track pipeline.

Writes only to profiling/results/pass2 and a disposable profile_pass2_tmp directory.
The headline compute/write numbers use ordinary wall timers, not cProfile.
"""
from __future__ import annotations

import inspect
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path('/home/user')
sys.path.insert(0, str(ROOT / 'code'))

os.environ['TRACK_PIPELINE_CLIP'] = 'auto'
os.environ['TRACK_PIPELINE_FPS'] = 'auto'

import track_pipeline.clipping as m_clipping
import track_pipeline.physical_graph as m_physgraph
import track_pipeline.physical_subdivision as m_physsub
import track_pipeline.pipeline as m_pipe
import track_pipeline.sampling as m_sampling
import track_pipeline.writer as m_writer
from track_pipeline.config import PipelineConfig
from track_pipeline.normalization import apply_normalization
from track_pipeline.normalization_stats import compute_normalization_stats
from track_pipeline.pipeline import TrackPipeline
from track_pipeline.writer import DatasetWriter

OUT = ROOT / 'profiling' / 'results' / 'pass2'
OUT.mkdir(parents=True, exist_ok=True)
TMP = ROOT / 'profile_pass2_tmp'
if TMP.exists():
    shutil.rmtree(TMP)
TMP.mkdir()

# Inclusive wall timers.  These are deliberately few wrappers so their overhead
# does not distort the headline phase numbers.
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
wrap(m_pipe, 'load_checkpoint_graph', 'pipeline.load_graph')
wrap(m_pipe, 'analyze_race', 'pipeline.analyze_race')
wrap(m_pipe, 'enumerate_race_routes', 'pipeline.routes')
wrap(m_physsub.PhysicalSubdivider, 'subdivide', 'pipeline.subdivide')
wrap(m_physgraph, 'assemble_physical_graph', 'pipeline.assemble')
wrap(m_sampling.PointCloudBuilder, 'build', 'builder.build')
wrap(m_clipping.SliceClipper, 'get_result', 'clipping.get_result')
wrap(m_sampling.PointCloudSampler, 'sample', 'sampler.sample')
wrap(m_sampling, 'farthest_point_sample_indices', 'sampling.fps')
wrap(m_sampling, '_sample_triangle_positions', 'sampling.triangle_positions')
wrap(m_writer.DatasetWriter, 'write', 'writer.write')

records = {
    Path(json.loads(line)['source']).stem: json.loads(line)
    for line in (ROOT / 'inputs' / 'out_26.jsonl').read_text().splitlines()
    if line.strip()
}
kcl_dir = ROOT / 'inputs' / 'kcl_output_26'
config = PipelineConfig()
pipe = TrackPipeline(config)
writer = DatasetWriter()

# Compile/warm every active path before any timing row is recorded.  This is a
# real track rather than a synthetic-only warmup, so Numba and lazy imports are
# excluded from the steady-state measurements.
warm_start = time.perf_counter()
warm_result = pipe.compute_track(
    'Lava_Rampage', kcl_dir / 'Lava_Rampage__course.npz', records['Lava_Rampage']
)
del warm_result
warm_seconds = time.perf_counter() - warm_start
print(f'WARMUP Lava_Rampage {warm_seconds:.3f}s', flush=True)

rows = []
try:
    for index, track in enumerate(sorted(records), 1):
        for key in list(T):
            T[key] = [0, 0.0]
        kcl = kcl_dir / f'{track}__course.npz'
        start = time.perf_counter()
        result = pipe.compute_track(track, kcl, records[track])
        compute_seconds = time.perf_counter() - start
        start = time.perf_counter()
        writer.write(result, TMP / track)
        write_seconds = time.perf_counter() - start
        row = {
            'track': track,
            'compute': compute_seconds,
            'write': write_seconds,
            'segments': len(result.segments),
            'slices': sum(len(segment.slices) for segment in result.segments),
            'points': sum(len(cloud) for cloud in result.point_clouds),
            'empty_segments': sum(len(cloud) == 0 for cloud in result.point_clouds),
            'clipping_stats': result.clipping_stats,
        }
        for label, (calls, seconds) in T.items():
            row[label] = seconds
            row[label + '__calls'] = calls
        rows.append(row)
        print(
            f'[{index:02d}/26] {track:30s} compute={compute_seconds:7.3f}s '
            f'write={write_seconds:6.3f}s clip={T["clipping.get_result"][1]:7.3f}s '
            f'fps={T["sampling.fps"][1]:7.3f}s', flush=True
        )
        del result
        shutil.rmtree(TMP / track)
finally:
    # Keep the JSON even if a later normalization step fails; the log identifies
    # the failed stage rather than silently losing the measurements.
    (OUT / 'phase_timings.json').write_text(json.dumps(rows, indent=2) + '\n')

normalization = {}
norm_root = TMP / 'normalization_root'
try:
    start = time.perf_counter()
    shutil.copytree(ROOT / 'output' / 'pipeline_output_optimized_26', norm_root)
    normalization['copy_seconds'] = time.perf_counter() - start
    start = time.perf_counter()
    stats, stat_tracks = compute_normalization_stats(norm_root, mode='uniform')
    normalization['stats_seconds'] = time.perf_counter() - start
    start = time.perf_counter()
    apply_normalization(
        norm_root, stats, track_names=None,
        statistics_root=norm_root, statistics_tracks=stat_tracks,
    )
    normalization['apply_seconds'] = time.perf_counter() - start
    normalization['tracks'] = len(stat_tracks)
    normalization['point_count'] = int(stats.point_count)
    print(f'NORMALIZATION {normalization}', flush=True)
finally:
    (OUT / 'normalization_timings.json').write_text(
        json.dumps(normalization, indent=2) + '\n'
    )
    shutil.rmtree(TMP, ignore_errors=True)

metadata = {
    'date': '2026-12-31',
    'mode': 'optimized auto kernels; warmed; sequential; low-overhead inclusive wall timers',
    'config': config.to_dict(),
    'environment': {
        'cpu_count': os.cpu_count(),
        'numba_threads': os.environ.get('NUMBA_NUM_THREADS'),
        'python': sys.version,
    },
    'warmup_seconds': warm_seconds,
    'tracks': len(rows),
    'compute_seconds': sum(row['compute'] for row in rows),
    'write_seconds': sum(row['write'] for row in rows),
    'normalization': normalization,
}
(OUT / 'run_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')

print('\n=== 26-TRACK TOTALS (seconds; inclusive phase timers) ===')
totals = defaultdict(float)
calls = defaultdict(int)
for row in rows:
    for key, value in row.items():
        if key.endswith('__calls'):
            calls[key[:-7]] += value
        elif isinstance(value, (int, float)) and key not in {
            'segments', 'slices', 'points', 'empty_segments'
        }:
            totals[key] += value
for key, value in sorted(totals.items(), key=lambda item: -item[1]):
    print(f'{key:42s} {value:10.3f}s calls={calls[key]:8d}')
print(f'compute+write+normalization copy/stats/apply: '
      f'{metadata["compute_seconds"] + metadata["write_seconds"] + sum(v for k, v in normalization.items() if k.endswith("_seconds")):.3f}s')
