"""Profile writer and normalization internals on scratch outputs."""
from __future__ import annotations

import cProfile
import io
import json
import os
import pstats
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/home/user')
sys.path.insert(0, str(ROOT / 'code'))
os.environ['TRACK_PIPELINE_CLIP'] = 'auto'
os.environ['TRACK_PIPELINE_FPS'] = 'auto'

from track_pipeline.config import PipelineConfig
from track_pipeline.normalization import apply_normalization
from track_pipeline.normalization_stats import compute_normalization_stats
from track_pipeline.pipeline import TrackPipeline
from track_pipeline.writer import DatasetWriter

OUT = ROOT / 'profiling' / 'results' / 'pass2'
OUT.mkdir(parents=True, exist_ok=True)
TMP = ROOT / 'profile_pass2_io_tmp'
if TMP.exists():
    shutil.rmtree(TMP)
TMP.mkdir()
records = {
    Path(json.loads(line)['source']).stem: json.loads(line)
    for line in (ROOT / 'inputs' / 'out_26.jsonl').read_text().splitlines()
    if line.strip()
}
kcl_dir = ROOT / 'inputs' / 'kcl_output_26'
pipe = TrackPipeline(PipelineConfig())
writer = DatasetWriter()

# Warm the active kernels in this process.
warm = pipe.compute_track('Lava_Rampage', kcl_dir / 'Lava_Rampage__course.npz', records['Lava_Rampage'])
del warm


def save_profile(profile, stem):
    profile.dump_stats(str(OUT / f'{stem}.prof'))
    stats = pstats.Stats(profile).strip_dirs()
    for kind, stream_name in [('cumulative', 'cumulative'), ('tottime', 'tottime')]:
        stream = io.StringIO()
        stats.stream = stream
        stats.sort_stats(kind).print_stats(40)
        (OUT / f'{stem}_{stream_name}.txt').write_text(stream.getvalue())


def array_bytes(directory):
    total = 0
    with np.load(directory / 'segments.npz', allow_pickle=False) as archive:
        total = sum(archive[name].nbytes for name in archive.files)
    return int(total)


results = {'writer': {}, 'normalization': {}}
for track in ['Comet_Starway', 'Sunrise_Slopes', 'Starry_Cityscape']:
    result = pipe.compute_track(track, kcl_dir / f'{track}__course.npz', records[track])
    destination = TMP / 'writer' / track
    profile = cProfile.Profile()
    start = time.perf_counter()
    profile.enable()
    writer.write(result, destination)
    profile.disable()
    elapsed = time.perf_counter() - start
    save_profile(profile, f'writer_{track}')
    files = sorted(p for p in destination.rglob('*') if p.is_file())
    results['writer'][track] = {
        'profiled_wall_seconds': elapsed,
        'segments_npz_uncompressed_bytes': array_bytes(destination),
        'files': {str(p.relative_to(destination)): p.stat().st_size for p in files},
        'total_file_bytes': sum(p.stat().st_size for p in files),
    }
    print(f'WRITER {track}: profiled={elapsed:.3f}s file_bytes={results["writer"][track]["total_file_bytes"]} '
          f'segments_uncompressed={results["writer"][track]["segments_npz_uncompressed_bytes"]}', flush=True)
    del result

# Compute statistics read-only from the certified optimized root.
source_root = ROOT / 'output' / 'pipeline_output_optimized_26'
start = time.perf_counter()
stats, stat_tracks = compute_normalization_stats(source_root, mode='uniform')
results['normalization']['stats_seconds_read_only'] = time.perf_counter() - start
results['normalization']['statistics_tracks'] = len(stat_tracks)
results['normalization']['point_count'] = int(stats.point_count)
print(f'NORMALIZATION stats read-only: {results["normalization"]["stats_seconds_read_only"]:.3f}s', flush=True)

# Apply to one copied track while retaining the complete dataset as the stats
# source.  This isolates per-track normalization cost without copying 307 MB.
track = 'Comet_Starway'
norm_root = TMP / 'normalization_root'
(norm_root / track).parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(source_root / track, norm_root / track)
profile = cProfile.Profile()
start = time.perf_counter()
profile.enable()
apply_normalization(
    norm_root, stats, track_names=[track],
    statistics_root=source_root, statistics_tracks=stat_tracks,
)
profile.disable()
elapsed = time.perf_counter() - start
save_profile(profile, f'normalization_{track}')
results['normalization']['one_track_profiled_wall_seconds'] = elapsed
results['normalization']['one_track'] = track
results['normalization']['one_track_segments_npz_uncompressed_bytes'] = array_bytes(norm_root / track)
print(f'NORMALIZATION one track profiled={elapsed:.3f}s', flush=True)

(OUT / 'io_timings.json').write_text(json.dumps(results, indent=2) + '\n')
shutil.rmtree(TMP, ignore_errors=True)
print(f'Wrote {OUT / "io_timings.json"}')
