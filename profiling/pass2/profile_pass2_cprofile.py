"""cProfile the current optimized pipeline on representative real tracks."""
from __future__ import annotations

import cProfile
import io
import json
from contextlib import redirect_stdout
import os
import pstats
import sys
import time
from pathlib import Path

ROOT = Path('/home/user')
sys.path.insert(0, str(ROOT / 'code'))
os.environ['TRACK_PIPELINE_CLIP'] = 'auto'
os.environ['TRACK_PIPELINE_FPS'] = 'auto'

from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline

OUT = ROOT / 'profiling' / 'results' / 'pass2'
OUT.mkdir(parents=True, exist_ok=True)
records = {
    Path(json.loads(line)['source']).stem: json.loads(line)
    for line in (ROOT / 'inputs' / 'out_26.jsonl').read_text().splitlines()
    if line.strip()
}
kcl_dir = ROOT / 'inputs' / 'kcl_output_26'
pipe = TrackPipeline(PipelineConfig())

# Warm in this process before enabling cProfile.
warm = pipe.compute_track('Lava_Rampage', kcl_dir / 'Lava_Rampage__course.npz', records['Lava_Rampage'])
del warm

selected = sys.argv[1:] or ['Starry_Cityscape', 'Sunrise_Slopes', 'Toad_Temple']
for track in selected:
    profile = cProfile.Profile()
    start = time.perf_counter()
    profile.enable()
    result = pipe.compute_track(track, kcl_dir / f'{track}__course.npz', records[track])
    profile.disable()
    elapsed = time.perf_counter() - start
    profile.dump_stats(str(OUT / f'{track}.prof'))
    stats = pstats.Stats(profile).strip_dirs()
    cumulative = io.StringIO()
    stats.stream = cumulative
    stats.sort_stats('cumulative').print_stats(35)
    (OUT / f'{track}_cumulative.txt').write_text(cumulative.getvalue())
    tottime = io.StringIO()
    stats.stream = tottime
    stats.sort_stats('tottime').print_stats(30)
    (OUT / f'{track}_tottime.txt').write_text(tottime.getvalue())
    print(
        f'{track}: profiled wall={elapsed:.3f}s segments={len(result.segments)} '
        f'points={sum(len(cloud) for cloud in result.point_clouds):,}', flush=True
    )
    print(cumulative.getvalue(), flush=True)
    del result
