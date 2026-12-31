import sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/user/code')
sys.path.insert(0, '/home/user/profiling/kernels')
from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline
from track_pipeline.clipping import SliceClipper
from bench_clip_numba2 import get_result_numba
from bench_clip import get_result_fast

# instrument numba variant: accumulate kernel vs dedup time
import bench_clip_numba2 as bn
T = {'kernel':0.0, 'calls':0}
_orig_kernel = bn._clip_slice_kernel
def timed_kernel(*a, **kw):
    t0=time.perf_counter(); r=_orig_kernel(*a, **kw); T['kernel'] += time.perf_counter()-t0; T['calls'] += 1; return r
bn._clip_slice_kernel = timed_kernel

records = {Path(json.loads(l)['source']).stem: json.loads(l)
           for l in open('/home/user/inputs/out_26.jsonl') if l.strip()}
pipe = TrackPipeline(PipelineConfig())
orig = SliceClipper.get_result
for name, impl in [('original', orig), ('scalar', get_result_fast), ('numba', get_result_numba)]:
    SliceClipper.get_result = impl
    for k in T: T[k]=0.0
    for track in ['Comet_Starway','Marble_Towers','Sunrise_Slopes']:
        t0=time.perf_counter(); r=pipe.compute_track(track, Path('inputs/kcl_output_26')/f'{track}__course.npz', records[track]); dt=time.perf_counter()-t0
        print(f'{name:10s} {track:20s} total={dt:6.2f}s kernel={T["kernel"]:6.2f}s calls={T["calls"]}', flush=True)
        for k in T: T[k]=0.0
        del r
