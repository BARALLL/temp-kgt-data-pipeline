import cProfile, pstats, sys, time, json
from pathlib import Path
sys.path.insert(0, '/home/user/code')
from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline
from track_pipeline.writer import DatasetWriter

records = {Path(json.loads(l)['source']).stem: json.loads(l)
           for l in open('/home/user/inputs/out_26.jsonl') if l.strip()}
kcl_dir = Path('/home/user/inputs/kcl_output_26')
config = PipelineConfig()
pipe = TrackPipeline(config)

for track in sys.argv[1:]:
    kcl = kcl_dir / f'{track}__course.npz'
    rec = records[track]
    t0 = time.perf_counter()
    pr = cProfile.Profile()
    pr.enable()
    result = pipe.compute_track(track, kcl, rec)
    pr.disable()
    t1 = time.perf_counter()
    pr.dump_stats(f'/home/user/profiling/results/{track}.prof')
    print(f'=== {track}: compute_track {t1-t0:.2f}s, segments={len(result.segments)}, '
          f'points={sum(len(c) for c in result.point_clouds):,}', flush=True)
    st = pstats.Stats(pr)
    st.strip_dirs().sort_stats('cumtime').print_stats(22)
    print('--- tottime ---', flush=True)
    st.sort_stats('tottime').print_stats(15)
    del result
