import cProfile, pstats, time, sys, json
from pathlib import Path
sys.path.insert(0, '/home/user/code')
from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline
from track_pipeline.writer import DatasetWriter
from track_pipeline.normalization_stats import compute_normalization_stats
from track_pipeline.normalization import apply_normalization

records = {Path(json.loads(l)['source']).stem: json.loads(l)
           for l in open('/home/user/inputs/out_26.jsonl') if l.strip()}
pipe = TrackPipeline(PipelineConfig())
r = pipe.compute_track('Comet_Starway', '/home/user/inputs/kcl_output_26/Comet_Starway__course.npz', records['Comet_Starway'])
pr = cProfile.Profile(); pr.enable()
DatasetWriter().write(r, '/home/user/profile_tmp/io_test')
pr.disable()
print('=== writer.write cProfile ===')
pstats.Stats(pr).strip_dirs().sort_stats('cumtime').print_stats(20)
del r
import shutil; shutil.rmtree('/home/user/profile_tmp/io_test', ignore_errors=True)

root = Path('/home/user/output/pipeline_output_physical_26_next')
stats, stat_tracks = compute_normalization_stats(root, mode='uniform')
pr = cProfile.Profile(); pr.enable()
apply_normalization(root, stats, track_names=['Comet_Starway'], statistics_root=root, statistics_tracks=stat_tracks)
pr.disable()
print('=== apply_normalization (1 track) cProfile ===')
pstats.Stats(pr).strip_dirs().sort_stats('cumtime').print_stats(20)
