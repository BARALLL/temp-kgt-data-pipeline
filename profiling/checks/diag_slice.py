import sys, json, os
import numpy as np
sys.path.insert(0,'/home/user/code')
from track_pipeline.config import PipelineConfig
from track_pipeline.kcl import load_kcl_npz
from track_pipeline.checkpoints import load_checkpoint_graph
from track_pipeline.race import analyze_race, enumerate_race_routes
from track_pipeline.physical_subdivision import PhysicalSubdivider
from track_pipeline.clipping import SliceClipper

record = next(json.loads(l) for l in open('inputs/out_26.jsonl') if 'Lava_Rampage.szs' in l)
cfg = PipelineConfig()
mesh = load_kcl_npz('inputs/kcl_output_26/Lava_Rampage__course.npz', cfg)
graph = load_checkpoint_graph(record, cfg)
analyze_race(graph, cfg, record)
routes = enumerate_race_routes(graph, cfg, record)
segs = PhysicalSubdivider(cfg).subdivide(graph, routes).segments
s = segs[0].slices[0]
c_leg = SliceClipper(mesh, graph, cfg)
c_opt = SliceClipper(mesh, graph, cfg)
r_leg = c_leg.get_result_legacy(s)
r_opt = c_opt.get_result(s, implementation='numba')
print('legacy pieces', len(r_leg.pieces), 'opt pieces', len(r_opt.pieces), 'cells', len(r_leg.cells))
print('stats leg', c_leg.stats, 'opt', c_opt.stats)
# compare sets by rounded vertex key
def key(p): return (p.source_index, p.collision_type, tuple(sorted(tuple(round(float(x),6) for x in v) for v in p.vertices)))
ks_leg = [key(p) for p in r_leg.pieces]
ks_opt = [key(p) for p in r_opt.pieces]
from collections import Counter
cl, co = Counter(ks_leg), Counter(ks_opt)
print('only legacy', sum((cl-co).values()), 'only opt', sum((co-cl).values()))
for k,v in list((cl-co).items())[:3]: print('  LEGACY-ONLY', v, k)
for k,v in list((co-cl).items())[:3]: print('  OPT-ONLY', v, k)
# Compare raw (pre-dedup) candidate pieces by instrumenting kernel call
import track_pipeline.clipping as mc
verts = np.ascontiguousarray(mesh.vertices[c_leg.index.query(*__import__('track_pipeline.geometry',fromlist=['polygon_bbox_2d']).polygon_bbox_2d(__import__('track_pipeline.geometry',fromlist=['slice_polygon']).slice_polygon(graph,s)), cfg.clip_epsilon_m)], dtype=np.float64)
