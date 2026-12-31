import sys, json
import numpy as np
from numba import njit
sys.path.insert(0,'/home/user/code')
import track_pipeline.clipping as mc
from track_pipeline.config import PipelineConfig
from track_pipeline.kcl import load_kcl_npz
from track_pipeline.checkpoints import load_checkpoint_graph
from track_pipeline.race import analyze_race, enumerate_race_routes
from track_pipeline.physical_subdivision import PhysicalSubdivider
from track_pipeline.geometry import slice_polygon, polygon_cells_2d, polygon_bbox_2d

rec=next(json.loads(l) for l in open('inputs/out_26.jsonl') if 'Lava_Rampage.szs' in l)
cfg=PipelineConfig(); mesh=load_kcl_npz('inputs/kcl_output_26/Lava_Rampage__course.npz',cfg)
g=load_checkpoint_graph(rec,cfg); analyze_race(g,cfg,rec); routes=enumerate_race_routes(g,cfg,rec)
s=PhysicalSubdivider(cfg).subdivide(g,routes).segments[0].slices[0]
c=mc.SliceClipper(mesh,g,cfg)
poly=slice_polygon(g,s); cells,_=polygon_cells_2d(poly,cfg.clip_epsilon_m)
lo,hi=polygon_bbox_2d(poly); cands=np.asarray(c.index.query(lo,hi,cfg.clip_epsilon_m),dtype=np.int64)
ax,az,ex,ez,elen,starts,counts=mc._prepare_clip_cells(cells)
verts=np.ascontiguousarray(mesh.vertices[cands],dtype=np.float64)
src=np.ascontiguousarray(mesh.source_indices[cands],dtype=np.int64)
col=np.ascontiguousarray(mesh.collision_types[cands],dtype=np.uint8)
args=(verts,src,col,ax,az,ex,ez,elen,starts,counts,cfg.clip_epsilon_m,cfg.min_triangle_area_m2)
kp,ks,kc = mc._clip_slice_kernel(*args)
sp,ss,sc = mc._clip_slice_scalar(*args)
sp=np.array(sp)
print('kernel raw pieces',len(kp),'scalar raw pieces',len(sp))
# Compare first differing piece
n=min(len(kp),len(sp))
diff=np.flatnonzero(np.any(kp[:n]!=sp[:n],axis=(1,2)))
print('first differing piece index', diff[0] if len(diff) else None, 'count diffs', len(diff))
if len(diff):
    i=diff[0]
    print('kernel', repr(kp[i]))
    print('scalar', repr(sp[i]))
    print('kernel src/col', ks[i], kc[i], 'scalar', ss[i], sc[i])
    print('diff', kp[i]-sp[i])
