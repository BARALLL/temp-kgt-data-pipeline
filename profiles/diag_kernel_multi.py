import sys, json, numpy as np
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
segs=PhysicalSubdivider(cfg).subdivide(g,routes).segments
c=mc.SliceClipper(mesh,g,cfg)
bad=0
for si,seg in enumerate(segs):
    for s in seg.slices:
        poly=slice_polygon(g,s); cells,_=polygon_cells_2d(poly,cfg.clip_epsilon_m)
        if len(poly)<3 or abs(mc.signed_area_2d(poly))<=cfg.clip_epsilon_m**2 or not cells: continue
        lo,hi=polygon_bbox_2d(poly)
        cands=np.asarray(c.index.query(lo,hi,cfg.clip_epsilon_m),dtype=np.int64)
        if not len(cands): continue
        arr=mc._prepare_clip_cells(cells)
        verts=np.ascontiguousarray(mesh.vertices[cands],dtype=np.float64)
        src=np.ascontiguousarray(mesh.source_indices[cands],dtype=np.int64)
        col=np.ascontiguousarray(mesh.collision_types[cands],dtype=np.uint8)
        args=(verts,src,col,*arr,cfg.clip_epsilon_m,cfg.min_triangle_area_m2)
        kp,ks,kc=mc._clip_slice_kernel(*args)
        sp,ss,sc=mc._clip_slice_scalar(*args)
        sp=np.array(sp)
        if len(kp)!=len(sp) or (len(kp) and not np.array_equal(kp,sp)):
            bad+=1
            if bad<=3:
                n=min(len(kp),len(sp))
                idx=next((i for i in range(n) if not np.array_equal(kp[i],sp[i])), None)
                print(f'slice {s.key}: kernel={len(kp)} scalar={len(sp)} first_diff_idx={idx}')
                if idx is not None:
                    print('  kernel', repr(kp[idx]))
                    print('  scalar', repr(sp[idx]))
                    print('  diff', kp[idx]-sp[idx])
print('total differing slices:', bad)
