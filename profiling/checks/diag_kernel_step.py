import sys, json, math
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

@njit
def debug_clip(tri, eax, eaz, eex, eez, el, eps):
    poly = np.empty((24,3), dtype=np.float64)
    out = np.empty((24,3), dtype=np.float64)
    for v in range(3):
        for j in range(3): poly[v,j] = tri[v,j]
    n_poly = 3
    dedup_eps = eps
    if el*1e-6 > dedup_eps: dedup_eps = el*1e-6
    if dedup_eps < 1e-12: dedup_eps = 1e-12
    if eps > dedup_eps: dedup_eps = eps
    n_out = 0
    dps = np.empty(3); dqs = np.empty(3); ts = np.empty(3)
    for k in range(n_poly):
        p0=poly[k,0]; p1=poly[k,1]; p2=poly[k,2]
        kq = (k+1)%n_poly
        q0=poly[kq,0]; q1=poly[kq,1]; q2=poly[kq,2]
        dp = (eex*(p2-eaz) - eez*(p0-eax))/el
        dq = (eex*(q2-eaz) - eez*(q0-eax))/el
        dps[k]=dp; dqs[k]=dq
        pin=dp>=-eps; qin=dq>=-eps
        if pin:
            out[n_out,0]=p0; out[n_out,1]=p1; out[n_out,2]=p2; n_out+=1
        if pin != qin:
            denom=dp-dq
            if abs(denom)>1e-15:
                t=dp/denom
                if t<0.0: t=0.0
                elif t>1.0: t=1.0
                ts[n_out]=t
                out[n_out,0]=p0+(q0-p0)*t; out[n_out,1]=p1+(q1-p1)*t; out[n_out,2]=p2+(q2-p2)*t
                n_out+=1
    n_clean = 0
    clean = np.empty((24,3), dtype=np.float64)
    for k in range(n_out):
        if n_clean == 0:
            clean[0,0]=out[k,0]; clean[0,1]=out[k,1]; clean[0,2]=out[k,2]; n_clean=1
        else:
            dx=out[k,0]-clean[n_clean-1,0]; dy=out[k,1]-clean[n_clean-1,1]; dz=out[k,2]-clean[n_clean-1,2]
            if math.sqrt(dx*dx+dy*dy+dz*dz) > dedup_eps:
                clean[n_clean,0]=out[k,0]; clean[n_clean,1]=out[k,1]; clean[n_clean,2]=out[k,2]; n_clean+=1
    if n_clean > 1:
        dx=clean[0,0]-clean[n_clean-1,0]; dy=clean[0,1]-clean[n_clean-1,1]; dz=clean[0,2]-clean[n_clean-1,2]
        if math.sqrt(dx*dx+dy*dy+dz*dz) <= dedup_eps:
            n_clean -= 1
    return clean[:n_clean], dps, dqs, dedup_eps

rec=next(json.loads(l) for l in open('inputs/out_26.jsonl') if 'Lava_Rampage.szs' in l)
cfg=PipelineConfig(); mesh=load_kcl_npz('inputs/kcl_output_26/Lava_Rampage__course.npz',cfg)
g=load_checkpoint_graph(rec,cfg); analyze_race(g,cfg,rec); routes=enumerate_race_routes(g,cfg,rec)
s=PhysicalSubdivider(cfg).subdivide(g,routes).segments[0].slices[0]
c=mc.SliceClipper(mesh,g,cfg)
poly=slice_polygon(g,s); cells,_=polygon_cells_2d(poly,cfg.clip_epsilon_m)
lo,hi=polygon_bbox_2d(poly); cands=np.asarray(c.index.query(lo,hi,cfg.clip_epsilon_m),dtype=np.int64)
ax,az,ex,ez,elen,starts,counts=mc._prepare_clip_cells(cells)
# find candidate with source 496
ci=[i for i in cands if mesh.source_indices[i]==496]
print('source 496 candidates', ci)
for ti in ci:
    tri=mesh.vertices[ti]
    for m in range(len(starts)):
        p=[np.asarray(v,dtype=np.float64) for v in tri]
        for ei in range(starts[m],starts[m]+counts[m]):
            a=(ax[ei],az[ei]); b=(ax[ei]+ex[ei], az[ei]+ez[ei])
            p_leg=mc._clip_halfplane(p,a,b,cfg.clip_epsilon_m)
            # scalar dp
            dps_sca=[(ex[ei]*(v[2]-az[ei])-ez[ei]*(v[0]-ax[ei]))/elen[ei] for v in p]
            dqs_sca=[(ex[ei]*(p[(i+1)%len(p)][2]-az[ei])-ez[ei]*(p[(i+1)%len(p)][0]-ax[ei]))/elen[ei] for i,v in enumerate(p)]
            # numba dp (using debug_clip on current p)
            p_num_np=np.array(p,dtype=np.float64)
            out_nb, dps_nb, dqs_nb, deps_nb = debug_clip(p_num_np, ax[ei],az[ei],ex[ei],ez[ei],elen[ei],cfg.clip_epsilon_m)
            if len(p_leg)!=len(out_nb) or (len(p_leg) and np.max(np.abs(np.array(p_leg)-out_nb))>0):
                print('DIVERGE tri',ti,'cell',m,'edge',ei-starts[m], 'len leg/nb',len(p_leg),len(out_nb))
                print(' dps_sca',dps_sca,'dps_nb',dps_nb[:len(p)])
                print(' dqs_sca',dqs_sca,'dqs_nb',dqs_nb[:len(p)])
                print(' leg',np.array(p_leg))
                print(' nb ',out_nb)
                break
            p=p_leg
