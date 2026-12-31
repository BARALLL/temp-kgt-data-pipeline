import sys, json, math
import numpy as np
sys.path.insert(0,'/home/user/code')
from track_pipeline.config import PipelineConfig
from track_pipeline.kcl import load_kcl_npz
from track_pipeline.checkpoints import load_checkpoint_graph
from track_pipeline.race import analyze_race, enumerate_race_routes
from track_pipeline.physical_subdivision import PhysicalSubdivider
import track_pipeline.clipping as mc
from track_pipeline.geometry import slice_polygon, polygon_cells_2d, polygon_bbox_2d, signed_area_2d

record = next(json.loads(l) for l in open('inputs/out_26.jsonl') if 'Lava_Rampage.szs' in l)
cfg = PipelineConfig()
mesh = load_kcl_npz('inputs/kcl_output_26/Lava_Rampage__course.npz', cfg)
graph = load_checkpoint_graph(record, cfg)
analyze_race(graph, cfg, record)
routes = enumerate_race_routes(graph, cfg, record)
s = PhysicalSubdivider(cfg).subdivide(graph, routes).segments[0].slices[0]
c = mc.SliceClipper(mesh, graph, cfg)
poly = slice_polygon(graph, s)
cells, _ = polygon_cells_2d(poly, cfg.clip_epsilon_m)
lo, hi = polygon_bbox_2d(poly)
cands = c.index.query(lo, hi, cfg.clip_epsilon_m)
eps = cfg.clip_epsilon_m

cell_arrays = mc._prepare_clip_cells(cells)
ax, az, ex, ez, elen, starts, counts = cell_arrays
print('legacy edge_len vs prepared:')
for m, cell in enumerate(cells):
    oriented = cell[::-1] if signed_area_2d(cell) < 0 else cell
    for i in range(len(oriented)):
        a, b = oriented[i], oriented[(i+1)%len(oriented)]
        edge = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
        lp = float(np.linalg.norm(edge))
        ei = starts[m]+i; start = starts[m]
        if lp != elen[ei - start]:
            print('  edge_len mismatch', m, i, repr(lp), repr(elen[ei]))

def legacy_clip(tri, cell):
    return mc.clip_triangle_to_prism(tri, cell, eps)

def scalar_clip(tri, m):
    poly = [tuple(float(v) for v in vtx) for vtx in tri]
    for ei in range(starts[m], starts[m]+counts[m]):
        if elen[ei] <= 1e-15: continue
        poly = mc._clip_halfplane_scalar(poly, ax[ei], az[ei], ex[ei], ez[ei], elen[ei], eps)
        if len(poly) < 3: break
    return poly

diffs = 0
for ci in cands:
    tri = mesh.vertices[ci]
    for m, cell in enumerate(cells):
        oriented = cell[::-1] if signed_area_2d(cell) < 0 else cell
        leg = legacy_clip(tri, oriented)
        sca = [scalar_clip(tri, m)]
        leg_poly = leg[0] if leg else []
        if len(leg_poly) != len(sca[0]):
            diffs += 1
            if diffs <= 3:
                print('DIFF vertex count tri', ci, 'src', mesh.source_indices[ci], 'cell', m,
                      'legacy', len(leg_poly), 'scalar', len(sca[0]))
                print('  legacy', np.array(leg_poly))
                print('  scalar', np.array(sca[0]))
        elif leg_poly:
            a = np.array(leg_poly); b = np.array(sca[0])
            md = float(np.max(np.abs(a-b)))
            if md > 0:
                diffs += 1
                if diffs <= 3:
                    print('DIFF values tri', ci, 'cell', m, 'maxdiff', md)
print('total differing triangle/cell clips:', diffs)
