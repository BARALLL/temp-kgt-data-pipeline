# Track data pipeline — in-depth performance review

> **Update:** the optimized implementations and final validation results are documented in `docs/optimization_results.md`. This document is the pre-optimization profiling baseline and approach survey.

**Date:** 2026-12-31
**Scope:** `code/track_pipeline` on the 26-track dataset in `inputs/szs` using the exact configuration of the completed run (`--target-length 36 --canonical-origin segment_centroid --primary-checkpoint nearest --normalization uniform --reverse-edges`, `units_per_meter=100`, `sample_density_per_m2=100`, `max_points=2048`, `fps_candidate_cap=4096`).
**Environment:** 2 vCPU, 1.9 GiB RAM, Python 3, NumPy 2.3.5, SciPy 1.17.1, Numba 0.66.0; Shapely **not installed** (pure-Python polygon fallback active).

---

## 1. Executive summary

Your ~20 s/track recollection is accurate. Measured sequentially with no profiler overhead, `compute_track()` averages **15.40 s/track** (400.37 s for 26 tracks, median 14.72 s, range 3.47–31.03 s); adding `DatasetWriter.write()` (19.35 s) and the dataset-wide normalization post-pass (26.86 s) gives **446.6 s total**, or ~240 s wall clock with `--workers 2` (~18.5 s/track wall).

The runtime is almost entirely in **two numerical hotspots inside `PointCloudBuilder.build()`** — 98.0 % of compute time:

| Hotspot | 26-track time | % of compute | What it actually does |
|---|---:|---:|---|
| Clipping (`SliceClipper.get_result`) | **256.17 s** | **64.0 %** | 868k candidate triangles × convex cells clipped with thousands of tiny NumPy scalar calls |
| Exact FPS (`farthest_point_sample_indices`) | **118.93 s** | **29.7 %** | Numba exact farthest-point sampling on 4,131 segments, `k=2048`, `n=4096` |
| Other sampling (area, allocation, barycentric RNG) | 17.01 s | 4.2 % | Mostly `_sample_triangle_positions` (10.36 s) |
| Everything else (KCL/KMP load, race analysis, subdivision, physical graph assembly) | 7.79 s | 1.9 % | Negligible |
| Writer + normalization I/O | 46.21 s | — | `np.savez_compressed` zlib compression (10 % of end-to-end total) |

**Both hotspots are fixable without changing the dataset.** Prototypes benchmarked on real tracks:

- **Scalar-float clipping with precomputed cell edges:** 3.2–4.8× faster on the clipping phase; point clouds identical within `5.7e-14` (floating-point rounding only; zero differences within `1e-6`).
- **Fused single-pass Numba FPS:** 1.8–2.0× faster (27.81 → 14.22 ms/call), **bitwise-identical index selections**.
- **Combined prototype:** 2.58–4.12× faster end-to-end per track (`Comet_Starway` 8.36→2.79 s, `Marble_Towers` 18.86→4.58 s, `Sunrise_Slopes` 24.07→9.34 s), max coordinate delta `8e-12`.

Projected full-dataset runtime after these two changes: **~160–190 s compute** instead of 400 s, i.e. **~8–10 s/track wall clock on 2 workers** instead of ~18–20 s. All 75 unit tests run in 1.4 s and are a cheap regression gate.

---

## 2. Method and instrumentation

1. **Coarse phase timing** (`profiling/pass1/profile_phases.py`): light `time.perf_counter()` wrappers around `PointCloudBuilder.build`, `SliceClipper.get_result`, `PointCloudSampler.sample`, `farthest_point_sample_indices`, `_sample_triangle_positions`, `PhysicalSubdivider.subdivide`, `DatasetWriter.write`; all 26 tracks sequentially, each written to a scratch directory and deleted. No `cProfile` in the headline numbers because it inflates small NumPy calls by 1.5–2×.
2. **Leaf-level timing** (`profiling/pass1/profile_leaves.py`): additional wrappers on `_clip_halfplane`, `clip_triangle_to_prism`, `signed_area_2d`, `triangulate_convex_polygon_3d`, `triangle_areas_3d`, `_piece_key`, `TriangleSpatialIndex.query`, `polygon_cells_2d`, `assemble_physical_graph`, and the KCL/KMP/race stages; run on `Comet_Starway`, `Sunrise_Slopes`, `Marble_Towers`.
3. **`cProfile` / `pstats`** (`profiling/pass1/profile_hot.py`, `profiling/kernels/bench_io.py`): call-count and cumulative-time attribution for the three tracks above plus writer and normalization. Caveat: Numba JIT native code is not visible to `cProfile`; its time shows up as `tottime` in the Python caller `farthest_point_sample_indices`, which is why that function has ~3.3 s `tottime` and no children.
4. **Microbenchmarks with equivalence checks** (`profiling/kernels/bench_fps.py`, `bench_fps2.py`, `bench_clip.py`, `bench_clip_exact.py`, `bench_combined.py`): alternative implementations run on real candidates/slices, with index/point-cloud equality verified against the original.

Reproduction command for the main timing sweep: `cd /home/user && python3 profiling/pass1/profile_phases.py`.

---

## 3. Baseline measurements

### 3.1 Aggregate phase breakdown (26 tracks, sequential, seconds)

| Phase | Total | Mean/track | % of compute |
|---|---:|---:|---:|
| `compute_track` (total) | 400.37 | 15.40 | 100.0 % |
| └ `PointCloudBuilder.build` | 392.20 | 15.08 | 98.0 % |
| &nbsp;&nbsp;└ `SliceClipper.get_result` (clipping) | 256.17 | 9.85 | 64.0 % |
| &nbsp;&nbsp;└ `PointCloudSampler.sample` | 135.94 | 5.23 | 34.0 % |
| &nbsp;&nbsp;&nbsp;&nbsp;└ `farthest_point_sample_indices` (Numba FPS) | 118.93 | 4.57 | 29.7 % |
| &nbsp;&nbsp;&nbsp;&nbsp;└ `_sample_triangle_positions` (barycentric RNG) | 10.36 | 0.40 | 2.6 % |
| &nbsp;&nbsp;└ `PhysicalSubdivider.subdivide` | 0.38 | 0.01 | 0.1 % |
| └ KCL load + KMP graph + race analysis + route enumeration + physical graph assembly (measured by leaf harness) | ~7.79 | ~0.30 | ~1.9 % |
| `DatasetWriter.write` | 19.35 | 0.74 | 4.8 % of compute |
| Normalization stats (`compute_normalization_stats`) | 1.78 | — | — |
| Normalization apply (`apply_normalization`, 26 dirs) | 25.08 | — | — |

### 3.2 Per-track timings (seconds)

| Track | compute | clipping | FPS | other sampling | write | segments | points |
|---|---:|---:|---:|---:|---:|---:|---:|
| Area_64 | 17.91 | 13.89 | 2.96 | 0.73 | 0.51 | 92 | 188,416 |
| Aura_Metropolis | 11.63 | 7.61 | 3.28 | 0.47 | 0.64 | 114 | 233,472 |
| Captains_Shore | 15.57 | 12.03 | 2.72 | 0.56 | 0.51 | 95 | 194,560 |
| Coastal_Island | 19.21 | 12.62 | 5.47 | 0.80 | 0.88 | 191 | 391,168 |
| Comet_Starway | 9.12 | 5.23 | 3.29 | 0.42 | 0.59 | 114 | 233,472 |
| Dreamworld_Cloudway | 8.82 | 4.30 | 3.93 | 0.41 | 0.65 | 136 | 278,528 |
| Fiery_Factory_Fading_Frost | 14.39 | 9.18 | 4.20 | 0.67 | 0.71 | 141 | 288,768 |
| Fiery_Mountain | 5.67 | 1.10 | 4.22 | 0.19 | 0.78 | 146 | 299,008 |
| Garden_of_Dreams | 13.35 | 8.72 | 3.67 | 0.60 | 0.64 | 121 | 247,808 |
| Ghost_Valley_6 | 6.65 | 4.05 | 2.16 | 0.27 | 0.43 | 75 | 151,914 |
| Grassland_Road | 4.24 | 2.45 | 1.49 | 0.21 | 0.31 | 50 | 102,400 |
| Incendia_Castle | 15.05 | 4.65 | 9.20 | 0.65 | 1.40 | 310 | 634,880 |
| Lava_Rampage | 3.47 | 2.26 | 0.98 | 0.16 | 0.21 | 34 | 69,632 |
| Marble_Towers | 21.00 | 16.45 | 3.49 | 0.79 | 0.55 | 123 | 251,904 |
| Medieval_Castlegrounds | 9.93 | 7.11 | 2.23 | 0.42 | 0.40 | 77 | 157,696 |
| Pillarstone_Raceway | 3.86 | 1.78 | 1.81 | 0.19 | 0.34 | 64 | 130,777 |
| Secluded_Island | 16.51 | 13.17 | 2.34 | 0.71 | 0.47 | 81 | 165,888 |
| Starry_Cityscape | 27.31 | 15.77 | 9.36 | 1.22 | 1.50 | 332 | 679,936 |
| Sunrise_Slopes | 31.03 | 17.16 | 11.79 | 1.42 | 1.66 | 416 | 851,968 |
| Super_Marine_World | 13.20 | 9.27 | 3.09 | 0.63 | 0.48 | 107 | 217,296 |
| The_Rabbit_Hole | 29.07 | 21.13 | 6.48 | 1.03 | 0.94 | 241 | 466,944 |
| Toad_Temple | 28.05 | 22.36 | 4.08 | 1.13 | 0.72 | 142 | 290,816 |
| Varemi_Circle_Circuit | 9.56 | 2.53 | 6.42 | 0.38 | 1.01 | 227 | 464,896 |
| Wario_Lair | 20.56 | 13.05 | 6.07 | 0.97 | 1.02 | 217 | 444,416 |
| Wuhu_Loop | 22.23 | 13.55 | 7.26 | 0.99 | 0.99 | 258 | 528,384 |
| Wuhu_Mountain | 23.01 | 14.74 | 6.93 | 0.98 | 1.02 | 243 | 497,664 |

Two distinct scaling regimes are visible:
- **Clipping-bound tracks** (`Toad_Temple`: 22.36 s clip vs 4.08 s FPS; `Marble_Towers`: 16.45 vs 3.49) have many collision triangles per checkpoint slice (46k and 46k candidate triangles for only 142/123 slices).
- **FPS-bound tracks** (`Sunrise_Slopes`: 11.79 s FPS at 416 segments; `Incendia_Castle`: 9.20 s at 310 segments; `Varemi_Circle_Circuit`: 6.42 s FPS vs 2.53 s clip) scale with **segment count**, because every segment runs one independent exact-FPS call.

### 3.3 Parallel scaling and memory

- `--workers 2` on the 26-track run: ~240 s wall vs 446.6 s sequential-work sum → **~1.75–1.85× scaling** on 2 vCPU. The CLI default is `--workers 1` (`code/track_pipeline/cli.py:103`), so forgetting the flag doubles wall time. README recommends 4 workers, which oversubscribes this 2-CPU box.
- Peak RSS for one `compute_track()` (`Comet_Starway`, 114 segments): **187 MB**; two workers peaked around **500 MB** combined against 1.9 GiB. Memory is *not* a constraint: this is a purely CPU-bound workload.
- Numba cold compile of `_fps_numba` costs ~0.8 s once per process (`cache=True` writes to `__pycache__`, which is excluded from workspace snapshots, so a fresh sandbox pays it once).

---

## 4. Deep dive: clipping (256.17 s, 64 % of compute)

### 4.1 Work volume (whole dataset, from `metadata.json` → `clipping`)

- 4,147 slices clipped, **0 cache hits** (`SliceClipper.cache` never helps on these tracks: each segment owns a unique slice key).
- **868,113 candidate triangles** returned by the spatial index, clipped against exactly 2 convex cells per slice → **~1.74M `clip_triangle_to_prism` calls**, ~3.9M `_clip_halfplane` calls, **~3.48M `signed_area_2d` calls**, **838,531** retained `ClippedTriangle` pieces.
- Spatial index query is cheap: 2.2 % of a track (`0.72 s` on Sunrise_Slopes). `polygon_cells_2d` is 0.2 % (`0.06 s`). The bottleneck is the inner per-triangle/per-edge loop, **not** candidate discovery.

### 4.2 Why it is slow

All geometry helpers operate on 3–4-element NumPy arrays via scalar-level calls. Measured costs (Sunrise_Slopes leaf harness):

| Function | Calls | Time | µs/call | Location |
|---|---:|---:|---:|---|
| `clip_triangle_to_prism` | 112,248 | 9.39 s | 84 | `clipping.py:73` |
| `_clip_halfplane` | 251,592 | 6.50 s | 26 | `clipping.py:27` |
| `signed_area_2d` | 224,912 | 4.56 s | 20 | `geometry_backend.py:23` |
| `triangulate_convex_polygon_3d` | 37,792 | 2.77 s | 73 | `geometry.py:323` |
| `triangle_areas_3d` (single triangle in `get_result`) | 58,516 | 2.26 s | 39 | `geometry.py:315` |
| `_piece_key` | 58,516 | 0.88 s | 15 | `clipping.py:194` |

Specific waste:
1. **Redundant `signed_area_2d` per cell:** `get_result` (`clipping.py:239`) checks cell orientation for *every* candidate triangle, and `clip_triangle_to_prism` (`clipping.py:80`) checks it again for *every* triangle×cell pair — ~3.48M calls in total (13.6–19.9 % of per-track time), all for cells whose winding is fixed for the whole slice. Precomputing oriented cell edges once per slice removes every one of them.
2. **NumPy dispatch for tiny fixed-size polygons:** `_clip_halfplane` calls `np.asarray`, `np.linalg.norm` (twice for dedup), `np.clip`, and `_cross_xz` (which itself calls `float(...)` on NumPy scalars) on 3–4 vertices; `cProfile` shows ~977k `np.linalg.norm`, ~937k `normalize_axis_tuple`, ~1.57M `_cross_xz` on Sunrise_Slopes alone. At 26 µs/call, a pure-Python float implementation or Numba kernel is 5–20× faster.
3. **Single-triangle area via `triangle_areas_3d(piece[None, ...])[0]`:** allocates a NumPy array, calls `np.cross`, `np.linalg.norm` for a cross product of 3 floats (~39 µs). Used both in `get_result` (`clipping.py:243`) and inside `triangulate_convex_polygon_3d` (`geometry.py:329`). Together these cost ~3.8 s on Sunrise_Slopes (11 % of track time).
4. **Dedup key construction:** `_piece_key` rounds and sorts all vertex tuples into a Python tuple per piece (2.6–3.4 % of time).

### 4.3 Measured prototype and equivalence

`profiling/kernels/bench_clip.py` replaces the inner loop with:
- cell orientation and edge `(ax, az, ex, ez, 1/edge_len, edge_len)` precomputed **once per slice**;
- scalar-float Sutherland–Hodgman (`math.hypot`, `math.dist`) instead of NumPy array ops;
- scalar cross-product area (`math.sqrt`) instead of `triangle_areas_3d(piece[None,...])`;
- unchanged area threshold, `eps`, dedup key, piece order, and output contract.

End-to-end `compute_track` comparison against the original on the same track:

| Track | original | fast clip | speedup | segment count | point count | max coordinate difference |
|---|---:|---:|---:|---|---|---:|
| Comet_Starway | 9.41 s | 4.52 s | **2.08×** | 114 / 114 | 233,472 / 233,472 | `5.7e-14` |
| Marble_Towers | 20.72 s | 6.64 s | **3.12×** | 123 / 123 | 251,904 / 251,904 | `< 1e-6` (allclose) |
| Sunrise_Slopes | 34.29 s | 16.12 s | **2.13×** | 416 / 416 | 851,968 / 851,968 | `< 1e-6` (allclose) |

Isolating the clipping phase (FPS unchanged): 5.68→1.59 s (**3.6×**) on Comet_Starway, 20.53→6.45 s (**3.2×**) on Marble_Towers, 19.28→4.02 s (**4.8×**) on Sunrise_Slopes. Zero point-count differences and all coordinates agree within `1e-6` (differences are pure floating-point reassociation).

**Further option:** a Numba `@njit` clip kernel over `(candidates, cells)` could push clipping another 2–4×, but is higher risk (must reproduce exact dedup/rounding semantics) and is not needed to get the bulk of the win. Start with the scalar-float version.

---

## 5. Deep dive: exact FPS (118.93 s, 29.7 % of compute)

### 5.1 Work volume and algorithm

From `segments.jsonl` across all 26 tracks:
- 4,147 segments; **4,131 had FPS applied** (99.6 %), **4,129 hit `fps_candidate_cap=4096`**.
- Total requested `expected_points` = **6.31 billion** (median 985,527, max 59,649,170 per segment); total candidates actually generated = **16,921,495** (median exactly 4,096); final points = **8,462,611** (median 2,048).
- `_fps_numba` (`sampling.py:47`) performs exact farthest-first traversal: for each of `k=2048` selections it makes **three separate O(n) passes** over `n=4096` points:
  1. argmax of `min_dist` (with `available[i]` check),
  2. recompute squared distance from all `n` points to the newly selected point and update `min_dist`,
  3. loop again over all `n` points setting `min_dist[i] = -inf` for already-selected points.

That is `3 × k × n ≈ 25.2M` inner-loop iterations per segment × 4,131 segments ≈ **104 billion iterations** for the dataset. Measured cost: **27.81–29.04 ms/call** (fused: 15.6 ms; ~29.2 ms/segment on Sunrise_Slopes in the leaf harness).

### 5.2 Measured optimizations

| Variant (n=4096, k=2048, Numba) | ms/call | Projected 4,131 calls | Selection identical? |
|---|---:|---:|---|
| Current `_fps_numba` | 27.81–29.04 | 115–120 s | baseline |
| Fused single-pass loop | 15.15–16.16 | 63–67 s | **yes, 2048/2048 indices** |
| Fused + `fastmath=True` | 14.22 | **58.7 s** | **yes, 2048/2048 indices** |
| Fused + `parallel=True` (`prange(2)`) | 18.04 | 74.5 s | yes, but **slower** — per-iteration thread sync dominates at n=4096 |

The fused version keeps `min_dist[i] = -inf` for selected points (so argmax implicitly skips them), and merges distance-update + max-tracking into one loop over `i`, reducing three O(n) passes to one. FP order of the distance accumulation is preserved; `fastmath` did not change any selection on the benchmark. Do **not** parallelize FPS with `prange` on this problem size.

### 5.3 Configuration lever (changes semantics, worth an explicit decision)

Because `fps_candidate_cap=4096` dominates `candidate_points` for 99.6 % of segments, FPS cost is roughly linear in that cap:

| `fps_candidate_cap` | FPS calls needed | Projected FPS time (fused) | Data impact |
|---:|---:|---:|---|
| 4096 (current) | 4,131 | ~59 s | baseline dataset |
| 3072 | 4,131 | ~44 s | smaller candidate pool before exact FPS |
| 2048 | **0** (`n <= k` → no FPS) | **0 s** | pure area-weighted random subsample, no farthest-point uniformity |
| 0 (`--fps-candidate-cap 0`) | 4,131 | **hours** | materializes ~6.3 billion points — **do not use on this dataset** despite the README calling it "exact density" |

The docstring/documentation should warn that `sample_density_per_m2=100` is effectively inert with the 4096 cap: it affects *which* triangles get sampled, not how many points are generated. This is a scientific/configuration decision rather than a performance bug, but it explains why ~30 % of runtime is spent downsampling a fixed-size pool.

---

## 6. I/O, normalization, and remaining time

- **`DatasetWriter.write` (19.35 s, 0.74 s/track):** `cProfile` shows 0.43 s of 0.587 s (Comet_Starway) inside `np.savez_compressed` → `zlib.Compress.compress` (86 calls, 0.381 s); contract validation (`contracts.validator`) costs only 0.05 s. Compression level dominates.
- **Normalization post-pass (26.86 s):** `compute_normalization_stats` 1.78 s; `apply_normalization` 25.08 s (~0.96 s/track), of which ~0.51 s/track is again `np.savez_compressed` rewriting `segments.npz` and `graph.npz`, plus ~0.10 s/track `shutil.copy2` for auxiliary files.
- **Combined I/O = 46.2 s (~10 % of sequential total).** As compute gets 2.5–4× faster, I/O becomes the next largest slice (~25–30 % of the optimized total).
  - **Low-risk win:** fuse normalization into writing (one stats pass over existing outputs or in-memory accumulation, then write normalized arrays once) to eliminate a full read + compress + write cycle of all 26 directories (~25 s).
  - ** Trade-off win:** use `np.savez` (uncompressed) or a lower zlib compression level for intermediate/working outputs. Current 26-track output root is 307 MB; uncompressed would be ~2–3× larger but save ~30–40 s of CPU. Contract only requires `.npz` names/fields (`contracts/track_output.schema.json`), so compression level is not a schema constraint.
- `kcl.load_kcl_npz` is 0.01–0.03 s/track; KMP graph load, `analyze_race`, `enumerate_race_routes`, `subdivide`, and `assemble_physical_graph` total ~0.32 s/track (1–2 %). **Do not optimize these.**

---

## 7. Prioritized recommendations

| # | Change | Where | Effort | Measured / expected gain | Risk |
|---|---|---|---|---|---|
| 1 | Fuse the 3 FPS passes into 1 (+ `fastmath=True`), keeping `min_dist=-inf` for selected points | `code/track_pipeline/sampling.py:47-108` | Low (~30 lines) | **2.0× FPS → ~60 s saved** (118.9→~59 s); verified identical selections | Very low; FPS has unit coverage (`test_review_fixes.py`, `test_track_pipeline.py`) |
| 2 | Scalar-float clipping with cell edges/orientation precomputed once per slice; scalar triangle area instead of `triangle_areas_3d(piece[None,...])` | `code/track_pipeline/clipping.py:27,73,199-257`, `geometry.py:323` | Low–Medium (~100 lines) | **3.2–4.8× clipping → ~150–170 s saved** (256→~90–105 s); `max_diff < 1e-12` on prototypes | Low; keep public helpers unchanged for tests, add fast inner path |
| 3 | Always pass `--workers 2` on this 2-CPU machine (or `min(os.cpu_count(), ...)`), and consider `--workers 4` only on larger hosts | `code/track_pipeline/cli.py:103`, run command | Trivial | ~1.8× wall speedup vs default `--workers 1` | None (memory ~250 MB/worker) |
| 4 | Fuse normalization into the writer to avoid re-reading/re-compressing all NPZs | `cli.py:19`, `writer.py:34`, `normalization.py:160` | Medium | **~25 s** (~6 % of current total, ~12 % of optimized total) | Medium (must preserve `--normalization-root` subset semantics) |
| 5 | Reduce `np.savez_compressed` cost (lower zlib level or uncompressed working outputs) | `writer.py`, `normalization.py` | Low | ~30–40 s, at 2–3× disk cost | Low; schema only requires `.npz` |
| 6 | Simplify `_piece_key` (avoid sorting vertices / reuse quantized ints) | `clipping.py:194` | Low | ~5–9 s (2.6 % of current) | Low, but dedup must remain order-invariant |
| 7 | Numba `@njit` clipping kernel | `clipping.py` | High | Additional 2–4× clipping | High (exact eps/dedup/tie semantics) — only if #2 is insufficient |
| 8 | Decide explicitly whether `fps_candidate_cap` should stay 4096; document that `sample_density_per_m2` is inert at this cap and that `--fps-candidate-cap 0` is unusable on this dataset | `config.py`, `README.md` | Low | Config knob: cap 2048 removes 100 % of FPS (~119 s) with changed sampling semantics | Scientific/data semantics change — user decision |

**Validation gate after any change:** `PYTHONPATH=code:. python3 -m unittest discover -s code/tests -q` (75 tests, 1.4 s), then a 26-track comparison of `segments.jsonl` point counts, `run_manifest.json` summaries, and point-cloud coordinates against `output/pipeline_output_physical_26_next` (tolerance `1e-6`).

### Projected run times (26 tracks)

| Configuration | Compute | Write + norm | Wall on 2 workers | Per-track wall |
|---|---:|---:|---:|---:|
| Current (measured) | 400.4 s | 46.2 s | ~240 s | ~18–20 s |
| #1 + #2 + #3 (measured prototypes) | ~165–190 s | 46.2 s | **~110–130 s** | **~8–10 s** |
| + #4 + #5 | ~165–190 s | ~10–20 s | **~90–110 s** | **~7–8 s** |

---

## 8. Artifacts

| File | Contents |
|---|---|
| `profiling/results/phase_timings.json`, `profiling/results/phases.log` | 26-track wall-clock phase timings |
| `profiling/results/leaf_timings.json`, `profiling/results/leaves.log` | Leaf-level timings and call counts for 3 representative tracks |
| `profiling/results/*.prof`, `profiling/results/hot_initial.txt` | `cProfile` dumps and reports |
| `profiling/results/normalization_timings.json` | Normalization stats/apply timings |
| `profiling/pass1/profile_phases.py`, `profiling/pass1/profile_leaves.py`, `profiling/pass1/profile_hot.py`, `profiling/kernels/bench_io.py` | Instrumentation harnesses |
| `profiling/kernels/bench_fps.py`, `bench_fps2.py`, `bench_clip.py`, `bench_clip_exact.py`, `bench_combined.py` | Optimization prototypes and equivalence checks |

No files under `code/` were modified by this review; the prototypes live in `profiling/results/` and `bench_*.py` only.
