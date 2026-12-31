# Second-pass performance review — optimized 26-track pipeline

**Date:** 2026-12-31  
**Scope:** the current optimized `code/track_pipeline` pipeline on the 26-track dataset.  
**Status:** profiling and review only. The first-pass exact FPS/clipping implementations and certified outputs were not changed.

## 1. Executive summary

The first optimization pass removed the dominant legacy arithmetic costs, but the optimized pipeline is no longer limited by the native clipping loop alone. The remaining time is spread across Python-side clipping/sampling work, FPS bucket construction, a track-dependent graph-assembly hotspot, and compressed output/normalization I/O.

| Measurement | Result | Interpretation |
|---|---:|---|
| Original sequential compute baseline | **400.37 s** | Historical pre-optimization baseline. |
| Current warmed, sequential, compute-only sweep | **86.896 s** | About **4.61× compute speedup** versus the historical sequential figure (400.37/86.896); harnesses differ, so this is not a new CLI wall-clock claim. |
| Complete CLI runs with two workers | **256.170 s legacy → 83.845 s optimized** | **3.055× wall speedup**, including writer and normalization. |
| Warmed five-track exact benchmark | **97.006 s → 18.545 s** | **5.23× compute speedup**, with exact in-memory checks in the first pass. |
| Current writer phase, 26 tracks | **20.973 s** | Sequential scratch writer measurement; compression is a major component. |
| Current normalization, full scratch pass | **1.827 s stats + 27.549 s apply** | The separate **81.107 s scratch copy** is setup for the safe copy, not a pipeline stage, and is excluded from production runtime totals. |

The most important new findings are:

1. **The builder remains the compute center.** In the warm 26-track sweep, `PointCloudBuilder.build` took **77.650 s**, or **89.36%** of the **86.896 s** compute total. Its inclusive children include clipping and sampling; they must not be added to the builder total.
2. **Native clipping is no longer the main clipping cost.** A separate all-track component pass measured **0.251 s** in `_clip_slice_kernel`, versus **27.108 s** in `SliceClipper.get_result`, **11.046 s** in spatial-index queries, and **13.632 s** in Python piece construction. The latter two are nested inside `get_result`.
3. **Piece-key construction is expensive.** On five representative leaf-profiled tracks, `_piece_key` accounted for **80.6–83.5%** of `_build_clipped_pieces` time. The all-track census found **838,531 raw pieces and 838,531 retained pieces, with zero duplicate keys**; deduplication still does the work even though it removes nothing on this dataset.
4. **FPS is still substantial, but its bucket setup is now visible.** The warm sweep measured **30.510 s** in FPS. In the separate component pass, FPS took **29.568 s**, split into **5.577 s** for `_fps_buckets` and **23.797 s** for the pruned Numba kernel.
5. **Graph assembly has a concrete track-specific hotspot.** Warm assembly totaled **4.626 s**. On Starry_Cityscape, the exact census found **7,984,980 route-lookup entry scans** caused by repeated full-dictionary scans in `make_edge`.
6. **I/O is now a first-class remaining cost.** Sampled writer profiles show zlib compression consuming **63.3–76.7%** of profiled writer wall time. Normalization rereads and recompresses the arrays rather than only rewriting the normalized field.

A fresh regression run after the profiling work completed with **86 tests run: OK, 1 skipped** (`profiling/results/pass2/unit_tests_final.log`). The earlier exactness certification remains documented in `docs/optimization_results.md`; this pass did not alter the production kernels.

## 2. Method, configuration, and timing rules

### Configuration

The measured configuration is the completed run's configuration: target length **36 m**, `units_per_meter=100`, sample density **100 points/m²**, `max_points=2048`, `fps_candidate_cap=4096`, FPS metric **xyz**, canonical origin **segment_centroid**, primary checkpoint **nearest**, uniform normalization, and reverse edges enabled. The environment has **2 CPUs**. The warm harness used the `auto` clipping and FPS paths and warmed a real `Lava_Rampage` computation before recording the 26-track sweep.

### Profiling runs used in this review

| Artifact | Purpose | Timing status |
|---|---|---|
| `profiling/results/pass2/warm_phase_timings.json` | All 26 tracks, compute only, including assembly through the pipeline alias | Headline warm wall timings; low-overhead inclusive timers. |
| `profiling/results/pass2/phase_timings.json` | All 26 tracks, compute plus writer and scratch normalization | Inclusive phase timings. Its assembly wrapper omitted assembly because `pipeline.py` uses an imported alias; do not use its assembly total. |
| `profiling/results/pass2/clip_all_timings.json` | All 26 tracks, clipping/FPS components and piece census | Separate component run; its compute total was **82.298 s**, not the headline 86.896 s run. |
| `profiling/results/pass2/focused_timings.json` | Five representative tracks without per-piece timers | Warm focused wall timings and inclusive phase attribution. |
| `profiling/results/pass2/leaf_timings.json` | Five tracks with additional per-piece timers | Useful for leaf attribution; nested/instrumented totals are not headline wall times. |
| `profiling/results/pass2/*.prof`, `*_cumulative.txt`, `*_tottime.txt` | cProfile for Starry_Cityscape, Sunrise_Slopes, and Toad_Temple | Profiler-inflated attribution; native Numba time is not a separate cProfile child. |
| `profiling/results/pass2/io_timings.json` and writer/normalization profiles | Three writer examples and one normalization example | cProfile-inflated I/O attribution. |
| `profiling/results/pass2/graph_hotspots.json` | Three graph assemblies, direct component timings, and exact lookup-scan census | Read-only scratch harness; direct and cProfile runs are separate. |
| `profiling/results/pass2/output_scale.json` | Output and array-size census of the retained optimized dataset | Read-only inspection of the certified output root. |

### Rules for reading the numbers

- **Inclusive timers overlap.** `builder.build` contains `sampler.sample` and `clipping.get_result`; `sampler.sample` contains FPS and triangle-position sampling. A row marked “nested” must not be added to its parent.
- **Warm compute, cold I/O, and cProfile are different measurements.** The warm compute-only total is **86.896 s**. The earlier phase run's KCL loading was **5.912 s** cold/inclusive, whereas the warm compute-only sweep measured **0.540 s**. cProfile walls of **8.994 s**, **10.989 s**, and **7.484 s** for the three representative tracks are profiler-inflated, not replacement wall timings.
- **Scratch setup is not production I/O.** The normalization phase harness copied the complete output root into a scratch directory before measuring statistics and application. That **81.107 s** copy is reported only to explain the harness; it is not added to the pipeline's normal run time.
- **No baseline profiler rerun.** The old `profiling/pass1/profile_phases.py` path can rewrite timing artifacts and apply normalization to the original baseline root. It was not used for this pass.

## 3. Dataset and output workload

The retained optimized output contains the following exact census:

| Quantity | Count |
|---|---:|
| Tracks | **26** |
| Segments / slices | **4,147 / 4,147** |
| Saved convex cells | **8,294** |
| Empty segments | **13** |
| Segments with FPS applied | **4,131** |
| Segments hitting the candidate cap | **4,129** |
| KCL triangles | **245,628** |
| Candidate triangles returned by clipping lookup | **868,113** |
| Retained clipped pieces | **838,531** |
| Candidate points generated before FPS | **16,921,495** |
| Requested points before candidate capping | **6,307,010,870** |
| Final points | **8,462,611** |
| Clipping cache hits | **0** |
| Duplicate piece keys in the all-track component census | **0** |

The large difference between requested and generated points is intentional: the candidate cap prevents materializing billions of points. Changing `fps_candidate_cap`, `max_points`, or density would change the sampling product and is not treated as a free performance optimization in this review.

### Output size

| Output measure | Value |
|---|---:|
| Sum of files in the 26 optimized track directories | **321,409,812 bytes** (about **321.41 MB**) |
| `segments.npz` compressed bytes | **265,430,732 bytes** |
| `segments.npz` uncompressed array bytes | **357,473,392 bytes** |
| Compressed/uncompressed ratio | **1.347×** |
| `points_normalized` uncompressed bytes | **101,916,672 bytes** |

The point arrays are padded to `(segments, 2048, 3)` float32. Thus the normalized-array size is based on **4,147 × 2,048 × 3** slots, not just the 8,462,611 valid points. The writer stores `points`, `points_world`, and `points_normalized` as separate fixed-width arrays; normalization loads and rewrites the complete `segments.npz` archive.

Largest uncompressed `segments.npz` payloads are Sunrise_Slopes (**35.859 MB**), Starry_Cityscape (**28.618 MB**), Incendia_Castle (**26.722 MB**), Wuhu_Loop (**22.240 MB**), and Wuhu_Mountain (**20.948 MB**). Full per-track sizes are in `profiling/results/pass2/output_scale.json`.

## 4. Warm compute attribution

All values in this table are from the same warm 26-track compute-only sweep. Percentages use **86.896 s** as denominator.

| Phase | Seconds | % of compute | Relationship |
|---|---:|---:|---|
| `compute_track` total | **86.896** | **100.00%** | Headline wall total. |
| `PointCloudBuilder.build` | **77.650** | **89.36%** | Contains clipping and sampling. |
| `PointCloudSampler.sample` | **48.913** | **56.29%** | Nested in builder; contains FPS and triangle positions. |
| `SliceClipper.get_result` | **28.640** | **32.96%** | Nested in builder, outside sampler. |
| `farthest_point_sample_indices` | **30.510** | **35.11%** | Nested in sampler. |
| `_sample_triangle_positions` | **11.035** | **12.70%** | Nested in sampler. |
| Physical graph assembly | **4.626** | **5.32%** | Outside builder. |
| KCL loading | **0.540** | **0.62%** | Warm load; outside builder. |
| Physical subdivision | **0.451** | **0.52%** | Outside builder. |
| Other compute / uninstrumented residual | **≈3.629** | **≈4.18%** | Derived remainder, not a separate exclusive phase. |

The rows are deliberately **not additive**. Within the builder, clipping plus sampler account for **77.553 s**, leaving about **0.097 s** for builder-loop and uninstrumented work. Within sampler, FPS plus triangle positions account for **41.545 s**, leaving about **7.368 s** for area calculation, count allocation, random generation, concatenation, and other uninstrumented sampling work. These residuals are useful attribution, not precise exclusive timers.

Small warm stages also measured: checkpoint-graph loading **0.024 s**, race analysis **0.012 s**, and route enumeration **0.153 s**. They are part of the residual rather than additional time to add to the builder total.

## 5. Per-track warm compute profile

This table uses the same warm sweep as Section 4. Clipping and FPS are inclusive phase timings; sampler includes FPS and triangle positions. Assembly is outside the builder.

| Track | Compute | Clipping | Sampler | FPS | Assembly | Points |
|---|---:|---:|---:|---:|---:|---:|
| Sunrise_Slopes | 7.192 | 1.908 | 4.588 | 3.099 | 0.442 | 851,968 |
| Starry_Cityscape | 6.649 | 1.928 | 3.642 | 2.290 | 0.737 | 679,936 |
| The_Rabbit_Hole | 5.515 | 2.259 | 2.795 | 1.658 | 0.226 | 466,944 |
| Wuhu_Loop | 5.504 | 1.699 | 3.271 | 2.048 | 0.239 | 528,384 |
| Toad_Temple | 5.234 | 2.319 | 2.258 | 1.010 | 0.206 | 290,816 |
| Wuhu_Mountain | 5.102 | 1.628 | 2.986 | 1.950 | 0.213 | 497,664 |
| Coastal_Island | 4.666 | 1.425 | 2.904 | 2.022 | 0.199 | 391,168 |
| Wario_Lair | 4.276 | 1.422 | 2.307 | 1.293 | 0.228 | 444,416 |
| Incendia_Castle | 4.184 | 0.691 | 2.933 | 2.260 | 0.442 | 634,880 |
| Marble_Towers | 3.591 | 1.678 | 1.625 | 0.819 | 0.103 | 251,904 |
| Area_64 | 3.210 | 1.413 | 1.468 | 0.729 | 0.080 | 188,416 |
| Fiery_Factory_Fading_Frost | 3.183 | 1.054 | 1.798 | 1.054 | 0.143 | 288,768 |
| Secluded_Island | 2.987 | 1.386 | 1.302 | 0.552 | 0.075 | 165,888 |
| Garden_of_Dreams | 2.868 | 1.070 | 1.514 | 0.848 | 0.107 | 247,808 |
| Super_Marine_World | 2.740 | 1.051 | 1.463 | 0.738 | 0.084 | 217,296 |
| Varemi_Circle_Circuit | 2.739 | 0.434 | 2.030 | 1.607 | 0.233 | 464,896 |
| Captains_Shore | 2.730 | 1.157 | 1.294 | 0.694 | 0.081 | 194,560 |
| Dreamworld_Cloudway | 2.458 | 0.603 | 1.566 | 1.078 | 0.120 | 278,528 |
| Aura_Metropolis | 2.346 | 0.859 | 1.215 | 0.739 | 0.093 | 233,472 |
| Comet_Starway | 2.167 | 0.605 | 1.311 | 0.853 | 0.169 | 233,472 |
| Medieval_Castlegrounds | 1.855 | 0.676 | 0.954 | 0.556 | 0.056 | 157,696 |
| Fiery_Mountain | 1.642 | 0.199 | 1.260 | 1.064 | 0.128 | 299,008 |
| Ghost_Valley_6 | 1.428 | 0.422 | 0.804 | 0.527 | 0.090 | 151,914 |
| Grassland_Road | 0.997 | 0.284 | 0.595 | 0.372 | 0.058 | 102,400 |
| Pillarstone_Raceway | 0.892 | 0.210 | 0.604 | 0.414 | 0.047 | 130,777 |
| Lava_Rampage | 0.740 | 0.257 | 0.427 | 0.237 | 0.026 | 69,632 |

Two scaling regimes remain visible. Sunrise_Slopes, Incendia_Castle, Varemi_Circle_Circuit, and Fiery_Mountain are comparatively FPS-heavy. Toad_Temple, The_Rabbit_Hole, Marble_Towers, and Area_64 have proportionally larger clipping phases. These are inclusive-phase classifications, not exclusive operation counts.

## 6. Clipping deep dive

### All-track component census

This is a separate 26-track run with a compute total of **82.298 s**. Percentages below use that run's total; the rows are nested within `get_result` where indicated.

| Component | Calls | Seconds | % of component-run compute | Relationship |
|---|---:|---:|---:|---|
| `SliceClipper.get_result` | 4,147 | **27.108** | **32.94%** | Parent clipping phase. |
| `TriangleSpatialIndex.query` | 4,147 | **11.046** | **13.42%** | Nested in `get_result`. |
| `_build_clipped_pieces` | 4,137 | **13.632** | **16.56%** | Nested in `get_result`. |
| `_clip_slice_kernel` | 4,137 | **0.251** | **0.31%** | Native kernel, nested in `get_result`. |
| `_prepare_clip_cells` | 4,147 | **0.380** | **0.46%** | Nested in `get_result`. |

Within the **27.108 s** parent, the named query, piece-building, native-kernel, and cell-preparation components account for approximately **40.8%**, **50.3%**, **0.9%**, and **1.4%**, respectively. The remaining roughly **6.6%** is polygon/cell setup, array conversion, cache handling, and timer/other work. The native kernel is therefore not the remaining bottleneck; the Python wrapper around it is.

The kernel was called **4,137 times**, compared with **4,147** slice results; the other calls returned before the kernel. The census recorded **868,113 candidate triangles**, **838,531 raw pieces**, **838,531 retained pieces**, and **0 duplicate pieces**. This does not justify removing deduplication: the current dataset simply has no duplicate keys, while the output contract still requires the legacy deduplication behavior.

### Leaf attribution

The following values come from the five-track leaf harness. They are inclusive and instrumented; use them for relative attribution, not as replacement end-to-end timings.

| Track | Piece build | `_piece_key` | Key / build | Index query | Native kernel |
|---|---:|---:|---:|---:|---:|
| Starry_Cityscape | 1.021 s | 0.831 s | **81.4%** | 0.734 s | 0.021 s |
| Sunrise_Slopes | 1.061 s | 0.857 s | **80.8%** | 0.796 s | 0.023 s |
| Toad_Temple | 1.155 s | 0.939 s | **81.3%** | 0.953 s | 0.018 s |
| The_Rabbit_Hole | 0.959 s | 0.773 s | **80.6%** | 1.038 s | 0.020 s |
| Comet_Starway | 0.367 s | 0.307 s | **83.5%** | 0.221 s | 0.006 s |

The leaf harness also shows why per-piece instrumentation is not a free headline measurement: it adds timers to every key and changes the inclusive totals. The robust conclusion is the consistent fraction and the all-track native-kernel versus wrapper split.

### Clipping implications

- Preserve the exact scalar arithmetic, edge-length division, fan order, area threshold, and legacy `_piece_key` behavior. The first pass explicitly rejected `math.hypot`/`math.dist`, reciprocal multiplication, and the old dedup tolerance formula because they broke exactness.
- If further work is authorized, the first candidates are the **spatial-index query** and **Python piece/key construction**, not another rewrite of the native clipping arithmetic.
- Any change to deduplication or object construction needs fresh randomized and all-26 exact comparisons. Zero duplicates in this dataset is not a proof that deduplication is unnecessary for other inputs.

## 7. FPS and sampling deep dive

The warm sweep measured **30.510 s** in FPS and **11.035 s** in triangle-position generation, both nested in the **48.913 s** sampler phase. A separate component run provides a more detailed FPS split:

| FPS component | Calls | Seconds | % of component-run compute |
|---|---:|---:|---:|
| `farthest_point_sample_indices` | 4,131 | **29.568** | **35.93%** |
| `_fps_buckets` | 4,131 | **5.577** | **6.78%** |
| `_fps_numba_pruned` | 4,131 | **23.797** | **28.92%** |

The bucket and kernel rows are nested inside the FPS parent; the small remainder is array conversion and other FPS wrapper work. The current configuration uses finite 3D XYZ candidates, so the pruned 3D path is the relevant optimized path. The 2D XZ path uses the fused kernel; the legacy fallback remains available for unsupported dimensions and non-finite values.

Focused warm runs show why a single dataset-wide hotspot label is insufficient:

| Track | Total compute | Sampler | FPS | Clipping | FPS buckets | Pruned kernel |
|---|---:|---:|---:|---:|---:|---:|
| Starry_Cityscape | 7.062 s | 3.713 s | 2.372 s | 2.005 s | 0.507 s | 1.846 s |
| Sunrise_Slopes | 8.227 s | 5.222 s | 3.536 s | 2.262 s | 0.621 s | 2.891 s |
| Toad_Temple | 4.927 s | 2.176 s | 0.977 s | 2.238 s | 0.192 s | 0.775 s |
| The_Rabbit_Hole | 5.191 s | 2.687 s | 1.614 s | 2.053 s | 0.301 s | 1.300 s |
| Comet_Starway | 2.292 s | 1.400 s | 0.924 s | 0.717 s | 0.170 s | 0.747 s |

These are separate warm runs, so their values should not be added to the 26-track table. The pattern is consistent: FPS and Python clipping wrapper work dominate different tracks, while the native clipping kernel remains small.

The candidate-pool configuration is important context. **4,129 of 4,147 segments** hit the 4,096-candidate cap, and **4,131** segments applied FPS. The final dataset has 8,462,611 points from 16,921,495 generated candidates. Reducing the cap could reduce FPS work, but it changes which points are sampled and must be treated as a scientific/data decision, not silently bundled with a performance patch.

## 8. Graph assembly and other compute

Warm graph assembly took **4.626 s**, about **5.32%** of compute. It is much smaller than the builder, but one track exposes a clear algorithmic hotspot.

| Track | Direct assembly wall | cProfile assembly cumulative | Item-box assignment | Canonical frames | Edge lookup entries | Forward route specs | Exact full-lookup scans | cProfile `make_edge` cumulative |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Starry_Cityscape | 0.611 s | 1.038 s | 0.172 s | 0.062 s | 2,862 | 2,790 | **7,984,980 entries** | 0.330 s |
| Sunrise_Slopes | 0.447 s | 0.766 s | 0.346 s | 0.081 s | 417 | 416 | **173,472 entries** | 0.020 s |
| Toad_Temple | 0.162 s | 0.274 s | 0.083 s | 0.026 s | 282 | 142 | **40,044 entries** | 0.0067 s |

The direct assembly and cProfile columns are separate runs; cProfile values are inflated. The scan count is an exact operation census: each forward `make_edge` call filters the complete `edge_lookup` once per route ID, while reverse calls pass `route_occurrences_override` and skip that loop. Starry_Cityscape's multiple routes make this particularly expensive.

Item-box assignment is a secondary cost, not the main assembly hotspot. Direct setup/containment measurements were **0.063/0.110 s** on Starry_Cityscape, **0.108/0.239 s** on Sunrise_Slopes, and **0.026/0.058 s** on Toad_Temple. Canonical-frame, quad-width, and cell-setup measurements were also small relative to Starry_Cityscape's repeated lookup scans.

A concrete follow-up candidate is to use an occurrence index keyed by route/source/target/closure instead of rescanning the full dictionary in `make_edge`. The assembly code already constructs an `occurrences_by_link_route` mapping, so this is an investigation target rather than an unexplored design. It was **not implemented or benchmarked in this pass**. Any such change must preserve occurrence ordering, closure flags, route metadata, and exact serialized output.

## 9. Writer, compression, and normalization

### Writer

The 26-track phase harness measured **20.973 s** in `DatasetWriter.write`, about **0.807 s per track** on average. The following cProfile samples identify what is inside that cost:

| Track | Profiled writer wall | zlib `compress` | Compression / wall | Uncompressed `segments.npz` arrays |
|---|---:|---:|---:|---:|
| Comet_Starway | 0.603 s | 0.382 s | **63.3%** | 7.025 MB |
| Starry_Cityscape | 1.680 s | 1.178 s | **70.1%** | 20.459 MB |
| Sunrise_Slopes | 1.751 s | 1.343 s | **76.7%** | 25.636 MB |

Each track write uses three compressed NPZ archives (`segments.npz`, `course_mesh.npz`, and graph output). Contract validation and JSON encoding are visible but secondary in these samples. These are cProfile-inflated attribution measurements; the 20.973 s phase total is the low-overhead headline.

### Normalization

The full scratch normalization pass measured **1.827 s** for statistics and **27.549 s** for application. A separate read-only statistics check on the retained optimized root took **2.043 s**, and a one-track Comet_Starway application profile took **0.885 s** profiled wall time. In that one-track profile:

- zlib compression: **0.540 s** (about **61.0%** of the profiled application);
- zlib decompression: **0.050 s**;
- graph normalization: **0.058 s** cumulative;
- auxiliary `copy2` operations: **0.042 s** cumulative.

Normalization reads all arrays from `segments.npz`, constructs `points_normalized`, and writes the complete archive again; it also rewrites graph output. This explains why normalization remains expensive after compute optimization. The **81.107 s** full-root scratch copy in the phase harness is deliberately excluded from these pipeline costs.

### I/O implications

The safest investigation targets are avoiding a second full compression cycle or reducing compression cost for working outputs. Any such change must preserve the output schema, subset-normalization semantics, transactional behavior, and exact data comparisons. Lower compression or uncompressed working files trade CPU for disk and should be evaluated on fresh output roots, not by overwriting the certified dataset.

## 10. Prioritized follow-up investigation

These are investigation priorities, not claimed savings or implemented changes.

1. **Preserve the certified FPS and clipping kernels.** Do not reopen `fastmath`, parallel `prange`, or the rejected clipping arithmetic. The first-pass exactness evidence remains the acceptance gate.
2. **Remove repeated graph lookup scans if further compute work is desired.** The Starry_Cityscape census makes this a concrete target. Use the existing occurrence mapping where appropriate, then compare all 26 tracks exactly. The total warm assembly budget is only **4.626 s**, so do not promise an end-to-end win larger than that budget without measurement.
3. **Profile Python clipping wrapper alternatives.** Spatial-index query (**11.046 s**) and piece construction (**13.632 s**) are much larger than the native kernel (**0.251 s**) in the component run. Piece-key/object construction and query filtering are the first places to test, with exact dedup and arithmetic checks.
4. **Profile FPS bucket construction separately from the pruned kernel.** Bucket setup was **5.577 s** of the **29.568 s** component-run FPS time. Any optimization must retain deterministic tie breaking and the exact selected-index sequence.
5. **Evaluate writer/normalization compression as a separate workstream.** Writer and normalization together are now a significant fraction of the remaining wall time. Test fusing normalization into writing or changing working-output compression only with fresh roots and full output validation.
6. **Treat sampling-cap changes as a separate product decision.** A lower candidate cap can remove FPS work, but it changes the generated point set and is not a semantics-preserving optimization.

## 11. Validation, retained outputs, and artifact index

### Validation status

- Fresh post-profiling regression result: **86 tests run, OK, 1 skipped** (`profiling/results/pass2/unit_tests_final.log`).
- Earlier strict all-26 in-memory and serialized verification: **26/26 exact**, with zero clipping/point differences.
- Earlier real-call FPS verification: **8,262 checks, 0 mismatches**.
- Earlier full legacy/optimized output comparisons: **0 differences** after excluding only output-path metadata.
- Retained optimized dataset: `output/pipeline_output_optimized_26/` (26 track directories).
- Retained original baseline: `output/pipeline_output_physical_26_next/` (26 track directories). Its root normalization metadata was altered by an earlier profiling invocation; per-track comparisons were used successfully. Do not rerun the old baseline phase harness against it.

The known unresolved `metric="xz"` fallback issue for inputs with fewer than three columns remains outside this profiling pass; no production fix was made.

### New scratch artifacts from this pass

- `profile_pass2_clip_all.py` — all-track clipping/FPS component and duplicate census.
- `profiling/results/pass2/clip_all_timings.json`, `profiling/results/pass2/clip_all.log` — component timings and exact piece counts.
- `profile_pass2_io.py` — writer and normalization internals on scratch output.
- `profiling/results/pass2/io_timings.json`, `profiling/results/pass2/io.log`, and writer/normalization `.prof`/text reports.
- `profile_pass2_graph_hotspots.py` — read-only graph component and lookup-scan census.
- `profiling/results/pass2/graph_hotspots.json`, `profiling/results/pass2/graph_hotspots.log` — graph measurements.
- `profiling/results/pass2/output_scale.json` — output counts and array/file sizes.
- `profiling/results/pass2/unit_tests_final.log` — fresh regression result.

Earlier pass-two artifacts remain available under `profiling/results/pass2/`: `phase_timings.json`, `warm_phase_timings.json`, `focused_timings.json`, `leaf_timings.json`, the three cProfile sets, and their logs. The first-pass report remains `docs/optimization_results.md`; the historical pre-optimization review remains `docs/pipeline_performance_review.md`.
