# Optimization implementation and validation

**Date:** 2026-12-31  
**Scope:** the two measured hotspots in `code/track_pipeline`: triangle/prism clipping and exact farthest-point sampling (FPS).  
**Dataset:** all 26 tracks in `inputs/kcl_output_26` and `inputs/out_26.jsonl`, using the same configuration as the completed physical-pipeline run.

## Result

Both hotspots are now optimized in production code, while the original implementations remain available as explicit reference paths.

- **Exact FPS:** fused Numba kernel plus exact spatial-bucket pruning.  
  **Default `auto`:** pruned for finite 3D XYZ input, fused for finite 2D XZ input, and legacy fallback for unsupported dimensions or non-finite input.
- **Clipping:** precomputed oriented cell edges and a scalar/Numba Sutherland–Hodgman kernel.  
  **Default `auto`:** Numba when available, otherwise the scalar-float fallback.
- **Reference implementations:** `_fps_numba_legacy` (also aliased as `_fps_numba`), `_fps_python_legacy`, and `SliceClipper.get_result_legacy` are retained.
- **Final full-dataset result:** 26/26 tracks exact in memory and in serialized track outputs; the fresh complete legacy and optimized output roots also compare with **0 differences** after ignoring only output-path metadata.

## Implemented approaches

### 1. Exact FPS

The original three-pass Numba kernel is preserved unchanged as `_fps_numba_legacy` (with the backwards-compatible `_fps_numba` alias).  The optimized paths are:

1. **Fused kernel:** combines distance updating, selected-point invalidation, and argmax tracking into one pass per selection while preserving the legacy floating-point operation order and first-index tie rule.
2. **Bucket-pruned kernel:** builds a 4×4×4 spatial grid with per-bucket bounding boxes and current maximum nearest-distance.  A bucket is skipped only when its exact AABB lower bound is conservatively greater than that maximum.  Bucket maxima and smallest-original-index tie breaks are maintained so the selected index sequence remains the legacy sequence.
3. **Safe fallback:** non-finite values and dimensions outside the pipeline's 2D/3D metrics use the legacy kernel rather than risking different NaN/Inf behavior.

`fastmath` and parallel `prange` were evaluated but not adopted: `fastmath` changes floating-point semantics, and the measured parallel version was slower on this 2-CPU workload.  KD-tree/QuickFPS-style approaches were considered during the approach survey, but exact ordered agreement with the legacy seed, floating-point arithmetic, and tie rule is the contract here; the local bucket-pruned implementation provides that agreement without a new dependency.

Select with the API argument `implementation="legacy"|"fused"|"pruned"|"auto"` or:

```bash
export TRACK_PIPELINE_FPS=legacy   # reference
# export TRACK_PIPELINE_FPS=pruned # optimized 3D default
# export TRACK_PIPELINE_FPS=fused  # optimized 2D/default fallback
```

### 2. Clipping

`SliceClipper.get_result_legacy` is the preserved original implementation.  The optimized path:

- orients each convex cell once per slice instead of repeating signed-area/orientation work for every triangle;
- precomputes XZ edge coefficients and edge lengths once per slice;
- executes scalar-float Python or a Numba kernel over all candidate triangles and cells;
- retains the legacy fan triangulation order, area thresholds, piece deduplication key, warnings, and result contract.

Exactness-sensitive arithmetic was matched to the legacy path: edge lengths use the same `np.linalg.norm` values, signed distances divide by edge length rather than multiply by a reciprocal, and deduplication uses the legacy bounded epsilon.

Select with `implementation="legacy"|"scalar"|"numba"|"auto"` or:

```bash
export TRACK_PIPELINE_CLIP=legacy  # reference
# export TRACK_PIPELINE_CLIP=numba # optimized default when available
# export TRACK_PIPELINE_CLIP=scalar # NumPy-only fallback
```

## Validation evidence

| Check | Result |
|---|---|
| Unit/regression suite | **86 tests run: OK (1 existing skip)** (`profiling/results/unit_tests_final.log`) |
| Real FPS inputs | **4,131 calls captured; 8,262 fused/pruned comparisons; 0 mismatches** (`profiling/results/fps_only_final.log`) |
| Randomized FPS equivalence | **1,640 cases × 3 optimized selections; 0 mismatches** (`profiling/results/fps_random_equivalence.log`) |
| Randomized clipping equivalence | **2,400 scalar/Numba kernel comparisons; 0 failures** (`profiling/results/clip_random_equivalence.log`) |
| Full 26-track in-memory + serialized comparison | **26 exact, 0 failed; maximum clipping/point differences 0** (`profiling/results/verify_26_exact.log`) |
| Fresh complete legacy vs optimized output roots | **0 differences** (`profiling/results/full_output_comparison.log`) |
| Original 26 track directories vs fresh legacy and optimized outputs | **0 differences in both comparisons** (`profiling/results/original_track_data_comparison.log`) |
| Full pipeline summaries | Both runs: **26 tracks, 8,462,611 points, `errors: []`** |

The exact comparison defaults to `atol=0`; NaNs compare equal.  Output-path fields such as `output_dir`, `statistics_root`, and `segments_file` are the only metadata excluded when comparing different output roots.  The original baseline's root `normalization.json` was overwritten by an earlier one-track profiling invocation, so the clean complete-root comparison uses the freshly generated legacy root; all original per-track data directories were also compared directly and matched.

## Performance

### Warmed sequential compute benchmark

Five representative tracks, two repetitions each, with JIT kernels warmed before timing.  Every run in this benchmark was checked for exact in-memory equality.

| Track | Legacy compute (s) | Optimized compute (s) | Speedup |
|---|---:|---:|---:|
| Lava_Rampage | 3.464 | 0.622 | 5.57× |
| Comet_Starway | 9.011 | 1.838 | 4.90× |
| Marble_Towers | 21.169 | 3.516 | 6.02× |
| Sunrise_Slopes | 33.247 | 7.451 | 4.46× |
| The_Rabbit_Hole | 30.115 | 5.119 | 5.88× |
| **Five-track total (mean of repeats)** | **97.006** | **18.545** | **5.23×** |

Instrumented phase totals over the same five-track mean:

| Phase | Legacy (s) | Optimized (s) | Speedup |
|---|---:|---:|---:|
| Clipping | 64.347 | 6.513 | 9.88× |
| FPS | 27.207 | 6.584 | 4.13× |

Raw rows are in `profiling/results/optimized_benchmark.json`; the reproducible driver is `profiling/kernels/benchmark_optimized.py`.

### Complete 26-track CLI runs

Both complete runs used `--workers 2`, the original target/configuration flags, writer, and normalization post-pass.

| Run | Wall time (approx.) |
|---|---:|
| Legacy reference | **256.2 s** |
| Optimized | **83.8 s** |
| **Wall-clock speedup** | **3.06×** |

These wall times include compression and normalization, so they are lower than the sequential compute-only speedup.  Timing evidence is in `profiling/results/full_run_timings.json`; logs are `profiling/results/full_legacy.log` and `profiling/results/full_optimized.log`.

## Reproduction

```bash
cd /home/user
export PYTHONPATH=/home/user/code:/home/user

# Unit tests
python3 -m unittest discover -s code/tests -q

# Exact 26-track in-memory and serialized comparison (writes two scratch roots)
python3 code/verify_optimizations.py --all \
  --write-dirs /tmp/track_legacy /tmp/track_optimized

# Real FPS calls only
python3 code/verify_optimizations.py --fps-only

# Warmed representative benchmark
python3 profiling/kernels/benchmark_optimized.py --repeat 2
```

To reproduce the complete optimized output:

```bash
TRACK_PIPELINE_CLIP=auto TRACK_PIPELINE_FPS=auto \
PYTHONPATH=/home/user/code:/home/user \
python3 -m track_pipeline run \
  --kcl-dir inputs/kcl_output_26 --kmp inputs/out_26.jsonl \
  --output output/pipeline_output_optimized_26 --workers 2 \
  --target-length 36 --canonical-origin segment_centroid \
  --primary-checkpoint nearest --normalization uniform --reverse-edges
```

The final optimized dataset is available at `output/pipeline_output_optimized_26`.  The original baseline remains at `output/pipeline_output_physical_26_next`.

## Artifacts

- `code/track_pipeline/sampling.py` — legacy, fused, and pruned FPS implementations.
- `code/track_pipeline/clipping.py` — legacy reference plus scalar/Numba clipping.
- `code/verify_optimizations.py` — exact equivalence harness.
- `code/tests/test_optimized_kernels.py` — regression tests for both optimized paths.
- `profiling/results/verify_26_exact.log`, `profiling/results/fps_only_final.log` — full exactness results.
- `profiling/results/optimized_benchmark.json`, `profiling/results/full_run_timings.json` — performance data.
- `profiling/results/full_output_comparison.log`, `profiling/results/original_track_data_comparison.log` — complete-output comparisons.
- `docs/pipeline_performance_review.md` — original in-depth profiling baseline and approach survey.
