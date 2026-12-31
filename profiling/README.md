# Profiling and performance tooling

Everything here was used to find and verify the performance work described in
`docs/pipeline_performance_review.md`, `docs/pipeline_performance_review_pass2.md`
and `docs/optimization_results.md`. This directory is tooling only — the pipeline
itself is in `code/track_pipeline/`.

```
pass1/    whole-pipeline timing drivers (first review pass)
pass2/    second-pass drivers: focused, warm, clip-all, IO, graph hotspots, leaves
kernels/  microbenchmarks of the clipping/FPS kernels + the equivalence-verified
          benchmark driver
checks/   dropout/equivalence diagnostics: FPS and clipping exactness, full-output diff
results/  captured profile output that is committed (tottime/cumulative tables,
          hot-loop capture, summary table)
```

## Running them

Scripts import `track_pipeline` and therefore need the repo root on the path, and
they read the 26-track inputs from `inputs/`:

```bash
cd /home/user                                     # repo root
PYTHONPATH=code:. python3 profiling/pass1/profile_phases.py
PYTHONPATH=code:. python3 profiling/pass2/profile_pass2_focused.py
PYTHONPATH=code:. python3 profiling/kernels/benchmark_optimized.py --repeat 2
PYTHONPATH=code:. python3 profiling/checks/compare_full_outputs.py OLD_ROOT NEW_ROOT
```

`profiling/kernels/bench_fps*.py` and `profiling/checks/verify_fps*.py` import sibling
modules from `profiling/kernels/`, so add that directory to `PYTHONPATH` when running
them from elsewhere — or run them as scripts, which handles it internally.

Most scripts also assume the repository lives at `/home/user` (absolute input/output
paths). If you move the repo, update those constants — grep for `/home/user`.

## Where output goes

Drivers write their capture files to `profiling/results/` (`pass2/` for the second-pass
drivers). Only the small, review-relevant `.txt` captures are committed; the `.json`
timings and `.log`/`.prof` captures are regenerated on demand and stay untracked.

## Notes

- The committed results in `results/` and `results/pass2/` were captured on a 2-vCPU
  host, so absolute seconds are host-specific; use the ratios.
- Numba JIT time is invisible to `cProfile` — it shows up as `tottime` on the Python
  caller (`farthest_point_sample_indices`), which the pass-1 review explains.
- Kernel comparison scripts still use the pre-optimization names; `sampling.py` keeps
  `_fps_numba` as a compatibility alias of `_fps_numba_legacy`, so they import cleanly.
