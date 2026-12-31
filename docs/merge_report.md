# Merge report: `perf` + `subdiv` → `main`

Date: 2026-12-31 · Repo: https://github.com/BARALLL/temp-kgt-data-pipeline
Local clone now rooted at `/home/user` (repo contents flattened out of `temp-kgt-data-pipeline/`).

## Result

`main` = `62c4c63` (4 commits ahead of `origin/main`, **not pushed**)

```
*   62c4c63 merge: subdiv (continuous physical subdivision) into main
|\
| * e33a634 fix: subdiv
* |   0aaeccc merge: perf (optimized clipping + FPS kernels) into main
|\ \
| * | b206380 fix: pointclould builder optimization
| |/
* | e6edd28 fix: added orbitcontrols.js
* | 4da3ab9 feat: viz
|/
* 2547c7f fix: gitignore + mod folders
```

Both merges used `--no-ff` (explicit merge commits, branch history preserved).

## Conflicts

**None.** Both branches fork from the same commit `2547c7f` and touch disjoint code:

| branch | code touched |
|---|---|
| `perf` | `track_pipeline/clipping.py`, `track_pipeline/sampling.py`, `code/tests/test_optimized_kernels.py`, `code/verify_optimizations.py`, profiler scripts |
| `subdiv` | `track_pipeline/physical_subdivision.py`, `physical_graph.py`, `route_analysis.py`, `route_enumeration.py`, `semantic_qa.py`, `pipeline.py`, 3 test files |

Only apparent overlap was `viz/vendor/three/OrbitControls.js`, which both branches add — byte-identical
(MD5 `fb493b16…`), so git merged it as a no-op.

## Verification performed

Real 26-track inputs were built from the downloaded SZS set first
(`inputs/szs/` → `inputs/kcl_output_26/` + `inputs/out_26.jsonl`),
so every check below runs on actual data, not synthetic fixtures.

| check | result |
|---|---|
| Unit suite, `main` before merge | 75 tests, 2 errors (missing `inputs/out_26.jsonl` fixture) |
| Unit suite, merged | **92 tests, 0 failures, 0 errors** (75 + 11 `perf` + 6 `subdiv`) |
| `code/verify_optimizations.py` | 5 tracks, `clip_diff=0.0`, `point_diff=0.0`, 0 failed |
| Full 26-track run, optimized kernels | 48 s, 6,543,360 points, no track failures |
| Full 26-track run, `TRACK_PIPELINE_CLIP/FPS=legacy` | 2 m 20 s, same counts |
| **Optimized vs legacy output diff** | **288/288 files byte-identical** after normalizing output-root paths → kernels are exact, ≈2.9× faster |
| Subset run + `--normalization-root` | works; per-track output byte-identical to the full run |
| `track_pipeline.qa --validate-contract --require-schema-metadata --validate-semantics` | `qa_ok: true`, 0 outside points, no errors |
| `viz/server.py` smoke test (from `main`) | `/`, `app.js`, `OrbitControls.js`, `/api/detail`, `/api/points.bin`, `/api/steps`, `/api/checkpoints` all HTTP 200 on merged-pipeline output |

Only QA note: `The_Rabbit_Hole` — 12 physical segments have no collision samples
(present in the track's KCL data; reported as a warning, not an error).

## Workspace layout after the move

```
/home/user/                     ← repo root (git)
├── README.md                   ← repo map + quick start
├── code/                       ← pipeline package, parsers, tests
├── contracts/                  ← output schema + validator
├── viz/                        ← standalone viewer + server (+ README)
├── inputs/
│   ├── szs/                    ← 26 .szs (canonical per viz/server.py) + download_manifest.json
│   ├── szs_26 -> szs           ← symlink, so code/download_tracks_26.py + validate_archives_26.py work
│   ├── kcl_output_26/          ← 26 extracted course.kcl NPZ (12 MB), built by code/kcl_parser
│   └── out_26.jsonl            ← 26 KMP records, 1886 checkpoints (built by code/kmp_parser)
├── output/                     ← pipeline output roots
├── profiling/                  ← profilers, microbenchmarks, checks, captured results
├── docs/                       ← performance reviews, optimization results, this report
├── uploads/tracks_to_download.txt
└── szs_download/               ← kept tooling/records (untracked)
    ├── download_tracks.py  szs_manifest.csv  szs_manifest.json  filename_mapping.txt
```

Note: `inputs/szs` vs `inputs/szs_26` is inconsistent **in the repo itself** —
`viz/server.py` reads `inputs/szs`, while `download_tracks_26.py` /
`validate_archives_26.py` read `inputs/szs_26`. Real directory is `inputs/szs`
(also matches the requested move); the `szs_26` symlink satisfies the scripts.

## Not done

- `git push` — no credentials in this environment. Run `git push origin main` from `/home/user`.
- Nothing was deleted from either branch; all of `perf`'s profiler scripts and
  `subdiv`'s test/README changes are kept as-is.
