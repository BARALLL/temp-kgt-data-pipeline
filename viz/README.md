# Visualization (standalone consumer of pipeline outputs)

A WebGL viewer for a saved track directory. It reads the pipeline's output files
(`segments.npz`, `graph_*.jsonl`, `course_mesh.npz`, `metadata.json`, …) and renders the
sampled point cloud, the course mesh and the graph. It is **not** part of the data
pipeline: `track_pipeline` imports nothing from here and writes no preview assets.

```
viz/
├── server.py              HTTP backend (standard library only) + static file server
├── static/                index.html, app.js, profile.js, shaders.js, styles.css, util.js
└── vendor/three/          three.js module + OrbitControls (vendored, no CDN needed)
```

## Run

```bash
python3 viz/server.py --host 0.0.0.0 --port 5173    # defaults: 0.0.0.0:5173
```

## Datasets it discovers

| source | location |
|---|---|
| `baseline` | `output/pipeline_output_physical_26_next/<Track>/` (must contain `track.json`) |
| `custom` | `viz_data/custom/<Track>/` |
| `recompute` | `viz_data/recompute/<job_id>/<Track>/` (produced in-app) |

`viz_data/` is generated at runtime and git-ignored.

## API

- `GET /api/health` → `{ok, root}`
- `GET /api/tracks` → registered datasets (`dataset_id`, `track`, `source`, summary counts)
- `GET /api/jobs/<job_id>` → status of a recompute job
- dataset-scoped, all taking `?dataset=<dataset_id>`:
  `GET /api/detail`, `/api/points.bin`, `/api/mesh.bin`, `/api/checkpoints`, `/api/steps`,
  `/api/config`, `/api/diff`
- `POST /api/recompute` → re-run the pipeline for one track from `inputs/kcl_output_26`
  and `inputs/out_26.jsonl`
- `POST /api/upload-szs` → upload a `.szs` and process it

Inputs used for recompute/upload come from `inputs/szs`, `inputs/kcl_output_26` and
`inputs/out_26.jsonl`; see the repository `README.md` for how those are built.
