# MKW track data pipeline

This package converts an extracted MKW `course.kcl` and KMP checkpoint record
into continuous checkpoint-corridor segments, area-weighted point clouds,
canonical local frames, normalized dataset arrays, and graph nodes/edges.
It prepares data for L1G/L1GC; **neither model is pretrained here**.

**Rendering is not part of this package.** HTML, PNG, Plotly/WebGL, dashboards,
and preview serving live in the top-level `visualization/` package. The data
pipeline has no visualization imports and writes no preview assets.

## Workspace layout

- `inputs/`: raw SZS tracks, extracted KCL NPZs, KMP JSONL records, and the
  download list.
- `code/`: `track_pipeline`, KCL/KMP parsers, data regression tests, original
  utilities, and data requirements.
- `contracts/`: neutral schema and executable validator, independent of the
  pipeline package.
- `visualization/`: standalone renderer and preview tools for saved outputs.
- `output/pipeline_output_physical_26_fixed/`: certified regenerated 26-track
  physical-graph/race-metadata output and its QA report.
- `output/pipeline_output_physical_26/`: preserved legacy 26-track physical output.
  Use a separate output root for any new run; do not overwrite either retained root.

Run Python module commands from `/home/user` with `PYTHONPATH=code`.

## Run

```bash
PYTHONPATH=code python3 -m track_pipeline run \
  --kcl-dir inputs/kcl_output_26 --kmp inputs/out_26.jsonl \
  --output output/pipeline_output_physical_26_next --workers 4 \
  --target-length 36 --canonical-origin segment_centroid \
  --primary-checkpoint nearest --normalization uniform --reverse-edges
```

The run writes raw canonical data and graph outputs, then performs a
dataset-wide normalization post-pass. Statistics and application scopes are
separate: a subset run rewrites only its selected tracks but reads moments from
the complete source root. Use a separate `--output` root to preserve retained
outputs. There are deliberately no `--no-html`, `--no-png`, or `--webgl-html`
options; use `visualization/` for those assets.

Useful options:

```bash
# One track, with statistics from the complete certified dataset. Only Comet is
# rewritten in /tmp/comet; the source root supplies the dataset-wide moments.
PYTHONPATH=code python3 -m track_pipeline run --track Comet_Starway \
  --kcl-dir inputs/kcl_output_26 --kmp inputs/out_26.jsonl \
  --output /tmp/comet --normalization-root output/pipeline_output_physical_26_fixed

# Exact density sampling before FPS (can be expensive for large clouds)
PYTHONPATH=code python3 -m track_pipeline run --fps-candidate-cap 0

# Retain valid prisms not referenced by the KCL octree
PYTHONPATH=code python3 -m track_pipeline run --no-octree-filter

# Alternative canonical-frame and normalization choices
PYTHONPATH=code python3 -m track_pipeline run \
  --canonical-origin segment_centroid --primary-checkpoint nearest \
  --normalization per_axis --no-reverse-edges
```

The CLI's legacy defaults still name `inputs/kcl_output`, `inputs/out.jsonl`,
and `output/pipeline_output_final` as compatibility placeholders; those output
roots are not retained datasets. For the current 26-track run, pass the explicit
paths shown above. Always use a separate output root for new configuration runs.

To normalize an existing output root without rerunning geometry processing:

```bash
# Use a disposable copy/root for a normalization experiment; retained outputs
# are not rewritten by this documentation example.
PYTHONPATH=code python3 -m track_pipeline normalize \
  --output /tmp/track_pipeline_normalized --mode uniform
```

Validate both the neutral structural contract and the physical/race semantics
with:

```bash
PYTHONPATH=code python3 -m track_pipeline.qa \
  --output output/pipeline_output_physical_26_fixed \
  --validate-contract --require-schema-metadata --validate-semantics
```

For computation without file output, use `TrackPipeline.compute_track()`, which
returns an in-memory `TrackResult` and creates no output directory. Pass that
result to `DatasetWriter.write(result, output_dir)` to serialize it. The
writer stamps `metadata.json` and `track.json` with the version of
`contracts/track_output.schema.json`. The retained unversioned dataset uses the
current field layout, so schema metadata is optional for that dataset. The
writer also runs the neutral validator from `contracts.validator` before
returning. Normalization has two public stages: call
`track_pipeline.normalization_stats.compute_normalization_stats()` to collect
read-only source moments, then pass the resulting stats and source track list
to `track_pipeline.normalization.apply_normalization()` for the desired outputs.

## Configuration

The main values are in `config.py` and are also available as CLI options where
practical:

- `target_length_m`: desired midline cut spacing, currently 36 m by default.
- `units_per_meter`: raw KCL/KMP units per metre, initially 100. This is a
  configurable input convention, not a claim that every custom track uses the
  same authoring scale.
- `sample_density_per_m2`: requested area density, initially 100 points/m².
- `max_points`: final FPS cap per segment, initially 2048; 0 disables FPS.
- `fps_candidate_cap`: area-weighted candidate pool limit before FPS, initially
  4096; 0 means generate the full requested density and then FPS.
- `force_cut_at_splits` / `force_cut_at_merges`: hard boundaries at checkpoint
  graph branches/merges.
- `use_octree_prisms`: use game-reachable KCL prism records when an octree index
  is available.
- `canonical_origin_mode`: `segment_centroid` (default; 3D sampled-point
  centroid) or `checkpoint` (checkpoint midpoint at Y=0).
- `primary_checkpoint_mode`: `nearest` (default; closest checkpoint boundary
  on either side of the segment midpoint, with ties going to the earlier
  checkpoint) or `before` (checkpoint at or just before the midpoint).
- `normalization_mode`: `uniform` (default) or `per_axis`; computed by the
  dataset post-pass.
- `add_reverse_edges`: add reverse message-passing edges. Default is true;
  use `--no-reverse-edges` to disable them.

Visualization-only display limits and output flags are not data configuration;
they belong to `visualization/config.py`.

## Geometry behavior

- The KMP start position is projected onto the selected checkpoint midline edge;
  the projection distance is retained in `Route.start_distance_m`. If that start
  is on a branch outside the primary CP0 lap loop, the active race route folds the
  approach into the route and uses `approach_then_lap`; legacy callers may emit an
  explicit open `start_approach`, which uses linear route progress. An approach is
  not an open lap, and no geometry is invented for missing source collision.
- Physical geometry is segmented once over the retained, unique KMP quads. The
  walk starts at the projected KMP start (`start_mode="kmp"`) or CP0
  (`start_mode="lap_counter"`), follows one loop for a looping track or an
  open start-to-finish walk for a non-looping track, and never copies geometry
  for race laps. Explicit race/reset return links are excluded from this
  physical geometry.
- Cuts are parameterized along continuous midline distance. Ordinary checkpoint
  borders do not reset the current segment: target-length accumulation continues
  across them. Short pieces occur only at the selected origin, an enabled
  split/merge boundary, or the final piece of a physical walk.
- A segment is a list of `(quad_index, t_start, t_end)` slices. Cut lines are
  interpolated between checkpoint left/right endpoints.
- Split and merge vertices can force a boundary when their respective flags are
  enabled. Alternative routes and laps reuse the same physical intervals. Route
  occurrences retain the exact portion of a continuous segment they traverse,
  so a partial approach/lap occurrence does not charge the whole segment to the
  route. A one-node physical loop uses an explicit self-link rather than
  duplicating its terrain. Links marked `route_only` are retained for route
  occurrence validation but excluded from physical topology and cycle counts.
- Clipping is against vertical XZ prisms, preserving full triangle height and
  every enabled KCL collision type. No normal vectors are generated. Half-plane
  tolerances are distances in metres, not cross-product areas.
- Concave cells are triangulated without filling their convex hull. The pure
  Python path handles simple concave polygons and bow-tie checkpoint quads;
  Shapely is optional for general polygon repair/constrained triangulation.
  Shapely-specific operations are isolated in `geometry_backend.py`, while
  `geometry.py` retains the dependency-free fallback and public geometry API.
  Unsupported invalid polygons emit a warning and are rejected explicitly;
  `buffer(0)` is not used as a silent repair fallback. The exact convex cells
  used for clipping are saved in each slice's `cells`
  field for display clients.
- KCL prism records not referenced by the octree can be stale data. The default
  octree filter excludes them; disable it only when deliberately processing the
  complete raw prism table.

## Sampling semantics

`PointCloudSampler` first allocates samples proportionally to clipped triangle
area. It records three distinct counts in `segments.jsonl`:

- `expected_points`: rounded `area_m2 * requested_density_per_m2`.
- `candidate_points`: points actually generated before FPS.
- `n_points`: points retained after the FPS cap.

With the default candidate cap, a large cloud can therefore have
`candidate_cap_applied=true`: this is an efficiency approximation, not a claim
that the full requested density was materialized. Use
`--fps-candidate-cap 0` for exact-density generation followed by FPS. The final
FPS cap always limits the retained point count. `candidate_density_per_m2` is
also recorded to make the effective pre-FPS density explicit. Largest-remainder
allocation stabilizes near-tie keys at the `1e-11` expected-point scale so tiny
clipping roundoff cannot shift the shared random stream.

## Canonical local frames

Each segment/node receives a checkpoint-based right-handed frame:

```text
lateral = normalize(right_k - left_k)       # XZ, stored as XYZ with Y=0
up      = (0, 1, 0)
forward = up × lateral
R       = [forward | up | lateral]
p_local = R^T (p_world - origin)
```

The primary checkpoint is selected by midpoint distance along the segment's
midline, including partial first/last slices. The default `nearest` mode chooses
the closest boundary on either side and breaks ties toward the earlier
checkpoint; `before` chooses the checkpoint at or just before that midpoint.

With `checkpoint` origin mode, `origin` is `(mid_k.x, 0, mid_k.z)`.
With the default `segment_centroid` mode, it is the 3D mean of the sampled world
points. The
frame, primary checkpoint, segment/checkpoint midpoints, segment length, and
selection offset are recorded in `segments.jsonl` and `segments.npz`.

`segments.npz` contains:

- `points`: raw canonical segment-local XYZ in metres, float32.
- `points_world`: the same points in track/world XYZ, float32.
- `points_normalized`: dataset-normalized canonical local XYZ, added by the
  normalization post-pass.
- `segment_origins`: `(segment, 3)` canonical origins.
- `segment_bases`: `(segment, 3, 3)` right-handed basis matrices with columns
  forward, up, lateral.
- `primary_checkpoint`, `segment_centroids`, and `node_progress`.
- `point_mask`, `collision_types`, and `source_triangles`, aligned with the
  point arrays.

For raw local points, reconstruct world points with:

```python
world = local @ segment_bases[i].T + segment_origins[i]
```

The forward transform is `local = (world - segment_origins[i]) @ segment_bases[i]`.
Normalized points must be multiplied by the corresponding scale before applying
that world transform. Exact duplicate route slices remain shared where possible.

## Dataset scale normalization

Normalization is deliberately a separate dataset post-pass because per-track
statistics would destroy the requested global scale. Statistics use the raw
canonical segment-local `points` array from every track in the source root;
padded values are excluded. `--track` controls which outputs are rewritten, not
which tracks contribute to the statistics. A fresh subset output therefore
needs `--normalization-root` pointing to the complete source dataset.

- **Uniform (default):** one scalar standard deviation computed over all
  coordinate values, applied to every axis. This preserves aspect ratios.
- **Per-axis:** one standard deviation per local XYZ axis.
- The transform is scale-only, `points_normalized = points / scales`; it does
  not recenter each node or subtract a per-node mean. This preserves the
  canonical origins and orientation invariance.
- Zero-variance scales fall back to 1.0 and are reported in
  `normalization.json`.

Raw `points`, `points_world`, and raw graph features remain in metres. The
post-pass adds `points_normalized`, per-track `normalization.json`, and the
root `normalization.json`. Graph nodes also receive `normalized_features` and
`normalized_feature_vector`; `graph.npz` receives `node_features_normalized`.
For graph spatial vectors, per-axis scales are applied component-wise in each
stored frame: `x/y/z` use the lap/start frame. The disabled `prev_x/prev_y/prev_z`
fields are omitted from new graph features. Legacy outputs that explicitly declare
those fields retain and normalize them for compatibility. This is a stored-frame
convention, not a world-axis transform. Scalar
`segment_length` and `quad_width` use the uniform global scale; progress,
counts, and flags are unchanged.

## Graph assembly

The active pipeline uses `race.py` for KMP race analysis and complete race
traversals, `physical_subdivision.py` for shared physical terrain intervals,
and `physical_graph.py` for physical/race graph assembly. The legacy
`graph.py`/`route_analysis.py` and `subdivision.py` paths remain available for
compatibility with older callers, but active modules do not import those
implementations for their result types. `assembly.py` is the neutral home for
`GraphAssembly`, `SubdivisionResult`, and `ClippingResult`; the original import
paths remain compatibility aliases. `route_enumeration.py` owns the shared KMP
lap enumerator (re-exported by `checkpoints.py`), and
`geometry.slice_length_m` is the shared geometric slice-length primitive.
`graph_writer.py` owns graph JSONL, JSON, and NPZ serialization, while
`writer.py` coordinates the complete track output. Each unique physical
segment becomes one node; repeated laps and overlapping routes reuse that node.
`graph_nodes.jsonl` contains node metadata and features; `graph.npz` contains
compact numeric arrays for ML clients.

`writer.py` serializes and validates a private staged track before publishing
it through `persistence.FileTransaction`. Normalization likewise stages every
changed track/dataset file and commits them as one rollback-capable transaction.
A failed serialization, validation, or file replacement therefore does not leave
a partially updated track or dataset. Existing files not involved in the
operation are left untouched.

Node features are:

```text
progress, x, y, z,
segment_length, quad_width, item_box_count, is_split, is_merge
```

- `progress` is evaluated at each segment midpoint using cumulative physical
  midline distance along the route. Non-looping races use linear progress from
  the actual route start to the finish. Looping races use the lap-cycle length
  and the first starting-lap-counter boundary:
  `((midpoint_distance - lap_origin) mod lap_cycle_length) / lap_cycle_length`.
  Thus progress wraps at each lap rather than across the complete multi-lap
  race. A genuine off-loop approach uses linear approach progress up to CP0,
  followed by lap-relative progress; ordinary incoming/partial-lap prefixes
  remain part of the lap-relative calculation. New outputs declare
  `race.progress_schema_version = 1`; route details, including `progress_mode`,
  `progress_warning`, `prefix_kind`, lap-cycle normalization, approaches, lap
  occurrences, per-node values, and route-local cycle status, are in
  `graph_routes.jsonl`, `metadata.json`, and `graph.json`. A missing expected
  starting-lap boundary produces an explicit warned linear fallback, never an
  unrelated lap-counter origin. Versioned semantic QA checks the formulas, mode,
  metadata consistency, and cross-file route summaries; historical unversioned
  outputs receive a legacy warning instead of a new-semantics certification.
- `x, y, z` are the sampled segment centroid in the lap-counter/start-finish
  frame. Previous-centroid features (`prev_x`, `prev_y`, `prev_z`) are disabled;
  `previous_node` and per-route predecessor metadata remain available.
- `quad_width` is the length-weighted integral of the actual interpolated
  cut-line width (the norm of right minus left), evaluated along each slice.
- `item_box_count` assigns each KMP item box to at most one segment by XZ
  corridor containment. Shared boundaries use the nearest segment midpoint;
  unassigned boxes are reported in `graph.json` rather than silently counted.
- `is_split` and `is_merge` use forward topology and checkpoint branch/merge
  boundaries. Reverse edges do not affect these degree calculations.
- Graph-level `is_cycle` and `physical.is_cycle` describe a directed cycle in
  the unique forward physical terrain graph. They do not describe lap count or
  whether a particular player traversal is open.
- Edge `is_cycle` retains route-traversal closure with
  `cycle_scope=route_traversal_closure`; `physical_is_cycle` separately marks
  edges on a physical directed cycle. Per-route `route_cycles`,
  `route_lap_cycles`, lap occurrence distances, and KMP-start metadata remain
  separate.
- `graph_routes.jsonl` contains complete start-to-finish traversals and
  contiguous progress intervals from route start to route finish. Lap-counter
  and key-checkpoint events remain explicit race/progress metadata. `lap_distance_m`
  and `lap_start_distance_m` use the first actual lap-counter occurrence;
  `first_counted_lap_distance_m` separately identifies the first counted crossing.
  Lap-mode edge deltas use forward wrapped phase differences. At an
  approach-to-lap boundary, this is the wrapped remaining approach phase plus
  the first lap phase (equivalently, the wrapped phase difference); reverse
  edges negate forward occurrence deltas. Missing
  route/link occurrences are assembly errors rather than fabricated zero
  occurrences.
- `graph.json` also contains `physical` and `race` summaries. The metadata
  retains source checkpoint groups, `stage_info`, retained/excluded KMP edges,
  and empty-geometry diagnostics.
- Reverse edges are enabled by default and have `is_reverse=true` and reference
  `reverse_of`; they are not additional drivable physical terrain. Use
  `--no-reverse-edges` to disable them.
- Multi-route shared nodes retain `progress_by_route`, `previous_by_route`,
  and all per-occurrence values. Primary values prefer a lap/race occurrence
  over an approach occurrence, then use the first route and occurrence; this
  keeps shared physical nodes on their lap-phase feature rather than an
  approach-only value.
- A segment with no collision triangles has `geometry_status=no_collision_geometry`
  and an empty point mask. Its topology is retained without invented samples.

`g_i` is present as `null` with `geometry_embedding.status =
deferred_l1g_pretraining`. It is intentionally not replaced by zeros or fake
embeddings. L1G/L1GC pretraining remains a later stage.

## Data outputs

Each track directory contains:

- `segments.npz`: raw local/world/normalized points, masks, collision IDs,
  source prism IDs, lengths, areas, canonical frames, and graph arrays.
- `segments.jsonl`: slice windows, counts, sampling diagnostics, cuts, and
  canonical frame records.
- `graph_nodes.jsonl`: node features, per-route values, frames, and deferred
  `g_i` fields.
- `graph_edges.jsonl`: forward, cycle, and optional reverse edges with edge
  features and route membership.
- `graph_routes.jsonl`: route lengths, lap offsets, node progress, predecessors,
  and route-local edge progress.
- `graph.json` / `graph.npz`: graph summary and compact numeric arrays.
- `metadata.json`: checkpoints, routes, KCL diagnostics, canonical-frame
  configuration, graph summary, and warnings.
- `course_mesh.npz`: decoded course triangles in world XYZ metres, collision
  types, and source prism indices. This lets visualization clients render a
  track directory without the raw KCL parser.
- `normalization.json`: per-track normalization references and scales.
- `track.json`: run summary and data configuration.

The output root contains `run_manifest.json` and `normalization.json`. QA writes
`qa_report.json` when `track_pipeline.qa` is run. HTML dashboards and previews
are visualization outputs, not data-pipeline outputs.

## QA and tests

```bash
PYTHONPATH=code MPLCONFIGDIR=/tmp/mplconfig \
  python3 -m unittest discover -s code/tests -v
PYTHONPATH=code:. python3 -m track_pipeline.qa \
  --output output/pipeline_output_physical_26_fixed

# Optional neutral contract validation (schema metadata remains optional for
# the retained unversioned dataset).
PYTHONPATH=code:. python3 -m track_pipeline.qa \
  --output output/pipeline_output_physical_26_fixed --validate-contract --require-schema-metadata
```

For newly written, schema-versioned outputs, add `--require-schema-metadata`
to require `output_schema` in `metadata.json` and `track.json`.

QA independently builds reference containment polygons instead of calling the
production polygonizer. It checks slice containment (0.5 mm tolerance for
float32 edge rounding), finite values, local/world reconstruction, basis
orthonormality, segment lengths, and normalized point/graph values. Its
fallback containment path uses NumPy only; Matplotlib is not a data-pipeline
dependency. Data tests cover rotation invariance, global normalization,
cycle/open-lap behavior, clipping, graph topology, item boxes, and deferred
embeddings. Saved-file loader regressions live in `visualization/tests/`, keeping
this package's test suite independent of the renderer. The modularity regression
suite also checks neutral/legacy import boundaries, extracted-helper parity,
and injected writer/normalization publication failures using only temporary
synthetic fixtures.

## Dependencies

Data requirements are listed in `code/requirements.txt`: NumPy and SciPy, with
optional Shapely and numba robustness/acceleration layers. Visualization
requirements are listed separately in `visualization/requirements.txt`.
