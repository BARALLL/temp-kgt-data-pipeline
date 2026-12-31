"""Read-only graph hotspot measurements and exact lookup-scan census."""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path('/home/user')
sys.path.insert(0, str(ROOT / 'code'))
os.environ['TRACK_PIPELINE_CLIP'] = 'auto'
os.environ['TRACK_PIPELINE_FPS'] = 'auto'

from track_pipeline import physical_graph as pg
from track_pipeline import graph_features as gf
from track_pipeline.canonical import canonical_frame_for_segment, segment_midpoint
from track_pipeline.config import PipelineConfig
from track_pipeline.graph_features import _point_in_cell_2d
from track_pipeline.pipeline import TrackPipeline

OUT = ROOT / 'profiling' / 'results' / 'pass2'
records = {
    Path(json.loads(line)['source']).stem: json.loads(line)
    for line in (ROOT / 'inputs' / 'out_26.jsonl').read_text().splitlines()
    if line.strip()
}
kcl_dir = ROOT / 'inputs' / 'kcl_output_26'
pipe = TrackPipeline(PipelineConfig())
config = PipelineConfig()
results = {}

# Warm active kernels in this process; this is not included in measurements.
warm = pipe.compute_track('Lava_Rampage', kcl_dir / 'Lava_Rampage__course.npz', records['Lava_Rampage'])
del warm


def timed_call(function, *args):
    start = time.perf_counter()
    try:
        return function(*args), time.perf_counter() - start
    except Exception:
        raise


for track in ['Starry_Cityscape', 'Sunrise_Slopes', 'Toad_Temple']:
    result = pipe.compute_track(track, kcl_dir / f'{track}__course.npz', records[track])
    graph = result.graph
    segments = result.segments
    clouds = result.point_clouds
    kmp_record = records[track]
    captured = {}

    # Capture the actual route lookup used by assembly without altering its
    # implementation.  This is the only temporary monkeypatch in this harness.
    original_route_records = pg._route_records

    def route_records(*args, **kwargs):
        out = original_route_records(*args, **kwargs)
        captured['lookup'] = out[1]
        return out

    pg._route_records = route_records
    try:
        start = time.perf_counter()
        assembly = pg.assemble_physical_graph(
            track_name=track, graph=graph, segments=segments, point_clouds=clouds,
            routes=result.routes, route_segment_ids=result.route_segment_ids,
            provisional_links=result.links, kmp_record=kmp_record,
            config=config,
        )
        assembly_seconds = time.perf_counter() - start
    finally:
        pg._route_records = original_route_records

    # Direct inclusive measurements of individual graph operations.  They are
    # deliberately separate from the assembly wall time and may overlap.
    frame_seconds = 0.0
    quad_seconds = 0.0
    cells_seconds = 0.0
    midpoint_seconds = 0.0
    cell_count = 0
    for segment, cloud in zip(segments, clouds):
        _, elapsed = timed_call(canonical_frame_for_segment, segment, cloud, graph, config)
        frame_seconds += elapsed
        _, elapsed = timed_call(gf._quad_width, graph, segment)
        quad_seconds += elapsed
        cells, elapsed = timed_call(gf._segment_cells, graph, segment)
        cells_seconds += elapsed
        cell_count += len(cells)
        _, elapsed = timed_call(segment_midpoint, graph, segment)
        midpoint_seconds += elapsed

    item_start = time.perf_counter()
    item_counts, item_stats = gf._assign_item_boxes(
        graph, segments, kmp_record, float(config.units_per_meter)
    )
    item_seconds = time.perf_counter() - item_start

    # Separate polygon/bounds setup from the actual point/cell containment
    # loop, including the same early exit as `any(...)` in the implementation.
    setup_start = time.perf_counter()
    spatial = []
    for segment in segments:
        cells = gf._segment_cells(graph, segment)
        points = np.concatenate(cells, axis=0) if cells else np.empty((0, 2))
        bounds = (points.min(axis=0), points.max(axis=0)) if cells else (np.full(2, np.inf), np.full(2, -np.inf))
        midpoint_value, _ = segment_midpoint(graph, segment)
        spatial.append((cells, bounds, midpoint_value))
    setup_seconds = time.perf_counter() - setup_start

    boxes = kmp_record.get('item_boxes', []) or []
    containment_start = time.perf_counter()
    candidate_segment_checks = 0
    candidate_cell_checks = 0
    for box in boxes:
        point = np.asarray(box['position'], dtype=np.float64)[[0, 2]] / float(config.units_per_meter)
        for cells, bounds, midpoint_value in spatial:
            lower, upper = bounds
            if np.any(point < lower - 1e-6) or np.any(point > upper + 1e-6):
                continue
            candidate_segment_checks += 1
            for cell in cells:
                candidate_cell_checks += 1
                if _point_in_cell_2d(point, cell):
                    break
    containment_seconds = time.perf_counter() - containment_start

    # `make_edge` scans the complete edge_lookup once per forward route spec.
    # Reverse calls receive route_occurrences_override and skip this loop.
    edge_lookup = captured['lookup']['edge_lookup']
    forward_edges = [edge for edge in assembly.edges if not edge['is_reverse']]
    reverse_edges = [edge for edge in assembly.edges if edge['is_reverse']]
    forward_route_specs = sum(len(edge['routes']) for edge in forward_edges)
    reverse_route_specs = sum(len(edge['routes']) for edge in reverse_edges)
    scanned_entries = forward_route_specs * len(edge_lookup)
    row = {
        'track': track,
        'segments': len(segments),
        'links': len(result.links),
        'edges': len(assembly.edges),
        'forward_edges': len(forward_edges),
        'reverse_edges': len(reverse_edges),
        'edge_lookup_entries': len(edge_lookup),
        'assembly_seconds': assembly_seconds,
        'direct_component_seconds': {
            'canonical_frames_all_segments': frame_seconds,
            'quad_width_all_segments': quad_seconds,
            'segment_cells_all_segments': cells_seconds,
            'segment_midpoints_all_segments': midpoint_seconds,
            'item_box_assignment_total': item_seconds,
            'item_box_setup': setup_seconds,
            'item_box_containment': containment_seconds,
        },
        'segment_cells_returned': cell_count,
        'item_boxes': len(boxes),
        'item_box_candidate_segment_checks': candidate_segment_checks,
        'item_box_candidate_cell_checks': candidate_cell_checks,
        'make_edge_route_lookup_scan': {
            'forward_route_specs': forward_route_specs,
            'reverse_route_specs': reverse_route_specs,
            'entries_scanned_per_forward_route_spec': len(edge_lookup),
            'total_scanned_entries': scanned_entries,
            'note': 'Forward make_edge calls scan the full edge_lookup once per route id; reverse calls pass route_occurrences_override and skip the loop.',
        },
    }
    results[track] = row
    print(f'{track}: assembly={assembly_seconds:.4f}s item={item_seconds:.4f}s '
          f'frames={frame_seconds:.4f}s quad={quad_seconds:.4f}s cells={cells_seconds:.4f}s', flush=True)
    print(f'  edge_lookup={len(edge_lookup)} forward_route_specs={forward_route_specs} '
          f'scanned_entries={scanned_entries} candidate_cells={candidate_cell_checks}', flush=True)
    del result, assembly

(OUT / 'graph_hotspots.json').write_text(json.dumps(results, indent=2) + '\n')
