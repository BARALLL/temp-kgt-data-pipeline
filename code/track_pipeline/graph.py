"""Assemble canonical segment nodes and route-aware graph edges.

Feature and route-analysis helpers live in dedicated modules.  This stage
prepares data for L1G/L1GC but does not train either model; ``g_i`` remains
reserved for the later frozen embedding stage.
"""

from __future__ import annotations

import numpy as np

from .assembly import GraphAssembly
from .canonical import (
    canonical_frame_for_segment,
    checkpoint_frame,
    frame_dict,
    transform_point,
    transform_vector,
)
from .feature_registry import FEATURE_NAMES, feature_vector
from .graph_features import (
    _assign_item_boxes,
    _quad_width,
    _segment_centroid,
)
from .models import CheckpointGraph, PointCloud, Route, Segment
from .route_analysis import (
    _route_is_cycle,
    _route_lap_cycle,
    _route_records,
    _topology,
)


def assemble_graph(
    *,
    track_name: str,
    graph: CheckpointGraph,
    segments: list[Segment],
    point_clouds: list[PointCloud],
    routes: list[Route],
    route_segment_ids: list[list[int]],
    provisional_links: list[dict],
    kmp_record: dict,
    config,
) -> GraphAssembly:
    """Create node/edge records and numeric arrays' JSON-ready sources."""
    config.validate()
    if len(segments) != len(point_clouds):
        raise ValueError("segments and point_clouds must have the same length")
    if len(routes) != len(route_segment_ids):
        raise ValueError("routes and route_segment_ids must have the same length")
    if any(node_id < 0 or node_id >= len(segments) for ids in route_segment_ids for node_id in ids):
        raise ValueError("route_segment_ids contains an invalid segment index")
    route_cycles = {
        route.route_id: bool(route.is_cycle and _route_is_cycle(segments, ids))
        for route, ids in zip(routes, route_segment_ids)
    }
    lap_info = {
        route.route_id: _route_lap_cycle(
            graph,
            route,
            route_cycles[route.route_id],
            parts=[segments[node_id] for node_id in route_segment_ids[route_index]],
        )
        for route_index, route in enumerate(routes)
    }
    route_lap_cycles = {
        route_id: bool(info["is_cycle"]) for route_id, info in lap_info.items()
    }
    lap_routes = [
        route for route in routes if getattr(route, "role", "lap") == "lap"
    ]
    start_approach = next(
        (route for route in routes if getattr(route, "role", "lap") == "start_approach"),
        None,
    )
    lap_route_lap_cycles = {
        route.route_id: route_lap_cycles[route.route_id] for route in lap_routes
    }
    # The global flag is a track/lap property: every enumerated lap route must
    # have lap start == lap finish.  An open KMP approach is not an open lap and
    # must not make the track's lap-cycle flag false.  Per-route values remain
    # available for mixed open/closed laps.
    is_cycle = bool(lap_route_lap_cycles) and all(lap_route_lap_cycles.values())
    centroids = np.asarray(
        [_segment_centroid(graph, segment, cloud) for segment, cloud in zip(segments, point_clouds)],
        dtype=np.float64,
    ).reshape(len(segments), 3)
    frames = [
        canonical_frame_for_segment(segment, cloud, graph, config)
        for segment, cloud in zip(segments, point_clouds)
    ]
    item_counts, item_stats = _assign_item_boxes(
        graph, segments, kmp_record, float(config.units_per_meter)
    )
    route_computation = _route_records(
        graph, segments, routes, route_segment_ids, route_cycles
    )
    route_records = route_computation.records
    route_lookup = route_computation.lookup
    routes_by_id = {route.route_id: route for route in routes}
    for record in route_records:
        route_id = record["route_id"]
        route = routes_by_id[route_id]
        info = lap_info[route_id]
        record.update({
            "is_closed": bool(route_cycles[route_id]),
            "is_lap_cycle": bool(info["is_cycle"]),
            "lap_start_checkpoint": info["lap_start_checkpoint"],
            "lap_finish_checkpoint": info["lap_finish_checkpoint"],
            "lap_occurrences": info["lap_occurrences"],
            "lap_occurrence_distances_m": info["lap_occurrence_distances_m"],
            "lap_start_distance_m": info["lap_start_distance_m"],
            "lap_finish_distance_m": info["lap_finish_distance_m"],
            "lap_wraps_route_start": info["lap_wraps_route_start"],
            "kmp_start": {
                "edge": list(route.start_edge_key),
                "t": float(route.start_t),
                "distance_m": float(route.start_distance_m),
            },
        })
    topology = _topology(
        routes, route_segment_ids, provisional_links, route_cycles
    )
    forward_routes = topology.forward_routes
    cycle_routes = topology.cycle_routes
    outgoing = topology.outgoing
    incoming = topology.incoming

    # Start/finish frame is the lap-counter checkpoint frame.  It is independent
    # of the per-node canonical frames and is used for absolute node features.
    # A missing lap marker is not silently promoted to an arbitrary checkpoint:
    # only a genuinely empty graph may have no frame; otherwise fail clearly.
    if graph.checkpoints:
        start_checkpoint = graph.lap_checkpoint
        if start_checkpoint is None:
            if segments or routes:
                raise ValueError("cannot build lap features without a lap_counter checkpoint")
            start_checkpoint = min(graph.checkpoints)
        start_frame = checkpoint_frame(graph, start_checkpoint, origin_mode="checkpoint")
    elif not segments and not routes:
        start_frame = None
    else:
        raise ValueError("cannot assemble a non-empty graph without checkpoints")

    primary_entries = {}
    for route_record in route_records:
        for entry in route_record["nodes"]:
            primary_entries.setdefault(entry["node_id"], (route_record["route_id"], entry))

    progress_by_node = route_lookup.progress_by_node
    previous_by_node = route_lookup.previous_by_node
    nodes = []
    for index, (segment, frame) in enumerate(zip(segments, frames)):
        _, primary_entry = primary_entries.get(index, (None, None))
        progress = float(primary_entry["progress"]) if primary_entry else 0.0
        previous = primary_entry["previous_node"] if primary_entry else None
        centroid_start = transform_point(centroids[index], start_frame)
        is_split = bool(
            len(outgoing.get(index, set())) > 1
            or len(graph.outgoing.get(segment.start_slice.edge.from_cp, [])) > 1
        )
        is_merge = bool(
            len(incoming.get(index, set())) > 1
            or len(graph.incoming.get(segment.end_slice.edge.to_cp, [])) > 1
        )
        features = {
            "progress": progress,
            "x": float(centroid_start[0]),
            "y": float(centroid_start[1]),
            "z": float(centroid_start[2]),
            "segment_length": float(segment.length_m),
            "quad_width": _quad_width(graph, segment),
            "item_box_count": int(item_counts[index]),
            "is_split": is_split,
            "is_merge": is_merge,
        }
        nodes.append({
            "node_id": int(index),
            "segment_id": int(segment.segment_id),
            "routes": [int(route) for route in segment.route_ids],
            "primary_checkpoint": int(frame.checkpoint_index),
            "previous_node": previous,
            "previous_by_route": previous_by_node.get(index, {}),
            "progress_by_route": progress_by_node.get(index, {}),
            "centroid_world": centroids[index].tolist(),
            "features": features,
            "feature_vector": feature_vector(features),
            "frame": frame_dict(frame),
            # Reserved for the later frozen L1G stage.  Do not substitute zeros:
            # a zero embedding would look like a real learned representation.
            "g_i": None,
        })

    edge_lookup = route_lookup.edge_lookup
    edge_specs = [
        (source, target, False, sorted(route_ids))
        for (source, target), route_ids in forward_routes.items()
    ] + [
        (source, target, True, sorted(route_ids))
        for (source, target), route_ids in cycle_routes.items()
    ]
    edge_specs.sort(key=lambda item: (item[0], item[1], item[2]))
    edges = []
    forward_edge_ids = {}

    def make_edge(
        source: int,
        target: int,
        is_cycle_edge: bool,
        route_ids: list[int],
        reverse_of=None,
        delta_override=None,
    ):
        if delta_override is not None:
            delta_by_route = {
                str(route): float(-value) for route, value in delta_override.items()
            }
        else:
            delta_by_route = {}
            for route_id in route_ids:
                key = (route_id, source, target, is_cycle_edge)
                if key in edge_lookup:
                    delta = edge_lookup[key]
                else:
                    source_progress = progress_by_node.get(source, {}).get(str(route_id), 0.0)
                    target_progress = progress_by_node.get(target, {}).get(str(route_id), 0.0)
                    delta = (target_progress - source_progress) % 1.0
                delta_by_route[str(route_id)] = float(delta)
        primary_delta = delta_by_route.get(str(route_ids[0]), 0.0) if route_ids else 0.0
        displacement = centroids[target] - centroids[source]
        delta_xyz = transform_vector(displacement, frames[source])
        source_segment = segments[source]
        target_segment = segments[target]
        split_flag = bool(
            len(outgoing.get(source, set())) > 1
            or len(graph.outgoing.get(source_segment.end_slice.edge.to_cp, [])) > 1
        )
        merge_flag = bool(
            len(incoming.get(target, set())) > 1
            or len(graph.incoming.get(target_segment.start_slice.edge.from_cp, [])) > 1
        )
        edge = {
            "edge_id": len(edges),
            "source": int(source),
            "target": int(target),
            "routes": [int(route) for route in route_ids],
            "is_reverse": reverse_of is not None,
            "is_cycle": bool(is_cycle_edge),
            "cycle_scope": "route_traversal_closure",
            "split_flag": split_flag,
            "merge_flag": merge_flag,
            "delta_xyz": delta_xyz.tolist(),
            "delta_progress": float(primary_delta),
            "delta_progress_by_route": delta_by_route,
            "reverse_of": reverse_of,
        }
        edges.append(edge)
        return edge["edge_id"]

    for source, target, is_cycle_edge, route_ids in edge_specs:
        edge_id = make_edge(source, target, is_cycle_edge, route_ids)
        forward_edge_ids[(source, target, is_cycle_edge)] = edge_id

    if config.add_reverse_edges:
        # Reverse a snapshot of the forward/cycle edges, not the reverse list
        # being appended.  If a pair already has a forward edge, the flags keep
        # the two directed records distinct.
        for source, target, is_cycle_edge, route_ids in edge_specs:
            forward_id = forward_edge_ids[(source, target, is_cycle_edge)]
            make_edge(
                target,
                source,
                is_cycle_edge,
                route_ids,
                reverse_of=forward_id,
                delta_override=edges[forward_id]["delta_progress_by_route"],
            )

    primary_route = lap_routes[0] if lap_routes else (routes[0] if routes else None)
    primary_route_id = primary_route.route_id if primary_route else None
    primary_lap_info = lap_info.get(primary_route_id, {})
    # The graph-level KMP start must reference the actual projected start
    # approach when one exists, not the CP0-anchored lap route.
    start_route = start_approach or primary_route
    start_points = graph.start_points or []
    graph_summary = {
        "track": track_name,
        # Global lap-cycle flag: lap start == lap finish for every enumerated
        # lap route.  It is not a generic graph-cycle detector.
        "is_cycle": bool(is_cycle),
        "cycle_scope": "lap_start_equals_lap_finish",
        "primary_route_is_cycle": bool(route_lap_cycles.get(primary_route_id, False)),
        "all_routes_cycle": bool(is_cycle),
        "has_open_lap_routes": any(not value for value in lap_route_lap_cycles.values()),
        "route_cycles": {str(route_id): bool(value) for route_id, value in sorted(route_cycles.items())},
        "route_lap_cycles": {str(route_id): bool(value) for route_id, value in sorted(route_lap_cycles.items())},
        "lap_start_checkpoint": primary_lap_info.get("lap_start_checkpoint"),
        "lap_finish_checkpoint": primary_lap_info.get("lap_finish_checkpoint"),
        "kmp_start": {
            "position": start_points[0].get("position") if start_points else None,
            "route": start_route.route_id if start_route else None,
            "edge": list(start_route.start_edge_key) if start_route else None,
            "t": float(start_route.start_t) if start_route else None,
            "distance_m": float(start_route.start_distance_m) if start_route else None,
        },
        "node_count": len(nodes),
        "edge_count": len(edges),
        "forward_edge_count": sum(not edge["is_reverse"] and not edge["is_cycle"] for edge in edges),
        "cycle_edge_count": sum(edge["is_cycle"] and not edge["is_reverse"] for edge in edges),
        "reverse_edge_count": sum(edge["is_reverse"] for edge in edges),
        "route_count": len(route_records),
        "feature_names": FEATURE_NAMES,
        "feature_vector_includes_g_i": False,
        "geometry_embedding": {"field": "g_i", "status": "deferred_l1g_pretraining"},
        "normalization": {"point_field": "points_normalized", "status": "dataset_post_pass"},
        "item_boxes": item_stats,
        "warnings": route_lookup.warnings,
    }
    return GraphAssembly(
        nodes=nodes,
        edges=edges,
        routes=route_records,
        graph=graph_summary,
        frames=frames,
        start_frame=start_frame,
        centroids=centroids,
    )
