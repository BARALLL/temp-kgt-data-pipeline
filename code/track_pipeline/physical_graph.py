"""Assemble shared physical nodes/edges and KMP-derived race metadata."""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

import numpy as np

from .assembly import GraphAssembly
from .canonical import (
    checkpoint_frame,
    canonical_frame_for_segment,
    frame_dict,
    transform_point,
    transform_vector,
)
from .feature_registry import FEATURE_NAMES, feature_vector
from .geometry import slice_length_m as _slice_length
from .graph_features import _assign_item_boxes, _quad_width, _segment_centroid
from .models import CheckpointGraph, PointCloud, Route, Segment, Slice
from .race import (
    _validate_route_race_metadata,
    checkpoint_events,
    progress_intervals,
)
from .route_enumeration import route_segment_occurrences, route_traversal_slices

EPS = 1e-8


def _directed_cycle_data(links: list[dict]) -> tuple[bool, int, set[tuple[int, int]]]:
    """Return physical directed-cycle status and number of cycle edges.

    Reverse feature edges are deliberately not passed here.  A reverse edge is
    a representation aid, not another drivable terrain connection.
    """
    outgoing: dict[int, set[int]] = defaultdict(set)
    nodes: set[int] = set()
    for link in links:
        source, target = int(link["source"]), int(link["target"])
        outgoing[source].add(target)
        nodes.update((source, target))
    state: dict[int, int] = {}

    def visit(node: int) -> bool:
        state[node] = 1
        for target in outgoing.get(node, set()):
            if state.get(target) == 1:
                return True
            if state.get(target, 0) == 0 and visit(target):
                return True
        state[node] = 2
        return False

    has_cycle = any(visit(node) for node in list(nodes) if state.get(node, 0) == 0)
    if not has_cycle:
        return False, 0, set()
    # An edge is on a directed cycle exactly when its endpoints are in the same
    # strongly connected component.  Tarjan keeps this linear for large tracks.
    index = 0
    indices: dict[int, int] = {}
    low: dict[int, int] = {}
    stack: list[int] = []
    on_stack: set[int] = set()
    components: dict[int, int] = {}

    def strongconnect(node: int) -> None:
        nonlocal index
        indices[node] = low[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        for target in outgoing.get(node, set()):
            if target not in indices:
                strongconnect(target)
                low[node] = min(low[node], low[target])
            elif target in on_stack:
                low[node] = min(low[node], indices[target])
        if low[node] == indices[node]:
            component = len(set(components.values()))
            while True:
                member = stack.pop()
                on_stack.remove(member)
                components[member] = component
                if member == node:
                    break

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)
    cycle_pairs = {
        (int(link["source"]), int(link["target"]))
        for link in links
        if components.get(int(link["source"])) == components.get(int(link["target"]))
    }
    return True, len(cycle_pairs), cycle_pairs


def _route_prefix_kind(route: Route) -> str:
    """Resolve the prefix kind for active and legacy route callers."""
    declared = getattr(route, "prefix_kind", "auto")
    if declared != "auto":
        return declared
    if route.role == "start_approach":
        return "separate_approach"
    if route.approach_edge_count <= 0:
        return "none"
    if route.lap_edges:
        # The legacy enumerator creates a separate approach only when its
        # projected start edge is outside the primary lap cycle.
        if route.start_edge_key not in {edge.key for edge in route.lap_edges}:
            return "separate_approach"
        return "incoming_lap_entry" if route.lap_entry_prefix else "partial_lap"
    return "separate_approach" if route.lap_entry_prefix else "partial_lap"


def _route_progress_context(
    graph: CheckpointGraph,
    route: Route,
    *,
    total_length_m: float,
    lap_events: list[dict],
    analysis,
) -> dict:
    """Return the distance normalization for one route's node progress.

    Looping races use one physical lap cycle, not the complete multi-lap race
    traversal, as their normalization interval.  The origin is the first
    occurrence of the race's starting lap counter.  This also handles an
    offset KMP start: the partial incoming quad is the tail of the previous
    lap, while a start after CP0 starts near the beginning of a lap.

    A genuine off-loop approach is instead linear from the KMP start to CP0;
    the lap-relative calculation starts after that approach.  Non-looping
    races and explicitly emitted start approaches remain wholly linear.
    """
    prefix_kind = _route_prefix_kind(route)
    start_lap = analysis.start_lap if analysis is not None else route.start_checkpoint
    if start_lap is None:
        start_lap = graph.lap_checkpoint
    origin_events = [
        event for event in lap_events
        if start_lap is None or int(event["checkpoint"]) == int(start_lap)
    ]
    origin_event = origin_events[0] if origin_events else None
    # Never anchor a route to an unrelated lap counter.  If the expected
    # starting boundary is absent, linear progress is the explicit fallback;
    # silently using lap_events[0] can change every phase on the route.

    lap_length = None
    if route.lap_edges:
        # A cyclic traversal with a partial first edge and its complementary
        # closing slice has the same total length as the full edge cycle.
        lap_length = float(sum(
            _slice_length(graph, Slice(edge, 0.0, 1.0))
            for edge in route.lap_edges
        ))
    elif len(origin_events) >= 2:
        lap_length = float(
            float(origin_events[1]["distance_m"])
            - float(origin_events[0]["distance_m"])
        )
    else:
        # Compatibility for callers that supply a legacy route without
        # `lap_edges`.  A closed route is one cycle; for an open legacy route
        # this is the best available normalization when no second boundary
        # exists.  Active race routes always have `lap_edges`.
        lap_length = float(total_length_m)

    non_looping = bool(analysis is not None and analysis.non_looping)
    origin_distance = (
        float(origin_event["distance_m"]) if origin_event is not None else None
    )
    separate_approach = (
        prefix_kind == "separate_approach"
        and route.approach_edge_count > 0
        and route.role != "start_approach"
    )
    warning = None
    if non_looping or route.role == "start_approach":
        mode = "linear"
    elif origin_event is None:
        mode = "linear"
        if lap_events:
            warning = (
                f"route {route.route_id} lacks the expected starting lap-counter "
                "boundary; using linear route progress"
            )
        else:
            warning = (
                f"route {route.route_id} has no lap-counter boundary for "
                "lap-relative progress; using linear route progress"
            )
    elif lap_length <= EPS:
        mode = "linear"
        warning = (
            f"route {route.route_id} has zero lap-cycle length; "
            "using linear route progress"
        )
    elif separate_approach and origin_distance is not None and origin_distance > EPS:
        mode = "approach_then_lap"
    else:
        mode = "lap_relative"

    is_lap_mode = mode in {"lap_relative", "approach_then_lap"}
    return {
        "mode": mode,
        "prefix_kind": prefix_kind,
        "lap_length_m": float(lap_length) if is_lap_mode else None,
        "origin_distance_m": origin_distance if is_lap_mode else None,
        "approach_length_m": (
            origin_distance if mode == "approach_then_lap" else None
        ),
        "warning": warning,
    }


def _progress_value(distance_m: float, context: dict, total_length_m: float) -> float:
    mode = context["mode"]
    if mode == "linear":
        return float(min(1.0, max(0.0, distance_m / total_length_m)))
    if mode == "approach_then_lap":
        approach_length = float(context["approach_length_m"])
        if distance_m < approach_length - EPS:
            return float(min(1.0, max(0.0, distance_m / approach_length)))
    lap_length = float(context["lap_length_m"])
    origin = float(context["origin_distance_m"])
    return float(((distance_m - origin) % lap_length) / lap_length)


def _progress_kind(distance_m: float, context: dict) -> str:
    if context["mode"] == "approach_then_lap":
        approach_length = float(context["approach_length_m"])
        if distance_m < approach_length - EPS:
            return "approach"
    if context["mode"] in {"lap_relative", "approach_then_lap"}:
        return "lap"
    return "linear"


def _progress_delta(source: float, target: float, mode: str) -> float:
    delta = float(target - source)
    if mode != "linear":
        delta %= 1.0
        if delta < EPS or 1.0 - delta < EPS:
            return 0.0
    return float(delta)


def _route_records(
    graph: CheckpointGraph,
    segments: list[Segment],
    routes: list[Route],
    route_segment_ids: list[list[int]],
) -> tuple[list[dict], dict, dict, dict, list[str]]:
    records: list[dict] = []
    progress_by_node: dict[int, dict[str, float]] = defaultdict(dict)
    previous_by_node: dict[int, dict[str, Optional[int]]] = defaultdict(dict)
    progress_occurrences: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    previous_occurrences: dict[int, dict[str, list[Optional[int]]]] = defaultdict(lambda: defaultdict(list))
    edge_lookup: dict[tuple, float] = {}
    progress_mode_by_route: dict[int, str] = {}
    warnings: list[str] = []
    analysis = graph.race

    for route, ids in zip(routes, route_segment_ids):
        if not ids:
            warnings.append(f"route {route.route_id} has no physical nodes")
            continue
        slices = route_traversal_slices(route, graph)
        generated_ids, occurrences, occurrence_warnings = route_segment_occurrences(
            graph, route, segments
        )
        if generated_ids == list(ids):
            # Continuous physical segments can be entered or left partway.
            # Use the exact route-covered portion of each occurrence rather
            # than charging the whole shared segment to every route/lap.
            lengths = [float(item["length_m"]) for item in occurrences]
            warnings.extend(occurrence_warnings)
        else:
            # Compatibility for manually assembled legacy inputs whose IDs
            # were not produced by the continuous physical subdividing stage.
            lengths = [
                sum(_slice_length(graph, slice_) for slice_ in segments[node_id].slices)
                for node_id in ids
            ]
        total = float(sum(lengths))
        if total <= EPS:
            warnings.append(f"route {route.route_id} has zero physical length")
            continue
        events = checkpoint_events(graph, route, slices)
        intervals = progress_intervals(
            events,
            total_length_m=total,
            start_checkpoint=route.start_checkpoint,
            finish_checkpoint=route.finish_checkpoint,
        )
        counted = [event for event in events if event["counts_for_lap"]]
        lap_events = [event for event in events if event["type"] == "lap_counter"]
        if analysis is not None:
            _validate_route_race_metadata(route, events, analysis)
        progress_context = _route_progress_context(
            graph,
            route,
            total_length_m=total,
            lap_events=lap_events,
            analysis=analysis,
        )
        if progress_context["warning"]:
            warnings.append(progress_context["warning"])
        progress_mode = progress_context["mode"]
        progress_mode_by_route[route.route_id] = progress_mode
        entries: list[dict] = []
        primary_entries_for_route: dict[int, dict] = {}
        cursor = 0.0
        for occurrence, (node_id, length) in enumerate(zip(ids, lengths)):
            midpoint = cursor + length / 2.0
            if occurrence > 0:
                previous = ids[occurrence - 1]
            elif route.is_cycle and len(ids) > 1:
                previous = ids[-1]
            else:
                previous = None
            entry = {
                "node_id": int(node_id),
                "occurrence": int(occurrence),
                "start_distance_m": float(cursor),
                "mid_distance_m": float(midpoint),
                "length_m": float(length),
                "progress": _progress_value(midpoint, progress_context, total),
                "progress_kind": _progress_kind(midpoint, progress_context),
                "previous_node": previous,
            }
            entries.append(entry)
            # Prefer a lap/race occurrence over an approach occurrence when a
            # physical node is shared by both.  This preserves the legacy
            # primary-node meaning while occurrence maps retain every value.
            current = primary_entries_for_route.get(node_id)
            if current is None or (
                current["progress_kind"] == "approach"
                and entry["progress_kind"] != "approach"
            ):
                primary_entries_for_route[node_id] = entry
            progress_occurrences[node_id][str(route.route_id)].append(entry["progress"])
            previous_occurrences[node_id][str(route.route_id)].append(previous)
            cursor += length

        for node_id, entry in primary_entries_for_route.items():
            progress_by_node[node_id][str(route.route_id)] = entry["progress"]
            previous_by_node[node_id][str(route.route_id)] = entry["previous_node"]

        edge_entries: list[dict] = []
        for occurrence in range(len(entries) - 1):
            source, target = entries[occurrence], entries[occurrence + 1]
            delta = _progress_delta(
                source["progress"], target["progress"], progress_mode
            )
            edge_entry = {
                "source": source["node_id"],
                "target": target["node_id"],
                "source_occurrence": source["occurrence"],
                "target_occurrence": target["occurrence"],
                "is_cycle": False,
                "delta_progress": delta,
            }
            edge_entries.append(edge_entry)
            edge_lookup[(route.route_id, source["node_id"], target["node_id"], False, occurrence)] = delta
        if route.is_cycle and entries:
            source, target = entries[-1], entries[0]
            delta = _progress_delta(
                source["progress"], target["progress"], progress_mode
            )
            edge_entry = {
                "source": source["node_id"],
                "target": target["node_id"],
                "source_occurrence": source["occurrence"],
                "target_occurrence": target["occurrence"],
                "is_cycle": True,
                "delta_progress": delta,
            }
            edge_entries.append(edge_entry)
            edge_lookup[(route.route_id, source["node_id"], target["node_id"], True, source["occurrence"])] = delta

        if route.lap_edges is not None and route.lap_repetitions > 0:
            is_lap_cycle = True
            lap_start = analysis.start_lap if analysis is not None else route.start_checkpoint
            lap_finish = lap_start
        else:
            # An offset start can produce only a partial lap before the first
            # counted crossing.  It is not a complete lap cycle merely because
            # the underlying physical graph contains a lap loop.
            is_lap_cycle = False
            lap_start = route.start_checkpoint if lap_events else None
            lap_finish = route.finish_checkpoint if lap_events else None
        lap_start_distance = (
            float(lap_events[0]["distance_m"]) if lap_events else None
        )
        lap_finish_distance = (
            float(lap_events[-1]["distance_m"]) if lap_events else None
        )
        record = {
            "route_id": int(route.route_id),
            "role": route.role,
            "total_length_m": total,
            "progress_mode": progress_mode,
            "progress_warning": progress_context["warning"],
            "prefix_kind": progress_context["prefix_kind"],
            "lap_cycle_length_m": progress_context["lap_length_m"],
            "lap_progress_origin_distance_m": progress_context["origin_distance_m"],
            "approach_progress_length_m": progress_context["approach_length_m"],
            # Lap offset is measured to the first lap-counter occurrence,
            # including an initial approach entry; counted crossings are
            # reported separately below.
            "lap_distance_m": lap_start_distance if lap_start_distance is not None else 0.0,
            "nodes": entries,
            "edges": edge_entries,
            "is_closed": bool(route.is_cycle),
            "is_lap_cycle": bool(is_lap_cycle),
            "start_checkpoint": route.start_checkpoint,
            "finish_checkpoint": route.finish_checkpoint,
            "start_edge": list(route.start_edge_key),
            "start_t": float(route.start_t),
            "finish_edge": list(route.finish_edge_key) if route.finish_edge_key else None,
            "finish_t": float(route.finish_t),
            "approach_edge_count": int(route.approach_edge_count),
            "lap_repetitions": int(route.lap_repetitions),
            "required_lap_counter_crossings": int(analysis.required_lap_counter_crossings) if analysis else 1,
            "counted_lap_counter_crossings": len(counted),
            "lap_start_checkpoint": lap_start,
            "lap_finish_checkpoint": lap_finish,
            "lap_occurrences": [event["checkpoint"] for event in lap_events],
            "lap_occurrence_distances_m": [float(event["distance_m"]) for event in lap_events],
            "lap_start_distance_m": lap_start_distance,
            "lap_finish_distance_m": lap_finish_distance,
            "first_counted_lap_distance_m": (
                float(counted[0]["distance_m"]) if counted else None
            ),
            "lap_wraps_route_start": bool(route.is_cycle),
            "progress_events": events,
            "progress_intervals": intervals,
            "kmp_start": {
                "edge": list(route.start_edge_key),
                "t": float(route.start_t),
                "distance_m": float(route.start_distance_m),
            },
            "kmp_finish": {
                "edge": list(route.finish_edge_key) if route.finish_edge_key else None,
                "t": float(route.finish_t),
            },
        }
        records.append(record)

    lookup = {
        "progress_by_node": progress_by_node,
        "previous_by_node": previous_by_node,
        "progress_occurrences": progress_occurrences,
        "previous_occurrences": previous_occurrences,
        "edge_lookup": edge_lookup,
        "progress_mode_by_route": progress_mode_by_route,
    }
    return records, lookup, progress_by_node, previous_by_node, warnings


def assemble_physical_graph(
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
    """Build the physical graph and its separate race/progress metadata."""
    if graph.race is None:
        raise ValueError("physical graph assembly requires KMP race analysis")
    if len(segments) != len(point_clouds):
        raise ValueError("segments and point_clouds must have the same length")
    if len(routes) != len(route_segment_ids):
        raise ValueError("routes and route_segment_ids must have the same length")
    config.validate()
    analysis = graph.race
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
    route_records, lookup, progress_by_node, previous_by_node, route_warnings = _route_records(
        graph, segments, routes, route_segment_ids
    )

    # Physical links are supplied by PhysicalSubdivider.  They include terrain
    # not used by any selected race route, which is essential for full coverage.
    links = list(provisional_links)
    physical_links = [link for link in links if not link.get("route_only", False)]
    physical_cycle, physical_cycle_edges, physical_cycle_pairs = _directed_cycle_data(physical_links)
    outgoing: dict[int, set[int]] = defaultdict(set)
    incoming: dict[int, set[int]] = defaultdict(set)
    for link in physical_links:
        source, target = int(link["source"]), int(link["target"])
        outgoing[source].add(target)
        incoming[target].add(source)

    start_checkpoint = analysis.start_lap
    start_frame = checkpoint_frame(graph, start_checkpoint, origin_mode="checkpoint")
    primary_entries: dict[int, tuple[int, dict]] = {}
    for record in route_records:
        for entry in record["nodes"]:
            current = primary_entries.get(entry["node_id"])
            if current is None or (
                current[1].get("progress_kind") == "approach"
                and entry.get("progress_kind") != "approach"
            ):
                primary_entries[entry["node_id"]] = (record["route_id"], entry)

    nodes: list[dict] = []
    for index, (segment, frame) in enumerate(zip(segments, frames)):
        _, primary_entry = primary_entries.get(index, (None, None))
        progress = float(primary_entry["progress"]) if primary_entry else 0.0
        previous = primary_entry["previous_node"] if primary_entry else None
        centroid_start = transform_point(centroids[index], start_frame)
        is_split = bool(
            len(outgoing.get(index, set())) > 1
            or len(graph.race.physical_edges) > 0 and sum(
                edge.from_cp == segment.end_slice.edge.to_cp for edge in graph.race.physical_edges.values()
            ) > 1
        )
        is_merge = bool(
            len(incoming.get(index, set())) > 1
            or sum(edge.to_cp == segment.start_slice.edge.from_cp for edge in graph.race.physical_edges.values()) > 1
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
            "previous_occurrences_by_route": lookup["previous_occurrences"].get(index, {}),
            "progress_occurrences_by_route": lookup["progress_occurrences"].get(index, {}),
            "centroid_world": centroids[index].tolist(),
            "features": features,
            "feature_vector": feature_vector(features),
            "frame": frame_dict(frame),
            "geometry_status": "sampled" if len(point_clouds[index]) else "no_collision_geometry",
            "g_i": None,
        })

    route_cycles = {route.route_id: bool(route.is_cycle) for route in routes}
    route_lap_cycles = {record["route_id"]: bool(record["is_lap_cycle"]) for record in route_records}
    edge_lookup = lookup["edge_lookup"]
    # A physical link can be an ordinary edge for one race route and the
    # closing edge for another.  The old single ``is_cycle`` flag per link
    # could not represent that case and discarded one route's occurrences.
    # Group occurrences by their route-local closure flag instead.
    link_pairs = {(int(link["source"]), int(link["target"])) for link in links}
    for key in edge_lookup:
        if (key[1], key[2]) not in link_pairs:
            raise ValueError(
                f"route {key[0]} edge {key[1]}->{key[2]} occurrence {key[-1]} "
                "has no physical link"
            )
    occurrences_by_link_route: dict[tuple[int, int, int], list[tuple]] = defaultdict(list)
    for key in edge_lookup:
        occurrences_by_link_route[(key[1], key[2], key[0])].append(key)

    edge_specs = []
    for link in links:
        source, target = int(link["source"]), int(link["target"])
        route_ids = sorted(int(route) for route in link.get("routes", []))
        by_closure: dict[bool, set[int]] = {False: set(), True: set()}
        for route_id in route_ids:
            matches = occurrences_by_link_route.get((source, target, route_id), [])
            if not matches:
                raise ValueError(
                    f"physical link {source}->{target} has no occurrence for "
                    f"route {route_id}; route/link progress mapping is inconsistent"
                )
            for key in matches:
                by_closure[bool(key[3])].add(route_id)
        for is_cycle_edge in (False, True):
            ids = sorted(by_closure[is_cycle_edge])
            # Keep an unannotated physical link for full terrain coverage.
            if ids or not route_ids:
                edge_specs.append((source, target, is_cycle_edge, ids, link))
    edge_specs.sort(key=lambda item: (item[0], item[1], item[2]))
    edges: list[dict] = []
    forward_edge_ids: dict[tuple[int, int, bool], int] = {}

    def make_edge(
        source: int,
        target: int,
        is_cycle_edge: bool,
        route_ids: list[int],
        link: dict,
        reverse_of: Optional[int] = None,
        delta_override: Optional[dict[str, float]] = None,
        route_occurrences_override: Optional[list[dict]] = None,
    ) -> int:
        delta_by_route: dict[str, float] = {}
        route_occurrences = (
            [dict(item) for item in route_occurrences_override]
            if route_occurrences_override is not None else []
        )
        for route_id in ([] if route_occurrences_override is not None else route_ids):
            matches = [
                (key, value) for key, value in edge_lookup.items()
                if key[0] == route_id and key[1] == source and key[2] == target
                and key[3] == is_cycle_edge
            ]
            if matches:
                matches.sort(key=lambda item: item[0][-1])
                key, value = matches[0]
                delta_by_route[str(route_id)] = float(value)
                # A complete race can traverse the same physical edge on
                # several laps.  Keep every occurrence, not just the first.
                for key, value in matches:
                    route_occurrences.append({
                        "route_id": int(route_id),
                        "occurrence": int(key[-1]),
                        "delta_progress": float(value),
                    })
            else:
                # A link marked as belonging to a route must have a matching
                # route occurrence.  Guessing from primary node values would
                # fabricate occurrence zero and can hide split/lap mapping
                # errors, so treat this as an internal assembly error.
                raise ValueError(
                    f"physical link {source}->{target} has no occurrence for "
                    f"route {route_id}; route/link progress mapping is inconsistent"
                )
        if delta_override is not None:
            delta_by_route = {str(route): float(-value) for route, value in delta_override.items()}
            route_occurrences = [
                {**item, "delta_progress": -float(item["delta_progress"])}
                for item in route_occurrences
            ]
        primary_delta = delta_by_route.get(str(route_ids[0]), 0.0) if route_ids else 0.0
        displacement = centroids[target] - centroids[source]
        delta_xyz = transform_vector(displacement, frames[source])
        # This record's route IDs are exactly the routes with an occurrence
        # carrying this closure flag.  Do not infer closure from the shared
        # physical pair, which may be ordinary for another route.
        closing_routes = sorted(route_ids) if is_cycle_edge else []
        physical_pair = (target, source) if reverse_of is not None else (source, target)
        edge = {
            "edge_id": len(edges),
            "source": int(source),
            "target": int(target),
            "routes": [int(route) for route in route_ids],
            "is_reverse": reverse_of is not None,
            # Retain the legacy route-closure flag, but do not confuse it with
            # the physical graph flag stored below and in graph.json.
            "is_cycle": bool(is_cycle_edge),
            "cycle_scope": "route_traversal_closure",
            "physical_is_cycle": bool(physical_pair in physical_cycle_pairs),
            "route_closing_by_route": {str(route): True for route in closing_routes},
            "kmp_edges": link.get("kmp_edges", []),
            "split_flag": bool(len(outgoing.get(source, set())) > 1),
            "merge_flag": bool(len(incoming.get(target, set())) > 1),
            "delta_xyz": delta_xyz.tolist(),
            "delta_progress": float(primary_delta),
            "delta_progress_by_route": delta_by_route,
            "route_occurrences": route_occurrences,
            "reverse_of": reverse_of,
        }
        if link.get("route_only", False):
            edge["route_only"] = True
        edges.append(edge)
        return edge["edge_id"]

    for source, target, is_cycle_edge, route_ids, link in edge_specs:
        edge_id = make_edge(source, target, is_cycle_edge, route_ids, link)
        forward_edge_ids[(source, target, is_cycle_edge)] = edge_id
    if config.add_reverse_edges:
        for source, target, is_cycle_edge, route_ids, link in edge_specs:
            forward_id = forward_edge_ids[(source, target, is_cycle_edge)]
            make_edge(
                target, source, is_cycle_edge, route_ids, link,
                reverse_of=forward_id,
                delta_override=edges[forward_id]["delta_progress_by_route"],
                route_occurrences_override=edges[forward_id]["route_occurrences"],
            )

    primary_route = routes[0] if routes else None
    primary_route_id = primary_route.route_id if primary_route else None
    route_count = len(route_records)
    graph_summary = {
        "track": track_name,
        "is_cycle": bool(physical_cycle),
        "cycle_scope": "physical_terrain_forward_edges",
        "physical": {
            "is_cycle": bool(physical_cycle),
            "cycle_edge_count": int(physical_cycle_edges),
            "forward_edge_count": len(physical_links),
            "kmp_edge_count": len(analysis.physical_edges),
            "covered_kmp_edge_count": len(analysis.physical_edges),
            "excluded_kmp_edges": [list(edge.key) for edge in analysis.excluded_edges],
            "reverse_edges_are_not_physical": True,
        },
        "race": {
            # Version the serialized progress semantics separately from the
            # neutral structural output contract, which remains backward
            # compatible with retained historical datasets.
            "progress_schema_version": 1,
            "non_looping": bool(analysis.non_looping),
            "start_lap_checkpoint": analysis.start_lap,
            "finish_lap_checkpoint": analysis.finish_lap,
            "lap_counters": list(analysis.lap_counters),
            "required_lap_counter_crossings": int(analysis.required_lap_counter_crossings),
            "stage_info": dict(kmp_record.get("stage_info") or {}),
            "lap_count_semantics": "required_lap_counter_crossings_not_geometry_multiplier",
            "route_count": route_count,
        },
        "primary_route_is_cycle": bool(route_cycles.get(primary_route_id, False)),
        "all_routes_cycle": bool(route_cycles) and all(route_cycles.values()),
        "has_open_race_routes": any(not value for value in route_cycles.values()),
        "route_cycles": {str(route): bool(value) for route, value in sorted(route_cycles.items())},
        "route_lap_cycles": {str(route): bool(value) for route, value in sorted(route_lap_cycles.items())},
        "has_open_lap_routes": any(not value for value in route_lap_cycles.values()),
        "lap_start_checkpoint": analysis.start_lap,
        "lap_finish_checkpoint": analysis.finish_lap,
        "kmp_start": {
            "position": graph.start_points[0].get("position") if graph.start_points else None,
            "route": primary_route_id,
            "edge": list(primary_route.start_edge_key) if primary_route else None,
            "t": float(primary_route.start_t) if primary_route else None,
            "distance_m": float(primary_route.start_distance_m) if primary_route else None,
        },
        "node_count": len(nodes),
        "edge_count": len(edges),
        "forward_edge_count": len(links),
        "cycle_edge_count": int(physical_cycle_edges),
        "route_cycle_edge_count": sum(edge["is_cycle"] and not edge["is_reverse"] for edge in edges),
        "reverse_edge_count": sum(edge["is_reverse"] for edge in edges),
        "route_count": route_count,
        "feature_names": FEATURE_NAMES,
        "feature_vector_includes_g_i": False,
        "geometry_embedding": {"field": "g_i", "status": "deferred_l1g_pretraining"},
        "normalization": {"point_field": "points_normalized", "status": "dataset_post_pass"},
        "item_boxes": item_stats,
        "warnings": route_warnings + list(analysis.warnings),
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
