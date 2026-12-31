"""Route closure, lap analysis, topology, and route-local progress."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

from .geometry import slice_length_m as _slice_length
from .models import CheckpointGraph, Route, Segment
from .route_enumeration import route_segment_occurrences, route_traversal_slices

EPS = 1e-8


@dataclass
class TopologyResult:
    """Forward/cycle route maps and the derived node adjacency."""

    forward_routes: dict[tuple[int, int], set[int]]
    cycle_routes: dict[tuple[int, int], set[int]]
    outgoing: dict[int, set[int]]
    incoming: dict[int, set[int]]


@dataclass
class RouteLookup:
    """Route-local progress, predecessor, edge, and warning data."""

    progress_by_node: dict[int, dict[str, float]]
    previous_by_node: dict[int, dict[str, Optional[int]]]
    edge_lookup: dict[tuple[int, int, int, bool], float]
    warnings: list[str]


@dataclass
class RouteRecordsResult:
    """Serializable route records plus their internal lookup tables."""

    records: list[dict]
    lookup: RouteLookup


def _route_is_cycle(segments: list[Segment], node_ids: list[int]) -> bool:
    """Return whether a route's first and last cuts close the traversal.

    A full lap may start part-way along its first edge.  In that case the last
    slice is the complementary partial piece of the *same* edge.  If the start
    is checkpoint-aligned, the last checkpoint instead equals the first one.
    """
    if not node_ids:
        return False
    first = segments[node_ids[0]].start_slice
    last = segments[node_ids[-1]].end_slice
    partial_same_edge = (
        first.edge.key == last.edge.key
        and first.t_start > EPS
        and last.t_end < 1.0 - EPS
        and abs(float(first.t_start) - float(last.t_end)) <= EPS
    )
    checkpoint_aligned = first.edge.from_cp == last.edge.to_cp
    return bool(partial_same_edge or checkpoint_aligned)


def _route_lap_cycle(
    graph: CheckpointGraph,
    route: Route,
    route_closed: bool,
    parts: list[Segment],
) -> dict:
    """Describe lap closure separately from closure of the route traversal.

    Lap closure is anchored at the explicit lap-counter checkpoint.  A closed
    traversal containing one lap boundary has a wraparound lap; an open
    traversal needs two distinct lap boundaries.  The KMP start is deliberately
    absent from this test because it can lie in the middle of an edge.
    """
    lap = graph.lap_checkpoint if graph.checkpoints else None
    edges = list(route.edges)
    vertices = [edges[0].from_cp] + [edge.to_cp for edge in edges] if edges else []
    occurrences = [index for index, vertex in enumerate(vertices) if vertex == lap]
    empty = {
        "is_cycle": False,
        "lap_start_checkpoint": None,
        "lap_finish_checkpoint": None,
        "lap_occurrences": occurrences,
        "lap_occurrence_distances_m": [],
        "lap_start_distance_m": None,
        "lap_finish_distance_m": None,
        "lap_wraps_route_start": False,
    }
    if lap is None or not edges:
        return empty

    events: list[float] = []
    total = 0.0
    # Use the route traversal, not the shared physical nodes: a continuous
    # segment can contain both approach and lap portions and may be reused by
    # several lap occurrences.
    for slice_ in route_traversal_slices(route, graph):
        length = _slice_length(graph, slice_)
        if abs(float(slice_.t_start)) <= EPS and slice_.edge.from_cp == lap:
            events.append(total)
        if abs(float(slice_.t_end) - 1.0) <= EPS and slice_.edge.to_cp == lap:
            events.append(total + length)
        total += length
    if total <= EPS:
        return empty
    events.sort()

    def deduplicate(values: list[float]) -> list[float]:
        result: list[float] = []
        for value in sorted(values):
            if not result or abs(value - result[-1]) > EPS:
                result.append(float(value))
        return result

    raw_events = deduplicate(events)
    if route_closed:
        # Distance zero and distance total are the same point on a closed
        # traversal.  Modulo also handles a lap line at either route endpoint.
        events = [float(value % total) for value in raw_events]
        events = [0.0 if value < EPS or total - value <= EPS else value for value in events]
        events = deduplicate(events)
    else:
        events = raw_events

    if route_closed:
        closed = bool(events)
        wraps = len(events) == 1
    else:
        closed = len(events) >= 2 and events[1] - events[0] > EPS
        wraps = False
    if not closed:
        return {**empty, "lap_occurrence_distances_m": raw_events}
    start_distance = events[0]
    finish_distance = events[1] if len(events) >= 2 and not wraps else start_distance
    return {
        "is_cycle": True,
        "lap_start_checkpoint": int(lap),
        "lap_finish_checkpoint": int(lap),
        "lap_occurrences": occurrences,
        "lap_occurrence_distances_m": raw_events,
        "lap_start_distance_m": float(start_distance),
        "lap_finish_distance_m": float(finish_distance),
        "lap_wraps_route_start": bool(wraps),
    }


def _topology(
    routes: list[Route],
    route_segment_ids: list[list[int]],
    provisional_links: list[dict],
    route_cycles: dict[int, bool],
) -> TopologyResult:
    forward_routes: dict[tuple[int, int], set[int]] = defaultdict(set)
    cycle_routes: dict[tuple[int, int], set[int]] = defaultdict(set)
    route_closing_keys = set()
    for route, ids in zip(routes, route_segment_ids):
        for source, target in zip(ids, ids[1:]):
            forward_routes[(source, target)].add(route.route_id)
        if ids:
            closing_key = (ids[-1], ids[0])
            route_closing_keys.add(closing_key)
            if route_cycles.get(route.route_id, False):
                cycle_routes[closing_key].add(route.route_id)
    # Preserve provisional topology not represented by a route sequence.  A
    # synthetic open route's closing link must not turn it into a cycle.
    for link in provisional_links:
        key = (int(link["source"]), int(link["target"]))
        if key in route_closing_keys:
            continue
        if key not in forward_routes and key not in cycle_routes:
            forward_routes[key].update(int(route) for route in link.get("routes", []))

    outgoing: dict[int, set[int]] = defaultdict(set)
    incoming: dict[int, set[int]] = defaultdict(set)
    for source, target in forward_routes:
        outgoing[source].add(target)
        incoming[target].add(source)
    return TopologyResult(
        forward_routes=forward_routes,
        cycle_routes=cycle_routes,
        outgoing=outgoing,
        incoming=incoming,
    )


def _route_records(
    graph: CheckpointGraph,
    segments: list[Segment],
    routes: list[Route],
    route_segment_ids: list[list[int]],
    route_cycles: dict[int, bool],
) -> RouteRecordsResult:
    """Compute lap-relative progress and route-local predecessor/edge data."""
    lap = graph.lap_checkpoint if graph.checkpoints else None
    route_records = []
    progress_by_node: dict[int, dict[str, float]] = defaultdict(dict)
    previous_by_node: dict[int, dict[str, Optional[int]]] = defaultdict(dict)
    edge_lookup: dict[tuple[int, int, int, bool], float] = {}
    warnings = []

    for route, ids in zip(routes, route_segment_ids):
        if not ids:
            continue
        is_cycle = bool(route_cycles.get(route.route_id, False))
        is_start_approach = getattr(route, "role", "lap") == "start_approach"
        generated_ids, occurrences, occurrence_warnings = route_segment_occurrences(
            graph, route, segments
        )
        if generated_ids == list(ids):
            lengths = [float(item["length_m"]) for item in occurrences]
            warnings.extend(occurrence_warnings)
        else:
            parts = [segments[node_id] for node_id in ids]
            lengths = [sum(_slice_length(graph, slice_) for slice_ in part.slices) for part in parts]
        total = float(sum(lengths))
        if total <= EPS:
            warnings.append(f"route {route.route_id} has zero lap length")
            continue

        # Locate the lap-counter line in the route's traversal, including the
        # partial first/last edge pieces created by the KMP start projection.
        events = []
        cursor = 0.0
        for slice_ in route_traversal_slices(route, graph):
            length = _slice_length(graph, slice_)
            if lap is not None:
                if abs(float(slice_.t_start)) <= EPS and slice_.edge.from_cp == lap:
                    events.append(cursor)
                if abs(float(slice_.t_end) - 1.0) <= EPS and slice_.edge.to_cp == lap:
                    events.append(cursor + length)
            cursor += length
        if is_start_approach:
            # An approach ends at CP0; it is not a lap-relative cyclic route.
            # Keep its progress linear and record the distance to that boundary.
            lap_distance = float(total) if events else 0.0
            if not events:
                warnings.append(f"start approach {route.route_id} does not reach lap checkpoint {lap}")
        elif events:
            lap_distance = float(events[0] % total)
        else:
            lap_distance = 0.0
            warnings.append(f"route {route.route_id} does not contain lap checkpoint {lap}")

        entries = []
        cursor = 0.0
        for index, (node_id, length) in enumerate(zip(ids, lengths)):
            midpoint_distance = cursor + length / 2.0
            if is_start_approach:
                progress = float(midpoint_distance / total)
            else:
                progress = float(((midpoint_distance - lap_distance) % total) / total)
            if index > 0:
                previous = ids[index - 1]
            elif is_cycle and len(ids) > 1:
                previous = ids[-1]
            else:
                previous = None
            entry = {
                "node_id": int(node_id),
                "start_distance_m": float(cursor),
                "mid_distance_m": float(midpoint_distance),
                "length_m": float(length),
                "progress": progress,
                "previous_node": previous,
            }
            entries.append(entry)
            progress_by_node[node_id][str(route.route_id)] = progress
            previous_by_node[node_id][str(route.route_id)] = previous
            cursor += length

        edge_entries = []
        for index, entry in enumerate(entries):
            is_cycle_edge = index == len(entries) - 1 and is_cycle
            if index + 1 < len(entries):
                target_entry = entries[index + 1]
            elif is_cycle_edge:
                target_entry = entries[0]
            else:
                continue
            source_id = entry["node_id"]
            target_id = target_entry["node_id"]
            if source_id == target_id:
                delta_progress = 0.0
            else:
                delta_progress = float((target_entry["progress"] - entry["progress"]) % 1.0)
            edge_entry = {
                "source": int(source_id),
                "target": int(target_id),
                "is_cycle": bool(is_cycle_edge),
                "delta_progress": delta_progress,
            }
            edge_entries.append(edge_entry)
            edge_lookup[(route.route_id, source_id, target_id, bool(is_cycle_edge))] = delta_progress

        route_records.append({
            "route_id": int(route.route_id),
            "total_length_m": total,
            "lap_distance_m": lap_distance,
            "nodes": entries,
            "edges": edge_entries,
        })

    lookup = RouteLookup(
        progress_by_node=progress_by_node,
        previous_by_node=previous_by_node,
        edge_lookup=edge_lookup,
        warnings=warnings,
    )
    return RouteRecordsResult(records=route_records, lookup=lookup)
