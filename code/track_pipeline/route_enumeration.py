"""KMP lap-route enumeration shared by loading and race analysis.

This module is deliberately below :mod:`track_pipeline.race`: it depends only
on configuration, geometry, and data models.  ``checkpoints.py`` re-exports
these names for callers of the original loading API.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .config import PipelineConfig
from .geometry import closest_point_on_segment_2d, edge_midline, slice_length_m
from .models import CheckpointEdge, CheckpointGraph, Route, Segment, Slice

EPS = 1e-9


@dataclass
class RouteComputation:
    """Routes and non-fatal warnings produced by route enumeration."""

    routes: List[Route]
    warnings: List[str]


def _route_start_parameter(graph: CheckpointGraph, edge: CheckpointEdge, config: PipelineConfig):
    if config.start_mode == "lap_counter" or not graph.start_points:
        return 0.0, 0.0
    start = graph.start_points[0]
    point = np.asarray(start["position"], dtype=np.float64)[[0, 2]]
    a, b = edge_midline(graph, edge)
    distance, t, _ = closest_point_on_segment_2d(point, a, b)
    return float(t), float(distance)


def _cycles_for_first_edge(
    graph: CheckpointGraph, first: CheckpointEdge, config: PipelineConfig
) -> List[List[CheckpointEdge]]:
    """Enumerate simple lap cycles whose first edge is ``first``.

    The start vertex is the first edge's source.  A cycle is accepted only when
    it contains the lap-counter checkpoint, preventing unrelated side loops
    from becoming track routes.
    """
    start = first.from_cp
    lap = graph.lap_checkpoint
    if lap is None:
        return []
    cycles: List[List[CheckpointEdge]] = []
    if first.to_cp == start:
        if lap in (start, first.to_cp):
            cycles.append([first])
        return cycles

    def dfs(current: int, path: List[CheckpointEdge], visited: set) -> None:
        if len(cycles) >= config.max_routes or len(path) >= config.max_route_edges:
            return
        for edge in graph.outgoing.get(current, []):
            nxt = edge.to_cp
            if nxt == start:
                if lap in visited or current == lap or start == lap:
                    cycles.append(path + [edge])
                    if len(cycles) >= config.max_routes:
                        return
                continue
            if nxt in visited:
                continue
            dfs(nxt, path + [edge], visited | {nxt})
            if len(cycles) >= config.max_routes:
                return

    dfs(first.to_cp, [first], {start, first.to_cp})
    # Deduplicate in case a malformed KMP contains parallel group definitions.
    unique = []
    seen = set()
    for cycle in cycles:
        key = tuple(edge.key for edge in cycle)
        if key not in seen:
            seen.add(key)
            unique.append(cycle)
    unique.sort(key=lambda c: tuple(edge.key for edge in c))
    return unique[: config.max_routes]


def _lap_cycles_from_lap(graph: CheckpointGraph, config: PipelineConfig) -> List[List[CheckpointEdge]]:
    """Enumerate lap cycles anchored at the explicit lap-counter checkpoint.

    Unlike a cycle search starting at the KMP start edge, this also finds lap
    loops that do not contain that edge.  That distinction matters when the
    kart starts on an approach branch rather than on the lap loop itself.
    """
    lap = graph.lap_checkpoint
    if lap is None:
        return []
    cycles: List[List[CheckpointEdge]] = []
    for first in sorted(graph.outgoing.get(lap, []), key=lambda edge: edge.key):
        cycles.extend(_cycles_for_first_edge(graph, first, config))
    unique: List[List[CheckpointEdge]] = []
    seen = set()
    for cycle in cycles:
        key = tuple(edge.key for edge in cycle)
        if key not in seen:
            seen.add(key)
            unique.append(cycle)
    unique.sort(key=lambda cycle: tuple(edge.key for edge in cycle))
    return unique[: config.max_routes]


def _approach_to_lap(
    graph: CheckpointGraph, first: CheckpointEdge, config: PipelineConfig
) -> Optional[List[CheckpointEdge]]:
    """Return a shortest directed path from a projected start edge to CP0.

    The first edge is included because its partial `[start_t, 1]` portion is
    the beginning of the open approach.  The search stops at the lap counter;
    it never requires the approach to return to the KMP start.
    """
    lap = graph.lap_checkpoint
    if lap is None:
        return None
    queue = deque([([first], {first.from_cp, first.to_cp})])
    while queue:
        path, visited = queue.popleft()
        current = path[-1].to_cp
        if current == lap:
            return path
        if len(path) >= config.max_route_edges:
            continue
        for edge in graph.outgoing.get(current, []):
            if edge.to_cp in visited:
                continue
            queue.append((path + [edge], visited | {edge.to_cp}))
    return None


def _slices_for_edges(
    edges: Sequence[CheckpointEdge],
    start_t: float,
    is_cycle: bool,
) -> list:
    if not edges:
        return []
    first = edges[0]
    t0 = float(np.clip(start_t, 0.0, 1.0))
    result = []
    if t0 < 1.0 - EPS:
        result.append(Slice(first, t0, 1.0))
    result.extend(Slice(edge, 0.0, 1.0) for edge in edges[1:])
    if t0 > EPS and is_cycle:
        result.append(Slice(first, 0.0, t0))
    return result


def route_traversal_components(route: Route, graph: CheckpointGraph) -> list[list[Slice]]:
    """Return route slices grouped by approach and individual lap occurrence.

    The groups are important when a continuous physical segment crosses a lap
    or approach boundary.  Geometry is shared, but those occurrences must not
    be merged into one route node merely because their slice parameters touch.
    """
    if route.lap_edges is None:
        slices = _slices_for_edges(route.edges, route.start_t, route.is_cycle)
        return [slices] if slices else []
    components: list[list[Slice]] = []
    approach = route.edges[: route.approach_edge_count]
    if approach:
        prefix = _slices_for_edges(approach, route.start_t, False)
        if prefix:
            components.append(prefix)
    for _ in range(route.lap_repetitions):
        lap = _slices_for_edges(route.lap_edges, route.lap_start_t, True)
        if lap:
            components.append(lap)
    return components


def route_traversal_slices(route: Route, graph: CheckpointGraph) -> list:
    """Return ordered physical slices for a complete route occurrence.

    Repetitions affect only this route record.  They reuse exactly the same
    physical segments on subsequent laps.
    """
    return [
        slice_
        for component in route_traversal_components(route, graph)
        for slice_ in component
    ]


def route_segment_occurrences(
    graph: CheckpointGraph,
    route: Route,
    segments: list[Segment],
) -> tuple[list[int], list[dict], list[str]]:
    """Align a route traversal with unique physical segment occurrences.

    A route occurrence can cover only part of a segment when the route starts,
    finishes, or crosses an approach/lap boundary inside that segment.  The
    returned ``slices`` are therefore the exact route-covered portions, not the
    whole segment.  Their lengths sum to the route's midline length while each
    physical terrain interval still belongs to exactly one segment.
    """
    by_edge: dict[tuple[int, int], list[tuple[float, float, int]]] = defaultdict(list)
    for segment in segments:
        for slice_ in segment.slices:
            if slice_.t_end - slice_.t_start <= EPS:
                continue
            by_edge[slice_.edge.key].append(
                (float(slice_.t_start), float(slice_.t_end), int(segment.segment_id))
            )
    for values in by_edge.values():
        values.sort(key=lambda item: (item[0], item[1], item[2]))

    ids: list[int] = []
    occurrences: list[dict] = []
    warnings: list[str] = []
    for component_index, component in enumerate(route_traversal_components(route, graph)):
        component_start = len(occurrences)
        previous: dict | None = None
        for route_slice in component:
            if route_slice.t_end - route_slice.t_start <= EPS:
                continue
            overlaps = []
            for start, end, segment_id in by_edge.get(route_slice.edge.key, []):
                a = max(float(route_slice.t_start), start)
                b = min(float(route_slice.t_end), end)
                if b - a > EPS:
                    overlaps.append((a, b, segment_id))
            overlaps.sort(key=lambda item: (item[0], item[1], item[2]))
            if not overlaps:
                warnings.append(
                    f"route {route.route_id} has no physical segment for "
                    f"{route_slice.edge.key} [{route_slice.t_start:.9f}, {route_slice.t_end:.9f}]"
                )
                previous = None
                continue
            for a, b, segment_id in overlaps:
                covered = Slice(route_slice.edge, a, b)
                # Merge only contiguous pieces within one approach/lap group.
                # A repeated lap or a separate approach always gets a new
                # occurrence, even when it reuses the same physical node.
                if (
                    previous is not None
                    and previous["segment_id"] == segment_id
                    and len(previous["slices"]) > 0
                ):
                    previous["slices"].append(covered)
                    previous["length_m"] += float(slice_length_m(graph, covered))
                else:
                    previous = {
                        "segment_id": int(segment_id),
                        "slices": [covered],
                        "length_m": float(slice_length_m(graph, covered)),
                        "component": int(component_index),
                    }
                    occurrences.append(previous)
                    ids.append(int(segment_id))
        if len(occurrences) == component_start and component:
            warnings.append(
                f"route {route.route_id} component {component_index} has no physical nodes"
            )

    expected = sum(
        float(slice_length_m(graph, slice_))
        for component in route_traversal_components(route, graph)
        for slice_ in component
    )
    actual = float(sum(item["length_m"] for item in occurrences))
    if abs(expected - actual) > 1e-5:
        warnings.append(
            f"route {route.route_id} physical occurrence length {actual:.9f} "
            f"does not match traversal length {expected:.9f}"
        )
    return ids, occurrences, warnings


def enumerate_routes(graph: CheckpointGraph, config: PipelineConfig) -> RouteComputation:
    """Choose the KMP start edge and enumerate alternative lap routes."""
    warnings: List[str] = []
    if not graph.edges:
        return RouteComputation(routes=[], warnings=["checkpoint graph has no usable edges"])

    lap = graph.lap_checkpoint
    if lap is None:
        return RouteComputation(
            routes=[],
            warnings=["checkpoint graph has no lap_counter; lap routes cannot be identified"],
        )
    start_point = None
    if graph.start_points:
        start_point = np.asarray(graph.start_points[0]["position"], dtype=np.float64)[[0, 2]]

    if config.start_mode == "kmp" and start_point is not None:
        ranked = []
        for edge in graph.edges.values():
            a, b = edge_midline(graph, edge)
            distance, t, _ = closest_point_on_segment_2d(start_point, a, b)
            ranked.append((distance, edge.key, edge, t))
        ranked.sort(key=lambda item: (item[0], item[1]))
        candidates = [item[2] for item in ranked[: min(16, len(ranked))]]
    else:
        candidates = list(graph.outgoing.get(lap, []))
        if not candidates:
            candidates = list(graph.edges.values())
        candidates.sort(key=lambda e: e.key)

    selected_cycles: List[List[CheckpointEdge]] = []
    selected_edge: Optional[CheckpointEdge] = None
    selected_distance = 0.0
    for edge in candidates:
        cycles = _cycles_for_first_edge(graph, edge, config)
        if cycles:
            selected_cycles = cycles
            selected_edge = edge
            if start_point is not None and config.start_mode == "kmp":
                a, b = edge_midline(graph, edge)
                selected_distance, _, _ = closest_point_on_segment_2d(start_point, a, b)
            break

    if selected_edge is None:
        # Last-resort attempt from the lap counter, even if its start projection
        # was not among the nearest edges.
        for edge in graph.outgoing.get(lap, []):
            cycles = _cycles_for_first_edge(graph, edge, config)
            if cycles:
                selected_cycles = cycles
                selected_edge = edge
                break
    if selected_edge is None:
        warnings.append("could not find a lap cycle containing the lap counter; no routes generated")
        return RouteComputation(routes=[], warnings=warnings)

    # A KMP start can be on an approach branch rather than on the lap loop
    # containing the checkered/lap-counter line.  In that case, do not force a
    # closed lap through the start branch.  Keep CP0-anchored lap routes and add
    # a separate open approach from the projected KMP position to CP0.
    if config.start_mode == "kmp" and start_point is not None:
        lap_cycles = _lap_cycles_from_lap(graph, config)
        if lap_cycles:
            primary_keys = {edge.key for edge in lap_cycles[0]}
            if selected_edge.key not in primary_keys:
                approach = _approach_to_lap(graph, selected_edge, config)
                anchored_cycles = [
                    cycle for cycle in lap_cycles
                    if selected_edge.key not in {edge.key for edge in cycle}
                ]
                if approach and anchored_cycles:
                    start_t, distance = _route_start_parameter(graph, selected_edge, config)
                    offset_routes: List[Route] = [
                        Route(
                            route_id=index,
                            edges=list(cycle),
                            start_t=0.0,
                            start_edge_key=cycle[0].key,
                            start_distance_m=0.0,
                            is_cycle=True,
                            role="lap",
                        )
                        for index, cycle in enumerate(anchored_cycles)
                    ]
                    offset_routes.append(
                        Route(
                            route_id=len(offset_routes),
                            edges=list(approach),
                            start_t=start_t,
                            start_edge_key=selected_edge.key,
                            start_distance_m=distance,
                            is_cycle=False,
                            role="start_approach",
                        )
                    )
                    warnings.append(
                        "KMP start is offset from the primary lap loop; "
                        "generated CP0-anchored lap routes and an open start approach"
                    )
                    if len(anchored_cycles) > 1:
                        warnings.append(
                            f"generated {len(anchored_cycles)} alternative lap routes "
                            "through checkpoint branches"
                        )
                    return RouteComputation(routes=offset_routes, warnings=warnings)

    routes: List[Route] = []
    for cycle in selected_cycles:
        start_t, distance = _route_start_parameter(graph, selected_edge, config)
        routes.append(
            Route(
                route_id=len(routes),
                edges=list(cycle),
                start_t=start_t,
                start_edge_key=selected_edge.key,
                start_distance_m=distance,
            )
        )
    if len(routes) > 1:
        warnings.append(f"generated {len(routes)} alternative lap routes through checkpoint branches")
    return RouteComputation(routes=routes, warnings=warnings)
