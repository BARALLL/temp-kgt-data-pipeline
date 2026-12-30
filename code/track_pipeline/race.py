"""KMP-derived physical coverage and complete race traversals.

The checkpoint graph is a description of race logic as well as terrain.  This
module keeps those meanings separate: ``RaceAnalysis.physical_edges`` is the
coverage graph used for sampling, while ``Route`` objects describe the ordered
player traversal.  No track-name or lap-count topology shortcuts are used.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Iterable, Optional, Sequence

import numpy as np

from .config import PipelineConfig
from .geometry import closest_point_on_segment_2d, edge_midline, slice_length_m
from .models import CheckpointEdge, CheckpointGraph, RaceAnalysis, Route
from .route_enumeration import _slices_for_edges, enumerate_routes, route_traversal_slices

EPS = 1e-9


def _outgoing(edges: dict[tuple[int, int], CheckpointEdge]) -> dict[int, list[CheckpointEdge]]:
    result: dict[int, list[CheckpointEdge]] = defaultdict(list)
    for edge in edges.values():
        result[edge.from_cp].append(edge)
    for values in result.values():
        values.sort(key=lambda edge: edge.key)
    return dict(result)


def _cycles(
    edges: dict[tuple[int, int], CheckpointEdge],
    start: int,
    config: PipelineConfig,
) -> list[list[CheckpointEdge]]:
    """Enumerate simple directed cycles anchored at ``start``."""
    outgoing = _outgoing(edges)
    cycles: list[list[CheckpointEdge]] = []

    def visit(current: int, path: list[CheckpointEdge], visited: set[int]) -> None:
        if len(cycles) >= config.max_routes or len(path) >= config.max_route_edges:
            return
        for edge in outgoing.get(current, []):
            target = edge.to_cp
            if target == start:
                cycles.append(path + [edge])
                if len(cycles) >= config.max_routes:
                    return
                continue
            if target in visited:
                continue
            visit(target, path + [edge], visited | {target})
            if len(cycles) >= config.max_routes:
                return

    for first in outgoing.get(start, []):
        visit(first.to_cp, [first], {start, first.to_cp})
        if len(cycles) >= config.max_routes:
            break
    unique: list[list[CheckpointEdge]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for cycle in cycles:
        key = tuple(edge.key for edge in cycle)
        if key not in seen:
            seen.add(key)
            unique.append(cycle)
    unique.sort(key=lambda cycle: tuple(edge.key for edge in cycle))
    return unique[: config.max_routes]


def _paths(
    edges: dict[tuple[int, int], CheckpointEdge],
    start: int,
    finish: int,
    config: PipelineConfig,
) -> list[list[CheckpointEdge]]:
    """Enumerate simple directed start-to-finish paths."""
    if start == finish:
        return [[]]
    outgoing = _outgoing(edges)
    result: list[list[CheckpointEdge]] = []

    def visit(current: int, path: list[CheckpointEdge], visited: set[int]) -> None:
        if len(result) >= config.max_routes or len(path) >= config.max_route_edges:
            return
        for edge in outgoing.get(current, []):
            target = edge.to_cp
            if target == finish:
                result.append(path + [edge])
                if len(result) >= config.max_routes:
                    return
                continue
            if target in visited:
                continue
            visit(target, path + [edge], visited | {target})
            if len(result) >= config.max_routes:
                return

    visit(start, [], {start})
    unique: list[list[CheckpointEdge]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for path in result:
        key = tuple(edge.key for edge in path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    unique.sort(key=lambda path: tuple(edge.key for edge in path))
    return unique[: config.max_routes]


def _shortest_path(
    edges: dict[tuple[int, int], CheckpointEdge],
    start: int,
    finish: int,
    *,
    max_edges: int,
) -> Optional[list[CheckpointEdge]]:
    if start == finish:
        return []
    outgoing = _outgoing(edges)
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        current, path = queue.popleft()
        if len(path) >= max_edges:
            continue
        for edge in outgoing.get(current, []):
            if edge.to_cp in visited:
                continue
            next_path = path + [edge]
            if edge.to_cp == finish:
                return next_path
            visited.add(edge.to_cp)
            queue.append((edge.to_cp, next_path))
    return None


def _has_cycle(edges: dict[tuple[int, int], CheckpointEdge]) -> bool:
    outgoing = _outgoing(edges)
    state: dict[int, int] = {}

    def visit(node: int) -> bool:
        state[node] = 1
        for edge in outgoing.get(node, []):
            target = edge.to_cp
            if state.get(target) == 1:
                return True
            if state.get(target, 0) == 0 and visit(target):
                return True
        state[node] = 2
        return False

    return any(visit(node) for node in list(outgoing) if state.get(node, 0) == 0)


def _project(point: Sequence[float], edge: CheckpointEdge, graph: CheckpointGraph) -> tuple[float, float]:
    a, b = edge_midline(graph, edge)
    distance, t, _ = closest_point_on_segment_2d(
        np.asarray(point, dtype=np.float64)[[0, 2]], a, b
    )
    return float(distance), float(t)


def _nearest_edge(
    graph: CheckpointGraph,
    edges: dict[tuple[int, int], CheckpointEdge],
    point: Sequence[float],
    *,
    allowed: Optional[set[tuple[int, int]]] = None,
) -> Optional[tuple[CheckpointEdge, float, float]]:
    ranked = []
    for edge in edges.values():
        if allowed is not None and edge.key not in allowed:
            continue
        distance, t = _project(point, edge, graph)
        ranked.append((distance, edge.key, edge, t))
    ranked.sort(key=lambda item: (item[0], item[1]))
    if not ranked:
        return None
    _, _, edge, t = ranked[0]
    return edge, t, float(ranked[0][0])


def _terminal_checkpoint(
    graph: CheckpointGraph,
    edges: dict[tuple[int, int], CheckpointEdge],
    start: int,
    record: dict,
) -> Optional[int]:
    outgoing = _outgoing(edges)
    reachable = {start}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for edge in outgoing.get(current, []):
            if edge.to_cp not in reachable:
                reachable.add(edge.to_cp)
                queue.append(edge.to_cp)
    terminals = sorted(node for node in reachable if not outgoing.get(node))
    if not terminals:
        return None
    if len(terminals) == 1:
        return terminals[0]
    # Never choose the lowest checkpoint ID merely because several terminals
    # exist.  A second KTPT can disambiguate the finish, but only when it gives
    # a unique nearest terminal; otherwise the KMP is ambiguous and must not
    # produce a silently arbitrary race route.
    starts = graph.start_points
    if len(starts) > 1:
        point = np.asarray(starts[1]["position"], dtype=np.float64)[[0, 2]]
        # Checkpoint centers and KTPT positions are both in metres here.
        ranked = sorted(
            (float(np.linalg.norm(point - graph.checkpoints[node].center)), node)
            for node in terminals
        )
        if abs(ranked[0][0] - ranked[1][0]) <= EPS:
            raise ValueError(
                f"open KMP graph has ambiguous finish checkpoints {terminals}; "
                "the second start point does not disambiguate them"
            )
        return ranked[0][1]
    raise ValueError(
        f"open KMP graph has ambiguous finish checkpoints {terminals}; "
        "a unique finish or a disambiguating second start point is required"
    )


def _race_reset_edge(
    canonical: Sequence[CheckpointEdge],
    graph: CheckpointGraph,
    start_lap: int,
    last_lap: int,
) -> Optional[CheckpointEdge]:
    """Select the unambiguous last-lap-group transition back to the start lap.

    A single transition into the start checkpoint is unambiguous even when a
    synthetic/legacy KMP lacks group metadata.  With multiple incoming
    transitions, group links are required; otherwise retaining every edge is
    safer than guessing which one is race/reset logic.
    """
    incoming = [
        edge for edge in canonical
        if edge.to_cp == start_lap and edge.kind == "transition"
    ]
    if not incoming:
        return None
    start_group = graph.checkpoints[start_lap].group
    last_group = graph.checkpoints[last_lap].group
    matched = []
    for edge in incoming:
        from_group = edge.from_group
        to_group = edge.to_group
        if from_group is None:
            from_group = graph.checkpoints[edge.from_cp].group
        if to_group is None:
            to_group = graph.checkpoints[edge.to_cp].group
        if (
            start_group is not None and last_group is not None
            and from_group == last_group and to_group == start_group
        ):
            matched.append(edge)
    if len(matched) == 1:
        return matched[0]
    if matched:
        return None
    all_incoming = [
        edge for edge in graph.edges.values()
        if edge.to_cp == start_lap and edge.kind == "transition"
    ]
    if len(incoming) == 1 and len(all_incoming) == 1:
        return incoming[0]
    return None


def analyze_race(graph: CheckpointGraph, config: PipelineConfig, record: dict) -> RaceAnalysis:
    """Derive race format and the physical coverage edge set from KMP data.

    A single CP0 loop retains its closing transition: it is physical terrain
    for a looping track.  When ordered KMP data contains multiple lap counters,
    the requested lap-counter crossing identifies an open race finish and the
    final group transition back to the first lap counter is the explicit
    race/reset exception.  Other edges, including the return/approach terrain,
    remain in the physical graph.
    """
    lap_counters = sorted(
        checkpoint.index for checkpoint in graph.checkpoints.values()
        if checkpoint.type == "lap_counter"
    )
    if not lap_counters:
        raise ValueError("KMP record contains no lap_counter checkpoint")
    start_lap = next(
        (checkpoint.index for checkpoint in graph.checkpoints.values()
         if checkpoint.type == "lap_counter" and checkpoint.prev is None),
        lap_counters[0],
    )
    stage = record.get("stage_info") or {}
    required = max(1, int(stage.get("lap_count", 1) or 1))
    cycles = _cycles(graph.edges, start_lap, config)
    warnings: list[str] = []
    excluded: list[CheckpointEdge] = []
    physical = dict(graph.edges)
    non_looping = False
    finish_lap: Optional[int] = start_lap
    race_paths = cycles

    if len(lap_counters) > 1 and cycles:
        # Prefer the KMP cycle containing the most ordered lap-counter events;
        # ties are resolved by checkpoint edge order, never by track name.
        def lap_sequence(cycle: list[CheckpointEdge]) -> list[int]:
            vertices = [start_lap] + [edge.to_cp for edge in cycle]
            return [start_lap] + [
                node for node in vertices[1:-1] if node in lap_counters
            ]

        canonical = min(
            cycles,
            key=lambda cycle: (
                -len(lap_sequence(cycle)),
                tuple(edge.key for edge in cycle),
            ),
        )
        sequence = lap_sequence(canonical)
        finish_index = min(required, len(sequence) - 1)
        finish_lap = sequence[finish_index]
        if required >= len(sequence):
            warnings.append(
                f"lap_count={required} exceeds the {len(sequence) - 1} "
                "subsequent lap-counter crossings in the KMP order; using the last one"
            )
        last_lap = sequence[-1]
        closing = _race_reset_edge(canonical, graph, start_lap, last_lap)
        if closing is not None:
            excluded = [closing]
            physical = {key: edge for key, edge in graph.edges.items() if key != closing.key}
            non_looping = True
            race_paths = _paths(physical, start_lap, finish_lap, config)
            if not race_paths:
                warnings.append(
                    f"no KMP path from lap counter {start_lap} to finish {finish_lap} "
                    "after applying the race/reset exception"
                )
            if _has_cycle(physical):
                warnings.append(
                    "the physical coverage graph still has a cycle after the "
                    "last-lap-counter/CP0 exception; physical and race flags remain independent"
                )
            warnings.append(
                f"open race traversal derived from KMP lap counters {sequence}; "
                f"excluded race/reset closing edge {closing.key}"
            )
        else:
            warnings.append(
                "multiple lap counters were found, but no explicit last-lap-counter/CP0 "
                "closing transition could be derived; retaining the physical loop"
            )
            non_looping = False
            finish_lap = start_lap
            race_paths = cycles
    elif not cycles:
        # An actually open KMP graph is a valid one-lap A-to-B representation.
        # Do not manufacture a closing edge to make it cyclic.
        finish_lap = _terminal_checkpoint(graph, graph.edges, start_lap, record)
        if finish_lap is None:
            raise ValueError("open KMP graph has no derivable finish checkpoint")
        non_looping = True
        race_paths = _paths(graph.edges, start_lap, finish_lap, config)
        warnings.append(
            f"open KMP checkpoint graph derived finish checkpoint {finish_lap}; "
            "no closing edge was added"
        )

    analysis = RaceAnalysis(
        start_lap=start_lap,
        lap_counters=lap_counters,
        finish_lap=finish_lap,
        non_looping=non_looping,
        required_lap_counter_crossings=required,
        physical_edges=physical,
        excluded_edges=excluded,
        race_paths=race_paths,
        warnings=warnings,
    )
    graph.race = analysis
    graph.warnings.extend(warnings)
    return analysis


def _rotate_to_lap(
    lap: Route, start_lap: int
) -> list[CheckpointEdge]:
    for index, edge in enumerate(lap.edges):
        if edge.from_cp == start_lap:
            return list(lap.edges[index:]) + list(lap.edges[:index])
    return list(lap.edges)


def _route_from_lap(
    lap: Route,
    repetitions: int,
    *,
    approach: Optional[Route] = None,
    route_id: int = 0,
    graph: Optional[CheckpointGraph] = None,
    start_lap: Optional[int] = None,
) -> Route:
    """Convert a lap cycle into a complete start-to-finish race route.

    A KTPT behind CP0 first enters the lap loop; that entry is not a completed
    lap.  A start after CP0 instead reaches CP0 as its first completed crossing.
    This distinction keeps ordinary and section-based lap counting consistent
    without changing the physical graph.
    """
    if start_lap is None and graph is not None:
        start_lap = graph.race.start_lap if graph.race is not None else lap.edges[0].from_cp
    if start_lap is None:
        start_lap = lap.edges[0].from_cp
    full_cycle = _rotate_to_lap(lap, start_lap)
    prefix: list[CheckpointEdge] = []
    start_t = float(lap.start_t)
    start_distance = float(lap.start_distance_m)
    start_edge = lap.start_edge_key
    lap_entry_prefix = False
    prefix_kind = "none"
    closed = False

    if approach is not None:
        prefix = list(approach.edges)
        prefix_kind = "separate_approach"
        start_t = float(approach.start_t)
        start_distance = float(approach.start_distance_m)
        start_edge = approach.start_edge_key
        lap_entry_prefix = True
        full_repetitions = repetitions
    else:
        first = lap.edges[0]
        at_lap_start = (
            (first.from_cp == start_lap and start_t <= EPS)
            or (first.to_cp == start_lap and start_t >= 1.0 - EPS)
        )
        if at_lap_start:
            # Normalize a projection at the end of an incoming edge to the
            # outgoing CP0 edge at t=0.
            start_t = 0.0
            start_edge = full_cycle[0].key
            full_repetitions = repetitions
            closed = True
        elif first.to_cp == start_lap:
            # The initial partial incoming edge enters the lap loop.  It is
            # followed by the requested number of completed laps.
            prefix = [first]
            prefix_kind = "incoming_lap_entry"
            lap_entry_prefix = True
            full_repetitions = repetitions
        else:
            # The start is after CP0 in race order.  The path to CP0 is the
            # first completed crossing; only subsequent full cycles remain.
            prefix_kind = "partial_lap"
            to_lap: list[CheckpointEdge] = []
            for edge in lap.edges:
                to_lap.append(edge)
                if edge.to_cp == start_lap:
                    break
            if not to_lap or to_lap[-1].to_cp != start_lap:
                # Defensive fallback for a malformed/non-cyclic source route.
                prefix = [first]
                prefix_kind = "incoming_lap_entry"
                lap_entry_prefix = True
                full_repetitions = repetitions
            else:
                prefix = to_lap
                full_repetitions = repetitions - 1
    if full_repetitions < 0:
        full_repetitions = 0
    edges = prefix + full_cycle * full_repetitions
    if not edges:
        edges = list(full_cycle)
        full_repetitions = 1
    first_edge = edges[0]
    finish_edge = full_cycle[-1] if full_repetitions > 0 else prefix[-1]
    return Route(
        route_id=route_id,
        edges=edges,
        start_t=start_t,
        start_edge_key=start_edge,
        start_distance_m=start_distance,
        is_cycle=closed,
        role="race",
        finish_edge_key=finish_edge.key,
        finish_t=1.0,
        start_checkpoint=start_lap,
        finish_checkpoint=start_lap,
        approach_edge_count=len(prefix),
        lap_edges=full_cycle,
        lap_start_t=0.0,
        lap_repetitions=full_repetitions,
        lap_entry_prefix=lap_entry_prefix,
        prefix_kind=prefix_kind,
    )


def _open_route(
    path: Sequence[CheckpointEdge],
    *,
    route_id: int,
    start_t: float = 0.0,
    start_edge: Optional[CheckpointEdge] = None,
    start_distance: float = 0.0,
    approach: Sequence[CheckpointEdge] = (),
    start_lap: int,
    finish_lap: int,
    repetitions: int = 1,
) -> Route:
    edges = list(approach) + list(path)
    first = start_edge or (edges[0] if edges else None)
    if first is None:
        raise ValueError("cannot construct an empty race route")
    return Route(
        route_id=route_id,
        edges=edges,
        start_t=float(start_t),
        start_edge_key=first.key,
        start_distance_m=float(start_distance),
        is_cycle=False,
        role="race",
        finish_edge_key=edges[-1].key,
        finish_t=1.0,
        start_checkpoint=start_lap,
        finish_checkpoint=finish_lap,
        approach_edge_count=len(approach),
        lap_repetitions=repetitions,
        lap_entry_prefix=bool(approach),
        prefix_kind="separate_approach" if approach else "none",
    )


def enumerate_race_routes(
    graph: CheckpointGraph,
    config: PipelineConfig,
    record: dict,
) -> list[Route]:
    """Enumerate complete start-to-finish routes over the physical edge set."""
    analysis = graph.race or analyze_race(graph, config, record)
    repetitions = analysis.required_lap_counter_crossings
    if not analysis.non_looping:
        # The established enumerator chooses the primary CP0 lap and, when the
        # KTPT is on an approach, returns that approach separately.  Convert
        # those pieces into complete race routes rather than exposing an
        # approach-only route as a race traversal.
        legacy = enumerate_routes(graph, config)
        closed = [route for route in legacy.routes if route.role == "lap" and route.is_cycle]
        approach = next((route for route in legacy.routes if route.role == "start_approach"), None)
        if not closed:
            return []
        if approach is not None:
            routes = [
                _route_from_lap(
                    lap, repetitions, approach=approach, route_id=index,
                    graph=graph, start_lap=analysis.start_lap,
                )
                for index, lap in enumerate(closed)
            ]
        else:
            routes = [
                _route_from_lap(
                    lap, repetitions, route_id=index,
                    graph=graph, start_lap=analysis.start_lap,
                )
                for index, lap in enumerate(closed)
            ]
        for route in routes:
            route.start_checkpoint = analysis.start_lap
            route.finish_checkpoint = analysis.start_lap
        _validate_race_routes(graph, routes, analysis)
        return routes

    # Open A-to-B traversal.  Start with KMP checkpoint/group paths, then
    # project the first KTPT only onto edges that can participate in one.
    start_lap = analysis.start_lap
    finish_lap = analysis.finish_lap
    if finish_lap is None:
        return []
    physical = analysis.physical_edges
    base_paths = analysis.race_paths or _paths(physical, start_lap, finish_lap, config)
    if not base_paths:
        return []
    start_point = None
    projected = None
    if config.start_mode == "kmp" and graph.start_points:
        start_point = graph.start_points[0]["position"]
        allowed = {edge.key for path in base_paths for edge in path}
        projected = _nearest_edge(graph, physical, start_point, allowed=allowed)
        if projected is None:
            projected = _nearest_edge(graph, physical, start_point)
    if projected is None:
        routes = [
            _open_route(
                path,
                route_id=index,
                start_lap=start_lap,
                finish_lap=finish_lap,
            )
            for index, path in enumerate(base_paths)
        ]
        _validate_race_routes(graph, routes, analysis)
        return routes

    first, start_t, distance = projected
    routes: list[Route] = []
    seen: set[tuple] = set()
    for path in base_paths:
        path_keys = [edge.key for edge in path]
        if first.key in path_keys:
            index = path_keys.index(first.key)
            suffix = list(path[index:])
            # If the projected edge is already on the A-to-B path, the route
            # starts there; no artificial approach or repeated prefix is added.
            candidate = _open_route(
                suffix,
                route_id=len(routes),
                start_t=start_t,
                start_edge=first,
                start_distance=distance,
                start_lap=start_lap,
                finish_lap=finish_lap,
            )
        else:
            to_start = _shortest_path(
                physical, first.to_cp, start_lap, max_edges=config.max_route_edges
            )
            if to_start is None:
                continue
            approach = [first] + to_start
            candidate = _open_route(
                path,
                route_id=len(routes),
                start_t=start_t,
                start_edge=first,
                start_distance=distance,
                approach=approach,
                start_lap=start_lap,
                finish_lap=finish_lap,
            )
        key = (tuple(edge.key for edge in candidate.edges), round(candidate.start_t, 9))
        if key not in seen:
            seen.add(key)
            routes.append(candidate)
        if len(routes) >= config.max_routes:
            break
    _validate_race_routes(graph, routes, analysis)
    return routes


def checkpoint_events(
    graph: CheckpointGraph,
    route: Route,
    slices: Sequence,
    *,
    edge_lengths: Optional[dict[tuple[int, int], float]] = None,
) -> list[dict]:
    """Compute ordered lap-counter/key-checkpoint events for one route.

    The initial lap-counter entry is metadata, not a completed lap crossing.
    For an approach, its CP0 entry is likewise the lap entry.  Subsequent
    lap-counter crossings count toward ``stage_info.lap_count``.
    """
    progress_checkpoints = {
        checkpoint.index: checkpoint for checkpoint in graph.checkpoints.values()
        if checkpoint.type in {"lap_counter", "key_checkpoint"}
    }
    events: list[dict] = []
    cursor = 0.0
    approach_count = route.approach_edge_count if route.lap_edges is not None else 0
    approach_entry_seen = False
    for slice_ in slices:
        length = slice_length_m(graph, slice_)
        for at_start in (True, False):
            if at_start:
                if abs(float(slice_.t_start)) > EPS:
                    continue
                checkpoint = slice_.edge.from_cp
                distance = cursor
            else:
                if abs(float(slice_.t_end) - 1.0) > EPS:
                    continue
                checkpoint = slice_.edge.to_cp
                distance = cursor + length
            if checkpoint not in progress_checkpoints:
                continue
            cp = progress_checkpoints[checkpoint]
            # A vertex can be encountered as the end of one slice and start of
            # the next.  Deduplicate the same checkpoint at this distance, but
            # retain distinct checkpoints that happen to share a location.
            if any(
                event["checkpoint"] == checkpoint
                and abs(event["distance_m"] - distance) <= EPS
                for event in events
            ):
                continue
            is_approach_entry = (
                route.lap_entry_prefix
                and not approach_entry_seen
                and cp.type == "lap_counter"
                and checkpoint == route.start_checkpoint
            )
            if is_approach_entry:
                approach_entry_seen = True
            initial = distance <= EPS and cp.type == "lap_counter" and checkpoint == route.start_checkpoint
            events.append({
                "checkpoint": int(checkpoint),
                "type": cp.type,
                "key_number": cp.key_number,
                "distance_m": float(distance),
                "counts_for_lap": bool(cp.type == "lap_counter" and not initial and not is_approach_entry),
                "is_route_start": bool(distance <= EPS),
                "is_route_finish": False,
            })
        cursor += length
    # Stable ordering also makes validation independent of slice iteration
    # details at shared checkpoint vertices.
    events.sort(key=lambda event: (event["distance_m"], event["checkpoint"]))
    if events and abs(float(events[-1]["distance_m"]) - cursor) <= EPS:
        # Only mark a checkpoint event as the finish when it is actually at the
        # route endpoint.  A route can end on a regular checkpoint after its
        # last lap/key event; the route boundary is still represented in the
        # progress intervals.
        events[-1]["is_route_finish"] = True
    return events


def _validate_route_race_metadata(
    route: Route,
    events: Sequence[dict],
    analysis: RaceAnalysis,
) -> None:
    """Validate the race invariants shared by enumeration and assembly."""
    required = int(analysis.required_lap_counter_crossings)
    counted = sum(bool(event["counts_for_lap"]) for event in events)
    if counted != required:
        raise ValueError(
            f"route {route.route_id} has {counted} lap-counter crossings, "
            f"but race requires {required}; refusing to emit an inconsistent "
            f"route (start={route.start_checkpoint}, "
            f"finish={route.finish_checkpoint})"
        )
    if analysis.non_looping and route.finish_checkpoint != analysis.finish_lap:
        raise ValueError(
            f"route {route.route_id} finishes at checkpoint "
            f"{route.finish_checkpoint}, but race analysis requires "
            f"{analysis.finish_lap}"
        )


def _validate_race_routes(
    graph: CheckpointGraph,
    routes: Sequence[Route],
    analysis: RaceAnalysis,
) -> None:
    """Fail closed when a generated traversal cannot satisfy race semantics.

    Route enumeration is allowed to inspect physical cycles and alternative
    paths, but it must not return a route whose serialized lap-counter events
    disagree with the requested race.  In particular, repeating a physical
    cycle can manufacture extra crossings when several lap counters are
    present, and an arbitrary terminal can manufacture a different finish.
    """
    for route in routes:
        events = checkpoint_events(
            graph, route, route_traversal_slices(route, graph)
        )
        _validate_route_race_metadata(route, events, analysis)


def progress_intervals(
    events: Sequence[dict],
    *,
    total_length_m: Optional[float] = None,
    start_checkpoint: Optional[int] = None,
    finish_checkpoint: Optional[int] = None,
) -> list[dict]:
    """Convert ordered progress events into complete, contiguous route intervals.

    When route boundaries are supplied, the first interval starts at distance
    zero and the last ends at the route length, even if the KTPT is between
    checkpoints or an open approach precedes the first lap counter.  The
    checkpoint events themselves remain unchanged; only the interval boundaries
    gain explicit route start/finish markers.
    """
    if total_length_m is None:
        # Backward-compatible helper behavior for callers that only have events.
        total = None
    else:
        total = max(0.0, float(total_length_m))

    boundaries: list[dict] = []
    if total is not None and total > EPS:
        ordered = sorted(events, key=lambda event: (float(event["distance_m"]), int(event["checkpoint"])))
        start_event = next(
            (event for event in ordered
             if abs(float(event["distance_m"])) <= EPS
             and (start_checkpoint is None or int(event["checkpoint"]) == start_checkpoint)),
            None,
        )
        if start_event is not None:
            boundaries.append(start_event)
        else:
            boundaries.append({
                "checkpoint": start_checkpoint,
                "type": "route_start",
                "distance_m": 0.0,
            })
        for event in ordered:
            distance = float(event["distance_m"])
            if distance <= EPS or distance >= total - EPS:
                continue
            # checkpoint_events already deduplicates shared vertices.  Keep the
            # first event at any remaining numerical duplicate distance.
            if any(abs(float(other["distance_m"]) - distance) <= EPS for other in boundaries):
                continue
            boundaries.append(event)
        finish_event = next(
            (event for event in ordered
             if abs(float(event["distance_m"]) - total) <= EPS
             and (finish_checkpoint is None or int(event["checkpoint"]) == finish_checkpoint)),
            None,
        )
        if finish_event is not None:
            boundaries.append(finish_event)
        else:
            boundaries.append({
                "checkpoint": finish_checkpoint,
                "type": "route_finish",
                "distance_m": total,
            })
        boundaries.sort(key=lambda event: (float(event["distance_m"]), int(event["checkpoint"]) if event["checkpoint"] is not None else -1))
    else:
        # Preserve the event-only representation for degenerate/legacy calls.
        boundaries = list(events)

    intervals = []
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        start_distance = float(start["distance_m"])
        end_distance = float(end["distance_m"])
        if end_distance - start_distance <= EPS:
            continue
        intervals.append({
            "interval_id": len(intervals),
            "start_checkpoint": start["checkpoint"],
            "end_checkpoint": end["checkpoint"],
            "start_event_type": start["type"],
            "end_event_type": end["type"],
            "start_distance_m": start_distance,
            "end_distance_m": end_distance,
            "length_m": float(end_distance - start_distance),
        })
    return intervals
