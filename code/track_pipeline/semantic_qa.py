"""Semantic validation for physical-track and race-metadata outputs.

The neutral output contract checks structure only.  This module checks the
additional invariants that matter for the physical-track refactor.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PROGRESS_SCHEMA_VERSION = 1
PROGRESS_FIELDS = (
    "progress_mode",
    "prefix_kind",
    "lap_cycle_length_m",
    "lap_progress_origin_distance_m",
    "approach_progress_length_m",
)
PROGRESS_METADATA_FIELDS = (*PROGRESS_FIELDS, "progress_warning")
ROUTE_SYNC_FIELDS = (
    "total_length_m",
    "role",
    "is_closed",
    "is_lap_cycle",
    "start_checkpoint",
    "finish_checkpoint",
    "required_lap_counter_crossings",
    "counted_lap_counter_crossings",
    "progress_events",
    "progress_intervals",
    "lap_distance_m",
    "lap_start_distance_m",
    "lap_finish_distance_m",
    "first_counted_lap_distance_m",
    "lap_repetitions",
    "approach_edge_count",
    "progress_warning",
    *PROGRESS_FIELDS,
)


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _cycle(links: list[dict]) -> bool:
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

    return any(visit(node) for node in list(nodes) if state.get(node, 0) == 0)


def _reachable(links: list[dict], start: int, goal: int) -> bool:
    outgoing: dict[int, set[int]] = defaultdict(set)
    for link in links:
        outgoing[int(link["source"])].add(int(link["target"]))
    pending = [start]
    seen = {start}
    while pending:
        node = pending.pop()
        if node == goal:
            return True
        for target in outgoing.get(node, set()):
            if target not in seen:
                seen.add(target)
                pending.append(target)
    return False


def _positive_number(value) -> bool:
    try:
        return bool(np.isfinite(value) and float(value) > 1e-8)
    except (TypeError, ValueError):
        return False


def _finite_number(value) -> bool:
    try:
        return bool(np.isfinite(value))
    except (TypeError, ValueError):
        return False


def _known_node_reference(value, node_ids: set[int]) -> bool:
    if value is None:
        return True
    try:
        return int(value) in node_ids
    except (TypeError, ValueError, OverflowError):
        return False


def _primary_entry(entries: list[dict]) -> dict:
    """Select the lap/race occurrence before an approach occurrence."""
    return next(
        (entry for entry in entries if entry.get("progress_kind") != "approach"),
        entries[0],
    )


def _primary_candidate(candidates: list[tuple[int, dict]]) -> tuple[int, dict]:
    """Return the route ID and entry for a node's primary occurrence."""
    route_id, entry = next(
        (
            (route_id, entry)
            for route_id, entry in candidates
            if entry.get("progress_kind") != "approach"
        ),
        candidates[0],
    )
    return route_id, entry


def _expected_progress_mode(route: dict, race: dict) -> str:
    """Infer the mode represented by serialized race/route metadata.

    This is deliberately based on race semantics, not on the declared mode.
    Lap-counter events prevent a looping route from being relabeled linear
    merely by deleting its normalization fields.  The implementation's
    explicit fallback is the exception and must carry ``progress_warning``.
    """
    if race.get("non_looping") or route.get("role") == "start_approach":
        return "linear"
    if route.get("progress_warning"):
        return "linear"
    has_lap_events = any(
        event.get("type") == "lap_counter"
        for event in route.get("progress_events", [])
    )
    prefix_kind = route.get("prefix_kind")
    if (
        prefix_kind == "separate_approach"
        and _positive_number(route.get("approach_edge_count", 0))
    ):
        lap_length = route.get("lap_cycle_length_m")
        origin = route.get("lap_progress_origin_distance_m")
        if _positive_number(lap_length) and _finite_number(origin):
            # The implementation uses approach_then_lap only when the approach
            # has positive distance.  A zero-distance approach is already at
            # the lap origin and therefore remains lap-relative.
            if float(origin) > 1e-8:
                return "approach_then_lap"
            return "lap_relative"
        # With no warned fallback, missing normalization is invalid; retain
        # the approach expectation so a silent linear relabel is rejected.
        return "approach_then_lap"
    if (
        has_lap_events
        or route.get("is_lap_cycle")
        or prefix_kind in {"incoming_lap_entry", "partial_lap"}
    ):
        return "lap_relative"
    # Compatibility for a legacy route with normalization but no serialized
    # events.  New routes normally take one of the branches above.
    if _positive_number(route.get("lap_cycle_length_m")) and _finite_number(
        route.get("lap_progress_origin_distance_m")
    ):
        return "lap_relative"
    return "linear"


def _expected_progress_delta(source: float, target: float, mode: str) -> float:
    delta = float(target) - float(source)
    if mode != "linear":
        delta %= 1.0
        if delta < 1e-8 or 1.0 - delta < 1e-8:
            return 0.0
    return delta


def validate_track_semantics(directory: str | Path) -> dict:
    root = Path(directory)
    errors: list[str] = []
    warnings: list[str] = []
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    graph = json.loads((root / "graph.json").read_text(encoding="utf-8"))
    edges = _jsonl(root / "graph_edges.jsonl")
    routes = _jsonl(root / "graph_routes.jsonl")
    segments = _jsonl(root / "segments.jsonl")
    nodes = _jsonl(root / "graph_nodes.jsonl")

    # Check the serialized samples as well as the JSON diagnostics.  Empty
    # terrain must have neither a valid mask nor a fabricated source prism.
    if (root / "segments.npz").exists():
        with np.load(root / "segments.npz") as arrays:
            masks = arrays["point_mask"]
            sources = arrays["source_triangles"]
            for segment in segments:
                segment_id = int(segment["segment_id"])
                if segment_id >= len(masks):
                    errors.append(f"segment {segment_id} has no NPZ row")
                    continue
                mask = masks[segment_id]
                n_points = int(segment.get("n_points", 0))
                if n_points != int(mask.sum()):
                    errors.append(
                        f"segment {segment_id} n_points={n_points} but mask has {int(mask.sum())}"
                    )
                if n_points == 0 and (bool(mask.any()) or bool((sources[segment_id] != -1).any())):
                    errors.append(f"empty segment {segment_id} contains samples or source prisms")
                if bool(mask.any()) and bool((sources[segment_id][mask] < 0).any()):
                    errors.append(f"sampled segment {segment_id} has a missing source prism")
    else:
        errors.append("segments.npz is missing")

    physical = graph.get("physical", {})
    race = graph.get("race", {})
    for filename_key, graph_key in (("race_metadata", "race"), ("physical_graph", "physical")):
        if filename_key in metadata and metadata[filename_key] != graph.get(graph_key):
            errors.append(f"metadata.json {filename_key} differs from graph.json {graph_key}")
    progress_version = race.get("progress_schema_version")
    has_progress_fields = any(
        field in route for route in routes for field in PROGRESS_METADATA_FIELDS
    )
    if progress_version is None:
        # Historical outputs predate the versioned progress semantics.  Keep
        # them inspectable, but make their lack of new-schema validation
        # explicit instead of treating the checks as equivalent.  An
        # unversioned output that does contain the new fields is still checked
        # for internal consistency, but is not silently called version 1.
        warnings.append(
            "output has unversioned/legacy progress metadata; new progress semantics were not version-validated"
        )
    elif progress_version != PROGRESS_SCHEMA_VERSION:
        errors.append(
            f"unsupported progress schema version {progress_version!r}; "
            f"expected {PROGRESS_SCHEMA_VERSION}"
        )

    metadata_routes: dict[int, dict] = {}
    for route in metadata.get("routes", []):
        route_id = route.get("route_id")
        try:
            route_id = int(route_id)
        except (TypeError, ValueError):
            errors.append(f"metadata contains an invalid route_id {route_id!r}")
            continue
        if route_id in metadata_routes:
            errors.append(f"metadata contains duplicate route_id {route_id}")
        metadata_routes[route_id] = route
    route_ids = [route.get("route_id") for route in routes]
    if len(set(route_ids)) != len(route_ids):
        errors.append("graph_routes.jsonl contains duplicate route IDs")
    if set(metadata_routes) != set(route_ids):
        errors.append("metadata routes and graph_routes.jsonl route IDs do not match")

    if "is_cycle" not in physical or "non_looping" not in race:
        errors.append("graph.json lacks explicit physical/race representations")
    forward = [edge for edge in edges if not edge.get("is_reverse", False)]
    # Route-local links (notably a partial approach entering a shared segment)
    # are needed to validate traversals but are not physical terrain edges.
    physical_forward = [edge for edge in forward if not edge.get("route_only", False)]
    actual_cycle = _cycle(physical_forward)
    if bool(graph.get("is_cycle")) != actual_cycle or bool(physical.get("is_cycle")) != actual_cycle:
        errors.append(
            f"physical is_cycle mismatch: graph={graph.get('is_cycle')} "
            f"physical={physical.get('is_cycle')} recomputed={actual_cycle}"
        )
    physical_cycle_pairs: set[tuple[int, int]] = set()
    for edge in physical_forward:
        source, target = int(edge["source"]), int(edge["target"])
        # An edge is on a directed physical cycle exactly when its target can
        # reach its source through forward terrain links.  Ordinary and
        # route-closing records may share a pair; count that physical pair once.
        on_cycle = _reachable(physical_forward, target, source)
        if on_cycle:
            physical_cycle_pairs.add((source, target))
        if "physical_is_cycle" in edge and bool(edge["physical_is_cycle"]) != on_cycle:
            errors.append(
                f"edge {edge.get('edge_id')} physical_is_cycle={edge['physical_is_cycle']} "
                f"but recomputed={on_cycle}"
            )
    if "cycle_edge_count" in physical and int(physical["cycle_edge_count"]) != len(physical_cycle_pairs):
        errors.append("physical cycle_edge_count does not match forward edges")
    by_edge_id = {int(edge["edge_id"]): edge for edge in edges}
    for edge in edges:
        if not edge.get("is_reverse") or edge.get("reverse_of") is None:
            continue
        forward_edge = by_edge_id.get(int(edge["reverse_of"]))
        if forward_edge is None:
            errors.append(f"reverse edge {edge.get('edge_id')} has an invalid reverse_of")
            continue
        forward_occurrences = forward_edge.get("route_occurrences", [])
        reverse_occurrences = edge.get("route_occurrences", [])
        if len(forward_occurrences) != len(reverse_occurrences):
            errors.append(f"reverse edge {edge.get('edge_id')} occurrence count mismatch")
        else:
            for forward_item, reverse_item in zip(forward_occurrences, reverse_occurrences):
                if (
                    forward_item.get("route_id") != reverse_item.get("route_id")
                    or forward_item.get("occurrence") != reverse_item.get("occurrence")
                    or abs(float(forward_item.get("delta_progress", 0.0)) + float(reverse_item.get("delta_progress", 0.0))) > 1e-7
                ):
                    errors.append(f"reverse edge {edge.get('edge_id')} occurrence delta mismatch")
                    break

    # A unique terrain interval must have exactly one node, even when several
    # routes (or several laps) reference it.
    signatures: dict[tuple, int] = {}
    for segment in segments:
        node_id = int(segment["segment_id"])
        for slice_ in segment.get("slices", []):
            signature = (
                int(slice_["from_cp"]), int(slice_["to_cp"]),
                round(float(slice_["t_start"]), 8), round(float(slice_["t_end"]), 8),
            )
            if signature in signatures and signatures[signature] != node_id:
                errors.append(
                    f"duplicate physical terrain interval {signature}: "
                    f"nodes {signatures[signature]} and {node_id}"
                )
            signatures[signature] = node_id

    source_edges = {
        (int(edge["from_cp"]), int(edge["to_cp"]))
        for edge in metadata.get("checkpoint_edges", [])
    }
    excluded = {tuple(int(value) for value in edge) for edge in physical.get("excluded_kmp_edges", [])}
    retained = source_edges - excluded
    covered = {
        (int(slice_["from_cp"]), int(slice_["to_cp"]))
        for segment in segments for slice_ in segment.get("slices", [])
    }
    missing = retained - covered
    if missing:
        errors.append(f"retained KMP edges have no physical segments: {sorted(missing)}")
    present_excluded = excluded & covered
    if present_excluded:
        errors.append(f"race/reset closing edges leaked into physical segments: {sorted(present_excluded)}")
    if len(excluded) != len(physical.get("excluded_kmp_edges", [])):
        errors.append("invalid excluded KMP edge metadata")

    edge_segments: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for segment in segments:
        for slice_ in segment.get("slices", []):
            edge_segments[(int(slice_["from_cp"]), int(slice_["to_cp"]))].append(segment)
    fully_empty = {
        key for key, values in edge_segments.items()
        if values and all(int(segment.get("n_points", 0)) == 0 for segment in values)
    }
    declared_empty = {
        tuple(int(value) for value in edge)
        for edge in physical.get("empty_geometry_kmp_edges", [])
    }
    if fully_empty != declared_empty:
        errors.append(
            f"empty-geometry KMP edge metadata mismatch: recomputed={sorted(fully_empty)} "
            f"declared={sorted(declared_empty)}"
        )

    link_keys = {(int(edge["source"]), int(edge["target"])) for edge in forward}
    node_ids = {int(node["node_id"]) for node in nodes}
    for route in routes:
        route_id = route.get("route_id")
        try:
            metadata_route = metadata_routes.get(int(route_id))
        except (TypeError, ValueError):
            metadata_route = None
        if metadata_route is None:
            errors.append(f"route {route_id} has no matching metadata route")
        else:
            route_has_progress_fields = any(field in route for field in PROGRESS_METADATA_FIELDS)
            active_progress = progress_version == PROGRESS_SCHEMA_VERSION or route_has_progress_fields
            for field in ROUTE_SYNC_FIELDS:
                in_route = field in route
                in_metadata = field in metadata_route
                # metadata.json intentionally contains a route summary rather
                # than the complete graph-route record.  Compare fields when
                # both representations provide them; the progress fields,
                # including the fallback warning, are additionally required
                # in both for active progress data.
                if field in PROGRESS_METADATA_FIELDS and active_progress and in_route != in_metadata:
                    errors.append(
                        f"route {route_id} field {field} is missing from one progress representation"
                    )
                elif in_route and in_metadata and route[field] != metadata_route[field]:
                    errors.append(
                        f"route {route_id} field {field} differs between graph_routes.jsonl and metadata.json"
                    )
        entries = route.get("nodes", [])
        if progress_version == PROGRESS_SCHEMA_VERSION or any(
            field in route for field in PROGRESS_METADATA_FIELDS
        ):
            for index, entry in enumerate(entries):
                if index:
                    expected_previous = entries[index - 1].get("node_id")
                elif route.get("is_closed") and len(entries) > 1:
                    expected_previous = entries[-1].get("node_id")
                else:
                    expected_previous = None
                if entry.get("previous_node") != expected_previous:
                    errors.append(
                        f"route {route_id} node occurrence {index} has incorrect "
                        "previous_node metadata"
                    )
        ids = [int(entry["node_id"]) for entry in entries]
        if any(node_id not in node_ids for node_id in ids):
            errors.append(f"route {route_id} references an unknown node")
        for source, target in zip(ids, ids[1:]):
            if (source, target) not in link_keys:
                errors.append(f"route {route_id} uses non-physical link {source}->{target}")
        if route.get("is_closed") and ids and (ids[-1], ids[0]) not in link_keys:
            errors.append(f"closed route {route_id} lacks its physical closing link")
        required = int(route.get("required_lap_counter_crossings", 1))
        counted = int(route.get("counted_lap_counter_crossings", -1))
        if counted != required:
            errors.append(
                f"route {route_id} lap-counter crossings {counted} != required {required}"
            )
        events = route.get("progress_events", [])
        distances = [float(event["distance_m"]) for event in events]
        if any(later < earlier - 1e-7 for earlier, later in zip(distances, distances[1:])):
            errors.append(f"route {route_id} progress events are not ordered")
        counted_events = [
            event for event in events
            if event.get("counts_for_lap") and event.get("type") == "lap_counter"
        ]
        if len(counted_events) != counted:
            errors.append(
                f"route {route_id} counted lap field {counted} does not match "
                f"its {len(counted_events)} lap-counter events"
            )
        if any(event.get("counts_for_lap") and event.get("type") != "lap_counter" for event in events):
            errors.append(f"route {route_id} marks a non-lap-counter event as a lap crossing")
        lap_events = [event for event in events if event.get("type") == "lap_counter"]
        if lap_events:
            first_lap_distance = float(lap_events[0]["distance_m"])
            last_lap_distance = float(lap_events[-1]["distance_m"])
            if abs(float(route.get("lap_distance_m", -1.0)) - first_lap_distance) > 1e-6:
                errors.append(f"route {route_id} lap_distance_m is not the first lap-counter offset")
            if abs(float(route.get("lap_start_distance_m", -1.0)) - first_lap_distance) > 1e-6:
                errors.append(f"route {route_id} lap_start_distance_m does not match its first lap event")
            if abs(float(route.get("lap_finish_distance_m", -1.0)) - last_lap_distance) > 1e-6:
                errors.append(f"route {route_id} lap_finish_distance_m does not match its last lap event")
        else:
            if route.get("lap_start_distance_m") is not None or route.get("lap_finish_distance_m") is not None:
                errors.append(f"route {route_id} has lap distances without a lap-counter event")
        if route.get("is_lap_cycle") and int(route.get("lap_repetitions", 0)) <= 0:
            errors.append(f"route {route_id} is marked as a lap cycle with no complete lap repetition")
        total_length = float(route.get("total_length_m", 0.0))
        progress_mode = route.get("progress_mode")
        route_has_progress_fields = any(field in route for field in PROGRESS_METADATA_FIELDS)
        active_progress = progress_version == PROGRESS_SCHEMA_VERSION or route_has_progress_fields
        if active_progress:
            missing = [field for field in PROGRESS_FIELDS if field not in route]
            if missing:
                errors.append(f"route {route_id} lacks progress metadata fields {missing}")
            if progress_version == PROGRESS_SCHEMA_VERSION and "progress_warning" not in route:
                errors.append(f"route {route_id} lacks progress fallback warning metadata")
            if progress_mode not in {"linear", "lap_relative", "approach_then_lap"}:
                errors.append(f"route {route_id} has unknown progress mode {progress_mode}")
            prefix_kind = route.get("prefix_kind")
            if prefix_kind not in {"none", "incoming_lap_entry", "partial_lap", "separate_approach"}:
                errors.append(f"route {route_id} has unknown prefix kind {prefix_kind}")

            lap_length = route.get("lap_cycle_length_m")
            origin = route.get("lap_progress_origin_distance_m")
            approach_length = route.get("approach_progress_length_m")
            expected_mode = _expected_progress_mode(route, race)
            if progress_mode in {"linear", "lap_relative", "approach_then_lap"}:
                if progress_mode != expected_mode:
                    errors.append(
                        f"route {route_id} progress mode {progress_mode} does not match "
                        f"race/route semantics ({expected_mode})"
                    )
                if progress_mode == "linear":
                    if any(value is not None for value in (lap_length, origin, approach_length)):
                        errors.append(f"route {route_id} linear progress retains lap normalization metadata")
                    if (
                        not race.get("non_looping")
                        and route.get("role") != "start_approach"
                        and not route.get("progress_warning")
                    ):
                        errors.append(f"route {route_id} linear fallback lacks a progress warning")
                else:
                    if not _positive_number(lap_length) or not _finite_number(origin):
                        errors.append(f"route {route_id} lacks valid lap progress normalization metadata")
                    if progress_mode == "lap_relative" and approach_length is not None:
                        errors.append(f"route {route_id} lap-relative progress retains approach normalization")
                    if progress_mode == "approach_then_lap":
                        if not _positive_number(approach_length):
                            errors.append(f"route {route_id} lacks approach progress length metadata")
                        elif _finite_number(origin) and abs(float(origin) - float(approach_length)) > 1e-6:
                            errors.append(f"route {route_id} approach length and lap origin differ")

            normalization_valid = total_length > 1e-7
            if progress_mode in {"lap_relative", "approach_then_lap"}:
                normalization_valid = normalization_valid and _positive_number(lap_length) and _finite_number(origin)
            if progress_mode == "approach_then_lap":
                normalization_valid = normalization_valid and _positive_number(approach_length)
            if normalization_valid and progress_mode in {"linear", "lap_relative", "approach_then_lap"}:
                for entry in entries:
                    progress = entry.get("progress")
                    midpoint = entry.get("mid_distance_m")
                    kind = entry.get("progress_kind")
                    if (
                        progress is None or midpoint is None
                        or not _finite_number(progress) or not _finite_number(midpoint)
                    ):
                        errors.append(f"route {route_id} has invalid node progress metadata")
                        continue
                    if not 0.0 <= float(progress) <= 1.0:
                        errors.append(f"route {route_id} node progress is outside [0, 1]")
                        continue
                    if kind not in {"linear", "lap", "approach"}:
                        errors.append(f"route {route_id} node {entry.get('node_id')} has invalid progress kind {kind}")
                        continue
                    if progress_mode == "linear":
                        expected_kind = "linear"
                        expected = float(midpoint) / total_length
                    elif progress_mode == "lap_relative":
                        expected_kind = "lap"
                        expected = ((float(midpoint) - float(origin)) % float(lap_length)) / float(lap_length)
                    elif kind == "approach":
                        expected_kind = "approach"
                        expected = float(midpoint) / float(approach_length)
                    else:
                        expected_kind = "lap"
                        expected = ((float(midpoint) - float(origin)) % float(lap_length)) / float(lap_length)
                    if progress_mode == "approach_then_lap" and _finite_number(approach_length):
                        boundary_kind = "approach" if float(midpoint) < float(approach_length) - 1e-8 else "lap"
                        if kind != boundary_kind:
                            errors.append(
                                f"route {route_id} node {entry.get('node_id')} progress kind "
                                f"{kind} does not match its approach/lap boundary"
                            )
                    if kind != expected_kind:
                        errors.append(
                            f"route {route_id} node {entry.get('node_id')} progress kind "
                            f"{kind} does not match mode {progress_mode}"
                        )
                    if abs(float(progress) - expected) > 1e-7:
                        errors.append(
                            f"route {route_id} node {entry.get('node_id')} progress "
                            f"{progress} does not match {progress_mode} computation"
                        )
        if distances and (distances[0] < -1e-7 or distances[-1] > total_length + 1e-6):
            errors.append(f"route {route_id} progress events lie outside its route")
        intervals = route.get("progress_intervals", [])
        if total_length > 1e-7:
            if not intervals or abs(float(intervals[0]["start_distance_m"])) > 1e-6:
                errors.append(f"route {route_id} progress intervals omit the route start")
            if abs(float(intervals[-1]["end_distance_m"]) - total_length) > 1e-6:
                errors.append(f"route {route_id} progress intervals omit the route finish")
            if abs(sum(float(interval["length_m"]) for interval in intervals) - total_length) > 1e-5:
                errors.append(f"route {route_id} progress intervals do not cover its full length")
        for index, interval in enumerate(intervals):
            if float(interval["length_m"]) < -1e-7:
                errors.append(f"route {route_id} has a negative progress interval")
            if index and abs(
                float(interval["start_distance_m"]) - float(intervals[index - 1]["end_distance_m"])
            ) > 1e-6:
                errors.append(f"route {route_id} progress intervals are not contiguous")
        if race.get("non_looping") and route.get("is_closed"):
            errors.append(f"non-looping race route {route_id} is marked closed")

    # Validate route-local edge deltas and their serialized graph occurrences.
    # Legacy routes without occurrence indices remain readable; active routes
    # must have a one-to-one occurrence mapping.
    route_edge_lookup: dict[tuple, dict] = {}
    occurrence_route_ids: set[int] = set()
    for route in routes:
        route_id = route.get("route_id")
        route_edges = route.get("edges", [])
        mode = route.get("progress_mode")
        active_edge_progress = progress_version == PROGRESS_SCHEMA_VERSION or mode in {
            "linear", "lap_relative", "approach_then_lap"
        }
        if not active_edge_progress:
            continue
        try:
            route_id = int(route_id)
        except (TypeError, ValueError):
            errors.append(f"route {route_id} has an invalid route ID for edge validation")
            continue
        occurrence_route_ids.add(route_id)
        if not all(
            "source_occurrence" in edge and "target_occurrence" in edge
            for edge in route_edges
        ):
            errors.append(f"route {route_id} lacks edge occurrence metadata")
            continue
        entries = route.get("nodes", [])
        for edge in route_edges:
            try:
                source_occurrence = int(edge["source_occurrence"])
                target_occurrence = int(edge["target_occurrence"])
                source = entries[source_occurrence]
                target = entries[target_occurrence]
                key = (
                    route_id,
                    int(edge["source"]),
                    int(edge["target"]),
                    bool(edge.get("is_cycle", False)),
                    source_occurrence,
                )
            except (KeyError, TypeError, ValueError, IndexError):
                errors.append(f"route {route_id} has invalid edge occurrence metadata")
                continue
            if (
                int(source.get("node_id", -1)) != key[1]
                or int(target.get("node_id", -1)) != key[2]
            ):
                errors.append(f"route {route_id} edge occurrence node IDs do not match")
            if key in route_edge_lookup:
                errors.append(f"route {route_id} has duplicate edge occurrence {key[1:]}" )
            route_edge_lookup[key] = edge
            if mode in {"linear", "lap_relative", "approach_then_lap"}:
                try:
                    expected = _expected_progress_delta(
                        source["progress"], target["progress"], mode
                    )
                    if abs(float(edge["delta_progress"]) - expected) > 1e-7:
                        errors.append(
                            f"route {route_id} edge {key[1]}->{key[2]} occurrence "
                            f"{source_occurrence} has an incorrect progress delta"
                        )
                except (KeyError, TypeError, ValueError):
                    errors.append(f"route {route_id} edge {key[1]}->{key[2]} has invalid progress values")

    # The route node sequence defines the complete expected edge occurrence
    # sequence.  Checking only occurrences that happen to remain in
    # graph_edges.jsonl would miss a route whose edges and mirrors were both
    # deleted.  Active versioned routes must have exactly that sequence.
    for route in routes:
        try:
            route_id = int(route["route_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if route_id not in occurrence_route_ids:
            continue
        entries = route.get("nodes", [])
        expected: set[tuple] = set()
        for index, (source, target) in enumerate(zip(entries, entries[1:])):
            expected.add((
                route_id,
                int(source["node_id"]),
                int(target["node_id"]),
                False,
                index,
            ))
        if route.get("is_closed") and entries:
            expected.add((
                route_id,
                int(entries[-1]["node_id"]),
                int(entries[0]["node_id"]),
                True,
                len(entries) - 1,
            ))
        actual = {key for key in route_edge_lookup if key[0] == route_id}
        missing = expected - actual
        unexpected = actual - expected
        if missing:
            errors.append(
                f"route {route_id} is missing {len(missing)} expected edge "
                f"occurrences: {sorted(missing)}"
            )
        if unexpected:
            errors.append(
                f"route {route_id} has {len(unexpected)} unexpected edge "
                f"occurrences: {sorted(unexpected)}"
            )
        if not entries:
            errors.append(f"route {route_id} has no node occurrences")

    seen_route_edge_keys: set[tuple] = set()
    for edge in forward:
        for occurrence in edge.get("route_occurrences", []):
            try:
                route_id = int(occurrence["route_id"])
                key = (
                    route_id,
                    int(edge["source"]),
                    int(edge["target"]),
                    bool(edge.get("is_cycle", False)),
                    int(occurrence["occurrence"]),
                )
            except (KeyError, TypeError, ValueError):
                errors.append(f"edge {edge.get('edge_id')} has invalid route occurrence metadata")
                continue
            if route_id not in occurrence_route_ids:
                continue
            if key in seen_route_edge_keys:
                errors.append(
                    f"edge {edge.get('edge_id')} duplicates route {route_id} "
                    f"occurrence {key[-1]}"
                )
            seen_route_edge_keys.add(key)
            route_edge = route_edge_lookup.get(key)
            if route_edge is None:
                errors.append(
                    f"edge {edge.get('edge_id')} route {route_id} occurrence "
                    f"{key[-1]} has no matching route edge"
                )
            elif abs(
                float(route_edge["delta_progress"])
                - float(occurrence.get("delta_progress", 0.0))
            ) > 1e-7:
                errors.append(
                    f"edge {edge.get('edge_id')} route {route_id} occurrence "
                    f"{key[-1]} delta differs from graph_routes.jsonl"
                )
    for key in route_edge_lookup:
        if key not in seen_route_edge_keys:
            errors.append(
                f"route {key[0]} edge {key[1]}->{key[2]} occurrence {key[-1]} "
                "is missing from physical edge occurrences"
            )

    # A non-looping race is an open player traversal, not a promise that the
    # retained physical terrain is acyclic.  Internal physical cycles and
    # branches are independent and must not be rejected here.

    # Shared nodes must retain every route occurrence, while their primary
    # scalar feature follows the documented lap-over-approach preference.
    entries_by_node: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for route in routes:
        for entry in route.get("nodes", []):
            entries_by_node[int(entry["node_id"])].append(
                (int(route["route_id"]), entry)
            )
    route_closed: dict[int, bool] = {}
    route_entries_by_id: dict[int, list[dict]] = {}
    for route in routes:
        try:
            route_id = int(route["route_id"])
            route_closed[route_id] = bool(route.get("is_closed"))
            route_entries_by_id[route_id] = route.get("nodes", [])
        except (KeyError, TypeError, ValueError):
            continue

    def expected_previous_entry(route_id: int, entry: dict):
        """Look up one occurrence's predecessor in the complete route."""
        entries = route_entries_by_id.get(route_id, [])
        try:
            index = int(entry["occurrence"])
        except (KeyError, TypeError, ValueError):
            index = next(
                (i for i, candidate in enumerate(entries) if candidate is entry),
                -1,
            )
        if index < 0 or index >= len(entries):
            return None
        if index:
            return entries[index - 1].get("node_id")
        if route_closed.get(route_id, False) and len(entries) > 1:
            return entries[-1].get("node_id")
        return None

    for node in nodes:
        node_id = int(node["node_id"])
        candidates = entries_by_node.get(node_id, [])
        by_route: dict[int, list[dict]] = defaultdict(list)
        for route_id, entry in candidates:
            by_route[route_id].append(entry)

        occurrence_maps = node.get("progress_occurrences_by_route", {})
        primary_maps = node.get("progress_by_route", {})
        previous_occurrence_maps = node.get("previous_occurrences_by_route", {})
        previous_primary_maps = node.get("previous_by_route", {})
        for raw_route_id, values in occurrence_maps.items():
            try:
                route_id = int(raw_route_id)
            except (TypeError, ValueError):
                errors.append(f"node {node_id} has an invalid progress occurrence route ID")
                continue
            expected = [entry.get("progress") for entry in by_route.get(route_id, [])]
            if not expected or len(values) != len(expected) or any(
                not _finite_number(actual)
                or not _finite_number(wanted)
                or abs(float(actual) - float(wanted)) > 1e-7
                for actual, wanted in zip(values, expected)
            ):
                errors.append(f"node {node_id} route {route_id} progress occurrences do not match route entries")
        for raw_route_id, value in primary_maps.items():
            try:
                route_id = int(raw_route_id)
            except (TypeError, ValueError):
                errors.append(f"node {node_id} has an invalid primary progress route ID")
                continue
            entries = by_route.get(route_id, [])
            # Legacy assemblies do not serialize progress_kind and may use
            # their original occurrence precedence.  Check the new
            # lap-over-approach preference only when that metadata exists.
            if entries and any("progress_kind" in entry for entry in entries):
                if not _finite_number(value) or abs(
                    float(value) - float(_primary_entry(entries)["progress"])
                ) > 1e-7:
                    errors.append(f"node {node_id} route {route_id} primary progress does not match route entries")
            elif not entries:
                errors.append(f"node {node_id} route {route_id} primary progress has no route entries")

        # Validate every predecessor occurrence against the route-local node
        # sequence, including the wrap for a closed route.  A primary map is
        # only a projection of that sequence, not an independent source of
        # truth.
        for raw_route_id, values in previous_occurrence_maps.items():
            try:
                route_id = int(raw_route_id)
            except (TypeError, ValueError):
                errors.append(f"node {node_id} has an invalid predecessor occurrence route ID")
                continue
            entries = by_route.get(route_id, [])
            expected = [expected_previous_entry(route_id, entry) for entry in entries]
            if not entries or len(values) != len(expected) or any(
                actual != wanted for actual, wanted in zip(values, expected)
            ):
                errors.append(
                    f"node {node_id} route {route_id} predecessor occurrences "
                    "do not match route entries"
                )
        for raw_route_id, value in previous_primary_maps.items():
            try:
                route_id = int(raw_route_id)
            except (TypeError, ValueError):
                errors.append(f"node {node_id} has an invalid primary predecessor route ID")
                continue
            entries = by_route.get(route_id, [])
            if not entries:
                errors.append(f"node {node_id} route {route_id} primary predecessor has no route entries")
                continue
            expected = expected_previous_entry(route_id, _primary_entry(entries))
            if value != expected:
                errors.append(
                    f"node {node_id} route {route_id} primary predecessor "
                    "does not match route entries"
                )
            if not _known_node_reference(value, node_ids):
                errors.append(f"node {node_id} route {route_id} predecessor references an unknown node")
        if candidates:
            primary_route_id, primary_entry = _primary_candidate(candidates)
            expected_previous = expected_previous_entry(primary_route_id, primary_entry)
            if node.get("previous_node") != expected_previous:
                errors.append(f"node {node_id} primary predecessor does not match its preferred route occurrence")
            if not _known_node_reference(node.get("previous_node"), node_ids):
                errors.append(f"node {node_id} primary predecessor references an unknown node")
            expected = float(primary_entry["progress"])
            if not _finite_number(node.get("features", {}).get("progress")) or abs(
                float(node["features"]["progress"]) - expected
            ) > 1e-7:
                errors.append(f"node {node_id} primary feature progress does not match its preferred route occurrence")
        if progress_version == PROGRESS_SCHEMA_VERSION:
            for route_id in by_route:
                if str(route_id) not in primary_maps:
                    errors.append(f"node {node_id} lacks primary progress for route {route_id}")
                if str(route_id) not in occurrence_maps:
                    errors.append(f"node {node_id} lacks occurrence progress for route {route_id}")
                if str(route_id) not in previous_primary_maps:
                    errors.append(f"node {node_id} lacks primary predecessor for route {route_id}")
                if str(route_id) not in previous_occurrence_maps:
                    errors.append(f"node {node_id} lacks predecessor occurrences for route {route_id}")

    # Empty geometry is allowed only when it is explicitly represented as such;
    # it must never be silently replaced by a nonempty point cloud.
    empty_segments = [segment for segment in segments if int(segment.get("n_points", 0)) == 0]
    for segment in empty_segments:
        # Zero density is an explicit topology-only mode.  Its measured
        # collision area is still useful metadata and is not a fabricated
        # point cloud.  If sampling was requested (or expected_points is
        # positive), an empty cloud with area is inconsistent and is rejected.
        zero_density = bool(
            "requested_density_per_m2" in segment
            and float(segment["requested_density_per_m2"]) == 0.0
            and int(segment.get("expected_points", 0)) == 0
        )
        if float(segment.get("area_m2", 0.0)) != 0.0 and not zero_density:
            errors.append(f"empty segment {segment.get('segment_id')} has nonzero area")
    if empty_segments:
        warnings.append(f"{len(empty_segments)} physical segments have no collision samples")

    return {
        "track": root.name,
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "physical_is_cycle": actual_cycle,
        "non_looping_race": bool(race.get("non_looping", False)),
        "retained_kmp_edges": len(retained),
        "covered_kmp_edges": len(retained & covered),
        "excluded_kmp_edges": sorted(excluded),
        "route_count": len(routes),
        "empty_segments": len(empty_segments),
    }


def validate_root(root: str | Path) -> dict:
    root = Path(root)
    tracks = sorted(
        path for path in root.iterdir()
        if path.is_dir() and (path / "segments.npz").exists()
    )
    reports = [validate_track_semantics(path) for path in tracks]
    return {
        "ok": bool(reports) and all(report["ok"] for report in reports),
        "tracks": reports,
        "track_count": len(reports),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output/pipeline_output_physical_26")
    args = parser.parse_args(argv)
    root = Path(args.output)
    report = validate_root(root)
    (root / "semantic_qa_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for track in report["tracks"]:
        for error in track["errors"]:
            print(f"ERROR {track['track']}: {error}")
        for warning in track["warnings"]:
            print(f"WARNING {track['track']}: {warning}")
    print(f"Semantic QA: {report['track_count']} tracks, ok={report['ok']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
