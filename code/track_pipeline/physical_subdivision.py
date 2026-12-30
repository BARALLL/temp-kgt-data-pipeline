"""Shared physical subdivision for all retained KMP terrain edges."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np

from .assembly import SubdivisionResult
from .config import PipelineConfig
from .geometry import edge_length_m, point_on_midline
from .models import CheckpointEdge, CheckpointGraph, Route, Segment, Slice
from .route_enumeration import route_traversal_slices

EPS = 1e-9


class PhysicalSubdivider:
    """Build unique terrain pieces independently of race-route membership.

    Each segment contains one KMP-edge interval.  Route start/finish parameters
    are added as cuts, so an open approach and a closed lap can share the very
    same nodes without duplicating their geometry.  A zero-length KMP edge is
    retained as an explicit zero-length topology node; it is never given fake
    collision geometry.
    """

    def __init__(self, config: PipelineConfig):
        self.config = config

    @staticmethod
    def _signature(edge: CheckpointEdge, start: float, end: float) -> tuple:
        return (
            edge.from_cp,
            edge.to_cp,
            round(float(start), 9),
            round(float(end), 9),
        )

    def _make_segment(
        self,
        graph: CheckpointGraph,
        edge: CheckpointEdge,
        start: float,
        end: float,
        segment_id: int,
    ) -> Segment:
        length = edge_length_m(graph, edge) * max(0.0, end - start)
        slice_ = Slice(edge, float(start), float(end))
        return Segment(
            segment_id=segment_id,
            slices=[slice_],
            length_m=float(length),
            start_mid=point_on_midline(graph, edge, float(start)),
            end_mid=point_on_midline(graph, edge, float(end)),
            signature=self._signature(edge, start, end),
        )

    def _cuts(
        self,
        graph: CheckpointGraph,
        edge: CheckpointEdge,
        route_slices: list[list],
    ) -> list[float]:
        length = edge_length_m(graph, edge)
        cuts = {0.0, 1.0}
        if length > EPS:
            target = float(self.config.target_length_m)
            # Target-length cuts are measured from the checkpoint-aligned edge
            # start.  Route-specific cuts are unioned below, so partial approach
            # and finish intervals never create overlapping terrain pieces.
            count = int(length / target)
            for index in range(1, count + 1):
                value = index * target / length
                if value < 1.0 - EPS:
                    cuts.add(float(value))
        for slices in route_slices:
            for slice_ in slices:
                if slice_.edge.key == edge.key:
                    cuts.add(float(np.clip(slice_.t_start, 0.0, 1.0)))
                    cuts.add(float(np.clip(slice_.t_end, 0.0, 1.0)))
        ordered = sorted(cuts)
        result: list[float] = []
        for value in ordered:
            if not result or abs(value - result[-1]) > 1e-8:
                result.append(value)
        if result[0] != 0.0:
            result.insert(0, 0.0)
        if result[-1] != 1.0:
            result.append(1.0)
        return result

    def subdivide(self, graph: CheckpointGraph, routes: list[Route]) -> SubdivisionResult:
        physical = graph.race.physical_edges if graph.race is not None else graph.edges
        route_slices = [route_traversal_slices(route, graph) for route in routes]
        diagnostics = {
            "route_segment_counts": [],
            "zero_length_edges": 0,
            "zero_length_segments": 0,
            "duplicate_route_segments": 0,
            "physical_kmp_edges": len(physical),
            "covered_kmp_edges": 0,
            "excluded_kmp_edges": [list(edge.key) for edge in (graph.race.excluded_edges if graph.race else [])],
            "route_mapping_warnings": [],
        }
        segments: list[Segment] = []
        by_edge: dict[tuple[int, int], list[Segment]] = defaultdict(list)
        for edge_key in sorted(physical):
            edge = physical[edge_key]
            length = edge_length_m(graph, edge)
            cuts = self._cuts(graph, edge, route_slices)
            edge_segments: list[Segment] = []
            if length <= EPS:
                diagnostics["zero_length_edges"] += 1
                segment = self._make_segment(graph, edge, 0.0, 0.0, len(segments))
                segments.append(segment)
                edge_segments.append(segment)
                diagnostics["zero_length_segments"] += 1
            else:
                for start, end in zip(cuts, cuts[1:]):
                    if end - start <= 1e-8:
                        continue
                    segment = self._make_segment(graph, edge, start, end, len(segments))
                    segments.append(segment)
                    edge_segments.append(segment)
                if not edge_segments:
                    # This is only reachable for a degenerate parameterization;
                    # retain the source edge rather than dropping its topology.
                    segment = self._make_segment(graph, edge, 0.0, 1.0, len(segments))
                    segments.append(segment)
                    edge_segments.append(segment)
                    diagnostics["zero_length_segments"] += 1
            by_edge[edge_key].extend(edge_segments)
            diagnostics["covered_kmp_edges"] += 1

        def ids_for_slice(edge: CheckpointEdge, start: float, end: float) -> list[int]:
            candidates = by_edge.get(edge.key, [])
            if end - start <= EPS:
                return [candidates[0].segment_id] if candidates else []
            selected = [
                segment for segment in candidates
                if segment.start_slice.t_start >= start - 1e-7
                and segment.end_slice.t_end <= end + 1e-7
                and min(segment.end_slice.t_end, end) - max(segment.start_slice.t_start, start) > EPS
            ]
            selected.sort(key=lambda segment: segment.start_slice.t_start)
            if not selected:
                diagnostics["route_mapping_warnings"].append(
                    f"no physical segment covers {edge.key} [{start:.9f}, {end:.9f}]"
                )
            return [segment.segment_id for segment in selected]

        route_segment_ids: list[list[int]] = []
        for route, slices in zip(routes, route_slices):
            ids: list[int] = []
            for slice_ in slices:
                ids.extend(ids_for_slice(slice_.edge, slice_.t_start, slice_.t_end))
            route_segment_ids.append(ids)
            diagnostics["route_segment_counts"].append(len(ids))
            for node_id in ids:
                if route.route_id not in segments[node_id].route_ids:
                    segments[node_id].route_ids.append(route.route_id)

        # Build physical adjacency first, independently of route selection.
        link_routes: dict[tuple[int, int], set[int]] = defaultdict(set)
        link_kmp: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)

        def add_link(source: int, target: int, kmp_keys: Iterable[tuple[int, int]]) -> None:
            if source == target:
                # A zero-length placeholder can produce a self-link.  It is not
                # a drivable terrain connection and must not create a false
                # physical cycle.
                return
            link_routes[(source, target)]  # initialize the mapping
            link_kmp[(source, target)].update(kmp_keys)

        first_last: dict[tuple[int, int], tuple[int, int]] = {}
        for edge_key, edge_segments in by_edge.items():
            ids = [segment.segment_id for segment in edge_segments]
            first_last[edge_key] = (ids[0], ids[-1])
            for source, target in zip(ids, ids[1:]):
                add_link(source, target, [edge_key])

        physical_outgoing: dict[int, list[CheckpointEdge]] = defaultdict(list)
        for edge in physical.values():
            physical_outgoing[edge.from_cp].append(edge)
        for values in physical_outgoing.values():
            values.sort(key=lambda edge: edge.key)
        for edge in physical.values():
            if edge.key not in first_last:
                continue
            source = first_last[edge.key][1]
            for next_edge in physical_outgoing.get(edge.to_cp, []):
                if next_edge.key not in first_last:
                    continue
                target = first_last[next_edge.key][0]
                add_link(source, target, [edge.key, next_edge.key])

        # Route membership annotates, but never creates, physical links.
        for route, ids in zip(routes, route_segment_ids):
            for source, target in zip(ids, ids[1:]):
                if (source, target) in link_routes:
                    link_routes[(source, target)].add(route.route_id)
                else:
                    diagnostics["route_mapping_warnings"].append(
                        f"route {route.route_id} uses missing physical link {source}->{target}"
                    )
            if route.is_cycle and ids:
                source, target = ids[-1], ids[0]
                if (source, target) in link_routes:
                    link_routes[(source, target)].add(route.route_id)
                else:
                    diagnostics["route_mapping_warnings"].append(
                        f"closed route {route.route_id} has no physical closing link {source}->{target}"
                    )

        links = [
            {
                "source": source,
                "target": target,
                "routes": sorted(link_routes[(source, target)]),
                "kmp_edges": [list(key) for key in sorted(link_kmp[(source, target)])],
            }
            for (source, target) in sorted(link_routes)
        ]
        diagnostics["unique_segments"] = len(segments)
        diagnostics["graph_links"] = len(links)
        diagnostics["route_mapping_warnings"] = sorted(set(diagnostics["route_mapping_warnings"]))
        return SubdivisionResult(
            segments=segments,
            route_segment_ids=route_segment_ids,
            links=links,
            diagnostics=diagnostics,
        )
