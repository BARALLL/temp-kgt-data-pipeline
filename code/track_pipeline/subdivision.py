"""Continuous midline subdivision with split/merge boundaries."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from .assembly import SubdivisionResult
from .config import PipelineConfig
from .geometry import edge_length_m, point_on_midline
from .models import CheckpointGraph, Route, Segment, Slice


class Subdivider:
    """Subdivide routes without resetting at ordinary checkpoint borders.

    A route is a cycle of checkpoint-to-checkpoint edges.  The KMP start is a
    partial first edge at both ends of the lap, which avoids dropping the short
    piece between the kart start and the lap-counter line.
    """

    def __init__(self, config: PipelineConfig):
        self.config = config

    @staticmethod
    def _signature(slices: List[Slice]) -> tuple:
        return tuple(
            (
                s.edge.from_cp,
                s.edge.to_cp,
                round(float(s.t_start), 8),
                round(float(s.t_end), 8),
            )
            for s in slices
        )

    def _make_segment(self, slices: List[Slice], graph: CheckpointGraph) -> Segment:
        length = sum(
            edge_length_m(graph, s.edge) * max(0.0, s.t_end - s.t_start) for s in slices
        )
        first, last = slices[0], slices[-1]
        return Segment(
            segment_id=-1,
            slices=list(slices),
            length_m=float(length),
            start_mid=point_on_midline(graph, first.edge, first.t_start),
            end_mid=point_on_midline(graph, last.edge, last.t_end),
            signature=self._signature(slices),
        )

    def _traversal_slices(self, route: Route, graph: CheckpointGraph) -> List[Slice]:
        if not route.edges:
            return []
        first = route.edges[0]
        t0 = float(np.clip(route.start_t, 0.0, 1.0))
        eps = 1e-9
        result: List[Slice] = []
        # Initial partial edge: start -> end of the first checkpoint quad.
        if t0 < 1.0 - eps:
            result.append(Slice(first, t0, 1.0))
        # All following edges are traversed in full.
        for edge in route.edges[1:]:
            result.append(Slice(edge, 0.0, 1.0))
        # Close the lap with the beginning of the first edge.  These two
        # partial pieces do not overlap when 0 < t0 < 1.
        if t0 > eps and route.is_cycle:
            result.append(Slice(first, 0.0, t0))
        return result

    def _force_cut_after(self, edge, graph: CheckpointGraph) -> bool:
        vertex = edge.to_cp
        split = len(graph.outgoing.get(vertex, [])) > 1
        merge = len(graph.incoming.get(vertex, [])) > 1
        return (split and self.config.force_cut_at_splits) or (merge and self.config.force_cut_at_merges)

    def _subdivide_route(
        self, route: Route, graph: CheckpointGraph, diagnostics: dict
    ) -> List[Segment]:
        traversal = self._traversal_slices(route, graph)
        target = float(self.config.target_length_m)
        eps = 1e-8
        current: List[Slice] = []
        accumulated = 0.0
        result: List[Segment] = []

        def finish() -> None:
            nonlocal current, accumulated
            if current:
                segment = self._make_segment(current, graph)
                if segment.length_m > eps:
                    result.append(segment)
                else:
                    diagnostics["zero_length_segments"] += 1
            current = []
            accumulated = 0.0

        for slice_ in traversal:
            edge_len = edge_length_m(graph, slice_.edge)
            if edge_len <= eps:
                diagnostics["zero_length_edges"] += 1
                if self._force_cut_after(slice_.edge, graph) and current:
                    finish()
                continue
            pos = float(slice_.t_start)
            end = float(slice_.t_end)
            while pos < end - eps:
                remaining = (end - pos) * edge_len
                needed = target - accumulated
                if needed <= eps:
                    finish()
                    needed = target
                if remaining < needed - eps:
                    current.append(Slice(slice_.edge, pos, end))
                    accumulated += remaining
                    pos = end
                else:
                    dt = needed / edge_len
                    cut = min(end, pos + dt)
                    if cut > pos + eps:
                        current.append(Slice(slice_.edge, pos, cut))
                    finish()
                    pos = cut
            # A branch/merge vertex is a hard boundary, even when the remainder
            # is shorter than the target length.
            if slice_.t_end >= 1.0 - eps and self._force_cut_after(slice_.edge, graph):
                if current:
                    finish()
        if current:
            finish()
        diagnostics["route_segment_counts"].append(len(result))
        return result

    def subdivide(
        self, graph: CheckpointGraph, routes: List[Route]
    ) -> SubdivisionResult:
        diagnostics = {
            "route_segment_counts": [],
            "zero_length_edges": 0,
            "zero_length_segments": 0,
            "duplicate_route_segments": 0,
        }
        route_segments: List[List[Segment]] = [
            self._subdivide_route(route, graph, diagnostics) for route in routes
        ]

        # Shared prefix/suffix sections occur in multiple alternative routes.
        # Canonicalize by their exact ordered slice geometry so they become one
        # graph node rather than duplicate point clouds.
        canonical: Dict[tuple, Segment] = {}
        segments: List[Segment] = []
        route_segment_ids: List[List[int]] = []
        for route, route_parts in zip(routes, route_segments):
            ids: List[int] = []
            for segment in route_parts:
                signature = segment.signature
                if signature not in canonical:
                    segment.segment_id = len(segments)
                    segment.route_ids = [route.route_id]
                    canonical[signature] = segment
                    segments.append(segment)
                else:
                    segment = canonical[signature]
                    diagnostics["duplicate_route_segments"] += 1
                    if route.route_id not in segment.route_ids:
                        segment.route_ids.append(route.route_id)
                ids.append(segment.segment_id)
            route_segment_ids.append(ids)

        # Provisional topology is useful for inspecting branches now and for
        # L1GC later.  Closing each route also preserves the lap connection.
        link_routes: Dict[Tuple[int, int], set] = defaultdict(set)
        for route, ids in zip(routes, route_segment_ids):
            if not ids:
                continue
            for a, b in zip(ids, ids[1:]):
                link_routes[(a, b)].add(route.route_id)
            if route.is_cycle:
                link_routes[(ids[-1], ids[0])].add(route.route_id)
        links = [
            {"source": a, "target": b, "routes": sorted(route_ids)}
            for (a, b), route_ids in sorted(link_routes.items())
        ]
        diagnostics["unique_segments"] = len(segments)
        diagnostics["graph_links"] = len(links)
        return SubdivisionResult(
            segments=segments,
            route_segment_ids=route_segment_ids,
            links=links,
            diagnostics=diagnostics,
        )
