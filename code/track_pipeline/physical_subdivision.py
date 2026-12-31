"""Continuous, unique physical-track subdivision for retained KMP terrain.

The checkpoint graph describes both terrain and race logic.  This stage uses
only ``RaceAnalysis.physical_edges`` for geometry: repeated race laps never
create another copy of a quad.  A walk packs target-length pieces across
ordinary checkpoint boundaries; the selected KMP/CP0 origin and enabled
split/merge boundaries are the hard cuts.  Route and lap occurrences are
aligned afterwards, so they can reuse a physical node without duplicating its
geometry.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .assembly import SubdivisionResult
from .config import PipelineConfig
from .geometry import edge_length_m, point_on_midline, slice_length_m
from .models import CheckpointEdge, CheckpointGraph, Route, Segment, Slice
from .route_enumeration import route_segment_occurrences

EPS = 1e-9
PARAM_EPS = 1e-7


class PhysicalSubdivider:
    """Build shared physical segments once, independently of lap count."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    @staticmethod
    def _signature(slices: list[Slice]) -> tuple:
        return tuple(
            (
                slice_.edge.from_cp,
                slice_.edge.to_cp,
                round(float(slice_.t_start), 9),
                round(float(slice_.t_end), 9),
            )
            for slice_ in slices
        )

    def _make_segment(
        self,
        graph: CheckpointGraph,
        slices: list[Slice],
        segment_id: int,
    ) -> Segment:
        length = float(sum(slice_length_m(graph, slice_) for slice_ in slices))
        first, last = slices[0], slices[-1]
        return Segment(
            segment_id=segment_id,
            slices=list(slices),
            length_m=length,
            start_mid=point_on_midline(graph, first.edge, float(first.t_start)),
            end_mid=point_on_midline(graph, last.edge, float(last.t_end)),
            signature=self._signature(slices),
        )

    @staticmethod
    def _origin(
        graph: CheckpointGraph,
        routes: list[Route],
        physical: dict[tuple[int, int], CheckpointEdge],
        outgoing: dict[int, list[CheckpointEdge]],
        config: PipelineConfig,
    ) -> tuple[CheckpointEdge | None, float, int | None, str | None]:
        """Choose the physical origin without using lap repetitions."""
        if config.start_mode == "lap_counter":
            # ``lap_counter`` mode is explicitly CP0-based, rather than an
            # arbitrary later lap-counter used by a multi-interval race.
            checkpoint = (
                0
                if 0 in graph.checkpoints and graph.checkpoints[0].type == "lap_counter"
                else graph.lap_checkpoint
            )
            if checkpoint is None and graph.race is not None:
                checkpoint = graph.race.start_lap
            candidates = list(outgoing.get(checkpoint, []))
            preferred = None
            for route in routes:
                lap_edges = route.lap_edges or route.edges
                for edge in lap_edges:
                    if edge.from_cp == checkpoint and edge.key in physical:
                        preferred = edge
                        break
                if preferred is not None:
                    break
            if preferred is not None:
                candidates = [preferred] + [edge for edge in candidates if edge.key != preferred.key]
            if candidates:
                edge = candidates[0]
                return edge, 0.0, int(edge.from_cp), None
            # A malformed/open graph can have no outgoing retained edge.  Keep
            # a deterministic fallback and let coverage diagnostics report it.
            edge = min(physical.values(), key=lambda item: item.key) if physical else None
            return edge, 0.0, checkpoint, "CP0 has no retained outgoing physical edge"

        selected = None
        for route in routes:
            edge = physical.get(route.start_edge_key)
            if edge is not None:
                selected = (edge, float(route.start_t))
                break
        if selected is None and routes:
            # This fallback is only for manually constructed legacy routes.
            for route in routes:
                for edge in route.edges:
                    if edge.key in physical:
                        selected = (edge, float(route.start_t))
                        break
                if selected is not None:
                    break
        if selected is None:
            edge = min(physical.values(), key=lambda item: item.key) if physical else None
            return edge, 0.0, edge.from_cp if edge is not None else None, "no route origin could be selected"

        edge, start_t = selected
        start_t = min(1.0, max(0.0, start_t))
        if start_t >= 1.0 - EPS:
            # A projection at the end of an incoming quad is the same physical
            # origin as t=0 on its outgoing quad.  Normalize when possible.
            candidates = list(outgoing.get(edge.to_cp, []))
            if candidates:
                next_edge = min(candidates, key=lambda item: item.key)
                return next_edge, 0.0, int(next_edge.from_cp), None
            return edge, 1.0, int(edge.to_cp), "KMP origin is at a terminal checkpoint"
        if start_t <= EPS:
            return edge, 0.0, int(edge.from_cp), None
        return edge, start_t, None, None

    @staticmethod
    def _closed_walk(walk: list[dict], closed_by_next: bool) -> bool:
        if closed_by_next or not walk:
            return bool(closed_by_next)
        first, last = walk[0], walk[-1]
        if (
            first["edge"].key == last["edge"].key
            and first["t0"] > EPS
            and abs(float(first["t0"]) - float(last["t1"])) <= PARAM_EPS
        ):
            return True
        return bool(
            first["t0"] <= EPS
            and last["t1"] >= 1.0 - EPS
            and last["edge"].to_cp == first["edge"].from_cp
        )

    def _pack_walk(
        self,
        graph: CheckpointGraph,
        walk: list[dict],
        segments: list[Segment],
    ) -> list[int]:
        """Pack one continuous walk, resetting only at its hard endpoints."""
        target = float(self.config.target_length_m)
        current: list[Slice] = []
        accumulated = 0.0
        result: list[int] = []

        def finish() -> None:
            nonlocal current, accumulated
            if current and accumulated > EPS:
                segment = self._make_segment(graph, current, len(segments))
                segments.append(segment)
                result.append(segment.segment_id)
            current = []
            accumulated = 0.0

        for interval in walk:
            edge = interval["edge"]
            edge_length = edge_length_m(graph, edge)
            if edge_length <= EPS:
                continue
            pos = float(interval["t0"])
            end = float(interval["t1"])
            while pos < end - PARAM_EPS:
                remaining = (end - pos) * edge_length
                needed = target - accumulated
                if needed <= PARAM_EPS:
                    finish()
                    needed = target
                if remaining < needed - PARAM_EPS:
                    current.append(Slice(edge, pos, end))
                    accumulated += remaining
                    pos = end
                else:
                    cut = min(end, pos + needed / edge_length)
                    if cut > pos + PARAM_EPS:
                        current.append(Slice(edge, pos, cut))
                        accumulated += (cut - pos) * edge_length
                    finish()
                    pos = cut
        finish()
        return result

    def subdivide(self, graph: CheckpointGraph, routes: list[Route]) -> SubdivisionResult:
        physical = (
            graph.race.physical_edges
            if graph.race is not None
            else graph.edges
        )
        outgoing: dict[int, list[CheckpointEdge]] = defaultdict(list)
        incoming: dict[int, list[CheckpointEdge]] = defaultdict(list)
        for edge in physical.values():
            outgoing[edge.from_cp].append(edge)
            incoming[edge.to_cp].append(edge)
        for values in outgoing.values():
            values.sort(key=lambda edge: edge.key)
        for values in incoming.values():
            values.sort(key=lambda edge: edge.key)

        origin_edge, origin_t, origin_vertex, origin_warning = self._origin(
            graph, routes, physical, outgoing, self.config
        )
        diagnostics: dict = {
            "route_segment_counts": [],
            "zero_length_edges": 0,
            "zero_length_segments": 0,
            "duplicate_route_segments": 0,
            "physical_kmp_edges": len(physical),
            "covered_kmp_edges": 0,
            "excluded_kmp_edges": [
                list(edge.key) for edge in (graph.race.excluded_edges if graph.race else [])
            ],
            "route_mapping_warnings": [],
            "origin": {
                "edge": list(origin_edge.key) if origin_edge is not None else None,
                "t": float(origin_t),
                "checkpoint": origin_vertex,
                "mode": self.config.start_mode,
            },
            "walk_count": 0,
            "hard_split_vertices": [],
            "hard_merge_vertices": [],
        }
        if origin_warning:
            diagnostics["route_mapping_warnings"].append(origin_warning)

        split_vertices = {
            vertex for vertex, values in outgoing.items() if len(values) > 1
        }
        merge_vertices = {
            vertex for vertex, values in incoming.items() if len(values) > 1
        }
        hard_vertices: set[int] = set()
        if self.config.force_cut_at_splits:
            hard_vertices.update(split_vertices)
        if self.config.force_cut_at_merges:
            hard_vertices.update(merge_vertices)
        diagnostics["hard_split_vertices"] = sorted(split_vertices) if self.config.force_cut_at_splits else []
        diagnostics["hard_merge_vertices"] = sorted(merge_vertices) if self.config.force_cut_at_merges else []
        # The origin is always a packing boundary.  It is not a race/lap cut;
        # it simply makes the first physical segment start at the KTPT/CP0.
        walk_blocked_vertices = set(hard_vertices)
        if origin_vertex is not None:
            walk_blocked_vertices.add(origin_vertex)

        # Atomic intervals are split only at the selected origin.  Target cuts
        # are applied later while packing, never independently per KMP edge.
        intervals: list[dict] = []
        by_edge: dict[tuple[int, int], list[dict]] = defaultdict(list)
        zero_edges: list[CheckpointEdge] = []
        for edge_key in sorted(physical):
            edge = physical[edge_key]
            if edge_length_m(graph, edge) <= EPS:
                zero_edges.append(edge)
                diagnostics["zero_length_edges"] += 1
                continue
            parameters = [0.0, 1.0]
            if (
                origin_edge is not None
                and origin_edge.key == edge.key
                and EPS < origin_t < 1.0 - EPS
            ):
                parameters.append(float(origin_t))
            parameters = sorted(parameters)
            clean: list[float] = []
            for value in parameters:
                if not clean or abs(value - clean[-1]) > PARAM_EPS:
                    clean.append(value)
            for start, end in zip(clean, clean[1:]):
                if end - start <= PARAM_EPS:
                    continue
                interval = {
                    "id": len(intervals),
                    "edge": edge,
                    "t0": float(start),
                    "t1": float(end),
                }
                intervals.append(interval)
                by_edge[edge_key].append(interval)

        # Physical adjacency within an edge includes the origin cut; packing
        # adjacency deliberately does not cross that cut.
        walk_next: dict[int, int] = {}
        walk_previous: dict[int, int] = {}
        for values in by_edge.values():
            for first, second in zip(values, values[1:]):
                is_origin_cut = bool(
                    origin_edge is not None
                    and first["edge"].key == origin_edge.key
                    and abs(float(first["t1"]) - origin_t) <= PARAM_EPS
                    and abs(float(second["t0"]) - origin_t) <= PARAM_EPS
                )
                if not is_origin_cut:
                    walk_next[first["id"]] = second["id"]
                    walk_previous[second["id"]] = first["id"]

        # Pair deterministic incoming/outgoing atomic paths when branch cuts
        # are disabled.  Physical links still retain the full cross-product at
        # the checkpoint; only the choice of a continuous walk is paired.
        for vertex in sorted(set(outgoing) | set(incoming)):
            if vertex in walk_blocked_vertices:
                continue
            incoming_last = [
                by_edge[edge.key][-1]
                for edge in incoming.get(vertex, [])
                if by_edge.get(edge.key)
            ]
            outgoing_first = [
                by_edge[edge.key][0]
                for edge in outgoing.get(vertex, [])
                if by_edge.get(edge.key)
            ]
            incoming_last.sort(key=lambda item: item["edge"].key)
            outgoing_first.sort(key=lambda item: item["edge"].key)
            used_targets: set[int] = set()
            for source in incoming_last:
                if source["id"] in walk_next:
                    continue
                target = next(
                    (
                        candidate for candidate in outgoing_first
                        if candidate["id"] not in used_targets
                        and candidate["id"] not in walk_previous
                    ),
                    None,
                )
                if target is None:
                    continue
                walk_next[source["id"]] = target["id"]
                walk_previous[target["id"]] = source["id"]
                used_targets.add(target["id"])

        unassigned = {interval["id"] for interval in intervals}
        walks: list[tuple[list[dict], bool]] = []

        def extract_assigned(start_id: int) -> tuple[list[dict], bool]:
            walk: list[dict] = []
            walk_ids: set[int] = set()
            current = start_id
            closed = False
            while current in unassigned:
                unassigned.remove(current)
                walk.append(intervals[current])
                walk_ids.add(current)
                next_id = walk_next.get(current)
                if next_id is None:
                    break
                if next_id == start_id or next_id in walk_ids:
                    closed = True
                    break
                if next_id not in unassigned:
                    break
                current = next_id
            return walk, closed

        start_interval = None
        if origin_edge is not None and by_edge.get(origin_edge.key):
            values = by_edge[origin_edge.key]
            if origin_t <= EPS:
                start_interval = values[0]
            elif origin_t >= 1.0 - EPS:
                start_interval = None
            else:
                start_interval = next(
                    (
                        value for value in values
                        if abs(float(value["t0"]) - origin_t) <= PARAM_EPS
                    ),
                    None,
                )
        if start_interval is not None:
            walks.append(extract_assigned(start_interval["id"]))

        def interval_sort_key(interval_id: int) -> tuple:
            interval = intervals[interval_id]
            return (
                interval["edge"].key,
                float(interval["t0"]),
                float(interval["t1"]),
                interval_id,
            )

        while unassigned:
            sources = [
                interval_id for interval_id in unassigned
                if walk_previous.get(interval_id) not in unassigned
            ]
            start_id = min(sources or list(unassigned), key=interval_sort_key)
            walks.append(extract_assigned(start_id))

        segments: list[Segment] = []
        walk_segment_ids: list[list[int]] = []
        for walk, closed_by_next in walks:
            ids = self._pack_walk(graph, walk, segments)
            walk_segment_ids.append(ids)
            diagnostics["walk_count"] += 1

        # Preserve zero-length retained quads as explicit topology-only nodes;
        # excluded race/reset return links never enter ``physical`` and thus
        # cannot acquire geometry here.
        for edge in zero_edges:
            segment = self._make_segment(graph, [Slice(edge, 0.0, 0.0)], len(segments))
            segments.append(segment)
            diagnostics["zero_length_segments"] += 1

        # Index every physical piece by edge.  A target cut can split an atomic
        # interval, so vertex links use the first/last piece, not one ID per
        # atomic interval.
        pieces_by_edge: dict[tuple[int, int], list[tuple[float, float, int]]] = defaultdict(list)
        for segment in segments:
            for slice_ in segment.slices:
                pieces_by_edge[slice_.edge.key].append(
                    (float(slice_.t_start), float(slice_.t_end), int(segment.segment_id))
                )
        for values in pieces_by_edge.values():
            values.sort(key=lambda item: (item[0], item[1], item[2]))

        link_routes: dict[tuple[int, int], set[int]] = defaultdict(set)
        link_kmp: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
        route_only_links: set[tuple[int, int]] = set()

        def add_link(
            source: int,
            target: int,
            kmp_keys: Iterable[tuple[int, int]],
            *,
            route_id: int | None = None,
            allow_self: bool = False,
            route_only: bool = False,
        ) -> None:
            if source == target and (
                not allow_self or segments[source].length_m <= EPS
            ):
                return
            key = (int(source), int(target))
            link_routes[key]  # initialize even for unannotated terrain links
            link_kmp[key].update(kmp_keys)
            if route_only:
                route_only_links.add(key)
            if route_id is not None:
                link_routes[key].add(int(route_id))

        # Links between consecutive pieces on each unique quad.
        for edge_key, values in pieces_by_edge.items():
            for first, second in zip(values, values[1:]):
                add_link(first[2], second[2], [edge_key])

        # Full physical cross-product at every checkpoint.  This retains
        # terrain not used by any selected race route as well as branch links.
        for vertex in sorted(set(outgoing) | set(incoming)):
            incoming_pieces = []
            for edge in incoming.get(vertex, []):
                values = pieces_by_edge.get(edge.key, [])
                if values:
                    incoming_pieces.append((edge, values[-1]))
            outgoing_pieces = []
            for edge in outgoing.get(vertex, []):
                values = pieces_by_edge.get(edge.key, [])
                if values:
                    outgoing_pieces.append((edge, values[0]))
            for incoming_edge, source_piece in incoming_pieces:
                for outgoing_edge, target_piece in outgoing_pieces:
                    add_link(
                        source_piece[2],
                        target_piece[2],
                        [incoming_edge.key, outgoing_edge.key],
                    )

        # Close any walk that is geometrically a loop.  A one-node loop needs
        # an explicit self-link; it represents the physical return connection,
        # not a duplicated terrain interval.
        for (walk, closed_by_next), ids in zip(walks, walk_segment_ids):
            if not ids or not self._closed_walk(walk, closed_by_next):
                continue
            first_edge = walk[0]["edge"]
            last_edge = walk[-1]["edge"]
            add_link(
                ids[-1], ids[0], [first_edge.key, last_edge.key], allow_self=True
            )

        # Everything added above is physical terrain topology.  Route-only
        # links are marked separately below so a lap occurrence cannot create
        # a new physical edge merely because it reuses a node partway through.
        physical_link_keys = set(link_routes)

        # Align complete race traversals and individual lap occurrences with
        # the shared physical segments.  Route links annotate existing terrain
        # connectivity and also cover route-local self transitions.
        route_segment_ids: list[list[int]] = []
        for route in routes:
            ids, occurrences, warnings = route_segment_occurrences(graph, route, segments)
            route_segment_ids.append(ids)
            diagnostics["route_segment_counts"].append(len(ids))
            diagnostics["route_mapping_warnings"].extend(warnings)
            for occurrence in occurrences:
                segment_id = occurrence["segment_id"]
                if route.route_id not in segments[segment_id].route_ids:
                    segments[segment_id].route_ids.append(route.route_id)
            for occurrence in occurrences:
                occurrence["kmp_edges"] = sorted({
                    slice_.edge.key for slice_ in occurrence["slices"]
                })
            for first, second in zip(occurrences, occurrences[1:]):
                add_link(
                    first["segment_id"],
                    second["segment_id"],
                    sorted({
                        key
                        for occurrence in (first, second)
                        for key in occurrence["kmp_edges"]
                    }),
                    route_id=route.route_id,
                    allow_self=True,
                    route_only=(first["segment_id"], second["segment_id"]) not in physical_link_keys,
                )
            if route.is_cycle and ids:
                add_link(
                    ids[-1], ids[0],
                    sorted({
                        key
                        for occurrence in (occurrences[0], occurrences[-1])
                        for key in occurrence["kmp_edges"]
                    }),
                    route_id=route.route_id,
                    allow_self=True,
                    route_only=(ids[-1], ids[0]) not in physical_link_keys,
                )

        diagnostics["unique_segments"] = len(segments)
        diagnostics["graph_links"] = len(link_routes)
        diagnostics["physical_graph_links"] = len(physical_link_keys)
        diagnostics["route_only_links"] = len(route_only_links)
        diagnostics["covered_kmp_edges"] = len(physical)
        diagnostics["route_mapping_warnings"] = sorted(set(diagnostics["route_mapping_warnings"]))
        interval_signatures = [
            (
                slice_.edge.key,
                round(float(slice_.t_start), 9),
                round(float(slice_.t_end), 9),
            )
            for segment in segments for slice_ in segment.slices
        ]
        diagnostics["duplicate_route_segments"] = (
            len(interval_signatures) - len(set(interval_signatures))
        )
        diagnostics["repeated_route_occurrences"] = sum(
            max(0, len(ids) - len(set(ids))) for ids in route_segment_ids
        )
        links = []
        for source, target in sorted(link_routes):
            record = {
                "source": source,
                "target": target,
                "routes": sorted(link_routes[(source, target)]),
                "kmp_edges": [list(key) for key in sorted(link_kmp[(source, target)])],
            }
            if (source, target) in route_only_links:
                record["route_only"] = True
            links.append(record)
        return SubdivisionResult(
            segments=segments,
            route_segment_ids=route_segment_ids,
            links=links,
            diagnostics=diagnostics,
        )
