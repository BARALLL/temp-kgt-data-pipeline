"""Semantic tests for shared physical terrain and complete race traversals."""

from __future__ import annotations

import json
import unittest
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from track_pipeline.config import PipelineConfig
from track_pipeline.checkpoints import load_checkpoint_graph
from track_pipeline.models import (
    Checkpoint,
    CheckpointEdge,
    CheckpointGraph,
    PointCloud,
    Route,
)
from track_pipeline.graph_features import _slice_length
from track_pipeline.physical_graph import (
    _progress_delta,
    _progress_kind,
    _progress_value,
    _route_progress_context,
    assemble_physical_graph,
)
from track_pipeline.physical_subdivision import PhysicalSubdivider
from track_pipeline.race import (
    analyze_race,
    checkpoint_events,
    enumerate_race_routes,
    progress_intervals,
    route_traversal_slices,
)


def _graph(
    edge_keys: list[tuple[int, int]],
    *,
    lap_indices: list[int],
    key_indices: dict[int, int] | None = None,
    starts: list[list[float]] | None = None,
    closing: tuple[int, int] | None = None,
) -> CheckpointGraph:
    key_indices = key_indices or {}
    count = max(max(edge) for edge in edge_keys) + 1
    checkpoints = {}
    for index in range(count):
        if index in lap_indices:
            kind, raw, key = "lap_counter", 0, None
        elif index in key_indices:
            kind, raw, key = "key_checkpoint", key_indices[index], key_indices[index]
        else:
            kind, raw, key = "regular", 255, None
        checkpoints[index] = Checkpoint(
            index=index,
            left=np.array([float(index * 10), -2.0]),
            right=np.array([float(index * 10), 2.0]),
            prev=None if index == 0 else index - 1,
            next=None,
            group=0 if index < count - 1 else 1,
            type=kind,
            type_raw=raw,
            key_number=key,
        )
    edges = {}
    for key in edge_keys:
        kind = "transition" if key == closing else "within"
        edges[key] = CheckpointEdge(*key, kind, 0, 1 if kind == "transition" else 0)
    outgoing = defaultdict(list)
    incoming = defaultdict(list)
    for index in checkpoints:
        outgoing[index] = []
        incoming[index] = []
    for edge in edges.values():
        outgoing[edge.from_cp].append(edge)
        incoming[edge.to_cp].append(edge)
    for values in outgoing.values():
        values.sort(key=lambda edge: edge.key)
    for values in incoming.values():
        values.sort(key=lambda edge: edge.key)
    return CheckpointGraph(
        checkpoints=checkpoints,
        groups={},
        edges=edges,
        outgoing=dict(outgoing),
        incoming=dict(incoming),
        start_points=[{"position": list(position)} for position in (starts or [])],
    )


def _record(lap_count: int) -> dict:
    return {"stage_info": {"lap_count": lap_count}, "start_points": []}


def _assemble(graph: CheckpointGraph, routes, config: PipelineConfig):
    subdivision = PhysicalSubdivider(config).subdivide(graph, routes)
    clouds = []
    for segment in subdivision.segments:
        midpoint = (segment.start_mid + segment.end_mid) / 2.0
        clouds.append(PointCloud(
            positions=np.array([[midpoint[0], 0.0, midpoint[1]]]),
            collision_types=np.zeros(1, dtype=np.uint8),
            source_triangles=np.zeros(1, dtype=np.int32),
            area_m2=10.0,
            expected_points=1,
            candidate_points=1,
            fps_applied=False,
        ))
    assembly = assemble_physical_graph(
        track_name="synthetic",
        graph=graph,
        segments=subdivision.segments,
        point_clouds=clouds,
        routes=routes,
        route_segment_ids=subdivision.route_segment_ids,
        provisional_links=subdivision.links,
        kmp_record={},
        config=config,
    )
    return subdivision, assembly


def _cycle(links: list[dict]) -> bool:
    outgoing = defaultdict(list)
    for link in links:
        outgoing[link["source"]].append(link["target"])
    state = {}

    def visit(node):
        state[node] = 1
        for target in outgoing[node]:
            if state.get(target) == 1:
                return True
            if state.get(target, 0) == 0 and visit(target):
                return True
        state[node] = 2
        return False

    return any(visit(node) for node in list(outgoing) if state.get(node, 0) == 0)


class PhysicalRaceTests(unittest.TestCase):
    def test_loop_lap_count_changes_occurrences_not_physical_graph(self):
        graph = _graph([(0, 1), (1, 2), (2, 0)], lap_indices=[0], starts=[[0.0, 0.0, 0.0]])
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=False)
        assembled = []
        for laps in (1, 3):
            record = _record(laps)
            analysis = analyze_race(graph, config, record)
            routes = enumerate_race_routes(graph, config, record)
            self.assertFalse(analysis.non_looping)
            self.assertEqual(len(routes), 1)
            self.assertEqual(routes[0].lap_repetitions, laps)
            subdivision, assembly = _assemble(graph, routes, config)
            self.assertTrue(assembly.graph["is_cycle"])
            self.assertEqual(assembly.routes[0]["counted_lap_counter_crossings"], laps)
            assembled.append((subdivision, assembly))
        first_segments = [segment.signature for segment in assembled[0][0].segments]
        second_segments = [segment.signature for segment in assembled[1][0].segments]
        self.assertEqual(first_segments, second_segments)
        self.assertEqual(assembled[0][0].links, assembled[1][0].links)
        # Continuous 36 m packing can combine several checkpoint quads into
        # one physical node.  Lap count must still leave that graph unchanged.
        self.assertEqual(
            assembled[0][1].graph["physical"]["forward_edge_count"],
            len([link for link in assembled[0][0].links if not link.get("route_only", False)]),
        )
        self.assertEqual(
            assembled[1][1].graph["physical"]["forward_edge_count"],
            len([link for link in assembled[1][0].links if not link.get("route_only", False)]),
        )

    def test_looping_progress_wraps_at_each_lap(self):
        graph = _graph([(0, 1), (1, 2), (2, 0)], lap_indices=[0], starts=[[0.0, 0.0, 0.0]])
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=False)
        record = _record(3)
        analyze_race(graph, config, record)
        routes = enumerate_race_routes(graph, config, record)
        _, assembly = _assemble(graph, routes, config)
        route = assembly.routes[0]

        self.assertEqual(route["progress_mode"], "lap_relative")
        self.assertAlmostEqual(route["lap_cycle_length_m"], 40.0)
        self.assertAlmostEqual(route["lap_progress_origin_distance_m"], 0.0)
        # Node occurrences now represent continuous 36 m pieces, not individual
        # checkpoint quads.  Every occurrence still uses the same lap-relative
        # normalization, and each lap reuses the same physical node sequence.
        lap_length = route["lap_cycle_length_m"]
        origin = route["lap_progress_origin_distance_m"]
        for entry in route["nodes"]:
            expected = ((entry["mid_distance_m"] - origin) % lap_length) / lap_length
            self.assertAlmostEqual(entry["progress"], expected)
        lap_events = [
            event for event in route["progress_events"]
            if event["type"] == "lap_counter"
        ]
        self.assertEqual(
            [event["distance_m"] for event in lap_events],
            [0.0, 40.0, 80.0, 120.0],
        )
        self.assertEqual(route["counted_lap_counter_crossings"], 3)
        lap_sequences = []
        for lap_index in range(3):
            start = lap_index * 40.0
            lap_sequences.append([
                (entry["node_id"], round(entry["progress"], 7))
                for entry in route["nodes"]
                if start <= entry["start_distance_m"] < start + 40.0
            ])
        self.assertEqual(lap_sequences[0], lap_sequences[1])
        self.assertEqual(lap_sequences[1], lap_sequences[2])
        self.assertTrue(all(edge["delta_progress"] >= 0.0 for edge in route["edges"]))

    def test_progress_boundaries_and_approach_delta(self):
        lap_context = {
            "mode": "lap_relative",
            "lap_length_m": 40.0,
            "origin_distance_m": 0.0,
        }
        self.assertEqual(_progress_value(0.0, lap_context, 120.0), 0.0)
        self.assertEqual(_progress_value(40.0, lap_context, 120.0), 0.0)
        self.assertAlmostEqual(_progress_value(39.0, lap_context, 120.0), 0.975)
        self.assertAlmostEqual(_progress_delta(0.95, 0.05, "lap_relative"), 0.10)
        self.assertAlmostEqual(_progress_delta(0.25, 0.75, "linear"), 0.50)

        approach_context = {
            "mode": "approach_then_lap",
            "approach_length_m": 10.0,
            "lap_length_m": 40.0,
            "origin_distance_m": 10.0,
        }
        self.assertEqual(_progress_kind(9.999, approach_context), "approach")
        self.assertEqual(_progress_kind(10.0, approach_context), "lap")
        self.assertEqual(_progress_value(10.0, approach_context, 50.0), 0.0)
        self.assertAlmostEqual(
            _progress_delta(0.99, 0.01, "approach_then_lap"), 0.02
        )

    def test_missing_start_lap_boundary_uses_warned_linear_fallback(self):
        graph = _graph(
            [(0, 1), (1, 2), (2, 0)],
            lap_indices=[0, 1],
            starts=[[0.0, 0.0, 0.0]],
        )
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=False)
        analysis = analyze_race(graph, config, _record(1))
        # This synthetic graph has two lap counters and no unambiguous reset,
        # so enumeration now fails closed.  Construct the route directly to
        # retain focused coverage of the progress fallback itself.
        cycle = [graph.edges[key] for key in ((0, 1), (1, 2), (2, 0))]
        route = Route(
            route_id=0,
            edges=list(cycle),
            start_t=0.0,
            start_edge_key=(0, 1),
            is_cycle=True,
            start_checkpoint=0,
            finish_checkpoint=0,
            lap_edges=list(cycle),
            lap_repetitions=1,
        )
        # CP1 is not the race's starting CP0 boundary.  It must not become a
        # silent alternative origin for the whole route.
        context = _route_progress_context(
            graph,
            route,
            total_length_m=40.0,
            lap_events=[{
                "checkpoint": 1,
                "type": "lap_counter",
                "distance_m": 10.0,
                "counts_for_lap": True,
            }],
            analysis=analysis,
        )
        self.assertEqual(context["mode"], "linear")
        self.assertIsNone(context["origin_distance_m"])
        self.assertIn("expected starting lap-counter", context["warning"])

    def test_lap_counter_start_mode_uses_lap_relative_progress(self):
        graph = _graph(
            [(0, 1), (1, 2), (2, 0)],
            lap_indices=[0],
            starts=[[5.0, 0.0, 0.0]],
        )
        config = PipelineConfig(
            units_per_meter=1.0,
            add_reverse_edges=False,
            start_mode="lap_counter",
        )
        analyze_race(graph, config, _record(2))
        routes = enumerate_race_routes(graph, config, _record(2))
        _, assembly = _assemble(graph, routes, config)
        route = assembly.routes[0]
        self.assertEqual(route["progress_mode"], "lap_relative")
        self.assertEqual(route["start_t"], 0.0)
        self.assertEqual(len(route["nodes"]), 4)  # two continuous nodes per lap
        for entry in route["nodes"]:
            expected = (
                (entry["mid_distance_m"] - route["lap_progress_origin_distance_m"])
                % route["lap_cycle_length_m"]
            ) / route["lap_cycle_length_m"]
            self.assertAlmostEqual(entry["progress"], expected)
        self.assertEqual(
            [round(entry["progress"], 6) for entry in route["nodes"][:2]],
            [round(entry["progress"], 6) for entry in route["nodes"][2:]],
        )

    def test_offset_start_uses_lap_length_not_complete_race_length(self):
        graph = _graph([(0, 1), (1, 2), (2, 0)], lap_indices=[0], starts=[[5.0, 0.0, 0.0]])
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=False)
        record = _record(2)
        analyze_race(graph, config, record)
        routes = enumerate_race_routes(graph, config, record)
        _, assembly = _assemble(graph, routes, config)
        route = assembly.routes[0]

        self.assertEqual(route["progress_mode"], "lap_relative")
        self.assertAlmostEqual(route["total_length_m"], 75.0)
        self.assertAlmostEqual(route["lap_cycle_length_m"], 40.0)
        self.assertAlmostEqual(route["lap_progress_origin_distance_m"], 35.0)
        # The offset approach and the following lap can share a continuous
        # physical segment.  Occurrence lengths, not whole-node lengths, drive
        # the lap-relative progress calculation.
        self.assertEqual(sum(entry["length_m"] for entry in route["nodes"]), 75.0)
        for entry in route["nodes"]:
            expected = (
                (entry["mid_distance_m"] - route["lap_progress_origin_distance_m"])
                % route["lap_cycle_length_m"]
            ) / route["lap_cycle_length_m"]
            self.assertAlmostEqual(entry["progress"], expected)

    def test_repeated_lap_edge_occurrences_are_preserved_on_reverse_edges(self):
        graph = _graph([(0, 1), (1, 2), (2, 0)], lap_indices=[0], starts=[[0.0, 0.0, 0.0]])
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=True)
        record = _record(2)
        analyze_race(graph, config, record)
        routes = enumerate_race_routes(graph, config, record)
        subdivision, assembly = _assemble(graph, routes, config)
        forward = [edge for edge in assembly.edges if not edge["is_reverse"]]
        self.assertTrue(any(len(edge["route_occurrences"]) > 1 for edge in forward))
        by_id = {edge["edge_id"]: edge for edge in assembly.edges}
        for edge in forward:
            if not edge["route_occurrences"]:
                continue
            reverse = next(candidate for candidate in assembly.edges if candidate["reverse_of"] == edge["edge_id"])
            self.assertEqual(len(reverse["route_occurrences"]), len(edge["route_occurrences"]))
            self.assertEqual(
                [item["delta_progress"] for item in reverse["route_occurrences"]],
                [-item["delta_progress"] for item in edge["route_occurrences"]],
            )

    def test_finish_marker_requires_an_event_at_route_end(self):
        graph = _graph([(0, 1), (1, 2)], lap_indices=[0], starts=[[0.0, 0.0, 0.0]])
        route = Route(
            route_id=0,
            edges=[graph.edges[(0, 1)], graph.edges[(1, 2)]],
            start_t=0.0,
            start_edge_key=(0, 1),
            is_cycle=False,
            start_checkpoint=0,
            finish_checkpoint=2,
        )
        events = checkpoint_events(graph, route, route_traversal_slices(route, graph))
        self.assertTrue(events[0]["is_route_start"])
        self.assertFalse(any(event["is_route_finish"] for event in events))
        total = sum(_slice_length(graph, slice_) for slice_ in route_traversal_slices(route, graph))
        intervals = progress_intervals(
            events, total_length_m=total, start_checkpoint=0, finish_checkpoint=2
        )
        self.assertEqual(intervals[-1]["end_event_type"], "route_finish")
        self.assertEqual(intervals[-1]["end_checkpoint"], 2)

    def test_offset_partial_lap_is_not_a_lap_cycle(self):
        graph = _graph([(0, 1), (1, 2), (2, 0)], lap_indices=[0], starts=[[5.0, 0.0, 0.0]])
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=False)
        record = _record(1)
        analyze_race(graph, config, record)
        routes = enumerate_race_routes(graph, config, record)
        self.assertEqual(len(routes), 1)
        self.assertFalse(routes[0].is_cycle)
        self.assertEqual(routes[0].lap_repetitions, 0)
        subdivision, assembly = _assemble(graph, routes, config)
        self.assertTrue(assembly.graph["is_cycle"])
        self.assertFalse(assembly.routes[0]["is_lap_cycle"])
        self.assertEqual(assembly.routes[0]["counted_lap_counter_crossings"], 1)

    def test_open_one_lap_graph_is_acyclic_and_open(self):
        graph = _graph([(0, 1), (1, 2)], lap_indices=[0, 2], starts=[[0.0, 0.0, 0.0]])
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=False)
        analysis = analyze_race(graph, config, _record(1))
        routes = enumerate_race_routes(graph, config, _record(1))
        self.assertTrue(analysis.non_looping)
        self.assertEqual(analysis.finish_lap, 2)
        self.assertEqual(len(routes), 1)
        self.assertFalse(routes[0].is_cycle)
        subdivision, assembly = _assemble(graph, routes, config)
        self.assertFalse(assembly.graph["is_cycle"])
        self.assertFalse(_cycle(subdivision.links))
        self.assertEqual(assembly.graph["race"]["required_lap_counter_crossings"], 1)
        self.assertEqual(assembly.routes[0]["counted_lap_counter_crossings"], 1)
        route = assembly.routes[0]
        self.assertEqual(route["progress_mode"], "linear")
        # The whole 20 m open track is one final continuous segment.
        self.assertEqual(len(route["nodes"]), 1)
        self.assertEqual([entry["progress"] for entry in route["nodes"]], [0.5])
        for entry in route["nodes"]:
            self.assertAlmostEqual(
                entry["progress"], entry["mid_distance_m"] / route["total_length_m"]
            )

    def test_multi_interval_open_graph_uses_requested_lap_crossing(self):
        # CP0 and CP2/CP4 are lap counters.  The requested second subsequent
        # crossing is CP4; CP5->CP0 is the sole race/reset exception.
        graph = _graph(
            [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)],
            lap_indices=[0, 2, 4],
            key_indices={1: 1, 3: 2},
            closing=(5, 0),
            starts=[[0.0, 0.0, 0.0]],
        )
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=False)
        analysis = analyze_race(graph, config, _record(2))
        routes = enumerate_race_routes(graph, config, _record(2))
        self.assertTrue(analysis.non_looping)
        self.assertEqual(analysis.finish_lap, 4)
        self.assertEqual([edge.key for edge in analysis.excluded_edges], [(5, 0)])
        self.assertEqual(len(analysis.physical_edges), 5)
        self.assertEqual(len(routes), 1)
        events = checkpoint_events(graph, routes[0], route_traversal_slices(routes[0], graph))
        self.assertEqual(sum(event["counts_for_lap"] for event in events), 2)
        subdivision, assembly = _assemble(graph, routes, config)
        self.assertFalse(assembly.graph["is_cycle"])
        self.assertEqual(assembly.routes[0]["finish_checkpoint"], 4)
        self.assertEqual(len(assembly.routes[0]["progress_intervals"]), 4)
        self.assertEqual(subdivision.diagnostics["covered_kmp_edges"], 5)

    def test_ambiguous_cp0_transitions_are_retained(self):
        graph = _graph(
            [(0, 1), (1, 2), (2, 5), (5, 0), (0, 3), (3, 4), (4, 0)],
            lap_indices=[0, 2],
            starts=[[0.0, 0.0, 0.0]],
        )
        # Both cycles close to CP0, but only the cycle containing the second
        # lap counter is canonical.  Its incoming transition is not from the
        # last-lap group, so the group metadata cannot identify a unique reset.
        graph.edges[(5, 0)] = replace(
            graph.edges[(5, 0)], kind="transition", from_group=1, to_group=0
        )
        graph.edges[(4, 0)] = replace(
            graph.edges[(4, 0)], kind="transition", from_group=0, to_group=0
        )
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=False)
        analysis = analyze_race(graph, config, _record(1))
        self.assertFalse(analysis.non_looping)
        self.assertEqual(analysis.excluded_edges, [])
        self.assertEqual(len(analysis.physical_edges), len(graph.edges))
        self.assertTrue(any("retaining the physical loop" in warning for warning in analysis.warnings))

    def test_loop_with_approach_has_physical_cycle_but_open_race(self):
        graph = _graph(
            [(0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (4, 5), (5, 3)],
            lap_indices=[0],
            starts=[[35.0, 0.0, 0.0]],  # on alternate 4->5 approach
        )
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=False)
        analyze_race(graph, config, _record(2))
        routes = enumerate_race_routes(graph, config, _record(2))
        self.assertEqual(len(routes), 1)
        self.assertFalse(routes[0].is_cycle)
        self.assertGreater(routes[0].approach_edge_count, 0)
        subdivision, assembly = _assemble(graph, routes, config)
        self.assertTrue(assembly.graph["is_cycle"])
        self.assertTrue(_cycle(subdivision.links))
        self.assertFalse(assembly.routes[0]["is_closed"])
        self.assertEqual(assembly.routes[0]["counted_lap_counter_crossings"], 2)
        # The alternate physical branch is retained even though the selected
        # race traversal uses the primary lap after its approach.
        covered = {slice_.edge.key for segment in subdivision.segments for slice_ in segment.slices}
        self.assertIn((4, 5), covered)

    def test_split_routes_share_prefix_suffix_and_physical_nodes(self):
        graph = _graph(
            [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (1, 5), (5, 6), (6, 4)],
            lap_indices=[0],
            starts=[[0.0, 0.0, 0.0]],
        )
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=False)
        analyze_race(graph, config, _record(2))
        routes = enumerate_race_routes(graph, config, _record(2))
        self.assertEqual(len(routes), 2)
        self.assertEqual(routes[0].edges[0].key, (0, 1))
        self.assertEqual(routes[1].edges[0].key, (0, 1))
        self.assertEqual(routes[0].edges[-1].key, (4, 0))
        self.assertEqual(routes[1].edges[-1].key, (4, 0))
        subdivision, assembly = _assemble(graph, routes, config)
        shared = set(subdivision.route_segment_ids[0]) & set(subdivision.route_segment_ids[1])
        self.assertTrue(shared)
        signatures = [segment.signature for segment in subdivision.segments]
        self.assertEqual(len(signatures), len(set(signatures)))
        self.assertTrue(assembly.graph["is_cycle"])
        self.assertTrue(all(route.is_cycle for route in routes))
        self.assertTrue(all(record["progress_mode"] == "lap_relative" for record in assembly.routes))
        shared_node = next(iter(set(subdivision.route_segment_ids[0]) & set(subdivision.route_segment_ids[1])))
        shared = assembly.nodes[shared_node]
        self.assertEqual(set(shared["progress_by_route"]), {"0", "1"})
        for record in assembly.routes:
            self.assertGreater(record["lap_cycle_length_m"], 0.0)

    def test_wuhu_kmp_exception_and_open_finish(self):
        record = next(
            json.loads(line) for line in Path("inputs/out_26.jsonl").read_text().splitlines()
            if json.loads(line)["source"].endswith("Wuhu_Mountain.szs")
        )
        config = PipelineConfig()
        graph = load_checkpoint_graph(record, config)
        analysis = analyze_race(graph, config, record)
        routes = enumerate_race_routes(graph, config, record)
        self.assertTrue(analysis.non_looping)
        self.assertEqual(analysis.finish_lap, 61)
        self.assertEqual([edge.key for edge in analysis.excluded_edges], [(66, 0)])
        self.assertEqual(len(analysis.physical_edges), 67)
        self.assertTrue(all(not route.is_cycle for route in routes))
        subdivision, assembly = _assemble(graph, routes, config)
        self.assertFalse(_cycle(subdivision.links))
        self.assertFalse(assembly.graph["is_cycle"])
        self.assertEqual(subdivision.diagnostics["covered_kmp_edges"], 67)
        route_record = assembly.routes[0]
        self.assertEqual(route_record["lap_start_distance_m"], 0.0)
        self.assertGreater(route_record["lap_finish_distance_m"], 0.0)
        self.assertEqual(
            route_record["first_counted_lap_distance_m"],
            route_record["lap_finish_distance_m"],
        )

    def test_rabbit_hole_approach_does_not_make_physical_graph_open(self):
        record = next(
            json.loads(line) for line in Path("inputs/out_26.jsonl").read_text().splitlines()
            if json.loads(line)["source"].endswith("The_Rabbit_Hole.szs")
        )
        config = PipelineConfig()
        graph = load_checkpoint_graph(record, config)
        analyze_race(graph, config, record)
        routes = enumerate_race_routes(graph, config, record)
        self.assertEqual(len(routes), 1)
        self.assertFalse(routes[0].is_cycle)
        self.assertGreater(routes[0].approach_edge_count, 0)
        subdivision, assembly = _assemble(graph, routes, config)
        self.assertTrue(_cycle(subdivision.links))
        self.assertEqual(subdivision.diagnostics["covered_kmp_edges"], 108)
        self.assertIn((98, 99), graph.race.physical_edges)
        events = checkpoint_events(
            graph, routes[0], route_traversal_slices(routes[0], graph)
        )
        total = sum(
            _slice_length(graph, slice_)
            for slice_ in route_traversal_slices(routes[0], graph)
        )
        intervals = progress_intervals(
            events,
            total_length_m=total,
            start_checkpoint=routes[0].start_checkpoint,
            finish_checkpoint=routes[0].finish_checkpoint,
        )
        self.assertEqual(intervals[0]["start_distance_m"], 0.0)
        self.assertAlmostEqual(intervals[-1]["end_distance_m"], total)
        self.assertAlmostEqual(sum(interval["length_m"] for interval in intervals), total)

        route = assembly.routes[0]
        self.assertEqual(route["progress_mode"], "approach_then_lap")
        self.assertEqual(route["prefix_kind"], "separate_approach")
        self.assertGreater(route["approach_progress_length_m"], 0.0)
        self.assertEqual(route["nodes"][0]["progress_kind"], "approach")
        self.assertAlmostEqual(
            route["nodes"][0]["progress"],
            route["nodes"][0]["mid_distance_m"] / route["approach_progress_length_m"],
        )
        by_node = defaultdict(list)
        for entry in route["nodes"]:
            by_node[entry["node_id"]].append(entry)
        shared = next(
            entries for entries in by_node.values()
            if {entry["progress_kind"] for entry in entries} == {"approach", "lap"}
        )
        node_id = shared[0]["node_id"]
        lap_entry = next(entry for entry in shared if entry["progress_kind"] == "lap")
        self.assertAlmostEqual(
            assembly.nodes[node_id]["features"]["progress"], lap_entry["progress"]
        )
        transition = next(
            edge for edge in route["edges"]
            if route["nodes"][edge["source_occurrence"]]["progress_kind"]
            != route["nodes"][edge["target_occurrence"]]["progress_kind"]
        )
        source = route["nodes"][transition["source_occurrence"]]
        target = route["nodes"][transition["target_occurrence"]]
        self.assertEqual(source["progress_kind"], "approach")
        self.assertEqual(target["progress_kind"], "lap")
        # The two scales meet at CP0: remaining approach phase plus the first
        # lap phase, rather than a wrapped subtraction of unrelated values.
        self.assertAlmostEqual(
            transition["delta_progress"],
            (1.0 - source["progress"]) + target["progress"],
        )


if __name__ == "__main__":
    unittest.main()
