"""Regression tests for continuous, physical-track-once subdivision."""

from __future__ import annotations

import unittest
from collections import defaultdict

import numpy as np

from track_pipeline.config import PipelineConfig
from track_pipeline.geometry import point_on_midline, slice_length_m
from track_pipeline.models import Checkpoint, CheckpointEdge, CheckpointGraph
from track_pipeline.physical_subdivision import PhysicalSubdivider
from track_pipeline.race import analyze_race, enumerate_race_routes
from track_pipeline.route_enumeration import (
    route_segment_occurrences,
    route_traversal_slices,
)


def _graph(edge_keys, *, lap_indices, starts=None, closing=None):
    count = max(max(edge) for edge in edge_keys) + 1
    checkpoints = {}
    for index in range(count):
        kind = "lap_counter" if index in lap_indices else "regular"
        checkpoints[index] = Checkpoint(
            index=index,
            left=np.array([float(index * 10), -2.0]),
            right=np.array([float(index * 10), 2.0]),
            prev=None if index == 0 else index - 1,
            next=None,
            group=0 if index < count - 1 else 1,
            type=kind,
            type_raw=0 if kind == "lap_counter" else 255,
        )
    edges = {
        key: CheckpointEdge(
            *key,
            "transition" if key == closing else "within",
            0,
            1 if key == closing else 0,
        )
        for key in edge_keys
    }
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


def _record(laps=1):
    return {"stage_info": {"lap_count": laps}, "start_points": []}


def _routes(graph, config, laps=1):
    record = _record(laps)
    analyze_race(graph, config, record)
    return enumerate_race_routes(graph, config, record)


class ContinuousPhysicalSubdivisionTests(unittest.TestCase):
    def test_open_track_packs_across_ordinary_checkpoints(self):
        graph = _graph([(0, 1), (1, 2), (2, 3)], lap_indices=[0, 3])
        config = PipelineConfig(
            units_per_meter=1.0,
            target_length_m=12.0,
            add_reverse_edges=False,
        )
        routes = _routes(graph, config)
        result = PhysicalSubdivider(config).subdivide(graph, routes)

        self.assertEqual([round(segment.length_m, 6) for segment in result.segments], [12.0, 12.0, 6.0])
        self.assertEqual(
            [slice_.edge.key for slice_ in result.segments[0].slices],
            [(0, 1), (1, 2)],
        )
        self.assertEqual(
            [slice_.edge.key for slice_ in result.segments[1].slices],
            [(1, 2), (2, 3)],
        )
        # No ordinary checkpoint starts a new target-length accumulation.
        self.assertGreater(result.segments[1].start_slice.t_start, 0.0)
        self.assertGreater(result.segments[2].start_slice.t_start, 0.0)
        ids, occurrences, warnings = route_segment_occurrences(graph, routes[0], result.segments)
        self.assertEqual(ids, [0, 1, 2])
        self.assertEqual(warnings, [])
        self.assertAlmostEqual(sum(item["length_m"] for item in occurrences), 30.0)

    def test_loop_laps_reuse_the_same_physical_graph(self):
        graph = _graph(
            [(0, 1), (1, 2), (2, 0)],
            lap_indices=[0],
            starts=[[0.0, 0.0, 0.0]],
        )
        config = PipelineConfig(
            units_per_meter=1.0,
            target_length_m=12.0,
            add_reverse_edges=False,
        )
        one_lap_routes = _routes(graph, config, laps=1)
        one = PhysicalSubdivider(config).subdivide(graph, one_lap_routes)
        three_lap_routes = _routes(graph, config, laps=3)
        three = PhysicalSubdivider(config).subdivide(graph, three_lap_routes)

        self.assertEqual(
            [segment.signature for segment in one.segments],
            [segment.signature for segment in three.segments],
        )
        self.assertEqual(one.links, three.links)
        self.assertEqual([round(segment.length_m, 6) for segment in one.segments], [12.0, 12.0, 12.0, 4.0])
        self.assertEqual(len(three.route_segment_ids[0]), 3 * len(one.route_segment_ids[0]))
        self.assertEqual(set(three.route_segment_ids[0]), set(one.route_segment_ids[0]))
        signatures = [
            (slice_.edge.key, round(slice_.t_start, 8), round(slice_.t_end, 8))
            for segment in three.segments for slice_ in segment.slices
        ]
        self.assertEqual(len(signatures), len(set(signatures)))
        _, occurrences, warnings = route_segment_occurrences(graph, three_lap_routes[0], three.segments)
        self.assertEqual(warnings, [])
        self.assertAlmostEqual(sum(item["length_m"] for item in occurrences), 120.0)

    def test_offset_origin_and_partial_occurrences(self):
        graph = _graph(
            [(0, 1), (1, 2), (2, 0)],
            lap_indices=[0],
            starts=[[5.0, 0.0, 0.0]],
        )
        config = PipelineConfig(
            units_per_meter=1.0,
            target_length_m=12.0,
            add_reverse_edges=False,
        )
        routes = _routes(graph, config, laps=2)
        result = PhysicalSubdivider(config).subdivide(graph, routes)
        first = result.segments[0]
        self.assertEqual(first.start_slice.edge.key, (0, 1))
        self.assertAlmostEqual(first.start_slice.t_start, 0.5)
        np.testing.assert_allclose(
            first.start_mid,
            point_on_midline(graph, graph.edges[(0, 1)], 0.5),
        )

        ids, occurrences, warnings = route_segment_occurrences(graph, routes[0], result.segments)
        self.assertEqual(warnings, [])
        expected = sum(
            slice_length_m(graph, slice_)
            for slice_ in route_traversal_slices(routes[0], graph)
        )
        self.assertAlmostEqual(sum(item["length_m"] for item in occurrences), expected)
        self.assertTrue(any(item["length_m"] < result.segments[item["segment_id"]].length_m for item in occurrences))
        self.assertGreater(len(ids), len(set(ids)))

        cp0_config = PipelineConfig(
            units_per_meter=1.0,
            target_length_m=12.0,
            add_reverse_edges=False,
            start_mode="lap_counter",
        )
        cp0_routes = _routes(graph, cp0_config, laps=2)
        cp0_result = PhysicalSubdivider(cp0_config).subdivide(graph, cp0_routes)
        self.assertEqual(cp0_result.segments[0].start_slice.edge.key, (0, 1))
        self.assertEqual(cp0_result.segments[0].start_slice.t_start, 0.0)

    def test_single_segment_loop_has_explicit_closure(self):
        graph = _graph(
            [(0, 1), (1, 2), (2, 0)],
            lap_indices=[0],
            starts=[[0.0, 0.0, 0.0]],
        )
        config = PipelineConfig(
            units_per_meter=1.0,
            target_length_m=100.0,
            add_reverse_edges=False,
        )
        routes = _routes(graph, config, laps=1)
        result = PhysicalSubdivider(config).subdivide(graph, routes)
        self.assertEqual(len(result.segments), 1)
        self.assertEqual(result.route_segment_ids, [[0]])
        self.assertTrue(any(link["source"] == link["target"] == 0 for link in result.links))

    def test_route_local_links_do_not_change_physical_topology(self):
        graph = _graph(
            [(0, 1), (1, 2), (2, 0)],
            lap_indices=[0],
            starts=[[5.0, 0.0, 0.0]],
        )
        config = PipelineConfig(
            units_per_meter=1.0,
            target_length_m=12.0,
            add_reverse_edges=False,
        )
        one_routes = _routes(graph, config, laps=1)
        one = PhysicalSubdivider(config).subdivide(graph, one_routes)
        two_routes = _routes(graph, config, laps=2)
        two = PhysicalSubdivider(config).subdivide(graph, two_routes)

        physical_pairs = lambda result: {
            (link["source"], link["target"])
            for link in result.links if not link.get("route_only", False)
        }
        self.assertEqual(physical_pairs(one), physical_pairs(two))
        self.assertEqual(
            [segment.signature for segment in one.segments],
            [segment.signature for segment in two.segments],
        )
        self.assertTrue(any(link.get("route_only") for link in two.links))

    def test_excluded_race_reset_link_has_no_geometry(self):
        graph = _graph(
            [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)],
            lap_indices=[0, 2, 4],
            closing=(5, 0),
            starts=[[0.0, 0.0, 0.0]],
        )
        config = PipelineConfig(
            units_per_meter=1.0,
            target_length_m=36.0,
            add_reverse_edges=False,
        )
        routes = _routes(graph, config, laps=2)
        result = PhysicalSubdivider(config).subdivide(graph, routes)
        covered = {
            slice_.edge.key for segment in result.segments for slice_ in segment.slices
        }
        self.assertNotIn((5, 0), covered)
        self.assertEqual(covered, set(graph.race.physical_edges))
        self.assertEqual(result.diagnostics["covered_kmp_edges"], 5)
        self.assertEqual(result.diagnostics["excluded_kmp_edges"], [[5, 0]])


if __name__ == "__main__":
    unittest.main()
