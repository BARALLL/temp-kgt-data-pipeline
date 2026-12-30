"""Tests for canonical frames and graph assembly (no model pretraining)."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from track_pipeline.canonical import (
    canonical_frame_for_segment,
    select_primary_checkpoint,
    transform_point,
)
from track_pipeline.config import PipelineConfig
from track_pipeline.feature_registry import FEATURE_NAMES
from track_pipeline.graph import assemble_graph
from track_pipeline.graph_features import _quad_width
from track_pipeline.route_analysis import _route_lap_cycle
from track_pipeline.graph_writer import write_graph_outputs
from track_pipeline.geometry import cut_line, edge_length_m
from track_pipeline.models import (
    Checkpoint,
    CheckpointEdge,
    CheckpointGraph,
    PointCloud,
    Route,
    Segment,
    Slice,
)


def _cycle_graph() -> CheckpointGraph:
    checkpoints = {
        0: Checkpoint(0, np.array([0.0, -5.0]), np.array([0.0, 5.0]), 2, 1, 0, "lap_counter", 0),
        1: Checkpoint(1, np.array([10.0, -5.0]), np.array([10.0, 5.0]), 0, 2, 0, "regular", 0xFF),
        2: Checkpoint(2, np.array([20.0, -5.0]), np.array([20.0, 5.0]), 1, 0, 0, "regular", 0xFF),
    }
    edges = {
        (0, 1): CheckpointEdge(0, 1, "within", 0, 0),
        (1, 2): CheckpointEdge(1, 2, "within", 0, 0),
        (2, 0): CheckpointEdge(2, 0, "within", 0, 0),
    }
    outgoing = {0: [edges[(0, 1)]], 1: [edges[(1, 2)]], 2: [edges[(2, 0)]]}
    incoming = {0: [edges[(2, 0)]], 1: [edges[(0, 1)]], 2: [edges[(1, 2)]]}
    return CheckpointGraph(checkpoints, {}, edges, outgoing, incoming)


def _cloud(position) -> PointCloud:
    return PointCloud(
        positions=np.asarray([position], dtype=np.float64),
        collision_types=np.zeros(1, dtype=np.uint8),
        source_triangles=np.zeros(1, dtype=np.int32),
        area_m2=10.0,
        expected_points=1,
        candidate_points=1,
        fps_applied=False,
    )


def _segments(graph: CheckpointGraph) -> list[Segment]:
    return [
        Segment(0, [Slice(graph.edges[(0, 1)], 0.0, 1.0)], 10.0, np.array([0.0, 0.0]), np.array([10.0, 0.0]), [0]),
        Segment(1, [Slice(graph.edges[(1, 2)], 0.0, 1.0)], 10.0, np.array([10.0, 0.0]), np.array([20.0, 0.0]), [0]),
        Segment(2, [Slice(graph.edges[(2, 0)], 0.0, 1.0)], 20.0, np.array([20.0, 0.0]), np.array([0.0, 0.0]), [0]),
    ]


class CanonicalFrameTests(unittest.TestCase):
    def test_requested_defaults(self) -> None:
        config = PipelineConfig()
        self.assertEqual(config.primary_checkpoint_mode, "nearest")
        self.assertEqual(config.canonical_origin_mode, "segment_centroid")
        self.assertEqual(config.target_length_m, 36.0)
        self.assertEqual(config.start_mode, "kmp")
        self.assertTrue(config.add_reverse_edges)
        self.assertEqual(
            FEATURE_NAMES,
            [
                "progress", "x", "y", "z", "segment_length", "quad_width",
                "item_box_count", "is_split", "is_merge",
            ],
        )

    def test_before_and_nearest_checkpoint_selection(self) -> None:
        graph = _cycle_graph()
        segment = Segment(
            0,
            [Slice(graph.edges[(0, 1)], 0.0, 1.0), Slice(graph.edges[(1, 2)], 0.0, 0.2)],
            12.0,
            np.array([0.0, 0.0]),
            np.array([12.0, 0.0]),
        )
        self.assertEqual(select_primary_checkpoint(graph, segment, "before")[0], 0)
        self.assertEqual(select_primary_checkpoint(graph, segment, "nearest")[0], 1)

    def test_checkpoint_frame_formula_and_centroid_option(self) -> None:
        graph = _cycle_graph()
        segment = _segments(graph)[0]
        cloud = _cloud([5.0, 2.0, 3.0])
        frame = canonical_frame_for_segment(
            segment, cloud, graph, PipelineConfig(canonical_origin_mode="checkpoint")
        )
        self.assertEqual(frame.checkpoint_index, 0)
        np.testing.assert_allclose(frame.origin, [0.0, 0.0, 0.0])
        np.testing.assert_allclose(frame.lateral, [0.0, 0.0, 1.0])
        np.testing.assert_allclose(frame.forward, [1.0, 0.0, 0.0])
        np.testing.assert_allclose(frame.basis, np.eye(3))
        np.testing.assert_allclose(transform_point(cloud.positions[0], frame), [5.0, 2.0, 3.0])

        centroid_frame = canonical_frame_for_segment(
            segment, cloud, graph, PipelineConfig(canonical_origin_mode="segment_centroid")
        )
        np.testing.assert_allclose(centroid_frame.origin, cloud.positions[0])
        np.testing.assert_allclose(transform_point(cloud.positions[0], centroid_frame), [0.0, 0.0, 0.0])

    def test_rotation_of_track_preserves_local_coordinates(self) -> None:
        graph = _cycle_graph()
        segment = _segments(graph)[0]
        cloud = _cloud([5.0, 2.0, 3.0])
        config = PipelineConfig()
        original = canonical_frame_for_segment(segment, cloud, graph, config)
        original_local = transform_point(cloud.positions[0], original)

        rotated_graph = copy.deepcopy(graph)
        rotated_segment = copy.deepcopy(segment)
        rotated_cloud = copy.deepcopy(cloud)
        angle = 0.73
        cosine, sine = np.cos(angle), np.sin(angle)

        def rotate_xz(point):
            x, z = point
            return np.array([cosine * x + sine * z, -sine * x + cosine * z])

        for checkpoint in rotated_graph.checkpoints.values():
            checkpoint.left = rotate_xz(checkpoint.left)
            checkpoint.right = rotate_xz(checkpoint.right)
        rotated_segment.start_mid = rotate_xz(rotated_segment.start_mid)
        rotated_segment.end_mid = rotate_xz(rotated_segment.end_mid)
        x, y, z = rotated_cloud.positions[0]
        rotated_cloud.positions[0] = [cosine * x + sine * z, y, -sine * x + cosine * z]

        rotated = canonical_frame_for_segment(rotated_segment, rotated_cloud, rotated_graph, config)
        rotated_local = transform_point(rotated_cloud.positions[0], rotated)
        np.testing.assert_allclose(rotated_local, original_local, atol=1e-8)
        np.testing.assert_allclose(rotated.basis.T @ rotated.basis, np.eye(3), atol=1e-8)


class GraphAssemblyTests(unittest.TestCase):
    def test_partial_edge_lap_is_a_cycle(self) -> None:
        graph = _cycle_graph()
        edge = graph.edges[(0, 1)]
        segment = Segment(
            0,
            [Slice(edge, 0.6, 1.0), Slice(graph.edges[(1, 2)], 0.0, 1.0), Slice(graph.edges[(2, 0)], 0.0, 1.0), Slice(edge, 0.0, 0.6)],
            20.0,
            np.array([6.0, 0.0]),
            np.array([6.0, 0.0]),
        )
        route = Route(0, [edge, graph.edges[(1, 2)], graph.edges[(2, 0)]], 0.6, (0, 1))
        assembly = assemble_graph(
            track_name="PartialLap",
            graph=graph,
            segments=[segment],
            point_clouds=[_cloud([5.0, 2.0, 3.0])],
            routes=[route],
            route_segment_ids=[[0]],
            provisional_links=[],
            kmp_record={},
            config=PipelineConfig(),
        )
        self.assertTrue(assembly.graph["is_cycle"])
        self.assertEqual(assembly.graph["route_cycles"], {"0": True})
        self.assertEqual(assembly.graph["cycle_edge_count"], 1)
        self.assertTrue(assembly.edges[0]["is_cycle"])

    def test_open_route_is_not_a_cycle(self) -> None:
        graph = _cycle_graph()
        segments = _segments(graph)
        route = Route(0, [graph.edges[(0, 1)], graph.edges[(1, 2)]], 0.5, (0, 1))
        assembly = assemble_graph(
            track_name="Open",
            graph=graph,
            segments=segments,
            point_clouds=[_cloud([5.0, 2.0, 3.0]), _cloud([15.0, 2.0, 3.0]), _cloud([10.0, 2.0, 3.0])],
            routes=[route],
            route_segment_ids=[[0, 1]],
            provisional_links=[],
            kmp_record={},
            config=PipelineConfig(add_reverse_edges=False),
        )
        self.assertFalse(assembly.graph["is_cycle"])
        self.assertEqual(assembly.graph["cycle_edge_count"], 0)
        self.assertEqual(len(assembly.edges), 1)
        self.assertIsNone(assembly.nodes[0]["previous_node"])
        self.assertEqual(assembly.nodes[1]["previous_node"], 0)

    def test_lap_cycle_uses_lap_boundaries_not_kmp_start_or_graph_shape(self) -> None:
        graph = _cycle_graph()
        segments = _segments(graph)
        closed = Route(0, [graph.edges[(0, 1)], graph.edges[(1, 2)], graph.edges[(2, 0)]], 0.6, (0, 1))
        info = _route_lap_cycle(graph, closed, True, segments)
        self.assertTrue(info["is_cycle"])
        self.assertTrue(info["lap_wraps_route_start"])

        # An open traversal with two distinct lap lines contains a closed lap
        # subpath even though its overall start and finish are different.
        open_with_lap = Route(
            1,
            [graph.edges[(0, 1)], graph.edges[(1, 2)], graph.edges[(2, 0)], graph.edges[(0, 1)]],
            0.0, (0, 1), is_cycle=False,
        )
        info = _route_lap_cycle(graph, open_with_lap, False, [segments[0], segments[1], segments[2], segments[0]])
        self.assertTrue(info["is_cycle"])
        self.assertFalse(info["lap_wraps_route_start"])

        # A graph cycle without the explicit lap marker is not a track lap.
        for checkpoint in graph.checkpoints.values():
            checkpoint.type = "regular"
        info = _route_lap_cycle(graph, closed, True, segments)
        self.assertFalse(info["is_cycle"])

    def test_mixed_open_and_closed_laps_are_not_global_cycle(self) -> None:
        graph = _cycle_graph()
        segments = _segments(graph)
        clouds = [_cloud([5.0, 2.0, 3.0]), _cloud([15.0, 2.0, 3.0]), _cloud([10.0, 2.0, 3.0])]
        routes = [
            Route(0, [graph.edges[(0, 1)], graph.edges[(1, 2)], graph.edges[(2, 0)]], 0.0, (0, 1)),
            Route(1, [graph.edges[(0, 1)], graph.edges[(1, 2)]], 0.0, (0, 1), is_cycle=False),
        ]
        assembly = assemble_graph(
            track_name="Mixed", graph=graph, segments=segments, point_clouds=clouds,
            routes=routes, route_segment_ids=[[0, 1, 2], [0, 1]], provisional_links=[],
            kmp_record={}, config=PipelineConfig(),
        )
        self.assertFalse(assembly.graph["is_cycle"])
        self.assertFalse(assembly.graph["all_routes_cycle"])
        self.assertEqual(assembly.graph["route_lap_cycles"], {"0": True, "1": False})
        self.assertTrue(assembly.graph["has_open_lap_routes"])

    def test_quad_width_integrates_interpolated_cut_line_norm(self) -> None:
        graph = _cycle_graph()
        graph.checkpoints[1].left = np.array([10.0, -5.0])
        graph.checkpoints[1].right = np.array([12.0, 5.0])
        edge = graph.edges[(0, 1)]
        segment = Segment(0, [Slice(edge, 0.0, 1.0)], edge_length_m(graph, edge), np.array([0.0, 0.0]), np.array([11.0, 0.0]))
        actual = _quad_width(graph, segment)
        parameters = np.linspace(0.0, 1.0, 20001)
        widths = []
        for parameter in parameters:
            left, right = cut_line(graph, edge, parameter)
            widths.append(np.linalg.norm(right - left))
        expected = np.trapezoid(widths, parameters)
        self.assertAlmostEqual(actual, expected, places=7)
        endpoint_average = (4.0 + np.linalg.norm(np.array([2.0, 10.0]))) / 2.0
        self.assertNotAlmostEqual(actual, endpoint_average, places=3)

    def test_empty_graph_has_explicit_empty_outputs(self) -> None:
        empty = CheckpointGraph({}, {}, {}, {}, {})
        assembly = assemble_graph(
            track_name="Empty", graph=empty, segments=[], point_clouds=[], routes=[],
            route_segment_ids=[], provisional_links=[], kmp_record={}, config=PipelineConfig(),
        )
        self.assertFalse(assembly.graph["is_cycle"])
        self.assertIsNone(assembly.start_frame)
        with tempfile.TemporaryDirectory() as directory:
            write_graph_outputs(directory, assembly)
            with np.load(Path(directory) / "graph.npz") as arrays:
                self.assertEqual(arrays["node_ids"].size, 0)
                self.assertEqual(arrays["edge_ids"].size, 0)
            document = json.loads((Path(directory) / "graph.json").read_text())
            self.assertIsNone(document["start_finish_frame"])

    def test_nodes_edges_item_boxes_and_deferred_embedding(self) -> None:
        graph = _cycle_graph()
        segments = _segments(graph)
        clouds = [_cloud([5.0, 2.0, 3.0]), _cloud([15.0, 2.0, 3.0]), _cloud([10.0, 2.0, 3.0])]
        route = Route(0, [graph.edges[(0, 1)], graph.edges[(1, 2)], graph.edges[(2, 0)]], 0.0, (0, 1))
        links = [
            {"source": 0, "target": 1, "routes": [0]},
            {"source": 1, "target": 2, "routes": [0]},
            {"source": 2, "target": 0, "routes": [0]},
        ]
        record = {
            "item_boxes": [
                {"position": [5.0, 2.0, 3.0]},
                {"position": [15.0, 2.0, 3.0]},
                {"position": [100.0, 2.0, 100.0]},
            ]
        }
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=True)
        assembly = assemble_graph(
            track_name="Synthetic",
            graph=graph,
            segments=segments,
            point_clouds=clouds,
            routes=[route],
            route_segment_ids=[[0, 1, 2]],
            provisional_links=links,
            kmp_record=record,
            config=config,
        )
        self.assertEqual(len(assembly.nodes), 3)
        self.assertEqual(assembly.graph["feature_names"], FEATURE_NAMES)
        self.assertNotIn("prev_x", FEATURE_NAMES)
        self.assertNotIn("prev_y", FEATURE_NAMES)
        self.assertNotIn("prev_z", FEATURE_NAMES)
        for node in assembly.nodes:
            self.assertEqual(
                node["feature_vector"],
                [node["features"][name] for name in FEATURE_NAMES],
            )
            self.assertFalse({"prev_x", "prev_y", "prev_z"} & set(node["features"]))
        self.assertEqual(len(assembly.edges), 6)  # three directed edges + three reverse edges
        self.assertTrue(assembly.graph["is_cycle"])
        self.assertEqual(assembly.graph["geometry_embedding"]["status"], "deferred_l1g_pretraining")
        self.assertTrue(all(node["g_i"] is None for node in assembly.nodes))
        self.assertEqual([node["features"]["item_box_count"] for node in assembly.nodes], [1, 1, 0])
        self.assertEqual(assembly.graph["item_boxes"]["unassigned"], 1)
        self.assertEqual(assembly.nodes[0]["previous_node"], 2)
        self.assertAlmostEqual(assembly.nodes[0]["features"]["progress"], 0.125)

        forward = next(edge for edge in assembly.edges if edge["source"] == 0 and edge["target"] == 1 and not edge["is_reverse"])
        reverse = next(edge for edge in assembly.edges if edge["source"] == 1 and edge["target"] == 0 and edge["is_reverse"])
        self.assertAlmostEqual(reverse["delta_progress"], -forward["delta_progress"])
        self.assertTrue(reverse["is_cycle"] is False)

        with tempfile.TemporaryDirectory() as directory:
            write_graph_outputs(directory, assembly)
            root = Path(directory)
            self.assertTrue((root / "graph.json").exists())
            self.assertTrue((root / "graph.npz").exists())
            nodes = [json.loads(line) for line in (root / "graph_nodes.jsonl").read_text().splitlines()]
            self.assertEqual(len(nodes), 3)
            with np.load(root / "graph.npz") as arrays:
                self.assertEqual(arrays["node_centroid_start"].shape, (3, 3))
                self.assertNotIn("node_centroid_previous", arrays.files)
                self.assertEqual(arrays["edge_delta"].shape, (6, 3))
                self.assertEqual(arrays["node_item_box_count"].dtype, np.dtype("int32"))
                self.assertEqual(arrays["edge_is_reverse"].dtype, np.dtype("bool"))


if __name__ == "__main__":
    unittest.main()
