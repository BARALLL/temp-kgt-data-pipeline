"""Regression tests for KMP starts offset from the lap-counter loop."""
from __future__ import annotations

import unittest
from collections import defaultdict

import numpy as np

from track_pipeline.checkpoints import enumerate_routes
from track_pipeline.config import PipelineConfig
from track_pipeline.models import Checkpoint, CheckpointEdge, CheckpointGraph


def _checkpoint(index: int, x: float, z: float, *, lap: bool = False) -> Checkpoint:
    center = np.array([x, z], dtype=np.float64)
    return Checkpoint(
        index=index,
        left=center + np.array([-1.0, 0.0]),
        right=center + np.array([1.0, 0.0]),
        prev=None,
        next=None,
        group=0,
        type="lap_counter" if lap else "regular",
        type_raw=0 if lap else 255,
    )


def _branch_graph() -> CheckpointGraph:
    # Main CP0 loop: 0 -> 1 -> 2 -> 3 -> 0.
    # Alternate branch: 2 -> 4 -> 5 -> 3 -> 0. The KMP start is on 4 -> 5,
    # which is not part of the main CP0 loop.
    checkpoints = {
        0: _checkpoint(0, 40, 0, lap=True),
        1: _checkpoint(1, 20, 20),
        2: _checkpoint(2, 20, 10),
        3: _checkpoint(3, 30, 0),
        4: _checkpoint(4, 0, 0),
        5: _checkpoint(5, 10, 0),
    }
    keys = [(0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (4, 5), (5, 3)]
    edges = {key: CheckpointEdge(*key, "within", 0, 0) for key in keys}
    outgoing = defaultdict(list)
    incoming = defaultdict(list)
    for checkpoint in checkpoints:
        outgoing[checkpoint] = []
        incoming[checkpoint] = []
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
        start_points=[],
    )


class OffsetStartTests(unittest.TestCase):
    def test_offset_start_uses_open_approach_and_cp0_lap_loop(self):
        graph = _branch_graph()
        graph.start_points = [{"position": [5.0, 0.0, 0.0]}]
        result = enumerate_routes(graph, PipelineConfig(start_mode="kmp"))

        self.assertEqual(len(result.routes), 2)
        lap, approach = result.routes
        self.assertEqual(lap.role, "lap")
        self.assertTrue(lap.is_cycle)
        self.assertEqual(lap.start_edge_key, (0, 1))
        self.assertEqual(
            [edge.key for edge in lap.edges],
            [(0, 1), (1, 2), (2, 3), (3, 0)],
        )
        self.assertEqual(approach.role, "start_approach")
        self.assertFalse(approach.is_cycle)
        self.assertEqual(approach.start_edge_key, (4, 5))
        self.assertEqual(
            [edge.key for edge in approach.edges],
            [(4, 5), (5, 3), (3, 0)],
        )
        self.assertTrue(any("offset from the primary lap loop" in warning for warning in result.warnings))

    def test_start_on_primary_lap_loop_keeps_closed_lap_routes(self):
        graph = _branch_graph()
        # Midpoint of 0 -> 1; this start belongs to the primary CP0 loop.
        graph.start_points = [{"position": [30.0, 0.0, 10.0]}]
        result = enumerate_routes(graph, PipelineConfig(start_mode="kmp"))

        self.assertEqual(len(result.routes), 2)
        self.assertTrue(all(route.role == "lap" for route in result.routes))
        self.assertTrue(all(route.is_cycle for route in result.routes))
        self.assertTrue(all(route.start_edge_key == (0, 1) for route in result.routes))
        self.assertFalse(any(route.role == "start_approach" for route in result.routes))


if __name__ == "__main__":
    unittest.main()
