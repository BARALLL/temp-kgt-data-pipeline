"""Regression tests for the modular KCL/KMP point-cloud pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import track_pipeline.qa as qa_module

from track_pipeline.clipping import SliceClipper, clip_triangle_to_prism
from track_pipeline.config import PipelineConfig
from track_pipeline.geometry import (
    polygon_cells_2d,
    signed_area_2d,
    triangle_areas_3d,
)
from track_pipeline.kcl import load_kcl_npz
from track_pipeline.models import (
    Checkpoint,
    CheckpointEdge,
    CheckpointGraph,
    ClippedTriangle,
    PointCloud,
    Route,
    Segment,
    Slice,
    TriangleMesh,
)
from track_pipeline.canonical import canonical_frame_for_segment
from track_pipeline.sampling import PointCloudSampler, SamplingContext, _allocate_counts
from track_pipeline.subdivision import Subdivider


def _graph() -> CheckpointGraph:
    checkpoints = {
        0: Checkpoint(0, np.array([0.0, -5.0]), np.array([0.0, 5.0]), None, 1, 0, "regular", 0xFF),
        1: Checkpoint(1, np.array([10.0, -5.0]), np.array([10.0, 5.0]), 0, 2, 0, "regular", 0xFF),
        2: Checkpoint(2, np.array([20.0, -5.0]), np.array([20.0, 5.0]), 1, None, 0, "regular", 0xFF),
    }
    edges = {
        (0, 1): CheckpointEdge(0, 1, "within", 0, 0),
        (1, 2): CheckpointEdge(1, 2, "within", 0, 0),
    }
    outgoing = {0: [edges[(0, 1)]], 1: [edges[(1, 2)]], 2: []}
    incoming = {0: [], 1: [edges[(0, 1)]], 2: [edges[(1, 2)]]}
    return CheckpointGraph(checkpoints, {}, edges, outgoing, incoming)


def _sampling_context(segment_id: int = 0) -> SamplingContext:
    graph = _graph()
    segment = Segment(
        segment_id,
        [Slice(graph.edges[(0, 1)], 0.0, 1.0)],
        10.0,
        np.array([0.0, 0.0]),
        np.array([10.0, 0.0]),
    )
    return SamplingContext(graph=graph, segment=segment)


class SubdivisionTests(unittest.TestCase):
    def test_cut_crosses_checkpoint_border(self) -> None:
        graph = _graph()
        route = Route(0, [graph.edges[(0, 1)], graph.edges[(1, 2)]], 0.0, (0, 1))
        subdivision = Subdivider(PipelineConfig(target_length_m=12.0)).subdivide(graph, [route])
        segments = subdivision.segments
        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[0].length_m, 12.0)
        self.assertAlmostEqual(segments[1].length_m, 8.0)
        self.assertEqual([s.edge.key for s in segments[0].slices], [(0, 1), (1, 2)])
        self.assertAlmostEqual(segments[0].slices[-1].t_end, 0.2)

    def test_split_forces_a_boundary(self) -> None:
        graph = _graph()
        branch = CheckpointEdge(1, 2, "transition", 0, 1)
        graph.edges[(1, 2)] = branch
        graph.outgoing[1] = [graph.edges[(1, 2)], CheckpointEdge(1, 0, "transition", 0, 2)]
        graph.incoming[2] = [branch]
        route = Route(0, [graph.edges[(0, 1)], branch], 0.0, (0, 1))
        config = PipelineConfig(target_length_m=12.0, force_cut_at_splits=True)
        subdivision = Subdivider(config).subdivide(graph, [route])
        segments = subdivision.segments
        self.assertEqual([round(s.length_m, 6) for s in segments], [10.0, 10.0])
        self.assertEqual(segments[0].slices[-1].edge.key, (0, 1))
        self.assertEqual(segments[1].slices[0].edge.key, (1, 2))


class ClippingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.prism = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])

    def test_horizontal_triangle_area(self) -> None:
        triangle = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
        polygons = clip_triangle_to_prism(triangle, self.prism)
        self.assertEqual(len(polygons), 1)
        area = 0.0
        for i in range(1, len(polygons[0]) - 1):
            area += triangle_areas_3d(np.array([[polygons[0][0], polygons[0][i], polygons[0][i + 1]]]))[0]
        self.assertAlmostEqual(area, 50.0, places=5)

    def test_vertical_triangle_is_clipped_in_3d(self) -> None:
        triangle = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 20.0]])
        polygons = clip_triangle_to_prism(triangle, self.prism)
        self.assertEqual(len(polygons), 1)
        clipped = np.asarray(polygons[0])
        self.assertTrue(np.all(clipped[:, 2] <= 10.0 + 1e-6))
        self.assertTrue(np.all(clipped[:, 0] >= -1e-6))
        self.assertTrue(np.all(clipped[:, 0] <= 10.0 + 1e-6))
        self.assertGreater(np.sum(np.linalg.norm(np.cross(clipped[1] - clipped[0], clipped[2] - clipped[0]))), 0.0)

    def test_structured_clipping_result_and_cache(self) -> None:
        graph = _graph()
        slice_ = Slice(graph.edges[(0, 1)], 0.0, 1.0)
        mesh = TriangleMesh(
            vertices=np.array([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]]),
            collision_types=np.array([12], dtype=np.uint8),
            source_indices=np.array([7], dtype=np.int32),
        )
        clipper = SliceClipper(mesh, graph, PipelineConfig(units_per_meter=1.0))
        result = clipper.get_result(slice_)
        self.assertTrue(result.cells)
        self.assertTrue(result.pieces)
        self.assertIsInstance(result.warnings, list)
        cached = clipper.get_result(slice_)
        self.assertIs(cached, result)
        self.assertEqual(clipper.stats["slices_clipped"], 1)
        self.assertEqual(clipper.stats["cache_hits"], 1)


class PolygonTests(unittest.TestCase):
    def test_concave_polygon_area_is_preserved(self) -> None:
        polygon = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [5.0, 5.0], [0.0, 10.0]])
        cells, _ = polygon_cells_2d(polygon)
        self.assertTrue(cells)
        self.assertAlmostEqual(sum(abs(signed_area_2d(cell)) for cell in cells), 75.0, places=5)

    def test_bow_tie_does_not_become_convex_hull(self) -> None:
        polygon = np.array([[0.0, 0.0], [10.0, 10.0], [0.0, 10.0], [10.0, 0.0]])
        cells, warnings = polygon_cells_2d(polygon)
        if cells:  # Shapely is optional; the fallback deliberately skips this case.
            self.assertLessEqual(sum(abs(signed_area_2d(cell)) for cell in cells), 50.0 + 1e-5)
            self.assertTrue(warnings)

    def test_near_degenerate_repair_uses_bounded_faces_not_signed_area(self) -> None:
        # This is the shape of a real near-degenerate checkpoint slice: one
        # large lobe and a small second lobe.  Bounded-face repair must not
        # silently become buffer(0), which drops the small lobe.
        polygon = np.array([
            [164.8184279820806, -213.73525275397645],
            [224.2237603149451, -239.5425411344024],
            [222.52029296875, -238.82759765625],
            [165.438203125, -212.27650390625],
        ])
        cells, warnings = polygon_cells_2d(polygon)
        a, b, c, d = polygon
        r, s = b - a, d - c
        denominator = float(r[0] * s[1] - r[1] * s[0])
        ca = c - a
        t = float(ca[0] * s[1] - ca[1] * s[0]) / denominator
        intersection = a + t * r
        expected_faces = [np.asarray([a, d, intersection]), np.asarray([b, c, intersection])]
        expected_area = sum(abs(signed_area_2d(face)) for face in expected_faces)
        self.assertEqual(len(cells), 2)
        self.assertAlmostEqual(sum(abs(signed_area_2d(cell)) for cell in cells), expected_area, places=6)
        self.assertNotAlmostEqual(expected_area, abs(signed_area_2d(polygon)), places=3)
        self.assertTrue(warnings)


class QaTests(unittest.TestCase):
    def _check_concave_and_boundary_cases(self) -> None:
        # The notch at (5, 5) must not be filled by a convex hull.
        polygon = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [5.0, 5.0], [0.0, 10.0]])
        cells, _ = polygon_cells_2d(polygon)
        self.assertTrue(cells)
        self.assertAlmostEqual(sum(abs(signed_area_2d(cell)) for cell in cells), 75.0, places=5)
        points = np.array([[5.0, 4.0], [5.0, 7.0], [5.0, 5.0004], [5.0, 5.001]])
        inside, max_distance = qa_module._inside_mask(points, cells)
        np.testing.assert_array_equal(inside, [True, False, True, False])
        self.assertGreater(max_distance, 0.0007)

        # Points within 0.5 mm of an edge are accepted for float32 rounding;
        # points farther outside remain failures.
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        edge_points = np.array([[0.5, -0.0004], [0.5, -0.001], [0.5, 0.0], [0.5, 0.5]])
        inside, max_distance = qa_module._inside_mask(edge_points, [square])
        np.testing.assert_array_equal(inside, [True, False, True, True])
        self.assertAlmostEqual(max_distance, 0.001, places=6)

    def test_concave_cells_and_boundary_tolerance(self) -> None:
        self._check_concave_and_boundary_cases()

    def test_dependency_free_qa_has_same_containment_semantics(self) -> None:
        with patch.object(qa_module, "Point", None):
            self._check_concave_and_boundary_cases()


class SamplingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.piece = ClippedTriangle(
            vertices=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]),
            collision_type=12,
            source_index=7,
        )

    def test_allocation_is_stable_under_tiny_area_roundoff(self) -> None:
        first = np.array([1.0000000000011238, 2.999999999999906])
        second = np.array([0.9999999999982423, 2.999999999998533])
        np.testing.assert_array_equal(_allocate_counts(first, 2), [1, 1])
        np.testing.assert_array_equal(_allocate_counts(second, 2), [1, 1])

    def test_area_density(self) -> None:
        config = PipelineConfig(sample_density_per_m2=1.0, max_points=0, fps_candidate_cap=0)
        cloud = PointCloudSampler(config).sample([self.piece], _sampling_context())
        self.assertEqual(len(cloud), 50)
        self.assertEqual(cloud.expected_points, 50)
        self.assertTrue(np.all(cloud.collision_types == 12))
        self.assertTrue(np.all(cloud.source_triangles == 7))

    def test_exact_then_fps_cap(self) -> None:
        config = PipelineConfig(sample_density_per_m2=10.0, max_points=20, fps_candidate_cap=0)
        cloud = PointCloudSampler(config).sample([self.piece], _sampling_context())
        self.assertEqual(cloud.expected_points, 500)
        self.assertEqual(cloud.candidate_points, 500)
        self.assertEqual(len(cloud), 20)
        self.assertTrue(cloud.fps_applied)
        self.assertFalse(cloud.candidate_cap_applied)

    def test_candidate_cap_is_reported(self) -> None:
        config = PipelineConfig(sample_density_per_m2=10.0, max_points=20, fps_candidate_cap=40)
        cloud = PointCloudSampler(config).sample([self.piece], _sampling_context())
        self.assertEqual(cloud.expected_points, 500)
        self.assertEqual(cloud.candidate_points, 40)
        self.assertEqual(len(cloud), 20)
        self.assertTrue(cloud.candidate_cap_applied)


class FrameTests(unittest.TestCase):
    def test_segment_local_basis(self) -> None:
        graph = _graph()
        edge = graph.edges[(0, 1)]
        segment = Segment(0, [Slice(edge, 0.0, 1.0)], 10.0, np.array([0.0, 0.0]), np.array([10.0, 0.0]))
        cloud = PointCloud(
            positions=np.array([[5.0, 2.0, 3.0]]), collision_types=np.array([0]),
            source_triangles=np.array([0]), area_m2=1.0, expected_points=1,
            candidate_points=1, fps_applied=False,
        )
        frame = canonical_frame_for_segment(
            segment, cloud, graph, PipelineConfig(canonical_origin_mode="checkpoint")
        )
        origin, basis = frame.origin, frame.basis
        # The primary checkpoint is CP0 at the start of this full edge.  Its
        # midpoint is the origin and its left/right line defines lateral +Z.
        np.testing.assert_allclose(origin, [0.0, 0.0, 0.0])
        np.testing.assert_allclose(basis, np.eye(3))
        np.testing.assert_allclose((cloud.positions[0] - origin) @ basis, [5.0, 2.0, 3.0])


class KclTests(unittest.TestCase):
    def test_octree_filter_is_configurable(self) -> None:
        triangles = np.array([
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.npz"
            np.savez(
                path,
                triangles=triangles,
                flag_base_type=np.array([0, 12], dtype=np.uint8),
                prism_valid=np.array([True, True]),
                prism_in_octree=np.array([True, False]),
            )
            config = PipelineConfig(units_per_meter=1.0, use_octree_prisms=True)
            filtered = load_kcl_npz(path, config)
            self.assertEqual(len(filtered), 1)
            self.assertEqual(filtered.rejected["not_in_octree"], 1)
            unfiltered = load_kcl_npz(path, PipelineConfig(units_per_meter=1.0, use_octree_prisms=False))
            self.assertEqual(len(unfiltered), 2)


if __name__ == "__main__":
    unittest.main()
