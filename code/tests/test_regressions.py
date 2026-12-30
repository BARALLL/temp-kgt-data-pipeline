import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import track_pipeline.geometry as geometry
import track_pipeline.geometry_backend as geometry_backend
from track_pipeline.clipping import _clip_halfplane, clip_triangle_to_polygon
from track_pipeline.models import PointCloud
from track_pipeline.normalization_stats import NormalizationAccumulator
from track_pipeline.qa import _qa_track


def _cloud(points):
    points = np.asarray(points, dtype=np.float64)
    count = len(points)
    return PointCloud(
        positions=points,
        collision_types=np.zeros(count, dtype=np.uint8),
        source_triangles=np.zeros(count, dtype=np.int32),
        area_m2=1.0,
        expected_points=count,
        candidate_points=count,
        fps_applied=False,
    )


class RemediationRegressionTests(unittest.TestCase):
    def test_halfplane_tolerance_is_distance_not_cross_product_area(self):
        # With a short edge, the old cross-product threshold (length²) treated
        # a 10 micrometre outside crossing as inside.  Distance-based clipping
        # must retain only the inside portion.
        polygon = np.array([[0.0, 0.0, -1e-5], [1e-4, 0.0, -1e-5], [0.0, 0.0, 1e-5]])
        clipped = _clip_halfplane(polygon, np.array([0.0, 0.0]), np.array([1e-4, 0.0]), 1e-7)
        self.assertEqual(len(clipped), 3)
        self.assertTrue(np.all(np.asarray(clipped)[:, 2] >= -1e-7))

        # Deduplication must not collapse vertices when the edge itself is
        # shorter than the clipping tolerance.
        tiny = np.array([[0.0, 0.0, -1e-6], [1e-8, 0.0, -1e-6], [0.0, 0.0, 1e-6]])
        clipped = _clip_halfplane(tiny, np.array([0.0, 0.0]), np.array([1e-8, 0.0]), 1e-7)
        self.assertEqual(len(clipped), 3)

    def test_concave_window_clips_each_convex_cell(self):
        triangle = np.array([[-1.0, 0.0, -1.0], [11.0, 0.0, -1.0], [5.0, 1.0, 11.0]])
        concave = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [5.0, 5.0], [0.0, 10.0]])
        pieces = clip_triangle_to_polygon(triangle, concave)
        self.assertTrue(pieces)
        self.assertTrue(all(np.asarray(piece).shape == (3, 3) for piece in pieces))
        self.assertGreater(sum(abs(np.cross(piece[1] - piece[0], piece[2] - piece[0])).sum() for piece in pieces), 0)

    def test_bowtie_quad_has_equivalent_dependency_free_faces(self):
        polygon = np.array([[0.0, 0.0], [10.0, 10.0], [0.0, 10.0], [10.0, 0.0]])
        with patch.object(geometry_backend, "shapely", None):
            cells, warnings = geometry.polygon_cells_2d(polygon)
        self.assertEqual(len(cells), 2)
        self.assertAlmostEqual(sum(abs(geometry.signed_area_2d(cell)) for cell in cells), 50.0)
        self.assertTrue(any("intersection split" in warning for warning in warnings))
        # The two faces must not be replaced by the convex hull (area 100).
        self.assertLess(sum(abs(geometry.signed_area_2d(cell)) for cell in cells), 51.0)

    def test_unsupported_invalid_polygon_never_uses_buffer_zero(self):
        if geometry_backend.shapely is None:
            self.skipTest("Shapely is optional")
        polygon = np.array([
            [0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0], [5.0, -5.0],
        ])
        with patch.object(geometry_backend, "polygonize", return_value=[]), patch.object(
            geometry_backend.Polygon, "buffer", side_effect=AssertionError("buffer(0) must not be called")
        ) as buffer_mock:
            with self.assertWarns(RuntimeWarning), self.assertRaises(ValueError) as raised:
                geometry.polygon_cells_2d(polygon)
        buffer_mock.assert_not_called()
        self.assertIn("buffer(0) repair is disabled", str(raised.exception))

    def test_statistics_cancel_large_common_base(self):
        cloud = _cloud([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        shifted = _cloud(cloud.positions + 1e6)
        stats_a = NormalizationAccumulator()
        stats_b = NormalizationAccumulator()
        stats_a.update(cloud.positions)
        stats_b.update(shifted.positions)
        moments_a = stats_a.finalize("uniform")
        moments_b = stats_b.finalize("uniform")
        np.testing.assert_allclose(moments_a.mean_xyz, moments_b.mean_xyz - 1e6)
        np.testing.assert_allclose(moments_a.axis_std, moments_b.axis_std, atol=1e-8)

    def test_qa_checks_normalization_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "track"
            directory.mkdir()
            (directory / "metadata.json").write_text(json.dumps({
                "track": "Synthetic", "checkpoints": [], "checkpoint_edges": [],
                "start_points": [], "warnings": [], "routes": [],
            }), encoding="utf-8")
            (directory / "track.json").write_text(json.dumps({"track": "Synthetic", "config": {}}), encoding="utf-8")
            (directory / "segments.jsonl").write_text(json.dumps({"segment_id": 0, "slices": []}) + "\n", encoding="utf-8")
            np.savez(directory / "segments.npz",
                points=np.zeros((1, 1, 3), dtype=np.float32),
                points_world=np.ones((1, 1, 3), dtype=np.float32),
                points_normalized=np.zeros((1, 1, 3), dtype=np.float32),
                point_mask=np.ones((1, 1), dtype=bool),
                collision_types=np.zeros((1, 1), dtype=np.uint8),
                source_triangles=np.zeros((1, 1), dtype=np.int32),
                segment_origins=np.zeros((1, 3)),
                segment_bases=np.eye(3)[None],
                segment_lengths_m=np.ones(1),
                segment_areas_m2=np.ones(1),
            )
            (directory / "normalization.json").write_text(json.dumps({"scales": [1, 1, 1]}), encoding="utf-8")
            report = _qa_track(directory)
            self.assertTrue(report["points_normalized"])
            self.assertTrue(report["points_normalized_finite"])


if __name__ == "__main__":
    unittest.main()
