"""Equivalence tests for optimized FPS and clipping kernels vs legacy code."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from track_pipeline import clipping as mc
from track_pipeline import sampling as ms
from track_pipeline.config import PipelineConfig
from track_pipeline.models import CheckpointEdge, Slice, TriangleMesh


class TestOptimizedFPS(unittest.TestCase):
    def _check(self, points: np.ndarray, k: int, metric: str = "xyz"):
        # The preserved legacy implementation is the ground truth, including
        # its early return and tie/fallback behavior.
        expected = ms.farthest_point_sample_indices(
            points, k, metric=metric, implementation="legacy"
        )
        for impl in ("fused", "pruned", "auto"):
            got = ms.farthest_point_sample_indices(
                points, k, metric=metric, implementation=impl
            )
            np.testing.assert_array_equal(
                got, expected, err_msg=f"implementation={impl} metric={metric} k={k}"
            )

    def test_random_3d(self):
        rng = np.random.default_rng(42)
        points = rng.random((300, 3)) * 100.0
        for k in (1, 2, 75, 299, 300, 301):
            self._check(points, k)

    def test_xz_metric(self):
        rng = np.random.default_rng(12)
        points = rng.random((200, 3)) * 50.0
        for k in (1, 60, 199, 200):
            self._check(points, k, metric="xz")

    def test_duplicate_points_and_ties(self):
        rng = np.random.default_rng(3)
        points = rng.integers(0, 3, size=(120, 3)).astype(np.float64)
        for k in (1, 2, 30, 119, 120):
            self._check(points, k)

    def test_collinear_and_constant(self):
        points = np.zeros((80, 3), dtype=np.float64)
        points[:, 0] = np.arange(80, dtype=np.float64)
        self._check(points, 20)
        self._check(np.ones((40, 3), dtype=np.float64), 7)
        self._check(np.ones((40, 3), dtype=np.float64), 40)

    def test_trivial_k(self):
        points = np.arange(30, dtype=np.float64).reshape(10, 3)
        for k in (0, -1, 1, 9, 10, 15):
            self._check(points, k)

    def test_unsupported_dimensions_and_nonfinite_inputs(self):
        rng = np.random.default_rng(99)
        for dimension in (1, 4):
            self._check(rng.normal(size=(12, dimension)), 7)
        for value in (np.nan, np.inf, -np.inf):
            points = rng.normal(size=(12, 3))
            points[4, 1] = value
            self._check(points, 7)

    def test_environment_switch(self):
        rng = np.random.default_rng(9)
        points = rng.random((120, 3)) * 10.0
        expected = ms.farthest_point_sample_indices(
            points, 40, implementation="legacy"
        )
        old = os.environ.get("TRACK_PIPELINE_FPS")
        try:
            for value in ("legacy", "fused", "pruned", "auto"):
                os.environ["TRACK_PIPELINE_FPS"] = value
                for explicit in (None, "auto"):
                    got = ms.farthest_point_sample_indices(
                        points, 40, implementation=explicit
                    )
                    np.testing.assert_array_equal(got, expected)
            # An explicit kernel name takes precedence over the environment.
            os.environ["TRACK_PIPELINE_FPS"] = "legacy"
            got = ms.farthest_point_sample_indices(
                points, 40, implementation="pruned"
            )
            np.testing.assert_array_equal(got, expected)
        finally:
            if old is None:
                os.environ.pop("TRACK_PIPELINE_FPS", None)
            else:
                os.environ["TRACK_PIPELINE_FPS"] = old


class TestOptimizedClipping(unittest.TestCase):
    def _clipper(self, triangles):
        mesh = TriangleMesh(
            vertices=np.asarray(triangles, dtype=np.float64),
            collision_types=np.arange(len(triangles), dtype=np.uint8),
            source_indices=np.arange(len(triangles), dtype=np.int64),
        )
        return mc.SliceClipper(mesh, None, PipelineConfig())

    @staticmethod
    def _dedup(pieces, srcs, cols):
        result = []
        seen = set()
        for piece, src, col in zip(pieces, srcs, cols):
            piece = np.asarray(piece, dtype=np.float64)
            key = mc.SliceClipper._piece_key(piece, int(src))
            if key in seen:
                continue
            seen.add(key)
            result.append((piece, int(src), int(col)))
        return result

    def _check(self, triangles, cells):
        triangles = np.asarray(triangles, dtype=np.float64)
        src = np.arange(len(triangles), dtype=np.int64)
        col = np.arange(len(triangles), dtype=np.uint8)
        arr = mc._prepare_clip_cells(cells)
        args = (np.ascontiguousarray(triangles), src, col, *arr, 1e-7, 0.0)

        # Reproduce the legacy loop, including its triangulation and min-area
        # filtering, before comparing the optimized kernels.
        legacy = []
        for ti in range(len(triangles)):
            for cell in cells:
                oriented = cell[::-1] if mc.signed_area_2d(cell) < 0 else cell
                for clipped in mc.clip_triangle_to_prism(triangles[ti], oriented, 1e-7):
                    for piece in mc.triangulate_convex_polygon_3d(clipped):
                        area = float(mc.triangle_areas_3d(piece[None, ...])[0])
                        if area <= 0.0:
                            continue
                        legacy.append((piece, ti, ti))
        legacy = self._dedup(
            [x[0] for x in legacy], [x[1] for x in legacy], [x[2] for x in legacy]
        )
        expected = np.asarray([x[0] for x in legacy], dtype=np.float64).reshape(-1, 3, 3)

        for impl in ("scalar", "numba"):
            if impl == "numba" and mc._clip_slice_kernel is None:
                continue
            fn = mc._clip_slice_kernel if impl == "numba" else mc._clip_slice_scalar
            pieces, srcs, cols = fn(*args)
            got = self._dedup(pieces, srcs, cols)
            actual = np.asarray([x[0] for x in got], dtype=np.float64).reshape(-1, 3, 3)
            self.assertEqual(actual.shape, expected.shape, f"implementation={impl}")
            np.testing.assert_array_equal(actual, expected, err_msg=f"implementation={impl}")
            self.assertEqual([x[1:] for x in got], [x[1:] for x in legacy])

    def test_triangle_partial_overlap(self):
        tri = np.array([[[-1.0, 0.0, -1.0], [2.0, 0.0, -1.0], [0.5, 5.0, 2.0]]])
        cell = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        self._check(tri, [cell])

    def test_multiple_cells_and_cw_cell(self):
        tri = np.array([[[-1.0, 0.0, -1.0], [2.0, 0.0, -1.0], [0.5, 5.0, 2.0]]])
        c1 = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        c2 = np.array([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0]])[::-1]
        self._check(tri, [c1, c2])

    def test_outside_and_degenerate(self):
        tris = np.array([
            [[10.0, 0.0, 10.0], [11.0, 0.0, 10.0], [10.0, 0.0, 11.0]],
            [[0.2, 0.0, 0.2], [0.2, 0.0, 0.2], [0.8, 0.0, 0.8]],
            [[0.1, 0.0, 0.1], [0.9, 0.0, 0.1], [0.2, 0.0, 0.9]],
        ])
        cell = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        self._check(tris, [cell])

    def test_environment_switch(self):
        tri = np.array([[[-1.0, 0.0, -1.0], [2.0, 0.0, -1.0], [0.5, 5.0, 2.0]]])
        edge = CheckpointEdge(from_cp=0, to_cp=1, kind="within")
        slice_ = Slice(edge=edge, t_start=0.0, t_end=1.0)
        polygon = [
            np.array([0.0, 0.0]), np.array([1.0, 0.0]),
            np.array([1.0, 1.0]), np.array([0.0, 1.0]),
        ]
        original = mc.slice_polygon
        mc.slice_polygon = lambda graph, _slice: polygon
        old = os.environ.get("TRACK_PIPELINE_CLIP")
        try:
            reference = self._clipper(tri).get_result(slice_, implementation="legacy")
            for value in ("legacy", "scalar", "numba", "auto"):
                os.environ["TRACK_PIPELINE_CLIP"] = value
                for explicit in (None, "auto"):
                    got = self._clipper(tri).get_result(slice_, implementation=explicit)
                    self.assertEqual(len(got.pieces), len(reference.pieces))
                    for a, b in zip(got.pieces, reference.pieces):
                        np.testing.assert_array_equal(a.vertices, b.vertices)
                        self.assertEqual(a.source_index, b.source_index)
                        self.assertEqual(a.collision_type, b.collision_type)
                    self.assertEqual(got.warnings, reference.warnings)
        finally:
            mc.slice_polygon = original
            if old is None:
                os.environ.pop("TRACK_PIPELINE_CLIP", None)
            else:
                os.environ["TRACK_PIPELINE_CLIP"] = old


if __name__ == "__main__":
    unittest.main()
