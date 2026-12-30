"""Dataset-global normalization regression tests."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from track_pipeline.normalization import apply_normalization
from track_pipeline.normalization_stats import (
    NormalizationAccumulator,
    NormalizationStats,
    compute_normalization_stats,
)
from track_pipeline.qa import _check_graph_normalization


def _normalize(
    root: Path,
    *,
    mode: str = "uniform",
    track_names=None,
    statistics_root: Path | None = None,
) -> dict:
    """Use the same two public stages as the CLI."""
    source = statistics_root if statistics_root is not None else root
    stats, source_tracks = compute_normalization_stats(source, mode=mode)
    return apply_normalization(
        root,
        stats,
        track_names=track_names,
        statistics_root=source,
        statistics_tracks=source_tracks,
    )


class NormalizationTests(unittest.TestCase):
    def test_global_moments_and_uniform_scale(self) -> None:
        accumulator = NormalizationAccumulator()
        accumulator.update(np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]]))
        stats = accumulator.finalize("uniform")
        np.testing.assert_allclose(stats.mean_xyz, [2.0, 3.0, 4.0])
        np.testing.assert_allclose(stats.axis_std, [1.0, 1.0, 1.0])
        self.assertAlmostEqual(stats.uniform_std, np.sqrt(10.0 / 6.0))
        np.testing.assert_allclose(stats.scales, np.full(3, stats.uniform_std))

    def test_selected_application_uses_separate_full_source_statistics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "output"
            source = Path(directory) / "source"
            for base in (root, source):
                for name, value in (("A", 1.0), ("B", 3.0), ("C", 5.0)):
                    track = base / name
                    track.mkdir(parents=True)
                    np.savez(
                        track / "segments.npz",
                        points=np.array([[[value, 2.0, 3.0]]], dtype=np.float32),
                        point_mask=np.array([[True]]),
                    )
            # Remove C from the application root: it contributes to statistics
            # but is not an output that this invocation should rewrite.
            shutil.rmtree(root / "C")
            source_tracks_before = sorted(path.name for path in source.iterdir())
            stats, source_tracks = compute_normalization_stats(source)
            self.assertEqual(source_tracks, ["A", "B", "C"])
            self.assertEqual(sorted(path.name for path in source.iterdir()), source_tracks_before)
            for name in source_tracks:
                with np.load(source / name / "segments.npz") as arrays:
                    self.assertNotIn("points_normalized", arrays.files)

            document = apply_normalization(
                root,
                stats,
                track_names=["A"],
                statistics_root=source,
                statistics_tracks=source_tracks,
            )
            self.assertEqual(document["point_count"], 3)
            self.assertEqual(document["applied_tracks"], ["A"])
            self.assertEqual(document["statistics_tracks"], ["A", "B", "C"])
            self.assertIn("points_normalized", np.load(root / "A" / "segments.npz").files)
            self.assertNotIn("points_normalized", np.load(root / "B" / "segments.npz").files)

    def test_dataset_pass_uses_all_tracks_and_ignores_padding(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, points in (
                ("A", np.array([[[1.0, 2.0, 3.0], [99.0, 99.0, 99.0]]], dtype=np.float32)),
                ("B", np.array([[[3.0, 4.0, 5.0], [99.0, 99.0, 99.0]]], dtype=np.float32)),
            ):
                track = root / name
                track.mkdir()
                np.savez(
                    track / "segments.npz",
                    points=points,
                    points_world=points + 100.0,
                    point_mask=np.array([[True, False]]),
                )
            document = _normalize(root, mode="per_axis")
            self.assertEqual(document["point_count"], 2)
            np.testing.assert_allclose(document["mean_xyz_m"], [2.0, 3.0, 4.0])
            np.testing.assert_allclose(document["axis_std_m"], [1.0, 1.0, 1.0])
            expected = {"A": [1.0, 2.0, 3.0], "B": [3.0, 4.0, 5.0]}
            for _ in range(2):
                _normalize(root, mode="per_axis")
                for name in ("A", "B"):
                    with np.load(root / name / "segments.npz") as arrays:
                        np.testing.assert_allclose(arrays["points_normalized"][0, 0], expected[name])
                        self.assertEqual(arrays["points_normalized"][0, 1].tolist(), [0.0, 0.0, 0.0])
                        # Raw canonical/local and world data remain available for QA.
                        self.assertEqual(arrays["points"][0, 1].tolist(), [99.0, 99.0, 99.0])
                        np.testing.assert_allclose(
                            arrays["points_world"], arrays["points"] + 100.0
                        )

    def test_legacy_graph_schema_remains_normalizable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            track = root / "Legacy"
            track.mkdir()
            np.savez(
                track / "segments.npz",
                points=np.array([[[2.0, 4.0, 6.0]]], dtype=np.float32),
                point_mask=np.array([[True]]),
            )
            legacy_names = [
                "progress", "x", "y", "z", "prev_x", "prev_y", "prev_z",
                "segment_length", "quad_width", "item_box_count", "is_split", "is_merge",
            ]
            features = {
                "progress": 0.5, "x": 2.0, "y": 4.0, "z": 6.0,
                "prev_x": 8.0, "prev_y": 10.0, "prev_z": 12.0,
                "segment_length": 4.0, "quad_width": 6.0,
                "item_box_count": 1, "is_split": False, "is_merge": True,
            }
            (track / "graph_nodes.jsonl").write_text(
                json.dumps({"node_id": 0, "features": features}) + "\n", encoding="utf-8"
            )
            (track / "graph.json").write_text(
                json.dumps({"feature_names": legacy_names}), encoding="utf-8"
            )
            np.savez(
                track / "graph.npz",
                node_centroid_previous=np.asarray([[8.0, 10.0, 12.0]]),
            )
            stats = NormalizationStats(
                mode="uniform", point_count=1,
                mean_xyz=np.zeros(3), axis_std=np.ones(3),
                uniform_std=2.0, scales=np.full(3, 2.0), scalar_scale=2.0,
                zero_variance_axes=[],
            )
            apply_normalization(
                root, stats, statistics_root=root, statistics_tracks=["Legacy"]
            )
            node = json.loads((track / "graph_nodes.jsonl").read_text().splitlines()[0])
            self.assertEqual(len(node["normalized_feature_vector"]), 12)
            self.assertIn("prev_x", node["features"])
            with np.load(track / "graph.npz") as arrays:
                self.assertEqual(arrays["node_features_normalized"].shape, (1, 12))
                self.assertIn("node_centroid_previous", arrays.files)
            normalization_doc = json.loads((track / "normalization.json").read_text())
            finite, error, warning = _check_graph_normalization(track, normalization_doc)
            self.assertTrue(finite)
            self.assertEqual(error, 0.0)
            self.assertIsNone(warning)


if __name__ == "__main__":
    unittest.main()
