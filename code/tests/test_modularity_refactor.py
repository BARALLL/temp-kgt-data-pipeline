"""Boundary, parity, and transaction regressions for the modularity refactor.

All fixtures are synthetic and live in temporary directories under ``/tmp``.
The retained KMP/KCL inputs and certified output roots are never used.
"""

from __future__ import annotations

import ast
import json
import os
import tempfile
import typing
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from test_modularity import _config, _synthetic_inputs
from track_pipeline import DatasetWriter, TrackPipeline
from track_pipeline import checkpoints
from track_pipeline.assembly import ClippingResult, GraphAssembly, SubdivisionResult
from track_pipeline.clipping import ClippingResult as CompatibilityClippingResult
from track_pipeline.geometry import slice_length_m
from track_pipeline.graph import GraphAssembly as CompatibilityGraphAssembly
from track_pipeline.graph_features import _slice_length
from track_pipeline.models import CheckpointEdge, CheckpointGraph, Slice
from track_pipeline.normalization import apply_normalization
from track_pipeline.normalization_stats import compute_normalization_stats
from track_pipeline.race import route_traversal_slices as CompatibilityRouteSlices
from track_pipeline.route_enumeration import enumerate_routes, route_traversal_slices
from track_pipeline.subdivision import SubdivisionResult as CompatibilitySubdivisionResult


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _assert_no_transaction_leftovers(parent: Path, before=None) -> None:
    before = set(before or ())
    leftovers = [
        path for path in parent.iterdir()
        if path.name.startswith(".track-pipeline-transaction-") and path not in before
    ]
    if leftovers:
        raise AssertionError(f"transaction directories were not cleaned: {leftovers}")


def _fail_once_on_install(target_name: str):
    """Fail when a staged file is about to replace ``target_name``."""
    real_replace = os.replace
    failed = False

    def flaky_replace(source, destination):
        nonlocal failed
        source_text = str(source)
        if (
            not failed
            and ".track-pipeline-transaction-" in source_text
            and Path(destination).name == target_name
        ):
            failed = True
            raise OSError(f"injected publication failure for {target_name}")
        return real_replace(source, destination)

    return flaky_replace, lambda: failed


class ModularityRefactorTests(unittest.TestCase):
    def test_neutral_types_and_lower_level_dependencies(self):
        self.assertIs(CompatibilityGraphAssembly, GraphAssembly)
        self.assertIs(CompatibilitySubdivisionResult, SubdivisionResult)
        self.assertIs(CompatibilityClippingResult, ClippingResult)
        self.assertIs(checkpoints.enumerate_routes, enumerate_routes)
        self.assertIs(CompatibilityRouteSlices, route_traversal_slices)
        for result_type in (GraphAssembly, SubdivisionResult, ClippingResult):
            self.assertTrue(typing.get_type_hints(result_type))

        package = Path(__file__).resolve().parents[1] / "track_pipeline"
        forbidden = {
            "physical_graph.py": {"graph"},
            "physical_subdivision.py": {"subdivision", "race"},
            "results.py": {"graph", "clipping"},
            "race.py": {"checkpoints", "graph_features"},
        }
        for filename, modules in forbidden.items():
            tree = ast.parse((package / filename).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 1:
                    self.assertNotIn(
                        node.module,
                        modules,
                        f"{filename} still imports implementation module {node.module}",
                    )

        # Sampling still needs SliceClipper, but its result type must come from
        # the neutral module rather than the clipping implementation.
        sampling_tree = ast.parse((package / "sampling.py").read_text(encoding="utf-8"))
        for node in ast.walk(sampling_tree):
            if isinstance(node, ast.ImportFrom) and node.module == "clipping":
                self.assertNotIn("ClippingResult", {alias.name for alias in node.names})

        # The extracted geometric helper retains the legacy numerical result.
        edge = CheckpointEdge(0, 1, "within")
        graph = CheckpointGraph(
            checkpoints={}, groups={}, edges={(0, 1): edge}, outgoing={}, incoming={}
        )
        # Use a real checkpoint pair for the geometric length calculation.
        from track_pipeline.models import Checkpoint

        graph.checkpoints = {
            0: Checkpoint(0, np.array([0.0, 0.0]), np.array([0.0, 2.0]), None, 1, 0, "lap_counter", 0),
            1: Checkpoint(1, np.array([4.0, 0.0]), np.array([4.0, 2.0]), 0, None, 0, "regular", 0xFF),
        }
        slice_ = Slice(edge, 0.25, 0.75)
        self.assertAlmostEqual(slice_length_m(graph, slice_), 2.0)
        self.assertEqual(slice_length_m(graph, slice_), _slice_length(graph, slice_))

    def test_staged_writer_has_the_same_output_contract(self):
        with tempfile.TemporaryDirectory(prefix="writer_parity_") as temporary:
            root = Path(temporary)
            kcl, record = _synthetic_inputs(root)
            result = TrackPipeline(_config()).compute_track("Synthetic", kcl, record)
            first = root / "first"
            second = root / "second"
            DatasetWriter().write(result, first)
            DatasetWriter().write(result, second)
            first_files = _snapshot(first)
            second_files = _snapshot(second)
            self.assertEqual(set(first_files), set(second_files))
            for name in first_files:
                if name.endswith(".npz"):
                    with np.load(first / name, allow_pickle=False) as left, np.load(
                        second / name, allow_pickle=False
                    ) as right:
                        self.assertEqual(set(left.files), set(right.files), name)
                        for array_name in left.files:
                            self.assertTrue(
                                np.array_equal(left[array_name], right[array_name]),
                                f"{name}:{array_name}",
                            )
                elif name == "track.json":
                    left = json.loads(first_files[name])
                    right = json.loads(second_files[name])
                    left["output_dir"] = "<destination>"
                    right["output_dir"] = "<destination>"
                    self.assertEqual(left, right)
                else:
                    self.assertEqual(first_files[name], second_files[name], name)

    def test_writer_publication_failure_restores_previous_files(self):
        with tempfile.TemporaryDirectory(prefix="writer_rollback_") as temporary:
            root = Path(temporary)
            kcl, record = _synthetic_inputs(root)
            result = TrackPipeline(_config()).compute_track("Synthetic", kcl, record)
            output = root / "track"
            DatasetWriter().write(result, output)
            before = _snapshot(output)
            flaky, failed = _fail_once_on_install("graph.npz")
            with patch("track_pipeline.persistence.os.replace", side_effect=flaky):
                with self.assertRaisesRegex(OSError, "injected publication failure"):
                    DatasetWriter().write(result, output)
            self.assertTrue(failed())
            self.assertEqual(_snapshot(output), before)
            _assert_no_transaction_leftovers(root)

    def test_writer_validation_failure_does_not_touch_existing_output(self):
        with tempfile.TemporaryDirectory(prefix="writer_validation_") as temporary:
            root = Path(temporary)
            kcl, record = _synthetic_inputs(root)
            result = TrackPipeline(_config()).compute_track("Synthetic", kcl, record)
            output = root / "track"
            DatasetWriter().write(result, output)
            before = _snapshot(output)
            with patch(
                "track_pipeline.writer.validate_track_directory",
                side_effect=RuntimeError("injected validation failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "injected validation failure"):
                    DatasetWriter().write(result, output)
            self.assertEqual(_snapshot(output), before)
            _assert_no_transaction_leftovers(root)

    def test_normalization_publication_failure_restores_previous_files(self):
        with tempfile.TemporaryDirectory(prefix="normalization_rollback_") as temporary:
            root = Path(temporary)
            kcl, record = _synthetic_inputs(root)
            track = root / "Synthetic"
            DatasetWriter().write(
                TrackPipeline(_config()).compute_track("Synthetic", kcl, record), track
            )
            stats, _ = compute_normalization_stats(root)
            before = _snapshot(root)
            before_transactions = set(root.parent.glob(".track-pipeline-transaction-*"))
            flaky, failed = _fail_once_on_install("graph.npz")
            with patch("track_pipeline.persistence.os.replace", side_effect=flaky):
                with self.assertRaisesRegex(OSError, "injected publication failure"):
                    apply_normalization(root, stats)
            self.assertTrue(failed())
            self.assertEqual(_snapshot(root), before)
            _assert_no_transaction_leftovers(root.parent, before_transactions)


if __name__ == "__main__":
    unittest.main()
