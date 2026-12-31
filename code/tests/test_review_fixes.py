"""Regressions for the read-only review findings.

These tests use only temporary synthetic inputs/outputs.  They do not touch
retained datasets or historical output roots.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from test_modularity import _config, _synthetic_inputs
from test_physical_race import _assemble, _graph, _record
from track_pipeline.config import PipelineConfig
from track_pipeline.kcl import load_kcl_npz
from track_pipeline.models import (
    CheckpointEdge,
    ClippedTriangle,
    Route,
    Segment,
    Slice,
)
from track_pipeline.normalization import apply_normalization
from track_pipeline.normalization_stats import compute_normalization_stats
from track_pipeline.pipeline import TrackPipeline
from track_pipeline.qa import main as qa_main
from track_pipeline.race import (
    _route_from_lap,
    analyze_race,
    enumerate_race_routes,
)
from track_pipeline.sampling import PointCloudSampler, SamplingContext
from track_pipeline.semantic_qa import validate_track_semantics
from track_pipeline.writer import DatasetWriter


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def _rewrite_npz(path: Path, **changes) -> None:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays.update(changes)
    np.savez_compressed(path, **arrays)


def _normalized_synthetic(root: Path) -> Path:
    kcl, record = _synthetic_inputs(root)
    track = root / "Synthetic"
    DatasetWriter().write(
        TrackPipeline(_config()).compute_track("Synthetic", kcl, record), track
    )
    stats, _ = compute_normalization_stats(root)
    apply_normalization(root, stats)
    return track


class ReviewFixTests(unittest.TestCase):
    def test_geometric_qa_rejects_bad_frames_and_missing_graph_normalization(self):
        with tempfile.TemporaryDirectory(prefix="review_qa_") as temporary:
            root = Path(temporary)
            track = _normalized_synthetic(root)
            self.assertEqual(
                qa_main([
                    "--output", str(root), "--validate-contract",
                    "--require-schema-metadata",
                ]),
                0,
            )

            cases = {}
            bad_basis = root / "bad_basis_root"
            bad_basis.mkdir()
            bad_track = bad_basis / "Synthetic"
            shutil.copytree(track, bad_track)
            with np.load(bad_track / "segments.npz", allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            arrays["segment_bases"][0] = 2.0 * np.eye(3)
            np.savez_compressed(bad_track / "segments.npz", **arrays)
            cases["bad_basis"] = bad_basis

            nan_origin = root / "nan_origin_root"
            nan_origin.mkdir()
            nan_track = nan_origin / "Synthetic"
            shutil.copytree(track, nan_track)
            with np.load(nan_track / "segments.npz", allow_pickle=False) as archive:
                origins = archive["segment_origins"].copy()
            origins[0, 0] = np.nan
            _rewrite_npz(nan_track / "segments.npz", segment_origins=origins)
            cases["nan_origin"] = nan_origin

            missing_graph = root / "missing_graph_root"
            missing_graph.mkdir()
            missing_track = missing_graph / "Synthetic"
            shutil.copytree(track, missing_track)
            with np.load(missing_track / "graph.npz", allow_pickle=False) as archive:
                arrays = {
                    name: archive[name] for name in archive.files
                    if name != "node_features_normalized"
                }
            np.savez_compressed(missing_track / "graph.npz", **arrays)
            cases["missing_graph"] = missing_graph

            for name, case_root in cases.items():
                with self.subTest(name=name):
                    self.assertEqual(qa_main(["--output", str(case_root)]), 1)

    def test_semantic_qa_rejects_predecessor_and_route_edge_deletion(self):
        with tempfile.TemporaryDirectory(prefix="review_semantic_") as temporary:
            root = Path(temporary)
            kcl, record = _synthetic_inputs(root)
            base = root / "base"
            DatasetWriter().write(
                TrackPipeline(_config()).compute_track("Synthetic", kcl, record), base
            )
            self.assertTrue(validate_track_semantics(base)["ok"])

            predecessor = root / "predecessor"
            shutil.copytree(base, predecessor)
            nodes = _jsonl(predecessor / "graph_nodes.jsonl")
            for node in nodes:
                if node.get("previous_by_route"):
                    route_id = next(iter(node["previous_by_route"]))
                    node["previous_by_route"][route_id] = 999999
                    node["previous_node"] = 999999
                    break
            _write_jsonl(predecessor / "graph_nodes.jsonl", nodes)
            report = validate_track_semantics(predecessor)
            self.assertFalse(report["ok"])
            self.assertTrue(any("predecessor" in error for error in report["errors"]))

            missing = root / "missing_edges"
            shutil.copytree(base, missing)
            routes = _jsonl(missing / "graph_routes.jsonl")
            route = next(item for item in routes if len(item["nodes"]) > 1)
            route_id = route["route_id"]
            route["edges"] = []
            _write_jsonl(missing / "graph_routes.jsonl", routes)
            edges = _jsonl(missing / "graph_edges.jsonl")
            for edge in edges:
                edge["route_occurrences"] = [
                    occurrence for occurrence in edge.get("route_occurrences", [])
                    if int(occurrence.get("route_id", -1)) != route_id
                ]
            _write_jsonl(missing / "graph_edges.jsonl", edges)
            report = validate_track_semantics(missing)
            self.assertFalse(report["ok"])
            self.assertTrue(any("missing" in error for error in report["errors"]))

    def test_zero_density_is_explicitly_valid_topology_only_output(self):
        with tempfile.TemporaryDirectory(prefix="review_zero_density_") as temporary:
            root = Path(temporary)
            kcl, record = _synthetic_inputs(root)
            config = _config()
            config.sample_density_per_m2 = 0.0
            output = root / "zero"
            DatasetWriter().write(
                TrackPipeline(config).compute_track("Synthetic", kcl, record), output
            )
            report = validate_track_semantics(output)
            self.assertTrue(report["ok"], report["errors"])
            segments = _jsonl(output / "segments.jsonl")
            self.assertTrue(segments)
            self.assertTrue(all(segment["n_points"] == 0 for segment in segments))
            self.assertTrue(any(segment["area_m2"] > 0 for segment in segments))

    def test_invalid_race_traversals_fail_closed(self):
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=False)
        ambiguous = _graph(
            [(0, 1), (0, 2)], lap_indices=[0, 2], starts=[[0.0, 0.0, 0.0]]
        )
        with self.assertRaisesRegex(ValueError, "ambiguous finish"):
            analyze_race(ambiguous, config, _record(1))

        insufficient = _graph(
            [(0, 1), (1, 2), (2, 0)],
            lap_indices=[0, 1],
            starts=[[0.0, 0.0, 0.0]],
            closing=(2, 0),
        )
        analyze_race(insufficient, config, _record(2))
        with self.assertRaisesRegex(ValueError, "race requires 2"):
            enumerate_race_routes(insufficient, config, _record(2))

        multiple_counters = _graph(
            [(0, 1), (1, 2), (2, 0)],
            lap_indices=[0, 1],
            starts=[[0.0, 0.0, 0.0]],
        )
        analyze_race(multiple_counters, config, _record(1))
        with self.assertRaisesRegex(ValueError, "race requires 1"):
            enumerate_race_routes(multiple_counters, config, _record(1))

    def test_mixed_closed_and_open_routes_keep_route_specific_closing_edges(self):
        graph = _graph(
            [(0, 1), (1, 2), (2, 0)],
            lap_indices=[0],
            starts=[[5.0, 0.0, 0.0]],
        )
        config = PipelineConfig(units_per_meter=1.0, add_reverse_edges=False)
        analysis = analyze_race(graph, config, _record(2))
        e01, e12, e20 = (graph.edges[key] for key in ((0, 1), (1, 2), (2, 0)))
        closed_lap = Route(
            0, [e01, e12, e20], 0.0, (0, 1), is_cycle=True,
            start_checkpoint=0, finish_checkpoint=0,
        )
        closed = _route_from_lap(
            closed_lap, 2, route_id=0, graph=graph, start_lap=analysis.start_lap
        )
        offset_lap = Route(
            0, [e01, e12, e20], 0.5, (0, 1), start_distance_m=5.0,
            is_cycle=True, start_checkpoint=0, finish_checkpoint=0,
        )
        offset = _route_from_lap(
            offset_lap, 2, route_id=1, graph=graph, start_lap=analysis.start_lap
        )
        _, assembly = _assemble(graph, [closed, offset], config)
        self.assertEqual(
            [route["counted_lap_counter_crossings"] for route in assembly.routes],
            [2, 2],
        )
        ordinary = [
            edge for edge in assembly.edges
            if not edge["is_cycle"]
            and {
                occurrence["route_id"]
                for occurrence in edge.get("route_occurrences", [])
            } >= {0, 1}
        ]
        closing = [edge for edge in assembly.edges if edge["is_cycle"]]
        self.assertTrue(ordinary)
        self.assertTrue(closing)
        self.assertEqual(
            {occurrence["route_id"] for edge in ordinary for occurrence in edge["route_occurrences"]},
            {0, 1},
        )

    def test_candidate_cap_is_a_hard_bound(self):
        edge = CheckpointEdge(0, 1, "within")
        segment = Segment(
            0, [Slice(edge, 0.0, 1.0)], 10.0,
            np.zeros(2), np.ones(2),
        )
        triangle = ClippedTriangle(
            np.asarray([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 10.0]]),
            1,
            0,
        )
        expected = {
            0: (500, 20, True),
            10: (10, 10, False),
            20: (20, 20, False),
            40: (40, 20, True),
        }
        for cap, (candidates, final, fps) in expected.items():
            with self.subTest(cap=cap):
                config = PipelineConfig(
                    units_per_meter=1.0,
                    sample_density_per_m2=10.0,
                    max_points=20,
                    fps_candidate_cap=cap,
                )
                cloud = PointCloudSampler(config).sample(
                    [triangle], SamplingContext(segment)
                )
                self.assertEqual(cloud.expected_points, 500)
                self.assertEqual(cloud.candidate_points, candidates)
                self.assertEqual(len(cloud), final)
                self.assertEqual(cloud.fps_applied, fps)

    def test_kcl_mask_lengths_are_rejected_and_all_false_octree_is_honored(self):
        with tempfile.TemporaryDirectory(prefix="review_kcl_") as temporary:
            root = Path(temporary)
            triangles = np.asarray([
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                [[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 0.0, 3.0]],
            ])

            def save(name: str, valid, octree=None) -> Path:
                path = root / name
                values = {
                    "triangles": triangles,
                    "flag_base_type": np.asarray([1, 1], dtype=np.uint8),
                    "prism_valid": np.asarray(valid, dtype=bool),
                }
                if octree is not None:
                    values["prism_in_octree"] = np.asarray(octree, dtype=bool)
                np.savez(path, **values)
                return path

            config = PipelineConfig(units_per_meter=1.0, use_octree_prisms=True)
            with self.assertRaisesRegex(ValueError, "prism_valid"):
                load_kcl_npz(save("short_valid.npz", [True]), config)
            with self.assertRaisesRegex(ValueError, "prism_in_octree"):
                load_kcl_npz(save("short_octree.npz", [True, True], [True]), config)
            mesh = load_kcl_npz(save("all_false.npz", [True, True], [False, False]), config)
            self.assertEqual(len(mesh), 0)
            self.assertEqual(mesh.rejected["not_in_octree"], 2)

            compact = root / "compact_short.npz"
            np.savez(
                compact,
                positions=np.zeros((1, 3)),
                normals=np.eye(3),
                prism_height=np.ones(2),
                prism_pos_i=np.zeros(2, dtype=np.int64),
                prism_fnrm_i=np.zeros(2, dtype=np.int64),
                prism_enrm1_i=np.zeros(2, dtype=np.int64),
                prism_enrm2_i=np.zeros(2, dtype=np.int64),
                prism_enrm3_i=np.zeros(2, dtype=np.int64),
                prism_attr=np.ones(2, dtype=np.int64),
                prism_valid=np.asarray([True]),
            )
            with self.assertRaisesRegex(ValueError, "prism_valid"):
                load_kcl_npz(compact, config)


if __name__ == "__main__":
    unittest.main()
