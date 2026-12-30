"""Contract tests for computation/output separation and schema versioning."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from contracts.validator import (
    ContractError,
    contract_metadata,
    load_contract,
    validate_track_directory,
)
from track_pipeline import DatasetWriter, PipelineConfig, TrackPipeline, TrackResult
from track_pipeline.semantic_qa import validate_track_semantics


def _synthetic_inputs(root: Path) -> tuple[Path, dict]:
    """Create a tiny full-KCL NPZ and a three-checkpoint lap record."""
    kcl_path = root / "Synthetic__course.npz"
    np.savez(
        kcl_path,
        triangles=np.asarray(
            [[[0.0, 0.0, -10.0], [30.0, 0.0, -10.0], [0.0, 0.0, 30.0]]],
            dtype=np.float64,
        ),
        flag_base_type=np.asarray([12], dtype=np.uint8),
        prism_valid=np.asarray([True], dtype=bool),
    )
    checkpoints = [
        (0, [0.0, -5.0], [0.0, 5.0], 2, 1, "lap_counter", 0),
        (1, [10.0, -5.0], [10.0, 5.0], 0, 2, "regular", 0xFF),
        (2, [20.0, -5.0], [20.0, 5.0], 1, 0, "regular", 0xFF),
    ]
    record = {
        "source": "/tracks/Synthetic.szs",
        "checkpoints": [
            {
                "index": index,
                "left": left,
                "right": right,
                "prev": prev,
                "next": next_,
                "group": 0,
                "type": kind,
                "type_raw": type_raw,
            }
            for index, left, right, prev, next_, kind, type_raw in checkpoints
        ],
        "checkpoint_groups": [
            {
                "index": 0,
                "checkpoints": [0, 1, 2, 0],
                "prev_groups": [],
                "next_groups": [],
            }
        ],
        "start_points": [],
    }
    return kcl_path, record


def _config() -> PipelineConfig:
    return PipelineConfig(
        units_per_meter=1.0,
        target_length_m=12.0,
        sample_density_per_m2=0.1,
        max_points=0,
        fps_candidate_cap=0,
        use_octree_prisms=False,
    )


class OutputModularityTests(unittest.TestCase):
    def test_compute_is_io_free_and_writer_satisfies_neutral_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kcl_path, record = _synthetic_inputs(root)
            pipeline = TrackPipeline(_config())
            before = set(root.iterdir())
            result = pipeline.compute_track("Synthetic", kcl_path, record)
            self.assertIsInstance(result, TrackResult)
            self.assertEqual(set(root.iterdir()), before, "compute_track wrote files")

            output = root / "written"
            summary = DatasetWriter().write(result, output)
            self.assertEqual(summary["track"], "Synthetic")
            self.assertEqual(summary["output_dir"], str(output))
            segment_records = [
                json.loads(line)
                for line in (output / "segments.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            expected_cells = [
                np.asarray(cell, dtype=np.float64).tolist()
                for cell in result.clipping_results[0][0].cells
            ]
            self.assertEqual(segment_records[0]["slices"][0]["cells"], expected_cells)

            contract = load_contract()
            report = validate_track_directory(
                output, contract, require_schema_metadata=True
            )
            self.assertEqual(report["status"], "valid")
            metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
            track = json.loads((output / "track.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["output_schema"], contract_metadata(contract))
            self.assertEqual(track["output_schema"], contract_metadata(contract))

    def test_semantic_qa_rejects_relabelled_looping_progress(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kcl_path, record = _synthetic_inputs(root)
            output = root / "written"
            DatasetWriter().write(
                TrackPipeline(_config()).compute_track("Synthetic", kcl_path, record),
                output,
            )
            report = validate_track_semantics(output)
            self.assertTrue(report["ok"], report["errors"])
            graph = json.loads((output / "graph.json").read_text(encoding="utf-8"))
            self.assertEqual(graph["race"]["progress_schema_version"], 1)

            route_path = output / "graph_routes.jsonl"
            routes = [
                json.loads(line)
                for line in route_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            metadata_path = output / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            # Make the tampering internally consistent: linear values, kinds,
            # and null lap normalization in both route representations.  QA
            # must still use the race's lap-counter semantics and reject it.
            for route in routes:
                route["progress_mode"] = "linear"
                route["progress_warning"] = None
                route["lap_cycle_length_m"] = None
                route["lap_progress_origin_distance_m"] = None
                route["approach_progress_length_m"] = None
                for entry in route["nodes"]:
                    entry["progress"] = entry["mid_distance_m"] / route["total_length_m"]
                    entry["progress_kind"] = "linear"
            for route in metadata["routes"]:
                route["progress_mode"] = "linear"
                route["progress_warning"] = None
                route["lap_cycle_length_m"] = None
                route["lap_progress_origin_distance_m"] = None
                route["approach_progress_length_m"] = None
            route_path.write_text(
                "".join(json.dumps(route) + "\n" for route in routes),
                encoding="utf-8",
            )
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            report = validate_track_semantics(output)
            self.assertFalse(report["ok"])
            self.assertTrue(
                any("does not match race/route semantics" in error for error in report["errors"]),
                report["errors"],
            )

    def test_neutral_validator_does_not_import_pipeline(self):
        workspace = Path(__file__).resolve().parents[2]
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(workspace)
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import contracts.validator; "
                "assert not any(name == 'track_pipeline' or name.startswith('track_pipeline.') "
                "for name in sys.modules)",
            ],
            cwd=workspace,
            env=environment,
            check=True,
        )

    def test_validator_reports_missing_required_content(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "incomplete"
            output.mkdir()
            np.savez(output / "segments.npz", points=np.zeros((1, 1, 3)))
            (output / "segments.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ContractError) as raised:
                validate_track_directory(output)
            message = str(raised.exception)
            self.assertIn("missing required file", message)
            self.assertIn("missing arrays", message)
            self.assertIn("missing fields", message)


if __name__ == "__main__":
    unittest.main()
