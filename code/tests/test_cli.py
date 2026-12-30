import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from track_pipeline import cli


class CliNormalizationScopeTests(unittest.TestCase):
    def test_subset_run_applies_only_selected_track_but_uses_source_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kcl = root / "kcl"
            kcl.mkdir()
            for name in ("A", "B"):
                (kcl / f"{name}__course.npz").write_bytes(b"")
            kmp = root / "out.jsonl"
            kmp.write_text(
                "\n".join(json.dumps({"source": f"/tracks/{name}.szs"}) for name in ("A", "B")) + "\n",
                encoding="utf-8",
            )
            output = root / "output"
            for name in ("A", "B"):
                (output / name).mkdir(parents=True)
                (output / name / "segments.npz").write_bytes(b"placeholder")

            summary = {
                "track": "A", "segments": 1, "points": 1, "empty_segments": 0,
            }
            normalization = {"point_count": 2, "mode": "uniform", "tracks": []}
            stats = object()
            with patch.object(cli, "_process_payload", return_value=summary) as process, patch.object(
                cli, "compute_normalization_stats", return_value=(stats, ["A", "B"])
            ) as compute, patch.object(
                cli, "apply_normalization", return_value=normalization
            ) as apply:
                result = cli.main([
                    "run", "--track", "A", "--kcl-dir", str(kcl), "--kmp", str(kmp),
                    "--output", str(output),
                ])
            self.assertEqual(result, 0)
            process.assert_called_once()
            compute.assert_called_once_with(output, mode="uniform")
            self.assertIs(apply.call_args.args[1], stats)
            kwargs = apply.call_args.kwargs
            self.assertEqual(kwargs["track_names"], ["A"])
            self.assertEqual(kwargs["statistics_root"], output)
            self.assertEqual(kwargs["statistics_tracks"], ["A", "B"])

    def test_fresh_subset_without_source_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kcl = root / "kcl"
            kcl.mkdir()
            (kcl / "A__course.npz").write_bytes(b"")
            (kcl / "B__course.npz").write_bytes(b"")
            kmp = root / "out.jsonl"
            kmp.write_text(
                "\n".join(json.dumps({"source": f"/tracks/{name}.szs"}) for name in ("A", "B")) + "\n",
                encoding="utf-8",
            )
            with patch.object(cli, "_process_payload") as process:
                result = cli.main([
                    "run", "--track", "A", "--kcl-dir", str(kcl), "--kmp", str(kmp),
                    "--output", str(root / "fresh"),
                ])
            self.assertEqual(result, 2)
            process.assert_not_called()


if __name__ == "__main__":
    unittest.main()
