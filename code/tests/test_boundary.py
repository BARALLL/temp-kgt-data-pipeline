"""Regression tests for the data/visualization package boundary."""

from __future__ import annotations

import ast
import unittest
from dataclasses import fields
from pathlib import Path

import track_pipeline
from track_pipeline.config import PipelineConfig


class DataBoundaryTests(unittest.TestCase):
    def test_pipeline_config_has_no_display_flags(self) -> None:
        names = {field.name for field in fields(PipelineConfig)}
        self.assertTrue(names.isdisjoint({
            "make_html", "make_png", "make_interactive_html",
            "max_preview_triangles", "max_preview_points",
        }))

    def test_data_modules_do_not_import_visualization(self) -> None:
        package = Path(track_pipeline.__file__).resolve().parent
        for path in package.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    imported = [node.module or ""]
                else:
                    continue
                for module in imported:
                    self.assertFalse(
                        module == "visualization" or module.startswith("visualization.")
                        or module.endswith(".visualize") or module == "visualize",
                        f"{path.name} imports visualization module {module}",
                    )


if __name__ == "__main__":
    unittest.main()
