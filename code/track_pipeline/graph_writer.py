"""Serialization for an assembled track graph.

Active assembly lives in :mod:`track_pipeline.physical_graph`, while the legacy
compatibility assembler remains in :mod:`track_pipeline.graph`.  Both use the
neutral result types in :mod:`track_pipeline.assembly`.  This module owns only
JSONL records, graph summary JSON, and compact numeric NPZ arrays; numeric
feature arrays are generated from ``feature_registry.py`` declarations.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .canonical import frame_dict
from .feature_registry import edge_feature_array, node_feature_array


def write_graph_outputs(output_dir: str | Path, assembly) -> None:
    """Write graph JSONL records, summary JSON, and compact numeric arrays."""
    directory = Path(output_dir)
    for filename, records in (
        ("graph_nodes.jsonl", assembly.nodes),
        ("graph_routes.jsonl", assembly.routes),
        ("graph_edges.jsonl", assembly.edges),
    ):
        with (directory / filename).open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    graph_document = dict(assembly.graph)
    graph_document["start_finish_frame"] = (
        frame_dict(assembly.start_frame) if assembly.start_frame is not None else None
    )
    (directory / "graph.json").write_text(
        json.dumps(graph_document, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    arrays = {
        "node_ids": np.asarray([node["node_id"] for node in assembly.nodes], dtype=np.int32),
        "node_progress": node_feature_array(assembly.nodes, "node_progress"),
        "node_centroid_world": np.asarray([node["centroid_world"] for node in assembly.nodes], dtype=np.float64).reshape(-1, 3),
        "node_centroid_start": node_feature_array(assembly.nodes, "node_centroid_start"),
        "node_segment_length_m": node_feature_array(assembly.nodes, "node_segment_length_m"),
        "node_quad_width_m": node_feature_array(assembly.nodes, "node_quad_width_m"),
        "node_item_box_count": node_feature_array(assembly.nodes, "node_item_box_count"),
        "node_is_split": node_feature_array(assembly.nodes, "node_is_split"),
        "node_is_merge": node_feature_array(assembly.nodes, "node_is_merge"),
        "node_previous_id": np.asarray([-1 if node["previous_node"] is None else node["previous_node"] for node in assembly.nodes], dtype=np.int32),
        "edge_ids": edge_feature_array(assembly.edges, "edge_ids"),
        "edge_source": edge_feature_array(assembly.edges, "edge_source"),
        "edge_target": edge_feature_array(assembly.edges, "edge_target"),
        "edge_delta": edge_feature_array(assembly.edges, "edge_delta"),
        "edge_delta_progress": edge_feature_array(assembly.edges, "edge_delta_progress"),
        "edge_is_reverse": edge_feature_array(assembly.edges, "edge_is_reverse"),
        "edge_is_cycle": edge_feature_array(assembly.edges, "edge_is_cycle"),
        "edge_split_flag": edge_feature_array(assembly.edges, "edge_split_flag"),
        "edge_merge_flag": edge_feature_array(assembly.edges, "edge_merge_flag"),
    }
    np.savez_compressed(directory / "graph.npz", **arrays)
