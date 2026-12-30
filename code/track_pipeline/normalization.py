"""Apply precomputed dataset-global normalization statistics.

Statistics are computed read-only by :mod:`track_pipeline.normalization_stats`.
This module only rewrites selected outputs.  Raw canonical and world points
are retained, and source-root/subset scope is explicit in the report.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from .feature_registry import (
    ALL_NODE_FEATURE_BY_NAME,
    DISABLED_NODE_FEATURES,
    LEGACY_NODE_FEATURE_SPECS,
    NODE_FEATURE_SPECS,
    normalize_feature_value,
    ordered_feature_names,
    raw_node_features,
)
from .normalization_stats import NormalizationStats, dataset_track_directories
from .persistence import FileTransaction


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _normalize_graph(directory: Path, stats: NormalizationStats) -> bool:
    """Add normalized graph features while retaining raw metre features.

    New outputs use the reduced registry.  An existing output that explicitly
    declares the old previous-centroid fields keeps that legacy schema so a
    normalization post-pass does not destroy historical data.
    """
    nodes_path = directory / "graph_nodes.jsonl"
    arrays_path = directory / "graph.npz"
    graph_path = directory / "graph.json"
    if not nodes_path.exists() or not arrays_path.exists():
        return False
    nodes = _read_jsonl(nodes_path)
    graph_document = (
        json.loads(graph_path.read_text(encoding="utf-8")) if graph_path.exists() else {}
    )
    declared_names = graph_document.get("feature_names", [])
    legacy = any(name in DISABLED_NODE_FEATURES for name in declared_names)
    if not legacy:
        legacy = any(
            name in DISABLED_NODE_FEATURES
            for node in nodes for name in node.get("features", {})
        )
    specs = LEGACY_NODE_FEATURE_SPECS if legacy else NODE_FEATURE_SPECS
    normalized_vectors = []
    feature_names = list(declared_names) if not nodes and declared_names else None
    for node in nodes:
        raw = raw_node_features(node["features"], include_disabled=legacy)
        node_feature_names = ordered_feature_names(
            raw, specs=specs, include_disabled=legacy
        )
        if feature_names is None:
            feature_names = node_feature_names
        elif node_feature_names != feature_names:
            raise ValueError(f"inconsistent graph feature schema in {directory}")
        normalized = dict(raw)
        for name, value in raw.items():
            spec = ALL_NODE_FEATURE_BY_NAME.get(name)
            if spec is not None:
                normalized[name] = normalize_feature_value(
                    spec,
                    value,
                    scales=stats.scales,
                    scalar_scale=stats.scalar_scale,
                )
        node["features"] = raw
        node["normalized_features"] = normalized
        node["normalized_feature_vector"] = [normalized[name] for name in feature_names]
        normalized_vectors.append([normalized[name] for name in feature_names])
    _write_jsonl(nodes_path, nodes)

    with np.load(arrays_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if not legacy:
        arrays.pop("node_centroid_previous", None)
    width = len(feature_names or [])
    if normalized_vectors:
        arrays["node_features_normalized"] = np.asarray(
            normalized_vectors, dtype=np.float64
        ).reshape(len(nodes), width)
    else:
        arrays["node_features_normalized"] = np.zeros((0, width), dtype=np.float64)
    np.savez_compressed(arrays_path, **arrays)

    if graph_path.exists():
        graph_document["feature_names"] = feature_names or []
        graph_document["normalization"] = {
            "point_field": "points_normalized",
            "status": "complete",
            "mode": stats.mode,
            "scales": stats.scales.tolist(),
            "scalar_scale_m": float(stats.scalar_scale),
            "normalized_feature_names": feature_names or [],
            "frame_semantics": (
                "component-wise in each stored frame; x/y/z use the lap/start frame; "
                "legacy prev_* fields, when present, use the previous-node frame"
            ),
        }
        graph_path.write_text(json.dumps(graph_document, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


def _update_track_metadata(directory: Path, track_document: dict, stats: NormalizationStats) -> None:
    """Keep per-track sidecar metadata in sync with the normalization pass."""
    metadata_path = directory / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["normalization"] = track_document
        if isinstance(metadata.get("graph"), dict):
            metadata["graph"]["normalization"] = {
                "point_field": "points_normalized",
                "status": "complete" if track_document["graph_normalized"] else "unavailable",
                "mode": stats.mode,
                "scales": stats.scales.tolist(),
                "scalar_scale_m": float(stats.scalar_scale),
                "frame_semantics": "component-wise in each stored frame; x/y/z use the lap/start frame; legacy prev_* fields, when present, use the previous-node frame",
            }
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    track_path = directory / "track.json"
    if track_path.exists():
        summary = json.loads(track_path.read_text(encoding="utf-8"))
        summary["normalized_points"] = True
        summary["normalization"] = track_document
        track_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def _update_run_manifest(root: Path, document: dict, applied_tracks: set[str]) -> None:
    path = root / "run_manifest.json"
    if not path.exists():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for summary in manifest.get("summaries", []):
        if summary.get("track") in applied_tracks:
            summary["normalized_points"] = True
    manifest["normalization"] = document
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def apply_normalization(
    output_root: str | Path,
    stats: NormalizationStats,
    *,
    track_names=None,
    statistics_root: str | Path | None = None,
    statistics_tracks: list[str] | None = None,
) -> dict:
    """Apply already-computed statistics to selected output tracks.

    ``track_names`` controls only which output directories are rewritten.  The
    statistics source is supplied by ``compute_normalization_stats``; its root
    and complete track list are carried into the report so a subset application
    cannot silently become per-track normalization.  If omitted, those source
    fields are derived from ``statistics_root`` without reading point arrays.

    All changed files are serialized in a private staging area and published
    in one transaction.  A failure therefore leaves the previous dataset in
    place rather than mixing normalized and unnormalized tracks.
    """
    root = Path(output_root)
    directories = dataset_track_directories(root, track_names)
    if not directories:
        raise ValueError(f"no track outputs found under {root}")

    stats_root = Path(statistics_root) if statistics_root is not None else root
    if statistics_tracks is None:
        statistics_tracks = [
            directory.name for directory in dataset_track_directories(stats_root)
        ]
    if not statistics_tracks:
        raise ValueError(f"no statistics track outputs found under {stats_root}")

    track_entries = []
    with FileTransaction(root.parent) as transaction:
        for index, directory in enumerate(directories):
            staged_track = transaction.stage_directory(f"tracks/{index:06d}")

            # Graph and sidecar files are copied because the existing helpers
            # update them in place.  The large segments array is read from the
            # original and written directly to its staged destination instead.
            if (directory / "graph_nodes.jsonl").exists() and (
                directory / "graph.npz"
            ).exists():
                for name in ("graph_nodes.jsonl", "graph.npz", "graph.json"):
                    source = directory / name
                    if source.exists():
                        shutil.copy2(source, staged_track / name)
            for name in ("metadata.json", "track.json"):
                source = directory / name
                if source.exists():
                    shutil.copy2(source, staged_track / name)

            with np.load(directory / "segments.npz", allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            points = arrays["points"]
            mask = arrays["point_mask"]
            normalized = np.zeros_like(points, dtype=np.float32)
            if mask.any():
                normalized[mask] = (
                    points[mask].astype(np.float64) / stats.scales
                ).astype(np.float32)
            arrays["points_normalized"] = normalized
            np.savez_compressed(staged_track / "segments.npz", **arrays)

            graph_normalized = _normalize_graph(staged_track, stats)
            track_document = {
                "track": directory.name,
                "source_points_field": "points",
                "source_coordinate_frame": "canonical segment-local XYZ",
                "normalized_points_field": "points_normalized",
                "mode": stats.mode,
                "scales": stats.scales.tolist(),
                "scalar_scale_m": float(stats.scalar_scale),
                "statistics_point_count": int(stats.point_count),
                "statistics_uniform_std_m": float(stats.uniform_std),
                "graph_normalized": graph_normalized,
                "statistics_root": str(stats_root),
                "statistics_tracks": statistics_tracks,
            }
            (staged_track / "normalization.json").write_text(
                json.dumps(track_document, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            _update_track_metadata(staged_track, track_document, stats)
            track_entries.append({
                "track": directory.name,
                "segments_file": str(directory / "segments.npz"),
                "normalized_points_field": "points_normalized",
                "graph_normalized": graph_normalized,
                "statistics_root": str(stats_root),
            })
            transaction.add_tree(staged_track, directory)

        document = stats.to_dict()
        document["scope"] = "dataset_statistics_with_selected_track_application"
        document["statistics_root"] = str(stats_root)
        document["statistics_tracks"] = statistics_tracks
        document["applied_tracks"] = [directory.name for directory in directories]
        # ``tracks`` remains the list of outputs rewritten by this invocation;
        # statistics_tracks is the complete source collection used for moments.
        document["tracks"] = track_entries
        staged_root = transaction.stage_directory("root")
        (staged_root / "normalization.json").write_text(
            json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        manifest_source = root / "run_manifest.json"
        if manifest_source.exists():
            shutil.copy2(manifest_source, staged_root / "run_manifest.json")
        _update_run_manifest(
            staged_root, document, {directory.name for directory in directories}
        )
        transaction.add_tree(staged_root, root)
        transaction.commit()
    return document
