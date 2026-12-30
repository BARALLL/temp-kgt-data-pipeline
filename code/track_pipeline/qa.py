"""Repeatable geometric QA for generated track outputs.

Run with ``PYTHONPATH=code python3 -m track_pipeline.qa --output output/pipeline_output_physical_26_fixed``.
The report is written to ``qa_report.json`` in the output directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from contracts.validator import ContractError, load_contract, validate_track_directory

from .feature_registry import (
    ALL_NODE_FEATURE_BY_NAME,
    DISABLED_NODE_FEATURES,
    LEGACY_NODE_FEATURE_SPECS,
    NODE_FEATURE_SPECS,
    normalize_feature_value,
    ordered_feature_names,
    raw_node_features,
)
from .geometry import signed_area_2d

try:
    from shapely.geometry import LineString, Point, Polygon
    from shapely.geometry.polygon import orient
    from shapely.ops import polygonize, unary_union
except Exception:  # pragma: no cover - fallback used when Shapely is absent
    LineString = Point = Polygon = orient = None
    polygonize = unary_union = None


CONTAINMENT_TOLERANCE_M = 5e-4
# Float32 world/local round-trips are normally below 1e-4 m in the retained
# datasets.  Keep a small numerical allowance, but make geometric QA fail when
# frames or bases are actually corrupted rather than reporting only diagnostics.
FRAME_RECONSTRUCTION_TOLERANCE_M = 1e-3
BASIS_TOLERANCE = 1e-5
NORMALIZATION_TOLERANCE = 1e-5


def _slice_polygon(checkpoints: dict, record: dict) -> np.ndarray:
    a = checkpoints[record["from_cp"]]
    b = checkpoints[record["to_cp"]]
    t0, t1 = float(record["t_start"]), float(record["t_end"])

    def interpolate(key: str, t: float) -> np.ndarray:
        return np.asarray(a[key], dtype=np.float64) + (
            np.asarray(b[key], dtype=np.float64) - np.asarray(a[key], dtype=np.float64)
        ) * t

    polygon = np.asarray([
        interpolate("left", t0), interpolate("right", t0),
        interpolate("right", t1), interpolate("left", t1),
    ])
    if signed_area_2d(polygon) < 0:
        polygon = polygon[::-1]
    return polygon


def _point_to_cell_distance(points: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Distance from each XZ point to a polygon's boundary."""
    vertices = np.asarray(cell, dtype=np.float64)
    distances = np.full(len(points), np.inf, dtype=np.float64)
    for i, a in enumerate(vertices):
        b = vertices[(i + 1) % len(vertices)]
        ab = b - a
        denominator = float(np.dot(ab, ab))
        if denominator <= 1e-24:
            distance = np.linalg.norm(points - a, axis=1)
        else:
            t = np.clip(((points - a) @ ab) / denominator, 0.0, 1.0)
            closest = a + t[:, None] * ab
            distance = np.linalg.norm(points - closest, axis=1)
        distances = np.minimum(distances, distance)
    return distances


def _inside_polygon_mask(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Vectorized even-odd ray casting for the dependency-free QA path."""
    points = np.asarray(points, dtype=np.float64)
    polygon = np.asarray(polygon, dtype=np.float64)
    inside = np.zeros(len(points), dtype=bool)
    x = points[:, 0]
    y = points[:, 1]
    for index, a in enumerate(polygon):
        b = polygon[(index + 1) % len(polygon)]
        if abs(float(b[1] - a[1])) <= 1e-15:
            continue
        crosses = (a[1] > y) != (b[1] > y)
        intersection_x = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        inside ^= crosses & (x < intersection_x)
    return inside


def _inside_mask(
    points: np.ndarray, polygons: list, tolerance: float = CONTAINMENT_TOLERANCE_M
) -> tuple[np.ndarray, float]:
    """Return containment and maximum failing distance to a cell, in XZ m.

    Cells are deliberately tested independently.  In particular, do not union
    adjacent slices: GEOS 3.14 can drop a polygon when cells share exactly
    coincident edges.  A small tolerance covers float32 serialization at
    checkpoint edges.
    """
    points = np.asarray(points, dtype=np.float64)
    if not len(points):
        return np.zeros(0, dtype=bool), 0.0
    cells = [np.asarray(cell, dtype=np.float64) for cell in polygons if len(cell) >= 3]
    if not cells:
        return np.zeros(len(points), dtype=bool), float("inf")

    distances = np.full(len(points), np.inf, dtype=np.float64)
    if Point is not None:
        shapely_cells = [orient(Polygon(cell), sign=1.0) for cell in cells]
        for cell in shapely_cells:
            cell_distances = np.asarray(
                [cell.distance(Point(p)) for p in points], dtype=np.float64
            )
            distances = np.minimum(distances, cell_distances)
    else:
        # Dependency-free fallback: ray-cast each cell independently and
        # calculate boundary distances explicitly so outside diagnostics are
        # not silently reported as zero.  Boundary points are accepted by the
        # distance tolerance below, just as they are with Shapely.
        for cell in cells:
            inside_cell = _inside_polygon_mask(points, cell)
            cell_distances = _point_to_cell_distance(points, cell)
            cell_distances[inside_cell] = 0.0
            distances = np.minimum(distances, cell_distances)

    outside = distances > tolerance
    max_outside_distance = (
        float(distances[outside].max(initial=0.0)) if outside.any() else 0.0
    )
    return ~outside, max_outside_distance


def _reference_quad_faces(polygon: np.ndarray) -> list[np.ndarray] | None:
    """Independently split a bow-tie quad into its two bounded faces."""
    p = np.asarray(polygon, dtype=np.float64)
    if len(p) != 4:
        return None
    for i in (0, 1):
        j = (i + 2) % 4
        a, b = p[i], p[(i + 1) % 4]
        c, d = p[j], p[(j + 1) % 4]
        r, s = b - a, d - c
        denominator = float(r[0] * s[1] - r[1] * s[0])
        if abs(denominator) <= 1e-15:
            continue
        ca = c - a
        t = float(ca[0] * s[1] - ca[1] * s[0]) / denominator
        u = float(ca[0] * r[1] - ca[1] * r[0]) / denominator
        if not (1e-10 < t < 1.0 - 1e-10 and 1e-10 < u < 1.0 - 1e-10):
            continue
        intersection = a + t * r
        faces = [np.asarray([a, d, intersection]), np.asarray([b, c, intersection])]
        if all(abs(signed_area_2d(face)) > 1e-12 for face in faces):
            return faces
    return None


def _reference_slice_cells(checkpoints: dict, record: dict) -> tuple[list[np.ndarray], list[str]]:
    """Build QA reference polygons without calling production polygonization.

    Shapely is used only as an independent containment reference when present.
    The NumPy path handles simple polygons by even-odd ray casting and handles
    the bow-tie quad case with a separate intersection split.
    """
    polygon = _slice_polygon(checkpoints, record)
    if Polygon is not None:
        try:
            candidate = Polygon(polygon)
            if candidate.is_valid:
                return [polygon], []
            lines = [LineString([polygon[i], polygon[(i + 1) % len(polygon)]]) for i in range(len(polygon))]
            faces = list(polygonize(unary_union(lines)))
            cells = []
            for face in faces:
                if face.geom_type == "Polygon" and not face.is_empty:
                    cells.append(np.asarray(face.exterior.coords, dtype=np.float64)[:-1])
            if cells:
                return cells, ["self-intersecting slice repaired for independent QA"]
            return [], ["independent QA could not repair self-intersecting slice"]
        except Exception as exc:  # pragma: no cover - defensive library boundary
            return [], [f"independent Shapely QA failed: {type(exc).__name__}: {exc}"]

    faces = _reference_quad_faces(polygon)
    if faces is not None:
        return faces, ["self-intersecting quad split independently for QA"]
    # A simple concave polygon can be ray-cast directly; no triangulation is
    # needed for the reference containment test.
    return [polygon], []


def _check_graph_normalization(directory: Path, normalization_doc: dict) -> tuple[bool | None, float | None, str | None]:
    """Reconcile saved graph features with their declared normalization schema."""
    arrays_path = directory / "graph.npz"
    nodes_path = directory / "graph_nodes.jsonl"
    graph_path = directory / "graph.json"
    graph_document = (
        json.loads(graph_path.read_text(encoding="utf-8")) if graph_path.exists() else {}
    )
    declared_complete = bool(
        normalization_doc.get("graph_normalized")
        or graph_document.get("normalization", {}).get("status") == "complete"
    )
    if not arrays_path.exists() or not nodes_path.exists():
        if declared_complete:
            return False, None, "graph normalization declared complete but graph files are missing"
        return None, None, None
    with np.load(arrays_path, allow_pickle=False) as arrays:
        if "node_features_normalized" not in arrays.files:
            if declared_complete:
                return False, None, "graph normalization declared complete but node_features_normalized is missing"
            return None, None, None
        actual = np.asarray(arrays["node_features_normalized"], dtype=np.float64)
    nodes = [json.loads(line) for line in nodes_path.read_text(encoding="utf-8").splitlines() if line]
    if not nodes:
        return bool(np.isfinite(actual).all()), 0.0 if actual.size == 0 else None, None
    declared_names = graph_document.get("feature_names")
    legacy = bool(
        declared_names
        and any(name in DISABLED_NODE_FEATURES for name in declared_names)
    )
    specs = LEGACY_NODE_FEATURE_SPECS if legacy else NODE_FEATURE_SPECS
    feature_names = list(declared_names) if declared_names else None
    scales = np.asarray(normalization_doc["scales"], dtype=np.float64)
    scalar_scale = float(normalization_doc["scalar_scale_m"])
    expected = []
    for node in nodes:
        raw = raw_node_features(node["features"], include_disabled=legacy)
        node_feature_names = ordered_feature_names(
            raw, specs=specs, include_disabled=legacy
        )
        if feature_names is None:
            feature_names = node_feature_names
        elif node_feature_names != feature_names:
            return False, None, "inconsistent graph feature schema"
        normalized = dict(raw)
        for name, value in raw.items():
            spec = ALL_NODE_FEATURE_BY_NAME.get(name)
            if spec is not None:
                normalized[name] = normalize_feature_value(
                    spec,
                    value,
                    scales=scales,
                    scalar_scale=scalar_scale,
                )
        expected.append([float(normalized[name]) for name in node_feature_names])
    expected_array = np.asarray(expected, dtype=np.float64).reshape(len(nodes), len(feature_names))
    if actual.shape != expected_array.shape:
        return False, None, f"graph normalized shape {actual.shape} != expected {expected_array.shape}"
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected_array).all())
    error = float(np.max(np.abs(actual - expected_array))) if actual.size else 0.0
    return finite, error, None


def _qa_track(directory: Path) -> dict:
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    checkpoints = {int(cp["index"]): cp for cp in metadata["checkpoints"]}
    segments = [json.loads(line) for line in (directory / "segments.jsonl").read_text(encoding="utf-8").splitlines() if line]
    with np.load(directory / "segments.npz", allow_pickle=False) as data:
        required = {
            "points", "points_world", "point_mask", "segment_origins",
            "segment_bases", "segment_lengths_m",
        }
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{directory.name}: missing required arrays: {sorted(missing)}")
        local = data["points"]
        world = data["points_world"]
        mask = data["point_mask"]
        origins = data["segment_origins"]
        bases = data["segment_bases"]
        normalized = data["points_normalized"] if "points_normalized" in data.files else None
        lengths = data["segment_lengths_m"]
        outside_total = 0
        outside_segments = 0
        max_outside_distance = 0.0
        max_frame_error = 0.0
        max_basis_error = 0.0
        frame_shape_valid = bool(
            origins.shape == (len(segments), 3)
            and bases.shape == (len(segments), 3, 3)
        )
        frame_finite = bool(
            frame_shape_valid and np.isfinite(origins).all() and np.isfinite(bases).all()
        )
        frame_values_valid = frame_shape_valid and frame_finite
        containment_warnings: list[str] = []
        for i, segment in enumerate(segments):
            polygons = []
            for slice_record in segment["slices"]:
                cells, warnings = _reference_slice_cells(checkpoints, slice_record)
                polygons.extend(cells)
                containment_warnings.extend(warnings)
            points = world[i][mask[i]][:, [0, 2]].astype(np.float64)
            inside, max_distance = _inside_mask(points, polygons)
            outside_total += int((~inside).sum())
            outside_segments += int((~inside).any())
            max_outside_distance = max(max_outside_distance, max_distance)
            if frame_values_valid:
                w = world[i][mask[i]].astype(np.float64)
                l = local[i][mask[i]].astype(np.float64)
                reconstructed = (w - origins[i]) @ bases[i]
                basis = bases[i]
                basis_error = max(
                    float(np.max(np.abs(basis.T @ basis - np.eye(3)))),
                    abs(float(np.linalg.det(basis)) - 1.0),
                )
                if (
                    not np.isfinite(reconstructed).all()
                    or not np.isfinite(l).all()
                    or not np.isfinite(basis_error)
                ):
                    frame_values_valid = False
                else:
                    if len(l):
                        max_frame_error = max(
                            max_frame_error,
                            float(np.max(np.abs(reconstructed - l))),
                        )
                    max_basis_error = max(max_basis_error, basis_error)
            else:
                frame_values_valid = False
        finite = bool(np.isfinite(world[mask]).all() and np.isfinite(local[mask]).all())
        frame_reconstruction_ok = bool(
            frame_values_valid
            and max_frame_error <= FRAME_RECONSTRUCTION_TOLERANCE_M
        )
        basis_ok = bool(
            frame_values_valid and max_basis_error <= BASIS_TOLERANCE
        )
        normalized_finite = None
        normalization_max_error = None
        normalization_warning = None
        graph_normalized_finite = None
        graph_normalization_max_error = None
        normalization_path = directory / "normalization.json"
        normalization_doc = None
        if normalized is not None:
            if not normalization_path.exists():
                normalization_warning = "points_normalized exists without normalization.json"
            else:
                try:
                    normalization_doc = json.loads(normalization_path.read_text(encoding="utf-8"))
                    scales = np.asarray(normalization_doc["scales"], dtype=np.float64)
                    if scales.shape != (3,) or not np.isfinite(scales).all() or np.any(scales <= 0):
                        raise ValueError("invalid normalization scales")
                    if normalized.shape != local.shape:
                        raise ValueError("points_normalized shape does not match points")
                    expected = local[mask].astype(np.float64) / scales
                    normalized_finite = bool(np.isfinite(normalized[mask]).all())
                    normalization_max_error = (
                        float(np.max(np.abs(expected - normalized[mask]))) if expected.size else 0.0
                    )
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    normalization_warning = f"invalid normalization metadata: {exc}"
        elif normalization_path.exists():
            normalization_warning = "normalization.json exists without points_normalized"
        if normalization_doc is not None:
            try:
                graph_normalized_finite, graph_normalization_max_error, graph_warning = _check_graph_normalization(
                    directory, normalization_doc
                )
                if graph_warning:
                    normalization_warning = graph_warning
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                normalization_warning = f"invalid graph normalization metadata: {exc}"
        return {
            "track": directory.name,
            "segments": len(segments),
            "points": int(mask.sum()),
            "finite": finite,
            "frames_finite": frame_finite,
            "frame_shape_valid": frame_shape_valid,
            "frame_reconstruction_ok": frame_reconstruction_ok,
            "basis_ok": basis_ok,
            "frame_reconstruction_tolerance_m": FRAME_RECONSTRUCTION_TOLERANCE_M,
            "basis_tolerance": BASIS_TOLERANCE,
            "points_normalized": normalized is not None,
            "points_normalized_finite": normalized_finite,
            "points_normalization_max_abs_error": normalization_max_error,
            "graph_normalized_finite": graph_normalized_finite,
            "graph_normalization_max_abs_error": graph_normalization_max_error,
            "normalization_warning": normalization_warning,
            "outside_points": outside_total,
            "outside_segments": outside_segments,
            "max_outside_distance_m": max_outside_distance,
            "containment_tolerance_m": CONTAINMENT_TOLERANCE_M,
            "containment_warnings": containment_warnings,
            "max_frame_reconstruction_error_m": max_frame_error,
            "max_basis_error": max_basis_error,
            "segment_length_min_m": float(lengths.min()) if len(lengths) else 0.0,
            "segment_length_median_m": float(np.median(lengths)) if len(lengths) else 0.0,
            "segment_length_max_m": float(lengths.max()) if len(lengths) else 0.0,
        }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output/pipeline_output_final", help="pipeline output root")
    parser.add_argument(
        "--validate-contract",
        action="store_true",
        help="also validate every track with the neutral output contract",
    )
    parser.add_argument(
        "--require-schema-metadata",
        action="store_true",
        help="require output_schema when --validate-contract is used",
    )
    parser.add_argument(
        "--validate-semantics",
        action="store_true",
        help="also validate physical topology, retained KMP coverage, and race/progress metadata",
    )
    args = parser.parse_args(argv)
    if args.require_schema_metadata and not args.validate_contract:
        parser.error("--require-schema-metadata requires --validate-contract")
    root = Path(args.output)
    tracks = sorted(path for path in root.iterdir() if path.is_dir() and (path / "segments.npz").exists())
    if not tracks:
        parser.error(f"no track outputs found under {root}")
    report = {"tracks": [_qa_track(path) for path in tracks]}
    contract_ok = True
    if args.validate_contract:
        contract = load_contract()
        contract_errors = []
        for path in tracks:
            try:
                validate_track_directory(
                    path,
                    contract,
                    require_schema_metadata=args.require_schema_metadata,
                )
            except ContractError as exc:
                contract_errors.append(str(exc))
        contract_ok = not contract_errors
        report["contract_validation"] = {"ok": contract_ok, "errors": contract_errors}
    semantic_ok = True
    if args.validate_semantics:
        from .semantic_qa import validate_root

        semantic_report = validate_root(root)
        report["semantic_validation"] = semantic_report
        semantic_ok = bool(semantic_report["ok"])
    track_reports = report["tracks"]
    report["total_points"] = sum(track["points"] for track in track_reports)
    report["total_outside_points"] = sum(track["outside_points"] for track in track_reports)
    normalized_tracks = [track["track"] for track in track_reports if track["points_normalized"]]
    report["normalized_tracks"] = normalized_tracks
    report["points_normalized"] = bool(track_reports) and len(normalized_tracks) == len(track_reports)
    report["normalized_point_count"] = sum(
        track["points"] for track in track_reports if track["points_normalized"]
    )
    report["points_normalized_finite"] = all(
        track["points_normalized_finite"] is not False for track in track_reports
    )
    report["graph_normalized_finite"] = all(
        track["graph_normalized_finite"] is not False for track in track_reports
    )
    errors = [
        float(track["points_normalization_max_abs_error"])
        for track in track_reports
        if track["points_normalization_max_abs_error"] is not None
    ] + [
        float(track["graph_normalization_max_abs_error"])
        for track in track_reports
        if track["graph_normalization_max_abs_error"] is not None
    ]
    report["normalization_max_abs_error"] = max(errors, default=0.0)
    report["normalization_warnings"] = [
        {"track": track["track"], "warning": track["normalization_warning"]}
        for track in track_reports if track["normalization_warning"]
    ]
    report["qa_ok"] = bool(
        report["total_outside_points"] == 0
        and all(track["finite"] for track in track_reports)
        and all(track["frames_finite"] for track in track_reports)
        and all(track["frame_reconstruction_ok"] for track in track_reports)
        and all(track["basis_ok"] for track in track_reports)
        and report["points_normalized_finite"]
        and report["graph_normalized_finite"]
        and not report["normalization_warnings"]
        and report["normalization_max_abs_error"] <= NORMALIZATION_TOLERANCE
        and contract_ok
        and semantic_ok
    )
    (root / "qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for track in report["tracks"]:
        print(
            f"{track['track']}: {track['points']:,} points, "
            f"outside={track['outside_points']}, max_frame_error={track['max_frame_reconstruction_error_m']:.3g} m"
        )
    for warning in report["normalization_warnings"]:
        print(f"WARNING {warning['track']}: {warning['warning']}")
    for error in report.get("contract_validation", {}).get("errors", []):
        print(f"CONTRACT ERROR: {error}")
    for track in report.get("semantic_validation", {}).get("tracks", []):
        for error in track["errors"]:
            print(f"SEMANTIC ERROR {track['track']}: {error}")
        for warning in track["warnings"]:
            print(f"SEMANTIC WARNING {track['track']}: {warning}")
    print(f"QA report: {root / 'qa_report.json'}")
    return 0 if report["qa_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
