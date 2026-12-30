"""Command-line entry point for the data-only track pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .config import PipelineConfig
from .normalization import apply_normalization
from .normalization_stats import compute_normalization_stats, dataset_track_directories
from .persistence import FileTransaction, TransactionError
from .pipeline import TrackPipeline
from .writer import DatasetWriter


def _normalize_dataset(
    output_root: str | Path,
    *,
    mode: str,
    track_names=None,
    statistics_root: str | Path | None = None,
) -> dict:
    """Orchestrate read-only statistics collection and selected application."""
    root = Path(output_root)
    if not dataset_track_directories(root, track_names):
        raise ValueError(f"no track outputs found under {root}")
    stats_root = Path(statistics_root) if statistics_root is not None else root
    stats, statistics_tracks = compute_normalization_stats(stats_root, mode=mode)
    return apply_normalization(
        root,
        stats,
        track_names=track_names,
        statistics_root=stats_root,
        statistics_tracks=statistics_tracks,
    )


def _records(path: str | Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _kcl_files(directory: str | Path) -> dict[str, Path]:
    result = {}
    for path in Path(directory).glob("*__course.npz"):
        result[path.name[: -len("__course.npz")]] = path
    return result


def _process_payload(payload: dict) -> dict:
    config = PipelineConfig(**payload["config"])
    result = TrackPipeline(config).compute_track(
        track_name=payload["track"],
        kcl_path=payload["kcl_path"],
        kmp_record=payload["record"],
    )
    return DatasetWriter().write(result, payload["output_dir"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="track_pipeline",
        description="MKW KCL + KMP data pipeline (no rendering)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="process a collection of extracted tracks")
    run.add_argument("--kcl-dir", default="inputs/kcl_output", help="directory containing <track>__course.npz")
    run.add_argument("--kmp", default="inputs/out.jsonl", help="KMP extraction JSONL")
    run.add_argument("--output", default="output/pipeline_output_final", help="data output root")
    run.add_argument("--track", action="append", help="only process this track (repeatable)")
    run.add_argument("--target-length", type=float, default=argparse.SUPPRESS, help="target midline segment length in metres")
    run.add_argument("--units-per-meter", type=float, default=argparse.SUPPRESS, help="raw MKW coordinate units per metre")
    run.add_argument("--density", type=float, default=argparse.SUPPRESS, help="sample density in points/m²")
    run.add_argument("--max-points", type=int, default=argparse.SUPPRESS, help="FPS cap per segment; 0 disables")
    run.add_argument(
        "--fps-candidate-cap", type=int, default=argparse.SUPPRESS,
        help="area-weighted candidate pool cap before FPS; 0 = exact density then FPS",
    )
    run.add_argument(
        "--no-octree-filter", action="store_true", default=argparse.SUPPRESS,
        help="retain valid KCL prisms not referenced by the octree",
    )
    run.add_argument("--start-mode", choices=["kmp", "lap_counter"], default=argparse.SUPPRESS)
    run.add_argument("--canonical-origin", choices=["checkpoint", "segment_centroid"], default=argparse.SUPPRESS)
    run.add_argument("--primary-checkpoint", choices=["before", "nearest"], default=argparse.SUPPRESS)
    run.add_argument("--normalization", choices=["uniform", "per_axis"], default=argparse.SUPPRESS)
    run.add_argument(
        "--normalization-root",
        help="existing dataset root used for global normalization statistics",
    )
    run.add_argument("--reverse-edges", action="store_true", default=argparse.SUPPRESS)
    run.add_argument("--no-reverse-edges", action="store_true")
    run.add_argument(
        "--config-json",
        help="JSON object of PipelineConfig values; explicit CLI options override it",
    )
    run.add_argument("--workers", type=int, default=1, help="parallel tracks (default: sequential)")

    normalize = sub.add_parser("normalize", help="normalize an existing dataset output root")
    normalize.add_argument("--output", default="output/pipeline_output_final", help="dataset output root")
    normalize.add_argument("--mode", choices=["uniform", "per_axis"], default="uniform")
    normalize.add_argument("--track", action="append", help="only rewrite this track (repeatable)")
    normalize.add_argument(
        "--normalization-root",
        help="existing dataset root used for global normalization statistics",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "normalize":
        if args.track and args.normalization_root is None:
            selected = set(args.track)
            root = Path(args.output)
            available = {
                path.name for path in root.iterdir()
                if path.is_dir() and (path / "segments.npz").exists()
            } if root.exists() else set()
            if not available.difference(selected):
                print(
                    "ERROR: subset normalization needs --normalization-root "
                    "pointing to the complete dataset",
                    file=sys.stderr,
                )
                return 2
        try:
            document = _normalize_dataset(
                args.output,
                mode=args.mode,
                track_names=args.track,
                statistics_root=args.normalization_root,
            )
        except (ValueError, OSError, TransactionError) as exc:
            print(f"ERROR normalization: {exc}", file=sys.stderr)
            return 1
        print(
            f"Normalized {len(document['tracks'])} tracks "
            f"({document['point_count']:,} points, mode={document['mode']})"
        )
        print(f"Normalization report: {Path(args.output) / 'normalization.json'}")
        return 0
    if args.command != "run":
        return 2
    config_values = PipelineConfig().to_dict()
    if args.config_json:
        try:
            supplied = json.loads(args.config_json)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--config-json must be valid JSON: {exc}") from exc
        if not isinstance(supplied, dict):
            raise SystemExit("--config-json must contain a JSON object")
        config_values.update(supplied)
    option_fields = {
        "target_length": "target_length_m",
        "units_per_meter": "units_per_meter",
        "density": "sample_density_per_m2",
        "max_points": "max_points",
        "fps_candidate_cap": "fps_candidate_cap",
        "start_mode": "start_mode",
        "canonical_origin": "canonical_origin_mode",
        "primary_checkpoint": "primary_checkpoint_mode",
        "normalization": "normalization_mode",
    }
    for argument, field in option_fields.items():
        if hasattr(args, argument):
            config_values[field] = getattr(args, argument)
    if hasattr(args, "no_octree_filter"):
        config_values["use_octree_prisms"] = not args.no_octree_filter
    if hasattr(args, "reverse_edges") or args.no_reverse_edges:
        config_values["add_reverse_edges"] = not args.no_reverse_edges
    config = PipelineConfig(**config_values)
    config.validate()
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    kcl_files = _kcl_files(args.kcl_dir)
    records = _records(args.kmp)
    selected = set(args.track or [])
    if selected and args.normalization_root is None:
        # A fresh single-track output directory cannot provide dataset-global
        # moments.  Do not silently turn that into per-track normalization.
        # An existing complete output root is a valid statistics source.
        available = {
            path.name for path in output_root.iterdir()
            if path.is_dir() and (path / "segments.npz").exists()
        } if output_root.exists() else set()
        expected = {
            Path(record.get("source", "")).stem for record in records
            if record.get("source")
        }
        if not expected.issubset(available):
            print(
                "ERROR: subset runs need --normalization-root pointing to the "
                "complete existing dataset (or an output root containing all tracks)",
                file=sys.stderr,
            )
            return 2
    payloads = []
    errors = []
    for record in records:
        track = Path(record.get("source", "")).stem
        if selected and track not in selected:
            continue
        if track not in kcl_files:
            errors.append({"track": track, "error": f"missing KCL NPZ in {args.kcl_dir}"})
            continue
        payloads.append({
            "track": track,
            "kcl_path": str(kcl_files[track]),
            "record": record,
            "output_dir": str(output_root / track),
            "config": config.to_dict(),
        })
    if selected:
        found = {p["track"] for p in payloads}
        for track in sorted(selected - found):
            if not any(e["track"] == track for e in errors):
                errors.append({"track": track, "error": "track not found in KMP JSONL"})
    if not payloads:
        print("No tracks to process", file=sys.stderr)
        for error in errors:
            print(error, file=sys.stderr)
        return 2

    summaries = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_process_payload, payload): payload["track"] for payload in payloads}
            for future in as_completed(futures):
                track = futures[future]
                try:
                    summaries.append(future.result())
                except Exception as exc:
                    errors.append({"track": track, "error": f"{type(exc).__name__}: {exc}"})
    else:
        for payload in payloads:
            try:
                summaries.append(_process_payload(payload))
            except Exception as exc:
                errors.append({"track": payload["track"], "error": f"{type(exc).__name__}: {exc}"})
                print(f"ERROR {payload['track']}: {type(exc).__name__}: {exc}", file=sys.stderr)

    summaries.sort(key=lambda s: s["track"])
    for summary in summaries:
        print(
            f"OK {summary['track']}: {summary['segments']} segments, "
            f"{summary['points']:,} points, {summary['empty_segments']} empty"
        )
    for error in errors:
        print(f"ERROR {error['track']}: {error['error']}", file=sys.stderr)

    normalization = None
    successful_tracks = [summary["track"] for summary in summaries]
    if successful_tracks:
        try:
            normalization = _normalize_dataset(
                output_root,
                mode=config.normalization_mode,
                # Application and statistics scopes are intentionally separate.
                track_names=successful_tracks,
                statistics_root=args.normalization_root or output_root,
            )
            for summary in summaries:
                summary["normalized_points"] = True
        except (ValueError, OSError, TransactionError) as exc:
            errors.append({"track": "dataset", "error": f"normalization failed: {exc}"})
            print(f"ERROR normalization: {exc}", file=sys.stderr)

    manifest = {
        "config": config.to_dict(),
        "summaries": summaries,
        "errors": errors,
        "normalization": normalization,
    }
    with FileTransaction(output_root.parent) as transaction:
        staged_root = transaction.stage_directory("manifest")
        (staged_root / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        transaction.add_tree(staged_root, output_root)
        transaction.commit()
    if normalization is not None:
        print(
            f"Normalized {normalization['point_count']:,} points "
            f"(mode={normalization['mode']})"
        )
    print(f"Data manifest: {output_root / 'run_manifest.json'}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
