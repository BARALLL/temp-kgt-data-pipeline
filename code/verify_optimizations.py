#!/usr/bin/env python3
"""Verify optimized FPS/clipping kernels agree with the preserved legacy code.

Examples::

    PYTHONPATH=code:. python3 code/verify_optimizations.py --tracks Comet_Starway Sunrise_Slopes
    PYTHONPATH=code:. python3 code/verify_optimizations.py --all
    PYTHONPATH=code:. python3 code/verify_optimizations.py --fps-only

The script runs the complete in-memory pipeline twice per track, once with
TRACK_PIPELINE_CLIP=legacy TRACK_PIPELINE_FPS=legacy and once with the
optimized kernels, then compares every clipped piece, point cloud, and graph
array.  ``--write-dirs`` additionally writes both full dataset outputs and
compares all serialized files.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline
from track_pipeline.writer import DatasetWriter


def _records() -> dict[str, dict]:
    path = ROOT / "inputs" / "out_26.jsonl"
    return {
        Path(json.loads(line)["source"]).stem: json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _run(track: str, record: dict, clip: str, fps: str, write_dir: Path | None = None):
    os.environ["TRACK_PIPELINE_CLIP"] = clip
    os.environ["TRACK_PIPELINE_FPS"] = fps
    kcl = ROOT / "inputs" / "kcl_output_26" / f"{track}__course.npz"
    result = TrackPipeline(PipelineConfig()).compute_track(track, kcl, record)
    if write_dir is not None:
        DatasetWriter().write(result, write_dir)
    return result


def _numeric_array_equal(a: np.ndarray, b: np.ndarray, atol: float) -> bool:
    """Compare numeric arrays exactly by default, or with an explicit tolerance."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if atol == 0.0:
        return bool(np.array_equal(a, b, equal_nan=True))
    if np.issubdtype(a.dtype, np.floating):
        return bool(np.allclose(a, b, atol=atol, rtol=atol, equal_nan=True))
    return bool(np.array_equal(a, b, equal_nan=True))


def _compare_results(legacy, fast, atol: float) -> dict:
    report = {"max_clip_vertex_diff": 0.0, "max_point_diff": 0.0, "errors": []}

    def err(msg: str) -> None:
        if len(report["errors"]) < 20:
            report["errors"].append(msg)

    if len(legacy.segments) != len(fast.segments):
        err(f"segment count {len(legacy.segments)} vs {len(fast.segments)}")
    if len(legacy.point_clouds) != len(fast.point_clouds):
        err(f"point cloud count {len(legacy.point_clouds)} vs {len(fast.point_clouds)}")
    if legacy.graph.warnings != fast.graph.warnings:
        err(f"warnings differ: {legacy.graph.warnings} vs {fast.graph.warnings}")

    for i, (a, b) in enumerate(zip(legacy.clipping_results, fast.clipping_results)):
        if len(a) != len(b):
            err(f"clipping slice {i}: result count {len(a)} vs {len(b)}")
            continue
        for j, (ra, rb) in enumerate(zip(a, b)):
            if len(ra.pieces) != len(rb.pieces):
                err(f"clipping slice {i}/{j}: piece count {len(ra.pieces)} vs {len(rb.pieces)}")
                continue
            if ra.warnings != rb.warnings:
                err(f"clipping slice {i}/{j}: warnings differ")
            for k, (pa, pb) in enumerate(zip(ra.pieces, rb.pieces)):
                if pa.source_index != pb.source_index or pa.collision_type != pb.collision_type:
                    err(f"clipping piece {i}/{j}/{k}: source/collision mismatch")
                same = _numeric_array_equal(pa.vertices, pb.vertices, atol)
                if same:
                    diff = 0.0
                else:
                    with np.errstate(invalid="ignore"):
                        diff = float(np.nanmax(np.abs(pa.vertices - pb.vertices)))
                    if not np.isfinite(diff):
                        diff = float("inf")
                report["max_clip_vertex_diff"] = max(report["max_clip_vertex_diff"], diff)
                if not same:
                    err(f"clipping piece {i}/{j}/{k}: vertex diff {diff}")

    for i, (a, b) in enumerate(zip(legacy.point_clouds, fast.point_clouds)):
        for field in ("positions", "collision_types", "source_triangles"):
            va, vb = getattr(a, field), getattr(b, field)
            if va.shape != vb.shape:
                err(f"cloud {i} {field}: shape {va.shape} vs {vb.shape}")
                continue
            if not _numeric_array_equal(va, vb, atol):
                if field != "positions":
                    err(f"cloud {i} {field}: values differ")
                else:
                    if len(va) == 0:
                        diff = 0.0
                    else:
                        with np.errstate(invalid="ignore"):
                            diff = float(np.nanmax(np.abs(va - vb)))
                        if not np.isfinite(diff):
                            diff = float("inf")
                    report["max_point_diff"] = max(report["max_point_diff"], diff)
                    err(f"cloud {i} positions: diff {diff}")
        for field in ("area_m2", "expected_points", "candidate_points", "fps_applied",
                      "candidate_cap_applied"):
            if getattr(a, field) != getattr(b, field):
                err(f"cloud {i} {field}: {getattr(a, field)} vs {getattr(b, field)}")

    # Graph structural equality (node/edge counts and physical flags)
    ga, gb = legacy.assembly.graph, fast.assembly.graph
    for key in ("nodes", "edges"):
        if len(ga.get(key, [])) != len(gb.get(key, [])):
            err(f"graph {key} count differs")
    physical_a = ga.get("physical", {})
    physical_b = gb.get("physical", {})
    for key in ("empty_geometry_segment_count", "sampled_kmp_edge_count",
                "empty_geometry_kmp_edges"):
        if physical_a.get(key) != physical_b.get(key):
            err(f"graph physical.{key} differs")
    return report


def _compare_output_dirs(a: Path, b: Path, atol: float) -> list[str]:
    errors = []
    files_a = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    if files_a != files_b:
        return [f"file lists differ: {set(files_a) ^ set(files_b)}"]
    for rel in files_a:
        pa, pb = a / rel, b / rel
        if rel.suffix == ".npz":
            with np.load(pa, allow_pickle=False) as za, np.load(pb, allow_pickle=False) as zb:
                if set(za.files) != set(zb.files):
                    errors.append(f"{rel}: NPZ keys differ")
                    continue
                for key in za.files:
                    va, vb = za[key], zb[key]
                    if va.shape != vb.shape or va.dtype != vb.dtype:
                        errors.append(f"{rel}:{key}: shape/dtype differs")
                    elif not _numeric_array_equal(va, vb, atol):
                        errors.append(f"{rel}:{key}: numeric mismatch")
        elif rel.suffix in (".json", ".jsonl"):
            if pa.read_bytes() != pb.read_bytes():
                # JSON may contain float rounding noise; check parsed equality first.
                if rel.suffix == ".jsonl":
                    la = [json.loads(x) for x in pa.read_text().splitlines() if x.strip()]
                    lb = [json.loads(x) for x in pb.read_text().splitlines() if x.strip()]
                    if la != lb:
                        errors.append(f"{rel}: JSONL differs")
                else:
                    ja, jb = json.loads(pa.read_text()), json.loads(pb.read_text())
                    # output_dir legitimately differs between the two roots.
                    if isinstance(ja, dict) and isinstance(jb, dict):
                        ja.pop("output_dir", None)
                        jb.pop("output_dir", None)
                    if ja != jb:
                        errors.append(f"{rel}: JSON differs")
        elif pa.read_bytes() != pb.read_bytes():
            errors.append(f"{rel}: bytes differ")
    return errors


def _fps_only(records: dict[str, dict], atol: float) -> int:
    import track_pipeline.sampling as ms

    captured = []
    original = ms.farthest_point_sample_indices

    def capture(points, k, metric="xyz", implementation=None):
        captured.append((np.array(points, copy=True), k, metric))
        return original(points, k, metric, implementation)

    os.environ["TRACK_PIPELINE_FPS"] = "pruned"
    ms.farthest_point_sample_indices = capture
    for track in sorted(records):
        _run(track, records[track], "numba", "pruned")
    ms.farthest_point_sample_indices = original
    print(f"Captured {len(captured)} real FPS calls", flush=True)

    bad = 0
    for points, k, metric in captured:
        # Compare through the public API so the xz projection and all fallback
        # rules are exercised exactly as they are in the pipeline.
        ref = ms.farthest_point_sample_indices(
            points, int(k), metric=metric, implementation="legacy"
        )
        for implementation in ("fused", "pruned"):
            got = ms.farthest_point_sample_indices(
                points, int(k), metric=metric, implementation=implementation
            )
            if not np.array_equal(ref, got):
                bad += 1
    print(f"FPS exact index comparison: {len(captured) * 2} checks, {bad} mismatches")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracks", nargs="*", help="track stems to compare (default: a few representatives)")
    ap.add_argument("--all", action="store_true", help="compare all 26 tracks")
    ap.add_argument("--fps-only", action="store_true", help="verify FPS on all captured real calls")
    ap.add_argument("--write-dirs", nargs=2, metavar=("LEGACY_DIR", "FAST_DIR"),
                    help="also write complete outputs to both directories and compare files")
    ap.add_argument(
        "--atol", type=float, default=0.0,
        help="numeric tolerance (default: exact equality, including NaN equality)",
    )
    args = ap.parse_args(argv)

    records = _records()
    if args.fps_only:
        return _fps_only(records, args.atol)

    tracks = sorted(records) if args.all else (args.tracks or [
        "Lava_Rampage", "Comet_Starway", "Marble_Towers", "Sunrise_Slopes", "The_Rabbit_Hole"
    ])
    legacy_dir = Path(args.write_dirs[0]) if args.write_dirs else None
    fast_dir = Path(args.write_dirs[1]) if args.write_dirs else None

    failed = 0
    for track in tracks:
        legacy = _run(track, records[track], "legacy", "legacy",
                      legacy_dir / track if legacy_dir else None)
        fast = _run(track, records[track], "numba", "pruned",
                    fast_dir / track if fast_dir else None)
        report = _compare_results(legacy, fast, args.atol)
        status = "OK" if not report["errors"] else "MISMATCH"
        print(f"{status:8s} {track:30s} clip_diff={report['max_clip_vertex_diff']:.3e} "
              f"point_diff={report['max_point_diff']:.3e} errors={len(report['errors'])}", flush=True)
        for e in report["errors"][:5]:
            print("   ", e)
        io_errors = []
        if legacy_dir:
            io_errors = _compare_output_dirs(legacy_dir / track, fast_dir / track, args.atol)
            for e in io_errors[:5]:
                print("    IO", e)
        # A track is either exact/within tolerance or failed; IO failures are
        # part of that same track result, not an additional track failure.
        failed += bool(report["errors"] or io_errors)
        del legacy, fast
    print(f"Compared {len(tracks)} tracks: {len(tracks) - failed} exact/within tolerance, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
