#!/usr/bin/env python3
"""Measure legacy vs optimized compute_track on real tracks, with exact checks.

Run from /home/user with:
    PYTHONPATH=code:. python3 profiling/kernels/benchmark_optimized.py --repeat 2
The script writes profiling/results/optimized_benchmark.json and prints a table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from track_pipeline import clipping as mc
from track_pipeline import sampling as ms
from track_pipeline.config import PipelineConfig
from track_pipeline.pipeline import TrackPipeline
from verify_optimizations import _compare_results, _records


TRACKS = [
    "Lava_Rampage", "Comet_Starway", "Marble_Towers",
    "Sunrise_Slopes", "The_Rabbit_Hole",
]


def _warm_kernels() -> None:
    """Compile JIT kernels before timing so cold compilation is not hidden."""
    points = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [2.0, 0.0, 1.0],
    ])
    for implementation in ("legacy", "fused", "pruned"):
        ms.farthest_point_sample_indices(points, 3, implementation=implementation)
    tri = np.array([[[-1.0, 0.0, -1.0], [2.0, 0.0, -1.0], [0.5, 5.0, 2.0]]])
    cell = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    arrays = mc._prepare_clip_cells([cell])
    args = (
        np.ascontiguousarray(tri), np.array([0], dtype=np.int64),
        np.array([0], dtype=np.uint8), *arrays, 1e-7, 0.0,
    )
    mc._clip_slice_scalar(*args)
    if mc._clip_slice_kernel is not None:
        mc._clip_slice_kernel(*args)


def _run(track: str, record: dict, clip: str, fps: str):
    os.environ["TRACK_PIPELINE_CLIP"] = clip
    os.environ["TRACK_PIPELINE_FPS"] = fps
    timings = defaultdict(float)
    original_get_result = mc.SliceClipper.get_result
    original_fps = ms.farthest_point_sample_indices

    def timed_get_result(self, slice_, implementation=None):
        start = time.perf_counter()
        try:
            return original_get_result(self, slice_, implementation)
        finally:
            timings["clipping"] += time.perf_counter() - start

    def timed_fps(points, k, metric="xyz", implementation=None):
        start = time.perf_counter()
        try:
            return original_fps(points, k, metric, implementation)
        finally:
            timings["fps"] += time.perf_counter() - start

    mc.SliceClipper.get_result = timed_get_result
    ms.farthest_point_sample_indices = timed_fps
    start = time.perf_counter()
    try:
        result = TrackPipeline(PipelineConfig()).compute_track(
            track, ROOT / "inputs" / "kcl_output_26" / f"{track}__course.npz", record
        )
        timings["total"] = time.perf_counter() - start
    finally:
        mc.SliceClipper.get_result = original_get_result
        ms.farthest_point_sample_indices = original_fps
    return result, dict(timings)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", nargs="*", default=TRACKS)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", default=str(ROOT / "profiling" / "results" / "optimized_benchmark.json"))
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    records = _records()
    _warm_kernels()
    old_clip = os.environ.get("TRACK_PIPELINE_CLIP")
    old_fps = os.environ.get("TRACK_PIPELINE_FPS")
    rows = []
    try:
        for track in args.tracks:
            record = records[track]
            for repeat in range(args.repeat):
                legacy, legacy_times = _run(track, record, "legacy", "legacy")
                fast, fast_times = _run(track, record, "numba", "pruned")
                report = _compare_results(legacy, fast, 0.0)
                if report["errors"]:
                    raise RuntimeError(f"{track} mismatch: {report['errors'][:5]}")
                row = {
                    "track": track,
                    "repeat": repeat + 1,
                    "legacy_seconds": legacy_times["total"],
                    "optimized_seconds": fast_times["total"],
                    "speedup": legacy_times["total"] / fast_times["total"],
                    "legacy_clipping_seconds": legacy_times.get("clipping", 0.0),
                    "optimized_clipping_seconds": fast_times.get("clipping", 0.0),
                    "legacy_fps_seconds": legacy_times.get("fps", 0.0),
                    "optimized_fps_seconds": fast_times.get("fps", 0.0),
                    "exact": True,
                    "points": int(sum(len(c) for c in fast.point_clouds)),
                }
                rows.append(row)
                print(
                    f"{track:30s} repeat={repeat + 1} "
                    f"legacy={row['legacy_seconds']:.3f}s optimized={row['optimized_seconds']:.3f}s "
                    f"speedup={row['speedup']:.2f}x exact=yes", flush=True
                )
                del legacy, fast
    finally:
        if old_clip is None:
            os.environ.pop("TRACK_PIPELINE_CLIP", None)
        else:
            os.environ["TRACK_PIPELINE_CLIP"] = old_clip
        if old_fps is None:
            os.environ.pop("TRACK_PIPELINE_FPS", None)
        else:
            os.environ["TRACK_PIPELINE_FPS"] = old_fps
    payload = {"rows": rows, "tracks": args.tracks, "repeat": args.repeat}
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")
    for track in args.tracks:
        selected = [r for r in rows if r["track"] == track]
        if not selected:
            continue
        legacy = sum(r["legacy_seconds"] for r in selected) / len(selected)
        fast = sum(r["optimized_seconds"] for r in selected) / len(selected)
        print(f"MEAN {track:30s} legacy={legacy:.3f}s optimized={fast:.3f}s speedup={legacy / fast:.2f}x")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
