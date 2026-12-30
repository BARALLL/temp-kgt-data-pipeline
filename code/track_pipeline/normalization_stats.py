"""Read-only dataset-global normalization statistics computation.

This module computes moments from raw canonical points.  It never writes
normalized arrays or metadata; application is implemented separately in
``normalization.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


EPS = 1e-12


@dataclass
class NormalizationStats:
    mode: str
    point_count: int
    mean_xyz: np.ndarray
    axis_std: np.ndarray
    uniform_std: float
    scales: np.ndarray
    scalar_scale: float
    zero_variance_axes: list[int]

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "formula": "points_normalized = points / scales",
            "centering": "none; scale-only normalization",
            "source_points_field": "points",
            "source_coordinate_frame": "canonical segment-local XYZ; padded values excluded",
            "uniform_std_definition": "population standard deviation over all valid XYZ coordinate values",
            "point_count": int(self.point_count),
            "mean_xyz_m": self.mean_xyz.tolist(),
            "axis_std_m": self.axis_std.tolist(),
            "uniform_std_m": float(self.uniform_std),
            "scales": self.scales.tolist(),
            "scalar_scale_m": float(self.scalar_scale),
            "zero_variance_axes": self.zero_variance_axes,
            "graph_normalization": {
                "spatial_vector_axes": "component-wise scales in each stored frame",
                "frame_semantics": "x/y/z use the lap/start frame; legacy prev_x/prev_y/prev_z fields, when present, use the previous-node frame; new outputs omit them; no world-frame reinterpretation",
                "scalar_spatial_features": "uniform global std",
                "progress_counts_and_flags": "unchanged",
            },
        }


class NormalizationAccumulator:
    """Stable streaming population moments over all valid dataset points.

    Batch Welford updates avoid the cancellation of ``E[x^2] - E[x]^2`` while
    remaining vectorized over each segment's points.
    """

    def __init__(self) -> None:
        self.count = 0
        self.mean = np.zeros(3, dtype=np.float64)
        self.m2 = np.zeros(3, dtype=np.float64)
        self.all_count = 0
        self.all_mean = 0.0
        self.all_m2 = 0.0

    @staticmethod
    def _combine(count_a: int, mean_a: np.ndarray, m2_a: np.ndarray,
                 count_b: int, mean_b: np.ndarray, m2_b: np.ndarray):
        total = count_a + count_b
        if total == 0:
            return 0, np.zeros_like(mean_a), np.zeros_like(m2_a)
        delta = mean_b - mean_a
        mean = mean_a + delta * (count_b / total)
        m2 = m2_a + m2_b + np.square(delta) * (count_a * count_b / total)
        return total, mean, m2

    def update(self, points: np.ndarray) -> None:
        values = np.asarray(points, dtype=np.float64)
        if values.size == 0:
            return
        if values.shape[-1] != 3:
            raise ValueError("normalization points must have an XYZ last dimension")
        values = values.reshape(-1, 3)
        if not np.isfinite(values).all():
            raise ValueError("cannot normalize non-finite points")

        count = len(values)
        batch_mean = values.mean(axis=0)
        batch_m2 = np.square(values - batch_mean).sum(axis=0)
        self.count, self.mean, self.m2 = self._combine(
            self.count, self.mean, self.m2, count, batch_mean, batch_m2
        )

        # Treat all coordinate values as one scalar population for the uniform
        # scale.  This is intentionally different from averaging axis stds.
        flat = values.reshape(-1)
        all_batch_mean = np.asarray(flat.mean(), dtype=np.float64)
        all_batch_m2 = np.asarray(np.square(flat - all_batch_mean).sum(), dtype=np.float64)
        self.all_count, self.all_mean, self.all_m2 = self._combine(
            self.all_count, np.asarray(self.all_mean), np.asarray(self.all_m2),
            flat.size, all_batch_mean, all_batch_m2,
        )
        self.all_mean = float(self.all_mean)
        self.all_m2 = float(self.all_m2)
        self.all_count = int(self.all_count)

    def finalize(self, mode: str) -> NormalizationStats:
        if mode not in {"uniform", "per_axis"}:
            raise ValueError("normalization mode must be 'uniform' or 'per_axis'")
        if self.count == 0:
            raise ValueError("cannot normalize an empty dataset")
        axis_variance = np.maximum(self.m2 / self.count, 0.0)
        axis_std = np.sqrt(axis_variance)
        all_count = self.count * 3
        uniform_variance = max(self.all_m2 / all_count, 0.0)
        uniform_std = float(np.sqrt(uniform_variance))
        zero_variance_axes = [index for index, value in enumerate(axis_std) if value <= EPS]
        if mode == "uniform":
            scale_value = uniform_std if uniform_std > EPS else 1.0
            scales = np.full(3, scale_value, dtype=np.float64)
            scalar_scale = scale_value
        else:
            scales = axis_std.copy()
            scales[scales <= EPS] = 1.0
            scalar_scale = uniform_std if uniform_std > EPS else 1.0
        return NormalizationStats(
            mode=mode,
            point_count=self.count,
            mean_xyz=self.mean.copy(),
            axis_std=axis_std,
            uniform_std=uniform_std,
            scales=scales,
            scalar_scale=scalar_scale,
            zero_variance_axes=zero_variance_axes,
        )


def dataset_track_directories(root: Path, track_names=None) -> list[Path]:
    """Return track directories, optionally restricted to selected names."""
    if track_names is not None:
        selected = set(track_names)
        directories = [root / name for name in sorted(selected)]
        missing = [str(path) for path in directories if not (path / "segments.npz").exists()]
        if missing:
            raise ValueError(f"missing track outputs: {missing}")
        return directories
    if not root.exists():
        return []
    return sorted(
        path for path in root.iterdir()
        if path.is_dir() and (path / "segments.npz").exists()
    )


def compute_normalization_stats(
    statistics_root: str | Path, *, mode: str = "uniform"
) -> tuple[NormalizationStats, list[str]]:
    """Compute dataset-global moments without modifying any output.

    Every track containing ``segments.npz`` under ``statistics_root`` contributes
    raw, unpadded canonical ``points``.  The returned track names describe the
    exact source scope and must be passed to the application pass for metadata.
    """
    root = Path(statistics_root)
    directories = dataset_track_directories(root)
    if not directories:
        raise ValueError(f"no statistics track outputs found under {root}")

    accumulator = NormalizationAccumulator()
    for directory in directories:
        with np.load(directory / "segments.npz", allow_pickle=False) as archive:
            points = archive["points"]
            mask = archive["point_mask"]
            accumulator.update(points[mask])
    return accumulator.finalize(mode), [directory.name for directory in directories]
