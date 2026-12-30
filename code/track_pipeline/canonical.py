"""Canonical checkpoint-local coordinate frames for graph nodes.

The data pipeline stores both world points and points transformed into these
frames.  The frame is determined by a checkpoint, not by a segment tangent, so
rotating a whole track does not change the representation of its geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .geometry import edge_length_m, edge_midline, slice_length_m as _slice_length
from .models import CheckpointGraph, PointCloud, Segment, Slice


UP = np.array([0.0, 1.0, 0.0], dtype=np.float64)
EPS = 1e-9


@dataclass
class CanonicalFrame:
    checkpoint_index: int
    origin: np.ndarray
    basis: np.ndarray  # columns: forward, up, lateral
    forward: np.ndarray
    up: np.ndarray
    lateral: np.ndarray
    midpoint_xz: np.ndarray  # checkpoint midpoint (mid_k)
    segment_midpoint_xz: np.ndarray
    selection_distance_m: float
    segment_midpoint_distance_m: float
    segment_length_m: float
    origin_mode: str


def segment_midpoint(graph: CheckpointGraph, segment: Segment) -> tuple[np.ndarray, float]:
    """Return the midline midpoint in XZ and the segment's total length."""
    if not segment.slices:
        return np.asarray(segment.start_mid, dtype=np.float64), 0.0
    lengths = [_slice_length(graph, slice_) for slice_ in segment.slices]
    total = float(sum(lengths))
    if total <= EPS:
        return np.asarray(segment.start_mid, dtype=np.float64), total
    target = total / 2.0
    cursor = 0.0
    for slice_, length in zip(segment.slices, lengths):
        if length <= EPS:
            continue
        edge_length = edge_length_m(graph, slice_.edge)
        if target <= cursor + length + EPS:
            if edge_length <= EPS:
                return np.asarray(segment.start_mid, dtype=np.float64), total
            # Interpolate in edge parameter space, rather than assuming that
            # the midpoint is the average of the segment endpoints.
            t = float(slice_.t_start) + (target - cursor) / edge_length
            a, b = edge_midline(graph, slice_.edge)
            return np.asarray(a + (b - a) * t, dtype=np.float64), total
        cursor += length
    return np.asarray(segment.end_mid, dtype=np.float64), total


def _checkpoint_candidates(graph: CheckpointGraph, segment: Segment) -> list[tuple[int, float]]:
    """Return actual checkpoint-line positions relative to segment start.

    A slice can begin or end part-way along an edge.  Its ``from_cp`` and
    ``to_cp`` checkpoint lines are therefore projected back/forward to t=0/1;
    this is important for partial first and last slices.
    """
    candidates: list[tuple[int, float]] = []
    seen: set[tuple[int, int]] = set()
    cursor = 0.0

    def add(checkpoint: int, distance: float) -> None:
        key = (int(checkpoint), int(round(distance * 1e7)))
        if key not in seen:
            seen.add(key)
            candidates.append((int(checkpoint), float(distance)))

    for slice_ in segment.slices:
        edge_length = edge_length_m(graph, slice_.edge)
        t_start = float(slice_.t_start)
        add(slice_.edge.from_cp, cursor - t_start * edge_length)
        add(slice_.edge.to_cp, cursor + (1.0 - t_start) * edge_length)
        cursor += _slice_length(graph, slice_)
    candidates.sort(key=lambda item: (item[1], item[0]))
    return candidates


def select_primary_checkpoint(
    graph: CheckpointGraph,
    segment: Segment,
    mode: str = "nearest",
) -> tuple[int, float, list[tuple[int, float]]]:
    """Select the checkpoint used for a segment's canonical frame.

    ``before`` implements the requested checkpoint at or just before the
    midpoint.  ``nearest`` is available for the alternative interpretation in
    which the closest boundary on either side is desired; ties go to the
    earlier checkpoint.
    """
    _, total = segment_midpoint(graph, segment)
    midpoint_distance = total / 2.0
    candidates = _checkpoint_candidates(graph, segment)
    if not candidates:
        if not graph.checkpoints:
            raise ValueError("cannot select a primary checkpoint from an empty graph")
        first = min(graph.checkpoints)
        return first, midpoint_distance, [(first, 0.0)]
    if mode == "nearest":
        chosen = min(
            candidates,
            key=lambda item: (abs(item[1] - midpoint_distance), item[1], item[0]),
        )
    else:
        before = [item for item in candidates if item[1] <= midpoint_distance + EPS]
        chosen = before[-1] if before else candidates[0]
    return chosen[0], chosen[1], candidates


def _fallback_lateral(graph: CheckpointGraph, segment: Optional[Segment]) -> np.ndarray:
    tangent = None
    if segment is not None and len(segment.slices):
        a, b = edge_midline(graph, segment.slices[0].edge)
        tangent = b - a
        if np.linalg.norm(segment.end_mid - segment.start_mid) > EPS:
            tangent = segment.end_mid - segment.start_mid
    if tangent is None or np.linalg.norm(tangent) <= EPS:
        tangent = np.array([1.0, 0.0], dtype=np.float64)
    tangent = np.asarray(tangent, dtype=np.float64)
    tangent /= np.linalg.norm(tangent)
    # If forward = up × lateral, then lateral = forward × up.  In XZ this is
    # (-forward_z, forward_x).
    return np.array([-tangent[1], tangent[0]], dtype=np.float64)


def checkpoint_frame(
    graph: CheckpointGraph,
    checkpoint_index: int,
    *,
    segment: Optional[Segment] = None,
    cloud: Optional[PointCloud] = None,
    origin_mode: str = "checkpoint",
    selection_distance_m: float = 0.0,
) -> CanonicalFrame:
    """Build an orthonormal frame from one checkpoint's left/right line."""
    cp = graph.checkpoints[checkpoint_index]
    lateral_xz = np.asarray(cp.right - cp.left, dtype=np.float64)
    if np.linalg.norm(lateral_xz) <= EPS:
        lateral_xz = _fallback_lateral(graph, segment)
    lateral_xz = lateral_xz / np.linalg.norm(lateral_xz)
    lateral = np.array([lateral_xz[0], 0.0, lateral_xz[1]], dtype=np.float64)
    forward = np.cross(UP, lateral)
    forward /= np.linalg.norm(forward)
    # Re-orthogonalize only to remove floating-point roundoff; the formula
    # above already gives forward, up, lateral as a right-handed basis.
    lateral = np.cross(forward, UP)
    lateral /= np.linalg.norm(lateral)
    basis = np.column_stack([forward, UP, lateral])

    if origin_mode == "segment_centroid" and cloud is not None and len(cloud):
        origin = np.asarray(cloud.positions, dtype=np.float64).mean(axis=0)
    else:
        origin = np.array([cp.center[0], 0.0, cp.center[1]], dtype=np.float64)
    segment_midpoint_xz, segment_length = segment_midpoint(graph, segment) if segment is not None else (cp.center, 0.0)
    return CanonicalFrame(
        checkpoint_index=int(checkpoint_index),
        origin=origin,
        basis=basis,
        forward=forward,
        up=UP.copy(),
        lateral=lateral,
        midpoint_xz=np.asarray(cp.center, dtype=np.float64),
        segment_midpoint_xz=np.asarray(segment_midpoint_xz, dtype=np.float64),
        selection_distance_m=float(selection_distance_m),
        segment_midpoint_distance_m=float(segment_length / 2.0),
        segment_length_m=float(segment_length),
        origin_mode=origin_mode,
    )


def canonical_frame_for_segment(
    segment: Segment,
    cloud: Optional[PointCloud],
    graph: CheckpointGraph,
    config=None,
) -> CanonicalFrame:
    """Compute the canonical frame for one segment/node."""
    mode = getattr(config, "primary_checkpoint_mode", "nearest")
    origin_mode = getattr(config, "canonical_origin_mode", "checkpoint")
    checkpoint, distance, _ = select_primary_checkpoint(graph, segment, mode)
    return checkpoint_frame(
        graph,
        checkpoint,
        segment=segment,
        cloud=cloud,
        origin_mode=origin_mode,
        selection_distance_m=distance,
    )


def transform_point(point: np.ndarray, frame: CanonicalFrame) -> np.ndarray:
    """Transform one world XYZ point with ``R^T (p - origin)``."""
    return (np.asarray(point, dtype=np.float64) - frame.origin) @ frame.basis


def transform_points(points: np.ndarray, frame: CanonicalFrame) -> np.ndarray:
    """Transform an ``(N, 3)`` world XYZ array into a canonical frame."""
    return (np.asarray(points, dtype=np.float64) - frame.origin) @ frame.basis


def transform_vector(vector: np.ndarray, frame: CanonicalFrame) -> np.ndarray:
    """Rotate a displacement into a frame without translating its origin."""
    return np.asarray(vector, dtype=np.float64) @ frame.basis


def frame_dict(frame: CanonicalFrame) -> dict:
    """JSON-friendly frame metadata stored beside each segment."""
    return {
        "type": "canonical_checkpoint_local",
        "primary_checkpoint": int(frame.checkpoint_index),
        "origin_mode": frame.origin_mode,
        "origin": frame.origin.tolist(),
        "basis_columns": ["forward", "up", "lateral"],
        "basis": frame.basis.tolist(),
        "forward": frame.forward.tolist(),
        "up": frame.up.tolist(),
        "lateral": frame.lateral.tolist(),
        "checkpoint_midpoint_xz": frame.midpoint_xz.tolist(),
        "segment_midpoint_xz": frame.segment_midpoint_xz.tolist(),
        "primary_checkpoint_position_m": float(frame.selection_distance_m),
        "primary_checkpoint_offset_from_midpoint_m": float(frame.selection_distance_m - frame.segment_midpoint_distance_m),
        "segment_midpoint_distance_m": float(frame.segment_midpoint_distance_m),
        "segment_length_m": float(frame.segment_length_m),
        "world_points_field": "points_world",
    }
