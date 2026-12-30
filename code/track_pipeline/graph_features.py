"""Feature and geometric helpers for graph assembly."""

from __future__ import annotations

import numpy as np

from .canonical import segment_midpoint
from .feature_registry import FEATURE_NAMES
from .geometry import (
    cut_line,
    edge_length_m,
    polygon_cells_2d,
    slice_length_m as _slice_length,
    slice_polygon,
)
from .models import CheckpointGraph, PointCloud, Segment


EPS = 1e-8
_WIDTH_NODES, _WIDTH_WEIGHTS = np.polynomial.legendre.leggauss(8)


def _segment_centroid(
    graph: CheckpointGraph,
    segment: Segment,
    cloud: PointCloud,
) -> np.ndarray:
    if len(cloud):
        return np.asarray(cloud.positions, dtype=np.float64).mean(axis=0)
    midpoint, _ = segment_midpoint(graph, segment)
    height = 0.0
    if graph.start_points:
        height = float(graph.start_points[0].get("position", [0.0, 0.0, 0.0])[1])
    return np.array([midpoint[0], height, midpoint[1]], dtype=np.float64)


def _quad_width(graph: CheckpointGraph, segment: Segment) -> float:
    """Length-weighted average of actual interpolated cut-line widths.

    Width is the norm of the interpolated right-minus-left vector, not a linear
    interpolation of endpoint widths (those differ for non-parallel lines).
    Gauss–Legendre quadrature integrates that norm along each slice.
    """
    weighted = 0.0
    total = 0.0
    for slice_ in segment.slices:
        length = _slice_length(graph, slice_)
        if length <= EPS:
            continue
        start = float(slice_.t_start)
        end = float(slice_.t_end)
        edge_length = edge_length_m(graph, slice_.edge)
        integral = 0.0
        for node, weight in zip(_WIDTH_NODES, _WIDTH_WEIGHTS):
            t = (start + end) / 2.0 + (end - start) * node / 2.0
            left, right = cut_line(graph, slice_.edge, t)
            integral += float(weight) * float(np.linalg.norm(right - left))
        integral *= (end - start) / 2.0
        weighted += edge_length * integral
        total += length
    return float(weighted / total) if total > EPS else 0.0


def _point_on_segment_2d(point: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float) -> bool:
    ab = b - a
    denominator = float(ab @ ab)
    if denominator <= 1e-24:
        return bool(np.linalg.norm(point - a) <= eps)
    t = float(np.clip(((point - a) @ ab) / denominator, 0.0, 1.0))
    return bool(np.linalg.norm(point - (a + t * ab)) <= eps)


def _point_in_cell_2d(point: np.ndarray, cell: np.ndarray, eps: float = 1e-6) -> bool:
    """Scalar even-odd containment with an explicit boundary tolerance."""
    cell = np.asarray(cell, dtype=np.float64)
    if len(cell) < 3:
        return False
    for index, a in enumerate(cell):
        b = cell[(index + 1) % len(cell)]
        if _point_on_segment_2d(point, a, b, eps):
            return True
    inside = False
    x, y = float(point[0]), float(point[1])
    for index, a in enumerate(cell):
        b = cell[(index + 1) % len(cell)]
        if abs(float(b[1] - a[1])) <= 1e-15:
            continue
        if (a[1] > y) != (b[1] > y):
            intersection_x = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x < intersection_x:
                inside = not inside
    return inside


def _segment_cells(graph: CheckpointGraph, segment: Segment) -> list[np.ndarray]:
    cells: list[np.ndarray] = []
    for slice_ in segment.slices:
        polygon = slice_polygon(graph, slice_)
        polygon_cells, _ = polygon_cells_2d(polygon)
        cells.extend(polygon_cells)
    return cells


def _assign_item_boxes(
    graph: CheckpointGraph,
    segments: list[Segment],
    kmp_record: dict,
    units_per_meter: float,
) -> tuple[np.ndarray, dict]:
    """Assign each item box to at most one segment by XZ corridor containment."""
    counts = np.zeros(len(segments), dtype=np.int32)
    boxes = kmp_record.get("item_boxes", []) or []
    if not boxes:
        return counts, {"total": 0, "assigned": 0, "unassigned": 0, "unassigned_indices": []}

    spatial = []
    for segment in segments:
        cells = _segment_cells(graph, segment)
        if cells:
            points = np.concatenate(cells, axis=0)
            bounds = (points.min(axis=0), points.max(axis=0))
        else:
            bounds = (np.full(2, np.inf), np.full(2, -np.inf))
        midpoint, _ = segment_midpoint(graph, segment)
        spatial.append((cells, bounds, midpoint))

    unassigned = []
    invalid = 0
    assigned = 0
    for box_index, box in enumerate(boxes):
        try:
            position = np.asarray(box["position"], dtype=np.float64) / float(units_per_meter)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("invalid item-box position")
        except (KeyError, TypeError, ValueError):
            invalid += 1
            unassigned.append(box_index)
            continue
        point = position[[0, 2]]
        candidates = []
        for segment_index, (cells, bounds, midpoint) in enumerate(spatial):
            lower, upper = bounds
            if np.any(point < lower - 1e-6) or np.any(point > upper + 1e-6):
                continue
            if any(_point_in_cell_2d(point, cell) for cell in cells):
                candidates.append((float(np.linalg.norm(point - midpoint)), segment_index))
        if not candidates:
            unassigned.append(box_index)
            continue
        # Shared checkpoint boundaries can contain a box in two segments.  Use
        # the nearest segment midpoint as a deterministic single assignment.
        _, segment_index = min(candidates, key=lambda item: (item[0], item[1]))
        counts[segment_index] += 1
        assigned += 1
    return counts, {
        "total": len(boxes),
        "assigned": assigned,
        "unassigned": len(unassigned),
        "invalid": invalid,
        "unassigned_indices": unassigned,
    }
