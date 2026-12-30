"""Area-weighted point-cloud sampling and farthest-point subsampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .assembly import ClippingResult
from .clipping import SliceClipper
from .config import PipelineConfig
from .geometry import triangle_areas_3d
from .models import CheckpointGraph, ClippedTriangle, PointCloud, Route, Segment


@dataclass(frozen=True)
class SamplingContext:
    """Graph and route information available to a point-cloud sampling stage.

    The pipeline supplies the complete context.  ``graph`` and route fields are
    optional for standalone sampling tests or clients that only need the
    existing area-weighted sampler; edge-aware strategies can require them.
    """

    segment: Segment
    graph: CheckpointGraph | None = None
    routes: tuple[Route, ...] = ()
    route_segment_ids: tuple[tuple[int, ...], ...] = ()

    @property
    def segment_id(self) -> int:
        return self.segment.segment_id


@dataclass
class SamplingResult:
    """Point clouds and their corresponding structured clipping results."""

    point_clouds: List[PointCloud]
    clipping_results: List[List[ClippingResult]]


try:  # FPS is the main compute hotspot when many nodes hit the cap.
    from numba import njit

    @njit(cache=True)
    def _fps_numba(work: np.ndarray, k: int) -> np.ndarray:
        n = work.shape[0]
        selected = np.empty(k, dtype=np.int64)
        available = np.ones(n, dtype=np.bool_)
        center = np.zeros(work.shape[1], dtype=np.float64)
        for j in range(work.shape[1]):
            for i in range(n):
                center[j] += work[i, j]
            center[j] /= n
        first = 0
        best = -1.0
        for i in range(n):
            distance = 0.0
            for j in range(work.shape[1]):
                d = work[i, j] - center[j]
                distance += d * d
            if distance > best:
                best = distance
                first = i
        selected[0] = first
        available[first] = False
        min_dist = np.empty(n, dtype=np.float64)
        for i in range(n):
            distance = 0.0
            for j in range(work.shape[1]):
                d = work[i, j] - work[first, j]
                distance += d * d
            min_dist[i] = distance
        min_dist[first] = -np.inf
        count = 1
        while count < k:
            next_index = -1
            best_distance = -np.inf
            for i in range(n):
                if available[i] and min_dist[i] > best_distance:
                    best_distance = min_dist[i]
                    next_index = i
            if next_index < 0:
                for i in range(n):
                    if available[i]:
                        next_index = i
                        break
            if next_index < 0:
                break
            selected[count] = next_index
            available[next_index] = False
            for i in range(n):
                distance = 0.0
                for j in range(work.shape[1]):
                    d = work[i, j] - work[next_index, j]
                    distance += d * d
                if distance < min_dist[i]:
                    min_dist[i] = distance
            for i in range(n):
                if not available[i]:
                    min_dist[i] = -np.inf
            count += 1
        return selected[:count]

except Exception:  # pragma: no cover - numba is an optimization, not a requirement
    _fps_numba = None


def _allocate_counts(areas: np.ndarray, total: int) -> np.ndarray:
    """Allocate an integer point total proportionally to triangle areas."""
    areas = np.asarray(areas, dtype=np.float64)
    if len(areas) == 0 or total <= 0 or areas.sum() <= 0:
        return np.zeros(len(areas), dtype=np.int64)
    expected = areas / areas.sum() * float(total)
    # Largest-remainder allocation is discontinuous when remainders differ
    # only by floating-point noise.  Snap near-integer expectations and round
    # remainder keys before sorting so tiny clipping roundoff cannot move a
    # point between triangles and shift the shared random stream.
    nearest = np.rint(expected)
    expected = np.where(np.abs(expected - nearest) <= 1e-11, nearest, expected)
    counts = np.floor(expected).astype(np.int64)
    difference = int(total - counts.sum())
    remainder_keys = np.round(expected - counts, 11)
    if difference > 0:
        order = np.argsort(-remainder_keys, kind="stable")
        for i in range(difference):
            counts[order[i % len(order)]] += 1
    elif difference < 0:
        order = np.argsort(remainder_keys, kind="stable")
        for i in range(-difference):
            idx = int(order[i % len(order)])
            if counts[idx] > 0:
                counts[idx] -= 1
    return counts


def _sample_triangle_positions(
    triangle: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    if count <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    # Square-root barycentric sampling gives a uniform distribution over the
    # triangle rather than a uniform distribution in parameter space.
    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    weights = np.column_stack([1.0 - r1, r1 * (1.0 - r2), r1 * r2])
    return weights @ triangle


def farthest_point_sample_indices(
    points: np.ndarray, k: int, metric: str = "xyz"
) -> np.ndarray:
    """Exact FPS on the supplied candidate array (not on the original cloud)."""
    n = len(points)
    if n <= k or k <= 0:
        return np.arange(n, dtype=np.int64)
    work = np.asarray(points, dtype=np.float64)
    if metric == "xz":
        work = work[:, [0, 2]]
    if _fps_numba is not None:
        return _fps_numba(np.ascontiguousarray(work), int(k))
    center = work.mean(axis=0)
    first = int(np.argmax(np.sum((work - center) ** 2, axis=1)))
    selected = [first]
    available = np.ones(n, dtype=bool)
    available[first] = False
    min_dist = np.sum((work - work[first]) ** 2, axis=1)
    min_dist[first] = -np.inf
    while len(selected) < k:
        if not available.any():
            break
        next_index = int(np.argmax(min_dist))
        if not np.isfinite(min_dist[next_index]) or min_dist[next_index] <= 1e-18:
            next_index = int(np.flatnonzero(available)[0])
        selected.append(next_index)
        available[next_index] = False
        distance = np.sum((work - work[next_index]) ** 2, axis=1)
        min_dist = np.minimum(min_dist, distance)
        min_dist[~available] = -np.inf
    return np.asarray(selected, dtype=np.int64)


class PointCloudSampler:
    def __init__(self, config: PipelineConfig):
        self.config = config

    def sample(self, pieces: Sequence[ClippedTriangle], context: SamplingContext) -> PointCloud:
        """Sample clipped pieces using explicit graph/route context."""
        config = self.config
        segment_id = context.segment_id
        if not pieces:
            return PointCloud(
                positions=np.zeros((0, 3), dtype=np.float64),
                collision_types=np.zeros(0, dtype=np.uint8),
                source_triangles=np.zeros(0, dtype=np.int32),
                area_m2=0.0,
                expected_points=0,
                candidate_points=0,
                fps_applied=False,
            )
        triangles = np.asarray([p.vertices for p in pieces], dtype=np.float64)
        areas = triangle_areas_3d(triangles)
        good = np.isfinite(areas) & (areas > config.min_triangle_area_m2)
        triangles = triangles[good]
        areas = areas[good]
        collision_types = np.asarray([p.collision_type for p in pieces], dtype=np.uint8)[good]
        source_indices = np.asarray([p.source_index for p in pieces], dtype=np.int32)[good]
        if len(triangles) == 0 or areas.sum() <= 0:
            return PointCloud(
                positions=np.zeros((0, 3), dtype=np.float64),
                collision_types=np.zeros(0, dtype=np.uint8),
                source_triangles=np.zeros(0, dtype=np.int32),
                area_m2=0.0,
                expected_points=0,
                candidate_points=0,
                fps_applied=False,
            )

        total_area = float(areas.sum())
        expected_float = total_area * config.sample_density_per_m2
        expected_total = int(np.floor(expected_float + 0.5))
        if expected_float > 0 and expected_total == 0:
            expected_total = 1

        # For large clouds, sample an area-weighted candidate pool before FPS.
        # This avoids materializing millions of points merely to discard them.
        # ``fps_candidate_cap`` is a hard candidate-pool bound, not a lower
        # bound on the final point count.  In particular, a cap below
        # ``max_points`` must not be silently raised to ``max_points``: the
        # resulting cloud can contain fewer than ``max_points`` samples.
        generate_total = expected_total
        if config.max_points > 0 and expected_total > config.max_points:
            if config.fps_candidate_cap > 0:
                generate_total = min(expected_total, config.fps_candidate_cap)
        counts = _allocate_counts(areas, generate_total)

        # Derive a stable per-segment seed without Python's randomized hash().
        import hashlib

        seed_material = f"{config.random_seed}:{segment_id}".encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        position_parts: List[np.ndarray] = []
        collision_parts: List[np.ndarray] = []
        source_parts: List[np.ndarray] = []
        for i, count in enumerate(counts):
            count = int(count)
            if count == 0:
                continue
            position_parts.append(_sample_triangle_positions(triangles[i], count, rng))
            collision_parts.append(np.full(count, collision_types[i], dtype=np.uint8))
            source_parts.append(np.full(count, source_indices[i], dtype=np.int32))
        if position_parts:
            positions = np.concatenate(position_parts, axis=0)
            point_collision = np.concatenate(collision_parts, axis=0)
            point_sources = np.concatenate(source_parts, axis=0)
        else:
            positions = np.zeros((0, 3), dtype=np.float64)
            point_collision = np.zeros(0, dtype=np.uint8)
            point_sources = np.zeros(0, dtype=np.int32)

        candidate_points = len(positions)
        fps_applied = False
        if config.max_points > 0 and len(positions) > config.max_points:
            indices = farthest_point_sample_indices(
                positions, config.max_points, metric=config.fps_metric
            )
            positions = positions[indices]
            point_collision = point_collision[indices]
            point_sources = point_sources[indices]
            fps_applied = True

        return PointCloud(
            positions=np.asarray(positions, dtype=np.float64),
            collision_types=point_collision,
            source_triangles=point_sources,
            area_m2=total_area,
            expected_points=int(expected_total),
            candidate_points=int(candidate_points),
            fps_applied=fps_applied,
            candidate_cap_applied=bool(generate_total < expected_total),
        )


class PointCloudBuilder:
    """Build point clouds from structured per-slice clipping results."""

    def __init__(self, clipper: SliceClipper, sampler: PointCloudSampler):
        self.clipper = clipper
        self.sampler = sampler

    def build(
        self,
        segments: Sequence[Segment],
        graph: CheckpointGraph,
        routes: Sequence[Route],
        route_segment_ids: Sequence[Sequence[int]],
    ) -> SamplingResult:
        point_clouds: List[PointCloud] = []
        clipping_results: List[List[ClippingResult]] = []
        route_context = tuple(routes)
        route_segment_context = tuple(tuple(ids) for ids in route_segment_ids)
        for segment in segments:
            pieces: List[ClippedTriangle] = []
            segment_results: List[ClippingResult] = []
            for slice_ in segment.slices:
                clipping_result = self.clipper.get_result(slice_)
                segment_results.append(clipping_result)
                pieces.extend(clipping_result.pieces)
            clipping_results.append(segment_results)
            context = SamplingContext(
                segment=segment,
                graph=graph,
                routes=route_context,
                route_segment_ids=route_segment_context,
            )
            point_clouds.append(self.sampler.sample(pieces, context))
        return SamplingResult(
            point_clouds=point_clouds,
            clipping_results=clipping_results,
        )
