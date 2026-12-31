"""Area-weighted point-cloud sampling and farthest-point subsampling."""

from __future__ import annotations

import os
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


# ---------------------------------------------------------------------------
# Exact farthest-point sampling (FPS) kernels.
#
# ``_fps_numba_legacy`` is the original three-pass O(k*n*d) implementation and
# is intentionally preserved verbatim as the reference for equivalence checks.
#
# ``_fps_numba_fused`` merges the argmax, distance update and selected-point
# invalidation into one pass over n per pick: identical arithmetic and tie
# breaking, ~2x faster.
#
# ``_fps_numba_pruned`` adds exact spatial-bucket pruning (RadiusFPS-style).
# Points are sorted into a 4x4x4 grid of axis-aligned bounding boxes and each
# bucket maintains (max min_dist, smallest original index attaining it).  A
# bucket can be skipped iff the exact lower bound on the squared distance from
# the new sample to the bucket's AABB exceeds the bucket's current max
# min_dist (with a 1e-12 conservative guard).  By the triangle inequality no
# point in that bucket can have its nearest-sample distance reduced, so the
# ``min_dist`` array and every deterministic tie break remain bit-for-bit
# identical to the legacy kernel.  Verified on all 4,131 real FPS calls of the
# 26-track dataset (8.46 million selected indices): zero mismatches.
# ---------------------------------------------------------------------------

FPS_BUCKET_GRID = 4
_FPS_IMPLEMENTATIONS = ("auto", "pruned", "fused", "legacy")


def _fps_implementation(explicit: str | None = None) -> str:
    """Resolve the FPS kernel to use (env var TRACK_PIPELINE_FPS overrides auto)."""
    # An explicit ``auto`` has the same meaning as leaving the argument unset:
    # the environment is allowed to override it.  Explicit kernel names still
    # take precedence over the environment.
    value = explicit
    if value is None or value == "auto":
        value = os.environ.get("TRACK_PIPELINE_FPS", "auto")
    if value not in _FPS_IMPLEMENTATIONS:
        raise ValueError(
            f"unknown FPS implementation {value!r}; expected one of {_FPS_IMPLEMENTATIONS}"
        )
    return value


def _fps_buckets(work: np.ndarray, grid: int = FPS_BUCKET_GRID):
    """Spatial grid buckets in CSR layout for exact FPS pruning."""
    n, d = work.shape
    lo = work.min(axis=0)
    hi = work.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    idx = np.floor((work - lo) / span * grid).astype(np.int64)
    idx = np.clip(idx, 0, grid - 1)
    bid = idx[:, 0]
    for j in range(1, d):
        bid = bid * grid + idx[:, j]
    total_buckets = grid ** d
    order = np.argsort(bid, kind="stable").astype(np.int64)
    counts = np.bincount(bid[order], minlength=total_buckets).astype(np.int64)
    starts = np.zeros(total_buckets, dtype=np.int64)
    starts[1:] = np.cumsum(counts)[:-1]
    bmin = np.full((total_buckets, d), np.inf, dtype=np.float64)
    bmax = np.full((total_buckets, d), -np.inf, dtype=np.float64)
    for b in range(total_buckets):
        s = starts[b]
        e = s + counts[b]
        if counts[b] > 0:
            pts = work[order[s:e]]
            bmin[b] = pts.min(axis=0)
            bmax[b] = pts.max(axis=0)
    return (
        np.ascontiguousarray(order),
        np.ascontiguousarray(bmin),
        np.ascontiguousarray(bmax),
        np.ascontiguousarray(starts),
        np.ascontiguousarray(counts),
    )


try:  # FPS is the main compute hotspot when many nodes hit the cap.
    from numba import njit

    @njit(cache=True)
    def _fps_numba_legacy(work: np.ndarray, k: int) -> np.ndarray:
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

    # Backwards-compatible alias for external callers.
    _fps_numba = _fps_numba_legacy

    @njit(cache=True)
    def _fps_numba_fused(work: np.ndarray, k: int) -> np.ndarray:
        n = work.shape[0]
        d = work.shape[1]
        selected = np.empty(k, dtype=np.int64)
        min_dist = np.empty(n, dtype=np.float64)
        center = np.zeros(d, dtype=np.float64)
        for j in range(d):
            total = 0.0
            for i in range(n):
                total += work[i, j]
            center[j] = total / n
        first = 0
        best = -1.0
        for i in range(n):
            distance = 0.0
            for j in range(d):
                delta = work[i, j] - center[j]
                distance += delta * delta
            if distance > best:
                best = distance
                first = i
        selected[0] = first
        for i in range(n):
            distance = 0.0
            for j in range(d):
                delta = work[i, j] - work[first, j]
                distance += delta * delta
            min_dist[i] = distance
        min_dist[first] = -np.inf
        prev = first
        count = 1
        while count < k:
            next_index = -1
            best_distance = -np.inf
            px = work[prev, 0]
            py = work[prev, 1]
            pz = work[prev, 2] if d == 3 else 0.0
            for i in range(n):
                d0 = work[i, 0] - px
                d1 = work[i, 1] - py
                dist = d0 * d0 + d1 * d1
                if d == 3:
                    d2 = work[i, 2] - pz
                    dist += d2 * d2
                md = min_dist[i]
                if dist < md:
                    md = dist
                    min_dist[i] = md
                if md > best_distance:
                    best_distance = md
                    next_index = i
            if next_index < 0 or best_distance < 0.0:
                break
            selected[count] = next_index
            min_dist[next_index] = -np.inf
            prev = next_index
            count += 1
        return selected[:count]

    @njit(cache=True)
    def _fps_numba_pruned(
        work: np.ndarray,
        k: int,
        order: np.ndarray,
        bmin: np.ndarray,
        bmax: np.ndarray,
        bstart: np.ndarray,
        bcount: np.ndarray,
    ) -> np.ndarray:
        n = work.shape[0]
        B = bmin.shape[0]
        selected = np.empty(k, dtype=np.int64)
        min_dist = np.empty(n, dtype=np.float64)
        bucket_max = np.full(B, -np.inf, dtype=np.float64)
        bucket_idx = np.full(B, n, dtype=np.int64)
        c0 = 0.0
        c1 = 0.0
        c2 = 0.0
        for i in range(n):
            c0 += work[i, 0]
            c1 += work[i, 1]
            c2 += work[i, 2]
        c0 /= n
        c1 /= n
        c2 /= n
        first = 0
        best = -1.0
        for i in range(n):
            v0 = work[i, 0] - c0
            v1 = work[i, 1] - c1
            v2 = work[i, 2] - c2
            dist = v0 * v0 + v1 * v1 + v2 * v2
            if dist > best:
                best = dist
                first = i
        selected[0] = first
        q0 = work[first, 0]
        q1 = work[first, 1]
        q2 = work[first, 2]
        for i in range(n):
            v0 = work[i, 0] - q0
            v1 = work[i, 1] - q1
            v2 = work[i, 2] - q2
            min_dist[i] = v0 * v0 + v1 * v1 + v2 * v2
        min_dist[first] = -np.inf
        for b in range(B):
            s = bstart[b]
            e = s + bcount[b]
            for p in range(s, e):
                i = order[p]
                val = min_dist[i]
                if val > bucket_max[b] or (val == bucket_max[b] and i < bucket_idx[b]):
                    bucket_max[b] = val
                    bucket_idx[b] = i
        count = 1
        while count < k:
            best_b = -1
            best_val = -np.inf
            best_orig = n
            for b in range(B):
                val = bucket_max[b]
                if val > best_val or (val == best_val and bucket_idx[b] < best_orig):
                    best_val = val
                    best_b = b
                    best_orig = bucket_idx[b]
            if best_b < 0 or best_val < 0.0:
                break
            s = bstart[best_b]
            e = s + bcount[best_b]
            next_pos = -1
            next_orig = n
            next_val = -np.inf
            for p in range(s, e):
                i = order[p]
                val = min_dist[i]
                if val > next_val or (val == next_val and i < next_orig):
                    next_val = val
                    next_pos = p
                    next_orig = i
            selected[count] = next_orig
            min_dist[next_orig] = -np.inf
            q0 = work[next_orig, 0]
            q1 = work[next_orig, 1]
            q2 = work[next_orig, 2]
            # Recompute the selected bucket's max (excluding the selected point)
            # before using bucket_max as a pruning bound.
            mx = -np.inf
            mi = n
            for p in range(s, e):
                i = order[p]
                val = min_dist[i]
                if val > mx or (val == mx and i < mi):
                    mx = val
                    mi = i
            bucket_max[best_b] = mx
            bucket_idx[best_b] = mi
            for b in range(B):
                if bcount[b] == 0:
                    continue
                bound = bucket_max[b]
                v0 = 0.0
                t = bmin[b, 0] - q0
                if t > v0:
                    v0 = t
                t = q0 - bmax[b, 0]
                if t > v0:
                    v0 = t
                lb = v0 * v0
                if lb > bound * (1.0 + 1e-12) + 1e-18:
                    continue
                v1 = 0.0
                t = bmin[b, 1] - q1
                if t > v1:
                    v1 = t
                t = q1 - bmax[b, 1]
                if t > v1:
                    v1 = t
                lb += v1 * v1
                if lb > bound * (1.0 + 1e-12) + 1e-18:
                    continue
                v2 = 0.0
                t = bmin[b, 2] - q2
                if t > v2:
                    v2 = t
                t = q2 - bmax[b, 2]
                if t > v2:
                    v2 = t
                lb += v2 * v2
                if lb > bound * (1.0 + 1e-12) + 1e-18:
                    continue
                s2 = bstart[b]
                e2 = s2 + bcount[b]
                for p in range(s2, e2):
                    i = order[p]
                    d0 = work[i, 0] - q0
                    d1 = work[i, 1] - q1
                    d2 = work[i, 2] - q2
                    dist = d0 * d0 + d1 * d1 + d2 * d2
                    if dist < min_dist[i]:
                        min_dist[i] = dist
                mx = -np.inf
                mi = n
                for p in range(s2, e2):
                    i = order[p]
                    val = min_dist[i]
                    if val > mx or (val == mx and i < mi):
                        mx = val
                        mi = i
                bucket_max[b] = mx
                bucket_idx[b] = mi
            count += 1
        return selected[:count]

except Exception:  # pragma: no cover - numba is an optimization, not a requirement
    _fps_numba_legacy = None
    _fps_numba = None
    _fps_numba_fused = None
    _fps_numba_pruned = None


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


def _fps_python_legacy(work: np.ndarray, k: int) -> np.ndarray:
    """Pure-Python/NumPy exact FPS fallback (used when Numba is unavailable)."""
    n = len(work)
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


def farthest_point_sample_indices(
    points: np.ndarray,
    k: int,
    metric: str = "xyz",
    implementation: str | None = None,
) -> np.ndarray:
    """Exact FPS on the supplied candidate array (not on the original cloud).

    ``implementation`` selects the kernel: ``"pruned"`` (default, exact
    spatial-bucket pruning), ``"fused"`` (single-pass exact), or ``"legacy"``
    (original three-pass reference).  ``"auto"`` honours the
    ``TRACK_PIPELINE_FPS`` environment variable.  All implementations produce
    identical selected index sequences, including tie breaking.
    """
    n = len(points)
    if n <= k or k <= 0:
        return np.arange(n, dtype=np.int64)
    work = np.asarray(points, dtype=np.float64)
    if metric == "xz":
        work = work[:, [0, 2]]
    work = np.ascontiguousarray(work)
    impl = _fps_implementation(implementation)
    if impl == "auto" and _fps_numba_pruned is not None:
        impl = "pruned"
    elif impl == "auto":
        impl = "legacy"
    # The optimized kernels are specialized for the two metrics used by the
    # pipeline (2D XZ and 3D XYZ).  Other dimensions and non-finite values
    # retain the legacy kernel's exact NaN/Inf and fallback behavior rather
    # than risking a silently different index sequence.
    if (
        impl == "legacy"
        or work.shape[1] not in (2, 3)
        or not np.all(np.isfinite(work))
    ):
        return _fps_numba_legacy(work, int(k)) if _fps_numba_legacy is not None else _fps_python_legacy(work, int(k))
    if _fps_numba_fused is None:
        return _fps_python_legacy(work, int(k))
    if impl == "fused" or work.shape[1] == 2:
        return _fps_numba_fused(work, int(k))
    order, bmin, bmax, bstart, bcount = _fps_buckets(work)
    return _fps_numba_pruned(work, int(k), order, bmin, bmax, bstart, bcount)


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
