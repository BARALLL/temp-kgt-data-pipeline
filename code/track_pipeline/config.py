"""Configuration for the track subdivision and point-cloud pipeline.

All distances used by the pipeline are in metres after input loading.  The
KCL/KMP files use Mario Kart Wii's raw coordinate units; ``units_per_meter``
controls the single conversion at the input boundary.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Tuple


@dataclass
class PipelineConfig:
    # Subdivision
    target_length_m: float = 36.0
    force_cut_at_splits: bool = True
    force_cut_at_merges: bool = True
    start_mode: str = "kmp"  # "kmp" projects the KTPT start onto the route; "lap_counter" uses CP0

    # Coordinate conversion and geometry sanity
    units_per_meter: float = 100.0
    max_coordinate_m: float = 10_000.0
    min_triangle_area_m2: float = 1e-8
    clip_epsilon_m: float = 1e-7

    # Point-cloud sampling
    # Zero is an intentional topology-only mode: no samples are generated,
    # while the measured collision area is retained in the output metadata.
    sample_density_per_m2: float = 100.0
    max_points: int = 2048  # 0 means no FPS cap
    # Hard candidate-pool bound for FPS; 0 = exact then FPS.  A positive cap
    # below max_points intentionally yields fewer final points.
    fps_candidate_cap: int = 4096
    fps_metric: str = "xyz"  # "xyz" or "xz"
    random_seed: int = 12345

    # Spatial indexing / clipping
    index_cell_size_m: float = 24.0
    max_grid_span_cells: int = 32

    # Route enumeration
    max_routes: int = 64
    max_route_edges: int = 2000

    # Canonical graph representation
    canonical_origin_mode: str = "segment_centroid"  # "checkpoint" or "segment_centroid"
    primary_checkpoint_mode: str = "nearest"  # "before" or "nearest"
    normalization_mode: str = "uniform"  # "uniform" or "per_axis" (dataset post-pass)
    add_reverse_edges: bool = True

    # Use prism records referenced by the KCL octree when an index is present.
    # This excludes stale/unreachable records without changing collision-type
    # semantics for the geometry the game can actually reach.
    use_octree_prisms: bool = True

    # Optional collision-type filter. None means include every KCL type.
    include_collision_types: Optional[Tuple[int, ...]] = None

    def validate(self) -> None:
        if self.target_length_m <= 0:
            raise ValueError("target_length_m must be positive")
        if self.units_per_meter <= 0:
            raise ValueError("units_per_meter must be positive")
        if self.sample_density_per_m2 < 0:
            raise ValueError("sample_density_per_m2 cannot be negative")
        if self.max_points < 0 or self.fps_candidate_cap < 0:
            raise ValueError("point caps cannot be negative")
        if self.fps_metric not in {"xyz", "xz"}:
            raise ValueError("fps_metric must be 'xyz' or 'xz'")
        if self.start_mode not in {"kmp", "lap_counter"}:
            raise ValueError("start_mode must be 'kmp' or 'lap_counter'")
        if self.index_cell_size_m <= 0:
            raise ValueError("index_cell_size_m must be positive")
        if self.max_routes <= 0 or self.max_route_edges <= 0:
            raise ValueError("route limits must be positive")
        if self.canonical_origin_mode not in {"checkpoint", "segment_centroid"}:
            raise ValueError("canonical_origin_mode must be 'checkpoint' or 'segment_centroid'")
        if self.primary_checkpoint_mode not in {"before", "nearest"}:
            raise ValueError("primary_checkpoint_mode must be 'before' or 'nearest'")
        if self.normalization_mode not in {"uniform", "per_axis"}:
            raise ValueError("normalization_mode must be 'uniform' or 'per_axis'")

    def to_dict(self) -> dict:
        return asdict(self)
