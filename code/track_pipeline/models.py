"""Data structures shared by the pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Checkpoint:
    index: int
    left: np.ndarray  # (x, z), metres
    right: np.ndarray  # (x, z), metres
    prev: Optional[int]
    next: Optional[int]
    group: Optional[int]
    type: str
    type_raw: int
    key_number: Optional[int] = None

    @property
    def center(self) -> np.ndarray:
        return (self.left + self.right) / 2.0

    @property
    def width(self) -> float:
        return float(np.linalg.norm(self.right - self.left))


@dataclass
class CheckpointGroup:
    index: int
    start: int
    length: int
    prev_groups: List[int]
    next_groups: List[int]
    checkpoints: List[int]


@dataclass(frozen=True)
class CheckpointEdge:
    """A directed quad between two checkpoint lines."""

    from_cp: int
    to_cp: int
    kind: str  # "within" or "transition"
    from_group: Optional[int] = None
    to_group: Optional[int] = None

    @property
    def key(self) -> Tuple[int, int]:
        return (self.from_cp, self.to_cp)


@dataclass
class RaceAnalysis:
    """KMP-derived race semantics, kept separate from terrain connectivity.

    ``physical_edges`` is the directed terrain graph used by the pipeline.  The
    original ``CheckpointGraph.edges`` remains unchanged so callers can inspect
    the source KMP links and the explicit race/reset exception.
    """

    start_lap: int
    lap_counters: List[int]
    finish_lap: Optional[int] = None
    non_looping: bool = False
    required_lap_counter_crossings: int = 1
    physical_edges: Dict[Tuple[int, int], CheckpointEdge] = field(default_factory=dict)
    excluded_edges: List[CheckpointEdge] = field(default_factory=list)
    race_paths: List[List[CheckpointEdge]] = field(default_factory=list)
    progress_events: List[dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def is_open_race(self) -> bool:
        return bool(self.non_looping)


@dataclass
class CheckpointGraph:
    checkpoints: Dict[int, Checkpoint]
    groups: Dict[int, CheckpointGroup]
    edges: Dict[Tuple[int, int], CheckpointEdge]
    outgoing: Dict[int, List[CheckpointEdge]]
    incoming: Dict[int, List[CheckpointEdge]]
    start_points: List[dict] = field(default_factory=list)
    source: str = ""
    warnings: List[str] = field(default_factory=list)
    race: Optional[RaceAnalysis] = None

    @property
    def lap_checkpoint(self) -> Optional[int]:
        """Explicit lap-counter checkpoint, or ``None`` when it is unknown.

        Falling back to the lowest checkpoint would make an arbitrary graph
        cycle look like a track lap.  Callers that need a display frame can
        choose a fallback separately; cycle detection must not do so.
        """
        for cp in self.checkpoints.values():
            if cp.type == "lap_counter":
                return cp.index
        return None


@dataclass(frozen=True)
class Slice:
    """A parameteric portion of one checkpoint-to-checkpoint quad."""

    edge: CheckpointEdge
    t_start: float
    t_end: float

    @property
    def key(self) -> tuple:
        return (
            self.edge.from_cp,
            self.edge.to_cp,
            round(float(self.t_start), 9),
            round(float(self.t_end), 9),
        )


@dataclass
class Route:
    route_id: int
    edges: List[CheckpointEdge]
    start_t: float
    start_edge_key: Tuple[int, int]
    start_distance_m: float = 0.0
    # Whether this traversal is intended to close at its own start.  This is
    # distinct from lap start == lap finish: a KMP start can be offset from the
    # lap-counter line, and an open lap must not be silently closed.
    is_cycle: bool = True
    # "lap" is a lap traversal; "start_approach" is the open KMP-start to
    # lap-counter portion and is not counted as an open lap route.  New
    # physical-mode routes use "race" and may include an approach prefix.
    role: str = "lap"
    finish_edge_key: Optional[Tuple[int, int]] = None
    finish_t: float = 1.0
    start_checkpoint: Optional[int] = None
    finish_checkpoint: Optional[int] = None
    approach_edge_count: int = 0
    # New race routes retain one shared lap cycle and repeat only its route
    # occurrence.  ``edges`` is the complete traversal; ``lap_edges`` is the
    # single cyclic traversal used to construct repeated occurrences.
    lap_edges: Optional[List[CheckpointEdge]] = None
    lap_start_t: float = 0.0
    lap_repetitions: int = 1
    # Whether the initial partial path ends at the lap entry (and therefore
    # must not itself count as a completed lap-counter crossing).
    lap_entry_prefix: bool = False
    # Distinguish a genuine off-loop approach from a partial lap prefix.
    # ``auto`` is resolved by the active graph assembler for legacy callers.
    prefix_kind: str = "auto"  # none/incoming_lap_entry/partial_lap/separate_approach/auto


@dataclass
class Segment:
    """A graph node candidate, before point-cloud sampling."""

    segment_id: int
    slices: List[Slice]
    length_m: float
    start_mid: np.ndarray
    end_mid: np.ndarray
    route_ids: List[int] = field(default_factory=list)
    signature: tuple = ()

    @property
    def start_slice(self) -> Slice:
        return self.slices[0]

    @property
    def end_slice(self) -> Slice:
        return self.slices[-1]


@dataclass
class TriangleMesh:
    """Decoded KCL triangles in metres."""

    vertices: np.ndarray  # (N, 3, 3), float64
    collision_types: np.ndarray  # (N,), uint8/int
    source_indices: np.ndarray  # (N,), original prism indices
    meta: dict = field(default_factory=dict)
    rejected: Dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.vertices.shape[0])


@dataclass
class ClippedTriangle:
    vertices: np.ndarray  # (3, 3), metres
    collision_type: int
    source_index: int


@dataclass
class PointCloud:
    positions: np.ndarray  # (N, 3), metres, world frame for now
    collision_types: np.ndarray  # (N,), KCL base type IDs
    source_triangles: np.ndarray  # (N,), source prism IDs
    area_m2: float
    expected_points: int
    candidate_points: int
    fps_applied: bool
    candidate_cap_applied: bool = False

    def __len__(self) -> int:
        return int(self.positions.shape[0])
