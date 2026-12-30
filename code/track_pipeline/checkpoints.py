"""KMP checkpoint graph loading with legacy route-enumeration re-exports."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import PipelineConfig
from .models import Checkpoint, CheckpointEdge, CheckpointGraph, CheckpointGroup
from .route_enumeration import (
    RouteComputation,
    _approach_to_lap,
    _cycles_for_first_edge,
    _lap_cycles_from_lap,
    _route_start_parameter,
    enumerate_routes,
)


def _clean_links(values: Sequence[Optional[int]]) -> List[int]:
    result = []
    for value in values or []:
        if value is None:
            continue
        value = int(value)
        if value != 0xFF and value >= 0:
            result.append(value)
    return result


def _as_xz(value: Sequence[float], scale: float) -> np.ndarray:
    return np.asarray([value[0], value[1]], dtype=np.float64) / scale


def load_checkpoint_graph(record: dict, config: PipelineConfig) -> CheckpointGraph:
    """Convert a KMP JSONL record into a directed checkpoint/quad graph."""
    scale = float(config.units_per_meter)
    checkpoints: Dict[int, Checkpoint] = {}
    for raw in record.get("checkpoints", []):
        index = int(raw["index"])
        checkpoints[index] = Checkpoint(
            index=index,
            left=_as_xz(raw["left"], scale),
            right=_as_xz(raw["right"], scale),
            prev=None if raw.get("prev") is None else int(raw["prev"]),
            next=None if raw.get("next") is None else int(raw["next"]),
            group=None if raw.get("group") is None else int(raw["group"]),
            type=str(raw.get("type", "regular")),
            type_raw=int(raw.get("type_raw", 0xFF)),
            key_number=raw.get("key_number"),
        )
    if not checkpoints:
        raise ValueError("KMP record contains no checkpoints")

    raw_groups = record.get("checkpoint_groups")
    if not raw_groups:
        raise ValueError("KMP record contains no checkpoint_groups")
    groups: Dict[int, CheckpointGroup] = {}
    for raw in raw_groups:
        index = int(raw["index"])
        start = int(raw.get("start", raw.get("checkpoints", [0])[0]))
        length = int(raw.get("length", len(raw.get("checkpoints", []))))
        seq = [int(x) for x in raw.get("checkpoints", list(range(start, start + length)))]
        groups[index] = CheckpointGroup(
            index=index,
            start=start,
            length=length,
            prev_groups=_clean_links(raw.get("prev_groups", [])),
            next_groups=_clean_links(raw.get("next_groups", [])),
            checkpoints=seq,
        )
    edges: Dict[Tuple[int, int], CheckpointEdge] = {}
    warnings: List[str] = []

    def add_edge(edge: CheckpointEdge) -> None:
        if edge.from_cp == edge.to_cp:
            # Self-loops cannot form a quad and are not useful for subdivision.
            warnings.append(f"ignored self-loop at checkpoint {edge.from_cp}")
            return
        if edge.from_cp not in checkpoints or edge.to_cp not in checkpoints:
            warnings.append(f"ignored edge with missing checkpoint: {edge.key}")
            return
        if edge.key in edges:
            warnings.append(f"duplicate checkpoint edge {edge.key}; kept first definition")
            return
        edges[edge.key] = edge

    for group in groups.values():
        seq = group.checkpoints
        for a, b in zip(seq, seq[1:]):
            add_edge(CheckpointEdge(a, b, "within", group.index, group.index))
        if not seq:
            continue
        for next_group in group.next_groups:
            if next_group not in groups or not groups[next_group].checkpoints:
                warnings.append(f"group {group.index} links to missing/empty group {next_group}")
                continue
            add_edge(
                CheckpointEdge(
                    seq[-1], groups[next_group].checkpoints[0], "transition", group.index, next_group
                )
            )

    outgoing: Dict[int, List[CheckpointEdge]] = defaultdict(list)
    incoming: Dict[int, List[CheckpointEdge]] = defaultdict(list)
    for cp in checkpoints:
        outgoing[cp] = []
        incoming[cp] = []
    for edge in edges.values():
        outgoing[edge.from_cp].append(edge)
        incoming[edge.to_cp].append(edge)
    for cp in outgoing:
        outgoing[cp].sort(key=lambda e: e.key)
        incoming[cp].sort(key=lambda e: e.key)

    start_points = []
    for raw in record.get("start_points", []):
        item = dict(raw)
        if "position" in item:
            item["position"] = (np.asarray(item["position"], dtype=np.float64) / scale).tolist()
        start_points.append(item)

    return CheckpointGraph(
        checkpoints=checkpoints,
        groups=groups,
        edges=edges,
        outgoing=dict(outgoing),
        incoming=dict(incoming),
        start_points=start_points,
        source=str(record.get("source", "")),
        warnings=warnings,
    )
