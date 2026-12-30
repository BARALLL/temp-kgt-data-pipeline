"""Neutral in-memory assembly result types.

This module has no imports from the active or legacy assembler implementations.
Both use these types, so callers do not need to import an implementation module
just to name a result.  Frame and data classes are imported only as the lower-
level definitions used by the annotations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .canonical import CanonicalFrame
from .models import ClippedTriangle, Segment


@dataclass
class GraphAssembly:
    nodes: list[dict]
    edges: list[dict]
    routes: list[dict]
    graph: dict
    frames: list[CanonicalFrame]
    start_frame: CanonicalFrame | None
    centroids: np.ndarray


@dataclass
class SubdivisionResult:
    """Segments, route membership, provisional links, and diagnostics."""

    segments: list[Segment]
    route_segment_ids: list[list[int]]
    links: list[dict]
    diagnostics: dict


@dataclass
class ClippingResult:
    """The complete in-memory result of clipping one checkpoint slice.

    ``pieces`` are the triangles consumed by sampling, ``cells`` are the
    convex XZ cells used for clipping and saved output, and ``warnings`` are
    the non-fatal polygon warnings from that operation.
    """

    pieces: list[ClippedTriangle]
    cells: list[np.ndarray]
    warnings: list[str]
