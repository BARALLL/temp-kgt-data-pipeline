"""In-memory results passed between pipeline computation and output writing.

This module deliberately has no file-output responsibility.  A caller can run
:meth:`TrackPipeline.compute_track` without creating an output directory and
then decide which writer, if any, should persist the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .assembly import ClippingResult, GraphAssembly
from .config import PipelineConfig
from .models import (
    CheckpointGraph,
    PointCloud,
    Route,
    Segment,
    TriangleMesh,
)


@dataclass
class TrackResult:
    """The complete in-memory product of one track computation."""

    track_name: str
    kcl_path: str
    kmp_source: str
    config: PipelineConfig
    graph: CheckpointGraph
    routes: list[Route]
    segments: list[Segment]
    route_segment_ids: list[list[int]]
    links: list[dict]
    point_clouds: list[PointCloud]
    mesh: TriangleMesh
    assembly: GraphAssembly
    subdivision_stats: dict
    clipping_results: list[list[ClippingResult]]
    clipping_stats: dict
    clipper_warnings: list[str]

    def summary(self, output_dir: str | Path | None = None) -> dict:
        """Return the run summary without performing any I/O.

        ``output_dir`` is optional so a computed result can be inspected before
        it has a destination.  The writer supplies the destination when it
        serializes the result.
        """
        return {
            "track": self.track_name,
            "output_dir": str(output_dir) if output_dir is not None else None,
            "routes": len(self.routes),
            "segments": len(self.segments),
            "graph_links": len(self.links),
            "graph_nodes": len(self.assembly.nodes),
            "graph_edges": len(self.assembly.edges),
            "graph_is_cycle": self.assembly.graph["is_cycle"],
            "canonical_frames": len(self.assembly.frames),
            "item_boxes": self.assembly.graph["item_boxes"],
            "kcl_triangles": len(self.mesh),
            "points": int(sum(len(cloud) for cloud in self.point_clouds)),
            "empty_segments": int(sum(len(cloud) == 0 for cloud in self.point_clouds)),
            "fps_segments": int(sum(cloud.fps_applied for cloud in self.point_clouds)),
            "candidate_cap_segments": int(
                sum(cloud.candidate_cap_applied for cloud in self.point_clouds)
            ),
            "subdivision": self.subdivision_stats,
            "clipping": self.clipping_stats,
            "kcl_rejected": self.mesh.rejected,
            "warnings": list(self.graph.warnings) + list(self.clipper_warnings),
        }
