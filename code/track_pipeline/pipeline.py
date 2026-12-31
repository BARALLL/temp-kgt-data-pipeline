"""End-to-end track computation through point-cloud sampling.

``compute_track()`` returns an in-memory ``TrackResult`` and performs no file
I/O.  Use ``track_pipeline.writer.DatasetWriter`` to persist that result.
"""

from __future__ import annotations

from pathlib import Path

from .checkpoints import load_checkpoint_graph
from .clipping import SliceClipper
from .config import PipelineConfig
from .physical_graph import assemble_physical_graph
from .physical_subdivision import PhysicalSubdivider
from .kcl import load_kcl_npz
from .race import analyze_race, enumerate_race_routes
from .results import TrackResult
from .sampling import PointCloudBuilder, PointCloudSampler


class TrackPipeline:
    def __init__(self, config: PipelineConfig):
        config.validate()
        self.config = config

    def compute_track(
        self,
        track_name: str,
        kcl_path: str | Path,
        kmp_record: dict,
    ) -> TrackResult:
        """Compute one track in memory without creating or writing files."""
        config = self.config
        mesh = load_kcl_npz(kcl_path, config)
        graph = load_checkpoint_graph(kmp_record, config)
        analyze_race(graph, config, kmp_record)
        routes = enumerate_race_routes(graph, config, kmp_record)
        if not routes:
            raise ValueError("no complete race routes could be generated from the KMP checkpoint graph")

        subdivision = PhysicalSubdivider(config).subdivide(graph, routes)
        segments = subdivision.segments
        route_segment_ids = subdivision.route_segment_ids
        links = subdivision.links
        subdivision_stats = subdivision.diagnostics
        clipper = SliceClipper(mesh, graph, config)
        sampling = PointCloudBuilder(clipper, PointCloudSampler(config)).build(
            segments, graph, routes, route_segment_ids
        )
        point_clouds = sampling.point_clouds
        clipping_results = sampling.clipping_results

        graph.warnings.extend(subdivision.diagnostics.get("route_mapping_warnings", []))
        sampled_edge_keys = {
            slice_.edge.key
            for segment, cloud in zip(segments, point_clouds)
            if len(cloud) > 0
            for slice_ in segment.slices
        }
        empty_edge_keys = sorted(set(graph.race.physical_edges) - sampled_edge_keys)
        assembly = assemble_physical_graph(
            track_name=track_name,
            graph=graph,
            segments=segments,
            point_clouds=point_clouds,
            routes=routes,
            route_segment_ids=route_segment_ids,
            provisional_links=links,
            kmp_record=kmp_record,
            config=config,
        )
        assembly.graph["physical"]["empty_geometry_kmp_edges"] = [list(key) for key in empty_edge_keys]
        assembly.graph["physical"]["empty_geometry_segment_count"] = sum(
            len(cloud) == 0 for cloud in point_clouds
        )
        assembly.graph["physical"]["sampled_kmp_edge_count"] = len(sampled_edge_keys)
        if empty_edge_keys or assembly.graph["physical"]["empty_geometry_segment_count"]:
            warning = (
                f"retained {assembly.graph['physical']['empty_geometry_segment_count']} "
                "physical segments with no collision samples; no geometry was invented"
            )
            if empty_edge_keys:
                warning += f"; fully empty KMP edges: {empty_edge_keys}"
            assembly.graph["warnings"].append(warning)
        for warning in assembly.graph["warnings"]:
            if warning not in graph.warnings:
                graph.warnings.append(warning)

        return TrackResult(
            track_name=track_name,
            kcl_path=str(kcl_path),
            kmp_source=str(kmp_record.get("source", "")),
            config=config,
            graph=graph,
            routes=routes,
            segments=segments,
            route_segment_ids=route_segment_ids,
            links=links,
            point_clouds=point_clouds,
            mesh=mesh,
            assembly=assembly,
            subdivision_stats=subdivision_stats,
            clipping_results=clipping_results,
            clipping_stats=clipper.stats,
            clipper_warnings=list(clipper.warnings),
        )
