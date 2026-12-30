"""File serialization for computed track results.

``TrackPipeline`` computes an in-memory ``TrackResult``; ``DatasetWriter``
coordinates track-directory output and validation.  Graph serialization lives
in ``graph_writer.py``, keeping processing stages usable without creating files
and giving clients stable module boundaries for the output contract.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from contracts.validator import (
    SCHEMA_VERSION,
    contract_metadata,
    load_contract,
    validate_track_directory,
)

from . import graph_writer
from .canonical import frame_dict, transform_points
from .feature_registry import edge_feature_array, node_feature_array
from .geometry import cut_line, edge_length_m
from .persistence import FileTransaction
from .results import TrackResult


class DatasetWriter:
    """Write a computed :class:`TrackResult` to a track directory."""

    def write(self, result: TrackResult, output_dir: str | Path) -> dict:
        """Stage and transactionally publish a complete track directory.

        Serialization and contract validation happen in a private sibling
        directory.  If serialization, validation, or publication fails, any
        pre-existing destination files are restored by the transaction.
        """
        destination = Path(output_dir)
        if destination.exists() and not destination.is_dir():
            raise NotADirectoryError(f"track output is not a directory: {destination}")
        with FileTransaction(destination.parent) as transaction:
            staged = transaction.stage_directory("track")
            summary = self._write_staged(
                result, staged, display_output_dir=destination
            )
            transaction.add_tree(staged, destination)
            transaction.commit()
        return summary

    def _write_staged(
        self,
        result: TrackResult,
        output_dir: str | Path,
        *,
        display_output_dir: str | Path | None = None,
    ) -> dict:
        """Serialize into an already-private staging directory."""
        contract = load_contract(expected_version=SCHEMA_VERSION)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Local aliases keep the serialization code close to the historical
        # format while making the result object the sole input dependency.
        track_name = result.track_name
        kcl_path = result.kcl_path
        kmp_source = result.kmp_source
        config = result.config
        graph = result.graph
        routes = result.routes
        segments = result.segments
        route_segment_ids = result.route_segment_ids
        links = result.links
        point_clouds = result.point_clouds
        mesh = result.mesh
        assembly = result.assembly
        subdivision_stats = result.subdivision_stats
        clipping_results = result.clipping_results
        clipping_stats = result.clipping_stats
        clipper_warnings = result.clipper_warnings

        # Fixed-width arrays make the result straightforward to batch and pad
        # in a data loader. ``points`` is segment-local; world points are
        # retained explicitly for previews and QA.
        width = config.max_points if config.max_points > 0 else max(
            (len(cloud) for cloud in point_clouds), default=0
        )
        n_segments = len(segments)
        points = np.zeros((n_segments, width, 3), dtype=np.float32)
        points_world = np.zeros((n_segments, width, 3), dtype=np.float32)
        point_mask = np.zeros((n_segments, width), dtype=bool)
        collision_types = np.zeros((n_segments, width), dtype=np.uint8)
        source_triangles = np.full((n_segments, width), -1, dtype=np.int32)
        frames = assembly.frames
        segment_origins = np.asarray(
            [frame.origin for frame in frames], dtype=np.float64
        ).reshape(n_segments, 3)
        segment_bases = np.asarray(
            [frame.basis for frame in frames], dtype=np.float64
        ).reshape(n_segments, 3, 3)
        for index, cloud in enumerate(point_clouds):
            count = min(len(cloud), width)
            if count:
                world = cloud.positions[:count]
                points_world[index, :count] = world.astype(np.float32)
                local = transform_points(world, frames[index])
                points[index, :count] = local.astype(np.float32)
                point_mask[index, :count] = True
                collision_types[index, :count] = cloud.collision_types[:count]
                source_triangles[index, :count] = cloud.source_triangles[:count]

        edge_source = edge_feature_array(assembly.edges, "edge_source")
        edge_target = edge_feature_array(assembly.edges, "edge_target")
        np.savez_compressed(
            output_dir / "segments.npz",
            points=points,
            points_world=points_world,
            point_mask=point_mask,
            collision_types=collision_types,
            segment_origins=segment_origins,
            segment_bases=segment_bases,
            source_triangles=source_triangles,
            segment_ids=np.asarray(
                [segment.segment_id for segment in segments], dtype=np.int32
            ),
            segment_lengths_m=np.asarray(
                [segment.length_m for segment in segments], dtype=np.float32
            ),
            segment_areas_m2=np.asarray(
                [cloud.area_m2 for cloud in point_clouds], dtype=np.float32
            ),
            segment_start=np.asarray(
                [segment.start_mid for segment in segments], dtype=np.float32
            ),
            segment_end=np.asarray(
                [segment.end_mid for segment in segments], dtype=np.float32
            ),
            primary_checkpoint=np.asarray(
                [frame.checkpoint_index for frame in frames], dtype=np.int32
            ),
            segment_centroids=np.asarray(
                assembly.centroids, dtype=np.float64
            ).reshape(n_segments, 3),
            node_progress=node_feature_array(assembly.nodes, "node_progress"),
            edge_source=edge_source,
            edge_target=edge_target,
            edge_is_reverse=edge_feature_array(assembly.edges, "edge_is_reverse"),
            edge_is_cycle=edge_feature_array(assembly.edges, "edge_is_cycle"),
            edge_split_flag=edge_feature_array(assembly.edges, "edge_split_flag"),
            edge_merge_flag=edge_feature_array(assembly.edges, "edge_merge_flag"),
        )

        # Export the decoded collision mesh so visualization clients do not
        # need the raw KCL parser or the pipeline package.
        np.savez_compressed(
            output_dir / "course_mesh.npz",
            vertices=np.asarray(mesh.vertices, dtype=np.float64),
            collision_types=np.asarray(mesh.collision_types, dtype=np.uint8),
            source_indices=np.asarray(mesh.source_indices, dtype=np.int32),
        )

        with (output_dir / "segments.jsonl").open("w", encoding="utf-8") as handle:
            for segment_index, (segment, cloud) in enumerate(
                zip(segments, point_clouds)
            ):
                segment_clipping_results = clipping_results[segment_index]
                if len(segment_clipping_results) != len(segment.slices):
                    raise ValueError(f"clipping result count does not match slices for segment {segment_index}")
                first, last = segment.start_slice, segment.end_slice
                frame = frames[segment_index]
                start_left, start_right = cut_line(
                    graph, first.edge, first.t_start
                )
                end_left, end_right = cut_line(graph, last.edge, last.t_end)
                record = {
                    "segment_id": segment.segment_id,
                    "routes": segment.route_ids,
                    "coordinate_frame": frame_dict(frame),
                    "length_m": segment.length_m,
                    "area_m2": cloud.area_m2,
                    "n_points": len(cloud),
                    "expected_points": cloud.expected_points,
                    "candidate_points": cloud.candidate_points,
                    "candidate_cap_applied": cloud.candidate_cap_applied,
                    "fps_applied": cloud.fps_applied,
                    "requested_density_per_m2": config.sample_density_per_m2,
                    "candidate_density_per_m2": (
                        cloud.candidate_points / cloud.area_m2
                        if cloud.area_m2 > 0
                        else 0.0
                    ),
                    "start_mid": segment.start_mid.tolist(),
                    "end_mid": segment.end_mid.tolist(),
                    "start_cut": {
                        "left": start_left.tolist(),
                        "right": start_right.tolist(),
                    },
                    "end_cut": {
                        "left": end_left.tolist(),
                        "right": end_right.tolist(),
                    },
                    "slices": [
                        {
                            "from_cp": slice_.edge.from_cp,
                            "to_cp": slice_.edge.to_cp,
                            "kind": slice_.edge.kind,
                            "t_start": slice_.t_start,
                            "t_end": slice_.t_end,
                            "length_m": edge_length_m(graph, slice_.edge)
                            * (slice_.t_end - slice_.t_start),
                            "cells": [
                                np.asarray(cell, dtype=np.float64).tolist()
                                for cell in clipping_result.cells
                            ],
                        }
                        for slice_, clipping_result in zip(
                            segment.slices, segment_clipping_results
                        )
                    ],
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        graph_writer.write_graph_outputs(output_dir, assembly)

        checkpoint_records = []
        for checkpoint in sorted(
            graph.checkpoints.values(), key=lambda item: item.index
        ):
            checkpoint_records.append(
                {
                    "index": checkpoint.index,
                    "left": checkpoint.left.tolist(),
                    "right": checkpoint.right.tolist(),
                    "center": checkpoint.center.tolist(),
                    "width": checkpoint.width,
                    "prev": checkpoint.prev,
                    "next": checkpoint.next,
                    "group": checkpoint.group,
                    "type": checkpoint.type,
                    "type_raw": checkpoint.type_raw,
                    "key_number": checkpoint.key_number,
                }
            )
        assembly_routes_by_id = {
            record["route_id"]: record for record in assembly.routes
        }
        route_records = [
            {
                "route_id": route.route_id,
                "start_t": route.start_t,
                "start_distance_m": route.start_distance_m,
                "start_edge": list(route.start_edge_key),
                "edges": [list(edge.key) for edge in route.edges],
                "segment_ids": route_segment_ids[index],
                "is_closed": assembly_routes_by_id[route.route_id]["is_closed"],
                "is_lap_cycle": assembly_routes_by_id[route.route_id]["is_lap_cycle"],
                "lap_start_checkpoint": assembly_routes_by_id[route.route_id][
                    "lap_start_checkpoint"
                ],
                "lap_finish_checkpoint": assembly_routes_by_id[route.route_id][
                    "lap_finish_checkpoint"
                ],
                "lap_occurrence_distances_m": assembly_routes_by_id[route.route_id][
                    "lap_occurrence_distances_m"
                ],
                "lap_start_distance_m": assembly_routes_by_id[route.route_id][
                    "lap_start_distance_m"
                ],
                "lap_finish_distance_m": assembly_routes_by_id[route.route_id][
                    "lap_finish_distance_m"
                ],
                "first_counted_lap_distance_m": assembly_routes_by_id[route.route_id][
                    "first_counted_lap_distance_m"
                ],
                "lap_wraps_route_start": assembly_routes_by_id[route.route_id][
                    "lap_wraps_route_start"
                ],
                "kmp_start": assembly_routes_by_id[route.route_id]["kmp_start"],
                "start_checkpoint": assembly_routes_by_id[route.route_id]["start_checkpoint"],
                "finish_checkpoint": assembly_routes_by_id[route.route_id]["finish_checkpoint"],
                "required_lap_counter_crossings": assembly_routes_by_id[route.route_id]["required_lap_counter_crossings"],
                "counted_lap_counter_crossings": assembly_routes_by_id[route.route_id]["counted_lap_counter_crossings"],
                "progress_events": assembly_routes_by_id[route.route_id]["progress_events"],
                "progress_intervals": assembly_routes_by_id[route.route_id]["progress_intervals"],
                "approach_edge_count": assembly_routes_by_id[route.route_id]["approach_edge_count"],
                "prefix_kind": assembly_routes_by_id[route.route_id].get("prefix_kind", "auto"),
                "progress_mode": assembly_routes_by_id[route.route_id].get("progress_mode", "linear"),
                "progress_warning": assembly_routes_by_id[route.route_id].get("progress_warning"),
                "lap_cycle_length_m": assembly_routes_by_id[route.route_id].get("lap_cycle_length_m"),
                "lap_progress_origin_distance_m": assembly_routes_by_id[route.route_id].get("lap_progress_origin_distance_m"),
                "approach_progress_length_m": assembly_routes_by_id[route.route_id].get("approach_progress_length_m"),
                "lap_repetitions": assembly_routes_by_id[route.route_id]["lap_repetitions"],
            }
            for index, route in enumerate(routes)
        ]
        # The legacy assembler has a different progress formula and does not
        # provide the versioned route metadata.  Do not invent default new
        # fields for it; active physical assemblies always provide them.
        for record, route in zip(route_records, routes):
            if "progress_mode" not in assembly_routes_by_id[route.route_id]:
                for field in (
                    "prefix_kind",
                    "progress_mode",
                    "progress_warning",
                    "lap_cycle_length_m",
                    "lap_progress_origin_distance_m",
                    "approach_progress_length_m",
                ):
                    record.pop(field, None)
        metadata = {
            "track": track_name,
            "kcl_path": kcl_path,
            "kmp_source": kmp_source,
            "coordinate_units": "metres",
            "point_coordinates": "points is canonical segment-local XYZ in metres (basis columns forward/up/lateral); points_world is track/world XYZ; points_normalized is added by dataset normalization",
            "units_per_meter": config.units_per_meter,
            "output_schema": contract_metadata(contract),
            "checkpoints": checkpoint_records,
            "checkpoint_edges": [
                {
                    "from_cp": edge.from_cp,
                    "to_cp": edge.to_cp,
                    "kind": edge.kind,
                    "from_group": edge.from_group,
                    "to_group": edge.to_group,
                }
                for edge in sorted(graph.edges.values(), key=lambda item: item.key)
            ],
            "checkpoint_groups": [
                {
                    "index": group.index,
                    "start": group.start,
                    "length": group.length,
                    "prev_groups": list(group.prev_groups),
                    "next_groups": list(group.next_groups),
                    "checkpoints": list(group.checkpoints),
                }
                for group in sorted(graph.groups.values(), key=lambda item: item.index)
            ],
            "start_points": graph.start_points,
            "routes": route_records,
            "graph_links": assembly.edges,
            "provisional_graph_links": links,
            "graph": assembly.graph,
            "physical_graph": assembly.graph["physical"],
            "race_metadata": assembly.graph["race"],
            "physical_checkpoint_edges": [
                {
                    "from_cp": edge.from_cp,
                    "to_cp": edge.to_cp,
                    "kind": edge.kind,
                    "from_group": edge.from_group,
                    "to_group": edge.to_group,
                }
                for edge in sorted(
                    graph.race.physical_edges.values(), key=lambda item: item.key
                )
            ] if graph.race is not None else [],
            "canonical_frame": {
                "origin_mode": config.canonical_origin_mode,
                "primary_checkpoint_mode": config.primary_checkpoint_mode,
                "start_finish_frame": (
                    frame_dict(assembly.start_frame)
                    if assembly.start_frame is not None
                    else None
                ),
            },
            "kcl_meta": mesh.meta,
            "kcl_rejected": mesh.rejected,
            "subdivision": subdivision_stats,
            "clipping": clipping_stats,
            "warnings": list(graph.warnings) + list(clipper_warnings),
        }
        (output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        summary = result.summary(
            display_output_dir if display_output_dir is not None else output_dir
        )
        track_document = {
            **summary,
            "config": config.to_dict(),
            "output_schema": contract_metadata(contract),
        }
        (output_dir / "track.json").write_text(
            json.dumps(track_document, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        validate_track_directory(output_dir, contract, require_schema_metadata=True)
        return summary
