"""KCL NPZ loading and triangle reconstruction.

The compact files produced by kcl_extract.py intentionally do not store all
 decoded triangles.  This loader reconstructs them from the position/normal
prism tables, then applies finite/area/sanity checks before the geometry
pipeline sees them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .config import PipelineConfig
from .geometry import triangle_areas_3d
from .models import TriangleMesh


def _read_meta(archive) -> dict:
    if "meta" not in archive.files:
        return {}
    try:
        value = archive["meta"].item()
        return json.loads(str(value)) if value else {}
    except Exception:
        return {}


def _decode_prisms(archive) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (triangles, valid, collision_types) from compact KCL arrays."""
    required = {
        "positions", "normals", "prism_height", "prism_pos_i", "prism_fnrm_i",
        "prism_enrm1_i", "prism_enrm2_i", "prism_enrm3_i", "prism_attr",
    }
    if not required.issubset(archive.files):
        raise ValueError(f"KCL NPZ is missing arrays: {sorted(required - set(archive.files))}")

    positions = np.asarray(archive["positions"], dtype=np.float64)
    normals = np.asarray(archive["normals"], dtype=np.float64)
    height = np.asarray(archive["prism_height"], dtype=np.float64)
    pi = np.asarray(archive["prism_pos_i"], dtype=np.int64)
    fi = np.asarray(archive["prism_fnrm_i"], dtype=np.int64)
    e1 = np.asarray(archive["prism_enrm1_i"], dtype=np.int64)
    e2 = np.asarray(archive["prism_enrm2_i"], dtype=np.int64)
    e3 = np.asarray(archive["prism_enrm3_i"], dtype=np.int64)
    attr = np.asarray(archive["prism_attr"], dtype=np.int64)
    n = len(attr)
    for name, values in (
        ("prism_height", height),
        ("prism_pos_i", pi),
        ("prism_fnrm_i", fi),
        ("prism_enrm1_i", e1),
        ("prism_enrm2_i", e2),
        ("prism_enrm3_i", e3),
    ):
        if len(values) != n:
            raise ValueError(
                f"KCL {name} length {len(values)} does not match prism_attr length {n}"
            )
    triangles = np.full((n, 3, 3), np.nan, dtype=np.float64)
    valid = np.asarray(archive["prism_valid"], dtype=bool).copy() if "prism_valid" in archive.files else np.ones(n, dtype=bool)
    if valid.ndim != 1 or len(valid) != n:
        raise ValueError(
            f"KCL prism_valid length/shape {valid.shape} does not match "
            f"prism_attr length {n}"
        )

    if n == 0:
        return triangles, valid, (attr & 0x1F).astype(np.uint8)

    index_ok = (
        (pi >= 0) & (pi < len(positions))
        & (fi >= 0) & (fi < len(normals))
        & (e1 >= 0) & (e1 < len(normals))
        & (e2 >= 0) & (e2 < len(normals))
        & (e3 >= 0) & (e3 < len(normals))
        & np.isfinite(height)
    )
    valid &= index_ok
    safe = np.flatnonzero(index_ok)
    if len(safe):
        # Clip only for safe gathering; invalid entries remain invalid below.
        pos = positions[np.clip(pi[safe], 0, max(0, len(positions) - 1))]
        fnrm = normals[np.clip(fi[safe], 0, max(0, len(normals) - 1))]
        enrm1 = normals[np.clip(e1[safe], 0, max(0, len(normals) - 1))]
        enrm2 = normals[np.clip(e2[safe], 0, max(0, len(normals) - 1))]
        enrm3 = normals[np.clip(e3[safe], 0, max(0, len(normals) - 1))]
        cross_a = np.cross(enrm1, fnrm)
        cross_b = np.cross(enrm2, fnrm)
        denom_a = np.einsum("ij,ij->i", cross_a, enrm3)
        denom_b = np.einsum("ij,ij->i", cross_b, enrm3)
        good = (
            np.isfinite(pos).all(axis=1)
            & np.isfinite(fnrm).all(axis=1)
            & np.isfinite(enrm1).all(axis=1)
            & np.isfinite(enrm2).all(axis=1)
            & np.isfinite(enrm3).all(axis=1)
            & (np.abs(denom_a) > 1e-12)
            & (np.abs(denom_b) > 1e-12)
        )
        good_indices = safe[good]
        if len(good_indices):
            # Recompute the small good subset to keep indexing straightforward.
            p = positions[pi[good_indices]]
            f = normals[fi[good_indices]]
            a = normals[e1[good_indices]]
            b = normals[e2[good_indices]]
            c = normals[e3[good_indices]]
            ca = np.cross(a, f)
            cb = np.cross(b, f)
            da = np.einsum("ij,ij->i", ca, c)
            db = np.einsum("ij,ij->i", cb, c)
            h = height[good_indices]
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                v1 = p
                v2 = p + cb * (h / db)[:, None]
                v3 = p + ca * (h / da)[:, None]
            triangles[good_indices] = np.stack([v1, v2, v3], axis=1)
            valid[good_indices] &= np.isfinite(triangles[good_indices]).all(axis=(1, 2))
    return triangles, valid, (attr & 0x1F).astype(np.uint8)


def load_kcl_npz(path: str | Path, config: PipelineConfig) -> TriangleMesh:
    """Load a compact or full KCL NPZ and return sane triangles in metres."""
    path = Path(path)
    rejected: Dict[str, int] = {
        "source_invalid": 0,
        "nonfinite": 0,
        "out_of_bounds": 0,
        "degenerate": 0,
        "not_in_octree": 0,
        "collision_filter": 0,
    }
    with np.load(path, allow_pickle=False) as archive:
        meta = _read_meta(archive)
        octree_candidate = None
        if config.use_octree_prisms and "prism_in_octree" in archive.files:
            # An empty index is treated as unsuccessful metadata.  A nonempty
            # all-false mask is meaningful: it says that no prism is reachable.
            octree_candidate = np.asarray(archive["prism_in_octree"], dtype=bool)
        if "triangles" in archive.files:
            triangles = np.asarray(archive["triangles"], dtype=np.float64)
            if triangles.size == 0 and triangles.ndim != 3:
                triangles = np.zeros((0, 3, 3), dtype=np.float64)
            if triangles.ndim != 3 or triangles.shape[1:] != (3, 3):
                raise ValueError(
                    f"KCL triangles shape {triangles.shape} must be (N, 3, 3)"
                )
            n = triangles.shape[0]
            if "flag_base_type" in archive.files:
                collision_types = np.asarray(archive["flag_base_type"], dtype=np.uint8).copy()
            else:
                if "prism_attr" not in archive.files:
                    raise ValueError("KCL full triangle archive lacks collision types")
                collision_types = (np.asarray(archive["prism_attr"], dtype=np.int64) & 0x1F).astype(np.uint8)
            if collision_types.ndim != 1 or len(collision_types) != n:
                raise ValueError(
                    f"KCL collision-type length/shape {collision_types.shape} "
                    f"does not match triangle count {n}"
                )
            valid = np.asarray(archive["prism_valid"], dtype=bool).copy() if "prism_valid" in archive.files else np.ones(n, dtype=bool)
            if valid.ndim != 1 or len(valid) != n:
                raise ValueError(
                    f"KCL prism_valid length/shape {valid.shape} does not match "
                    f"triangle count {n}"
                )
            valid &= np.isfinite(triangles).all(axis=(1, 2))
        else:
            triangles, valid, collision_types = _decode_prisms(archive)

    n = triangles.shape[0]
    if octree_candidate is not None:
        if octree_candidate.ndim != 1:
            raise ValueError(f"KCL prism_in_octree must be one-dimensional, got {octree_candidate.shape}")
        if octree_candidate.size == 0:
            in_octree = np.ones(n, dtype=bool)
        elif len(octree_candidate) != n:
            raise ValueError(
                f"KCL prism_in_octree length {len(octree_candidate)} does not match "
                f"triangle/prism count {n}"
            )
        else:
            in_octree = octree_candidate
        rejected["not_in_octree"] = int((~in_octree).sum())
    else:
        in_octree = np.ones(n, dtype=bool)

    if triangles.size == 0:
        triangles = np.zeros((0, 3, 3), dtype=np.float64)
        collision_types = np.zeros(0, dtype=np.uint8)
        valid = np.zeros(0, dtype=bool)
    n = triangles.shape[0]
    source_indices = np.arange(n, dtype=np.int32)
    rejected["source_invalid"] = int((~valid).sum())
    # Octree membership is a separate reachability filter, not a claim that
    # an unreferenced prism is malformed.
    valid &= in_octree

    finite = np.isfinite(triangles).all(axis=(1, 2))
    rejected["nonfinite"] += int((~finite).sum())
    valid &= finite

    # Convert once at the input boundary.  All subsequent geometry is metres.
    triangles = triangles / float(config.units_per_meter)
    if len(triangles):
        bounded = (np.abs(triangles) <= config.max_coordinate_m).all(axis=(1, 2))
        rejected["out_of_bounds"] += int((~bounded).sum())
        valid &= bounded
        areas = triangle_areas_3d(triangles)
        good_area = areas > config.min_triangle_area_m2
        rejected["degenerate"] += int((~good_area).sum())
        valid &= good_area
    else:
        areas = np.zeros(0, dtype=np.float64)

    if config.include_collision_types is not None:
        allowed = set(int(x) for x in config.include_collision_types)
        keep = np.asarray([int(x) in allowed for x in collision_types], dtype=bool)
        rejected["collision_filter"] = int((~keep).sum())
        valid &= keep

    keep = valid
    return TriangleMesh(
        vertices=np.ascontiguousarray(triangles[keep], dtype=np.float64),
        collision_types=np.ascontiguousarray(collision_types[keep], dtype=np.uint8),
        source_indices=source_indices[keep].astype(np.int32),
        meta=meta,
        rejected=rejected,
    )


def mesh_bounds(mesh: TriangleMesh) -> tuple[np.ndarray, np.ndarray]:
    if len(mesh) == 0:
        return np.zeros(3), np.zeros(3)
    points = mesh.vertices.reshape(-1, 3)
    return points.min(axis=0), points.max(axis=0)
