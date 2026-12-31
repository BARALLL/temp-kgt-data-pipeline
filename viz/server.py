#!/usr/bin/env python3
"""Backend for the MKW track-pipeline visualization tool.

Serves, with no build step and only the pipeline's own dependencies
(NumPy/SciPy + the in-repo pipeline packages):

* static Three.js frontend (viz/static, viz/vendor)
* JSON detail/segment/checkpoint/step APIs over pipeline outputs
* compact binary point-cloud and KCL-mesh endpoints (magic + JSON header
  + raw little-endian sections) for efficient transfer/rendering
* async jobs: hyperparameter recompute (real TrackPipeline + DatasetWriter,
  normalized with the baseline dataset statistics) and .szs upload processing
  (kcl_extract -> kmp_parser -> track_pipeline -> DatasetWriter)

Run from the repository root:  python3 viz/server.py --port 5173
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import mimetypes
import os
import re
import struct
import sys
import threading
import time
import traceback
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

ROOT = Path(__file__).resolve().parents[1]
VIZ_DIR = ROOT / "viz"
STATIC_DIR = VIZ_DIR / "static"
VENDOR_DIR = VIZ_DIR / "vendor"
BASELINE_ROOT = ROOT / "output" / "pipeline_output_physical_26_next"
KCL_DIR = ROOT / "inputs" / "kcl_output_26"
KMP_JSONL = ROOT / "inputs" / "out_26.jsonl"
BASELINE_SZS_DIR = ROOT / "inputs" / "szs"
VIZ_DATA = ROOT / "viz_data"
CUSTOM_ROOT = VIZ_DATA / "custom"
RECOMPUTE_ROOT = VIZ_DATA / "recompute"
UPLOAD_DIR = VIZ_DATA / "uploads"
CUSTOM_WORK = VIZ_DATA / "custom_work"

for p in (ROOT / "code", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

try:
    from kcl_parser.kcl_extract import BASE_TYPE_NAMES
except Exception:  # pragma: no cover - fallback names
    BASE_TYPE_NAMES = {i: f"Type {i}" for i in range(32)}

# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_stem(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", Path(str(name)).stem).strip("_")
    return s or "track"


# ----------------------------------------------------------------------------
# npz cache (LRU, a couple of tracks is plenty for the sandbox RAM budget)
# ----------------------------------------------------------------------------

class NpzCache:
    def __init__(self, max_items: int = 6):
        self.max_items = max_items
        self.store: "OrderedDict[str, dict]" = OrderedDict()
        self.lock = threading.Lock()

    def get(self, path: Path) -> dict:
        path = Path(path)
        key = str(path)
        with self.lock:
            if key in self.store:
                self.store.move_to_end(key)
                return self.store[key]
        data = {}
        with np.load(path, allow_pickle=False) as z:
            for k in z.files:
                data[k] = z[k]
        with self.lock:
            self.store[key] = data
            self.store.move_to_end(key)
            while len(self.store) > self.max_items:
                self.store.popitem(last=False)
        return data


NPZ = NpzCache(max_items=6)

# ----------------------------------------------------------------------------
# dataset registry
# ----------------------------------------------------------------------------

def _sidecar_for(track_dir: Path) -> dict:
    for cand in (track_dir / "source.json", track_dir.parent / "source.json"):
        if cand.exists():
            try:
                return read_json(cand)
            except Exception:
                return {}
    return {}


def scan_datasets() -> dict:
    """dataset_id -> entry {dataset_id, track, source, dir, parent_track, job_id, sidecar, summary}"""
    out = {}

    def add(source, track_dir: Path, job_id=None):
        track_dir = Path(track_dir)
        summary_path = track_dir / "track.json"
        if not summary_path.exists():
            return
        try:
            summary = read_json(summary_path)
        except Exception:
            return
        track = track_dir.name
        if source == "baseline":
            did = f"baseline:{track}"
            parent = None
        elif source == "custom":
            did = f"custom:{track}"
            parent = None
        else:
            did = f"recompute:{job_id}:{track}"
            parent = None
        sidecar = _sidecar_for(track_dir)
        if source == "recompute":
            parent = sidecar.get("parent_track") or track
        entry = {
            "dataset_id": did,
            "track": track,
            "source": source,
            "job_id": job_id,
            "parent_track": parent,
            "dir": str(track_dir),
            "summary_file": {
                "segments": summary.get("segments"),
                "points": summary.get("points"),
                "routes": summary.get("routes"),
                "graph_nodes": summary.get("graph_nodes"),
                "graph_edges": summary.get("graph_edges"),
                "kcl_triangles": summary.get("kcl_triangles"),
                "empty_segments": summary.get("empty_segments"),
            },
            "normalized": bool((track_dir / "normalization.json").exists()),
            "sidecar": sidecar,
        }
        out[did] = entry

    if BASELINE_ROOT.exists():
        for d in sorted(BASELINE_ROOT.iterdir()):
            if d.is_dir():
                add("baseline", d)
    if CUSTOM_ROOT.exists():
        for d in sorted(CUSTOM_ROOT.iterdir()):
            if d.is_dir():
                add("custom", d)
    if RECOMPUTE_ROOT.exists():
        for job_dir in sorted(RECOMPUTE_ROOT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if job_dir.is_dir():
                for d in sorted(job_dir.iterdir()):
                    if d.is_dir():
                        add("recompute", d, job_id=job_dir.name)
    return out


def resolve(dataset_id: str) -> dict:
    reg = scan_datasets()
    if dataset_id in reg:
        return reg[dataset_id]
    raise KeyError(f"unknown dataset_id {dataset_id!r}")


def track_dir(entry: dict) -> Path:
    return Path(entry["dir"])


# KMP records (baseline), cached by mtime
_KMP_CACHE = {"mtime": None, "map": {}}


def baseline_kmp_map() -> dict:
    if KMP_JSONL.exists():
        mt = KMP_JSONL.stat().st_mtime
        if _KMP_CACHE["mtime"] != mt:
            m = {}
            for rec in read_jsonl(KMP_JSONL):
                stem = Path(rec.get("source", "")).stem
                if stem:
                    m[stem] = rec
            _KMP_CACHE.update(mtime=mt, map=m)
    return _KMP_CACHE["map"]


def kmp_record_for(entry: dict) -> dict:
    """Return (kmp_record, kcl_path) usable by TrackPipeline.compute_track."""
    src = entry["source"]
    track = entry["track"]
    if src == "baseline":
        rec = baseline_kmp_map().get(track)
        if rec is None:
            raise KeyError(f"no KMP record for baseline track {track}")
        return rec, KCL_DIR / f"{track}__course.npz"
    sidecar = entry.get("sidecar") or _sidecar_for(track_dir(entry))
    if src == "recompute" and sidecar.get("parent_dataset_id"):
        # a recompute shares its parent's inputs; walk up to the baseline/custom original
        try:
            return kmp_record_for(resolve(sidecar["parent_dataset_id"]))
        except KeyError as exc:
            raise KeyError(f"cannot recompute: the original dataset is gone ({exc})") from exc
    kcl_rel = sidecar.get("kcl_path")
    rec_path = sidecar.get("kmp_record_path")
    if not kcl_rel or not rec_path:
        # custom tracks keep work products next to the upload stem
        kcl_rel = f"viz_data/custom_work/{track}/kcl/{track}__course.npz"
        rec_path = f"viz_data/custom_work/{track}/kmp_record.json"
    kcl_path = Path(kcl_rel)
    if not kcl_path.is_absolute():
        kcl_path = ROOT / kcl_path
    rec_file = Path(rec_path)
    if not rec_file.is_absolute():
        rec_file = ROOT / rec_file
    return read_json(rec_file), kcl_path


# ----------------------------------------------------------------------------
# normalization-stats cache (baseline root, per mode)
# ----------------------------------------------------------------------------

_STATS_CACHE = {}
_STATS_LOCK = threading.Lock()


def baseline_stats(mode: str):
    with _STATS_LOCK:
        if mode in _STATS_CACHE:
            return _STATS_CACHE[mode]
        from track_pipeline.normalization_stats import compute_normalization_stats
        stats, tracks = compute_normalization_stats(BASELINE_ROOT, mode=mode)
        _STATS_CACHE[mode] = (stats, tracks)
        return stats, tracks


def apply_baseline_normalization(output_root: Path, track: str, mode: str) -> bool:
    """Normalize one freshly written track with baseline dataset moments."""
    from track_pipeline.normalization import apply_normalization
    stats, tracks = baseline_stats(mode)
    apply_normalization(
        output_root,
        stats,
        track_names=[track],
        statistics_root=BASELINE_ROOT,
        statistics_tracks=tracks,
    )
    return True


# ----------------------------------------------------------------------------
# binary bundles
# ----------------------------------------------------------------------------

def binary_bundle(header: dict, sections: list[tuple[str, np.ndarray]]) -> bytes:
    secs = []
    blobs = []
    for name, arr in sections:
        a = np.ascontiguousarray(arr)
        secs.append({
            "name": name,
            "dtype": a.dtype.str,
            "shape": list(a.shape),
            "nbytes": int(a.nbytes),
        })
        blobs.append(a.tobytes())
    header = dict(header)
    header["sections"] = secs
    hj = json.dumps(header).encode("utf-8")
    out = io.BytesIO()
    out.write(b"KGT1")
    out.write(struct.pack("<I", len(hj)))
    out.write(hj)
    for b in blobs:
        out.write(b)
    return out.getvalue()


def points_bundle(entry: dict) -> bytes:
    d = track_dir(entry)
    z = NPZ.get(d / "segments.npz")
    world = z["points_world"]          # (S, W, 3) float32
    mask = z["point_mask"]             # (S, W) bool
    coll = z["collision_types"]        # (S, W) uint8
    src = z["source_triangles"]        # (S, W) int32
    counts = mask.sum(axis=1)
    flat_world = world[mask].astype(np.float32)
    seg_ids = np.repeat(np.arange(world.shape[0], dtype=np.uint32), counts)
    idx_in_seg = np.concatenate(
        [np.arange(int(c), dtype=np.uint32) for c in counts]
    ) if counts.size else np.zeros(0, dtype=np.uint32)
    flat_coll = coll[mask].astype(np.uint8)
    flat_src = src[mask].astype(np.int32)
    bounds = {
        "min": [float(v) for v in flat_world.min(axis=0)] if len(flat_world) else [0, 0, 0],
        "max": [float(v) for v in flat_world.max(axis=0)] if len(flat_world) else [0, 0, 0],
    }
    header = {
        "kind": "points",
        "track": entry["track"],
        "dataset_id": entry["dataset_id"],
        "count": int(len(flat_world)),
        "segments": int(world.shape[0]),
        "width": int(world.shape[1]),
        "bounds": bounds,
        "collision_type_names": {str(k): v for k, v in BASE_TYPE_NAMES.items()},
    }
    return binary_bundle(header, [
        ("world", flat_world),
        ("segment", seg_ids),
        ("index_in_segment", idx_in_seg),
        ("collision", flat_coll),
        ("source_triangle", flat_src),
    ])


def mesh_bundle(entry: dict) -> bytes:
    d = track_dir(entry)
    z = NPZ.get(d / "course_mesh.npz")
    verts = z["vertices"].astype(np.float32)          # (T,3,3)
    coll = z["collision_types"].astype(np.uint8)      # (T,)
    src = z["source_indices"].astype(np.int32)        # (T,)
    flat = verts.reshape(-1, 3)
    bounds = {
        "min": [float(v) for v in flat.min(axis=0)] if len(flat) else [0, 0, 0],
        "max": [float(v) for v in flat.max(axis=0)] if len(flat) else [0, 0, 0],
    }
    header = {
        "kind": "mesh",
        "track": entry["track"],
        "dataset_id": entry["dataset_id"],
        "triangles": int(len(verts)),
        "bounds": bounds,
        "collision_type_names": {str(k): v for k, v in BASE_TYPE_NAMES.items()},
    }
    return binary_bundle(header, [
        ("positions", flat),
        ("collision", coll),
        ("source_index", src),
    ])


# ----------------------------------------------------------------------------
# detail / segment / checkpoints / steps payloads
# ----------------------------------------------------------------------------

def load_metadata(entry: dict) -> dict:
    p = track_dir(entry) / "metadata.json"
    return read_json(p) if p.exists() else {}


def detail_payload(entry: dict) -> dict:
    d = track_dir(entry)
    summary = read_json(d / "track.json") if (d / "track.json").exists() else {}
    graph = read_json(d / "graph.json") if (d / "graph.json").exists() else {}
    norm = read_json(d / "normalization.json") if (d / "normalization.json").exists() else None
    nodes = read_jsonl(d / "graph_nodes.jsonl") if (d / "graph_nodes.jsonl").exists() else []
    edges = read_jsonl(d / "graph_edges.jsonl") if (d / "graph_edges.jsonl").exists() else []
    segments_light = []
    if (d / "segments.jsonl").exists():
        for rec in read_jsonl(d / "segments.jsonl"):
            r = dict(rec)
            r.pop("coordinate_frame", None)
            slices = []
            for s in r.get("slices", []) or []:
                ss = {k: v for k, v in s.items() if k != "cells"}
                ss["cells_count"] = len(s.get("cells", []) or [])
                slices.append(ss)
            r["slices"] = slices
            segments_light.append(r)
    routes_light = []
    if (d / "graph_routes.jsonl").exists():
        keep = ("route_id", "role", "total_length_m", "progress_mode", "progress_warning",
                "prefix_kind", "lap_cycle_length_m", "lap_distance_m", "is_closed",
                "is_lap_cycle", "start_checkpoint", "finish_checkpoint", "start_edge",
                "start_t", "finish_edge", "finish_t", "approach_edge_count",
                "lap_repetitions", "required_lap_counter_crossings",
                "counted_lap_counter_crossings", "lap_start_checkpoint",
                "lap_finish_checkpoint", "lap_occurrences", "lap_start_distance_m",
                "lap_finish_distance_m", "first_counted_lap_distance_m",
                "lap_wraps_route_start")
        for rec in read_jsonl(d / "graph_routes.jsonl"):
            routes_light.append({k: rec.get(k) for k in keep if k in rec})
    frames = {}
    try:
        z = NPZ.get(d / "segments.npz")
        frames = {
            "segment_origins": z["segment_origins"].tolist(),
            "segment_bases": z["segment_bases"].tolist(),
            "segment_centroids": z["segment_centroids"].tolist(),
            "segment_ids": [int(v) for v in z["segment_ids"].tolist()],
            "primary_checkpoint": [int(v) for v in z["primary_checkpoint"].tolist()],
        }
    except Exception:
        frames = {}
    meta = load_metadata(entry)
    meta_light = {
        "track": meta.get("track"),
        "kcl_path": meta.get("kcl_path"),
        "kmp_source": meta.get("kmp_source"),
        "coordinate_units": meta.get("coordinate_units"),
        "point_coordinates": meta.get("point_coordinates"),
        "units_per_meter": meta.get("units_per_meter"),
        "checkpoint_count": len(meta.get("checkpoints", []) or []),
        "checkpoint_groups": meta.get("checkpoint_groups") or [],
        "start_points": meta.get("start_points") or [],
        "kcl_meta": meta.get("kcl_meta") or {},
        "canonical_frame": {k: meta.get("canonical_frame", {}).get(k) for k in
                            ("origin_mode", "primary_checkpoint_mode")} if meta.get("canonical_frame") else {},
        "race_metadata": meta.get("race_metadata") or {},
        "physical_graph": meta.get("physical_graph") or {},
    }
    return {
        "dataset_id": entry["dataset_id"],
        "track": entry["track"],
        "source": entry["source"],
        "parent_track": entry.get("parent_track"),
        "normalized": entry.get("normalized", False),
        "sidecar": entry.get("sidecar") or {},
        "summary": summary,
        "graph": graph,
        "normalization": norm,
        "nodes": nodes,
        "edges": edges,
        "segments": segments_light,
        "routes": routes_light,
        "frames": frames,
        "metadata": meta_light,
        "collision_type_names": {str(k): v for k, v in BASE_TYPE_NAMES.items()},
    }


def segment_payload(entry: dict, segment_id: int) -> dict:
    d = track_dir(entry)
    seg = None
    for rec in read_jsonl(d / "segments.jsonl"):
        if int(rec.get("segment_id", -1)) == segment_id:
            seg = rec
            break
    if seg is None:
        raise KeyError(f"segment {segment_id} not found")
    node = None
    for rec in read_jsonl(d / "graph_nodes.jsonl"):
        if int(rec.get("segment_id", -1)) == segment_id or int(rec.get("node_id", -1)) == segment_id:
            node = rec
            break
    out_edges, in_edges = [], []
    for e in read_jsonl(d / "graph_edges.jsonl"):
        light = {k: e.get(k) for k in ("edge_id", "source", "target", "is_reverse",
                                        "is_cycle", "split_flag", "merge_flag",
                                        "delta_xyz", "delta_progress", "kmp_edges") if k in e}
        if int(e.get("source", -1)) == segment_id:
            out_edges.append(light)
        if int(e.get("target", -1)) == segment_id:
            in_edges.append(light)
    # point-level aggregates straight from the segment arrays
    agg = {}
    try:
        z = NPZ.get(d / "segments.npz")
        row = int(np.where(z["segment_ids"] == segment_id)[0][0])
        mask = z["point_mask"][row]
        coll = z["collision_types"][row][mask]
        hist = np.bincount(coll, minlength=32)
        agg = {
            "row": row,
            "n_points_masked": int(mask.sum()),
            "collision_histogram": {
                str(int(i)): {"name": BASE_TYPE_NAMES.get(int(i), f"Type {int(i)}"),
                              "count": int(hist[i])}
                for i in range(32) if hist[i] > 0
            },
            "unique_source_triangles": int(len(np.unique(z["source_triangles"][row][mask]))) if mask.any() else 0,
            "canonical_bounds": {
                "min": [float(v) for v in z["points"][row][mask].min(axis=0)] if mask.any() else None,
                "max": [float(v) for v in z["points"][row][mask].max(axis=0)] if mask.any() else None,
            },
            "world_bounds": {
                "min": [float(v) for v in z["points_world"][row][mask].min(axis=0)] if mask.any() else None,
                "max": [float(v) for v in z["points_world"][row][mask].max(axis=0)] if mask.any() else None,
            },
        }
    except Exception as exc:
        agg = {"error": str(exc)}
    return {"segment": seg, "node": node, "outgoing_edges": out_edges,
            "incoming_edges": in_edges, "point_aggregates": agg,
            "collision_type_names": {str(k): v for k, v in BASE_TYPE_NAMES.items()}}


_CP_CACHE: dict = {}


def _y_for_xz(verts: np.ndarray, x: float, z: float):
    """Terrain height at XZ by barycentric lookup in KCL triangles (XZ plane)."""
    a = verts[:, 0][:, [0, 2]]
    b = verts[:, 1][:, [0, 2]]
    c = verts[:, 2][:, [0, 2]]
    p = np.array([x, z])
    v0, v1, v2 = b - a, c - a, p - a
    den = v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-12
    u = np.where(ok, (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / np.where(ok, den, 1.0), -1)
    v = np.where(ok, (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / np.where(ok, den, 1.0), -1)
    inside = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
    idx = np.flatnonzero(inside)
    if len(idx):
        i = int(idx[0])
        w = 1.0 - u[i] - v[i]
        y = w * verts[i, 0, 1] + u[i] * verts[i, 1, 1] + v[i] * verts[i, 2, 1]
        return float(y), "kcl_triangle"
    cent = verts.mean(axis=1)[:, [0, 2]]
    j = int(np.argmin(np.sum((cent - p) ** 2, axis=1)))
    return float(verts[j, :, 1].mean()), "nearest_triangle"


def checkpoints_payload(entry: dict) -> dict:
    did = entry["dataset_id"]
    if did in _CP_CACHE:
        return _CP_CACHE[did]
    meta = load_metadata(entry)
    d = track_dir(entry)
    verts = NPZ.get(d / "course_mesh.npz")["vertices"].astype(np.float64)
    cps = []
    for cp in meta.get("checkpoints", []) or []:
        out = dict(cp)
        for key in ("left", "right", "center"):
            xz = cp.get(key)
            if xz and len(xz) >= 2:
                y, how = _y_for_xz(verts, float(xz[0]), float(xz[1]))
                out[f"{key}_3d"] = [float(xz[0]), y, float(xz[1])]
                out[f"{key}_y_source"] = how
        cps.append(out)
    routes_cp = []
    for r in meta.get("routes", []) or []:
        routes_cp.append({
            "route_id": r.get("route_id"),
            "edges": r.get("edges") or [],
            "start_edge": r.get("start_edge"),
            "start_t": r.get("start_t"),
        })
    payload = {
        "checkpoints": cps,
        "checkpoint_edges": meta.get("checkpoint_edges") or [],
        "checkpoint_groups": meta.get("checkpoint_groups") or [],
        "start_points": meta.get("start_points") or [],
        "physical_checkpoint_edges": meta.get("physical_checkpoint_edges") or [],
        "routes_checkpoint_edges": routes_cp,
    }
    _CP_CACHE[did] = payload
    return payload


def steps_payload(entry: dict) -> dict:
    d = track_dir(entry)
    summary = read_json(d / "track.json") if (d / "track.json").exists() else {}
    graph = read_json(d / "graph.json") if (d / "graph.json").exists() else {}
    norm = read_json(d / "normalization.json") if (d / "normalization.json").exists() else None
    meta = load_metadata(entry)
    segs = read_jsonl(d / "segments.jsonl") if (d / "segments.jsonl").exists() else []
    routes = []
    if (d / "graph_routes.jsonl").exists():
        for r in read_jsonl(d / "graph_routes.jsonl"):
            routes.append({k: r.get(k) for k in
                           ("route_id", "role", "total_length_m", "is_closed", "is_lap_cycle",
                            "lap_cycle_length_m", "start_checkpoint", "finish_checkpoint",
                            "lap_repetitions") if k in r})
    exp_pts = sum(int(s.get("expected_points", 0) or 0) for s in segs)
    cand_pts = sum(int(s.get("candidate_points", 0) or 0) for s in segs)
    area = sum(float(s.get("area_m2", 0) or 0) for s in segs)
    length = sum(float(s.get("length_m", 0) or 0) for s in segs)
    kcl_counts = ((meta.get("kcl_meta") or {}).get("counts") or {})
    szs_path = BASELINE_SZS_DIR / f"{entry['track']}.szs"
    sidecar = entry.get("sidecar") or {}
    if sidecar.get("szs_path"):
        sp = Path(sidecar["szs_path"])
        szs_path = sp if sp.is_absolute() else ROOT / sp

    def M(pairs):
        return [[str(a), ("" if b is None else b)] for a, b in pairs]

    stages = [
        {"id": "inputs", "title": "Inputs · SZS → KCL/KMP", "layer": "mesh",
         "module": "kcl_parser/kcl_extract.py · kmp_parser",
         "description": "Yaz0-decompressed ARC contents: course.kcl is decoded to prisms/triangles and course.kmp is extracted to a JSONL checkpoint record.",
         "metrics": M([("track", entry["track"]), ("kmp_source", meta.get("kmp_source")),
                       ("kcl_path", meta.get("kcl_path")),
                       ("szs exists", szs_path.exists()),
                       ("szs bytes", szs_path.stat().st_size if szs_path.exists() else None),
                       ("szs sha256[:16]", sha256_file(szs_path)[:16] if szs_path.exists() else None)])},
        {"id": "kcl", "title": "KCL mesh loading", "layer": "mesh",
         "module": "track_pipeline/kcl.py",
         "description": "Prisms are decoded into world-space triangles in metres (units_per_meter). Invalid/degenerate/out-of-bounds prisms are rejected here; octree-unreferenced prisms are filtered later (use_octree_prisms).",
         "metrics": M([("triangles kept", summary.get("kcl_triangles")),
                       ("positions used", kcl_counts.get("n_positions")),
                       ("normals used", kcl_counts.get("n_normals")),
                       ("prisms", kcl_counts.get("n_prisms")),
                       ("valid triangles", kcl_counts.get("n_valid_triangles")),
                       ("rejected · source_invalid", (summary.get("kcl_rejected") or {}).get("source_invalid")),
                       ("rejected · degenerate", (summary.get("kcl_rejected") or {}).get("degenerate")),
                       ("rejected · nonfinite", (summary.get("kcl_rejected") or {}).get("nonfinite")),
                       ("rejected · out_of_bounds", (summary.get("kcl_rejected") or {}).get("out_of_bounds")),
                       ("rejected · not_in_octree", (summary.get("kcl_rejected") or {}).get("not_in_octree"))])},
        {"id": "checkpoints", "title": "Checkpoint graph · race analysis", "layer": "checkpoints",
         "module": "track_pipeline/checkpoints.py · race.py",
         "description": "KMP checkpoints form left/right gates and groups. Race analysis identifies lap counters, the KMP start projection, physical (terrain) edges and excluded race/reset exceptions.",
         "metrics": M([("checkpoints", len(meta.get("checkpoints", []) or [])),
                       ("checkpoint groups", len(meta.get("checkpoint_groups", []) or [])),
                       ("start points", len(meta.get("start_points", []) or [])),
                       ("lap counters", (graph.get("race") or {}).get("lap_counters")),
                       ("required lap crossings", (graph.get("race") or {}).get("required_lap_counter_crossings")),
                       ("physical KMP edges", (summary.get("subdivision") or {}).get("physical_kmp_edges")),
                       ("covered KMP edges", (summary.get("subdivision") or {}).get("covered_kmp_edges")),
                       ("excluded KMP edges", (summary.get("subdivision") or {}).get("excluded_kmp_edges"))])},
        {"id": "routes", "title": "Route enumeration", "layer": "routes",
         "module": "track_pipeline/route_enumeration.py",
         "description": "Complete race traversals are enumerated over the physical checkpoint graph (approach prefix + repeated lap cycle). These routes define segment ordering and per-route progress.",
         "metrics": M([(f"route {r.get('route_id')} · {r.get('role')}",
                        f"{r.get('total_length_m')} m · lap_cycle={r.get('lap_cycle_length_m')} m · reps={r.get('lap_repetitions')}")
                       for r in routes] or [("routes", summary.get("routes"))])},
        {"id": "subdivision", "title": "Physical subdivision", "layer": "subdivision",
         "module": "track_pipeline/physical_subdivision.py",
         "description": "Continuous midlines are cut every target_length_m (36 m default), with hard cuts at splits/merges if enabled. Each segment is a list of (quad, t_start, t_end) slices shared across routes.",
         "metrics": M([("unique segments (nodes)", summary.get("segments")),
                       ("graph links", summary.get("graph_links")),
                       ("route segment counts", (summary.get("subdivision") or {}).get("route_segment_counts")),
                       ("total unique length m", round(length, 1)),
                       ("total slice area m²", round(area, 1)),
                       ("zero-length segments", (summary.get("subdivision") or {}).get("zero_length_segments")),
                       ("duplicate route segments", (summary.get("subdivision") or {}).get("duplicate_route_segments")),
                       ("target_length_m", (summary.get("config") or {}).get("target_length_m"))])},
        {"id": "clipping", "title": "Slice clipping", "layer": "clipping",
         "module": "track_pipeline/clipping.py",
         "description": "KCL triangles are clipped against each slice's vertical XZ prism (checkpoint corridor). Convex cells per slice are retained for display/QA; self-intersecting polygons may be repaired by polygonize (Shapely).",
         "metrics": M([("slices clipped", (summary.get("clipping") or {}).get("slices_clipped")),
                       ("candidate triangles", (summary.get("clipping") or {}).get("candidate_triangles")),
                       ("clipped triangles", (summary.get("clipping") or {}).get("clipped_triangles")),
                       ("cache hits", (summary.get("clipping") or {}).get("cache_hits"))])},
        {"id": "sampling", "title": "Point sampling + FPS", "layer": "points",
         "module": "track_pipeline/sampling.py",
         "description": "Area-weighted samples are drawn at sample_density_per_m2, allocated per clipped triangle, then farthest-point sampling caps each segment at max_points from a candidate pool of fps_candidate_cap (0 = exact density then FPS).",
         "metrics": M([("expected points (density×area)", exp_pts),
                       ("candidate points generated", cand_pts),
                       ("retained points", summary.get("points")),
                       ("fps-applied segments", summary.get("fps_segments")),
                       ("candidate-cap segments", summary.get("candidate_cap_segments")),
                       ("empty segments", summary.get("empty_segments")),
                       ("sample_density_per_m2", (summary.get("config") or {}).get("sample_density_per_m2")),
                       ("max_points / segment", (summary.get("config") or {}).get("max_points")),
                       ("fps_candidate_cap", (summary.get("config") or {}).get("fps_candidate_cap"))])},
        {"id": "frames", "title": "Canonical frames", "layer": "frames",
         "module": "track_pipeline/canonical.py",
         "description": "Each segment gets a right-handed checkpoint-local frame (forward/up/lateral) at the segment centroid (or checkpoint). Points are stored in this local frame as `points`, in world as `points_world`.",
         "metrics": M([("frames", summary.get("canonical_frames")),
                       ("canonical_origin_mode", (summary.get("config") or {}).get("canonical_origin_mode")),
                       ("primary_checkpoint_mode", (summary.get("config") or {}).get("primary_checkpoint_mode")),
                       ("start_mode", (summary.get("config") or {}).get("start_mode"))])},
        {"id": "graph", "title": "Graph assembly", "layer": "graph",
         "module": "track_pipeline/physical_graph.py · graph_features.py",
         "description": "Segments become graph nodes with the registry feature vector; adjacent segments along routes become forward edges (+ reverse edges if enabled). Item boxes are assigned to segments. g_i geometry embedding is deferred (L1G pretraining).",
         "metrics": M([("nodes", summary.get("graph_nodes")),
                       ("edges (with reverse)", summary.get("graph_edges")),
                       ("forward edges", graph.get("forward_edge_count")),
                       ("reverse edges", graph.get("reverse_edge_count")),
                       ("is cycle (physical)", graph.get("is_cycle")),
                       ("feature names", ", ".join(graph.get("feature_names", []) or [])),
                       ("item boxes assigned", f"{(summary.get('item_boxes') or {}).get('assigned')}/{(summary.get('item_boxes') or {}).get('total')}",
                        ),
                       ("g_i", ((graph.get("geometry_embedding") or {}).get("status")))])},
        {"id": "normalization", "title": "Normalization post-pass", "layer": "normalization",
         "module": "track_pipeline/normalization*.py",
         "description": "Dataset-wide scale-only normalization: points_normalized = points / scales and node/edge features are scaled per feature_registry rules, using moments over the complete source dataset (not per-track).",
         "metrics": M([("normalized", bool(norm)),
                       ("mode", (norm or {}).get("mode")),
                       ("point_count", (norm or {}).get("point_count")),
                       ("uniform_std_m", (norm or {}).get("uniform_std_m")),
                       ("scales", (norm or {}).get("scales")),
                       ("statistics tracks", len((norm or {}).get("statistics_tracks", []) or []))])},
    ]
    return {"track": entry["track"], "dataset_id": entry["dataset_id"],
            "stages": stages, "warnings": summary.get("warnings") or []}


# ----------------------------------------------------------------------------
# config schema for the hyperparameters UI
# ----------------------------------------------------------------------------

CONFIG_FIELDS = [
    # key, label, type, group, min, max, step, options, help
    ("target_length_m", "Target segment length (m)", "float", "Subdivision", 4, 200, 1, None, "Midline cut spacing. Smaller = more, shorter segments/nodes."),
    ("force_cut_at_splits", "Force cut at splits", "bool", "Subdivision", None, None, None, None, "Hard segment boundary where the checkpoint graph splits."),
    ("force_cut_at_merges", "Force cut at merges", "bool", "Subdivision", None, None, None, None, "Hard segment boundary where branches merge."),
    ("start_mode", "Start mode", "select", "Subdivision", None, None, None, ["kmp", "lap_counter"], "kmp projects the KTPT start onto the route; lap_counter starts at CP0."),
    ("sample_density_per_m2", "Sample density (pts/m²)", "float", "Sampling", 0, 400, 5, None, "Requested area density before candidate cap / FPS. 0 = topology-only."),
    ("max_points", "Max points / segment (FPS cap)", "int", "Sampling", 0, 8192, 128, None, "Final retained cap per segment. 0 disables FPS cap."),
    ("fps_candidate_cap", "FPS candidate cap", "int", "Sampling", 0, 32768, 256, None, "Candidate pool before FPS. 0 = exact density then FPS (can be very expensive)."),
    ("fps_metric", "FPS metric", "select", "Sampling", None, None, None, ["xyz", "xz"], "Distance used by farthest-point sampling."),
    ("random_seed", "Random seed", "int", "Sampling", 0, 999999, 1, None, "Sampling stream seed."),
    ("units_per_meter", "Units per meter", "float", "Geometry", 1, 1000, 1, None, "Raw KCL/KMP units per metre (authoring-scale convention)."),
    ("index_cell_size_m", "Index cell size (m)", "float", "Geometry", 1, 200, 1, None, "Spatial index cell size for clipping lookups."),
    ("max_grid_span_cells", "Max grid span (cells)", "int", "Geometry", 1, 256, 1, None, "Largest slice footprint vs index guard."),
    ("max_routes", "Max routes", "int", "Routes", 1, 512, 1, None, "Route enumeration cap."),
    ("max_route_edges", "Max route edges", "int", "Routes", 10, 10000, 10, None, "Route length cap in checkpoint edges."),
    ("canonical_origin_mode", "Canonical origin", "select", "Canonical graph", None, None, None, ["segment_centroid", "checkpoint"], "Local-frame origin per segment."),
    ("primary_checkpoint_mode", "Primary checkpoint", "select", "Canonical graph", None, None, None, ["nearest", "before"], "Checkpoint that defines the segment frame/lateral axis."),
    ("normalization_mode", "Normalization mode", "select", "Canonical graph", None, None, None, ["uniform", "per_axis"], "Dataset post-pass scaling (baseline statistics are reused)."),
    ("add_reverse_edges", "Add reverse edges", "bool", "Canonical graph", None, None, None, None, "Add reverse message-passing edges."),
    ("use_octree_prisms", "Use octree prisms only", "bool", "Geometry", None, None, None, None, "Exclude KCL prisms not referenced by the octree (stale records)."),
    ("include_collision_types", "Collision types (comma list, empty=all)", "types", "Geometry", None, None, None, None, "Optional KCL base-type filter, e.g. 0,3,6."),
]


def config_payload(entry=None):
    from track_pipeline.config import PipelineConfig
    defaults = PipelineConfig().to_dict()
    defaults["include_collision_types"] = None
    current = None
    if entry is not None:
        d = track_dir(entry)
        if (d / "track.json").exists():
            current = (read_json(d / "track.json").get("config") or {})
    fields = []
    for key, label, typ, group, lo, hi, step, options, help_ in CONFIG_FIELDS:
        fields.append({"key": key, "label": label, "type": typ, "group": group,
                       "min": lo, "max": hi, "step": step, "options": options, "help": help_})
    return {"fields": fields, "defaults": defaults, "current": current}


# ----------------------------------------------------------------------------
# jobs: recompute + upload processing
# ----------------------------------------------------------------------------

class Jobs:
    def __init__(self):
        self.jobs = {}
        self.lock = threading.Lock()

    def create(self, kind: str, track: str) -> str:
        jid = f"job-{int(time.time() * 1000)}-{len(self.jobs)}"
        with self.lock:
            self.jobs[jid] = {"id": jid, "kind": kind, "track": track, "status": "queued",
                              "stage": "queued", "error": None, "result": None,
                              "created": now_iso(), "_t0": time.time()}
        return jid

    def update(self, jid, **kw):
        with self.lock:
            if jid in self.jobs:
                self.jobs[jid].update(kw)

    def public(self, jid):
        with self.lock:
            j = self.jobs.get(jid)
            if not j:
                return None
            out = {k: v for k, v in j.items() if not k.startswith("_")}
            out["elapsed_s"] = round(time.time() - j["_t0"], 1)
            return out

    def run(self, jid, fn):
        def target():
            self.update(jid, status="running", stage="starting")
            try:
                result = fn(lambda stage: self.update(jid, stage=stage))
                self.update(jid, status="done", stage="done", result=result)
            except Exception as exc:
                traceback.print_exc()
                self.update(jid, status="error", stage="error", error=f"{type(exc).__name__}: {exc}")
        t = threading.Thread(target=target, daemon=True)
        t.start()
        return jid


JOBS = Jobs()


def coerce_config(base: dict, overrides: dict) -> dict:
    from track_pipeline.config import PipelineConfig
    allowed = set(PipelineConfig().to_dict().keys())
    merged = dict(base)
    unknown = []
    for k, v in (overrides or {}).items():
        if k not in allowed:
            unknown.append(k)
            continue
        merged[k] = v
    if unknown:
        raise ValueError(f"unknown config field(s): {unknown}")
    # type coercion based on defaults
    defaults = PipelineConfig().to_dict()
    for k, dv in defaults.items():
        v = merged.get(k)
        if v is None:
            continue
        if isinstance(dv, bool):
            merged[k] = bool(v)
        elif isinstance(dv, int) and not isinstance(dv, bool):
            merged[k] = int(v)
        elif isinstance(dv, float):
            merged[k] = float(v)
        elif k == "include_collision_types":
            if isinstance(v, str):
                vals = [int(x) for x in re.findall(r"-?\d+", v)]
                merged[k] = tuple(vals) if vals else None
            elif isinstance(v, (list, tuple)):
                merged[k] = tuple(int(x) for x in v) if v else None
    # safety guard: exact-density FPS (cap 0) can explode memory
    if int(merged.get("fps_candidate_cap", 1) or 0) == 0 and float(merged.get("sample_density_per_m2", 0) or 0) > 0:
        # rough upper bound from baseline areas handled by caller if desired;
        # here only a coarse absolute guard on density
        if float(merged["sample_density_per_m2"]) > 50:
            raise ValueError(
                "fps_candidate_cap=0 with density>50 pts/m² can explode memory "
                "(exact density then FPS). Use a non-zero candidate cap.")
    cfg = PipelineConfig(**merged)
    cfg.validate()
    out = cfg.to_dict()
    if out.get("include_collision_types") is not None:
        out["include_collision_types"] = list(out["include_collision_types"])
    return out


def compute_diff(parent_entry: dict, new_dir: Path, new_track: str, cfg: dict) -> dict:
    parent_dir = track_dir(parent_entry)
    def nodes_of(d):
        p = d / "graph_nodes.jsonl"
        return read_jsonl(p) if p.exists() else []
    def segs_of(d):
        p = d / "segments.jsonl"
        return read_jsonl(p) if p.exists() else []
    pn, nn = nodes_of(parent_dir), nodes_of(Path(new_dir))
    ps, ns = segs_of(parent_dir), segs_of(Path(new_dir))
    def cents(nodes):
        return np.array([n.get("centroid_world") or [0, 0, 0] for n in nodes], dtype=float)
    pc, nc = cents(pn), cents(nn)
    threshold = max(5.0, float(cfg.get("target_length_m", 36)) / 2.0)
    matches, unmatched_new = [], []
    disp = []
    if len(pc) and len(nc):
        from scipy.spatial import cKDTree
        tree_p = cKDTree(pc)
        dists, idxs = tree_p.query(nc)
        tree_n = cKDTree(nc)
        dists_rev, _ = tree_n.query(pc)
        for i, (dist, j) in enumerate(zip(dists, idxs)):
            matched = bool(dist <= threshold)
            matches.append({"new_id": int(nn[i].get("node_id", i)),
                            "parent_id": int(pn[int(j)].get("node_id", int(j))),
                            "distance_m": round(float(dist), 3), "matched": matched})
            if matched:
                disp.append(float(dist))
            else:
                unmatched_new.append(int(nn[i].get("node_id", i)))
        unmatched_parent = [int(pn[i].get("node_id", i)) for i, d0 in enumerate(dists_rev) if d0 > threshold]
    else:
        unmatched_parent = [int(n.get("node_id", i)) for i, n in enumerate(pn)]
    def tot(segs, key):
        return round(sum(float(s.get(key, 0) or 0) for s in segs), 1)
    p_sum = read_json(parent_dir / "track.json") if (parent_dir / "track.json").exists() else {}
    n_sum = read_json(Path(new_dir) / "track.json") if (Path(new_dir) / "track.json").exists() else {}
    return {
        "threshold_m": threshold,
        "parent_dataset_id": parent_entry["dataset_id"],
        "parent_nodes": len(pn), "new_nodes": len(nn),
        "matched_new": int(len(disp)),
        "unmatched_new_ids": unmatched_new,
        "unmatched_parent_ids": unmatched_parent,
        "displacement_m": {
            "mean": round(float(np.mean(disp)), 3) if disp else None,
            "median": round(float(np.median(disp)), 3) if disp else None,
            "p90": round(float(np.percentile(disp, 90)), 3) if disp else None,
            "max": round(float(np.max(disp)), 3) if disp else None,
        },
        "parent": {"segments": p_sum.get("segments"), "points": p_sum.get("points"),
                   "edges": p_sum.get("graph_edges"), "routes": p_sum.get("routes"),
                   "empty_segments": p_sum.get("empty_segments"),
                   "area_m2": tot(ps, "area_m2"), "unique_length_m": tot(ps, "length_m"),
                   "warnings": len(p_sum.get("warnings") or [])},
        "new": {"segments": n_sum.get("segments"), "points": n_sum.get("points"),
                "edges": n_sum.get("graph_edges"), "routes": n_sum.get("routes"),
                "empty_segments": n_sum.get("empty_segments"),
                "area_m2": tot(ns, "area_m2"), "unique_length_m": tot(ns, "length_m"),
                "warnings": len(n_sum.get("warnings") or [])},
        "matches": matches,
        "parent_centroids": pc.tolist(),
        "parent_node_ids": [int(n.get("node_id", i)) for i, n in enumerate(pn)],
    }


def run_pipeline_to_dir(track: str, kcl_path: Path, kmp_record: dict, cfg_dict: dict,
                        dest_dir: Path, stage_cb) -> dict:
    from track_pipeline.config import PipelineConfig
    from track_pipeline.pipeline import TrackPipeline
    from track_pipeline.writer import DatasetWriter
    cfg_in = dict(cfg_dict)
    if isinstance(cfg_in.get("include_collision_types"), list):
        cfg_in["include_collision_types"] = tuple(cfg_in["include_collision_types"])
    config = PipelineConfig(**cfg_in)
    config.validate()
    try:
        kcl_str = str(Path(kcl_path).relative_to(ROOT))
    except Exception:
        kcl_str = str(kcl_path)
    stage_cb("TrackPipeline.compute_track (mesh → checkpoints/graph → routes → subdivision → clipping → sampling → canonical frames → graph assembly)")
    result = TrackPipeline(config).compute_track(track_name=track, kcl_path=kcl_str, kmp_record=kmp_record)
    stage_cb("DatasetWriter: serializing track directory (segments/graph/mesh + contract validation)")
    summary = DatasetWriter().write(result, dest_dir)
    normalized = False
    norm_error = None
    try:
        stage_cb("Normalization post-pass with baseline dataset statistics")
        apply_baseline_normalization(Path(dest_dir).parent, track, str(config.normalization_mode))
        normalized = True
    except Exception as exc:  # dataset stays usable unnormalized
        norm_error = f"{type(exc).__name__}: {exc}"
    summary = dict(summary)
    summary["_viz_normalized"] = normalized
    if norm_error:
        summary["_viz_normalization_error"] = norm_error
    return summary


def recompute_job_fn(job_id, parent_entry, overrides):
    def fn(stage_cb):
        track = parent_entry["track"]
        # base config: parent track's own config if available else defaults
        pdir = track_dir(parent_entry)
        base_cfg = {}
        if (pdir / "track.json").exists():
            base_cfg = read_json(pdir / "track.json").get("config") or {}
        if not base_cfg:
            from track_pipeline.config import PipelineConfig
            base_cfg = PipelineConfig().to_dict()
            base_cfg["include_collision_types"] = None
        merged = coerce_config(base_cfg, overrides)
        record, kcl_path = kmp_record_for(parent_entry)
        dest_root = RECOMPUTE_ROOT / job_id
        dest_dir = dest_root / track
        dest_root.mkdir(parents=True, exist_ok=True)
        summary = run_pipeline_to_dir(track, Path(kcl_path), record, merged, dest_dir, stage_cb)
        normalized = bool(summary.get("_viz_normalized"))
        sidecar = {
            "type": "recompute", "parent_dataset_id": parent_entry["dataset_id"],
            "parent_track": track, "created": now_iso(),
            "config_overrides": overrides, "normalized": normalized,
            "kcl_path": str(Path(kcl_path).relative_to(ROOT)) if str(kcl_path).startswith(str(ROOT)) else str(kcl_path),
            "kmp_source": record.get("source"),
        }
        norm_error = summary.get("_viz_normalization_error")
        if norm_error:
            sidecar["normalization_error"] = norm_error
        (dest_root / "source.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        stage_cb("Computing graph diff vs parent dataset")
        try:
            diff = compute_diff(parent_entry, dest_dir, track, merged)
        except Exception as exc:
            diff = {"error": f"{type(exc).__name__}: {exc}"}
        (dest_root / "diff.json").write_text(json.dumps(diff, indent=2), encoding="utf-8")
        pub_summary = {k: v for k, v in summary.items() if not k.startswith("_viz")}
        return {
            "dataset_id": f"recompute:{job_id}:{track}",
            "track": track,
            "normalized": normalized,
            "config": merged,
            "summary": pub_summary,
            "diff": diff,
        }
    return fn


def upload_job_fn(job_id, track, szs_path: Path, original_name: str, file_sha: str):
    def fn(stage_cb):
        from kcl_parser.kcl_extract import extract_kcl_from_szs, write_kcl_npz
        from kmp_parser.extract import extract_track
        from track_pipeline.config import PipelineConfig
        work = CUSTOM_WORK / track
        kcl_dir = work / "kcl"
        kcl_dir.mkdir(parents=True, exist_ok=True)
        stage_cb("kcl_parser: extracting course.kcl from SZS")
        res = extract_kcl_from_szs(str(szs_path), only_course=True)
        kcls = res.get("kcls") or []
        course = [k for k in kcls if k.get("is_course_kcl")] or kcls
        if len(course) != 1:
            raise ValueError(f"expected exactly one course.kcl, found {len(course)} (all kcls: {[k.get('arc_path') for k in kcls]})")
        kcl_path = kcl_dir / f"{track}__course.npz"
        write_kcl_npz(course[0], kcl_path, compress=True, full=False)
        stage_cb("kmp_parser: extracting course.kmp checkpoints")
        record = extract_track(str(szs_path))
        if record.get("error"):
            raise ValueError(f"KMP extraction failed: {record['error']}")
        rec_path = work / "kmp_record.json"
        rec_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        base_cfg = PipelineConfig().to_dict()
        base_cfg["include_collision_types"] = None
        dest_dir = CUSTOM_ROOT / track
        summary = run_pipeline_to_dir(track, kcl_path, record, base_cfg, dest_dir, stage_cb)
        normalized = bool(summary.get("_viz_normalized"))
        sidecar = {
            "type": "custom", "original_filename": original_name,
            "szs_path": str(szs_path.relative_to(ROOT)) if str(szs_path).startswith(str(ROOT)) else str(szs_path),
            "szs_sha256": file_sha, "created": now_iso(), "normalized": normalized,
            "kcl_path": str(kcl_path.relative_to(ROOT)),
            "kmp_record_path": str(rec_path.relative_to(ROOT)),
        }
        if summary.get("_viz_normalization_error"):
            sidecar["normalization_error"] = summary["_viz_normalization_error"]
        (dest_dir / "source.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        pub_summary = {k: v for k, v in summary.items() if not k.startswith("_viz")}
        return {"dataset_id": f"custom:{track}", "track": track, "normalized": normalized,
                "config": base_cfg, "summary": pub_summary}
    return fn


# ----------------------------------------------------------------------------
# HTTP handler
# ----------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "KGTViz/1.0"
    protocol_version = "HTTP/1.1"

    # -- plumbing ------------------------------------------------------------
    def log_message(self, fmt, *args):  # keep console tidy but useful
        sys.stderr.write("[viz] %s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code, body: bytes, ctype="application/json", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        headers = {"Cache-Control": "no-store"}
        if len(body) > 16384 and "gzip" in (self.headers.get("Accept-Encoding") or ""):
            body = gzip.compress(body, compresslevel=6)
            headers["Content-Encoding"] = "gzip"
        self._send(code, body, "application/json", headers)

    def _error(self, code, message):
        self._json({"error": message}, code=code)

    def _read_json_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        raw = self.rfile.read(n)
        return json.loads(raw.decode("utf-8")) if raw else {}

    # -- routing -------------------------------------------------------------
    def do_GET(self):
        try:
            self._route_get()
        except BrokenPipeError:
            pass
        except Exception as exc:
            traceback.print_exc()
            try:
                self._error(500, f"{type(exc).__name__}: {exc}")
            except Exception:
                pass

    def do_POST(self):
        try:
            self._route_post()
        except BrokenPipeError:
            pass
        except Exception as exc:
            traceback.print_exc()
            try:
                self._error(500, f"{type(exc).__name__}: {exc}")
            except Exception:
                pass

    def _route_get(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)
        def q(name, default=None):
            v = qs.get(name)
            return v[0] if v else default

        if path == "/api/health":
            return self._json({"ok": True, "root": str(ROOT)})
        if path == "/api/tracks":
            reg = scan_datasets()
            items = []
            for e in reg.values():
                items.append({
                    "dataset_id": e["dataset_id"], "track": e["track"], "source": e["source"],
                    "parent_track": e.get("parent_track"), "job_id": e.get("job_id"),
                    "normalized": e.get("normalized", False),
                    "summary": e["summary_file"],
                    "created": (e.get("sidecar") or {}).get("created"),
                    "original_filename": (e.get("sidecar") or {}).get("original_filename"),
                })
            order = {"baseline": 0, "custom": 1, "recompute": 2}
            items.sort(key=lambda x: (order.get(x["source"], 9), x["track"].lower(), x["dataset_id"]))
            return self._json({"tracks": items})

        m = re.match(r"^/api/jobs/([^/]+)$", path)
        if m:
            job = JOBS.public(m.group(1))
            if job is None:
                return self._error(404, "unknown job")
            return self._json(job)

        if path.startswith("/api/"):
            ds = q("dataset") or q("dataset_id")
            if not ds:
                return self._error(400, "missing ?dataset=<dataset_id>")
            try:
                entry = resolve(ds)
            except Exception as exc:
                return self._error(404, str(exc))
            if path == "/api/detail":
                return self._json(detail_payload(entry))
            if path == "/api/points.bin":
                body = points_bundle(entry)
                return self._send(200, body, "application/octet-stream",
                                  {"Cache-Control": "private, max-age=300"})
            if path == "/api/mesh.bin":
                body = mesh_bundle(entry)
                return self._send(200, body, "application/octet-stream",
                                  {"Cache-Control": "private, max-age=300"})
            if path == "/api/checkpoints":
                return self._json(checkpoints_payload(entry))
            if path == "/api/steps":
                return self._json(steps_payload(entry))
            if path == "/api/config":
                return self._json(config_payload(entry))
            if path == "/api/diff":
                if entry["source"] != "recompute":
                    return self._error(404, "diff only available for recompute datasets")
                diff_path = track_dir(entry).parent / "diff.json"
                if not diff_path.exists():
                    return self._error(404, "no diff.json for this recompute dataset")
                return self._json(read_json(diff_path))
            m2 = re.match(r"^/api/segment/(\d+)$", path)
            if m2:
                return self._json(segment_payload(entry, int(m2.group(1))))
            return self._error(404, f"unknown api path {path}")

        # static files
        if path == "/":
            path = "/index.html"
        if path.startswith("/static/"):
            target = (STATIC_DIR / path[len("/static/"):]).resolve()
            base = STATIC_DIR.resolve()
        elif path.startswith("/vendor/"):
            target = (VENDOR_DIR / path[len("/vendor/"):]).resolve()
            base = VENDOR_DIR.resolve()
        elif path == "/index.html" or path.endswith(".js") or path.endswith(".html"):
            target = (STATIC_DIR / Path(path).name).resolve()
            base = STATIC_DIR.resolve()
        else:
            return self._error(404, "not found")
        if not (str(target) == str(base) or str(target).startswith(str(base) + "/")):
            return self._error(403, "forbidden")
        if not target.is_file():
            return self._error(404, "file not found")
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if target.suffix == ".js":
            ctype = "text/javascript; charset=utf-8"
        body = target.read_bytes()
        return self._send(200, body, ctype, {"Cache-Control": "no-cache"})

    def _route_post(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)
        if path == "/api/recompute":
            body = self._read_json_body()
            ds = body.get("dataset_id") or body.get("dataset")
            overrides = body.get("config") or {}
            if not ds:
                return self._error(400, "missing dataset_id")
            try:
                entry = resolve(ds)
            except Exception as exc:
                return self._error(404, str(exc))
            # validate eagerly so the client gets a fast 400
            pdir = track_dir(entry)
            base_cfg = {}
            if (pdir / "track.json").exists():
                base_cfg = read_json(pdir / "track.json").get("config") or {}
            try:
                coerce_config(base_cfg or {}, overrides)
            except Exception as exc:
                return self._error(400, str(exc))
            jid = JOBS.create("recompute", entry["track"])
            JOBS.run(jid, recompute_job_fn(jid, entry, overrides))
            return self._json({"job_id": jid, "status": "queued"}, code=202)

        if path == "/api/upload-szs":
            filename = unquote(self.headers.get("X-Filename") or qs.get("filename", ["track.szs"])[0])
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return self._error(400, "empty upload body")
            if length > 200 * 1024 * 1024:
                return self._error(413, "upload too large (>200 MB)")
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            tmp = UPLOAD_DIR / f".upload-{int(time.time()*1000)}.bin"
            remaining = length
            with open(tmp, "wb") as fh:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    fh.write(chunk)
                    remaining -= len(chunk)
            try:
                magic = tmp.read_bytes()[:4]
                if magic[:2] == b"PK":  # zip containing an .szs
                    with zipfile.ZipFile(tmp) as z:
                        members = [n for n in z.namelist() if n.lower().endswith(".szs")]
                        if not members:
                            tmp.unlink(missing_ok=True)
                            return self._error(400, "ZIP contains no .szs file")
                        data = z.read(members[0])
                        if not filename.lower().endswith(".szs"):
                            filename = Path(members[0]).name
                    tmp.write_bytes(data)
                    magic = data[:4]
                if magic != b"Yaz0":
                    tmp.unlink(missing_ok=True)
                    return self._error(400, f"not a Yaz0/SZS file (magic={magic!r})")
                file_sha = sha256_file(tmp)
                base_track = sanitize_stem(filename)
                # unique track name among custom datasets with different content
                track = base_track
                reg = scan_datasets()
                n = 2
                while True:
                    existing = reg.get(f"custom:{track}")
                    if not existing:
                        break
                    side = existing.get("sidecar") or {}
                    if side.get("szs_sha256") == file_sha:
                        tmp.unlink(missing_ok=True)
                        jid = JOBS.create("upload", track)
                        # already processed: fabricate a done job
                        JOBS.update(jid, status="done", stage="done",
                                    result={"dataset_id": f"custom:{track}", "track": track,
                                            "normalized": bool(existing.get("normalized")),
                                            "already_existed": True})
                        return self._json({"job_id": jid, "status": "done", "track": track}, code=202)
                    track = f"{base_track}_{n}"
                    n += 1
                dest = UPLOAD_DIR / f"{track}.szs"
                tmp.replace(dest)
                jid = JOBS.create("upload", track)
                JOBS.run(jid, upload_job_fn(jid, track, dest, filename, file_sha))
                return self._json({"job_id": jid, "status": "queued", "track": track}, code=202)
            except Exception:
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass
                raise

        return self._error(404, "not found")


def main():
    ap = argparse.ArgumentParser(description="MKW track pipeline visualization backend")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5173)
    args = ap.parse_args()
    os.chdir(ROOT)  # pipeline inputs/outputs use repo-relative paths
    for d in (CUSTOM_ROOT, RECOMPUTE_ROOT, UPLOAD_DIR, CUSTOM_WORK):
        d.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[viz] http://{args.host}:{args.port}/  (root={ROOT})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
