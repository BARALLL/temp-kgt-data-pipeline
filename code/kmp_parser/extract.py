"""High level API: SZS file -> KMP data.

Typical usage::

    from mkwtool import extract_track

    track = extract_track("some_track.szs")
    for cp in track["checkpoints"]:
        print(cp["left"], cp["right"], cp["type"])
    print(track["start_points"])   # KTPT kart start positions
    print(track["item_boxes"])     # GOBJ objects with object_id 101
    print(track["stage_info"])     # lap count, speed modifier, ...

or for a whole collection::

    from mkwtool import load_tracks

    for track in load_tracks("kmp.jsonl"):
        ...
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from typing import Iterable, Iterator, List, Optional, Tuple

from . import yaz0
from .u8 import U8Error, U8Header, is_u8, parse_index, read_header, read_file
from .kmp import Kmp, KmpError, is_kmp, parse_kmp

__all__ = [
    "extract_track",
    "extract_from_bytes",
    "load_tracks",
    "TrackError",
]


class TrackError(ValueError):
    """Raised when a file cannot be processed into checkpoint data."""


# ---------------------------------------------------------------------------
# Container loading: .szs / .arc / raw .kmp -> KMP bytes
# ---------------------------------------------------------------------------

def _decompress_until_kmp(data: bytes) -> Tuple[bytes, str, bytes]:
    """Yaz0-decompress just far enough to pull the KMP file out of the U8.

    Returns (kmp_bytes, kmp_path, decompressed_prefix). Falls back to a full
    decompression when the archive cannot be indexed early.
    """
    gen = yaz0.decompress_iter(data)
    out = bytearray()
    header: Optional[U8Header] = None
    header_checked = False
    index = None
    kmp_path = None
    kmp_range = None  # (offset, size)

    for chunk in gen:
        out += chunk

        if not header_checked and len(out) >= 16:
            header_checked = True
            if is_u8(out):
                try:
                    header = read_header(out)
                except U8Error:
                    header = None  # garbage header -> full decompress below

        if header is not None and index is None and len(out) >= header.nodes_end:
            try:
                idx = parse_index(out, header)
                kmp_path, kmp_off, kmp_size = idx.find_kmp()
                index, kmp_range = idx, (kmp_off, kmp_size)
            except U8Error:
                # Broken index: decode everything and try once more at the end.
                header = None
                index = None

        if kmp_range is not None and len(out) >= kmp_range[0] + kmp_range[1]:
            break
    else:
        # Generator exhausted without early exit (full output in `out`).
        pass

    if index is None or kmp_range is None:
        # Not a U8 archive, or the early parse failed: finish decompressing
        # and index the complete output.
        for chunk in gen:
            out += chunk
        if not is_u8(out):
            raise TrackError(
                f"not a U8 archive (first bytes: {bytes(out[:4])!r})"
            )
        index = parse_index(bytes(out))
        kmp_path, kmp_off, kmp_size = index.find_kmp()
        kmp_range = (kmp_off, kmp_size)

    kmp_off, kmp_size = kmp_range
    if kmp_off + kmp_size > len(out):
        raise TrackError("archive is truncated (KMP extends past end)")
    return bytes(out[kmp_off:kmp_off + kmp_size]), kmp_path, bytes(out)


def load_kmp_bytes(data: bytes) -> Tuple[bytes, Optional[str]]:
    """Return (kmp_bytes, archive_path_or_None) from raw file contents."""
    if yaz0.is_yaz0(data):
        kmp_bytes, path, _ = _decompress_until_kmp(data)
        return kmp_bytes, path
    if is_u8(data):
        index = parse_index(data)
        path, _, _ = index.find_kmp()
        return read_file(data, index, path), path
    if is_kmp(data):
        return data, None
    raise TrackError(
        f"unrecognized file format (first bytes: {data[:4]!r}); expected "
        "Yaz0, U8 or KMP"
    )


# ---------------------------------------------------------------------------
# KMP result building
# ---------------------------------------------------------------------------

def _strip_underscores(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _classify_type(t: int) -> Tuple[str, Optional[int]]:
    """Map a CKPT type byte to (kind, key_number)."""
    if t == 0:
        return "lap_counter", None
    if t == 0xFF:
        return "regular", None
    return "key_checkpoint", t


def _clean_links(values: Iterable[int]) -> List[int]:
    return [v for v in values if v != 0xFF]


def _cross(ax: float, az: float, bx: float, bz: float, cx: float, cz: float) -> float:
    return (bx - ax) * (cz - az) - (bz - az) * (cx - ax)


def _quad_is_convex(L1, R1, L2, R2, eps: float = 1e-3) -> Optional[bool]:
    """Convexity of the quadrilateral L1 -> R1 -> R2 -> L2.

    Returns None when the quad is degenerate (zero area / zero width).
    """
    pts = (L1, R1, R2, L2)
    signs = []
    for i in range(4):
        ax, az = pts[i]
        bx, bz = pts[(i + 1) % 4]
        cx, cz = pts[(i + 2) % 4]
        c = _cross(ax, az, bx, bz, cx, cz)
        if c > eps:
            signs.append(1)
        elif c < -eps:
            signs.append(-1)
    if not signs:
        return None  # fully degenerate
    if any(s < 0 for s in signs) and any(s > 0 for s in signs):
        return False
    return True


def _build_start_points(kmp: Kmp) -> List[dict]:
    """KTPT: kart start positions."""
    return [
        {
            "index": i,
            "position": e["position"],
            "rotation": e["rotation"],
            "player_index": e["player_index"],
        }
        for i, e in enumerate(kmp.entries("KTPT"))
    ]


def _build_path_points(kmp: Kmp, section: str) -> List[dict]:
    """ENPT / ITPT: enemy / item path points (flat list)."""
    points: List[dict] = []
    for i, e in enumerate(kmp.entries(section)):
        point = {"index": i}
        point.update(_strip_underscores(e))
        points.append(point)
    return points


def _build_paths(kmp: Kmp, section: str) -> List[dict]:
    """ENPH / ITPH: enemy / item path groupings."""
    paths: List[dict] = []
    for i, e in enumerate(kmp.entries(section)):
        start, length = e["start"], e["length"]
        paths.append({
            "index": i,
            "start": start,
            "length": length,
            "prev_paths": _clean_links(e["prev_groups"]),
            "next_paths": _clean_links(e["next_groups"]),
            "link_flags": e["link_flags"],
            "points": list(range(start, start + length)),
        })
    return paths


def _build_cannon_points(kmp: Kmp) -> List[dict]:
    """CNPT: cannon points."""
    return [
        {
            "index": i,
            "destination": e["destination"],
            "rotation": e["rotation"],
            "id": e["id"],
            "shoot_effect": e["shoot_effect"],
        }
        for i, e in enumerate(kmp.entries("CNPT"))
    ]


def _build_game_objects(kmp: Kmp) -> List[dict]:
    """GOBJ: game objects (item boxes are object_id 101)."""
    objects: List[dict] = []
    for i, e in enumerate(kmp.entries("GOBJ")):
        route = e["route"]
        objects.append({
            "index": i,
            "object_id": e["object_id"],
            "position": e["position"],
            "rotation": e["rotation"],
            "scale": e["scale"],
            "route": None if route == 0xFFFF else route,
            "settings": e["settings"],
            "presence_flags": e["presence_flags"],
        })
    return objects


def _speed_modifier(speed_mod_u16: int) -> Tuple[float, float]:
    """Decode the STGI speed modifier.

    The u16 holds the two most-significant bytes of a big-endian float (the
    low two bytes are always zero). A stored 0.0 means the effective factor
    is 1.0 (backwards compatibility with tracks that do not set it).
    Returns (effective, raw).
    """
    raw = struct.unpack(">f", struct.pack(">H", speed_mod_u16) + b"\x00\x00")[0]
    return (raw if raw != 0.0 else 1.0), raw


def build_kmp_data(kmp: Kmp) -> dict:
    """Build the full KMP payload (checkpoints plus every other section)."""
    raw_ckpts = kmp.entries("CKPT")
    raw_groups = kmp.entries("CKPH")
    raw_respawns = kmp.entries("JGPT")
    raw_stage = kmp.entries("STGI")

    n = len(raw_ckpts)

    # --- groups -----------------------------------------------------------
    group_of: List[Optional[int]] = [None] * n
    groups: List[dict] = []
    group_overlaps: List[int] = []
    group_bounds: List[int] = []
    for gi, g in enumerate(raw_groups):
        start, length = g["start"], g["length"]
        end = start + length
        if length == 0 or end > n:
            group_bounds.append(gi)
        members = []
        for ci in range(start, min(end, n)):
            if group_of[ci] is not None:
                group_overlaps.append(ci)
            group_of[ci] = gi
            members.append(ci)
        groups.append({
            "index": gi,
            "start": start,
            "length": length,
            "prev_groups": _clean_links(g["prev_groups"]),
            "next_groups": _clean_links(g["next_groups"]),
            "checkpoints": members,
        })

    uncovered = [i for i in range(n) if group_of[i] is None] if groups else []

    # --- checkpoints ------------------------------------------------------
    checkpoints: List[dict] = []
    lap_counters: List[int] = []
    key_checkpoints: List[int] = []
    respawn_refs: set = set()
    zero_width: List[int] = []
    respawn_out_of_range: set = set()

    for i, e in enumerate(raw_ckpts):
        lx, lz = e["left"]
        rx, rz = e["right"]
        width = math.hypot(rx - lx, rz - lz)
        if width <= 1e-6:
            zero_width.append(i)
        respawn = e["respawn_index"]
        respawn_refs.add(respawn)
        if respawn >= len(raw_respawns):
            respawn_out_of_range.add(respawn)
        kind, key_number = _classify_type(e["type"])
        if kind == "lap_counter":
            lap_counters.append(i)
        elif kind == "key_checkpoint":
            key_checkpoints.append(i)
        checkpoints.append({
            "index": i,
            "left": [lx, lz],
            "right": [rx, rz],
            "center": [(lx + rx) / 2.0, (lz + rz) / 2.0],
            "width": width,
            "respawn_index": respawn,
            "type_raw": e["type"],
            "type": kind,
            "key_number": key_number,
            "prev": None if e["prev"] == 0xFF else e["prev"],
            "next": None if e["next"] == 0xFF else e["next"],
            "group": group_of[i],
        })

    # --- prev/next link validation ---------------------------------------
    link_out_of_range: List[int] = []
    link_mismatches: List[List[int]] = []
    for i, e in enumerate(raw_ckpts):
        nx, pv = e["next"], e["prev"]
        if nx != 0xFF:
            if nx >= n:
                link_out_of_range.append(i)
            elif raw_ckpts[nx]["prev"] != i:
                link_mismatches.append([i, nx])
        if pv != 0xFF:
            if pv >= n:
                link_out_of_range.append(i)
            elif raw_ckpts[pv]["next"] != i:
                link_mismatches.append([pv, i])

    # --- quadrilaterals (for convexity validation) ------------------------
    # Within-group transitions: checkpoint i -> its `next`.
    quads: List[Tuple[int, int]] = []
    for i, e in enumerate(raw_ckpts):
        if e["next"] != 0xFF and e["next"] < n:
            quads.append((i, e["next"]))
    # Group transitions: last checkpoint of a group -> first of each next group.
    for g in groups:
        if g["length"] <= 0:
            continue
        last = g["checkpoints"][-1]
        if raw_ckpts[last]["next"] != 0xFF:
            continue  # not actually the end of the sequence
        for ng in g["next_groups"]:
            if ng < len(groups) and groups[ng]["checkpoints"]:
                quads.append((last, groups[ng]["checkpoints"][0]))

    nonconvex: List[int] = []
    for a, b in quads:
        if _quad_is_convex(
            raw_ckpts[a]["left"], raw_ckpts[a]["right"],
            raw_ckpts[b]["left"], raw_ckpts[b]["right"],
        ) is False:
            nonconvex.append(a)

    # --- warnings / validation -------------------------------------------
    warnings: List[str] = []
    if n == 0:
        warnings.append("no_checkpoints")
    if not lap_counters:
        warnings.append("no_lap_counter")
    if len(lap_counters) > 1:
        warnings.append("multiple_lap_counters")
    if not groups and n:
        warnings.append("no_checkpoint_groups")
    if group_overlaps:
        warnings.append("group_overlap")
    if group_bounds:
        warnings.append("group_out_of_bounds")
    if uncovered:
        warnings.append("checkpoints_outside_groups")
    if respawn_out_of_range:
        warnings.append("respawn_index_out_of_range")
    if link_out_of_range or link_mismatches:
        warnings.append("prev_next_link_error")
    if nonconvex:
        warnings.append("nonconvex_quadrilateral")
    if zero_width:
        warnings.append("zero_width_checkpoint")

    validation = {
        "warnings": warnings,
        "respawn_indices_out_of_range": sorted(respawn_out_of_range),
        "checkpoints_outside_groups": uncovered,
        "group_overlaps": sorted(set(group_overlaps)),
        "groups_out_of_bounds": group_bounds,
        "prev_next_out_of_range": sorted(set(link_out_of_range)),
        "prev_next_mismatches": link_mismatches,
        "nonconvex_quadrilateral_at": sorted(set(nonconvex)),
        "zero_width_at": zero_width,
    }

    # --- respawn points ---------------------------------------------------
    respawns = [
        {
            "index": i,
            "position": r["position"],
            "rotation": r["rotation"],
            "id": r["id"],
            "user_data": r["user_data"],
        }
        for i, r in enumerate(raw_respawns)
    ]

    # --- stage info -------------------------------------------------------
    stage_info = None
    if raw_stage:
        s = raw_stage[0]
        speed_eff, speed_raw = _speed_modifier(s["speed_mod"])
        stage_info = {
            "lap_count": s["lap_count"],
            "pole_position": "right" if s["pole_position"] else "left",
            "narrow_mode": bool(s["narrow_mode"]),
            "lens_flare": bool(s["lens_flare"]),
            "flare_color": s["flare_color"],
            "flare_alpha": s["flare_alpha"],
            "speed_modifier": speed_eff,
            "speed_modifier_raw": speed_raw,
            "speed_modifier_u16": s["speed_mod"],
            "unknown_09": s["unknown_09"],
        }

    # --- remaining sections ----------------------------------------------
    start_points = _build_start_points(kmp)
    enemy_path_points = _build_path_points(kmp, "ENPT")
    enemy_paths = _build_paths(kmp, "ENPH")
    item_path_points = _build_path_points(kmp, "ITPT")
    item_paths = _build_paths(kmp, "ITPH")
    cannon_points = _build_cannon_points(kmp)
    game_objects = _build_game_objects(kmp)
    item_boxes = [o for o in game_objects if o["object_id"] == 101]

    counts = {
        "checkpoints": n,
        "groups": len(groups),
        "respawn_points": len(respawns),
        "lap_counters": len(lap_counters),
        "key_checkpoints": len(key_checkpoints),
        "start_points": len(start_points),
        "enemy_path_points": len(enemy_path_points),
        "enemy_paths": len(enemy_paths),
        "item_path_points": len(item_path_points),
        "item_paths": len(item_paths),
        "cannon_points": len(cannon_points),
        "game_objects": len(game_objects),
        "item_boxes": len(item_boxes),
    }

    return {
        "counts": counts,
        "checkpoints": checkpoints,
        "checkpoint_groups": groups,
        "respawn_points": respawns,
        "stage_info": stage_info,
        "validation": validation,
        "start_points": start_points,
        "enemy_path_points": enemy_path_points,
        "enemy_paths": enemy_paths,
        "item_path_points": item_path_points,
        "item_paths": item_paths,
        "cannon_points": cannon_points,
        "game_objects": game_objects,
        "item_boxes": item_boxes,
    }


# Backwards-compatible alias (the builder used to be checkpoint-only).
build_checkpoints = build_kmp_data


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def extract_from_bytes(data: bytes, source: str = "<bytes>",
                       with_hash: bool = True) -> dict:
    """Extract checkpoint data from raw file contents (.szs/.arc/.kmp)."""
    result: dict = {"source": source, "error": None}
    if with_hash:
        result["sha256"] = hashlib.sha256(data).hexdigest()
    result["size"] = len(data)
    try:
        kmp_bytes, kmp_path = load_kmp_bytes(data)
        result["kmp_path"] = kmp_path
        kmp = parse_kmp(kmp_bytes)
        result["kmp_header"] = {
            "magic": kmp.magic,
            "file_length": kmp.file_length,
            "version": kmp.version,
            "header_length": kmp.header_length,
            "section_count": kmp.section_count,
            "sections": [
                {"name": s.name, "count": s.count, "extra": s.extra}
                for s in kmp.sections
            ],
        }
        result.update(build_kmp_data(kmp))
    except (TrackError, KmpError, U8Error, yaz0.Yaz0Error,
            ValueError, struct.error) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def extract_track(path: str, with_hash: bool = True) -> dict:
    """Extract checkpoint data from a file on disk."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        return {
            "source": path,
            "error": f"{type(exc).__name__}: {exc}",
            "sha256": None,
            "size": None,
        }
    return extract_from_bytes(data, source=path, with_hash=with_hash)


def load_tracks(path: str) -> Iterator[dict]:
    """Iterate over the tracks of a JSONL file produced by the CLI."""
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)
