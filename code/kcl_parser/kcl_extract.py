#!/usr/bin/env python3
"""
kcl_extract.py — Extract full KCL (collision) data from Mario Kart Wii
custom-track .szs files, in batch, for downstream Python analysis.

Pipeline per .szs file:
    SZS  = Yaz0-compressed ARC/U8 archive
    ARC  -> list of files inside (course.kcl + object *.kcl, course.kmp, ...)
    KCL  -> header + positions + normals + triangular prisms + octree (block data)
    prism -> decoded triangle (Vertex1/2/3) via face/edge normals (see mkwiiki KCL page)

Output per KCL file (default: one .npz per KCL + manifest.jsonl):
    positions          (N,3) float32   raw position vectors (section 1)
    normals            (M,3) float32   raw normal vectors   (section 2)
    prism_height       (P,)  float32
    prism_pos_i        (P,)  uint16    index into positions
    prism_fnrm_i       (P,)  uint16    face normal index
    prism_enrm1_i/enrm2_i/enrm3_i (P,) uint16  edge normal indices
    prism_attr         (P,)  uint16    raw 16-bit KCL flag
    triangles          (P,3,3) float32 decoded vertices V1,V2,V3 (NaN if degenerate)
    triangles_face_normal (P,3) float32  unit face normal from prism (fnrm)
    triangles_valid    (P,)  bool      False for degenerate prisms (denom~0, NaN, ...)
    flag_base_type     (P,)  uint8     attr & 0x1F
    flag_variant       (P,)  uint8     (attr>>5)&0x7
    flag_blight        (P,)  uint8     (attr>>8)&0x7
    flag_wheel_depth   (P,)  uint8     (attr>>11)&0x3
    flag_collision_effect (P,) uint8   (attr>>13)&0x7
    header_*           scalars         KCL header fields (offsets, thickness, min, masks, shifts, sphere_radius)
    block_raw          (B,)  uint8     raw octree / block section bytes (section 4, preserved verbatim)
    + counts / capacities / signature info in the manifest

Usage (batch, 6000 tracks):
    python code/kcl_parser/kcl_extract.py  inputs/szs/  inputs/kcl_output/
    python code/kcl_parser/kcl_extract.py  inputs/szs/  inputs/kcl_output/ --only course --workers 8
    python code/kcl_parser/kcl_extract.py  inputs/szs/  inputs/kcl_output/ --compress --overwrite

Usage (library, in your own Python):
    from kcl_extract import extract_kcl_from_szs, parse_kcl, decode_kcl_flag
    result = extract_kcl_from_szs("My Track.szs")   # dict with 'kcls': [...]
    kcl = result["kcls"][0]                          # course.kcl first
    print(kcl["header"], kcl["triangles"].shape, kcl["flag_base_type"][:10])

No third-party dependencies are required. numpy is used when available
(fast parsing / .npz output); without it the tool falls back to pure-Python
parsing and JSON output. numba is used for Yaz0 decompression when available.

Format references (mkwiiki.org):
    SZS (File Extension), ARC (File Format), YAZ0 (File Format),
    KCL (File Format), KCL flag
"""

from __future__ import annotations

import argparse
import bz2
import collections
import csv
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path

try:
    import numpy as np
    HAS_NUMPY = True
except Exception:  # pragma: no cover
    np = None
    HAS_NUMPY = False

# ---------------------------------------------------------------------------
# KCL flag base-type names (mkwiiki KCL flag page, 0x00..0x1F)
# ---------------------------------------------------------------------------
BASE_TYPE_NAMES = {
    0x00: "Road",
    0x01: "Slippery Road 1",
    0x02: "Weak Off-road",
    0x03: "Off-road",
    0x04: "Heavy Off-road",
    0x05: "Slippery Road 2",
    0x06: "Boost",
    0x07: "Boost Ramp",
    0x08: "Jump Pad",
    0x09: "Item Road",
    0x0A: "Solid Fall",
    0x0B: "Moving Water",
    0x0C: "Wall",
    0x0D: "Invisible Wall",
    0x0E: "Item Wall",
    0x0F: "Wall 2",
    0x10: "Fall Boundary",
    0x11: "Cannon Trigger",
    0x12: "Force Recalculation",
    0x13: "Half-Pipe Ramp",
    0x14: "Player-Only Wall",
    0x15: "Moving Road",
    0x16: "Sticky Road",
    0x17: "Road 2",
    0x18: "Sound Trigger",
    0x19: "Weak Wall",
    0x1A: "Effect Trigger",
    0x1B: "Item State Modifier",
    0x1C: "Half-Pipe Invisible Wall",
    0x1D: "Rotating Road",
    0x1E: "Special Wall",
    0x1F: "Invisible Wall 2",
}


def decode_kcl_flag(attr: int) -> dict:
    """Decode one 16-bit KCL flag (prism attribute).

    Layout (from mkwiiki / Wiimm variant formula
    FLAG = TYPE | VARIANT<<5,  VARIANT = W<<8 | X<<6 | Y<<3 | Z):
        bits  0-4   base type          (0x00..0x1F)
        bits  5-7   variant / basic effect Z (0..7)
        bits  8-10  BLIGHT index Y     (0..7)
        bits 11-12  wheel depth / intensity X (0..3)
        bits 13-15  collision effect W (0..7)
                    bit0 trickable, bit1 reject-road, bit2 soft-wall
    """
    attr = int(attr) & 0xFFFF
    base = attr & 0x1F
    variant = (attr >> 5) & 0x7
    blight = (attr >> 8) & 0x7
    wheel = (attr >> 11) & 0x3
    coll = (attr >> 13) & 0x7
    return {
        "attr": attr,
        "attr_hex": f"0x{attr:04X}",
        "base_type": base,
        "base_type_hex": f"0x{base:02X}",
        "base_type_name": BASE_TYPE_NAMES.get(base, f"Unknown 0x{base:02X}"),
        "variant": variant,
        "blight_index": blight,
        "wheel_depth": wheel,
        "collision_effect": coll,
        "trickable": bool(coll & 0x1),
        "reject_road": bool(coll & 0x2),
        "soft_wall": bool(coll & 0x4),
    }


# ---------------------------------------------------------------------------
# Yaz0 decompression
# ---------------------------------------------------------------------------
# Try numba for a fast path; fall back to pure Python.
_yaz0_numba = None
if HAS_NUMPY:
    try:
        from numba import njit

        @njit(cache=True)
        def _yaz0_numba_impl(src, dest):
            dest_size = dest.shape[0]
            src_pos = 0
            dest_pos = 0
            group_head = 0
            group_len = 0
            src_len = src.shape[0]
            while dest_pos < dest_size and src_pos < src_len:
                if group_len == 0:
                    group_head = src[src_pos]
                    src_pos += 1
                    group_len = 8
                group_len -= 1
                if group_head & 0x80:
                    dest[dest_pos] = src[src_pos]
                    src_pos += 1
                    dest_pos += 1
                else:
                    b1 = src[src_pos]
                    b2 = src[src_pos + 1]
                    src_pos += 2
                    copy_src = dest_pos - (((b1 & 0x0F) << 8) | b2) - 1
                    n = b1 >> 4
                    if n == 0:
                        n = src[src_pos] + 0x12
                        src_pos += 1
                    else:
                        n += 2
                    for i in range(n):
                        dest[dest_pos] = dest[copy_src + i]
                        dest_pos += 1
                group_head = (group_head << 1) & 0xFF
            return dest_pos

        _yaz0_numba = _yaz0_numba_impl
    except Exception:
        _yaz0_numba = None


def yaz0_decompress(data: bytes) -> bytes:
    """Decompress a Yaz0 stream (SZS). Raises ValueError on bad magic."""
    if len(data) < 16 or data[:4] != b"Yaz0":
        raise ValueError(f"Not a Yaz0 stream (magic={data[:4]!r})")
    decomp_size = struct.unpack(">I", data[4:8])[0]
    src = data[16:]
    if HAS_NUMPY and _yaz0_numba is not None:
        src_arr = np.frombuffer(src, dtype=np.uint8)
        dest_arr = np.empty(decomp_size, dtype=np.uint8)
        try:
            got = _yaz0_numba(src_arr, dest_arr)
            if int(got) != decomp_size:
                raise ValueError(f"Yaz0 decompress size mismatch {got} != {decomp_size}")
            return dest_arr.tobytes()
        except Exception:
            pass  # fall through to pure python
    # Pure-Python fallback (slice copies for non-overlapping backrefs).
    dest = bytearray(decomp_size)
    dest_pos = 0
    src_pos = 0
    group_head = 0
    group_len = 0
    src_len = len(src)
    while dest_pos < decomp_size:
        if group_len == 0:
            if src_pos >= src_len:
                break
            group_head = src[src_pos]
            src_pos += 1
            group_len = 8
        group_len -= 1
        if group_head & 0x80:
            dest[dest_pos] = src[src_pos]
            src_pos += 1
            dest_pos += 1
        else:
            b1 = src[src_pos]
            b2 = src[src_pos + 1]
            src_pos += 2
            copy_src = dest_pos - (((b1 & 0x0F) << 8) | b2) - 1
            n = b1 >> 4
            if n == 0:
                n = src[src_pos] + 0x12
                src_pos += 1
            else:
                n += 2
            if copy_src < 0 or copy_src >= dest_pos:
                raise ValueError("Corrupted Yaz0 backreference")
            # Overlapping copy: byte-by-byte (pattern repeats).
            # Non-overlapping: fast slice copy.
            if copy_src + n <= dest_pos:
                dest[dest_pos:dest_pos + n] = dest[copy_src:copy_src + n]
                dest_pos += n
            else:
                for i in range(n):
                    dest[dest_pos] = dest[copy_src + i]
                    dest_pos += 1
        group_head = (group_head << 1) & 0xFF
    if dest_pos != decomp_size:
        raise ValueError(f"Yaz0 decompress incomplete {dest_pos} != {decomp_size}")
    return bytes(dest)


def maybe_decompress_szs(data: bytes) -> bytes:
    """Return ARC bytes: decompress Yaz0 if needed, pass through raw ARC."""
    if data[:4] == b"Yaz0":
        return yaz0_decompress(data)
    if len(data) >= 4 and struct.unpack(">I", data[:4])[0] == 0x55AA382D:
        return data  # uncompressed ARC/U8
    raise ValueError(f"Unknown SZS content magic={data[:4]!r} (expected Yaz0 or ARC)")


# ---------------------------------------------------------------------------
# ARC / U8 parsing
# ---------------------------------------------------------------------------
def parse_arc(data: bytes):
    """Parse an ARC/U8 archive. Returns list of (path, data_offset, size).

    Header (0x20 bytes, big-endian):
        0x00 u32 magic 0x55AA382D
        0x04 u32 offset to first node
        0x08 u32 size of all nodes incl. string table
        0x0C u32 file offset of data
    Node (0x0C bytes):
        0x00 u8  type (0=file, 1=directory)
        0x01 u24 name offset into string pool
        0x04 u32 file: data offset / dir: parent index
        0x08 u32 file: data size    / dir: index of first node not in dir
    String pool starts right after the last node; root node (index 0)
    has size == total node count. Names are NUL-terminated ASCII.
    """
    if len(data) < 0x20:
        raise ValueError("ARC too small")
    magic, node_off, node_size, data_off = struct.unpack(">IIII", data[:16])
    if magic != 0x55AA382D:
        raise ValueError(f"Bad ARC magic 0x{magic:08X}")
    if node_off + 12 > len(data):
        raise ValueError("ARC node offset out of range")

    def read_node(i):
        off = node_off + i * 12
        typ = data[off]
        name_off = int.from_bytes(data[off + 1:off + 4], "big")
        a, b = struct.unpack(">II", data[off + 4:off + 12])
        return typ, name_off, a, b

    _typ, _name_off, _a, total_nodes = read_node(0)
    if total_nodes <= 0 or node_off + total_nodes * 12 > len(data):
        raise ValueError(f"Bad ARC node count {total_nodes}")
    string_pool_start = node_off + total_nodes * 12

    def get_name(name_off):
        start = string_pool_start + name_off
        end = data.find(b"\x00", start)
        if end == -1:
            end = len(data)
        return data[start:end].decode("ascii", errors="replace")

    nodes = []
    for i in range(total_nodes):
        typ, name_off, a, b = read_node(i)
        nodes.append((typ, get_name(name_off), a, b))

    files = []

    def walk(start, end, prefix):
        i = start
        while i < end:
            typ, name, a, b = nodes[i]
            if typ == 1:  # directory
                # Skip the synthetic "." directory name in paths.
                sub = "" if name == "." else name + "/"
                walk(i + 1, b, prefix + sub)
                i = b
            else:
                files.append((prefix + name, a, b))
                i += 1

    walk(1, total_nodes, "")
    return files


# ---------------------------------------------------------------------------
# WBZ container (MKWiiki Library "WBZa" files)
# ---------------------------------------------------------------------------
WBZ_MAGIC = b"WBZaWU8a"
_ARC_MAGIC = b"\x55\xaa\x38\x2d"
KNOWN_MEMBER_MAGICS = (b"bres", b"BREFF", b"BREFT", b"BRLYT", b"Yaz0", b"RARC",
                       b"U\xaa8-", b"BRSAR", b"BRSTM", b"BREV")


def _wbz_detect_header_key(raw: bytes, root_off: int, data_off: int):
    """Find the byte XOR key of the WU8a node/string region. None if not found."""
    if root_off < 16 or data_off <= root_off or data_off > len(raw):
        return None, None, None
    region = raw[root_off:data_off]
    for key in (collections.Counter(region).most_common(1)[0][0]
                if region else 0, *range(256)):
        h = bytes(b ^ key for b in region)
        if len(h) < 24 or h[0] not in (0, 1):
            continue
        total = struct.unpack(">I", h[8:12])[0]
        if not (1 < total < 20000):
            continue
        sp = total * 12
        if sp + 8 >= len(h):
            continue
        # Node table sanity: types and name offsets must be in range.
        ok_nodes = 0
        for i in range(min(total, 12)):
            o = i * 12
            if h[o] not in (0, 1):
                break
            if int.from_bytes(h[o + 1:o + 4], "big") >= len(h) - sp:
                break
            ok_nodes += 1
        if ok_nodes < min(total, 3):
            continue
        names = [n for n in h[sp:sp + 768].split(b"\x00") if n]
        good = [n for n in names if all(32 <= c < 127 for c in n)]
        if len(good) < 2 or len(good) < 0.5 * len(names):
            continue
        return key, h, total
    return None, None, None


def _wbz_data_key_scores(raw: bytes, members, data_off: int):
    """Rank candidate data keys by looking at every member's decoded header.

    Member data is obfuscated with the same per-file byte key, but some
    members are filler (deleted files whose archive entry remains), so the
    key must be chosen by looking at *all* members, not just the first ones.
    """
    kcls = [(n, o, s) for n, o, s in members if n.lower().endswith(".kcl")]
    others = [(n, o, s) for n, o, s in members if not n.lower().endswith(".kcl")]
    scores = {}
    for key in range(256):
        score = 0
        for name, off, size in kcls:
            if off + 16 > len(raw):
                continue
            v = struct.unpack(">IIII", bytes(b ^ key for b in raw[off:off + 16]))
            if 0 < v[0] < v[1] < v[2] < v[3] <= max(size, 16):
                score += 6
        for name, off, size in others[:120]:
            if off + 4 > len(raw):
                continue
            if bytes(b ^ key for b in raw[off:off + 4]) in KNOWN_MEMBER_MAGICS:
                score += 2
        scores[key] = score
    return scores


def _wbz_detect_data_key(raw: bytes, members, data_off: int) -> int:
    """Find the byte XOR key of the WU8a data region."""
    body = raw[data_off:] if data_off < len(raw) else b""
    # Fast path: padding zeros dominate, so the most common byte is the key.
    guess = None
    if body:
        counts = collections.Counter(body[:2_000_000])
        guess = counts.most_common(1)[0][0]
    # Verify/choose by looking for known file magics.
    best_key, best_score = guess, -1
    for key in ([guess] if guess is not None else []) + list(range(256)):
        score = 0
        for name, off, size in members[:12]:
            if off + 4 > len(raw):
                continue
            head = bytes(b ^ key for b in raw[off:off + 4])
            if head in KNOWN_MEMBER_MAGICS:
                score += 2
            if name.lower().endswith(".kcl") and off + 16 <= len(raw):
                v = struct.unpack(">IIII", bytes(b ^ key for b in raw[off:off + 16]))
                if 0 < v[0] < v[1] < v[2] < v[3] < max(size, 16):
                    score += 4
        if score > best_score:
            best_score, best_key = score, key
        if score and key == guess:
            break
    return best_key if best_key is not None else 0


def decode_wbz(data: bytes):
    """Decode a MKWiiki-Library .wbz file into (arc_bytes, members).

    Format: b"WBZaWU8a" + u32 inner_header_size + u32 uncompressed_size +
    bzip2 stream. The bzip2 payload is a U8/ARC archive with magic "WU8a"
    whose node table, string table and data are XOR-obfuscated with two
    (per-file, constant) byte keys that we detect here.

    Returns (arc_bytes ready for parse_arc, [(name, off, size), ...]).
    """
    if data[:4] == b"WU8a":
        return decode_wu8a(data)           # already-unpacked archive
    if not data.startswith(WBZ_MAGIC):
        raise ValueError("not a WBZ file")
    if len(data) < 20:
        raise ValueError("WBZ too short")
    inner_hdr_size, usize = struct.unpack(">II", data[8:16])
    raw = bz2.decompress(data[16:])
    if usize and len(raw) != usize:
        raise ValueError(f"WBZ size mismatch {len(raw)} != {usize}")
    return decode_wu8a(raw)


def decode_wu8a(raw: bytes):
    """Decode the inner "WU8a" archive (U8 layout + byte-XOR obfuscation)."""
    if raw[:4] != b"WU8a":
        raise ValueError(f"unexpected inner magic {raw[:4]!r}")
    root_off, hdr_size, data_off = struct.unpack(">III", raw[4:16])
    hkey, hdr, total = _wbz_detect_header_key(raw, root_off, data_off)
    if hkey is None:
        raise ValueError("WBZ: could not detect header key")
    members = []
    sp = total * 12
    for i in range(total):
        o = i * 12
        typ = hdr[o]
        name_off = int.from_bytes(hdr[o + 1:o + 4], "big")
        a, b = struct.unpack(">II", hdr[o + 4:o + 12])
        if typ == 0:
            end = hdr.find(b"\x00", sp + name_off)
            name = hdr[sp + name_off:end if end >= 0 else len(hdr)].decode(
                "latin1", "replace")
            members.append((name, a, b))
    scores = _wbz_data_key_scores(raw, members, data_off)
    body = raw[data_off:]
    # Padding zeros dominate the data region, so the modal byte is a sensible
    # tie-breaker when no member header validates.
    guess = collections.Counter(body[:4_000_000]).most_common(1)[0][0] if body else 0
    ranked = sorted(scores, key=lambda k: (-scores[k], k != guess))
    dkey = ranked[0] if scores[ranked[0]] > 0 else guess
    out = bytearray(raw[:root_off])
    out[0:4] = _ARC_MAGIC
    out += hdr
    out += bytes(b ^ dkey for b in body)
    return bytes(out), members, {"header_key": hkey, "data_key": dkey,
                                 "data_key_score": scores[dkey],
                                 "n_members": len(members)}


def list_arc_files(szs_bytes: bytes):
    """Decompress SZS and list ARC contents: [(path, offset, size), ...]."""
    arc = maybe_decompress_szs(szs_bytes)
    return parse_arc(arc), arc


# ---------------------------------------------------------------------------
# KCL parsing
# ---------------------------------------------------------------------------
_PRISM_DTYPE = None
if HAS_NUMPY:
    _PRISM_DTYPE = np.dtype([
        ("height", ">f4"),
        ("pos_i", ">u2"),
        ("fnrm_i", ">u2"),
        ("enrm1_i", ">u2"),
        ("enrm2_i", ">u2"),
        ("enrm3_i", ">u2"),
        ("attr", ">u2"),
    ])


def _section_capacities_order(pos_off, nrm_off, prism_off, block_off, file_size):
    """Capacities assuming file order pos -> nrm -> prism -> block -> EOF.

    This is the layout used by every KCL in the 10-track validation set
    (83 KCL files) and gives exact pos_used==cap / nrm_used==cap matches.
    """
    return {
        "pos": max(0, nrm_off - pos_off),
        "nrm": max(0, prism_off - nrm_off),
        "prism": max(0, block_off - prism_off),
        "block": max(0, file_size - block_off),
    }


def _section_capacities_sorted(offsets, file_size):
    """Fallback capacities via sorted section offsets (any order)."""
    pts = sorted(set(list(offsets.values()) + [file_size]))
    caps = {}
    for name, off in offsets.items():
        nxt = min([p for p in pts if p > off], default=file_size)
        caps[name] = max(0, nxt - off)
    return caps


def parse_kcl(data: bytes) -> dict:
    """Parse one KCL file (bytes) into a dict of arrays / scalars.

    Returns dict with keys:
        header (dict), positions, normals, prisms (dict of arrays),
        triangles, triangles_face_normal, triangles_valid,
        flag_* arrays, block_raw, counts/capacities, signature info.
    Arrays are numpy arrays when numpy is available, else Python lists.
    This function never raises on degenerate prisms; it marks them invalid.
    """
    if len(data) < 0x38:
        raise ValueError(f"KCL too small ({len(data)} bytes)")
    _o = struct.unpack(">IIII", data[0:16])
    if not all(0 < v <= len(data) for v in _o) or not (
            _o[0] < _o[1] < _o[2] < _o[3]):
        raise ValueError(
            f"implausible KCL header offsets {_o} for {len(data)} bytes")
    pos_off, nrm_off, prism_hdr, block_off = struct.unpack(">IIII", data[:16])
    # Prism offset is stored 0x10 less than the actual data (1-indexed in octree).
    prism_off = prism_hdr + 0x10
    prism_thickness, = struct.unpack(">f", data[0x10:0x14])
    area_min_pos = struct.unpack(">fff", data[0x14:0x20])
    area_x_mask, area_y_mask, area_z_mask = struct.unpack(">III", data[0x20:0x2C])
    block_width_shift, area_x_blocks_shift, area_xy_blocks_shift = struct.unpack(
        ">III", data[0x2C:0x38])
    sphere_radius = None
    if len(data) >= 0x3C and pos_off >= 0x3C:
        sphere_radius, = struct.unpack(">f", data[0x38:0x3C])

    header = {
        "pos_data_offset": pos_off,
        "nrm_data_offset": nrm_off,
        "prism_data_offset_hdr": prism_hdr,
        "prism_data_offset": prism_off,
        "block_data_offset": block_off,
        "prism_thickness": prism_thickness,
        "area_min_pos": list(area_min_pos),
        "area_x_width_mask": area_x_mask,
        "area_y_width_mask": area_y_mask,
        "area_z_width_mask": area_z_mask,
        "block_width_shift": block_width_shift,
        "area_x_blocks_shift": area_x_blocks_shift,
        "area_xy_blocks_shift": area_xy_blocks_shift,
        "sphere_radius": sphere_radius,
        "file_size": len(data),
    }

    # Signature detection: Wiimm's tools overwrite the (unused) position[0]
    # slot with "WiimmSZS" (8 bytes). pos_off still points at that slot and
    # position indices are still pos_off + i*12 (pos_i never 0 in those
    # files). Some files also have a "Utils" tag between header and pos_off.
    signature = None
    if data[pos_off:pos_off + 8] == b"WiimmSZS":
        signature = "WiimmSZS"
    elif data[0x3C:0x44] == b"WiimmSZS":
        signature = "WiimmSZS"
    has_utils_tag = data[0x3C:0x41] == b"Utils" if len(data) >= 0x41 else False

    offsets = {"pos": pos_off, "nrm": nrm_off, "prism": prism_off, "block": block_off}
    # Prefer order-based capacities when offsets are increasing (normal case);
    # otherwise fall back to sorted-offset capacities.
    if pos_off <= nrm_off <= prism_off <= block_off <= len(data):
        caps_bytes = _section_capacities_order(pos_off, nrm_off, prism_off, block_off, len(data))
        caps_method = "order"
    else:
        caps_bytes = _section_capacities_sorted(offsets, len(data))
        caps_method = "sorted"

    pos_cap = caps_bytes["pos"] // 12
    nrm_cap = caps_bytes["nrm"] // 12
    prism_cap = caps_bytes["prism"] // 16
    block_bytes = caps_bytes["block"]

    # --- Parse prisms -------------------------------------------------------
    if HAS_NUMPY and _PRISM_DTYPE is not None:
        if prism_cap > 0 and prism_off + prism_cap * 16 <= len(data):
            prisms_np = np.frombuffer(data, dtype=_PRISM_DTYPE, count=prism_cap, offset=prism_off)
            prism_height = prisms_np["height"].astype(np.float64)
            prism_pos_i = prisms_np["pos_i"].astype(np.int64)
            prism_fnrm_i = prisms_np["fnrm_i"].astype(np.int64)
            prism_enrm1_i = prisms_np["enrm1_i"].astype(np.int64)
            prism_enrm2_i = prisms_np["enrm2_i"].astype(np.int64)
            prism_enrm3_i = prisms_np["enrm3_i"].astype(np.int64)
            prism_attr = prisms_np["attr"].astype(np.int64)
        else:
            prism_height = np.zeros(0, dtype=np.float64)
            prism_pos_i = np.zeros(0, dtype=np.int64)
            prism_fnrm_i = np.zeros(0, dtype=np.int64)
            prism_enrm1_i = np.zeros(0, dtype=np.int64)
            prism_enrm2_i = np.zeros(0, dtype=np.int64)
            prism_enrm3_i = np.zeros(0, dtype=np.int64)
            prism_attr = np.zeros(0, dtype=np.int64)
    else:
        prism_height, prism_pos_i, prism_fnrm_i = [], [], []
        prism_enrm1_i, prism_enrm2_i, prism_enrm3_i, prism_attr = [], [], [], []
        for i in range(prism_cap):
            off = prism_off + i * 16
            h, pi, fi, e1, e2, e3, at = struct.unpack(">fHHHHHH", data[off:off + 16])
            prism_height.append(h)
            prism_pos_i.append(pi)
            prism_fnrm_i.append(fi)
            prism_enrm1_i.append(e1)
            prism_enrm2_i.append(e2)
            prism_enrm3_i.append(e3)
            prism_attr.append(at)

    n_prisms = len(prism_attr)

    # Used counts (max referenced index + 1). In validated files these
    # exactly equal the capacities; if they exceed capacity the file is
    # corrupt / uses a different layout -- we keep capacity-sized arrays
    # and flag it in the manifest instead of crashing.
    if n_prisms:
        if HAS_NUMPY:
            pos_used = int(prism_pos_i.max()) + 1
            nrm_used = int(max(prism_fnrm_i.max(), prism_enrm1_i.max(),
                               prism_enrm2_i.max(), prism_enrm3_i.max())) + 1
        else:
            pos_used = max(prism_pos_i) + 1
            nrm_used = max(max(prism_fnrm_i), max(prism_enrm1_i),
                           max(prism_enrm2_i), max(prism_enrm3_i)) + 1
    else:
        pos_used = 0
        nrm_used = 0

    # Positions / normals arrays: size = used count when it fits in capacity,
    # else capacity (and indices will be clipped / marked invalid below).
    n_pos = pos_used if 0 < pos_used <= pos_cap else pos_cap
    n_nrm = nrm_used if 0 < nrm_used <= nrm_cap else nrm_cap

    if HAS_NUMPY:
        if n_pos:
            positions = np.frombuffer(data, dtype=">f4", count=n_pos * 3,
                                      offset=pos_off).reshape(-1, 3).astype(np.float64)
        else:
            positions = np.zeros((0, 3), dtype=np.float64)
        if n_nrm:
            normals = np.frombuffer(data, dtype=">f4", count=n_nrm * 3,
                                    offset=nrm_off).reshape(-1, 3).astype(np.float64)
        else:
            normals = np.zeros((0, 3), dtype=np.float64)
    else:
        positions, normals = [], []
        for i in range(n_pos):
            positions.append(list(struct.unpack(">fff", data[pos_off + i * 12:pos_off + i * 12 + 12])))
        for i in range(n_nrm):
            normals.append(list(struct.unpack(">fff", data[nrm_off + i * 12:nrm_off + i * 12 + 12])))

    block_raw = data[block_off:block_off + block_bytes] if block_bytes else b""

    # --- Decode triangles ---------------------------------------------------
    # CrossA = cross(enrm1, fnrm); CrossB = cross(enrm2, fnrm)
    # V1 = pos
    # V2 = pos + CrossB * (height / dot(CrossB, enrm3))
    # V3 = pos + CrossA * (height / dot(CrossA, enrm3))
    if HAS_NUMPY:
        triangles = np.full((n_prisms, 3, 3), np.nan, dtype=np.float64)
        face_normals = np.full((n_prisms, 3), np.nan, dtype=np.float64)
        valid = np.zeros(n_prisms, dtype=bool)
        if n_prisms and n_pos and n_nrm:
            idx_ok = ((prism_pos_i >= 0) & (prism_pos_i < n_pos) &
                      (prism_fnrm_i >= 0) & (prism_fnrm_i < n_nrm) &
                      (prism_enrm1_i >= 0) & (prism_enrm1_i < n_nrm) &
                      (prism_enrm2_i >= 0) & (prism_enrm2_i < n_nrm) &
                      (prism_enrm3_i >= 0) & (prism_enrm3_i < n_nrm) &
                      np.isfinite(prism_height))
            # Gather vectors only for in-range prisms to avoid IndexError.
            safe = np.where(idx_ok)[0]
            if len(safe):
                pos = positions[prism_pos_i[safe]]
                fnrm = normals[prism_fnrm_i[safe]]
                enrm1 = normals[prism_enrm1_i[safe]]
                enrm2 = normals[prism_enrm2_i[safe]]
                enrm3 = normals[prism_enrm3_i[safe]]
                finite = (np.isfinite(pos).all(axis=1) & np.isfinite(fnrm).all(axis=1) &
                          np.isfinite(enrm1).all(axis=1) & np.isfinite(enrm2).all(axis=1) &
                          np.isfinite(enrm3).all(axis=1))
                crossA = np.cross(enrm1, fnrm)
                crossB = np.cross(enrm2, fnrm)
                denomA = np.einsum("ij,ij->i", crossA, enrm3)
                denomB = np.einsum("ij,ij->i", crossB, enrm3)
                good = finite & (np.abs(denomA) > 1e-9) & (np.abs(denomB) > 1e-9)
                # Reject prisms that touch a poisoned table entry. Some files
                # carry the "WiimmSZS" tool signature (or plain garbage) in
                # position[0]; prisms referencing it decode to absurd
                # coordinates, which would wreck bounding boxes / spatial
                # indexes downstream.
                sane = ((np.abs(pos) < 1e6).all(axis=1)
                        & (np.abs(fnrm) < 1e6).all(axis=1)
                        & (np.abs(enrm1) < 1e6).all(axis=1)
                        & (np.abs(enrm2) < 1e6).all(axis=1)
                        & (np.abs(enrm3) < 1e6).all(axis=1))
                good &= sane
                good_idx = safe[good]
                if len(good_idx):
                    h = prism_height[good_idx]
                    v1 = pos[good]
                    v2 = v1 + crossB[good] * (h / denomB[good])[:, None]
                    v3 = v1 + crossA[good] * (h / denomA[good])[:, None]
                    triangles[good_idx, 0] = v1
                    triangles[good_idx, 1] = v2
                    triangles[good_idx, 2] = v3
                    face_normals[good_idx] = fnrm[good]
                    valid[good_idx] = True
        flag_base = (prism_attr & 0x1F).astype(np.uint8)
        flag_variant = ((prism_attr >> 5) & 0x7).astype(np.uint8)
        flag_blight = ((prism_attr >> 8) & 0x7).astype(np.uint8)
        flag_wheel = ((prism_attr >> 11) & 0x3).astype(np.uint8)
        flag_coll = ((prism_attr >> 13) & 0x7).astype(np.uint8)
    else:
        triangles, face_normals, valid = [], [], []
        flag_base, flag_variant, flag_blight, flag_wheel, flag_coll = [], [], [], [], []
        for i in range(n_prisms):
            pi, fi = prism_pos_i[i], prism_fnrm_i[i]
            e1i, e2i, e3i = prism_enrm1_i[i], prism_enrm2_i[i], prism_enrm3_i[i]
            at = prism_attr[i]
            flag_base.append(at & 0x1F)
            flag_variant.append((at >> 5) & 0x7)
            flag_blight.append((at >> 8) & 0x7)
            flag_wheel.append((at >> 11) & 0x3)
            flag_coll.append((at >> 13) & 0x7)
            tri, fn, ok = _decode_one_triangle(
                positions, normals, pi, fi, e1i, e2i, e3i, prism_height[i])
            triangles.append(tri)
            face_normals.append(fn)
            valid.append(ok)

    counts = {
        "pos_cap": int(pos_cap), "nrm_cap": int(nrm_cap),
        "prism_cap": int(prism_cap), "block_bytes": int(block_bytes),
        "pos_used": int(pos_used), "nrm_used": int(nrm_used),
        "n_positions": int(n_pos), "n_normals": int(n_nrm),
        "n_prisms": int(n_prisms),
        "n_valid_triangles": int(valid.sum()) if HAS_NUMPY else int(sum(valid)),
        "n_invalid_triangles": int(n_prisms - (valid.sum() if HAS_NUMPY else sum(valid))),
        "caps_method": caps_method,
        "signature": signature,
        "has_utils_tag": bool(has_utils_tag),
        "indices_within_capacity": bool(pos_used <= pos_cap and nrm_used <= nrm_cap),
    }

    return {
        "header": header,
        "counts": counts,
        "positions": positions,
        "normals": normals,
        "prism_height": prism_height,
        "prism_pos_i": prism_pos_i,
        "prism_fnrm_i": prism_fnrm_i,
        "prism_enrm1_i": prism_enrm1_i,
        "prism_enrm2_i": prism_enrm2_i,
        "prism_enrm3_i": prism_enrm3_i,
        "prism_attr": prism_attr,
        "triangles": triangles,
        "triangles_face_normal": face_normals,
        "triangles_valid": valid,
        "flag_base_type": flag_base,
        "flag_variant": flag_variant,
        "flag_blight": flag_blight,
        "flag_wheel_depth": flag_wheel,
        "flag_collision_effect": flag_coll,
        "block_raw": block_raw,
    }


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _decode_one_triangle(positions, normals, pi, fi, e1i, e2i, e3i, height):
    nan_tri = [[float("nan")] * 3 for _ in range(3)]
    try:
        if not (0 <= pi < len(positions) and 0 <= fi < len(normals)
                and 0 <= e1i < len(normals) and 0 <= e2i < len(normals)
                and 0 <= e3i < len(normals)):
            return nan_tri, [float("nan")] * 3, False
        if not math.isfinite(height):
            return nan_tri, [float("nan")] * 3, False
        pos, fnrm = positions[pi], normals[fi]
        enrm1, enrm2, enrm3 = normals[e1i], normals[e2i], normals[e3i]
        if not all(math.isfinite(c) for v in (pos, fnrm, enrm1, enrm2, enrm3) for c in v):
            return nan_tri, [float("nan")] * 3, False
        crossA = _cross(enrm1, fnrm)
        crossB = _cross(enrm2, fnrm)
        denomA = _dot(crossA, enrm3)
        denomB = _dot(crossB, enrm3)
        if abs(denomA) <= 1e-9 or abs(denomB) <= 1e-9:
            return nan_tri, list(fnrm), False
        v2 = [pos[k] + crossB[k] * (height / denomB) for k in range(3)]
        v3 = [pos[k] + crossA[k] * (height / denomA) for k in range(3)]
        return [list(pos), v2, v3], list(fnrm), True
    except Exception:
        return nan_tri, [float("nan")] * 3, False


# ---------------------------------------------------------------------------
# Octree helpers (best-effort; raw block bytes are always preserved)
# ---------------------------------------------------------------------------
def octree_root_entry_count(header: dict) -> int:
    """Number of entries in the root octree array, from masks + block shift."""
    masks = [header["area_x_width_mask"], header["area_y_width_mask"],
             header["area_z_width_mask"]]
    shift = header["block_width_shift"]
    total = 1
    for m in masks:
        inv = (~m) & 0xFFFFFFFF
        if inv + 1 & inv:  # not a power-of-two mask; fall back to 8
            return 8
        k = (inv + 1).bit_length() - 1
        total *= (1 << (k - shift)) if k >= shift else 1
    return total


def try_parse_octree_leaf_prisms(kcl_data: bytes, header: dict, prism_cap=None):
    """Collect the 1-based prism IDs referenced by a V1 KCL octree.

    V1 leaf keys point to a two-byte sentinel followed by a zero-terminated
    list of 1-based u16 prism IDs.  Root keys are relative to the start of the
    whole octree (not to each root's own u32 slot); child keys are relative to
    their containing node.  The top two key bits are flags, with ``11`` denoting
    no data.  The traversal is intentionally bounded and returns partial data
    plus an error note if a malformed file is encountered.
    """
    info = {"ok": False, "error": None, "root_entries": None,
            "n_leaf_nodes": 0, "n_nonleaf_nodes": 0, "max_prism_index": 0,
            "n_unique_leaf_offsets": 0, "n_invalid_leaf_indices": 0,
            "n_unique_prisms_in_leaves": 0, "n_no_data": 0}
    try:
        block_off = header["block_data_offset"]
        if block_off >= len(kcl_data):
            info["error"] = "block offset out of range"
            return [], info
        root_entries = octree_root_entry_count(header)
        info["root_entries"] = root_entries
        if root_entries <= 0 or root_entries > 1_000_000:
            info["error"] = "implausible root entry count"
            return [], info

        leaf_prisms = []
        seen_nodes = set()
        leaf_offsets_seen = set()
        # (node start, entry count, is root array).  The root base is special:
        # every root key uses block_off as its parent offset.
        stack = [(block_off, root_entries, True)]
        guard = 0
        while stack:
            guard += 1
            if guard > 2_000_000:
                info["error"] = "traversal guard exceeded"
                break
            node_start, n_entries, is_root = stack.pop()
            node_key = (node_start, is_root)
            if node_key in seen_nodes:
                continue
            seen_nodes.add(node_key)
            if node_start < 0 or node_start + n_entries * 4 > len(kcl_data):
                info["error"] = f"node at {node_start} out of range"
                continue
            if n_entries == 8:
                info["n_nonleaf_nodes"] += 1
            parent_base = block_off if is_root else node_start
            for i in range(n_entries):
                (entry,) = struct.unpack(">I", kcl_data[node_start + i * 4:node_start + i * 4 + 4])
                flags = entry & 0xC0000000
                if flags == 0xC0000000:
                    info["n_no_data"] += 1
                    continue
                offset = entry & 0x3FFFFFFF
                if flags == 0x80000000:
                    info["n_leaf_nodes"] += 1
                    leaf_off = parent_base + offset
                    if leaf_off in leaf_offsets_seen:
                        continue
                    leaf_offsets_seen.add(leaf_off)
                    # V1 keys point at the sentinel; the list starts two bytes
                    # later even when that sentinel is not zero due to damage.
                    p = leaf_off + 2
                    if p + 2 > len(kcl_data):
                        info["error"] = f"leaf at {leaf_off} out of range"
                        continue
                    while p + 2 <= len(kcl_data):
                        (v,) = struct.unpack(">H", kcl_data[p:p + 2])
                        p += 2
                        if v == 0:
                            break
                        if prism_cap is not None and prism_cap > 0 and v > prism_cap:
                            info["n_invalid_leaf_indices"] += 1
                            continue
                        leaf_prisms.append(v)
                        if v > info["max_prism_index"]:
                            info["max_prism_index"] = v
                else:
                    if offset == 0:
                        continue
                    stack.append((parent_base + offset, 8, False))
        info["n_unique_leaf_offsets"] = len(leaf_offsets_seen)
        info["n_unique_prisms_in_leaves"] = len(set(leaf_prisms))
        info["ok"] = info["error"] is None
        return leaf_prisms, info
    except Exception as e:  # pragma: no cover
        info["error"] = str(e)
        return [], info


# ---------------------------------------------------------------------------
# SZS -> KCL extraction (library API)
# ---------------------------------------------------------------------------
def extract_kcl_from_bytes(raw: bytes, name: str = "track", only_course=False,
                           keep_octree=False):
    """Extract every (or only the course) KCL from the raw bytes of one .szs.

    `name` is just a label used as the track name in the result.
    Accepts raw Yaz0-compressed SZS as well as already-decompressed ARC/U8.
    """
    arc_files, arc = list_arc_files(raw)
    kcl_entries = [(p, off, size) for (p, off, size) in arc_files
                   if p.lower().endswith(".kcl")]
    if only_course:
        kcl_entries = [e for e in kcl_entries
                       if Path(e[0]).name.lower() == "course.kcl"]
    kcl_entries.sort(key=lambda e: (Path(e[0]).name.lower() != "course.kcl",
                                    e[0].lower()))

    kcls = []
    errors = []
    for arc_path, off, size in kcl_entries:
        kcl_bytes = arc[off:off + size]
        try:
            parsed = parse_kcl(kcl_bytes)
        except Exception as e:  # noqa: BLE001 - keep going, record the failure
            errors.append({"arc_path": arc_path, "size": size,
                           "error": f"{type(e).__name__}: {e}",
                           "sha256": hashlib.sha256(kcl_bytes).hexdigest()})
            continue
        leaf_prisms, octree_info = try_parse_octree_leaf_prisms(
            kcl_bytes, parsed["header"], prism_cap=parsed["counts"]["prism_cap"])
        parsed["arc_path"] = arc_path
        parsed["is_course_kcl"] = Path(arc_path).name.lower() == "course.kcl"
        parsed["size"] = size
        parsed["sha256"] = hashlib.sha256(kcl_bytes).hexdigest()
        parsed["octree_leaf_prisms"] = leaf_prisms
        parsed["octree_info"] = octree_info
        if keep_octree:
            parsed["octree_unique_leaf_offsets"] = octree_info.get(
                "unique_leaf_offsets_list", [])
        kcls.append(parsed)

    return {
        "track": name,
        "szs_path": name,
        "szs_size": len(raw),
        "szs_sha256": hashlib.sha256(raw).hexdigest(),
        "arc_files": arc_files,
        "kcls": kcls,
        "kcl_errors": errors,
    }


def extract_kcl_from_szs(szs_path, only_course=False):
    """Extract all KCL files from one .szs file on disk."""
    szs_path = Path(szs_path)
    return extract_kcl_from_bytes(szs_path.read_bytes(), szs_path.stem,
                                  only_course=only_course)


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------
def _sanitize(name: str) -> str:
    keep = []
    for ch in name:
        keep.append(ch if (ch.isalnum() or ch in "-_ .") else "_")
    return "".join(keep).strip() or "track"


def _flag_counts(flag_base):
    if HAS_NUMPY and isinstance(flag_base, np.ndarray):
        vals, cnts = np.unique(flag_base, return_counts=True)
        return {int(v): int(c) for v, c in zip(vals, cnts)}
    return dict(collections.Counter(int(v) for v in flag_base))


def _in_octree_count(kcl: dict):
    m = octree_used_prism_mask(kcl)
    return None if m is None else int(m.sum())


def octree_used_prism_mask(kcl: dict):
    """Boolean mask (len == prism_cap) marking prisms referenced by an
    octree leaf list, i.e. prisms the game can actually find. Returns None
    when numpy is unavailable or the octree could not be read."""
    if not HAS_NUMPY or not kcl.get("octree_leaf_prisms"):
        return None
    n = int(kcl["counts"]["prism_cap"])
    if n <= 0:
        return None
    mask = np.zeros(n + 1, dtype=bool)
    idx = np.asarray(kcl["octree_leaf_prisms"], dtype=np.int64)
    idx = idx[(idx >= 1) & (idx <= n)]
    mask[idx] = True
    return mask[1:]


def kcl_summary_record(track_result: dict, kcl: dict) -> dict:
    """One manifest record (JSON-serialisable) per KCL file."""
    hdr = kcl["header"]
    cnt = kcl["counts"]
    flag_counts = _flag_counts(kcl["flag_base_type"])
    # Bounding box of valid decoded triangles (for quick overview).
    bbox_min = bbox_max = None
    if HAS_NUMPY and isinstance(kcl["triangles"], np.ndarray) and kcl["triangles_valid"].any():
        tris = kcl["triangles"][kcl["triangles_valid"]].reshape(-1, 3)
        bbox_min = [float(x) for x in tris.min(axis=0)]
        bbox_max = [float(x) for x in tris.max(axis=0)]
    return {
        "track": track_result["track"],
        "szs_path": track_result["szs_path"],
        "szs_size": track_result["szs_size"],
        "szs_sha256": track_result["szs_sha256"],
        "kcl_arc_path": kcl["arc_path"],
        "is_course_kcl": kcl["is_course_kcl"],
        "kcl_size": kcl["size"],
        "kcl_sha256": kcl["sha256"],
        "header": hdr,
        "counts": cnt,
        "octree_info": kcl["octree_info"],
        "octree_leaf_prism_count": len(kcl["octree_leaf_prisms"]),
        "octree_n_unique_prisms": (kcl.get("octree_info") or {}).get("n_unique_prisms_in_leaves"),
        "octree_n_invalid_leaf_indices": (kcl.get("octree_info") or {}).get("n_invalid_leaf_indices"),
        "n_prisms_in_octree": _in_octree_count(kcl),
        "flag_base_type_counts": {str(k): v for k, v in sorted(flag_counts.items())},
        "flag_base_type_names": {
            str(k): BASE_TYPE_NAMES.get(int(k), f"Unknown 0x{int(k):02X}")
            for k in sorted(flag_counts)},
        "triangles_bbox_min": bbox_min,
        "triangles_bbox_max": bbox_max,
    }


def write_kcl_npz(kcl: dict, out_path: Path, compress=True, full=False):
    """Write one KCL as a compact .npz (numpy) or .json (no-numpy fallback).

    Compact layout (default) stores only the source arrays -- positions,
    normals, the 0x10-byte prisms, a per-prism "reachable in the octree" mask
    and the header scalars -- plus a JSON `meta` string. Triangles, face
    normals and the decoded KCL flag fields are reconstructed on load by
    `mkw_loader.load()`, which keeps the files ~4-6x smaller than storing
    everything (needed for thousands of tracks).

    full=True writes the legacy layout with decoded triangles, flag arrays
    and the raw octree block included.
    """
    out_path = Path(out_path)
    hdr = kcl["header"]
    cnt = kcl["counts"]
    meta = {
        "arc_path": kcl["arc_path"],
        "is_course_kcl": kcl["is_course_kcl"],
        "kcl_size": kcl["size"],
        "kcl_sha256": kcl["sha256"],
        "counts": cnt,
        "header": hdr,
        "octree_info": {k: v for k, v in (kcl.get("octree_info") or {}).items()
                        if k != "unique_leaf_offsets_list"},
        "flag_base_type_counts": {str(k): int(v)
                                  for k, v in sorted(_flag_counts(kcl["flag_base_type"]).items())},
        "format": "compact-full" if full else "compact",
        "format_version": 2,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if HAS_NUMPY:
        arrays = {
            "positions": np.asarray(kcl["positions"], dtype=np.float32),
            "normals": np.asarray(kcl["normals"], dtype=np.float32),
            "prism_height": np.asarray(kcl["prism_height"], dtype=np.float32),
            "prism_pos_i": np.asarray(kcl["prism_pos_i"], dtype=np.uint16),
            "prism_fnrm_i": np.asarray(kcl["prism_fnrm_i"], dtype=np.uint16),
            "prism_enrm1_i": np.asarray(kcl["prism_enrm1_i"], dtype=np.uint16),
            "prism_enrm2_i": np.asarray(kcl["prism_enrm2_i"], dtype=np.uint16),
            "prism_enrm3_i": np.asarray(kcl["prism_enrm3_i"], dtype=np.uint16),
            "prism_attr": np.asarray(kcl["prism_attr"], dtype=np.uint16),
            "prism_valid": np.asarray(kcl["triangles_valid"], dtype=bool),
            "meta": np.array(json.dumps(meta)),
        }
        m = octree_used_prism_mask(kcl)
        if m is not None:
            arrays["prism_in_octree"] = m
        if full:
            arrays.update({
                "triangles": np.asarray(kcl["triangles"], dtype=np.float32),
                "triangles_face_normal": np.asarray(kcl["triangles_face_normal"],
                                                    dtype=np.float32),
                "flag_base_type": np.asarray(kcl["flag_base_type"], dtype=np.uint8),
                "flag_variant": np.asarray(kcl["flag_variant"], dtype=np.uint8),
                "flag_blight": np.asarray(kcl["flag_blight"], dtype=np.uint8),
                "flag_wheel_depth": np.asarray(kcl["flag_wheel_depth"], dtype=np.uint8),
                "flag_collision_effect": np.asarray(kcl["flag_collision_effect"],
                                                    dtype=np.uint8),
                "block_raw": np.frombuffer(kcl["block_raw"], dtype=np.uint8).copy(),
                "octree_leaf_prisms": np.asarray(kcl["octree_leaf_prisms"],
                                                 dtype=np.uint16),
            })
        saver = np.savez_compressed if compress else np.savez
        tmp = out_path.with_name(out_path.name + ".tmp.npz")
        saver(str(tmp), **arrays)
        tmp.replace(out_path)
        return str(out_path)

    # ---- no-numpy fallback: JSON -----------------------------------------
    def _list(x):
        return x.tolist() if HAS_NUMPY and isinstance(x, np.ndarray) else x
    payload = {
        "meta": meta,
        "positions": _list(kcl["positions"]),
        "normals": _list(kcl["normals"]),
        "prism_height": _list(kcl["prism_height"]),
        "prism_pos_i": _list(kcl["prism_pos_i"]),
        "prism_fnrm_i": _list(kcl["prism_fnrm_i"]),
        "prism_enrm1_i": _list(kcl["prism_enrm1_i"]),
        "prism_enrm2_i": _list(kcl["prism_enrm2_i"]),
        "prism_enrm3_i": _list(kcl["prism_enrm3_i"]),
        "prism_attr": _list(kcl["prism_attr"]),
        "prism_valid": _list(kcl["triangles_valid"]),
        "triangles": _list(kcl["triangles"]),
        "triangles_face_normal": _list(kcl["triangles_face_normal"]),
    }
    out_path = out_path.with_suffix(".json")
    out_path.write_text(json.dumps(payload))
    return str(out_path)


def _process_one(args):
    """Worker for multiprocessing: process one .szs file."""
    szs_path, out_dir, only_course, compress, overwrite, full = args
    try:
        result = extract_kcl_from_szs(szs_path, only_course=only_course)
        records = []
        written = []
        track_sanitized = _sanitize(result["track"])
        for kcl in result["kcls"]:
            kcl_stem = Path(kcl["arc_path"]).stem  # e.g. course, starGate
            out_name = f"{track_sanitized}__{kcl_stem}.npz"
            out_path = Path(out_dir) / out_name
            if out_path.exists() and not overwrite:
                written.append(str(out_path))
            else:
                written.append(write_kcl_npz(kcl, out_path, compress=compress,
                                             full=full))
            records.append(kcl_summary_record(result, kcl))
        if not result["kcls"]:
            records.append({
                "track": result["track"], "szs_path": result["szs_path"],
                "szs_size": result["szs_size"], "szs_sha256": result["szs_sha256"],
                "kcl_arc_path": None, "is_course_kcl": False,
                "error": "no .kcl files found in ARC",
                "arc_files": [p for p, _o, _s in result["arc_files"]],
            })
        return {"ok": True, "szs_path": str(szs_path), "records": records,
                "written": written, "error": None}
    except Exception as e:
        return {"ok": False, "szs_path": str(szs_path), "records": [],
                "written": [], "error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Extract KCL collision data from Mario Kart Wii .szs tracks (batch).")
    ap.add_argument("input", help="Input .szs file or directory containing .szs files")
    ap.add_argument("output", help="Output directory for .npz files + manifest.jsonl")
    ap.add_argument("--only", choices=["course", "all"], default="all",
                    help="'course' = only course.kcl per track; 'all' = every *.kcl in the ARC (default)")
    ap.add_argument("--workers", type=int, default=0,
                    help="Parallel workers (0 = auto = CPU count; 1 = single process)")
    ap.add_argument("--no-compress", dest="compress", action="store_false",
                    help="Store .npz uncompressed (default: compressed)")
    ap.add_argument("--full", action="store_true",
                    help="Also store decoded triangles, flag arrays and the raw octree "
                         "block (bigger files; triangles are normally rebuilt on load)")
    ap.add_argument("--overwrite", action="store_true",
                    help="Re-process files whose .npz already exists")
    ap.add_argument("--recursive", action="store_true",
                    help="Search input directory recursively for .szs files")
    args = ap.parse_args(argv)

    inp = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if inp.is_file():
        szs_files = [inp]
    elif inp.is_dir():
        pattern = "**/*.szs" if args.recursive else "*.szs"
        szs_files = sorted(inp.glob(pattern))
        # Also accept upper-case extension on case-sensitive filesystems.
        if not szs_files:
            szs_files = sorted(inp.glob("*.SZS"))
    else:
        print(f"Input not found: {inp}", file=sys.stderr)
        return 2
    if not szs_files:
        print(f"No .szs files found in {inp}", file=sys.stderr)
        return 2

    print(f"Found {len(szs_files)} .szs file(s) in {inp}")
    print(f"Output: {out_dir}  (only={args.only}, numpy={'yes' if HAS_NUMPY else 'no'}, "
          f"yaz0_numba={'yes' if _yaz0_numba is not None else 'no'})")

    jobs = [(str(p), str(out_dir), args.only == "course", args.compress,
             args.overwrite, args.full) for p in szs_files]

    results = []
    workers = args.workers if args.workers > 0 else (os.cpu_count() or 1)
    if workers == 1 or len(jobs) == 1:
        for i, job in enumerate(jobs, 1):
            r = _process_one(job)
            results.append(r)
            status = "OK " if r["ok"] else "ERR"
            print(f"[{i}/{len(jobs)}] {status} {Path(r['szs_path']).name}"
                  + ("" if r["ok"] else f"  {r['error']}"))
    else:
        import multiprocessing as mp
        print(f"Using {workers} worker process(es)...")
        with mp.Pool(processes=workers) as pool:
            for i, r in enumerate(pool.imap_unordered(_process_one, jobs), 1):
                results.append(r)
                status = "OK " if r["ok"] else "ERR"
                print(f"[{i}/{len(jobs)}] {status} {Path(r['szs_path']).name}"
                      + ("" if r["ok"] else f"  {r['error']}"))

    # Manifest (JSONL, one record per KCL) + summary CSV.
    manifest_path = out_dir / "manifest.jsonl"
    summary_path = out_dir / "summary.csv"
    all_records = []
    for r in results:
        all_records.extend(r["records"])
    # Sort manifest by track then kcl path for determinism.
    all_records.sort(key=lambda d: (str(d.get("track", "")).lower(),
                                    str(d.get("kcl_arc_path") or "").lower()))
    with open(manifest_path, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["track", "kcl_arc_path", "is_course_kcl", "kcl_size",
                    "n_positions", "n_normals", "n_prisms",
                    "n_valid_triangles", "n_invalid_triangles",
                    "indices_within_capacity", "signature",
                    "octree_ok", "octree_max_prism_index", "error"])
        for rec in all_records:
            cnt = rec.get("counts") or {}
            oct_info = rec.get("octree_info") or {}
            w.writerow([
                rec.get("track", ""), rec.get("kcl_arc_path") or "",
                rec.get("is_course_kcl", ""), rec.get("kcl_size", ""),
                cnt.get("n_positions", ""), cnt.get("n_normals", ""),
                cnt.get("n_prisms", ""), cnt.get("n_valid_triangles", ""),
                cnt.get("n_invalid_triangles", ""),
                cnt.get("indices_within_capacity", ""), cnt.get("signature", ""),
                oct_info.get("ok", ""), oct_info.get("max_prism_index", ""),
                rec.get("error", ""),
            ])

    n_ok = sum(1 for r in results if r["ok"])
    n_err = len(results) - n_ok
    n_kcl = sum(len(r["records"]) for r in results if r["ok"])
    print(f"\nDone: {n_ok}/{len(results)} tracks OK, {n_err} failed, {n_kcl} KCL file(s) extracted.")
    print(f"Manifest: {manifest_path}")
    print(f"Summary:  {summary_path}")
    if n_err:
        print("Failed tracks:")
        for r in results:
            if not r["ok"]:
                print(f"  {r['szs_path']}: {r['error']}")
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
