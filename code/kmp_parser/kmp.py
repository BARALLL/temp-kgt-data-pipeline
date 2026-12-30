"""KMP file parsing (Mario Kart Wii).

A KMP file describes how a track is played: start positions, checkpoints,
respawn points, cameras, objects, ... This module parses the container
(header + sections) generically via a per-section layout registry, so new
sections can be decoded by adding one line.

Container layout (see https://mkwiiki.org/wiki/KMP_(File_Format))::

    0x00  Char[4]   magic ("RKMD" for Mario Kart Wii)
    0x04  UInt32    file length
    0x08  UInt16    number of sections (N, normally 15)
    0x0A  UInt16    header length (L, normally 0x4C)
    0x0C  UInt32    version (e.g. 0x9D8)   - only when L - N*4 - 4 lands here
    ...   N section offsets (UInt32), each relative to the end of the header
    L     end of header, start of section data

Every section begins with::

    0x00  Char[4]   section name (e.g. "CKPT")
    0x04  UInt16    entry count
    0x06  UInt16    extra value (0 for most sections)
    0x08  entries...
"""

from __future__ import annotations

import re
import struct
from typing import Dict, List, Optional, Tuple

SECTION_NAMES = (
    "KTPT", "ENPT", "ENPH", "ITPT", "ITPH", "CKPT", "CKPH", "GOBJ",
    "POTI", "AREA", "CAME", "JGPT", "CNPT", "MSPT", "STGI",
)
SECTION_NAME_SET = frozenset(SECTION_NAMES)

KNOWN_MAGICS = (b"RKMD", b"KMP1")

MAX_SECTIONS = 32


class KmpError(ValueError):
    """Raised when data is not a parseable KMP file."""


def is_kmp(data: bytes) -> bool:
    return data[:4] in KNOWN_MAGICS


# ---------------------------------------------------------------------------
# Section entry layouts.
#
# Each entry is a list of (field_name, struct_format). The struct_format uses
# little-endian (Wii) byte order; a leading digit is a repeat count ("3f",
# "6B", "8H"). Fields starting with "_" are padding/unknown and are dropped
# from the friendly output (they are still parsed).
# ---------------------------------------------------------------------------

_PATH_LAYOUT = [
    ("start", "B"),
    ("length", "B"),
    ("prev_groups", "6B"),
    ("next_groups", "6B"),
    ("link_flags", "H"),  # ENPH: battle-arena link bitfield; CKPH/ITPH: padding
]

LAYOUTS: Dict[str, List[Tuple[str, str]]] = {
    # Kart point - starting positions.
    "KTPT": [
        ("position", "3f"),
        ("rotation", "3f"),
        ("player_index", "h"),
        ("_pad", "H"),
    ],
    # Enemy point - CPU racer route.
    "ENPT": [
        ("position", "3f"),
        ("drift", "f"),
        ("setting1", "H"),
        ("setting2", "B"),
        ("setting3", "B"),
    ],
    "ENPH": _PATH_LAYOUT,
    # Item point - red shell / bullet bill route.
    "ITPT": [
        ("position", "3f"),
        ("bullet_bill_range", "f"),
        ("setting1", "H"),
        ("setting2", "H"),
    ],
    "ITPH": _PATH_LAYOUT,
    # Checkpoint - left/right point pairs (the data we care about most).
    "CKPT": [
        ("left", "2f"),
        ("right", "2f"),
        ("respawn_index", "B"),
        ("type", "B"),  # stored unsigned; 0x00 lap, 0xFF regular, else key
        ("prev", "B"),
        ("next", "B"),
    ],
    "CKPH": _PATH_LAYOUT,
    # Geo object.
    "GOBJ": [
        ("object_id", "H"),
        ("_pad", "H"),
        ("position", "3f"),
        ("rotation", "3f"),
        ("scale", "3f"),
        ("route", "H"),
        ("settings", "8H"),
        ("presence_flags", "H"),
    ],
    # Area.
    "AREA": [
        ("shape", "B"),
        ("type", "B"),
        ("camera_index", "B"),
        ("priority", "B"),
        ("position", "3f"),
        ("rotation", "3f"),
        ("scale", "3f"),
        ("setting1", "H"),
        ("setting2", "H"),
        ("route_id", "B"),
        ("enemy_point_id", "B"),
        ("_pad", "H"),
    ],
    # Camera.
    "CAME": [
        ("type", "B"),
        ("next", "B"),
        ("shake", "B"),
        ("route", "B"),
        ("v_cam", "H"),
        ("v_zoom", "H"),
        ("v_view", "H"),
        ("start_flag", "B"),
        ("movie_flag", "B"),
        ("position", "3f"),
        ("rotation", "3f"),
        ("zoom_start", "f"),
        ("zoom_end", "f"),
        ("view_start", "3f"),
        ("view_end", "3f"),
        ("duration", "f"),
    ],
    # Respawn point (jugem point).
    "JGPT": [
        ("position", "3f"),
        ("rotation", "3f"),
        ("id", "H"),
        ("user_data", "h"),
    ],
    # Cannon point.
    "CNPT": [
        ("destination", "3f"),
        ("rotation", "3f"),
        ("id", "H"),
        ("shoot_effect", "h"),
    ],
    # Mission success point (battle end positions).
    "MSPT": [
        ("position", "3f"),
        ("rotation", "3f"),
        ("id", "H"),
        ("_unk", "H"),
    ],
    # Stage info.
    "STGI": [
        ("lap_count", "B"),
        ("pole_position", "B"),
        ("narrow_mode", "B"),
        ("lens_flare", "B"),
        ("flare_color", "I"),
        ("flare_alpha", "B"),
        ("unknown_09", "B"),
        ("speed_mod", "H"),  # top 16 bits of the speed-modifier float
    ],
    # POTI has a variable entry size and is parsed separately.
    "POTI": None,
}

_FIELD_RE = re.compile(r"^(\d+)?([fFbhBHILqQ])$")


def _layout_struct(layout: List[Tuple[str, str]]) -> Tuple[str, int, List[int]]:
    """Compile a layout into (struct_format, entry_size, field_widths)."""
    fmt = ">"
    widths: List[int] = []
    for _, f in layout:
        m = _FIELD_RE.match(f)
        if not m:
            raise ValueError(f"bad struct format {f!r}")
        n = int(m.group(1) or 1)
        widths.append(n)
        fmt += f if m.group(1) else f
    size = struct.calcsize(fmt)
    return fmt, size, widths


_STRUCT_CACHE: Dict[str, Tuple[str, int, List[int]]] = {}


def _get_struct(layout_key: str, layout: List[Tuple[str, str]]) -> Tuple[str, int, List[int]]:
    cached = _STRUCT_CACHE.get(layout_key)
    if cached is None:
        cached = _layout_struct(layout)
        _STRUCT_CACHE[layout_key] = cached
    return cached


def _decode_value(vals: tuple, idx: int, width: int):
    if width == 1:
        return vals[idx]
    return list(vals[idx:idx + width])


def unpack_entries(data: bytes, start: int, count: int,
                   layout: List[Tuple[str, str]], layout_key: str) -> List[dict]:
    """Unpack ``count`` fixed-size entries of ``layout`` from ``data``."""
    fmt, size, widths = _get_struct(layout_key, layout)
    if start + count * size > len(data):
        raise KmpError(
            f"section {layout_key}: need {count * size} entry bytes at "
            f"0x{start:X}, only {len(data) - start} available"
        )
    entries: List[dict] = []
    unpack = struct.unpack_from
    names = [n for n, _ in layout]
    for i in range(count):
        vals = unpack(fmt, data, start + i * size)
        entry = {}
        idx = 0
        for name, width in zip(names, widths):
            entry[name] = _decode_value(vals, idx, width)
            idx += width
        entries.append(entry)
    return entries


def parse_poti(data: bytes, start: int, count: int) -> List[dict]:
    """Parse the variable-size POTI (routes) section."""
    routes: List[dict] = []
    pos = start
    for _ in range(count):
        if pos + 4 > len(data):
            raise KmpError("POTI truncated (route header)")
        npoints, s1, s2 = struct.unpack_from(">HBB", data, pos)
        pos += 4
        if pos + npoints * 16 > len(data):
            raise KmpError("POTI truncated (route points)")
        points = []
        for _ in range(npoints):
            x, y, z, p1, p2 = struct.unpack_from(">fffHH", data, pos)
            pos += 16
            points.append({"position": [x, y, z], "setting1": p1, "setting2": p2})
        routes.append({"setting1": s1, "setting2": s2, "points": points})
    return routes


class Section:
    __slots__ = ("name", "offset", "count", "extra", "entries")

    def __init__(self, name: str, offset: int, count: int, extra: int, entries):
        self.name = name
        self.offset = offset      # offset as stored in the header
        self.count = count
        self.extra = extra
        self.entries = entries    # list[dict] | None (not decoded)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Section {self.name} count={self.count} extra={self.extra}>"


class Kmp:
    __slots__ = ("magic", "file_length", "version", "header_length",
                 "section_count", "base", "sections")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

    @property
    def section_names(self) -> List[str]:
        # Preserve file order.
        return [s.name for s in self.sections]

    def get(self, name: str) -> Optional[Section]:
        for s in self.sections:
            if s.name == name:
                return s
        return None

    def entries(self, name: str) -> List[dict]:
        sec = self.get(name)
        if sec is None or sec.entries is None:
            return []
        return sec.entries


_SECTIONISH = re.compile(rb"^[A-Z0-9_]{4}$")


def _find_base(data: bytes, offsets: List[int], header_length: int) -> int:
    """Determine what section offsets are relative to.

    The wiki says "relative to the end of the header", but we validate that
    interpretation against the section-name magics and fall back to other
    common bases if needed. Any 4 character A-Z0-9_ name counts as a section
    (unknown extension sections are tolerated; only their base is validated).
    """
    candidates = [header_length, 0, 4, 0x0C]
    for base in candidates:
        ok = True
        for off in offsets:
            a = base + off
            if a < 0 or a + 4 > len(data):
                ok = False
                break
            if not _SECTIONISH.match(data[a:a + 4]):
                ok = False
                break
        if ok:
            return base
    # Produce a helpful error message using the preferred base.
    tried = []
    for off in offsets[:4]:
        a = header_length + off
        tried.append(data[a:a + 4] if 0 <= a + 4 <= len(data) else b"???")
    raise KmpError(
        f"could not locate sections; at base=header_length the first "
        f"section magics are {tried!r}"
    )


def parse_kmp(data: bytes) -> Kmp:
    """Parse a KMP file (raw, decompressed bytes)."""
    if len(data) < 0x0C:
        raise KmpError("buffer too small for KMP header")
    magic = data[:4]
    if magic not in KNOWN_MAGICS:
        raise KmpError(f"bad KMP magic {magic!r}")

    file_length, section_count, header_length = struct.unpack_from(">IHH", data, 4)
    if not (1 <= section_count <= MAX_SECTIONS):
        raise KmpError(f"implausible section count {section_count}")
    if header_length < 0x0C or header_length > 0x400:
        raise KmpError(f"implausible header length {header_length}")

    offsets_start = header_length - section_count * 4
    if offsets_start < 0x0C or offsets_start + section_count * 4 > len(data):
        raise KmpError("section offset table outside of buffer")
    offsets = list(struct.unpack_from(f">{section_count}I", data, offsets_start))

    version: Optional[int] = None
    version_at = offsets_start - 4
    if version_at >= 0x0C:
        version = struct.unpack_from(">I", data, version_at)[0]

    base = _find_base(data, offsets, header_length)

    sections: List[Section] = []
    seen: set = set()
    for off in offsets:
        a = base + off
        if a + 8 > len(data):
            raise KmpError(f"section at 0x{a:X} outside of buffer")
        name = data[a:a + 4].decode("latin1")
        if name in seen:
            raise KmpError(f"duplicate section {name}")
        seen.add(name)
        count, extra = struct.unpack_from(">HH", data, a + 4)
        entries_start = a + 8

        entries = None
        layout = LAYOUTS.get(name, "__missing__")
        if name == "POTI":
            entries = parse_poti(data, entries_start, count)
        elif isinstance(layout, list):
            entries = unpack_entries(data, entries_start, count, layout, name)
        # Unknown section: leave entries as None (raw bytes stay untouched).

        sections.append(Section(name, off, count, extra, entries))

    return Kmp(
        magic=magic.decode("latin1"),
        file_length=file_length,
        version=version,
        header_length=header_length,
        section_count=section_count,
        base=base,
        sections=sections,
    )
