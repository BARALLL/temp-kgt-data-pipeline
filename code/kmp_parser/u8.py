"""U8 (a.k.a. ARC / DARCH) archive parsing.

Mario Kart Wii course files are Yaz0-compressed U8 archives. After
decompression the layout is::

    0x00  UInt32   magic  0x55AA382D
    0x04  UInt32   offset of the first node
    0x08  UInt32   size of all nodes including the string pool
    0x0C  UInt32   offset of the data section
    0x10  UInt32[4] reserved
    ...   nodes (0x0C bytes each)
    ...   string pool (null terminated ASCII names)
    ...   data section (file contents)

Node structure::

    0x00  Byte      type: 0x00 = file, 0x01 = directory
    0x01  UInt24    offset of the name into the string pool
    0x04  UInt32    file: data offset | directory: parent index
    0x08  UInt32    file: data size   | directory: index of the first node
                                         *not* part of this directory

The first node is always the root directory; its size field holds the total
number of nodes. The string pool starts right behind the last node.
"""

from __future__ import annotations

import struct
from typing import Dict, List, Tuple

MAGIC = 0x55AA382D
NODE_SIZE = 12

# Sanity limits (guards against garbage headers while streaming).
MAX_NODES = 1 << 20
MAX_FS_SIZE = 1 << 28  # 256 MiB


class U8Error(ValueError):
    """Raised when data is not a parseable U8 archive."""


def is_u8(data: bytes) -> bool:
    """Return True if ``data`` starts with the U8 magic."""
    return len(data) >= 4 and struct.unpack_from(">I", data, 0)[0] == MAGIC


class U8Header:
    __slots__ = ("first_node_off", "fs_size", "data_off")

    def __init__(self, first_node_off: int, fs_size: int, data_off: int):
        self.first_node_off = first_node_off
        self.fs_size = fs_size
        self.data_off = data_off

    @property
    def nodes_end(self) -> int:
        """Offset just behind the node table + string pool."""
        return self.first_node_off + self.fs_size


def read_header(data: bytes) -> U8Header:
    """Parse the 0x20 byte U8 file header (needs >= 16 bytes)."""
    if len(data) < 16:
        raise U8Error("buffer too small for U8 header")
    magic, first_node_off, fs_size, data_off = struct.unpack_from(">IIII", data, 0)
    if magic != MAGIC:
        raise U8Error(f"bad U8 magic 0x{magic:08X}")
    if not (0x20 <= first_node_off <= MAX_FS_SIZE):
        raise U8Error(f"implausible first node offset {first_node_off}")
    if not (NODE_SIZE <= fs_size <= MAX_FS_SIZE):
        raise U8Error(f"implausible file system size {fs_size}")
    if data_off < first_node_off + NODE_SIZE:
        raise U8Error(f"implausible data offset {data_off}")
    return U8Header(first_node_off, fs_size, data_off)


def _node_at(data: bytes, off: int) -> Tuple[int, int, int, int]:
    """Return (type, name_offset, value_a, value_b) of the node at ``off``."""
    if off + NODE_SIZE > len(data):
        raise U8Error("node table truncated")
    b = data[off:off + NODE_SIZE]
    ntype = b[0]
    name_off = (b[1] << 16) | (b[2] << 8) | b[3]
    a, bb = struct.unpack_from(">II", b, 4)
    return ntype, name_off, a, bb


class U8Index:
    """File system index of a U8 archive: path -> (data offset, size)."""

    __slots__ = ("header", "node_count", "files")

    def __init__(self, header: U8Header, node_count: int, files: Dict[str, Tuple[int, int]]):
        self.header = header
        self.node_count = node_count
        self.files = files  # path -> (offset, size)

    def find_kmp(self) -> Tuple[str, int, int]:
        """Locate the KMP file inside the archive.

        Prefers ``course.kmp`` (any case, any directory), then falls back to
        any ``*.kmp`` file. Returns (path, offset, size).

        Raises :class:`U8Error` if no KMP file exists.
        """
        kmps = sorted(p for p in self.files if p.lower().endswith(".kmp"))
        if not kmps:
            raise U8Error("archive contains no .kmp file")
        preferred = [p for p in kmps if p.rsplit("/", 1)[-1].lower() == "course.kmp"]
        path = preferred[0] if preferred else kmps[0]
        off, size = self.files[path]
        return path, off, size


def parse_index(data: bytes, header: U8Header | None = None) -> U8Index:
    """Parse the U8 file system index.

    ``data`` must contain the complete node table and string pool, i.e. at
    least ``header.first_node_off + header.fs_size`` bytes. File *contents*
    are not required - only their offsets/sizes from the nodes.
    """
    if header is None:
        header = read_header(data)

    # Root node: its size field is the total node count.
    ntype, _, _, root_size = _node_at(data, header.first_node_off)
    if ntype != 0x01:
        raise U8Error("root node is not a directory")
    node_count = root_size
    if not (1 <= node_count <= MAX_NODES):
        raise U8Error(f"implausible node count {node_count}")
    if header.first_node_off + node_count * NODE_SIZE > len(data):
        raise U8Error("node table truncated")

    strpool_off = header.first_node_off + node_count * NODE_SIZE
    if strpool_off > len(data):
        raise U8Error("string pool truncated")

    pool_size = header.fs_size - (strpool_off - header.first_node_off)

    def name_at(name_off: int) -> str:
        if name_off >= pool_size:
            raise U8Error(f"file name offset {name_off} outside of string pool")
        start = strpool_off + name_off
        end = data.find(b"\x00", start, strpool_off + pool_size)
        if end < 0:
            raise U8Error("unterminated file name")
        return data[start:end].decode("ascii", "replace")

    # Iterative walk over the node table building full paths.
    files: Dict[str, Tuple[int, int]] = {}

    def walk(start: int, end: int, prefix: str) -> None:
        i = start
        while i < end:
            ntype, name_off, a, b = _node_at(data, header.first_node_off + i * NODE_SIZE)
            name = name_at(name_off)
            if ntype == 0x01:  # directory
                if a >= node_count or b > node_count or b <= i:
                    raise U8Error(f"bad directory node {i} (parent={a}, skip={b})")
                if name in ("", "."):
                    child_prefix = prefix
                else:
                    child_prefix = prefix + name + "/"
                walk(i + 1, b, child_prefix)
                i = b
            elif ntype == 0x00:  # file
                path = prefix + name
                files[path] = (a, b)
                i += 1
            else:
                raise U8Error(f"unknown node type {ntype} at node {i}")

    # Node 0 is the root directory; its skip field == node count.
    walk(1, node_count, "")
    return U8Index(header, node_count, files)


def read_file(data: bytes, index: U8Index, path: str) -> bytes:
    """Return the contents of ``path`` from a fully decompressed archive."""
    off, size = index.files[path]
    if off + size > len(data):
        raise U8Error(f"file {path!r} extends past end of archive")
    return bytes(data[off:off + size])
