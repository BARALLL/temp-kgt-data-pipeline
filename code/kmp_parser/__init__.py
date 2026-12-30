"""mkwtool - extract KMP data from Mario Kart Wii SZS files.

Public API::

    from mkwtool import extract_track, load_tracks

    track = extract_track("track.szs")     # dict with checkpoints, start points,
    cps = track["checkpoints"]             # enemy/item paths, objects, ...

    for track in load_tracks("kmp.jsonl"):
        ...
"""

from .yaz0 import Yaz0Error, decompress as yaz0_decompress, is_yaz0
from .u8 import U8Error, is_u8, parse_index
from .kmp import KmpError, is_kmp, parse_kmp
from .extract import (
    TrackError,
    build_checkpoints,
    build_kmp_data,
    extract_from_bytes,
    extract_track,
    load_kmp_bytes,
    load_tracks,
)

__version__ = "1.1.0"

__all__ = [
    "extract_track",
    "extract_from_bytes",
    "load_tracks",
    "load_kmp_bytes",
    "build_kmp_data",
    "build_checkpoints",
    "parse_kmp",
    "parse_index",
    "yaz0_decompress",
    "is_yaz0",
    "is_u8",
    "is_kmp",
    "TrackError",
    "KmpError",
    "U8Error",
    "Yaz0Error",
    "__version__",
]
