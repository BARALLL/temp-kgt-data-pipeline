"""Yaz0 decompression.

Yaz0 is Nintendo's compression used for Mario Kart Wii .szs files. A .szs
file is a Yaz0-compressed U8 archive (see :mod:`mkwtool.u8`).

Stream layout::

    0x00  Char[4]   magic  "Yaz0"
    0x04  UInt32    uncompressed size (big endian)
    0x08  UInt8[8]  reserved / zero
    0x10  ...       compressed data

Compressed data is read as a sequence of "control bytes". Each bit of the
control byte (MSB first) describes one item:

* bit = 1 -> the next byte is a literal byte, copied verbatim.
* bit = 0 -> a 2 byte back reference:
    byte1 byte2
    dist   = ((byte1 & 0x0F) << 8) | byte2      (distance - 1)
    length = (byte1 >> 4) + 2, or if the high nibble is 0:
             next_byte + 0x12
  ``length`` bytes are copied from ``output_pos - dist - 1``. The copy may
  overlap the end of the output (run-length style); that is handled by
  repeating the existing suffix pattern.
"""

from __future__ import annotations

import struct

MAGIC = b"Yaz0"

# Number of output bytes to buffer before yielding a chunk. The consumer of
# ``decompress_iter`` can stop the stream early (e.g. once the part of the
# archive it needs has been decoded), which saves time on large files.
DEFAULT_CHUNK = 1 << 16


class Yaz0Error(ValueError):
    """Raised when a stream is not valid Yaz0 data."""


def is_yaz0(data: bytes) -> bool:
    """Return True if ``data`` looks like a Yaz0 stream."""
    return data[:4] == MAGIC


def uncompressed_size(data: bytes) -> int:
    """Return the declared uncompressed size of a Yaz0 stream."""
    if not is_yaz0(data):
        raise Yaz0Error(f"not a Yaz0 stream (magic={data[:4]!r})")
    return struct.unpack_from(">I", data, 4)[0]


def decompress_iter(data: bytes, chunk_size: int = DEFAULT_CHUNK):
    """Decompress a Yaz0 stream, yielding output chunks (``bytes``).

    The stream is decompressed incrementally. A consumer may stop iterating
    early (the generator is simply abandoned); the bytes yielded so far are
    still valid output, just truncated at a chunk boundary.

    Raises :class:`Yaz0Error` on malformed input.
    """
    if not is_yaz0(data):
        raise Yaz0Error(f"not a Yaz0 stream (magic={data[:4]!r})")
    size = struct.unpack_from(">I", data, 4)[0]

    src = data
    src_len = len(data)
    pos = 16
    out = bytearray()
    emitted = 0

    while len(out) < size:
        if pos >= src_len:
            raise Yaz0Error("truncated Yaz0 stream (missing control byte)")
        ctrl = src[pos]
        pos += 1

        # Fast path: all 8 items are literal bytes.
        if ctrl == 0xFF:
            end = pos + 8
            if end > src_len:
                raise Yaz0Error("truncated Yaz0 stream (literals)")
            out += src[pos:end]
            pos = end
            if len(out) >= size:
                out = out[:size]
                break
            if len(out) - emitted >= chunk_size:
                yield bytes(out[emitted:])
                emitted = len(out)
            continue

        exhausted = False
        for shift in range(7, -1, -1):
            if len(out) >= size:
                exhausted = True
                break
            if ctrl & (1 << shift):
                if pos >= src_len:
                    raise Yaz0Error("truncated Yaz0 stream (literal)")
                out.append(src[pos])
                pos += 1
            else:
                if pos + 1 >= src_len:
                    raise Yaz0Error("truncated Yaz0 stream (back reference)")
                b1 = src[pos]
                b2 = src[pos + 1]
                pos += 2
                dist = ((b1 & 0x0F) << 8) | b2
                length = b1 >> 4
                if length == 0:
                    if pos >= src_len:
                        raise Yaz0Error("truncated Yaz0 stream (long copy)")
                    length = src[pos] + 0x12
                    pos += 1
                else:
                    length += 2
                start = len(out) - dist - 1
                if start < 0:
                    raise Yaz0Error(
                        f"invalid Yaz0 back reference: dist={dist} at output {len(out)}"
                    )
                period = len(out) - start  # == dist + 1
                if length <= period:
                    # No overlap: plain slice copy (fast path).
                    out += out[start:start + length]
                else:
                    # Overlapping copy == repeating the suffix pattern.
                    seg = bytes(out[start:])
                    reps = (length + period - 1) // period
                    out += (seg * reps)[:length]

        if exhausted:
            break

        if len(out) - emitted >= chunk_size:
            yield bytes(out[emitted:])
            emitted = len(out)

    if len(out) > emitted:
        yield bytes(out[emitted:])


def decompress(data: bytes) -> bytes:
    """Decompress a complete Yaz0 stream and return the output bytes."""
    parts = list(decompress_iter(data, chunk_size=1 << 24))
    return b"".join(parts)
