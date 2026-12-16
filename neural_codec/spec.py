"""Utilities for decoding the existing file2video stream format.

Matches ``backend/codec.py`` in the metaDATA repo:

    magic       4 bytes   b"F2V1"
    name_len    uint16    big-endian
    filename    name_len  bytes, UTF-8 (max 255 bytes)
    payload_len uint64    big-endian
    crc32       uint32    big-endian, CRC32 of the payload file

Payload is stored in video order, three bytes per pixel (R, G, B), with
zero-padding only in the final frame.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"F2V1"
MAX_NAME_BYTES = 255

PRESET_SIZES: tuple[tuple[int, int], ...] = (
    (320, 180),
    (640, 360),
    (1280, 720),
    (1920, 1080),
)

_HEADER_PREFIX = struct.Struct(">4sH")
_HEADER_SUFFIX = struct.Struct(">QI")


@dataclass(frozen=True)
class File2VideoHeader:
    filename: str
    payload_length: int
    crc32: int
    header_length: int
    magic: bytes = MAGIC


def build_header(filename: str, payload_length: int, crc32: int) -> bytes:
    """Build the header exactly like backend/codec.py does."""

    name = Path(filename).name.encode("utf-8")
    if len(name) > MAX_NAME_BYTES:
        # Truncate without cutting a multi-byte UTF-8 character in half.
        name = name[:MAX_NAME_BYTES].decode("utf-8", "ignore").encode("utf-8")
    return (
        _HEADER_PREFIX.pack(MAGIC, len(name))
        + name
        + _HEADER_SUFFIX.pack(int(payload_length), int(crc32) & 0xFFFFFFFF)
    )


def parse_header(data: bytes | bytearray, offset: int = 0) -> File2VideoHeader:
    if len(data) - offset < _HEADER_PREFIX.size:
        raise ValueError("Not enough data for a file2video header")

    magic, name_length = _HEADER_PREFIX.unpack_from(data, offset)
    if magic != MAGIC:
        raise ValueError(f"Bad magic {magic!r}, expected {MAGIC!r}")
    if name_length > MAX_NAME_BYTES:
        raise ValueError(f"Filename length {name_length} exceeds {MAX_NAME_BYTES}")

    name_start = offset + _HEADER_PREFIX.size
    name_end = name_start + name_length
    suffix_end = name_end + _HEADER_SUFFIX.size
    if len(data) < suffix_end:
        raise ValueError("Truncated file2video header")

    payload_length, crc32 = _HEADER_SUFFIX.unpack_from(data, name_end)
    filename = bytes(data[name_start:name_end]).decode("utf-8", "replace")
    return File2VideoHeader(
        filename=filename,
        payload_length=int(payload_length),
        crc32=int(crc32) & 0xFFFFFFFF,
        header_length=suffix_end - offset,
    )


def frame_capacity(width: int, height: int) -> int:
    """Bytes carried by one frame: three bytes per pixel."""

    return int(width) * int(height) * 3


def split_into_frames(data: bytes, width: int, height: int):
    """Yield fixed-capacity frames, zero-padding only the final one."""

    capacity = frame_capacity(width, height)
    if capacity <= 0:
        raise ValueError("Frame dimensions must be positive")
    if not data:
        yield bytes(capacity)
        return
    for start in range(0, len(data), capacity):
        yield data[start : start + capacity].ljust(capacity, b"\x00")


def candidate_sizes(
    downloaded_width: int,
    downloaded_height: int,
    *,
    include_downloaded: bool = True,
) -> list[tuple[int, int]]:
    """Likely original 16:9 sizes, ordered by plausibility."""

    candidates: list[tuple[int, int]] = []

    def add(width: int, height: int) -> None:
        width, height = int(width), int(height)
        if width >= 16 and height >= 16 and (width, height) not in candidates:
            candidates.append((width, height))

    for size in PRESET_SIZES:
        add(*size)
    if include_downloaded:
        add(downloaded_width, downloaded_height)

    for width in (320, 426, 640, 854, 960, 1280, 1600, 1920, 2560, 3840):
        height = max(16, int(round((width * 9 / 16) / 2) * 2))
        add(width, height)

    aspect = downloaded_width / max(1, downloaded_height)
    downloaded_area = max(1, downloaded_width * downloaded_height)

    def score(size: tuple[int, int]) -> float:
        width, height = size
        aspect_error = abs((width / height) - aspect)
        area_error = abs(
            math.log(max(1, width * height)) - math.log(downloaded_area)
        )
        return aspect_error * 10.0 + area_error

    return sorted(candidates, key=score)
