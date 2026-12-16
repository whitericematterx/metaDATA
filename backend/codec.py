"""file2video codec: any file <-> lossless video.

Stream layout (everything is packed 3 bytes per pixel as R, G, B, row by row,
frame after frame):

    "F2V1"            4 bytes   magic
    name_len          2 bytes   big-endian
    name              name_len  UTF-8 original file name
    size              8 bytes   big-endian, original file size in bytes
    crc32             4 bytes   big-endian, CRC32 of the original file
    data              size      the raw file bytes
    padding           zeros     fills the last frame

Example: "Hello " = 48 65 6C 6C 6F 20  ->  pixel (72,101,108), pixel (108,111,32).

Frames are piped to ffmpeg and stored with FFV1 (lossless) so every pixel comes
back bit-exact. A lossy codec (H.264 for YouTube, etc.) would corrupt the data.
"""

import os
import shutil
import struct
import subprocess
import tempfile
import zlib

MAGIC = b"F2V1"
BYTES_PER_PIXEL = 3
MAX_NAME_BYTES = 255
MIN_DIM = 16
MAX_DIM = 7680
FIXED_HEADER = 4 + 2 + 8 + 4  # magic + name_len + size + crc


class CodecError(Exception):
    """A problem the user should be told about (bad input, wrong video, ...)."""


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


# --------------------------------------------------------------------------
# header
# --------------------------------------------------------------------------

def build_header(name: str, size: int, crc: int) -> bytes:
    raw = name.encode("utf-8")[:MAX_NAME_BYTES]
    raw = raw.decode("utf-8", "ignore").encode("utf-8")  # don't cut a character in half
    return MAGIC + struct.pack(">H", len(raw)) + raw + struct.pack(">QI", size, crc)


def parse_header(buf: bytes):
    """Return (name, size, crc, header_length) or raise CodecError."""
    if len(buf) < 6 or buf[:4] != MAGIC:
        raise CodecError(
            "This video was not made by file2video, or it was re-compressed by a "
            "lossy codec and the data is gone."
        )
    name_len = struct.unpack(">H", buf[4:6])[0]
    end = 6 + name_len + 12
    if name_len > MAX_NAME_BYTES or len(buf) < end:
        raise CodecError("The video header is damaged.")
    name = buf[6:6 + name_len].decode("utf-8", "replace")
    size, crc = struct.unpack(">QI", buf[6 + name_len:end])
    return name, size, crc, end


def safe_filename(name: str) -> str:
    name = os.path.basename(name.replace("\\", "/"))
    name = "".join(c for c in name if c.isprintable() and c not in '<>:"|?*')
    return name.strip(" .") or "decoded.bin"


def file_crc32(path: str) -> int:
    crc = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                return crc & 0xFFFFFFFF
            crc = zlib.crc32(chunk, crc)


def check_geometry(width: int, height: int, fps: int) -> None:
    if not (MIN_DIM <= width <= MAX_DIM and MIN_DIM <= height <= MAX_DIM):
        raise CodecError(f"Width and height must be between {MIN_DIM} and {MAX_DIM}.")
    if not (1 <= fps <= 240):
        raise CodecError("FPS must be between 1 and 240.")
    if width * height * BYTES_PER_PIXEL < FIXED_HEADER + MAX_NAME_BYTES:
        raise CodecError("That frame size is too small to hold the file header.")


# --------------------------------------------------------------------------
# encode
# --------------------------------------------------------------------------

def _iter_frames(src: str, header: bytes, frame_bytes: int):
    """Yield header + file bytes cut into frame-sized chunks (last one zero padded)."""
    buf = bytearray(header)
    with open(src, "rb") as f:
        while True:
            if len(buf) < frame_bytes:
                chunk = f.read(frame_bytes - len(buf))
                if not chunk:
                    break
                buf += chunk
            if len(buf) == frame_bytes:
                yield bytes(buf)
                buf = bytearray()
    if buf:
        buf += bytes(frame_bytes - len(buf))
        yield bytes(buf)


def encode(src, display_name, out_path, width, height, fps, preview_path=None, progress=None):
    """Turn the file at `src` into a lossless video at `out_path`. Returns stats."""
    check_geometry(width, height, fps)
    size = os.path.getsize(src)
    header = build_header(display_name, size, file_crc32(src))
    frame_bytes = width * height * BYTES_PER_PIXEL
    frames = max(1, -(-(len(header) + size) // frame_bytes))

    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "bgr0",
        out_path,
    ]
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err)
        try:
            for i, frame in enumerate(_iter_frames(src, header, frame_bytes)):
                if i == 0 and preview_path:
                    _write_preview(frame, width, height, preview_path)
                proc.stdin.write(frame)
                if progress:
                    progress((i + 1) / frames)
            proc.stdin.close()
        except BrokenPipeError:
            pass
        finally:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        code = proc.wait()
        if code != 0:
            err.seek(0)
            raise CodecError("ffmpeg failed: " + err.read().decode(errors="replace")[-400:])

    return {
        "name": display_name,
        "size": size,
        "frames": frames,
        "width": width,
        "height": height,
        "fps": fps,
        "duration": frames / fps,
        "out_size": os.path.getsize(out_path),
    }


def _write_preview(frame: bytes, width: int, height: int, path: str) -> None:
    try:
        import numpy as np
        from PIL import Image
        Image.fromarray(np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3)).save(path)
    except Exception:
        pass  # the preview is a nicety, never a reason to fail


# --------------------------------------------------------------------------
# decode
# --------------------------------------------------------------------------

def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = stream.readinto(view[got:])
        if not r:
            break
        got += r
    return bytes(buf[:got])


def _probe_size(video: str):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", video],
        capture_output=True, text=True,
    )
    try:
        w, h = (int(x) for x in out.stdout.strip().split(",")[:2])
        return w, h
    except ValueError:
        raise CodecError("That doesn't look like a video file ffmpeg can read.")


def decode(video, out_dir, progress=None):
    """Rebuild the original file from a file2video video. Returns stats + output path."""
    width, height = _probe_size(video)
    frame_bytes = width * height * BYTES_PER_PIXEL
    cmd = ["ffmpeg", "-v", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]

    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        try:
            first = _read_exact(proc.stdout, frame_bytes)
            if len(first) < frame_bytes:
                err.seek(0)
                raise CodecError("Could not read any frames. " + err.read().decode(errors="replace")[-300:])

            name, size, expected_crc, header_len = parse_header(first)
            out_name = safe_filename(name)
            out_path = os.path.join(out_dir, out_name)

            crc, remaining = 0, size
            with open(out_path, "wb") as out:
                part = first[header_len:header_len + remaining]
                out.write(part)
                crc = zlib.crc32(part, crc)
                remaining -= len(part)
                while remaining > 0:
                    frame = _read_exact(proc.stdout, frame_bytes)
                    if not frame:
                        raise CodecError("The video ends early; the file is truncated.")
                    part = frame[:remaining]
                    out.write(part)
                    crc = zlib.crc32(part, crc)
                    remaining -= len(part)
                    if progress:
                        progress(1 - remaining / size if size else 1)
        finally:
            proc.kill()
            proc.wait()
            if proc.stdout:
                proc.stdout.close()

    if (crc & 0xFFFFFFFF) != expected_crc:
        os.remove(out_path)
        raise CodecError(
            "Checksum mismatch: the pixels were altered (the video was probably "
            "re-compressed with a lossy codec), so the file can't be recovered exactly."
        )
    return {"name": out_name, "size": size, "path": out_path, "download_name": out_name}
