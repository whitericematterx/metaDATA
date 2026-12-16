"""Decode a downloaded file2video video back into the original file.

The decoder works without PyTorch: pass no checkpoint and frames are used as
they are read. With a checkpoint, each frame is first resized to the guessed
source size and then restored by the network.
"""

from __future__ import annotations

import argparse
import math
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .spec import MAGIC, candidate_sizes, parse_header


@dataclass
class DecodeResult:
    output_path: Path
    width: int
    height: int
    frames_used: int
    payload_length: int | None
    crc_ok: bool | None
    filename: str | None


def parse_size(value: str) -> tuple[int, int]:
    try:
        width, height = value.lower().split("x", 1)
        return int(width), int(height)
    except Exception as exc:
        raise argparse.ArgumentTypeError("Size must look like 640x360") from exc


def resize_rgb(img: np.ndarray, width: int, height: int) -> np.ndarray:
    if img.shape[1] == width and img.shape[0] == height:
        return img
    interpolation = (
        cv2.INTER_AREA
        if width < img.shape[1] or height < img.shape[0]
        else cv2.INTER_LINEAR
    )
    return cv2.resize(img, (width, height), interpolation=interpolation)


def extract_unique_frames(
    video_path: str | Path,
    *,
    max_frames: int | None = None,
    duplicate_threshold: float = 2.0,
) -> list[np.ndarray]:
    """Extract RGB frames, dropping consecutive near-duplicates."""

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frames: list[np.ndarray] = []
    last_accepted: np.ndarray | None = None
    try:
        while max_frames is None or len(frames) < max_frames:
            ok, bgr_frame = capture.read()
            if not ok:
                break
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            if last_accepted is not None and last_accepted.shape == rgb_frame.shape:
                mean_abs_diff = float(
                    np.mean(
                        np.abs(
                            rgb_frame.astype(np.float32)
                            - last_accepted.astype(np.float32)
                        )
                    )
                )
                if mean_abs_diff <= duplicate_threshold:
                    continue
            frames.append(rgb_frame.copy())
            last_accepted = rgb_frame
    finally:
        capture.release()

    if not frames:
        raise ValueError("No frames could be extracted from the video")
    return frames


class FrameRestorer:
    """Optional neural restoration; a no-op when no checkpoint is given."""

    def __init__(self, checkpoint: str | Path | None = None, *, device: str = "auto"):
        self.model = None
        self.device = None
        self.torch = None
        if checkpoint is None:
            return

        import torch

        from .model import RestorationNet

        self.torch = torch
        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        data = torch.load(
            checkpoint, map_location=self.device, weights_only=True
        )
        base_channels = int(data.get("base_channels", 32))
        self.model = RestorationNet(base_channels).to(self.device)
        self.model.load_state_dict(data["model_state"])
        self.model.eval()

    @property
    def active(self) -> bool:
        return self.model is not None

    def restore(self, rgb: np.ndarray) -> np.ndarray:
        if self.model is None:
            return rgb.copy()

        torch = self.torch
        with torch.no_grad():
            tensor = (
                torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
                .float()
                .div_(255.0)
                .unsqueeze(0)
                .to(self.device)
            )
            output = self.model(tensor)[0]
        restored = output.clamp(0, 1).cpu().numpy().transpose(1, 2, 0) * 255.0
        return np.rint(restored).astype(np.uint8)


def score_header(data: bytes) -> tuple[float, str]:
    """Score how plausible a restored beginning-of-stream looks."""

    score = 0.0
    matching_prefix = 0
    for actual, expected in zip(data[:4], MAGIC):
        if actual == expected:
            matching_prefix += 1
        else:
            break
    score += matching_prefix * 20.0
    if matching_prefix < 4:
        return score, f"magic prefix {matching_prefix}/4"

    try:
        header = parse_header(data)
    except Exception as exc:
        return score, str(exc)

    score += 30.0
    if header.filename:
        printable = sum(32 <= ord(char) < 127 for char in header.filename)
        score += 30.0 * printable / len(header.filename)
    if header.payload_length > 0:
        score += 10.0
    return score, (
        f"magic OK, name={header.filename!r}, payload={header.payload_length}"
    )


def choose_frame_size(
    frames: Sequence[np.ndarray],
    restorer: FrameRestorer,
    *,
    explicit_size: tuple[int, int] | None,
) -> tuple[tuple[int, int], float, str]:
    first = frames[0]
    if explicit_size is not None:
        width, height = explicit_size
        restored = restorer.restore(resize_rgb(first, width, height))
        score, note = score_header(restored.tobytes())
        return explicit_size, score, note

    best_size = (first.shape[1], first.shape[0])
    best_score = -math.inf
    best_note = "no candidate evaluated"
    for width, height in candidate_sizes(first.shape[1], first.shape[0]):
        restored = restorer.restore(resize_rgb(first, width, height))
        score, note = score_header(restored.tobytes())
        if score > best_score:
            best_size = (width, height)
            best_score = score
            best_note = note
    return best_size, best_score, best_note


def decode_frames(
    frames: Sequence[np.ndarray],
    output_path: str | Path,
    *,
    checkpoint: str | Path | None = None,
    frame_size: tuple[int, int] | None = None,
    device: str = "auto",
    restorer: FrameRestorer | None = None,
    verbose: bool = True,
) -> DecodeResult:
    """Recover a payload from already-extracted RGB frames."""

    if not frames:
        raise ValueError("No frames supplied")

    if restorer is None:
        restorer = FrameRestorer(checkpoint, device=device)

    (width, height), score, note = choose_frame_size(
        frames, restorer, explicit_size=frame_size
    )
    if verbose:
        print(f"Selected source size: {width}x{height} (score={score:.1f}; {note})")

    stream = bytearray()
    accepted_frames = 0
    header = None

    for frame in frames:
        restored = restorer.restore(resize_rgb(frame, width, height))
        stream.extend(restored.tobytes())
        accepted_frames += 1

        # Stop as soon as a valid header and its whole payload are present.
        try:
            candidate = parse_header(stream)
        except Exception:
            continue
        if len(stream) >= candidate.header_length + candidate.payload_length:
            header = candidate
            break

    if header is None:
        try:
            header = parse_header(stream)
        except Exception as exc:
            raise ValueError(
                f"Could not parse restored file2video header: {exc}"
            ) from exc

    needed = header.header_length + header.payload_length
    if len(stream) < needed:
        raise ValueError(
            f"Stream ended early: have {len(stream)} bytes, need {needed}"
        )

    payload = bytes(stream[header.header_length : needed])
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    crc_ok = actual_crc == header.crc32

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(payload)

    return DecodeResult(
        output_path=output_path,
        width=width,
        height=height,
        frames_used=accepted_frames,
        payload_length=header.payload_length,
        crc_ok=crc_ok,
        filename=header.filename,
    )


def decode_video(
    video_path: str | Path,
    output_path: str | Path,
    *,
    checkpoint: str | Path | None = None,
    frame_size: tuple[int, int] | None = None,
    device: str = "auto",
    max_frames: int | None = None,
    duplicate_threshold: float = 2.0,
    verbose: bool = True,
) -> DecodeResult:
    frames = extract_unique_frames(
        video_path,
        max_frames=max_frames,
        duplicate_threshold=duplicate_threshold,
    )
    return decode_frames(
        frames,
        output_path,
        checkpoint=checkpoint,
        frame_size=frame_size,
        device=device,
        verbose=verbose,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("output")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--frame-size", type=parse_size, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--duplicate-threshold",
        type=float,
        default=2.0,
        help="Mean absolute RGB difference below which a frame is a duplicate",
    )
    args = parser.parse_args()

    try:
        result = decode_video(
            args.video,
            args.output,
            checkpoint=args.checkpoint,
            frame_size=args.frame_size,
            device=args.device,
            max_frames=args.max_frames,
            duplicate_threshold=args.duplicate_threshold,
        )
    except ValueError as exc:
        print(f"Decode failed: {exc}")
        raise SystemExit(1) from None
    print(f"Frames used: {result.frames_used}")
    print(f"Payload bytes: {result.payload_length}")
    print(f"Original filename: {result.filename}")
    print(f"CRC32 OK: {result.crc_ok}")
    print(f"Wrote recovered payload to {result.output_path}")
    if not result.crc_ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
