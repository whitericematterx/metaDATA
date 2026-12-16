"""Runnable smoke test: python smoke_test.py

Two stages:

1. Format + decoder round trip. This needs only NumPy and OpenCV, so it also
   verifies that the decoder recovers bytes exactly when nothing has damaged
   the frames.
2. Network, loss and dataset shapes. Skipped with a warning when PyTorch is
   not importable.
"""

from __future__ import annotations

import os
import tempfile
import zlib
from pathlib import Path

import numpy as np

from neural_codec.inference import decode_frames
from neural_codec.spec import (
    build_header,
    candidate_sizes,
    frame_capacity,
    parse_header,
    split_into_frames,
)


def frames_from_bytes(data: bytes, width: int, height: int) -> list[np.ndarray]:
    """Rebuild the RGB frames an encoder would have written for `data`."""

    return [
        np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3).copy()
        for frame in split_into_frames(data, width, height)
    ]


def test_format_and_decode() -> None:
    payload = bytes(range(256)) * 20  # 5120 pseudo-random-ish bytes
    header = build_header("example.bin", len(payload), zlib.crc32(payload))
    parsed = parse_header(header + payload)
    assert parsed.filename == "example.bin"
    assert parsed.payload_length == len(payload)
    assert parsed.crc32 == zlib.crc32(payload) & 0xFFFFFFFF

    width, height = 64, 36
    assert frame_capacity(width, height) == width * height * 3

    frames = frames_from_bytes(header + payload, width, height)
    assert all(frame.shape == (height, width, 3) for frame in frames)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "recovered.bin"
        result = decode_frames(
            frames, out, frame_size=(width, height), verbose=False
        )
        assert result.crc_ok is True, "decoder should recover an undamaged stream"
        assert result.filename == "example.bin"
        assert out.read_bytes() == payload

    assert (640, 360) in candidate_sizes(1280, 720)
    print("format + decoder round trip: PASS")


def test_video_round_trip() -> None:
    """Encode frames into a lossless AVI and decode them via decode_video."""

    import cv2

    from neural_codec.inference import decode_video

    payload = bytes(range(256)) * 20
    header = build_header("video_payload.bin", len(payload), zlib.crc32(payload))
    width, height = 32, 18
    frames = frames_from_bytes(header + payload, width, height)
    assert len(frames) >= 2, "test payload should span several frames"

    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "stream.avi"
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"FFV1"), 30.0, (width, height)
        )
        if not writer.isOpened():
            print("video round trip: SKIPPED (FFV1 writer unavailable)")
            return
        try:
            for frame in frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()

        out = Path(tmp) / "recovered.bin"
        result = decode_video(
            video, out, frame_size=(width, height), verbose=False
        )
        assert result.crc_ok is True
        assert result.frames_used == len(frames)
        assert out.read_bytes() == payload

    print("video round trip: PASS")


def test_backend_compat() -> None:
    """Check header compatibility with backend/codec.py when it is present."""

    import sys

    backend_dir = Path(__file__).resolve().parent / "backend"
    if not (backend_dir / "codec.py").is_file():
        print("backend/codec.py compatibility: SKIPPED (no backend/ here)")
        return

    sys.path.insert(0, str(backend_dir))
    try:
        import codec  # type: ignore

        payload = b"compat check payload" * 3
        name = "v2 final (test).bin"
        payload_crc = zlib.crc32(payload) & 0xFFFFFFFF

        ours = build_header(name, len(payload), payload_crc)
        theirs = codec.build_header(name, len(payload), payload_crc)
        assert ours == theirs, "header bytes differ from backend/codec.py"

        parsed = parse_header(theirs + payload)
        their_name, their_size, their_crc, their_len = codec.parse_header(
            ours + payload
        )
        assert their_name == parsed.filename == name
        assert their_size == parsed.payload_length == len(payload)
        assert their_crc == parsed.crc32 == payload_crc
        assert their_len == parsed.header_length

        long_name = "x" * 300 + ".bin"
        assert build_header(long_name, 1, 0) == codec.build_header(long_name, 1, 0)
    finally:
        sys.path.remove(str(backend_dir))
    print("backend/codec.py compatibility: PASS")


def test_torch_stack() -> None:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"torch stack: SKIPPED ({type(exc).__name__}: {exc})")
        return

    from neural_codec.dataset import SyntheticFrameDataset
    from neural_codec.degradation import Distorter
    from neural_codec.losses import RestorationLoss, compute_metrics
    from neural_codec.model import RestorationNet

    rng = np.random.default_rng(0)
    clean = rng.integers(0, 256, size=(37, 65, 3), dtype=np.uint8)
    distorted = Distorter("medium")(clean, rng=rng)
    assert distorted.shape == clean.shape

    dataset = SyntheticFrameDataset(
        length=2, patch_size=(64, 48), profile="medium", seed=123
    )
    item = dataset[0]
    assert item["clean"].shape == (3, 48, 64)
    assert item["distorted"].shape == (3, 48, 64)

    model = RestorationNet(base_channels=8)
    prediction = model(item["distorted"].unsqueeze(0))
    assert prediction.shape == (1, 3, 48, 64)

    odd_output = model(torch.zeros(1, 3, 37, 65))
    assert odd_output.shape == (1, 3, 37, 65)

    loss = RestorationLoss()(prediction, item["clean"].unsqueeze(0))
    assert torch.isfinite(loss)

    metrics = compute_metrics(prediction, item["clean"].unsqueeze(0))
    assert 0.0 <= metrics["byte_accuracy"] <= 1.0

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "checkpoint.pt"
        torch.save(
            {
                "model_state": model.state_dict(),
                "base_channels": 8,
                "epoch": 1,
                "metrics": metrics,
            },
            checkpoint,
        )
        assert checkpoint.stat().st_size > 0

    print("torch stack: PASS")
    print("  metrics:", metrics)


def main() -> None:
    test_format_and_decode()
    test_video_round_trip()
    test_backend_compat()
    test_torch_stack()
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "default")
    main()
