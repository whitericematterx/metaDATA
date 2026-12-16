"""Generate REAL training pairs using the actual backend codec.

Encodes payload files with backend/codec.py (FFV1 .mkv), then simulates a
lossy platform round trip with ffmpeg (H.264, YUV 4:2:0, rescaling) and saves
frame pairs as PNGs:

    real_pairs/clean/frame_000001.png
    real_pairs/distorted/frame_000001.png

Also builds a held-out file (never used for training) and writes a manifest
JSON describing the work directory and the holdout video paths.

Requires ffmpeg/ffprobe on PATH.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import codec  # noqa: E402  (the real file2video encoder)

W, H, FPS = 640, 360, 60

# Lossy "platform" round trips simulated with ffmpeg.
VARIANTS = {
    "a_crf22": ["-vf", "scale=640:360", "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "22", "-pix_fmt", "yuv420p"],
    "b_platform": ["-vf", "scale=426:240,scale=640:360:flags=lanczos",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
                   "-pix_fmt", "yuv420p"],
    "c_strong_crf32": ["-vf", "scale=320:180,scale=640:360:flags=lanczos",
                       "-c:v", "libx264", "-preset", "veryfast", "-crf", "32",
                       "-pix_fmt", "yuv420p"],
}


def structured_bytes(n: int) -> bytes:
    chunk = (b'{"file":"report.txt","status":"ok","value":12345}\n'
             b"The quick brown fox jumps over the lazy dog 0123456789\n")
    return (chunk * (n // len(chunk) + 1))[:n]


def read_frames(video: Path):
    """Read frames with OpenCV (BGR), exactly as inference does."""
    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from {video}")
    return frames


def degrade(clean_video: Path, out_mp4: Path, args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clean_video)]
                   + args + [str(out_mp4)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default=str(Path(os.environ.get("TEMP", "/tmp")) / "f2v_train_work"))
    parser.add_argument("--pairs-dir", default=str(ROOT / "real_pairs"))
    parser.add_argument("--random-files", type=int, default=4)
    parser.add_argument("--text-files", type=int, default=2)
    parser.add_argument("--payload-bytes", type=int, default=4_200_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise SystemExit("ffmpeg/ffprobe not found on PATH. Install ffmpeg first.")

    work = Path(args.work_dir)
    if work.exists():
        shutil.rmtree(work)
    (work / "videos").mkdir(parents=True)

    pairs = Path(args.pairs_dir)
    for sub in ("clean", "distorted"):
        d = pairs / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    rng = np.random.default_rng(args.seed)
    train_files = []
    for i in range(args.random_files):
        data = rng.integers(0, 256, size=args.payload_bytes, dtype=np.uint8).tobytes()
        train_files.append((f"rand{i}", data))
    for i in range(args.text_files):
        train_files.append((f"text{i}", structured_bytes(args.payload_bytes)))

    pair_count = 0
    for tag, data in train_files:
        src = work / "videos" / f"{tag}.bin"
        src.write_bytes(data)
        clean_video = work / "videos" / f"{tag}.mkv"
        codec.encode(str(src), f"{tag}.bin", str(clean_video), W, H, FPS)
        clean_frames = read_frames(clean_video)
        print(f"{tag}: {len(clean_frames)} frames, {len(data)} bytes")
        for vtag, vargs in VARIANTS.items():
            mp4 = work / "videos" / f"{tag}_{vtag}.mp4"
            degrade(clean_video, mp4, vargs)
            dist_frames = read_frames(mp4)
            assert len(dist_frames) == len(clean_frames), (tag, vtag)
            for fi, (cf, df) in enumerate(zip(clean_frames, dist_frames)):
                stem = f"{tag}_{vtag}_{fi:06d}"
                assert cv2.imwrite(str(pairs / "clean" / f"{stem}.png"), cf)
                assert cv2.imwrite(str(pairs / "distorted" / f"{stem}.png"), df)
                pair_count += 1

    # Held-out file: encoded and degraded but NEVER used for training.
    hold_data = rng.integers(0, 256, size=2_000_000, dtype=np.uint8).tobytes()
    hold_src = work / "videos" / "holdout.bin"
    hold_src.write_bytes(hold_data)
    hold_clean = work / "videos" / "holdout.mkv"
    codec.encode(str(hold_src), "holdout.bin", str(hold_clean), W, H, FPS)
    hold_mp4 = work / "videos" / "holdout_b_platform.mp4"
    degrade(hold_clean, hold_mp4, VARIANTS["b_platform"])

    manifest = {
        "work": str(work),
        "pairs": pair_count,
        "holdout_clean_video": str(hold_clean),
        "holdout_distorted_video": str(hold_mp4),
        "holdout_original": str(hold_src),
        "width": W,
        "height": H,
    }
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"PAIRS: {pair_count}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
