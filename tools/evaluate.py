"""Evaluate a trained checkpoint on the held-out degraded video.

Reports, per frame:
  - baseline (damaged frame as-is) vs clean frame metrics
  - model output vs clean frame metrics
and attempts a full decode of the holdout video with and without the model,
comparing recovered payload bytes to the original file.

Writes a JSON report (default: artifacts/training_report.json).
"""

from __future__ import annotations

import argparse
import sys
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from neural_codec.inference import FrameRestorer, decode_video
from neural_codec.losses import compute_metrics

def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    arr = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return torch.from_numpy(arr).float().div_(255.0).unsqueeze(0)


def read_rgb_frames(video: Path):
    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def frame_metrics(frames_pred, frames_clean):
    agg = {"byte_accuracy": 0.0, "mae_255": 0.0, "pixel_accuracy": 0.0, "psnr": 0.0}
    for pred, clean in zip(frames_pred, frames_clean):
        m = compute_metrics(to_tensor(pred), to_tensor(clean))
        for k in agg:
            agg[k] += m[k]
    n = max(1, len(frames_clean))
    return {k: v / n for k, v in agg.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(ROOT / "artifacts" / "last.pt"))
    parser.add_argument("--manifest", default=str(Path(os.environ.get("TEMP", "/tmp")) / "f2v_train_work" / "manifest.json"))
    parser.add_argument("--report-out", default=str(ROOT / "artifacts" / "training_report.json"))
    parser.add_argument("--skip-decode", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    clean_video = Path(manifest["holdout_clean_video"])
    dist_video = Path(manifest["holdout_distorted_video"])
    original = Path(manifest["holdout_original"]).read_bytes()
    width, height = int(manifest.get("width", 640)), int(manifest.get("height", 360))

    clean_frames = read_rgb_frames(clean_video)
    dist_frames = read_rgb_frames(dist_video)
    n = min(len(clean_frames), len(dist_frames))
    clean_frames, dist_frames = clean_frames[:n], dist_frames[:n]

    baseline = frame_metrics(dist_frames, clean_frames)

    restorer = FrameRestorer(args.checkpoint)
    restored = [restorer.restore(f) for f in dist_frames]
    model_metrics = frame_metrics(restored, clean_frames)

    report = {
        "checkpoint": args.checkpoint,
        "frames_evaluated": n,
        "baseline_distorted_vs_clean": baseline,
        "model_vs_clean": model_metrics,
    }
    print("Baseline (damaged frame as-is): "
          f"byte_acc={baseline['byte_accuracy']:.2%} mae={baseline['mae_255']:.2f} "
          f"psnr={baseline['psnr']:.2f}dB")
    print("Model restored:                 "
          f"byte_acc={model_metrics['byte_accuracy']:.2%} mae={model_metrics['mae_255']:.2f} "
          f"psnr={model_metrics['psnr']:.2f}dB")

    if not args.skip_decode:
        results = {}
        for label, ckpt in (("baseline", None), ("model", args.checkpoint)):
            out = clean_video.with_name(f"holdout_{label}_recovered.bin")
            try:
                res = decode_video(dist_video, out, checkpoint=ckpt,
                                   frame_size=(width, height), verbose=False)
                recovered = out.read_bytes()
                common = min(len(recovered), len(original))
                byte_acc = (np.frombuffer(recovered[:common], np.uint8)
                            == np.frombuffer(original[:common], np.uint8)).mean() if common else 0.0
                results[label] = {
                    "crc_ok": bool(res.crc_ok),
                    "filename": res.filename,
                    "bytes_recovered": len(recovered),
                    "payload_byte_accuracy": float(byte_acc),
                    "exact": recovered == original,
                }
            except ValueError as exc:
                results[label] = {"error": str(exc)}
            print(f"Full decode [{label}]: {results[label]}")
        report["full_decode"] = results

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Report written to {out_path}")


if __name__ == "__main__":
    main()
