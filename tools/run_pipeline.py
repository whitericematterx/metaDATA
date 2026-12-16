"""One-command automated training pipeline.

    python tools/run_pipeline.py --epochs 20

Does, in order:
  1. checks ffmpeg (installs it with apt on Linux/Colab when missing),
  2. generates real training pairs from the backend codec (unless present),
  3. trains in resumable chunks (checkpoints in artifacts/),
  4. evaluates the final model on a held-out degraded video and writes
     artifacts/training_report.json.

Works locally, in Google Colab (free GPU), Kaggle (free GPU), and GitHub
Actions (free CPU minutes for public repos). See README "Automated training".
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd, **kw):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT, **kw)


def ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    if sys.platform.startswith("linux") and shutil.which("apt-get"):
        print("ffmpeg not found; installing with apt-get (Colab/Linux)...")
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=False)
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise SystemExit(
            "ffmpeg/ffprobe not found on PATH. Install ffmpeg first "
            "(Windows: see README; Colab: apt-get install -y ffmpeg).")


def pairs_ready(pairs_dir: Path) -> bool:
    clean = list((pairs_dir / "clean").glob("*.png")) if (pairs_dir / "clean").is_dir() else []
    dist = list((pairs_dir / "distorted").glob("*.png")) if (pairs_dir / "distorted").is_dir() else []
    return len(clean) > 0 and len(clean) == len(dist)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--chunk-epochs", type=int, default=10, help="Epochs per resumable training chunk")
    p.add_argument("--patch-size", default="128x128")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--base-channels", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--output-dir", default=str(ROOT / "artifacts"))
    p.add_argument("--pairs-dir", default=str(ROOT / "real_pairs"))
    p.add_argument("--work-dir", default=str(Path(os.environ.get("TEMP", "/tmp")) / "f2v_train_work"))
    p.add_argument("--skip-data", action="store_true", help="Reuse existing pairs/holdout")
    p.add_argument("--force-data", action="store_true", help="Regenerate pairs even if present")
    p.add_argument("--eval-only", action="store_true", help="Skip training, only evaluate")
    p.add_argument("--skip-eval", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_pt = out_dir / "last.pt"
    best_pt = out_dir / "best.pt"

    ensure_ffmpeg()

    if not args.skip_data and (args.force_data or not pairs_ready(Path(args.pairs_dir))):
        run([sys.executable, str(ROOT / "tools" / "make_pairs.py"),
             "--pairs-dir", args.pairs_dir, "--work-dir", args.work_dir])
    elif not pairs_ready(Path(args.pairs_dir)):
        raise SystemExit(f"No training pairs in {args.pairs_dir}; run without --skip-data first.")

    if not args.eval_only:
        done = 0
        first = True
        while done < args.epochs:
            chunk = min(args.chunk_epochs, args.epochs - done)
            cmd = [sys.executable, "-m", "neural_codec.train",
                   "--mode", "paired",
                   "--clean-dir", str(Path(args.pairs_dir) / "clean"),
                   "--distorted-dir", str(Path(args.pairs_dir) / "distorted"),
                   "--patch-size", args.patch_size,
                   "--batch-size", str(args.batch_size),
                   "--base-channels", str(args.base_channels),
                   "--learning-rate", str(args.learning_rate if first else args.learning_rate / 2),
                   "--epochs", str(chunk),
                   "--device", args.device,
                   "--output", str(best_pt),
                   "--last-output", str(last_pt)]
            if last_pt.exists():
                cmd += ["--resume", str(last_pt)]
            run(cmd)
            done += chunk
            first = False

    if not args.skip_eval:
        ckpt = last_pt if last_pt.exists() else best_pt
        if not ckpt.exists():
            print(f"No checkpoint at {ckpt}; skipping evaluation.")
            return
        try:
            run([sys.executable, str(ROOT / "tools" / "evaluate.py"),
                 "--checkpoint", str(ckpt),
                 "--manifest", str(Path(args.work_dir) / "manifest.json"),
                 "--report-out", str(out_dir / "training_report.json")])
        except subprocess.CalledProcessError as exc:
            print(f"WARNING: evaluation failed ({exc}); training artifacts kept in {out_dir}")

    print("\nDone. Checkpoints:")
    for f in (best_pt, last_pt):
        if f.exists():
            print(f"  {f} ({f.stat().st_size / 1e6:.1f} MB)")
    report = out_dir / "training_report.json"
    if report.exists():
        print(f"Report: {report}")


if __name__ == "__main__":
    main()
