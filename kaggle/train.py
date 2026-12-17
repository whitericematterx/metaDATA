"""Kaggle script kernel: train the file2video neural codec on a free GPU.

Push with:  kaggle kernels push -p kaggle
(see KAGGLE_RUN_PROMPT.md). Requires internet enabled in kernel-metadata
(clone + pip). Falls back to a static ffmpeg build if ffmpeg is absent.
Outputs (checkpoint + report) are copied to the kernel working dir, which
Kaggle captures as kernel output for download.
"""

import os
import shutil
import subprocess
import sys


def run(cmd, **kw):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def ensure_ffmpeg():
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    print("ffmpeg missing; trying apt-get, then static build...", flush=True)
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=False)
    if shutil.which("ffmpeg"):
        return
    dest = os.path.expanduser("~/ffmpeg_static")
    if not os.path.exists(os.path.join(dest, "ffmpeg")):
        # Linux static build (the gyan.dev zip is Windows-only).
        run(["curl", "-L", "--fail", "-o", "/tmp/ffmpeg.tar.xz",
             "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz"])
        run(["bash", "-c", f"mkdir -p {dest} && tar -xJf /tmp/ffmpeg.tar.xz -C {dest} --strip-components=1"])
    os.environ["PATH"] = dest + os.pathsep + os.environ.get("PATH", "")


def main():
    ensure_ffmpeg()
    if not os.path.exists("metaDATA/tools/run_pipeline.py"):
        run(["git", "clone", "--depth", "1",
             "https://github.com/whitericematterx/metaDATA.git"])
    os.chdir("metaDATA")

    run([sys.executable, "-m", "pip", "install", "-q",
         "opencv-python-headless", "numpy", "pillow"])

    import torch
    print("torch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
        args = ["--epochs", "30", "--chunk-epochs", "10",
                "--patch-size", "256x256", "--batch-size", "16",
                "--base-channels", "32"]
    else:
        args = ["--epochs", "10", "--chunk-epochs", "5",
                "--patch-size", "96x96", "--batch-size", "4",
                "--base-channels", "16"]
    run([sys.executable, "tools/run_pipeline.py"] + args)

    out = "/kaggle/working/f2v_artifacts"
    os.makedirs(out, exist_ok=True)
    for name in ("best.pt", "last.pt", "training_report.json"):
        src = os.path.join("artifacts", name)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(out, name))
    report = os.path.join("artifacts", "training_report.json")
    if os.path.exists(report):
        print(open(report).read(), flush=True)
    print("DONE. Artifacts copied to", out, flush=True)


if __name__ == "__main__":
    main()
