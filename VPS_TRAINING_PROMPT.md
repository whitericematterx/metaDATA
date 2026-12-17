# VPS training prompt — file2video neural restoration

Copy everything below the line into your agent on the VPS.

---

You are an autonomous agent on a Linux VPS. Your job: train and honestly
evaluate the neural restoration network in this repo. Work unattended;
report numbers, not optimism.

## Repo and goal

- Repo: https://github.com/whitericematterx/metaDATA.git (clone it; latest
  commit should be f75155a or newer).
- file2video packs any file's bytes directly into video pixels (3 bytes per
  pixel as RGB, row by row), preceded once by an `F2V1` header: magic,
  u16 big-endian name length (max 255), UTF-8 filename, u64 big-endian file
  size, u32 big-endian CRC32. Only the final frame is zero-padded; there is
  no ECC. `backend/codec.py` is the authoritative encoder/decoder — read it.
- FFV1 (.mkv) storage is lossless, so the baseline decoder works perfectly.
  The problem: after a *lossy* platform round trip (H.264, 4:2:0, scaling),
  pixels are damaged and the header/payload no longer decode.
- `neural_codec/` is a PyTorch U-Net (variable input size, pads to a
  multiple of 8) that maps a damaged RGB frame -> restored RGB frame. Bytes
  are recovered by rounding output x 255. Primary metric `byte_accuracy`
  (share of R/G/B bytes exactly right), MAE/PSNR secondary.
- A previous 20-epoch CPU run on the maintainer's Windows laptop trained on
  126 real pairs (see tools/make_pairs.py: backend-encoded FFV1, then ffmpeg
  H.264 round trips at CRF 22 / platform-like 426p->640 CRF28 / strong CRF32).
  Training loss fell 0.305 -> 0.227, but on a held-out platform-style video
  the model was WORSE than doing nothing (byte_acc 0.42% vs 3.31% baseline,
  MAE 58.4 vs 57.0; full decode failed at the header for both). Random
  payload bytes are largely destroyed by lossy compression, so exact
  recovery may be impossible without encoder changes. Do NOT claim success
  unless the model beats baseline and CRC passes on the holdout.

## Step 0 — detect this machine first

Run and record: `uname -a; nproc; free -h; df -h .; python3 --version;
nvidia-smi || echo NO_GPU; which ffmpeg ffprobe || echo NO_FFMPEG`.
Choose settings from the table in Step 3 based on what you find.

## Step 1 — set up

```bash
git clone https://github.com/whitericematterx/metaDATA.git && cd metaDATA
python3 -m venv .venv && . .venv/bin/activate
sudo apt-get update -qq && sudo apt-get install -y ffmpeg   # if missing
pip install -r requirements.txt opencv-python-headless
# GPU present:  pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1
# CPU only:     pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python smoke_test.py   # all stages must PASS before training
```

Note: `requirements-neural.txt` pins torch==2.5.1 for a Windows DLL issue;
on Linux just install the wheel matching your hardware as above.

## Step 2 — generate training pairs (real encoder + simulated lossy uploads)

```bash
python tools/make_pairs.py
# Bigger run if disk/GPU allow: --random-files 8 --text-files 4 --payload-bytes 8400000
```

This writes `real_pairs/clean/*.png` + `real_pairs/distorted/*.png` (same
stems), plus a held-out degraded video + manifest under
`$TEMP/f2v_train_work/` (on Linux, /tmp). Sanity-check counts and view one
pair's dimensions.

## Step 3 — train (resumable; checkpoints in artifacts/)

Use the one-command pipeline (generates data if needed, trains in chunks,
resumes from artifacts/last.pt, then evaluates):

```bash
# GPU >= 16 GB:   python tools/run_pipeline.py --epochs 30 --patch-size 256x256 --batch-size 16 --base-channels 32
# Small GPU / strong CPU: --epochs 20-40 --patch-size 128x128 --batch-size 8 --base-channels 16
# Weak CPU:       --epochs 10 --patch-size 96x96 --batch-size 4 --base-channels 16
```

Run long jobs in the background (nohup/screen/tmux), log to a file, and
check progress periodically. Watch the loss/MAE trend: if it diverges or
plateaus at chance level with no MAE improvement, stop early and report
that instead of burning the whole budget. Optionally, if paired training
generalizes poorly, try one `--mode mixed` run (synthetic + paired) and
compare — but report both honestly.

## Step 4 — evaluate on the holdout (never trained on)

```bash
python tools/evaluate.py --checkpoint artifacts/last.pt
```

This prints baseline-vs-model frame metrics and attempts a full decode of
the held-out degraded video with and without the model. The key questions:
(1) Does the model beat baseline byte_acc/MAE? (2) Does CRC32 pass?
"No" to both is a valid, useful result — report it as-is.

## Step 5 — deliverables

- `artifacts/best.pt`, `artifacts/last.pt`, `artifacts/training_report.json`
  (checkpoints/data are gitignored: do NOT commit them. If git push
  credentials exist, you may push code/report changes only, never .pt/PNGs.)
- A final report containing: hardware found; exact commands run; dataset
  size (pairs, variants); per-epoch loss/MAE summary; final baseline-vs-model
  metrics; full-decode CRC result; artifact paths and sizes; wall-clock time;
  and your recommendation (train longer / different data / encoder changes
  such as ECC or fewer bits per pixel).
- If blocked (no ffmpeg, torch import fails, disk full): stop, paste the
  exact error, and state what you tried. Do not fake metrics.

## Constraints

No paid services or API keys. Do not delete the repo or other users' files.
Keep total runtime reasonable; checkpoint as you go so an interrupted run
can resume with the same command.
