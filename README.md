# metaDATA

> Storage cost too high so why not make storage free?

`file2video` turns any file into a lossless video and back: drop a file in,
get a video out; upload that video to a platform, download it again, drop it
back in, get the original file back (same name, same bytes).

On top of it, `neural_codec` is a decoder-side neural restoration framework
for streams that went through a **lossy** platform (resizing, YUV 4:2:0,
JPEG/H.264 compression, re-encoding). See [Neural restoration
framework](#neural-restoration-framework).

## Run the web app

**Windows:** double-click `start.bat`. It checks for Python and ffmpeg
(installing them with winget if missing), sets up a private virtual
environment, installs the packages, starts the server and opens your browser.
If it had to install Python or ffmpeg, it will ask you to close the window
and run it once more so Windows picks up the new PATH.

**Manual / macOS / Linux:**

You need Python 3.9+ and **ffmpeg** (with `ffprobe`) on your PATH.

```bash
pip install -r requirements.txt
python backend/app.py
```

Open http://127.0.0.1:5000. The page loads React from the unpkg CDN, so the
browser needs internet access.

Optional environment variables: `PORT` (5000), `HOST` (127.0.0.1),
`F2V_MAX_MB` (upload limit, 2048), `F2V_JOB_TTL` (seconds results are kept,
1800).

## How the encoding works

Everything in the video is raw bytes packed **3 per pixel** as R, G, B, left
to right, top to bottom, frame after frame:

| Part     | Size     | Content                                   |
|----------|----------|-------------------------------------------|
| magic    | 4 bytes  | `F2V1`                                    |
| name_len | 2 bytes  | big-endian                                |
| name     | variable | original file name (UTF-8, max 255 bytes) |
| size     | 8 bytes  | original file size, big-endian            |
| crc32    | 4 bytes  | CRC32 of the original file, big-endian    |
| data     | `size`   | the file's bytes                          |
| padding  | rest     | zeros, to fill the last frame             |

So `Hello ` = `48 65 6C 6C 6F 20` becomes pixel (72,101,108) then pixel
(108,111,32). The header appears only once, at the start of the stream. Frame
size comes from the video itself, so the decoder needs no settings. Only the
final frame is zero-padded; there is no internal ECC.

Frames are piped to ffmpeg and stored with **FFV1 (lossless) in a `.mkv`**.
The decoder reads the pixels back, strips the header and padding, and checks
the CRC32 before handing you the file.

## Limits worth knowing

- **Lossless only.** Play the `.mkv` with VLC or mpv; browsers can't. If a
  video is re-compressed (uploaded to YouTube, sent through a chat app that
  transcodes, converted to MP4 with H.264) the pixels change and decoding
  fails the checksum check. A robust mode that survives lossy compression is
  possible (bigger blocks, fewer bits per pixel, error correction) but is not
  built.
- **The video is not smaller than the file.** Random or already-compressed
  data (zip, jpg, mp4) doesn't compress, so expect the video to be slightly
  larger than the input.
- **Small files are very short videos.** A text file fits in one frame, which
  at 60 fps lasts 1/60 of a second. That's expected: each frame holds
  691,200 bytes at 640×360.
- Results live in a temp folder and are deleted after 30 minutes or when you
  click "Convert another". There's no database and nothing else is stored.
- The Flask server here is the development server. For anything public, put
  it behind gunicorn or similar and add authentication.

## Neural restoration framework

`neural_codec/` is a PyTorch U-Net restoration pipeline for `file2video`
streams that were damaged by a lossy social-video round trip.

> [!WARNING]
> Instagram compression is lossy, and arbitrary per-pixel RGB bytes are
> mostly high-frequency information. Exact recovery after a real round trip
> is not guaranteed and may be impossible without changing the encoder to
> use larger blocks, a reduced palette and error correction. Run the
> identity baseline before expecting the model to restore destroyed data.

### Install (CPU PyTorch on Windows 10)

```powershell
python -m pip install -r requirements-neural.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

> **Troubleshooting.** If `import torch` fails with `WinError 126`
> (`torch_python.dll`, `shm.dll` or another DLL "or one of its
> dependencies"), the PyTorch build is not loadable on this Windows 10
> machine. Torch 2.14 / 2.15 failed in a clean short-path venv;
> torch 2.5.1+cpu works. The format and decoder stages do not need PyTorch.

### Smoke tests

```powershell
python smoke_test.py
```

Runs in four stages:

1. **Format + decoder round trip** — needs only NumPy and OpenCV. Builds an
   `F2V1` stream, turns it into RGB frames, decodes them again and checks
   that payload and CRC32 match exactly.
2. **Video round trip** — writes the frames to a lossless FFV1 AVI, decodes
   it through `decode_video` and verifies the payload byte-for-byte.
3. **Backend compatibility** — asserts `neural_codec.spec` headers equal
   `backend/codec.py` headers byte-for-byte (including long filenames).
4. **Torch stack** — dataset, model, loss, metrics and checkpoint save. If
   PyTorch cannot be imported, this stage is skipped with a warning.

The decoder itself does not require PyTorch. Only `--checkpoint` does.

### Synthetic training

```powershell
python -m neural_codec.train `
  --epochs 5 `
  --samples 512 `
  --patch-size 256x256 `
  --batch-size 8 `
  --profile medium `
  --output artifacts/best.pt
```

Profiles: `off` (identity), `mild`, `medium` (default), `strong`.

Reported metrics:

- `byte_accuracy` — percentage of individual R/G/B bytes exactly recovered.
- `pixel_accuracy` — percentage of pixels with all three bytes exact.
- `mae_255` — mean absolute byte error.
- `psnr` — secondary image metric.

### Decode without a model (baseline)

```powershell
python -m neural_codec.inference downloaded.mp4 recovered.bin
```

### Decode with a trained checkpoint

```powershell
python -m neural_codec.inference downloaded.mp4 recovered.bin `
  --checkpoint artifacts/best.pt
```

Skip the size search when the source dimensions are known:

```powershell
python -m neural_codec.inference downloaded.mp4 recovered.bin `
  --checkpoint artifacts/best.pt `
  --frame-size 640x360
```

The decoder extracts frames, drops consecutive duplicates, resizes each
frame to a candidate source size, optionally restores it, parses the `F2V1`
header, extracts the payload and verifies CRC32. It writes the payload even
when CRC fails, but exits with code 2.

### Fine-tune on real Instagram pairs

```text
real_pairs/
  clean/frame_000001.png
  distorted/frame_000001.png
```

```powershell
python -m neural_codec.train `
  --mode mixed `
  --samples 512 `
  --patch-size 256x256 `
  --clean-dir real_pairs/clean `
  --distorted-dir real_pairs/distorted `
  --resume artifacts/best.pt `
  --learning-rate 0.0001 `
  --epochs 10
```

Pair frames by identical filename stems. Validate on a separate upload
session; frames from the same video are too similar to estimate real-world
performance.

## Automated training (local or free cloud)

One command generates real training pairs with the actual encoder, trains the
restoration network, and evaluates it on a held-out degraded video:

```powershell
python tools/run_pipeline.py --epochs 20
```

Training is resumable: re-running continues from `artifacts/last.pt`.
Individual steps are also runnable on their own:

```powershell
python tools/make_pairs.py
python -m neural_codec.train --mode paired --clean-dir real_pairs/clean --distorted-dir real_pairs/distorted --patch-size 128x128 --batch-size 8 --base-channels 16 --output artifacts/best.pt
python tools/evaluate.py --checkpoint artifacts/last.pt
```

**Free cloud options (no credit card):**

- **Google Colab (free GPU):** open `notebooks/train_on_colab.ipynb` in
  Colab and Run all. It clones this repo, installs ffmpeg, trains on a T4
  GPU, and lets you download the checkpoint zip. Colab sessions are
  temporary - download the zip (or save to Drive) before the session ends.
- **Kaggle Notebooks (free GPU):** same idea - create a notebook, attach
  this repo's `tools/` + `neural_codec/` + `backend/codec.py`, enable a GPU
  accelerator, and run `tools/run_pipeline.py`. Save a notebook version to
  keep the output checkpoint.
- **GitHub Actions (free CPU, public repos):** repo > Actions >
  "Train neural codec (free CPU)" > Run workflow. Downloads come back as a
  workflow artifact (`neural-codec-checkpoint`). CPU-only and slower than a
  GPU, but fully hands-off once started.

Note on terminology: training here is supervised (damaged frame -> true
bytes, scored by byte error), not reinforcement learning, because ground
truth pairs are available. Exact byte recovery after a real lossy platform
round trip is not guaranteed - random payload bytes are mostly destroyed by
H.264-style compression. The evaluation report quantifies how close the
model gets.

## Layout

```text
start.bat                      Windows launcher for the web app
backend/codec.py               file <-> frames <-> ffmpeg (the actual converter)
backend/app.py                 Flask API: upload, progress polling, download, preview
frontend/index.html            React UI (no build step)

smoke_test.py                  tests for format, video round trip, backend, torch
requirements.txt               web app dependencies
requirements-neural.txt        web app + neural framework dependencies
neural_codec/spec.py           header, frame capacity, size candidates
neural_codec/degradation.py    resize, YUV 4:2:0, JPEG, blocks, blur,
                               photometric, noise, temporal blending
neural_codec/dataset.py        synthetic frames and real paired frames
neural_codec/model.py          variable-size fully convolutional U-Net
neural_codec/losses.py         restoration loss and byte-recovery metrics
neural_codec/train.py          synthetic, paired and mixed training
neural_codec/inference.py      extraction, size search, restoration,
                               payload recovery
```
