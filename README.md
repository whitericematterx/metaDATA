# metaDATA

> Storage cost too high so why not make storage free?

Decoder-side neural restoration framework for the existing `file2video`
format — files stored as raw RGB pixels across video frames, uploaded to a
social platform and downloaded again.

## Format assumptions

- Every pixel carries three payload bytes in R, G and B.
- Frames are variable-size 16:9 images.
- No palette, cells, corner markers or per-frame indexes.
- The `F2V1` header appears only at the start of the stream:
  `magic (4s)`, `name_len (u16 LE)`, `filename`, `payload_len (u64 LE)`,
  `crc32 (u32 LE)`.
- Only the final frame is zero-padded; there is no internal ECC.

> [!WARNING]
> Instagram compression is lossy, and arbitrary per-pixel RGB bytes are
> mostly high-frequency information. Exact recovery after a real round trip
> is not guaranteed and may be impossible without changing the encoder to
> use larger blocks, a reduced palette and error correction. Run the
> identity baseline before expecting the model to restore destroyed data.

## Install

```powershell
python -m pip install -r requirements.txt
```

CPU-only PyTorch, Windows 10:

```powershell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

> **Troubleshooting.** If `import torch` fails with `WinError 126`
> (`torch_python.dll`, `shm.dll` or another DLL "or one of its
> dependencies"), the PyTorch build is not loadable on this Windows 10
> machine. Torch 2.14 / 2.15 failed in a clean short-path venv;
> torch 2.5.1+cpu works. The format and decoder stages do not need PyTorch.

## Smoke test

```powershell
python smoke_test.py
```

The test runs in three stages:

1. **Format + decoder round trip** — needs only NumPy and OpenCV. It builds
   an `F2V1` stream, turns it into RGB frames, decodes them again and checks
   that the payload and CRC32 match exactly.
2. **Video round trip** — writes the frames to a lossless FFV1 AVI, decodes
   it through `decode_video` and verifies the payload byte-for-byte.
3. **Torch stack** — dataset, model, loss, metrics and checkpoint save. If
   PyTorch cannot be imported, this stage is skipped with a warning instead
   of failing the whole test.

The decoder itself does not require PyTorch. Only `--checkpoint` does.

## Synthetic training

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

## Decode without a model (baseline)

```powershell
python -m neural_codec.inference downloaded.mp4 recovered.bin
```

## Decode with a trained checkpoint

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

## Fine-tune on real Instagram pairs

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

## Modules

- `neural_codec/spec.py` — header, frame capacity, size candidates.
- `neural_codec/degradation.py` — resize, YUV 4:2:0, JPEG, blocks, blur,
  photometric, noise, temporal blending.
- `neural_codec/dataset.py` — synthetic frames and real paired frames.
- `neural_codec/model.py` — variable-size fully convolutional U-Net.
- `neural_codec/losses.py` — restoration loss and byte-recovery metrics.
- `neural_codec/train.py` — synthetic, paired and mixed training.
- `neural_codec/inference.py` — extraction, size search, restoration,
  payload recovery.
