"""Synthetic degradation approximating social-video upload/download damage.

file2video stores arbitrary bytes directly in RGB pixels, so training
frames intentionally look like random colour noise. These distortions
focus on what a platform or codec may do to such frames: resizing,
chroma subsampling, JPEG/block artefacts, blur, photometric shifts,
noise, quantisation and temporal blending.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DistortionConfig:
    resize_prob: float = 0.55
    yuv420_prob: float = 0.80
    jpeg_prob: float = 0.60
    block_prob: float = 0.35
    blur_prob: float = 0.25
    photometric_prob: float = 0.75
    noise_prob: float = 0.40
    temporal_prob: float = 0.20
    jpeg_quality_min: int = 35
    jpeg_quality_max: int = 90


PROFILES: dict[str, DistortionConfig] = {
    "off": DistortionConfig(
        resize_prob=0.0,
        yuv420_prob=0.0,
        jpeg_prob=0.0,
        block_prob=0.0,
        blur_prob=0.0,
        photometric_prob=0.0,
        noise_prob=0.0,
        temporal_prob=0.0,
    ),
    "mild": DistortionConfig(
        resize_prob=0.35,
        yuv420_prob=0.55,
        jpeg_prob=0.35,
        block_prob=0.15,
        blur_prob=0.12,
        photometric_prob=0.45,
        noise_prob=0.20,
        temporal_prob=0.08,
        jpeg_quality_min=60,
        jpeg_quality_max=95,
    ),
    "medium": DistortionConfig(),
    "strong": DistortionConfig(
        resize_prob=0.80,
        yuv420_prob=0.95,
        jpeg_prob=0.85,
        block_prob=0.55,
        blur_prob=0.45,
        photometric_prob=0.90,
        noise_prob=0.65,
        temporal_prob=0.35,
        jpeg_quality_min=18,
        jpeg_quality_max=75,
    ),
}


def _resize_to(img: np.ndarray, width: int, height: int) -> np.ndarray:
    interpolation = (
        cv2.INTER_AREA
        if width < img.shape[1] or height < img.shape[0]
        else cv2.INTER_LINEAR
    )
    return cv2.resize(img, (width, height), interpolation=interpolation)


def yuv420_roundtrip_rgb(img: np.ndarray) -> np.ndarray:
    """Downsample chroma 2x2 and back, approximating 4:2:0 video."""

    height, width = img.shape[:2]
    ycrcb = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    small_w, small_h = max(1, width // 2), max(1, height // 2)
    cr = cv2.resize(cr, (small_w, small_h), interpolation=cv2.INTER_AREA)
    cb = cv2.resize(cb, (small_w, small_h), interpolation=cv2.INTER_AREA)
    cr = cv2.resize(cr, (width, height), interpolation=cv2.INTER_LINEAR)
    cb = cv2.resize(cb, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2RGB)


def jpeg_roundtrip_rgb(img: np.ndarray, quality: int) -> np.ndarray:
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(
        ".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    )
    if not ok:
        return img
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def resize_roundtrip_rgb(img: np.ndarray, scale: float) -> np.ndarray:
    height, width = img.shape[:2]
    new_w = max(16, int(round(width * scale)))
    new_h = max(16, int(round(height * scale)))
    return _resize_to(_resize_to(img, new_w, new_h), width, height)


def block_quantise_rgb(
    img: np.ndarray, block: int = 16, step: float = 12.0
) -> np.ndarray:
    """Approximate coarse macroblock averaging plus quantisation."""

    height, width = img.shape[:2]
    pad_w = (block - width % block) % block
    pad_h = (block - height % block) % block
    padded = cv2.copyMakeBorder(
        img, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE
    )
    small = cv2.resize(
        padded,
        (padded.shape[1] // block, padded.shape[0] // block),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    quantised = np.round(small / step) * step
    restored = cv2.resize(
        np.clip(quantised, 0, 255).astype(np.uint8),
        (padded.shape[1], padded.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    return restored[:height, :width]


def blur_rgb(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.65:
        kernel = int(rng.choice([3, 5, 7]))
        return cv2.GaussianBlur(img, (kernel, kernel), 0)

    length = int(rng.choice([5, 7, 9, 13]))
    kernel = np.zeros((length, length), dtype=np.float32)
    if rng.random() < 0.5:
        kernel[length // 2, :] = 1.0 / length
    else:
        kernel[:, length // 2] = 1.0 / length
    return cv2.filter2D(img, -1, kernel)


def photometric_rgb(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    result = img.astype(np.float32)
    result *= rng.uniform(0.86, 1.14, size=3).astype(np.float32)
    result = result * rng.uniform(0.78, 1.22) + rng.uniform(-22, 22)
    gamma = rng.uniform(0.82, 1.22)
    result = 255.0 * np.power(np.clip(result, 0, 255) / 255.0, gamma)
    return np.clip(result, 0, 255).astype(np.uint8)


class Distorter:
    """Randomly distort an RGB frame while preserving its dimensions."""

    def __init__(self, profile: str = "medium"):
        if profile not in PROFILES:
            raise ValueError(
                f"Unknown profile {profile!r}; choices: {sorted(PROFILES)}"
            )
        self.profile = profile
        self.config = PROFILES[profile]

    def __call__(
        self,
        clean: np.ndarray,
        *,
        previous: np.ndarray | None = None,
        next_frame: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        cfg = self.config
        result = np.asarray(clean).copy()
        if result.ndim != 3 or result.shape[2] != 3:
            raise ValueError("Expected an HxWx3 RGB array")

        if rng.random() < cfg.resize_prob:
            scale = float(rng.choice([0.5, 0.66, 0.75, 0.9, 1.5, 2.0]))
            result = resize_roundtrip_rgb(result, scale)

        if rng.random() < cfg.blur_prob:
            result = blur_rgb(result, rng)

        if rng.random() < cfg.yuv420_prob:
            result = yuv420_roundtrip_rgb(result)

        if rng.random() < cfg.block_prob:
            result = block_quantise_rgb(
                result,
                block=int(rng.choice([8, 16])),
                step=float(rng.uniform(8, 24)),
            )

        if rng.random() < cfg.jpeg_prob:
            quality = int(
                rng.integers(cfg.jpeg_quality_min, cfg.jpeg_quality_max + 1)
            )
            result = jpeg_roundtrip_rgb(result, quality)

        if rng.random() < cfg.photometric_prob:
            result = photometric_rgb(result, rng)

        if rng.random() < cfg.noise_prob:
            noise = rng.normal(0, rng.uniform(1, 7), result.shape)
            result = np.clip(
                result.astype(np.float32) + noise, 0, 255
            ).astype(np.uint8)

        if (
            previous is not None
            and next_frame is not None
            and previous.shape == result.shape
            and next_frame.shape == result.shape
            and rng.random() < cfg.temporal_prob
        ):
            a = float(rng.uniform(0.0, 0.20))
            b = float(rng.uniform(0.0, 0.20))
            blended = (
                (1.0 - a - b) * result.astype(np.float32)
                + a * previous.astype(np.float32)
                + b * next_frame.astype(np.float32)
            )
            result = np.clip(blended, 0, 255).astype(np.uint8)

        return result
