"""Dataset helpers for synthetic training and downloaded real pairs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

from .degradation import Distorter
from .spec import PRESET_SIZES


def _to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """Convert HxWx3 uint8 RGB to a float CHW tensor in [0, 1]."""

    array = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return torch.from_numpy(array).float().div_(255.0)


def random_rgb_frame(
    rng: np.random.Generator,
    width: int,
    height: int,
    *,
    structured_probability: float = 0.15,
) -> np.ndarray:
    """Generate an encoder-like frame of arbitrary payload bytes."""

    if rng.random() >= structured_probability:
        return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)

    # Mix a repeated pattern with random data so the model does not only
    # ever see uniform noise during development.
    pattern = (
        b"F2V1HELLO_WORLD\x00\x01\x02\x03\xff\xfe"
        b"0123456789abcdefghijklmnopqrstuvwxyz"
    )
    data = bytearray(
        rng.integers(0, 256, size=width * height * 3, dtype=np.uint8).tobytes()
    )
    start = int(rng.integers(0, max(1, len(data) // 2)))
    repeats = (pattern * ((len(data) - start) // len(pattern) + 1))[
        : len(data) - start
    ]
    data[start : start + len(repeats)] = repeats
    return np.frombuffer(bytes(data), dtype=np.uint8).reshape(
        height, width, 3
    )


class SyntheticFrameDataset(Dataset):
    """On-the-fly clean/distorted pairs using the file2video distribution."""

    def __init__(
        self,
        length: int = 256,
        *,
        frame_size: tuple[int, int] | None = None,
        patch_size: tuple[int, int] | None = None,
        profile: str = "medium",
        seed: int = 0,
        sizes: tuple[tuple[int, int], ...] = PRESET_SIZES,
    ):
        self.length = int(length)
        self.frame_size = frame_size
        self.patch_size = patch_size
        self.seed = int(seed)
        self.epoch = 0
        self.sizes = sizes
        self.distorter = Distorter(profile)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng([self.seed, self.epoch, int(index)])
        if self.patch_size is not None:
            width, height = self.patch_size
        elif self.frame_size is not None:
            width, height = self.frame_size
        else:
            width, height = self.sizes[int(rng.integers(0, len(self.sizes)))]

        clean = random_rgb_frame(rng, width, height)
        previous = random_rgb_frame(rng, width, height)
        next_frame = random_rgb_frame(rng, width, height)
        distorted = self.distorter(
            clean, previous=previous, next_frame=next_frame, rng=rng
        )
        return {
            "clean": _to_tensor(clean),
            "distorted": _to_tensor(distorted),
        }


class PairedImageDataset(Dataset):
    """Real downloaded frames paired with known clean source frames.

    Expected layout:

        root/
          clean/frame_000001.png
          distorted/frame_000001.png
    """

    EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

    def __init__(
        self,
        root: str | Path,
        *,
        patch_size: tuple[int, int] | None = None,
        seed: int = 0,
    ):
        self.root = Path(root)
        self.clean_dir = self.root / "clean"
        self.distorted_dir = self.root / "distorted"
        self.patch_size = patch_size
        self.seed = int(seed)
        self.epoch = 0

        if not self.clean_dir.is_dir() or not self.distorted_dir.is_dir():
            raise FileNotFoundError(
                f"Expected {self.clean_dir} and {self.distorted_dir}"
            )

        clean_files = {
            path.stem: path
            for path in self.clean_dir.iterdir()
            if path.is_file() and path.suffix.lower() in self.EXTENSIONS
        }
        distorted_files = {
            path.stem: path
            for path in self.distorted_dir.iterdir()
            if path.is_file() and path.suffix.lower() in self.EXTENSIONS
        }
        self.stems = sorted(clean_files.keys() & distorted_files.keys())
        if not self.stems:
            raise ValueError("No matching clean/distorted filename stems found")
        self.clean_files = clean_files
        self.distorted_files = distorted_files

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.stems)

    @staticmethod
    def _load_rgb(path: Path) -> np.ndarray:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"OpenCV could not read {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        stem = self.stems[index]
        clean = self._load_rgb(self.clean_files[stem])
        distorted = self._load_rgb(self.distorted_files[stem])

        if distorted.shape != clean.shape:
            distorted = cv2.resize(
                distorted,
                (clean.shape[1], clean.shape[0]),
                interpolation=cv2.INTER_AREA,
            )

        if self.patch_size is not None:
            patch_w, patch_h = self.patch_size
            height, width = clean.shape[:2]
            if patch_w <= width and patch_h <= height:
                rng = np.random.default_rng([self.seed, self.epoch, int(index)])
                x = int(rng.integers(0, width - patch_w + 1))
                y = int(rng.integers(0, height - patch_h + 1))
                clean = clean[y : y + patch_h, x : x + patch_w]
                distorted = distorted[y : y + patch_h, x : x + patch_w]

        return {
            "clean": _to_tensor(clean),
            "distorted": _to_tensor(distorted),
        }


def build_training_dataset(args) -> Dataset:
    """Build the training dataset from CLI arguments."""

    datasets: list[Dataset] = []

    if args.mode in {"synthetic", "mixed"}:
        datasets.append(
            SyntheticFrameDataset(
                length=args.samples,
                frame_size=args.frame_size,
                patch_size=args.patch_size,
                profile=args.profile,
                seed=args.seed,
            )
        )

    if args.mode in {"paired", "mixed"}:
        if not args.clean_dir or not args.distorted_dir:
            raise ValueError(
                "--clean-dir and --distorted-dir are required for paired training"
            )
        clean_path = Path(args.clean_dir)
        distorted_path = Path(args.distorted_dir)
        if (
            clean_path.name != "clean"
            or distorted_path.name != "distorted"
            or clean_path.parent != distorted_path.parent
        ):
            raise ValueError(
                "Paired directories must share a parent containing clean/ and distorted/"
            )
        datasets.append(
            PairedImageDataset(
                clean_path.parent,
                patch_size=args.patch_size,
                seed=args.seed,
            )
        )

    if not datasets:
        raise ValueError("No training dataset selected")
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
