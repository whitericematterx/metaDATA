"""Train the restoration model on synthetic and/or real paired frames."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from .dataset import SyntheticFrameDataset, build_training_dataset
from .losses import RestorationLoss, compute_metrics
from .model import RestorationNet


def parse_size(value: str | None) -> tuple[int, int] | None:
    if value is None:
        return None
    try:
        width, height = value.lower().split("x", 1)
        return int(width), int(height)
    except Exception as exc:
        raise argparse.ArgumentTypeError("Size must look like 640x360") from exc


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def evaluate(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    with torch.no_grad():
        for batch in loader:
            distorted = batch["distorted"].to(device)
            clean = batch["clean"].to(device)
            prediction = model(distorted)
            metrics = compute_metrics(prediction, clean)
            batch_count = distorted.shape[0]
            count += batch_count
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value * batch_count
    if count == 0:
        return {
            "mae_255": 255.0,
            "byte_accuracy": 0.0,
            "pixel_accuracy": 0.0,
            "psnr": 0.0,
        }
    return {key: value / count for key, value in totals.items()}


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    *,
    epoch: int,
    metrics: dict[str, float],
    base_channels: int,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "base_channels": base_channels,
            "config": {
                "mode": args.mode,
                "profile": args.profile,
                "patch_size": args.patch_size,
                "frame_size": args.frame_size,
            },
        },
        path,
    )


def set_dataset_epoch(dataset, epoch: int) -> None:
    if isinstance(dataset, ConcatDataset):
        for child in dataset.datasets:
            if hasattr(child, "set_epoch"):
                child.set_epoch(epoch)
    elif hasattr(dataset, "set_epoch"):
        dataset.set_epoch(epoch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/best.pt")
    parser.add_argument("--last-output", default="artifacts/last.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--val-samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--mode", choices=["synthetic", "paired", "mixed"], default="synthetic"
    )
    parser.add_argument(
        "--profile", choices=["off", "mild", "medium", "strong"], default="medium"
    )
    parser.add_argument("--frame-size", type=parse_size, default=None)
    parser.add_argument("--patch-size", type=parse_size, default=None)
    parser.add_argument("--clean-dir", default=None)
    parser.add_argument("--distorted-dir", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = choose_device(args.device)
    train_dataset = build_training_dataset(args)
    val_dataset = SyntheticFrameDataset(
        length=args.val_samples,
        frame_size=args.frame_size,
        patch_size=args.patch_size,
        profile=args.profile,
        seed=args.seed + 999_001,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    base_channels = args.base_channels
    model_state = None
    if args.resume:
        resume_data = torch.load(
            args.resume, map_location=device, weights_only=True
        )
        base_channels = int(resume_data.get("base_channels", base_channels))
        model_state = resume_data["model_state"]
    model = RestorationNet(base_channels).to(device)
    if model_state is not None:
        model.load_state_dict(model_state)
        print(f"Resumed weights from {args.resume}")

    criterion = RestorationLoss().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )

    best_byte_accuracy = -1.0
    print(
        f"device={device} samples={len(train_dataset)} "
        f"steps/epoch={len(train_loader)}"
    )

    for epoch in range(args.epochs):
        set_dataset_epoch(train_dataset, epoch)

        model.train()
        running_loss = 0.0
        steps = 0
        for step, batch in enumerate(train_loader):
            if args.max_steps is not None and step >= args.max_steps:
                break
            distorted = batch["distorted"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    prediction = model(distorted)
                    loss = criterion(prediction, clean)
            else:
                prediction = model(distorted)
                loss = criterion(prediction, clean)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()
            steps += 1

        scheduler.step()
        metrics = evaluate(model, val_loader, device)
        mean_loss = running_loss / max(1, steps)

        print(
            f"epoch {epoch + 1}/{args.epochs} loss={mean_loss:.5f} "
            f"byte_acc={metrics['byte_accuracy']:.2%} "
            f"pixel_acc={metrics['pixel_accuracy']:.2%} "
            f"mae={metrics['mae_255']:.2f} psnr={metrics['psnr']:.2f}dB"
        )

        save_checkpoint(
            Path(args.last_output),
            model,
            epoch=epoch + 1,
            metrics=metrics,
            base_channels=base_channels,
            args=args,
        )
        if metrics["byte_accuracy"] > best_byte_accuracy:
            best_byte_accuracy = metrics["byte_accuracy"]
            save_checkpoint(
                Path(args.output),
                model,
                epoch=epoch + 1,
                metrics=metrics,
                base_channels=base_channels,
                args=args,
            )
            print(f"  saved best checkpoint to {args.output}")

    print(f"Best validation byte accuracy: {best_byte_accuracy:.2%}")


if __name__ == "__main__":
    main()
