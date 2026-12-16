"""Losses and byte-recovery metrics for restored RGB frames."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RestorationLoss(nn.Module):
    """L1 + MSE + Sobel edge loss."""

    def __init__(
        self,
        l1_weight: float = 1.0,
        mse_weight: float = 0.25,
        edge_weight: float = 0.50,
    ):
        super().__init__()
        self.l1_weight = float(l1_weight)
        self.mse_weight = float(mse_weight)
        self.edge_weight = float(edge_weight)

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).div_(8.0)
        sobel_y = sobel_x.t().contiguous()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def _edge_loss(
        self, prediction: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        pred_gray = prediction.mean(dim=1, keepdim=True)
        target_gray = target.mean(dim=1, keepdim=True)
        pred_x = F.conv2d(pred_gray, self.sobel_x, padding=1)
        pred_y = F.conv2d(pred_gray, self.sobel_y, padding=1)
        target_x = F.conv2d(target_gray, self.sobel_x, padding=1)
        target_y = F.conv2d(target_gray, self.sobel_y, padding=1)
        return F.l1_loss(pred_x, target_x) + F.l1_loss(pred_y, target_y)

    def forward(
        self, prediction: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        return (
            self.l1_weight * F.l1_loss(prediction, target)
            + self.mse_weight * F.mse_loss(prediction, target)
            + self.edge_weight * self._edge_loss(prediction, target)
        )


def rounded_bytes(values: torch.Tensor) -> torch.Tensor:
    """Convert float images in [0, 1] to bytes in [0, 255]."""

    return torch.round(torch.clamp(values, 0.0, 1.0) * 255.0)


@torch.no_grad()
def compute_metrics(
    prediction: torch.Tensor, target: torch.Tensor
) -> dict[str, float]:
    """MAE on the 0-255 scale, byte/pixel exact rates and PSNR."""

    pred_bytes = rounded_bytes(prediction)
    target_bytes = rounded_bytes(target)

    equal_channel = pred_bytes == target_bytes
    byte_accuracy = equal_channel.float().mean().item()
    pixel_accuracy = equal_channel.all(dim=1).float().mean().item()
    mae_255 = (pred_bytes - target_bytes).abs().mean().item()

    mse = F.mse_loss(
        torch.clamp(prediction, 0.0, 1.0), torch.clamp(target, 0.0, 1.0)
    ).item()
    psnr = 80.0 if mse <= 0 else min(80.0, -10.0 * torch.log10(torch.tensor(mse)).item())

    return {
        "mae_255": float(mae_255),
        "byte_accuracy": float(byte_accuracy),
        "pixel_accuracy": float(pixel_accuracy),
        "psnr": float(psnr),
    }
