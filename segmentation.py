"""A small U-Net and a foreground metric on a synthetic 128 × 128 slice."""

import torch
from torch import Tensor, nn


def block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.ReLU(),
    )


class SmallUNet(nn.Module):
    """One encoder level is enough to expose the skip connection."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = block(1, 8)
        self.bridge = nn.Sequential(nn.MaxPool2d(2), block(8, 16))
        self.up = nn.ConvTranspose2d(16, 8, 2, stride=2)
        self.decoder = nn.Sequential(block(16, 8), nn.Conv2d(8, 2, 1))

    def forward(self, image: Tensor) -> Tensor:
        detail = self.encoder(image)
        context = self.up(self.bridge(detail))
        logits: Tensor = self.decoder(torch.cat((detail, context), dim=1))
        return logits


def metrics(
    target: Tensor, prediction: Tensor, *, smooth: float = 0
) -> tuple[float, float]:
    """Compute global pixel accuracy and binary foreground Dice."""
    if target.dtype != torch.bool or prediction.dtype != torch.bool:
        raise TypeError("Pass binary masks as boolean tensors")
    if target.shape != prediction.shape or not target.numel() or smooth < 0:
        raise ValueError("Expected equal, nonempty shapes and nonnegative smoothing")
    correct = (target == prediction).sum().item()
    overlap = (target & prediction).sum().item()
    size = target.sum().item() + prediction.sum().item()
    dice = (2 * overlap + smooth) / (size + smooth) if size else 1.0
    return correct / target.numel(), dice


if __name__ == "__main__":
    mask = torch.zeros(128, 128, dtype=torch.bool)
    mask[50:60, 55:65] = True
    print("Logit shape:", tuple(SmallUNet()(mask.float()[None, None]).shape))
    for name, result in [
        ("Empty", torch.zeros_like(mask)),
        ("Shifted", mask.roll(2, 1)),
    ]:
        acc, dice = metrics(mask, result)
        print(f"{name:7}   accuracy {acc:.2%}   Dice {dice:.3f}")
