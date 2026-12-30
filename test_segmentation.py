import torch
from segmentation import SmallUNet, metrics


def test_empty_prediction_on_sparse_foreground() -> None:
    target = torch.zeros(128, 128, dtype=torch.bool)
    target[10:20, 10:20] = True
    empty = torch.zeros_like(target)
    accuracy, dice = metrics(target, empty)
    assert accuracy > 0.99 and dice == 0
    assert metrics(empty, empty) == (1, 1)
    assert metrics(target, target) == (1, 1)
    assert metrics(target, empty, smooth=1)[1] == 1 / 101


def test_unet_returns_two_logits_per_pixel() -> None:
    image = torch.ones(1, 1, 128, 128)
    assert SmallUNet()(image).shape == (1, 2, 128, 128)
