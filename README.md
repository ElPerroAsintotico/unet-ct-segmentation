# Lung CT segmentation with U-Net

An empty prediction gets **99.39% pixel accuracy** on the example below. It misses every foreground pixel. That’s why I look at overlap when the region of interest occupies a small part of a scan.

![Synthetic 128 by 128 masks: reference, empty prediction and a prediction shifted two pixels.](masks.png)

## Run the example

```sh
# Python 3.12, in a fresh virtual environment
python -m pip install -r requirements.txt
python segmentation.py
```

[segmentation.py](segmentation.py) has two parts. A one-level PyTorch U-Net joins the high-resolution encoder features with the upsampled context and returns two logits per pixel. The metric example uses hand-built masks so that both answers can be checked exactly.

| Prediction on the synthetic slice | Pixel accuracy | Foreground Dice |
| --- | ---: | ---: |
| All background | 99.39% | 0.000 |
| Shifted two pixels | 99.76% | 0.800 |

Both squares contain 100 pixels. Moving one by two pixels leaves 80 in common. Dice is twice the intersection divided by the combined size, so the second score is 160/200. Two empty masks score 1 by convention.

## Original experiment

In the coursework we trained a TensorFlow/Keras U-Net variant on 3,168 CT slices and validated on 352. The notebook reported a pooled Dice of 0.8304 with smoothing of 1. The split was by slice. Neighbouring slices from the same person could therefore appear on both sides. I’d repeat the evaluation with patients held out.

### From a volume to a binary mask

We normalised intensities within each CT volume and paired each slice with the corresponding infection mask. Both went to 128 × 128. Area interpolation made sense for intensities. We used nearest-neighbour interpolation for the masks so the resized labels stayed binary.

The Keras encoder used separable convolutions, max pooling and residual additions. The decoder used transposed convolutions and upsampling. We trained with RMSprop and sparse categorical cross-entropy in batches of eight. At evaluation, the larger of the two per-pixel scores selected the predicted class.

### Why a pooled score can hide a missed slice

The notebook flattened the predictions and references across the validation set before computing `(2 × intersection + 1) / (predicted area + reference area + 1)`. Imagine two slices with 100 and 10 foreground pixels. Segment the first perfectly and miss the second entirely. Pooled Dice would still be `201/211 ≈ 0.953`. That is why I would also inspect per-patient results and the frequency of empty predictions on positive slices.

### What the Python example checks

The public PyTorch example uses concatenation for a single skip connection. The encoder produces eight channels at full resolution; the upsampled branch supplies eight more. The decoder must accept all sixteen and produce two scores per pixel. [The tests](test_segmentation.py) check that shape and the empty-mask conventions.

The compact model here starts with random weights. It checks the skip connection and tensor dimensions. The training images, clinical masks and trained weights stay out of this repository.
