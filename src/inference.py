"""Shared full-resolution sliding-window inference for demo and external tests."""
import numpy as np
import torch

from dataset import IMAGENET_MEAN, IMAGENET_STD

SIZE, STRIDE, BATCH = 512, 384, 4
MEAN, STD = np.array(IMAGENET_MEAN), np.array(IMAGENET_STD)
_ramp = np.minimum(1.0, np.minimum(np.arange(SIZE) + 1, SIZE - np.arange(SIZE)) / 64.0)
WEIGHT = torch.from_numpy(np.outer(_ramp, _ramp)).float()


def starts(n):
    if n < SIZE:
        raise ValueError("Pad image before computing window positions")
    positions = list(range(0, n - SIZE + 1, STRIDE))
    if positions[-1] != n - SIZE:
        positions.append(n - SIZE)
    return positions


@torch.no_grad()
def segment(model, img):
    if img.ndim != 3 or img.shape[2] != 3 or min(img.shape[:2]) < 1:
        raise ValueError("Expected a nonempty H x W x 3 RGB image")
    original_h, original_w = img.shape[:2]
    ph, pw = max(0, SIZE - original_h), max(0, SIZE - original_w)
    img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge")
    h, w = img.shape[:2]
    x = torch.from_numpy(((img / 255.0 - MEAN) / STD).transpose(2, 0, 1)).float()
    probs, norm = torch.zeros(3, h, w), torch.zeros(h, w)
    wins = [(t, l) for t in starts(h) for l in starts(w)]
    for i in range(0, len(wins), BATCH):
        chunk = wins[i:i + BATCH]
        p = model(torch.stack([x[:, t:t + SIZE, l:l + SIZE] for t, l in chunk])).softmax(1)
        for (t, l), pi in zip(chunk, p):
            probs[:, t:t + SIZE, l:l + SIZE] += pi * WEIGHT
            norm[t:t + SIZE, l:l + SIZE] += WEIGHT
    pred = (probs / norm).argmax(0).numpy().astype("uint8")
    return pred[:original_h, :original_w], len(wins)
