"""Metrics from confusion matrices and paired tile bootstrap.

The unit resampled is a tile, never a pixel. Every seed and both models use the
same sampled tile indices. Seed variability is reported separately, not as a
confidence interval derived from independent pixels or seeds.
"""
import numpy as np

CLASSES = ("land", "road", "building")


def cm_of(pred, gt):
    if pred.shape != gt.shape:
        raise ValueError("Prediction and ground-truth shapes differ")
    valid = gt != 255
    if not np.isin(gt[valid], (0, 1, 2)).all() or not np.isin(pred, (0, 1, 2)).all():
        raise ValueError("Expected classes 0/1/2 and ground-truth ignore=255")
    return np.bincount(gt[valid].astype(np.int64) * 3 + pred[valid], minlength=9).reshape(3, 3)


def metrics(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    actual, predicted = cm.sum(axis=-1), cm.sum(axis=-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (actual + predicted - tp)
        dice = 2 * tp / (actual + predicted)
        precision, recall = tp / predicted, tp / actual
        accuracy = tp.sum(axis=-1) / cm.sum(axis=(-2, -1))
    out = {"mIoU": np.nanmean(iou, axis=-1), "mean_Dice": np.nanmean(dice, axis=-1),
           "pixel_acc": accuracy}
    for i, name in enumerate(CLASSES):
        for prefix, values in (("IoU", iou), ("Dice", dice), ("Precision", precision), ("Recall", recall)):
            out[f"{prefix}_{name}"] = values[..., i]
    return out


def summarize(cm):
    m = metrics(cm)
    return tuple(np.array([m[f"{prefix}_{c}"] for c in CLASSES])
                 for prefix in ("IoU", "Dice", "Precision", "Recall")) + (m["pixel_acc"],)


def _finite_mean(values):
    """Mean over finite values; NaN (without a RuntimeWarning) when a class is undefined everywhere."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def paired_bootstrap(a, b, n_bootstrap=1000, seed=42, paired=True):
    """Inputs: (seeds, test_tiles, 3, 3); differences are a minus b.

    paired=True: a and b are scored on the SAME test tiles, so both use identical resampled
    tile indices. paired=False: a and b have DIFFERENT test sets (for example the random-split
    ablation against the block split), so each side is resampled independently over its own
    tiles; this design is not paired and its intervals are wider.
    """
    a, b = np.asarray(a), np.asarray(b)
    shapes_ok = a.ndim == 4 and b.ndim == 4 and a.shape[-2:] == (3, 3) and b.shape[-2:] == (3, 3)
    if not shapes_ok or a.shape[1] == 0 or b.shape[1] == 0 or (paired and a.shape != b.shape):
        raise ValueError("Require aligned seed x tile x 3 x 3 confusion matrices")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    ma, mb = metrics(a.sum(axis=1)), metrics(b.sum(axis=1))
    delta = {k: _finite_mean(ma[k] - mb[k]) for k in ma}
    samples = {k: [] for k in ma}
    rng = np.random.default_rng(seed)
    for _ in range(n_bootstrap):
        idx_a = rng.integers(0, a.shape[1], size=a.shape[1])
        idx_b = idx_a if paired else rng.integers(0, b.shape[1], size=b.shape[1])
        aa, bb = metrics(a[:, idx_a].sum(axis=1)), metrics(b[:, idx_b].sum(axis=1))
        for key in samples:
            samples[key].append(_finite_mean(aa[key] - bb[key]))
    rows = []
    for key, values in samples.items():
        values = np.asarray(values)
        finite = values[np.isfinite(values)]
        low, high = np.percentile(finite, [2.5, 97.5]) if len(finite) else (np.nan, np.nan)
        rows.append({"metric": key, "delta": delta[key], "ci95_low": float(low), "ci95_high": float(high),
                     "significant": bool(low > 0 or high < 0), "finite_resamples": len(finite),
                     "design": "paired" if paired else "independent"})
    return rows
