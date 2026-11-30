"""Inspect prepared splits; creation must precede the fitted image stretch."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import config as C


def make_splits():
    raise RuntimeError("Use build_dataset.py: splitting must precede fitting the stretch")


def class_percentages(tile_ids, data_dir=None):
    masks = Path(data_dir) / "masks" if data_dir else C.MASKS_DIR
    counts = np.zeros(3, dtype="int64")
    for tid in tile_ids:
        with Image.open(masks / f"{tid}.png") as image:
            m = np.array(image)
        counts += np.bincount(m[m != C.IGNORE], minlength=3)[:3]
    return dict(zip(C.CLASS_NAMES.values(), (100 * counts / max(counts.sum(), 1)).round(2)))


if __name__ == "__main__":
    s = pd.read_csv(C.SPLITS_CSV)
    for name, g in s.groupby("split"):
        print(name, len(g), class_percentages(g.tile_id))
