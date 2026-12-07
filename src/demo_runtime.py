"""CPU demo operations, also used by the end-to-end latency benchmark."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import config as C
from check_masks import overlay
from inference import SIZE, segment
from modeling import NAMES
from provenance import verify_files
from run_selection import select_best_validation
from segmentation_metrics import cm_of, metrics

MAX_UPLOAD_PX = 896  # uploads: at most this centre crop per side (2 x 2 windows of 512 px), so three models stay under 10 s on a laptop CPU


def centre_crop(image, max_px=MAX_UPLOAD_PX):
    """Centre crop of at most max_px x max_px at the ORIGINAL resolution (no resizing)."""
    h, w = image.shape[:2]
    ch, cw = min(h, max_px), min(w, max_px)
    top, left = (h - ch) // 2, (w - cw) // 2
    return image[top:top + ch, left:left + cw]


class DemoRuntime:
    """Loads, per architecture, the main-experiment seed with the highest validation mIoU."""

    def __init__(self, data_dir=C.ROOT / "data", runs_dir=C.ROOT / "runs"):
        self.data_dir = Path(data_dir)
        verify_files(self.data_dir)  # never show stale test tiles
        self.models, self.selection = {}, {}
        for name in NAMES:
            model, ckpt, seed = select_best_validation(runs_dir, name, self.data_dir)
            self.models[name] = model
            self.selection[name] = {"seed": seed, "val_mIoU": float(ckpt["val_miou"])}
        self.test_ids = sorted(pd.read_csv(self.data_dir / "splits.csv").query("split == 'test'").tile_id)

    def predict(self, image, gt=None):
        overlays, stats = [], []
        for name, model in self.models.items():
            start = time.perf_counter()
            pred, windows = segment(model, image)
            elapsed = 1000 * (time.perf_counter() - start)
            fraction = np.bincount(pred.ravel(), minlength=3) / pred.size * 100
            chosen = self.selection[name]
            text = (f"**{NAMES[name]}**  \nRoad {fraction[1]:.1f}% | building {fraction[2]:.1f}% | land {fraction[0]:.1f}%"
                    f"  \n{elapsed:.0f} ms on CPU, {windows} window(s)"
                    f"  \nSeed {chosen['seed']} (best validation mIoU {chosen['val_mIoU']:.3f})")
            if gt is not None:
                text += f"  \nmIoU on this tile: {float(metrics(cm_of(pred, gt))['mIoU']):.3f}"
            overlays.append(overlay(image, pred))
            stats.append(text)
        return overlays, stats

    def run_tile(self, tile_id):
        start = time.perf_counter()
        if tile_id not in self.test_ids:
            raise ValueError("Choose a test tile from the prepared dataset")
        with Image.open(self.data_dir / "images" / f"{tile_id}.png") as image:
            w, h = image.size
            l, t = (w - SIZE) // 2, (h - SIZE) // 2
            rgb = np.array(image.convert("RGB").crop((l, t, l + SIZE, t + SIZE)))
        with Image.open(self.data_dir / "masks" / f"{tile_id}.png") as mask:
            gt = np.array(mask.crop((l, t, l + SIZE, t + SIZE)))
        overlays, stats = self.predict(rgb, gt)
        return rgb, gt, overlays, stats, time.perf_counter() - start
