"""CPU demo operations, also used by the end-to-end latency benchmark."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import config as C
from check_masks import overlay
from evaluate import load_model
from inference import SIZE, segment
from modeling import NAMES
from segmentation_metrics import cm_of, metrics


class DemoRuntime:
    def __init__(self, data_dir=C.ROOT / "data", runs_dir=C.ROOT / "runs", seed=C.SEED):
        self.data_dir, self.seed = Path(data_dir), seed
        self.models = {}
        for name in NAMES:
            model, ckpt = load_model(name, Path(runs_dir) / "main" / name / f"seed_{seed}", self.data_dir)
            if ckpt["experiment"] != "main" or ckpt["seed"] != seed:
                raise ValueError("Demo requires main-experiment checkpoints for the requested seed")
            self.models[name] = model
        self.test_ids = sorted(pd.read_csv(self.data_dir / "splits.csv").query("split == 'test'").tile_id)

    def predict(self, image, gt=None):
        overlays, stats = [], []
        for name, model in self.models.items():
            start = time.perf_counter()
            pred, windows = segment(model, image)
            elapsed = 1000 * (time.perf_counter() - start)
            fraction = np.bincount(pred.ravel(), minlength=3) / pred.size * 100
            text = (f"**{NAMES[name]}**  \nRoad {fraction[1]:.1f}% | building {fraction[2]:.1f}% | land {fraction[0]:.1f}%"
                    f"  \n{elapsed:.0f} ms on CPU, {windows} window(s)")
            if gt is not None:
                text += f"  \nmIoU: {float(metrics(cm_of(pred, gt))['mIoU']):.3f}"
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
