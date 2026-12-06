"""Report-only comparison of geographic block sizes (does NOT change the dataset or the split).

For each block size: tiles per split (and %), tiles removed as boundary buffer, total tiles,
class pixel shares per split and the minimum footprint distance between train-val and train-test.
Masks are rasterised for every eligible tile so class shares are exact for every option.

    python src/split_options.py --reference_dir data --out results/split_options.csv
"""
import argparse
import json
import tempfile
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import config as C
import make_masks
from spatial_split import SPLITS, distance, spatial_split


def min_gap(rows, s1, s2):
    a = [r for r in rows if r["split"] == s1]
    b = [r for r in rows if r["split"] == s2]
    return min(distance(x, y) for x, y in product(a, b))


def class_counts(tile_ids, mask_dirs):
    out = {}
    for tid in tile_ids:
        path = next(d / f"{tid}.png" for d in mask_dirs if (d / f"{tid}.png").exists())
        m = np.array(Image.open(path))
        out[tid] = np.bincount(m[m != C.IGNORE].ravel(), minlength=3)[:3]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference_dir", type=Path, default=C.ROOT / "data",
                    help="a prepared spatial dataset (its split_assignments.csv lists every eligible tile)")
    ap.add_argument("--sizes", type=float, nargs="+", default=[400, 500, 600, 750, 1000])
    ap.add_argument("--buffer_m", type=float, default=C.SPLIT_BUFFER_M)
    ap.add_argument("--out", type=Path, default=C.ROOT / "results" / "split_options.csv")
    a = ap.parse_args()
    eligible = pd.read_csv(a.reference_dir / "split_assignments.csv")
    eligible = eligible[["tile_id", "xmin", "ymin", "xmax", "ymax"]].to_dict("records")
    stretch = json.loads((a.reference_dir / "stretch.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as scratch:
        have = {p.stem for p in (a.reference_dir / "masks").glob("*.png")}
        missing = {r["tile_id"] for r in eligible} - have
        if missing:  # tiles that the reference split dropped as buffer still need masks here
            make_masks.run(missing, stretch, scratch)
        counts = class_counts([r["tile_id"] for r in eligible], [a.reference_dir / "masks", Path(scratch) / "masks"])
    table = []
    for size in a.sizes:
        rows, report = spatial_split([dict(r) for r in eligible], size, a.buffer_m, C.SEED)
        active = [r for r in rows if r["split"] in SPLITS]
        row = {"block_m": int(size), "axis": report["axis"], "total": len(active),
               "buffer_removed": sum(r["split"] == "buffer" for r in rows), "meets_500": len(active) >= 500}
        for s in SPLITS:
            ids = [r["tile_id"] for r in active if r["split"] == s]
            c = np.sum([counts[t] for t in ids], axis=0)
            row[f"{s}_n"] = len(ids)
            row[f"{s}_pct"] = round(100 * len(ids) / len(active), 1)
            for k, name in enumerate(("land", "road", "building")):
                row[f"{s}_{name}_pct"] = round(100 * c[k] / c.sum(), 2)
        row["min_train_val_m"] = round(min_gap(rows, "train", "val"), 1)
        row["min_train_test_m"] = round(min_gap(rows, "train", "test"), 1)
        row["min_val_test_m"] = round(min_gap(rows, "val", "test"), 1)
        table.append(row)
        print(f"block {size:g} m done", flush=True)
    frame = pd.DataFrame(table)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(a.out, index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
