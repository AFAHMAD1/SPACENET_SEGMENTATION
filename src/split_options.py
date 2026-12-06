"""Report-only comparison of geographic block splits (does NOT change the dataset or the split).

--mode bands       the current band assignment (spatial_split) for each block size
--mode stratified  best of 2000 random whole-block assignments per size, ranked on label statistics only

For each block size: tiles per split (and %), tiles removed as boundary buffer, total tiles,
class pixel shares per split, minimum footprint distances between splits, and a map of tile
centres coloured by split (buffer tiles grey). Masks are rasterised for every eligible tile so
class shares are exact for every option.

    python src/split_options.py --reference_dir data --mode stratified --sizes 400 500 600 750
"""
import argparse
import json
import tempfile
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import config as C
import make_masks
from spatial_split import SPLITS, distance, spatial_split, stratified_split

COLOURS = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#d62728", "buffer": "#b0b0b0"}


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


def describe(rows, counts, size, extra):
    active = [r for r in rows if r["split"] in SPLITS]
    row = {"block_m": int(size), **extra, "total": len(active),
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
    return row


def draw_map(rows, size, row, title, path):
    fig, ax = plt.subplots(figsize=(9, 8))
    x0 = min(r["xmin"] for r in rows)
    y0 = min(r["ymin"] for r in rows)
    for split in ("buffer", "train", "val", "test"):
        members = [r for r in rows if r["split"] == split]
        if not members:
            continue
        cx = [((r["xmin"] + r["xmax"]) / 2 - x0) / 1000 for r in members]
        cy = [((r["ymin"] + r["ymax"]) / 2 - y0) / 1000 for r in members]
        label = f"{split} ({len(members)})"
        ax.scatter(cx, cy, s=38, marker="s", c=COLOURS[split], label=label, edgecolors="none")
    # block grid
    xs = np.arange(np.floor(x0 / size) * size, max(r["xmax"] for r in rows) + size, size)
    ys = np.arange(np.floor(y0 / size) * size, max(r["ymax"] for r in rows) + size, size)
    for x in xs:
        ax.axvline((x - x0) / 1000, color="k", lw=0.3, alpha=0.3)
    for y in ys:
        ax.axhline((y - y0) / 1000, color="k", lw=0.3, alpha=0.3)
    ax.set_aspect("equal")
    ax.set_xlabel("east (km, UTM 31N, from westmost tile)")
    ax.set_ylabel("north (km)")
    ax.set_title(f"{title}\ntrain/val/test {row['train_n']}/{row['val_n']}/{row['test_n']} "
                 f"({row['train_pct']}/{row['val_pct']}/{row['test_pct']}%), buffer {row['buffer_removed']}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference_dir", type=Path, default=C.ROOT / "data",
                    help="a prepared spatial dataset (its split_assignments.csv lists every eligible tile)")
    ap.add_argument("--mode", choices=("bands", "stratified"), default="bands")
    ap.add_argument("--sizes", type=float, nargs="+", default=[400, 500, 600, 750, 1000])
    ap.add_argument("--buffer_m", type=float, default=C.SPLIT_BUFFER_M)
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--layouts", nargs="+", choices=("scattered", "compact"), default=["scattered"])
    ap.add_argument("--buffer_rule", choices=("two_sided", "one_sided"), default="two_sided")
    ap.add_argument("--tag", default=None, help="output file prefix (default: mode)")
    ap.add_argument("--out_dir", type=Path, default=C.ROOT / "results" / "split_options")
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
    a.out_dir.mkdir(parents=True, exist_ok=True)
    table = []
    tag = a.tag or a.mode
    plan = [(size, None) for size in a.sizes] if a.mode == "bands" else \
        [(size, layout) for layout in a.layouts for size in a.sizes]
    for size, layout in plan:
        if a.mode == "bands":
            rows, report = spatial_split([dict(r) for r in eligible], size, a.buffer_m, C.SEED)
            extra = {"axis": report["axis"]}
            title = f"Band assignment, {size:g} m blocks"
        else:
            try:
                rows, report = stratified_split([dict(r) for r in eligible], counts, size, a.buffer_m,
                                                C.SEED, n_trials=a.trials, layout=layout,
                                                buffer_rule=a.buffer_rule)
            except ValueError as error:
                print(error, flush=True)
                table.append({"block_m": int(size), "layout": layout, "buffer_rule": a.buffer_rule,
                              "valid_trials": 0})
                continue
            extra = {"layout": layout, "buffer_rule": a.buffer_rule,
                     "valid_trials": report["valid_trials"], "best_trial": report["best_trial"],
                     "score": round(report["score"], 2), "size_term": round(report["size_term"], 2),
                     "class_term": round(report["class_term"], 2)}
            title = (f"Stratified {layout}, {a.buffer_rule.replace('_', '-')} buffer, {size:g} m blocks "
                     f"(best of {report['valid_trials']} valid / {a.trials}, score {report['score']:.2f})")
        row = describe(rows, counts, size, extra)
        table.append(row)
        name = f"{tag}_{int(size)}m" if layout is None else f"{tag}_{layout}_{int(size)}m"
        draw_map(rows, size, row, title, a.out_dir / f"{name}.png")
        pd.DataFrame(rows).to_csv(a.out_dir / f"{name}_assignments.csv", index=False)
        print(f"{name} done", flush=True)
    frame = pd.DataFrame(table)
    frame.to_csv(a.out_dir / f"{tag}.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
