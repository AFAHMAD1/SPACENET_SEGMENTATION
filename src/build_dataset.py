"""Filter raw tiles, split geographically, then fit the stretch on train only."""
import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image

import config as C
import make_masks
from road_coverage import road_coverage
from provenance import checksums, dataset_identity, sha256
from spatial_split import SPLITS, random_ablation, stratified_split, verify_separation


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prepare(data_dir, method="spatial", reference_dir=None,
            block_size_m=C.BLOCK_SIZE_M, buffer_m=C.SPLIT_BUFFER_M):
    data_dir = Path(data_dir)
    # Existing datasets are immutable: prevents mixing PNGs and manifests.
    if any((data_dir / n).exists() for n in ("manifest.json", "splits.csv", "images", "masks")):
        raise FileExistsError(f"Use an empty output directory: {data_dir}")
    cov = road_coverage()
    cov["kept"] = cov["road_coverage_%"] >= C.MIN_ROAD_COVERAGE
    cov["drop_reason"] = np.where(cov.kept, "", f"road_coverage<{C.MIN_ROAD_COVERAGE:g}%")
    paths = {make_masks.tile_id(p): p for p in sorted(C.RGB_DIR.glob("*.tif"))}
    for i, row in cov[cov.kept].iterrows():
        with rasterio.open(paths[row.tile_id]) as r:
            nodata = 100 * (~r.read().any(axis=0)).mean()
        cov.loc[i, "nodata_pixels_%"] = nodata
        if nodata > C.MAX_NODATA:
            cov.loc[i, ["kept", "drop_reason"]] = [False, f"nodata>{C.MAX_NODATA:g}%"]
    eligible = cov[cov.kept].to_dict("records")
    for row in eligible:
        p = C.BUILDING_DIR / f"buildings_{row['tile_id']}.geojson"
        if not p.exists():
            raise FileNotFoundError(f"Missing building annotation: {p}")
    if method == "spatial":
        # Label statistics for the stratified search: masks do not depend on the stretch.
        with tempfile.TemporaryDirectory() as scratch:
            make_masks.run({r["tile_id"] for r in eligible}, None, scratch)
            counts = {}
            for r in eligible:
                m = np.array(Image.open(Path(scratch) / "masks" / f"{r['tile_id']}.png"))
                counts[r["tile_id"]] = np.bincount(m[m != C.IGNORE].ravel(), minlength=3)[:3]
        assignments, report = stratified_split(
            eligible, counts, block_size_m, buffer_m, C.SEED, n_trials=C.SPLIT_TRIALS,
            min_tiles=C.MIN_TILES, layout=C.SPLIT_LAYOUT, buffer_rule=C.SPLIT_BUFFER_RULE)
        report["score_formula"] = ("sum_s |100*n_s/N - 100*target_s| + sum_s sum_c |class%_(s,c) - overall class%_c|, "
                                   "target (70, 15, 15), classes land/road/building, N = kept tiles")
        report["selection"] = "lowest score over valid trials; label statistics only, no model results"
    else:
        reference_dir = Path(reference_dir)
        if dataset_identity(reference_dir)["method"] != "spatial":
            raise ValueError("Random ablation requires a prepared spatial reference")
        reference = pd.read_csv(reference_dir / "split_assignments.csv").to_dict("records")
        if {r["tile_id"] for r in reference} != {r["tile_id"] for r in eligible}:
            raise ValueError("Random ablation and spatial reference must use the same raw tile population")
        assignments = random_ablation(eligible, reference, C.SEED)
        report = {"seed": C.SEED, "reference_manifest_sha256": sha256(reference_dir / "manifest.json"),
                  "design": "fully random 70/15/15 split of the block split's tiles; own random test set",
                  "counts": dict(Counter(r["split"] for r in assignments))}
    active = [r for r in assignments if r["split"] in ("train", "val", "test")]
    if len(active) < C.MIN_TILES:
        raise ValueError(f"Only {len(active)} tiles remain: proposal requires >=500; inspect blocks before training")
    counts = Counter(r["split"] for r in active)
    if any(counts[s] == 0 for s in ("train", "val", "test")):
        raise ValueError("All three splits must be nonempty")
    train_ids = sorted(r["tile_id"] for r in active if r["split"] == "train")
    lo, hi = make_masks.percentile_stretch([paths[tid] for tid in train_ids])
    stretch = {"lo": lo.tolist(), "hi": hi.tolist(), "percentiles": list(C.STRETCH_PCT),
               "fit_split": "train", "train_ids": train_ids, "seed": C.SEED,
               "fit_tiles": len(train_ids), "fit": "all pixels of every train tile (exact histogram percentiles)"}
    data_dir.mkdir(parents=True, exist_ok=True)
    # A failed build never publishes manifest.json and cannot be trained.
    stats = make_masks.run({r["tile_id"] for r in active}, stretch, data_dir)
    cov["eligible_before_buffer"] = cov.kept
    cov["kept"] = cov.tile_id.isin({r["tile_id"] for r in active})
    excluded = {r["tile_id"]: r["split"] for r in assignments if r["split"] not in ("train", "val", "test")}
    for tid, reason in excluded.items():
        cov.loc[cov.tile_id == tid, "drop_reason"] = reason
    cov.merge(stats.drop(columns="nodata_pixels_%"), on="tile_id", how="left").to_csv(data_dir / "tiles.csv", index=False)
    pd.DataFrame(assignments).to_csv(data_dir / "split_assignments.csv", index=False)
    # The block split lists its buffer tiles too (split "buffer", no images); loaders use train/val/test only.
    listed = assignments if method == "spatial" else active
    listed = [r for r in listed if r["split"] in SPLITS + ("buffer",)]
    pd.DataFrame(listed)[["tile_id", "split"]].sort_values("tile_id").to_csv(data_dir / "splits.csv", index=False)
    write_json(data_dir / "stretch.json", stretch)
    if method == "spatial":
        report["minimum_cross_split_distance_m"] = verify_separation(assignments, buffer_m)
    write_json(data_dir / "split_report.json", report)
    sources = ("build_dataset.py", "make_masks.py", "road_coverage.py", "spatial_split.py", "config.py")
    write_json(data_dir / "manifest.json", {
        "protocol": C.PROTOCOL_VERSION, "method": method, "crs": C.METRIC_CRS,
        "split_seed": C.SEED, "counts": dict(counts), "split_report": report,
        "road_min_coverage_pct": C.MIN_ROAD_COVERAGE, "max_nodata_pct": C.MAX_NODATA,
        "source_sha256": {s: sha256(Path(__file__).parent / s) for s in sources},
        "files": {s: sha256(data_dir / s) for s in ("splits.csv", "stretch.json")},
        "checksums": checksums(data_dir, [r["tile_id"] for r in active]),
    })
    from split import class_percentages
    distribution = [{"split": s, "tiles": counts[s],
                     **class_percentages([r["tile_id"] for r in active if r["split"] == s], data_dir)}
                    for s in ("train", "val", "test")]
    pd.DataFrame(distribution).to_csv(data_dir / "class_distribution.csv", index=False)
    print(pd.DataFrame(distribution).to_string(index=False))
    if method == "spatial":
        import check_masks
        check_masks.run(data_dir=data_dir)
        check_masks.run_no_roads(data_dir=data_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", type=Path, default=C.ROOT / "data")
    ap.add_argument("--method", choices=("spatial", "random"), default="spatial")
    ap.add_argument("--reference_dir", type=Path, default=C.ROOT / "data")
    ap.add_argument("--block_size_m", type=float, default=C.BLOCK_SIZE_M)
    ap.add_argument("--buffer_m", type=float, default=C.SPLIT_BUFFER_M)
    a = ap.parse_args()
    prepare(a.out_dir, a.method, a.reference_dir, a.block_size_m, a.buffer_m)


if __name__ == "__main__":
    main()
