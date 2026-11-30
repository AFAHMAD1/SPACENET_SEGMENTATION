"""Evaluate >=5 annotated non-Paris images using the same 512px centre crop."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

import config as C
from check_masks import overlay
from dataset import IMAGENET_MEAN, IMAGENET_STD, get_transforms
from evaluate import load_model
from modeling import NAMES
from provenance import dataset_identity, sha256
from segmentation_metrics import cm_of, metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True, help="CSV: tile_id,image_path,mask_path,region")
    ap.add_argument("--runs_dir", type=Path, default=C.ROOT / "runs")
    ap.add_argument("--data_dir", type=Path, default=C.ROOT / "data")
    ap.add_argument("--seeds", type=int, nargs=3, default=list(C.TRAIN_SEEDS))
    ap.add_argument("--in_domain_summary", type=Path, default=C.ROOT / "results" / "final" / "summary.csv")
    ap.add_argument("--out_dir", type=Path, default=C.ROOT / "results" / "external")
    a = ap.parse_args()
    frame = pd.read_csv(a.manifest).fillna("")
    if not {"tile_id", "image_path", "mask_path", "region"}.issubset(frame.columns):
        ap.error("Manifest requires tile_id,image_path,mask_path,region")
    if len(frame) < 5 or frame.tile_id.duplicated().any() or len(set(a.seeds)) != 3:
        ap.error("Require at least five unique annotated images and three distinct seeds")
    if frame.region.astype(str).str.strip().eq("").any() or frame.region.astype(str).str.contains("paris", case=False).any():
        ap.error("Every image needs a documented region outside the Paris training AOI")
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise FileExistsError("Use an empty external evaluation directory")
    inside = pd.read_csv(a.in_domain_summary).query("experiment == 'main'").set_index("model")
    in_domain_provenance = json.loads(a.in_domain_summary.with_name("evaluation.json").read_text(encoding="utf-8"))
    if (in_domain_provenance["dataset"] != dataset_identity(a.data_dir)
            or set(in_domain_provenance["seeds"]) != set(a.seeds)
            or set(inside.index) != set(NAMES)):
        raise ValueError("In-domain comparison must use the same dataset, models and seeds")
    records, images, masks = [], [], []
    transform = get_transforms(False)
    source_files = []
    for row in frame.itertuples(index=False):
        image_path = a.manifest.parent / row.image_path
        mask_path = a.manifest.parent / row.mask_path
        with Image.open(image_path) as im:
            image = np.array(im.convert("RGB"))
        with Image.open(mask_path) as im:
            mask = np.array(im)
        if mask.ndim != 2 or mask.shape != image.shape[:2] or min(mask.shape) < 512:
            raise ValueError(f"Aligned RGB/label images >=512px required: {row.tile_id}")
        if not np.isin(mask, [0, 1, 2, 255]).all() or not (mask != 255).any():
            raise ValueError(f"Invalid labels: {row.tile_id}")
        out = transform(image=image, mask=mask)
        if not (out["mask"].numpy() != 255).any():
            raise ValueError(f"No valid pixels in centre crop: {row.tile_id}")
        images.append(out["image"].float())
        masks.append(out["mask"].numpy())
        source_files.append({"tile_id": row.tile_id, "region": row.region,
                             "image_sha256": sha256(image_path), "mask_sha256": sha256(mask_path)})
    a.out_dir.mkdir(parents=True)
    for name in NAMES:
        for seed in a.seeds:
            model, ckpt = load_model(name, a.runs_dir / "main" / name / f"seed_{seed}", a.data_dir)
            if ckpt["experiment"] != "main" or ckpt["seed"] != seed:
                raise ValueError("External evaluation requires the main experiment")
            cms = []
            with torch.no_grad():
                for i, (x, gt) in enumerate(zip(images, masks)):
                    pred = model(x[None]).argmax(1)[0].numpy().astype("uint8")
                    cms.append(cm_of(pred, gt))
                    if seed == a.seeds[0]:
                        rgb = (np.clip(x.numpy().transpose(1, 2, 0) * np.array(IMAGENET_STD)
                                       + np.array(IMAGENET_MEAN), 0, 1) * 255).astype("uint8")
                        Image.fromarray(overlay(rgb, pred)).save(a.out_dir / f"image_{i}_{name}.png")
            records.append({"model": name, "seed": seed, **{k: float(v) for k, v in metrics(np.sum(cms, axis=0)).items()}})
    result = pd.DataFrame(records)
    result.to_csv(a.out_dir / "per_run.csv", index=False)
    summary = result.drop(columns="seed").groupby("model").agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.to_csv(a.out_dir / "summary.csv")
    drop = pd.DataFrame({"in_domain_mIoU": inside.mIoU_mean,
                         "external_mIoU": summary.mIoU_mean})
    drop["mIoU_drop"] = drop.in_domain_mIoU - drop.external_mIoU
    drop.to_csv(a.out_dir / "generalization_drop.csv")
    (a.out_dir / "evaluation.json").write_text(json.dumps({
        "dataset": dataset_identity(a.data_dir), "manifest_sha256": sha256(a.manifest),
        "seeds": a.seeds, "images": source_files, "crop": "512x512 centre",
        "note": "Descriptive Hp4 comparison; external label definitions and source selection require human review.",
    }, indent=2) + "\n", encoding="utf-8")
    print(drop.to_string())


if __name__ == "__main__":
    main()
