"""Out-of-region (non-Paris) tests.

Qualitative mode (default, needs NO masks): run the three models on every image in data/external/
and save image | U-Net | DeepLabV3+ | SegFormer figures. Each model uses the training seed with
the highest validation mIoU.

Annotated mode (optional, --manifest): additionally score the three seeds of every model on
independently annotated images with the evaluation centre-crop protocol.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

import config as C
from check_masks import overlay
from dataset import IMAGENET_MEAN, IMAGENET_STD, get_transforms
from evaluate import load_model
from inference import segment
from modeling import NAMES
from provenance import dataset_identity, sha256
from run_selection import select_best_validation
from segmentation_metrics import cm_of, metrics

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
FIGURE_DPI = 150
TRAINING_CITY = "Paris"  # SpaceNet AOI_3_Paris


def location_of(path):
    """Location taken from the file name: 'Istanbul.png' -> 'Istanbul', 'Paris_1.png' / 'Madrid (2).png' -> city."""
    stem = re.sub(r"[_\-\s]*(\(\d+\)|\d+)$", "", Path(path).stem)
    return stem.replace("_", " ").strip() or "not documented"


def list_images(folder):
    """Images directly inside `folder`; files whose name contains 'mask' are label files and are skipped."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"No external image folder: {folder}")
    return sorted(p for p in folder.iterdir()
                  if p.suffix.lower() in IMAGE_SUFFIXES and "mask" not in p.stem.lower())


def qualitative(images, runs_dir, data_dir, out_dir, region=""):
    """Side-by-side predictions at full image size; no labels and therefore no accuracy claim."""
    models, selection = {}, {}
    for name in NAMES:
        model, ckpt, seed = select_best_validation(runs_dir, name, data_dir)
        models[name] = model
        selection[name] = {"seed": seed, "val_mIoU": float(ckpt["val_miou"])}
    figures = Path(out_dir) / "qualitative"
    figures.mkdir(parents=True)
    records = []
    for path in images:
        with Image.open(path) as im:
            rgb = np.array(im.convert("RGB"))
        fig, axes = plt.subplots(1, 4, figsize=(24, 6.5))
        axes[0].imshow(rgb)
        axes[0].set_title(f"{path.name}: {location_of(path)} ({rgb.shape[1]}x{rgb.shape[0]})")
        shares = {}
        for ax, (name, model) in zip(axes[1:], models.items()):
            pred, windows = segment(model, rgb)
            frac = np.bincount(pred.ravel(), minlength=3) / pred.size * 100
            shares[name] = {"land": float(frac[0]), "road": float(frac[1]), "building": float(frac[2]), "windows": windows}
            ax.imshow(overlay(rgb, pred))
            ax.set_title(f"{NAMES[name]} (seed {selection[name]['seed']})\nroad {frac[1]:.1f}% | building {frac[2]:.1f}%")
        for ax in axes:
            ax.axis("off")
        if __import__("evaluate").ALLOW_SMOKE:
            fig.suptitle("SMOKE TEST - NOT RESULTS (1-epoch pipeline-test checkpoints)", color="red", fontsize=14)
        fig.tight_layout()
        fig.savefig(figures / f"{path.stem}.png", dpi=FIGURE_DPI)
        plt.close(fig)
        location = location_of(path)
        records.append({"image": path.name, "location": location,
                        "same_city_as_training": location.lower() == TRAINING_CITY.lower(),
                        "size_px": [int(rgb.shape[1]), int(rgb.shape[0])], "sha256": sha256(path),
                        "predicted_share_pct": shares})
        print("qualitative:", path.name, flush=True)
    (figures / "qualitative.json").write_text(json.dumps({
        "mode": "qualitative: no labels, no accuracy claimed", "region": region or "not documented",
        "location_source": "image file name (trailing _N removed)", "figure_dpi": FIGURE_DPI,
        "inference": "full resolution, 512 px sliding windows (stride 384), no resizing",
        "smoke_test": __import__("evaluate").ALLOW_SMOKE,
        "checkpoint_selection": selection, "images": records,
        "dataset": dataset_identity(data_dir)}, indent=2) + "\n", encoding="utf-8")
    return selection


def run_annotated(a, ap, frame):
    if len(frame) < 5 or frame.tile_id.duplicated().any() or len(set(a.seeds)) != 3:
        ap.error("Require at least five unique annotated images and three distinct seeds")
    if frame.region.astype(str).str.strip().eq("").any() or frame.region.astype(str).str.contains("paris", case=False).any():
        ap.error("Every image needs a documented region outside the Paris training AOI")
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images_dir", type=Path, default=C.ROOT / "data" / "external",
                    help="qualitative mode: every image in this folder (default data/external)")
    ap.add_argument("--region", default="", help="free-text description of the non-Paris region(s), recorded in the output")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="optional annotated mode: CSV tile_id,image_path,mask_path,region")
    ap.add_argument("--runs_dir", type=Path, default=C.ROOT / "runs")
    ap.add_argument("--data_dir", type=Path, default=C.ROOT / "data")
    ap.add_argument("--seeds", type=int, nargs=3, default=list(C.TRAIN_SEEDS))
    ap.add_argument("--in_domain_summary", type=Path, default=C.ROOT / "results" / "final" / "summary.csv")
    ap.add_argument("--out_dir", type=Path, default=C.ROOT / "results" / "external")
    ap.add_argument("--allow_smoke", action="store_true", help="PIPELINE TEST ONLY: accept smoke checkpoints")
    a = ap.parse_args()
    import evaluate
    evaluate.ALLOW_SMOKE = a.allow_smoke
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise FileExistsError("Use an empty external evaluation directory")
    frame = None
    if a.manifest is not None:
        frame = pd.read_csv(a.manifest).fillna("")
        if not {"tile_id", "image_path", "mask_path", "region"}.issubset(frame.columns):
            ap.error("Manifest requires tile_id,image_path,mask_path,region")
        images = [a.manifest.parent / p for p in frame.image_path]
    else:
        images = list_images(a.images_dir)
    if not images:
        ap.error(f"No images found. Put at least five non-Paris aerial images in {a.images_dir}")
    if len(images) < 5:
        print(f"WARNING: the proposal calls for at least five out-of-region images; found {len(images)}.")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    qualitative(images, a.runs_dir, a.data_dir, a.out_dir, a.region)
    if frame is not None:
        run_annotated(a, ap, frame)


if __name__ == "__main__":
    main()
