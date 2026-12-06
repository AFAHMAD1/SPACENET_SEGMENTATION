"""Evaluate all proposal runs, report seed variability and paired bootstrap CIs."""
import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import config as C
from check_masks import overlay
from dataset import IMAGENET_MEAN, IMAGENET_STD, SpaceNetDataset
from experiments import matrix
from modeling import NAMES, build_model
from hyperparameters import write_hyperparameters
from provenance import checkpoint_path, dataset_identity, log_path, verify_files
from segmentation_metrics import CLASSES, cm_of, metrics, paired_bootstrap, summarize

MEAN, STD = np.array(IMAGENET_MEAN), np.array(IMAGENET_STD)


def load_model(name, run_dir, data_dir=None, allow_smoke=False):
    run_dir = Path(run_dir)
    checkpoint = torch.load(checkpoint_path(run_dir, name), map_location="cpu", weights_only=True)
    if checkpoint.get("model") != name or checkpoint.get("dataset", {}).get("protocol") != C.PROTOCOL_VERSION:
        raise ValueError("Checkpoint is not from the proposal protocol")
    if checkpoint.get("smoke_test") and not allow_smoke:
        raise ValueError("Smoke-test checkpoints cannot be used for final evaluation")
    if data_dir is not None and checkpoint["dataset"] != dataset_identity(data_dir):
        raise ValueError("Checkpoint was trained with a different dataset manifest")
    model = build_model(name)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint


def predict_dataset(model, ds):
    cms, predictions, targets = [], [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=4, shuffle=False):
            pred = model(x).argmax(1).numpy().astype("uint8")
            gt = y.numpy().astype("uint8")
            cms.extend(cm_of(p, g) for p, g in zip(pred, gt))
            predictions.extend(pred)
            targets.extend(gt)
    return np.asarray(cms), np.asarray(predictions), np.asarray(targets)


def efficiency(model, ds):
    with torch.no_grad():
        x = ds[0][0][None]
        for _ in range(2):
            model(x)
        timings = []
        for i in range(min(15, len(ds))):
            x = ds[i][0][None]
            t0 = time.perf_counter()
            model(x)
            timings.append(1000 * (time.perf_counter() - t0))
    return {"params_M": sum(p.numel() for p in model.parameters()) / 1e6,
            "cpu_ms_per_image": float(np.mean(timings))}


def plot_log(log_path, output):
    log = pd.read_csv(log_path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(log.epoch, log.train_loss, label="train")
    axes[0].plot(log.epoch, log.val_loss, label="validation")
    axes[1].plot(log.epoch, log.miou, label="validation mIoU")
    for a in axes:
        a.set_xlabel("epoch")
        a.grid(alpha=.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=110)
    plt.close(fig)


def qualitative(ds, targets, predictions, out):
    # Fixed reference seed; select ten distinct tiles for subsequent HUMAN analysis.
    scores = np.array([[float(metrics(cm_of(p, g))["mIoU"]) for p, g in zip(predictions[n], targets)]
                       for n in NAMES])
    density = np.array([np.isin(g, [1, 2]).sum() / max((g != C.IGNORE).sum(), 1) for g in targets])
    disagreement = []
    for i, gt in enumerate(targets):
        valid = gt != C.IGNORE
        disagreement.append(np.mean([(predictions[a][i][valid] != predictions[b][i][valid]).mean()
                                     for a, b in combinations(NAMES, 2)]))
    chosen, reasons = [], {}
    for order, count, why in ((np.argsort(-np.array(disagreement)), 3, "largest model disagreement"),
                              (np.argsort(np.nanmean(scores, axis=0)), 3, "lowest mean tile mIoU"),
                              (np.argsort(-density), 2, "dense labels"), (np.argsort(density), 2, "sparse labels")):
        for i in [j for j in order if j not in reasons][:count]:
            chosen.append(i)
            reasons[i] = why
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in chosen:
        x = ds[i][0].numpy().transpose(1, 2, 0)
        image = (np.clip(x * STD + MEAN, 0, 1) * 255).round().astype("uint8")
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        axes[0].imshow(image)
        axes[0].set_title(ds.ids[i])
        axes[1].imshow(overlay(image, targets[i]))
        axes[1].set_title("Ground truth")
        for ax, n in zip(axes[2:], NAMES):
            ax.imshow(overlay(image, predictions[n][i]))
            ax.set_title(NAMES[n])
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"{ds.ids[i]}.png", dpi=90)
        plt.close(fig)
        rows.append({"tile_id": ds.ids[i], "selection_reason": reasons[i], "reviewed": False,
                     "error_description": "", "likely_cause": ""})
    pd.DataFrame(rows).to_csv(out / "error_analysis.csv", index=False)


def write_report(summary, differences, output, seeds, n_bootstrap, test_sizes):
    lines = ["# Proposal-protocol evaluation", "",
             f"Seeds: {seeds}. Tile bootstrap: {n_bootstrap} resamples, percentile 95% CIs.",
             "Seed standard deviation uses ddof=1. Differences are A minus B.",
             "CIs resample tiles conditional on these trained seeds; residual spatial correlation may remain.",
             "They are unadjusted for multiple comparisons; absence of significance does not establish equivalence.", "",
             "| Experiment | Model | mIoU mean +/- SD | Road IoU | Building IoU | Train time, min (mean +/- SD) | Targets met* |",
             "|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r.experiment} | {r.model} | {r.mIoU_mean:.4f} +/- {r.mIoU_std:.4f} | "
                     f"{r.IoU_road_mean:.4f} | {r.IoU_building_mean:.4f} | "
                     f"{r.train_time_min_mean:.1f} +/- {r.train_time_min_std:.1f} | {r.targets_met} |")
    lines += ["", "*Targets: mean mIoU >=0.65, road IoU >=0.50, building IoU >=0.60.",
              "Training time is the sum of per-epoch times (training plus validation) on the device recorded in per_run.csv.",
              "All per-class IoU/Dice/precision/recall, seed SDs and CPU timings are in summary.csv and per_run.csv.",
              "The training settings are listed in hyperparameters.md.",
              "", "## Paired mIoU differences (same test tiles)", "",
              "| A | B | Difference | 95% CI | Excludes zero |", "|---|---|---|---|---|"]
    paired = differences[(differences.metric == "mIoU") & (differences.design == "paired")]
    for _, r in paired.iterrows():
        lines.append(f"| {r.A} | {r.B} | {r.delta:.4f} | [{r.ci95_low:.4f}, {r.ci95_high:.4f}] | {r.significant} |")
    block = summary[(summary.experiment == "main") & (summary.model == "unet")].iloc[0]
    rand = summary[(summary.experiment == "random_split") & (summary.model == "unet")].iloc[0]
    cmp = differences[(differences.metric == "mIoU") & (differences.A == "random_split/unet")].iloc[0]
    lines += ["", "## Hp2: random split versus geographical block split (U-Net)", "",
              "| Split | Test tiles | mIoU mean +/- SD | IoU land | IoU road | IoU building |", "|---|---|---|---|---|---|"]
    for label, row, n in (("Geographical blocks", block, test_sizes["main"]), ("Fully random 70/15/15", rand, test_sizes["random_split"])):
        lines.append(f"| {label} | {n} | {row.mIoU_mean:.4f} +/- {row.mIoU_std:.4f} | "
                     f"{row.IoU_land_mean:.4f} | {row.IoU_road_mean:.4f} | {row.IoU_building_mean:.4f} |")
    lines += ["", f"Random minus block mIoU: {cmp.delta:.4f}, 95% CI [{cmp.ci95_low:.4f}, {cmp.ci95_high:.4f}], "
              f"excludes zero: {cmp.significant} ({cmp.design} bootstrap).",
              "Both splits use the same tiles. The random split has its OWN random test set and its stretch is "
              "fitted on its own training tiles, so the two scores are measured on DIFFERENT test tiles: the CI "
              "resamples each test set independently (not paired). A higher random-split score is expected if "
              "neighbouring tiles leak between sets; it is not by itself proof of leakage.",
              "", "## Still requiring review",
              "- Complete predictions/error_analysis.csv for at least ten test images.",
              "- Run evaluate_external.py on non-Paris images (qualitative figures need no masks).",
              "- Measure benchmark_demo.py on the target CPU (all three models in under ten seconds).",
              "- Compare the findings with the SpaceNet literature; no external benchmark is claimed here."]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs_dir", type=Path, default=C.ROOT / "runs")
    ap.add_argument("--data_dir", type=Path, default=C.ROOT / "data")
    ap.add_argument("--random_data_dir", type=Path, default=C.ROOT / "data_random")
    ap.add_argument("--out_dir", type=Path, default=C.ROOT / "results" / "final")
    ap.add_argument("--seeds", type=int, nargs=3, default=list(C.TRAIN_SEEDS))
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    if len(set(a.seeds)) != 3 or a.bootstrap != 1000:
        ap.error("The final protocol requires three distinct seeds and 1000 bootstrap resamples")
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise FileExistsError("Use an empty evaluation output directory to preserve reports and human reviews")
    main_id, random_id = dataset_identity(a.data_dir), dataset_identity(a.random_data_dir)
    for folder in (a.data_dir, a.random_data_dir):  # every image and mask hash must match its manifest
        print(f"verified {verify_files(folder, full=True)} image/mask hashes in {folder}")
    if main_id["method"] != "spatial" or random_id["method"] != "random":
        raise ValueError("Expected spatial main dataset and random ablation dataset")
    random_manifest = json.loads((a.random_data_dir / "manifest.json").read_text(encoding="utf-8"))
    main_manifest = json.loads((a.data_dir / "manifest.json").read_text(encoding="utf-8"))
    # A sealed spatial manifest is also known by its hash before checksums were added.
    main_hashes = {main_id["manifest_sha256"], main_manifest.get("checksums_sealed", {}).get("manifest_sha256_before")}
    if random_manifest["split_report"]["reference_manifest_sha256"] not in main_hashes:
        raise ValueError("Random ablation references a different spatial dataset")
    datasets = {"main": SpaceNetDataset("test", data_dir=a.data_dir),
                "random_split": SpaceNetDataset("test", data_dir=a.random_data_dir)}
    if min(len(d) for d in datasets.values()) < 10:
        raise ValueError("Require at least ten test tiles in every test set")
    tiles = {key: set(pd.read_csv(folder / "splits.csv").query("split in ('train', 'val', 'test')").tile_id)
             for key, folder in (("main", a.data_dir), ("random_split", a.random_data_dir))}
    if tiles["main"] != tiles["random_split"]:
        raise ValueError("The random-split ablation must use exactly the tiles of the block split")
    # Preflight all 18 checkpoints before writing any report.
    runs = matrix("all", a.seeds)
    for experiment, name, seed, _, _ in runs:
        path = a.runs_dir / experiment / name / f"seed_{seed}"
        checkpoint_path(path, name)  # FileNotFoundError unless exactly one checkpoint
    # All non-ablated training settings must agree across the comparison.
    settings = None
    for experiment, name, seed, _, _ in runs:
        path = a.runs_dir / experiment / name / f"seed_{seed}"
        run = json.loads((path / "run.json").read_text(encoding="utf-8"))
        arguments = run["arguments"]
        common = {k: arguments[k] for k in ("epochs", "batch_size", "lr", "weight_decay", "patience", "num_workers")}
        if run.get("smoke_test") or arguments.get("limit") is not None:
            raise ValueError(f"Smoke run cannot be evaluated as final: {path}")
        if settings is None:
            settings = common
        elif common != settings:
            raise ValueError(f"Training settings differ between experiments: {path}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "curves").mkdir()
    per_run, arrays, preview, reference_gt = [], {}, {}, {}
    for experiment, name, seed, _, _ in runs:
        path = a.runs_dir / experiment / name / f"seed_{seed}"
        data = a.random_data_dir if experiment == "random_split" else a.data_dir
        ds = datasets["random_split" if experiment == "random_split" else "main"]
        model, ckpt = load_model(name, path, data)
        if ckpt.get("seed") != seed or ckpt.get("experiment") != experiment:
            raise ValueError(f"Run identity mismatch: {path}")
        cms, preds, targets = predict_dataset(model, ds)
        dataset_key = "random_split" if experiment == "random_split" else "main"
        if dataset_key not in reference_gt:
            reference_gt[dataset_key] = targets
        elif not np.array_equal(reference_gt[dataset_key], targets):
            raise ValueError("Paired comparisons require identical ground truth within each test set")
        key = f"{experiment}/{name}"
        arrays.setdefault(key, []).append(cms)
        np.savez_compressed(a.out_dir / f"{experiment}_{name}_seed_{seed}.npz",
                            tile_ids=np.array(ds.ids), confusion_matrices=cms)
        m = {k: float(v) for k, v in metrics(cms.sum(axis=0)).items()}
        log_file = log_path(path, name)
        epoch_log = pd.read_csv(log_file)
        run_device = json.loads((path / "run.json").read_text(encoding="utf-8")).get("device", "unknown")
        per_run.append({"experiment": experiment, "model": name, "seed": seed, **m,
                        **efficiency(model, ds), "best_epoch": ckpt["epoch"], "val_mIoU": ckpt["val_miou"],
                        "epochs_run": len(epoch_log), "train_time_min": float(epoch_log.epoch_time_s.sum()) / 60,
                        "train_device": run_device})
        plot_log(log_file, a.out_dir / "curves" / f"{experiment}_{name}_seed_{seed}.png")
        cm = cms.sum(axis=0)
        fig, ax = plt.subplots(figsize=(4, 4))
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center")
        ax.set_xticks(range(3), CLASSES)
        ax.set_yticks(range(3), CLASSES)
        ax.set(xlabel="predicted", ylabel="ground truth", title=f"{key}, seed {seed}")
        fig.tight_layout()
        fig.savefig(a.out_dir / f"confusion_{experiment}_{name}_seed_{seed}.png", dpi=110)
        plt.close(fig)
        if experiment == "main" and seed == a.seeds[0]:
            preview[name] = preds
        print(key, seed, m["mIoU"], flush=True)
    frame = pd.DataFrame(per_run)
    frame.to_csv(a.out_dir / "per_run.csv", index=False)
    summaries = []
    metric_names = list(metrics(np.eye(3)))
    for (experiment, name), group in frame.groupby(["experiment", "model"], sort=False):
        row = {"experiment": experiment, "model": name, "seeds": len(group)}
        for m in metric_names + ["params_M", "cpu_ms_per_image", "train_time_min"]:
            row[f"{m}_mean"], row[f"{m}_std"] = group[m].mean(), group[m].std(ddof=1)
        row["targets_met"] = row["mIoU_mean"] >= .65 and row["IoU_road_mean"] >= .50 and row["IoU_building_mean"] >= .60
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(a.out_dir / "summary.csv", index=False)
    pairs = list(combinations([f"main/{name}" for name in NAMES], 2))
    pairs += [(f"{variant}/unet", "main/unet") for variant in ("scratch", "ce_only", "random_split")]
    differences = []
    for key_a, key_b in pairs:
        # The random-split ablation has its own test set, so its comparison cannot be paired.
        same_tiles = not key_a.startswith("random_split")
        for row in paired_bootstrap(np.array(arrays[key_a]), np.array(arrays[key_b]), a.bootstrap, C.SEED,
                                    paired=same_tiles):
            differences.append({"A": key_a, "B": key_b, **row})
    diffs = pd.DataFrame(differences)
    diffs.to_csv(a.out_dir / "paired_bootstrap.csv", index=False)
    qualitative(datasets["main"], reference_gt["main"], preview, a.out_dir / "predictions")
    test_sizes = {key: len(ds) for key, ds in datasets.items()}
    write_report(summary, diffs, a.out_dir / "metrics.md", a.seeds, a.bootstrap, test_sizes)
    write_hyperparameters(a.out_dir / "hyperparameters.md")
    (a.out_dir / "evaluation.json").write_text(json.dumps({
        "protocol": C.PROTOCOL_VERSION, "seeds": a.seeds, "bootstrap": a.bootstrap,
        "training_settings": settings,
        "dataset": main_id, "random_dataset": random_id, "test_ids": datasets["main"].ids,
        "random_split_test_ids": datasets["random_split"].ids,
        "human_error_analysis": "pending", "external_evaluation": "pending", "demo_benchmark": "pending",
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
