"""Evaluate all proposal runs, report seed variability and paired bootstrap CIs.

Default: 9 main runs (3 models x --seeds) plus the U-Net ablations (scratch, ce_only, random_split)
for --ablation_seeds. Ablations are compared with main/unet at the SAME seeds, so exactly one
setting differs. --allow_smoke is for pipeline tests only and stamps every output as a smoke test.
"""
import argparse
import json
import shutil
import time
import warnings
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
ALLOW_SMOKE = False  # set by --allow_smoke (pipeline tests only); also governs run_selection/demo
SMOKE_BANNER = ("> **SMOKE TEST - NOT RESULTS.** Checkpoints were trained for 1 epoch on a few tiles "
                "to test the evaluation pipeline. No number in this file is a finding.")
MIN_LABELLED_PCT = 2.0  # error-analysis tiles must have >= 2% road+building pixels


def load_model(name, run_dir, data_dir=None, allow_smoke=None):
    allow_smoke = ALLOW_SMOKE if allow_smoke is None else allow_smoke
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


def error_analysis_candidates(targets, n_tiles=10):
    """(labelled %, valid masks, candidate indices, fallback indices) for the error-analysis selection.

    Candidates have >= MIN_LABELLED_PCT road+building pixels and >= 50% valid pixels. If fewer than
    n_tiles qualify (small test sets), the remaining slots fall back to the most labelled other tiles.
    """
    valid = [(g != C.IGNORE) for g in targets]
    labelled = np.array([100 * np.isin(g, [1, 2]).sum() / max(v.sum(), 1) for g, v in zip(targets, valid)])
    valid_pct = np.array([100 * v.mean() for v in valid])
    candidates = [i for i in range(len(targets)) if labelled[i] >= MIN_LABELLED_PCT and valid_pct[i] >= 50]
    chosen = set(candidates)
    others = sorted((i for i in range(len(targets)) if i not in chosen), key=lambda i: -labelled[i])
    fallback = others[:max(0, n_tiles - len(candidates))]
    return labelled, valid, candidates, fallback


def qualitative(ds, targets, predictions, out, n_tiles=10):
    """Select n_tiles distinct, MEANINGFUL test tiles for human error analysis (reference seed).

    Candidates must have >= MIN_LABELLED_PCT road+building pixels and >= 50% valid pixels, so no
    empty-land tile is chosen. Reasons: largest model disagreement (3), lowest mean tile mIoU (3),
    densest labels (2), least dense labelled tiles (2); top-ups by disagreement if needed. If fewer
    tiles qualify (small test sets), the most labelled remaining tiles fill the gap, with a warning
    and a marked selection reason.
    """
    labelled, valid, candidates, fallback = error_analysis_candidates(targets, n_tiles)
    if fallback:
        warnings.warn(f"Only {len(candidates)} test tiles have >= {MIN_LABELLED_PCT}% road/building pixels; "
                      f"{len(fallback)} less-labelled tile(s) fill the {n_tiles} error-analysis slots")
    tile_miou = {n: np.array([float(metrics(cm_of(p, g))["mIoU"]) for p, g in zip(predictions[n], targets)])
                 for n in NAMES}
    mean_miou = np.nanmean(np.stack(list(tile_miou.values())), axis=0)
    disagreement = np.array([np.mean([(predictions[a][i][v] != predictions[b][i][v]).mean()
                                      for a, b in combinations(NAMES, 2)]) for i, v in enumerate(valid)])
    chosen, reasons = [], {}
    for i in fallback:  # only for small test sets; never used when enough tiles qualify
        chosen.append(i)
        reasons[i] = f"fallback: fewer than {n_tiles} tiles with >= {MIN_LABELLED_PCT:g}% labels"
    for key, count, why in ((-disagreement, 3, "largest model disagreement"),
                            (mean_miou, 3, "lowest mean tile mIoU"),
                            (-labelled, 2, "densest road/building labels"),
                            (labelled, 2, "least dense labelled tile"),
                            (-disagreement, n_tiles, "top-up: model disagreement")):
        ranked = [i for i in sorted(candidates, key=lambda i: (key[i], ds.ids[i])) if i not in reasons]
        for i in ranked[:max(0, min(count, n_tiles - len(chosen)))]:
            chosen.append(i)
            reasons[i] = why
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in chosen:
        x = ds[i][0].numpy().transpose(1, 2, 0)
        image = (np.clip(x * STD + MEAN, 0, 1) * 255).round().astype("uint8")
        fig, axes = plt.subplots(1, 5, figsize=(20, 4.4))
        axes[0].imshow(image)
        axes[0].set_title(ds.ids[i] + "\n" + reasons[i])
        axes[1].imshow(overlay(image, targets[i]))
        axes[1].set_title(f"Ground truth ({labelled[i]:.1f}% road+building)")
        for ax, n in zip(axes[2:], NAMES):
            ax.imshow(overlay(image, predictions[n][i]))
            ax.set_title(f"{NAMES[n]} (tile mIoU {tile_miou[n][i]:.3f})")
        for ax in axes:
            ax.axis("off")
        if ALLOW_SMOKE:
            fig.suptitle("SMOKE TEST - NOT RESULTS (1-epoch pipeline-test checkpoints)", color="red", fontsize=14)
        fig.tight_layout()
        fig.savefig(out / f"{ds.ids[i]}.png", dpi=90)
        plt.close(fig)
        g = targets[i]
        rows.append({"tile_id": ds.ids[i], "selection_reason": reasons[i],
                     "road_pct": round(100 * (g == 1).sum() / max(valid[i].sum(), 1), 2),
                     "building_pct": round(100 * (g == 2).sum() / max(valid[i].sum(), 1), 2),
                     **{f"mIoU_{n}": round(float(tile_miou[n][i]), 4) for n in NAMES},
                     "reviewed": False, "error_description": "", "likely_cause": ""})
    pd.DataFrame(rows).to_csv(out / "error_analysis.csv", index=False)
    return rows


def fmt_sd(mean, sd, digits=4):
    return f"{mean:.{digits}f} +/- {sd:.{digits}f}" if np.isfinite(sd) else f"{mean:.{digits}f} (1 seed)"


def write_report(summary, differences, output, seeds, n_bootstrap, test_sizes, ablation_seeds=None, smoke=False):
    lines = ["# Proposal-protocol evaluation", ""] + ([SMOKE_BANNER, ""] if smoke else []) + [
             f"Main seeds: {seeds}. Ablation seeds: {ablation_seeds or seeds} (ablations are compared with "
             "main/unet at the same seeds). Tile bootstrap: "
             f"{n_bootstrap} resamples, percentile 95% CIs.",
             "Seed standard deviation uses ddof=1. Differences are A minus B.",
             "CIs resample tiles conditional on these trained seeds; residual spatial correlation may remain.",
             "They are unadjusted for multiple comparisons; absence of significance does not establish equivalence.", "",
             "| Experiment | Model | Seeds | mIoU mean +/- SD | Road IoU | Building IoU | Train time, min | Targets met* |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r.experiment} | {r.model} | {r.seeds} | {fmt_sd(r.mIoU_mean, r.mIoU_std)} | "
                     f"{r.IoU_road_mean:.4f} | {r.IoU_building_mean:.4f} | "
                     f"{fmt_sd(r.train_time_min_mean, r.train_time_min_std, 1)} | {r.targets_met} |")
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
    block = summary[(summary.experiment == "main_unet_matched")].iloc[0] if (summary.experiment == "main_unet_matched").any() else block
    lines += ["", "## Hp2: random split versus geographical block split (U-Net, same seeds)", "",
              "| Split | Test tiles | mIoU mean +/- SD | IoU land | IoU road | IoU building |", "|---|---|---|---|---|---|"]
    for label, row, n in (("Geographical blocks", block, test_sizes["main"]), ("Fully random 70/15/15", rand, test_sizes["random_split"])):
        lines.append(f"| {label} | {n} | {fmt_sd(row.mIoU_mean, row.mIoU_std)} | "
                     f"{row.IoU_land_mean:.4f} | {row.IoU_road_mean:.4f} | {row.IoU_building_mean:.4f} |")
    lines += ["", f"Random minus block mIoU: {cmp.delta:.4f}, 95% CI [{cmp.ci95_low:.4f}, {cmp.ci95_high:.4f}], "
              f"excludes zero: {cmp.significant} ({cmp.design} bootstrap).",
              "Both splits use the same tiles. The random split has its OWN random test set and its stretch is "
              "fitted on its own training tiles, so the two scores are measured on DIFFERENT test tiles: the CI "
              "resamples each test set independently (not paired). A higher random-split score is expected if "
              "neighbouring tiles leak between sets; it is not by itself proof of leakage.",
              "", "## Not produced by this script",
              "- External qualitative test: evaluate_external.py -> results/external/ (run_all_eval.py step 3).",
              "- Three-model CPU demo latency: benchmark_demo.py -> demo_benchmark.json (run_all_eval.py step 4).",
              "- Repeated CPU inference timing for Table 5: cpu_benchmark.py -> cpu_timing.json.",
              "- By hand: error description and likely cause in predictions/error_analysis.csv (ten tiles selected here).",
              "- By hand: comparison with the SpaceNet literature; no external benchmark is claimed here."]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs_dir", type=Path, default=C.ROOT / "runs")
    ap.add_argument("--data_dir", type=Path, default=C.ROOT / "data")
    ap.add_argument("--random_data_dir", type=Path, default=C.ROOT / "data_random")
    ap.add_argument("--out_dir", type=Path, default=C.ROOT / "results" / "final")
    ap.add_argument("--seeds", type=int, nargs=3, default=list(C.TRAIN_SEEDS))
    ap.add_argument("--ablation_seeds", type=int, nargs="+", default=list(C.ABLATION_SEEDS),
                    help="seeds of the U-Net ablations (subset of --seeds), e.g. 42")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--allow_smoke", action="store_true",
                    help="PIPELINE TEST ONLY: accept smoke checkpoints; every output is stamped as a smoke test")
    a = ap.parse_args()
    if len(set(a.seeds)) != 3 or a.bootstrap != 1000:
        ap.error("The final protocol requires three distinct seeds and 1000 bootstrap resamples")
    if not a.ablation_seeds or len(set(a.ablation_seeds)) != len(a.ablation_seeds) or not set(a.ablation_seeds) <= set(a.seeds):
        ap.error("--ablation_seeds must be distinct and a subset of --seeds (ablations are matched to main/unet seeds)")
    global ALLOW_SMOKE
    ALLOW_SMOKE = a.allow_smoke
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
    # Preflight every checkpoint (9 main + ablations) before writing any report.
    runs = matrix("all", a.seeds, a.ablation_seeds)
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
        if (run.get("smoke_test") or arguments.get("limit") is not None) and not a.allow_smoke:
            raise ValueError(f"Smoke run cannot be evaluated as final: {path}")
        if settings is None:
            settings = common
        elif common != settings:
            raise ValueError(f"Training settings differ between experiments: {path}")
    # Error-analysis feasibility BEFORE the expensive loop (ground truth only).
    main_targets = [datasets["main"][i][1].numpy() for i in range(len(datasets["main"]))]
    _, _, candidates, fallback = error_analysis_candidates(main_targets)
    if fallback:
        print(f"WARNING: only {len(candidates)} test tiles have >= {MIN_LABELLED_PCT}% road/building pixels; "
              f"the error analysis will add {len(fallback)} less-labelled tile(s).", flush=True)
    # Write into a temporary sibling folder; it replaces the (empty) output folder only when complete.
    final_dir = a.out_dir
    work_dir = final_dir.parent / f".{final_dir.name}.partial"
    if work_dir.exists():
        shutil.rmtree(work_dir)  # leftover of an interrupted evaluation (written only by this script)
    a.out_dir = work_dir
    a.out_dir.mkdir(parents=True)
    (a.out_dir / "curves").mkdir()
    per_run, arrays, preview, reference_gt, seeds_of = [], {}, {}, {}, {}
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
        seeds_of.setdefault(key, []).append(seed)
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
    if sorted(a.ablation_seeds) != sorted(a.seeds):  # main/unet restricted to the ablation seeds
        group = frame[(frame.experiment == "main") & (frame.model == "unet") & frame.seed.isin(a.ablation_seeds)]
        row = {"experiment": "main_unet_matched", "model": "unet", "seeds": len(group)}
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
        # Ablations are compared with main/unet at the SAME seeds, so exactly one setting differs.
        common = [s for s in seeds_of[key_a] if s in seeds_of[key_b]]
        pick = lambda key: np.array([arrays[key][seeds_of[key].index(s)] for s in common])
        for row in paired_bootstrap(pick(key_a), pick(key_b), a.bootstrap, C.SEED, paired=same_tiles):
            differences.append({"A": key_a, "B": key_b, "seeds": " ".join(map(str, common)), **row})
    diffs = pd.DataFrame(differences)
    diffs.to_csv(a.out_dir / "paired_bootstrap.csv", index=False)
    reviewed = qualitative(datasets["main"], reference_gt["main"], preview, a.out_dir / "predictions")
    test_sizes = {key: len(ds) for key, ds in datasets.items()}
    write_report(summary, diffs, a.out_dir / "metrics.md", a.seeds, a.bootstrap, test_sizes,
                 a.ablation_seeds, a.allow_smoke)
    write_hyperparameters(a.out_dir / "hyperparameters.md")
    (a.out_dir / "evaluation.json").write_text(json.dumps({
        "protocol": C.PROTOCOL_VERSION, "seeds": a.seeds, "ablation_seeds": a.ablation_seeds,
        "bootstrap": a.bootstrap, "smoke_test": a.allow_smoke, "runs": len(runs),
        "error_analysis_tiles": [r["tile_id"] for r in reviewed],
        "training_settings": settings,
        "dataset": main_id, "random_dataset": random_id, "test_ids": datasets["main"].ids,
        "random_split_test_ids": datasets["random_split"].ids,
        "human_error_analysis": "pending", "external_evaluation": "pending", "demo_benchmark": "pending",
    }, indent=2) + "\n", encoding="utf-8")
    if final_dir.exists():
        final_dir.rmdir()  # checked empty at start
    work_dir.rename(final_dir)
    a.out_dir = final_dir
    print(f"evaluation written to {final_dir}", flush=True)


if __name__ == "__main__":
    main()
