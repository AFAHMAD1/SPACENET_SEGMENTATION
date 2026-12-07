"""Collect every table the course report needs into ONE Markdown file.

Reads only files written by evaluate.py, evaluate_external.py and benchmark_demo.py (no metric is
recomputed here), so the tables always match the CSVs they came from.

    python src/report_tables.py                      # results/final + results/external -> results/REPORT_TABLES.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

MODEL_NAMES = {"unet": "U-Net (ResNet-34)", "deeplabv3plus": "DeepLabV3+ (ResNet-34)", "segformer": "SegFormer (MiT-B1)"}
CLASSES = ("land", "road", "building")
ABLATIONS = {"scratch": "No ImageNet pretraining (scratch encoder)", "ce_only": "Cross-entropy only (no Dice)",
             "random_split": "Fully random 70/15/15 split (own test set)"}

# Recurring error patterns from the hand-written review of the ten error-analysis tiles
# (results/final/predictions/error_analysis.csv); tile numbers refer to AOI_3_Paris_img<N>.
ERROR_PATTERNS = [
    "**Roads hidden by trees and shadows.** Labelled roads under canopy or in tree shadow are missed or cut off "
    "(img1845: no model finds the road; img1615: only U-Net finds a short segment; img1474: forest road broken "
    "where trees cover it).",
    "**Label definition.** SpaceNet labels parking-lot aisles (img164) and a corridor along a railway line (img69) as "
    "road. Models are penalised for imagery that does not look like a street; on img164 SegFormer reproduces the "
    "aisle pattern best.",
    "**Shadows and off-nadir lean in dense urban areas.** Tall buildings cast shadows that hide streets, and roofs "
    "lean away from the ground-footprint labels, so building masks are shifted and spill into shadows "
    "(img1174, img1129). All three models fail in a similar way here.",
    "**Very bright white roofs missed.** Bright industrial roofs saturate after the 2-98% stretch and lose texture, "
    "leaving holes in the building masks (img1879; DeepLabV3+ misses most of one roof).",
    "**False roads on driveways, parking areas and shadows.** Paved surfaces next to roads and dark shadow strips "
    "are predicted as road (img1315: U-Net and DeepLabV3+ add a false branch, SegFormer is cleanest; img1879, img1174).",
    "**Per-tile mIoU is unstable on sparse tiles.** With few labelled pixels one missed road decides the score "
    "(img1845: 0.466 for all three models comes from land alone, road IoU 0; img44: roads on the no-data border and "
    "an unpaved track). Model rankings should be read from the test-set metrics, not from single tiles.",
]


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def ms(row, metric, digits=4):
    mean, sd = row[f"{metric}_mean"], row[f"{metric}_std"]
    if not np.isfinite(sd):
        return f"{mean:.{digits}f} (1 seed)"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def rel(path):
    """Repository-relative path for the report (absolute paths only outside the repository)."""
    path = Path(path).resolve()
    try:
        return path.relative_to(C.ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def ci(r):
    return f"{r.delta:+.4f} [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}]"


def build(final, external, out):
    summary = pd.read_csv(final / "summary.csv")
    per_run = pd.read_csv(final / "per_run.csv")
    diffs = pd.read_csv(final / "paired_bootstrap.csv")
    evaluation = json.loads((final / "evaluation.json").read_text(encoding="utf-8"))
    smoke = bool(evaluation.get("smoke_test"))
    main = summary[summary.experiment == "main"].set_index("model").loc[[m for m in MODEL_NAMES if m in set(summary.model)]]
    seeds, ablation_seeds = evaluation["seeds"], evaluation.get("ablation_seeds", evaluation["seeds"])
    L = ["# Report tables", ""]
    if smoke:
        L += ["> **SMOKE TEST - NOT RESULTS.** Generated from 1-epoch pipeline-test checkpoints. "
              "No number below is a finding.", ""]
    L += [f"Generated from `{rel(final)}` (protocol {evaluation['protocol']}). "
          f"Main runs: 3 models × seeds {seeds}. Ablations: U-Net, seeds {ablation_seeds}. "
          f"Test set: {len(evaluation['test_ids'])} tiles (geographical block split); random-split ablation: "
          f"{len(evaluation['random_split_test_ids'])} tiles (its own test set). Mean ± SD over seeds (ddof = 1). "
          f"95% CIs: {evaluation['bootstrap']} tile-bootstrap resamples, percentile method.", ""]

    # 1. Main comparison
    L += ["## Table 1. Main comparison (test set, mean ± SD over seeds)", ""]
    L += table(["Model", "Seeds", "mIoU", "Mean Dice", "Pixel accuracy", "IoU land", "IoU road", "IoU building", "Targets met*"],
               [[MODEL_NAMES[m], int(r.seeds), ms(r, "mIoU"), ms(r, "mean_Dice"), ms(r, "pixel_acc"),
                 ms(r, "IoU_land"), ms(r, "IoU_road"), ms(r, "IoU_building"), "yes" if r.targets_met else "no"]
                for m, r in main.iterrows()])
    L += ["", "*Proposal targets: mean mIoU ≥ 0.65, road IoU ≥ 0.50, building IoU ≥ 0.60. "
          "Pixel accuracy is dominated by land and is secondary.", ""]

    # 2. Per-class metrics
    L += ["## Table 2. Per-class metrics (test set, mean ± SD over seeds)", ""]
    rows = []
    for m, r in main.iterrows():
        for c in CLASSES:
            rows.append([MODEL_NAMES[m], c, ms(r, f"IoU_{c}"), ms(r, f"Dice_{c}"), ms(r, f"Precision_{c}"), ms(r, f"Recall_{c}")])
    L += table(["Model", "Class", "IoU", "Dice (F1)", "Precision", "Recall"], rows) + [""]

    # 3. Significance tests between models
    L += ["## Table 3. Pairwise model comparisons (paired tile bootstrap, same test tiles)", "",
          "Difference = A − B, averaged over the seeds; significant when the 95% CI excludes 0. "
          "Unadjusted for multiple comparisons; a CI containing 0 does not show equivalence.", ""]
    rows = []
    model_pairs = diffs[diffs.A.str.startswith("main/") & diffs.B.str.startswith("main/")]
    for (a, b), group in model_pairs.groupby(["A", "B"], sort=False):
        g = group.set_index("metric")
        for metric in ("mIoU", "IoU_land", "IoU_road", "IoU_building"):
            r = g.loc[metric]
            rows.append([MODEL_NAMES[a.split("/")[1]], MODEL_NAMES[b.split("/")[1]], metric, ci(r),
                         "**yes**" if r.significant else "no"])
    L += table(["A", "B", "Metric", "Difference [95% CI]", "Significant"], rows) + [""]

    # 4. Ablations
    L += ["## Table 4. U-Net ablations (each changes one setting; compared with main U-Net at the same seeds)", ""]
    matched = summary[summary.experiment == "main_unet_matched"]
    reference = matched.iloc[0] if len(matched) else summary[(summary.experiment == "main") & (summary.model == "unet")].iloc[0]
    ref_seeds = ", ".join(map(str, ablation_seeds)) if len(matched) else ", ".join(map(str, seeds))
    ref_label = f"Main U-Net (seed{'s' if ',' in ref_seeds else ''} {ref_seeds})"
    rows = [[ref_label, int(reference.seeds), ms(reference, "mIoU"), ms(reference, "IoU_road"),
             ms(reference, "IoU_building"), "-", "-", "-", "-"]]
    for variant, label in ABLATIONS.items():
        s = summary[summary.experiment == variant]
        if not len(s):
            continue
        s = s.iloc[0]
        d = diffs[(diffs.A == f"{variant}/unet") & (diffs.metric == "mIoU")].iloc[0]
        dr = diffs[(diffs.A == f"{variant}/unet") & (diffs.metric == "IoU_road")].iloc[0]
        rows.append([label, int(s.seeds), ms(s, "mIoU"), ms(s, "IoU_road"), ms(s, "IoU_building"),
                     ci(d),
                     ci(dr) + (" **(sig.)**" if dr.significant else ""),
                     "**yes**" if d.significant else "no", d.design])
    L += table(["Variant", "Seeds", "mIoU", "IoU road", "IoU building", "Δ mIoU vs main U-Net [95% CI]",
                "Δ road IoU vs main U-Net [95% CI]", "Δ mIoU significant", "Bootstrap"], rows)
    L += ["", "The random-split ablation is scored on its own random test set, so its comparison resamples "
          "both test sets independently (not paired); a higher score is expected if neighbouring tiles leak "
          "between sets.", ""]

    # 5. Efficiency
    L += ["## Table 5. Efficiency", ""]
    timing_file = final / "cpu_timing.json"
    timing = json.loads(timing_file.read_text(encoding="utf-8")) if timing_file.exists() else None
    rows = []
    for m, r in main.iterrows():
        runs = per_run[(per_run.experiment == "main") & (per_run.model == m)]
        if timing:
            t = timing["models"][m]
            cpu = f"{t['cpu_ms_mean']:.0f} ± {t['cpu_ms_sd']:.0f}"
        else:
            cpu = ms(r, "cpu_ms_per_image", 0)
        rows.append([MODEL_NAMES[m], f"{r.params_M_mean:.2f}", cpu,
                     ms(r, "train_time_min", 1), f"{runs.epochs_run.mean():.0f}", f"{runs.best_epoch.mean():.0f}",
                     ", ".join(sorted(set(runs.train_device)))])
    L += table(["Model", "Parameters (M)", "CPU inference, ms per 512² crop", "Training time, min",
                "Epochs run (mean)", "Best epoch (mean)", "Training device"], rows)
    bench = final / "demo_benchmark.json"
    if bench.exists():
        b = json.loads(bench.read_text(encoding="utf-8"))
        sel = ", ".join(f"{MODEL_NAMES[k]} seed {v['seed']}" for k, v in b["checkpoint_selection"].items())
        L += ["", f"Demo (all three models on one test tile, CPU `{b['cpu']}`, {len(b['timings'])} tiles after warm-up): "
              f"mean {b['mean_seconds']:.2f} s, max {b['max_seconds']:.2f} s; under 10 s on every tile: "
              f"{'yes' if b['under_10_seconds_all_measured_tiles'] else 'no'}. Checkpoints (best validation mIoU): {sel}."]
    L += ["", "Training time is the sum of epoch times (training + validation)."]
    if timing:
        L += [f"CPU inference: {timing['repeats']} repeats on `{timing['cpu']}` ({timing['torch_threads']} torch threads, "
              f"{timing['measured_at']}), best-validation checkpoint per model; each repeat = mean of 15 single "
              f"512 × 512 forward passes after 2 warm-up passes; mean ± SD over repeats. Machine state: {timing['note']}"]
    else:
        L += ["CPU inference: mean of 15 single-crop forward passes after warm-up, on the evaluation machine "
              "(single measurement per run; SD is over seeds)."]
    L += [""]

    # 6. Hyperparameters
    hp = (final / "hyperparameters.md").read_text(encoding="utf-8").splitlines()
    L += ["## Table 6. Training hyperparameters", ""] + [l for l in hp if not l.startswith("# ")] + [""]

    # Error analysis summary (only once the hand-written review exists)
    ea = final / "predictions" / "error_analysis.csv"
    reviewed_text = ea.exists() and pd.read_csv(ea).error_description.fillna("").str.strip().ne("").any()
    if reviewed_text:
        L += ["## Error analysis (ten test tiles)", "",
              "Recurring patterns from the visual review of the ten selected test tiles (selection and per-tile "
              "descriptions in Appendix B):", ""] + [f"- {s}" for s in ERROR_PATTERNS] + [""]

    # Appendix A: every run
    L += ["## Appendix A. Every run (test set)", ""]
    L += table(["Experiment", "Model", "Seed", "mIoU", "IoU land", "IoU road", "IoU building", "Val mIoU (best)",
                "Best epoch", "Epochs", "Train min"],
               [[r.experiment, r.model, r.seed, f"{r.mIoU:.4f}", f"{r.IoU_land:.4f}", f"{r.IoU_road:.4f}",
                 f"{r.IoU_building:.4f}", f"{r.val_mIoU:.4f}", r.best_epoch, r.epochs_run, f"{r.train_time_min:.1f}"]
                for r in per_run.itertuples()]) + [""]

    # Appendix B: error analysis selection
    ea = final / "predictions" / "error_analysis.csv"
    if ea.exists():
        e = pd.read_csv(ea)
        L += ["## Appendix B. Test tiles selected for error analysis", "",
              f"{len(e)} tiles with ≥ 2% road/building pixels; figures in `predictions/`. "
              "The error description and likely cause columns are filled in by hand in error_analysis.csv.", ""]
        L += table(["Tile", "Why selected", "Road %", "Building %"] + [f"mIoU {MODEL_NAMES[m].split(' ')[0]}" for m in MODEL_NAMES]
                   + ["Reviewed"],
                   [[r.tile_id, r.selection_reason, f"{r.road_pct:.1f}", f"{r.building_pct:.1f}",
                     *[f"{getattr(r, 'mIoU_' + m):.3f}" for m in MODEL_NAMES], "yes" if r.reviewed else "no"]
                    for r in e.itertuples()]) + [""]
        if reviewed_text:
            clean = lambda s: str(s).replace("|", "/").strip() if pd.notna(s) else ""
            L += ["Hand-written review (error_analysis.csv):", ""]
            L += table(["Tile", "Error description", "Likely cause"],
                       [[r.tile_id, clean(r.error_description), clean(r.likely_cause)] for r in e.itertuples()]) + [""]

    # Appendix C: external qualitative test
    q = external / "qualitative" / "qualitative.json"
    if q.exists():
        x = json.loads(q.read_text(encoding="utf-8"))
        L += ["## Appendix C. Out-of-region qualitative test (no labels, no accuracy claimed)", "",
              f"Source: {x['region']}. Predicted pixel shares at full resolution; figures in "
              f"`{rel(external / 'qualitative')}`.", ""]
        L += table(["Image", "Location", "Size (px)"] + [f"{MODEL_NAMES[m].split(' ')[0]} road / building %" for m in MODEL_NAMES],
                   [[r["image"], r.get("location", "not documented") + (" (training city)" if r.get("same_city_as_training") else ""),
                     "×".join(map(str, r["size_px"])) if "size_px" in r else "-",
                     *[f"{r['predicted_share_pct'][m]['road']:.1f} / {r['predicted_share_pct'][m]['building']:.1f}"
                       for m in MODEL_NAMES]] for r in x["images"]]) + [""]
        same = [r["image"] for r in x["images"] if r.get("same_city_as_training")]
        outside = sorted({r.get("location", "?") for r in x["images"] if not r.get("same_city_as_training")})
        L += [f"Out-of-region images: {len(x['images']) - len(same)} ({', '.join(outside)}); the proposal "
              "(Hedef 5) asks for at least 5."]
        out_rows = [r for r in x["images"] if not r.get("same_city_as_training")]
        share = lambda r, m: r["predicted_share_pct"][m]["building"]
        cnn = ("unet", "deeplabv3plus")
        large = [r for r in out_rows if share(r, "segformer") >= 3 * max(share(r, m) for m in cnn)]
        higher = [r for r in out_rows if share(r, "segformer") > max(share(r, m) for m in cnn)]
        if out_rows and "segformer" in out_rows[0]["predicted_share_pct"]:
            L += [f"Hp4: qualitatively assessed only (no labels); SegFormer detected more rooftops on {len(large)} of "
                  f"{len(out_rows)} out-of-region images ({', '.join(r['image'] for r in large)}: SegFormer building share "
                  f"at least three times that of both CNNs). Its building share was higher than both CNNs on "
                  f"{len(higher)} of {len(out_rows)} images, but without labels this cannot be scored as accuracy."]
        if same:
            L += [f"Extra examples from Paris, the training city (SpaceNet AOI_3_Paris), not counted as out-of-region: "
                  f"{', '.join(same)}; their exact position relative to the training tiles is not documented."]
        L += ["Figures are kept locally and not in the repository because they contain Google Maps imagery.", ""]
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final_dir", type=Path, default=C.ROOT / "results" / "final")
    ap.add_argument("--external_dir", type=Path, default=C.ROOT / "results" / "external")
    ap.add_argument("--out", type=Path, default=C.ROOT / "results" / "REPORT_TABLES.md")
    a = ap.parse_args()
    print(build(a.final_dir, a.external_dir, a.out))
