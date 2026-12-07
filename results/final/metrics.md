# Proposal-protocol evaluation

Main seeds: [42, 43, 44]. Ablation seeds: [42] (ablations are compared with main/unet at the same seeds). Tile bootstrap: 1000 resamples, percentile 95% CIs.
Seed standard deviation uses ddof=1. Differences are A minus B.
CIs resample tiles conditional on these trained seeds; residual spatial correlation may remain.
They are unadjusted for multiple comparisons; absence of significance does not establish equivalence.

| Experiment | Model | Seeds | mIoU mean +/- SD | Road IoU | Building IoU | Train time, min | Targets met* |
|---|---|---|---|---|---|---|---|
| main | unet | 3 | 0.6891 +/- 0.0095 | 0.4921 | 0.6486 | 13.7 +/- 3.6 | False |
| main | deeplabv3plus | 3 | 0.6811 +/- 0.0154 | 0.4885 | 0.6302 | 9.9 +/- 6.1 | False |
| main | segformer | 3 | 0.6987 +/- 0.0041 | 0.5055 | 0.6620 | 13.8 +/- 3.8 | True |
| scratch | unet | 1 | 0.6284 (1 seed) | 0.4411 | 0.5316 | 12.8 (1 seed) | False |
| ce_only | unet | 1 | 0.6546 (1 seed) | 0.4673 | 0.5807 | 4.9 (1 seed) | False |
| random_split | unet | 1 | 0.7286 (1 seed) | 0.5566 | 0.6806 | 14.1 (1 seed) | True |
| main_unet_matched | unet | 1 | 0.6782 (1 seed) | 0.4759 | 0.6342 | 11.0 (1 seed) | False |

*Targets: mean mIoU >=0.65, road IoU >=0.50, building IoU >=0.60.
Training time is the sum of per-epoch times (training plus validation) on the device recorded in per_run.csv.
All per-class IoU/Dice/precision/recall, seed SDs and CPU timings are in summary.csv and per_run.csv.
The training settings are listed in hyperparameters.md.

## Paired mIoU differences (same test tiles)

| A | B | Difference | 95% CI | Excludes zero |
|---|---|---|---|---|
| main/unet | main/deeplabv3plus | 0.0080 | [-0.0015, 0.0197] | False |
| main/unet | main/segformer | -0.0096 | [-0.0209, 0.0027] | False |
| main/deeplabv3plus | main/segformer | -0.0176 | [-0.0328, -0.0048] | True |
| scratch/unet | main/unet | -0.0498 | [-0.0732, -0.0279] | True |
| ce_only/unet | main/unet | -0.0235 | [-0.0476, -0.0025] | True |

## Hp2: random split versus geographical block split (U-Net, same seeds)

| Split | Test tiles | mIoU mean +/- SD | IoU land | IoU road | IoU building |
|---|---|---|---|---|---|
| Geographical blocks | 81 | 0.6782 (1 seed) | 0.9244 | 0.4759 | 0.6342 |
| Fully random 70/15/15 | 83 | 0.7286 (1 seed) | 0.9487 | 0.5566 | 0.6806 |

Random minus block mIoU: 0.0505, 95% CI [0.0135, 0.0861], excludes zero: True (independent bootstrap).
Both splits use the same tiles. The random split has its OWN random test set and its stretch is fitted on its own training tiles, so the two scores are measured on DIFFERENT test tiles: the CI resamples each test set independently (not paired). A higher random-split score is expected if neighbouring tiles leak between sets; it is not by itself proof of leakage.

## Status (updated 2026-12-07)
- Done: external qualitative test, 5 out-of-region images (Elazig x2, Istanbul, Madrid x2) plus 2 Paris examples;
  numbers in results/external/qualitative/qualitative.json (figures kept locally: they contain Google Maps imagery).
- Done: three-model CPU demo latency in demo_benchmark.json (under 10 s on every measured tile).
- Done: repeated CPU inference timing (3 repeats, mean +/- SD) in cpu_timing.json.
- Done (by hand): error description and likely cause for the ten tiles in predictions/error_analysis.csv
  (patterns summarised in results/REPORT_TABLES.md, section "Error analysis").
- Pending (by hand): comparison with the SpaceNet literature; no external benchmark is claimed here.
