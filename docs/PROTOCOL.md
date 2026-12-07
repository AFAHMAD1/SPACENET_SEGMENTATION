# Proposal alignment and completion checklist

The reference is the four-page course proposal, Proje_Oneri_Formu.pdf. It is not
redistributed here because its team table contains personal information. This
document records how its commitments map to the implementation. Availability of
code does not mean that the corresponding scientific experiment is complete.

| Proposal commitment | Implementation / evidence | Execution status (2026-12-07) |
|---|---|---|
| H1: >=500 tiles, ten visual mask checks, class distribution | build_dataset.py filters raw data, enforces count and writes overlays/distribution | Done: 558 tiles; 10 overlays of the current dataset in results/mask_check (+3 tiles without roads in results/mask_check/no_roads); data/class_distribution.csv |
| H2: geographical blocks, boundary buffer, coordinate verification | spatial_split.stratified_split: 1,000 m blocks, best of 2,000 seeded assignments by label statistics, one-sided 30 m buffer, adjacency check; split_assignments.csv and split_report.json in UTM 31N | Implemented; 558 tiles (392/85/81) |
| H2: preprocessing fitted on train only | build_dataset.py splits first, fits the percentile stretch on all 392 train tiles, saves stretch.json with their IDs | Implemented |
| H3: three architectures, three seeds, nine main runs | experiments.py --group main; seeds 42/43/44, distinct run directories | Done: 9 runs on Kaggle with logs and curves (results/final/curves) |
| H3: mean mIoU >=0.65, road IoU >=0.50, building IoU >=0.60 | evaluate.py compares three-seed means against targets | Measured: mIoU and building IoU met by all three; road IoU >=0.50 only by SegFormer (0.506; U-Net 0.492, DeepLabV3+ 0.489) |
| H4/Hp3: U-Net scratch and CE-only ablations | experiments.py --group ablations; each changes one training setting | Done: seed 42 each, compared with main U-Net seed 42 (Table 4) |
| H4/Hp2: random versus geographical allocation | random_ablation re-splits the block split's tiles fully at random 70/15/15 (seed 42); own stretch, own test set, unpaired bootstrap vs block-split U-Net | Done: seed 42, unpaired bootstrap (Table 4) |
| H5/Hp1: paired 1,000-sample bootstrap, 95% intervals | segmentation_metrics.py; evaluate.py reports every model-pair/class metric difference | Done: results/final/paired_bootstrap.csv |
| H5: seed mean +/- sample SD | evaluate.py, three seeds per experiment, ddof=1 | Done for main runs; ablations have one seed (no SD) |
| H5: error analysis on ten test images | evaluate.py generates ten selections and an editable error-analysis CSV | Done: ten tiles with figures, written descriptions and likely causes (error_analysis.csv; summary in REPORT_TABLES.md) |
| H5/Hp4: >=5 external images | evaluate_external.py: qualitative 4-panel figures for every image in data/external/ (no masks; best-validation seed per model); optional annotated mode reports descriptive mIoU drops | Done: 5 out-of-region images (Elazig x2, Istanbul, Madrid x2) + 2 Paris examples; Hp4 qualitatively assessed only (no labels); SegFormer detected more rooftops on 3 of 5 out-of-region images |
| H6: three-model CPU demo under ten seconds | app.py, demo_runtime.py, benchmark_demo.py | Done: mean 2.45 s, max 3.70 s per tile on the evaluation laptop CPU (demo_benchmark.json) |
| H6: open-source publication | GitHub repository AFAHMAD1/SPACENET_SEGMENTATION, branch main | Done: code and results pushed to main |

## Fixed experimental choices

- Class mapping, road-width approximation, coverage >=98%, no-data <=50%, encoders,
  augmentation, loss and optimizer settings follow the proposal.
- The maximum training budget is 100 epochs and patience is ten. The best
  validation mIoU selects the checkpoint, never the test score.
- The proposal specifies split seed 42 and three training seeds but no seed list;
  training seeds are fixed here to 42, 43 and 44.
- Geographic split (protocol "proposal-v2"; block size, buffer and search are
  implementation choices, not numbers given in the proposal):

  Split procedure (fixed before any model was trained; label statistics only):

  1. Eligible tiles are grouped into 1,000 m grid blocks in UTM 31N (EPSG:32631),
     keyed by tile centre. Blocks are never divided between splits.
  2. 2,000 random assignments are generated with numpy RandomState(42). Each trial
     shuffles the blocks and fills train, then validation, then test up to 70% /
     85% / 100% of the tiles ("scattered" layout).
  3. One-sided 30 m buffer: whenever tiles of different sets are within 30 m of
     each other (footprint distance; touching counts), only one tile is removed -
     the train tile for train vs validation/test, the validation tile for
     validation vs test. This repeats until no validation/test tile is within 30 m
     of a train tile and no test tile is within 30 m of a validation tile.
  4. A trial is valid only if >= 500 tiles remain, every split is non-empty and
     the adjacency check finds no cross-split pair within 30 m.
  5. Each valid trial is scored, in percentage points, with
     score = sum_s |100 n_s/N - 100 t_s| + sum_s sum_c |p_(s,c) - p_c|,
     where t = (70, 15, 15), n_s = tiles in split s, N = kept tiles, p_(s,c) = pixel
     share of class c (land, road, building) in split s and p_c = its share over
     all kept tiles. The lowest score wins (ties: earliest trial). Only label
     statistics enter the score; no model was trained or evaluated to choose it.
  6. The 8-bit stretch (2nd/98th percentile per band, no-data ignored) is fitted on
     every pixel of the train tiles only and applied unchanged to validation/test.

  The chosen assignment keeps 558 of 617 eligible tiles: 392 / 85 / 81
  (70.3 / 15.2 / 14.5%), 59 buffer tiles (listed as "buffer" in data/splits.csv,
  no images). The alternatives that were compared (band split, two-sided buffer,
  compact regions, 500-1,000 m blocks) are kept in results/split_options/
  (stratified_comparison.csv plus one map per option) as the record of that choice.

  An earlier version assigned blocks in east-west bands with a two-sided buffer;
  it put validation/test in low-density areas (validation road/building 2.7/2.8%
  vs train 6.5/8.3%). It was replaced by the procedure above before training.
- Bounds are transformed to EPSG:32631 before intersection/distance calculations.
  Axis-aligned bounding boxes are conservative for rotated footprints.
- The >=500-tile target is enforced AFTER boundary removal. If it fails, inspect
  the geography and choose the block size before any model comparison. Approximate
  70/15/15 fractions and the dropped tile count must be reported as observed;
  the old 432/93/92 counts must not be copied into the final report.
- Fit the 2–98 percentiles on every pixel of the training tiles only (exact
  per-band histogram), never on validation or test tiles.
  A changed split requires rebuilding RGB PNGs, not just replacing splits.csv.
- The random allocation ablation uses exactly the tiles of the block split,
  re-split fully at random 70/15/15 with seed 42. Its stretch is fitted on its
  own training tiles and it is scored on its own random test set (the spatial
  test set is not reused). Neighbouring tiles therefore straddle train and test,
  which is the leakage Hp2 measures. Comparison with block-split U-Net uses an
  independent tile bootstrap because the test sets differ.
- Training augmentation: every DataLoader worker, every epoch, reseeds the
  albumentations pipeline from torch.initial_seed(), so workers never repeat each
  other's crops/flips and the same seed reproduces the same batches.
- Each ablation uses seed 42 only (config.ABLATION_SEEDS) and is compared with
  main U-Net seed 42: 12 total runs = 3 architectures x 3 seeds + 3 ablations x 1 seed.
  Ablation results therefore have no seed SD.

## Statistical interpretation

Metrics pool valid pixel counts into confusion matrices; mIoU averages classes
with defined unions. IoU, Dice, precision and recall are class specific.
Background-dominated pixel accuracy is secondary. Bootstrap samples test tiles
with replacement, uses identical indices in both runs and across all seeds, and
recomputes mean seed-wise pooled-matrix metrics for each resample. It does not
treat pixels as independent observations. CIs are conditional on the trained
seeds; seed variability is reported separately. Tile bootstrap does not remove
all spatial dependence inside the test region, and intervals are unadjusted for
multiple comparisons. A CI containing zero cannot establish model equivalence.

The default external test is qualitative: unlabelled non-Paris images at a
comparable resolution, predicted at full size by the best-validation seed of
each model. It cannot establish quantitative generalization. The optional
annotated mode needs comparable annotation rules and the centre-crop protocol. The external mIoU drop is
descriptive; do not claim transformer superiority without supporting evidence.

## Preliminary work versus final evidence

The proposal explicitly labels random-split trials as feasibility work and
requires retraining. Historical CSVs and figures are preserved under
results/preliminary, their split under data/preliminary, and their original
description under docs/preliminary_results.md. No historical metric is relabelled
as a geographical result. New runs record dataset identity, settings, package
versions and whether --limit made them a smoke test. Evaluation rejects smoke
checkpoints, different dataset manifests, mismatched test IDs or ground truth.

The hypotheses are questions to test, not requirements to make the results match.
In particular, an observed DeepLabV3+ advantage on roads would not be a code/form
contradiction, and a small non-significant mIoU difference would not prove a tie.
