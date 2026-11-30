# Proposal alignment and completion checklist

The reference is the four-page course proposal, Proje_Oneri_Formu.pdf. It is not
redistributed here because its team table contains personal information. This
document records how its commitments map to the implementation. Availability of
code does not mean that the corresponding scientific experiment is complete.

| Proposal commitment | Implementation / evidence | Execution status |
|---|---|---|
| H1: >=500 tiles, ten visual mask checks, class distribution | build_dataset.py filters raw data, enforces count and writes overlays/distribution | Must rebuild and inspect |
| H2: geographical blocks, boundary buffer, coordinate verification | spatial_split.py; split_assignments.csv and split_report.json in metric UTM 31N | Implemented; real-data split pending |
| H2: preprocessing fitted on train only | build_dataset.py splits first, fits percentile stretch on train IDs, saves stretch.json | Implemented; real-data fit pending |
| H3: three architectures, three seeds, nine main runs | experiments.py --group main; seeds 42/43/44, distinct run directories | Training pending |
| H3: mean mIoU >=0.65, road IoU >=0.50, building IoU >=0.60 | evaluate.py compares three-seed means against targets | Not yet measured |
| H4/Hp3: U-Net scratch and CE-only ablations | experiments.py --group ablations; each changes one training setting | Training pending |
| H4/Hp2: random versus geographical allocation | random_ablation retains the spatial test set and train/val counts, randomizes remaining candidates | Preparation/training pending |
| H5/Hp1: paired 1,000-sample bootstrap, 95% intervals | segmentation_metrics.py; evaluate.py reports every model-pair/class metric difference | Real-data statistics pending |
| H5: seed mean +/- sample SD | evaluate.py, three seeds per experiment, ddof=1 | Real-data statistics pending |
| H5: error analysis on ten test images | evaluate.py generates ten selections and an editable error-analysis CSV | Human review pending |
| H5/Hp4: >=5 external images | evaluate_external.py requires annotated non-Paris images and reports descriptive mIoU drops | External data and review pending |
| H6: three-model CPU demo under ten seconds | app.py, demo_runtime.py, benchmark_demo.py | Target-machine benchmark pending |
| H6: open-source publication | Existing Git repository; branch changes prepared locally | Publication of this branch not performed |

## Fixed experimental choices

- Class mapping, road-width approximation, coverage >=98%, no-data <=50%, encoders,
  augmentation, loss and optimizer settings follow the proposal.
- The maximum training budget is 100 epochs and patience is ten. The best
  validation mIoU selects the checkpoint, never the test score.
- The proposal specifies split seed 42 and three training seeds but no seed list;
  training seeds are fixed here to 42, 43 and 44.
- A 1,000 m grid and 30 m cross-split footprint-distance buffer are implementation
  choices. Both sides lose boundary tiles. Whole blocks are assigned using an
  ordering of their grid coordinates; the orientation is chosen by population
  balance and retained count only. No labels or model scores inform it.
- Bounds are transformed to EPSG:32631 before intersection/distance calculations.
  Axis-aligned bounding boxes are conservative for rotated footprints.
- The >=500-tile target is enforced AFTER boundary removal. If it fails, inspect
  the geography and choose the block size before any model comparison. Approximate
  70/15/15 fractions and the dropped tile count must be reported as observed;
  the old 432/93/92 counts must not be copied into the final report.
- Fit the 2–98 percentiles on at most 100 randomly sampled training tiles only.
  A changed split requires rebuilding RGB PNGs, not just replacing splits.csv.
- The random allocation ablation preserves the spatial test set and sample sizes
  to permit paired evaluation. It uses all remaining eligible tiles, including
  spatial-buffer tiles, so neighbours may enter training. Its train-fitted stretch
  changes with its train set. This operational definition must accompany Hp2;
  it does not estimate performance on an independently random test population.
- Each ablation uses all three training seeds as well, for 18 total runs.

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

External images need comparable resolution, annotation rules, a documented
non-Paris region and the same centre-crop protocol. Five unlabelled screenshots
cannot establish quantitative generalization. The external mIoU drop is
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
