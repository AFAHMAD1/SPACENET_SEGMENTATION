# Validation

State on 2026-12-07 (main branch). What has been run, where, and what the checks do
and do not certify.

## Unit tests

All 26 tests pass:

```powershell
python -m unittest discover -s tests -v
```

Run locally on Windows 11, Python 3.12.10, CPU, in the project virtual environment.
Coverage:

- Whole-block assignment, deterministic splits, one-sided buffer removal, cross-split
  distances, invalid coordinates and duplicate tile rejection; the experiment matrix
  (12 runs by default: 9 main + 3 U-Net ablations with seed 42).
- Random-ablation test identity, matched train/validation counts and the
  intentional presence of geographical neighbours.
- A 600-tile synthetic TIFF/GeoJSON build, real rasterization, train-only
  percentile fitting with deliberately extreme held-out intensities, both
  prepared datasets, rejection of a modified split manifest, image/mask checksum
  verification and dataset sealing.
- Ignored pixels, class metrics, exactly zero paired intervals for identical
  predictions, direction reversal and invalid bootstrap shapes.
- Forward passes through U-Net, DeepLabV3+ and SegFormer, ignored-loss pixels,
  one actual U-Net optimizer epoch, checkpoint reload, smoke-run rejection and
  existing-run protection. The short training uses 64px crops to keep it cheap.
- Full report orchestration for 18 synthetic runs (ablations with three seeds) and
  for the default 12 runs (ablations with seed 42 only), 1,000-resample paired
  comparisons, ten review images, REPORT_TABLES.md generation and an external
  workflow with five synthetic annotated images. Cheap deterministic models are used
  in report tests; their metrics are not scientific results.
- Gradio interface construction without loading real checkpoints, and shared
  sliding-window inference with padding, overlap and original-size restoration.

## Training (done)

All 12 proposal runs were trained on Kaggle GPUs with notebooks/03_train_kaggle_main.ipynb
(9 runs: U-Net, DeepLabV3+, SegFormer x seeds 42/43/44) and
notebooks/03_train_kaggle_ablations.ipynb (3 U-Net runs, seed 42: scratch encoder,
CE-only loss, random split). Every run.json records the same settings (100 epochs
maximum, batch 8, AdamW lr 3e-4, weight decay 1e-4, patience 10, 2 DataLoader workers),
device cuda, no smoke test, and the dataset manifest it was trained on. Every log ends
with early stopping. Kaggle environment (from environment.txt): Python 3.13.16,
torch 2.11.0+cu130, torchvision 0.26.0+cu130, segmentation-models-pytorch 0.5.0,
timm 1.0.30, albumentations 2.0.8.

## Evaluation (done)

`python scripts/run_all_eval.py` was run locally on CPU on the 12 real checkpoints
(see results/run_all_eval.log): all checkpoints verified as protocol proposal-v2 and
matching the dataset manifest, then evaluate.py, evaluate_external.py,
benchmark_demo.py and report_tables.py. results/REPORT_TABLES.md holds every report
table. CPU inference for Table 5 was measured with src/cpu_benchmark.py on AC power,
Windows power mode Best performance, 3 repeats (results/final/cpu_timing.json).

An end-to-end check on a 215-tile raw subset in a temporary folder (filter, masks,
block split, train-only stretch, both datasets, 12 one-epoch CPU runs, evaluation,
external figures, report tables, demo) passed on 2026-12-07; it used reduced split
settings because the subset is small, and its numbers are not results.

## Local environment

| Package | Version |
|---|---|
| Python | 3.12.10 |
| torch | 2.14.1 (CPU) |
| torchvision | 0.29.1 |
| segmentation-models-pytorch | 0.5.0 |
| albumentations | 2.0.8 |
| numpy | 2.5.3 |
| pandas | 3.0.6 |
| rasterio | 1.5.2 |
| geopandas | 1.2.0 |
| gradio | 6.30.0 |

## Not certified

- Hp4 (generalization outside Paris) is qualitatively assessed only (no labels); SegFormer detected more rooftops on 3 of 5 out-of-region images.
  No performance drop can be measured without labels.
- The written error analysis (results/final/predictions/error_analysis.csv) is done
  by hand and is not checked by any test.
- CPU timings are specific to the evaluation laptop (Intel Core i7-1165G7).
