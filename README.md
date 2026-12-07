# SpaceNet Paris: building, road and land segmentation

Comparison of U-Net, DeepLabV3+ and SegFormer under the protocol in the course
project proposal, *Derin Öğrenme ile Uydu Görüntülerinde Bina, Yol ve Arazi
Segmentasyonu*. Code is provided for preparation, training, ablations, evaluation
and a Gradio demo.

**Status: all 12 runs trained (Kaggle GPU) and evaluated.** Every table of the report,
with confidence intervals, is in [results/REPORT_TABLES.md](results/REPORT_TABLES.md);
the protocol and completion checklist is in [docs/PROTOCOL.md](docs/PROTOCOL.md).

### Results summary

Test set: 81 tiles of the geographical block split. Main runs: mean ± SD over seeds
42/43/44. Ablations: U-Net, seed 42, compared with main U-Net seed 42.
95% CIs: 1,000-resample tile bootstrap (paired; unpaired for the random split).

| Model | Params (M) | mIoU | Road IoU | Building IoU | Proposal targets* |
|---|---|---|---|---|---|
| U-Net (ResNet-34) | 24.4 | 0.689 ± 0.010 | 0.492 ± 0.016 | 0.649 ± 0.014 | road IoU missed |
| DeepLabV3+ (ResNet-34) | 22.4 | 0.681 ± 0.015 | 0.489 ± 0.016 | 0.630 ± 0.025 | road IoU missed |
| SegFormer (MiT-B1) | 13.7 | 0.699 ± 0.004 | 0.506 ± 0.006 | 0.662 ± 0.015 | all met |

*mIoU ≥ 0.65, road IoU ≥ 0.50, building IoU ≥ 0.60.

| U-Net ablation (seed 42) | mIoU | Δ mIoU vs main U-Net seed 42 (0.678) [95% CI] |
|---|---|---|
| No ImageNet pretraining | 0.628 | −0.050 [−0.073, −0.028] |
| Cross-entropy only (no Dice) | 0.655 | −0.024 [−0.048, −0.003] |
| Fully random 70/15/15 split (own test set) | 0.729 | +0.050 [+0.014, +0.086] |

| Hypothesis | Verdict |
|---|---|
| Hp1: U-Net best on roads; SegFormer similar mIoU with fewer parameters | Partly. No road advantage for U-Net (SegFormer highest; differences not significant). SegFormer has the fewest parameters and the highest mIoU: +0.010 vs U-Net (n.s.), +0.018 vs DeepLabV3+ (significant). |
| Hp2: random split gives a higher test mIoU | Supported: +0.050 [+0.014, +0.086] (one seed, different test sets). |
| Hp3: pretraining and CE + Dice help, especially on roads | Partly. Pretraining: road IoU +0.035, significant. Dice: road IoU +0.009, n.s. (mIoU +0.024 and building IoU +0.053 significant). |
| Hp4: SegFormer generalizes better outside Paris | Qualitatively assessed only (no labels); SegFormer detected more rooftops on 3 of 5 out-of-region images (Elazig, Istanbul, Madrid; see REPORT_TABLES.md Appendix C). |

### Error analysis

Ten test tiles were reviewed by eye (figures in results/final/predictions/, descriptions in
error_analysis.csv, summary in REPORT_TABLES.md). Recurring patterns:

- Roads hidden by trees and shadows are missed or cut off.
- Label definition: SpaceNet labels parking-lot aisles and a railway corridor as road.
- In dense urban areas, shadows hide streets and off-nadir lean shifts roofs away from the
  ground-footprint labels.
- Very bright white roofs saturate after the stretch and are partly missed.
- False roads appear on driveways, parking areas and shadow strips.
- Per-tile mIoU is unstable on sparse tiles (one missed road decides the score), so model
  rankings come from the test-set metrics, not from single tiles.

The old ~0.725 mIoU scores came from preliminary random-split experiments. They
are archived in [results/preliminary](results/preliminary) and described in
[the historical report](docs/preliminary_results.md); they are not results of the
geographical protocol.

## Data and labels

SpaceNet Paris AOI_3_Paris: SpaceNet 2 RGB-PanSharpen imagery and building
polygons, plus SpaceNet 3 road centre lines and image footprints. The initial
population has 1,148 tiles, 650 x 650 pixels, about 0.3 m/pixel.

| Value | Class | Display |
|---|---|---|
| 0 | Land/background | No overlay |
| 1 | Road | Yellow |
| 2 | Building | Red |
| 255 | No-data | Gray; excluded from losses and metrics |

Roads are buffered in UTM 31N with width = lane count x 3.5 m, clamped to
3–20 m; missing/invalid lane counts use two lanes. Buildings take precedence.
Tiles below 98% road-label coverage or above 50% no-data are excluded.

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

Metric coordinates, the score and the minimum cross-split distance are saved in
data/split_assignments.csv and data/split_report.json; the build stops if fewer
than 500 tiles remain. The stretch is saved in data/stretch.json with its
training IDs. Missing building files and missing CRS
metadata cause an error instead of silently producing invalid labels.

## Setup

Python 3.12 is recommended, with a PyTorch installation appropriate for the GPU.
From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Albumentations 2.x is required for explicitly seeded augmentations. Each training
run saves its arguments, dataset manifest hashes and installed package versions
in run.json and environment.txt. See requirements.txt for compatibility ranges;
it is not a universal GPU-specific lockfile.

## Download and prepare

No AWS account is required. These downloads are large; raw data and checkpoints
are not included in Git.

```powershell
New-Item -ItemType Directory -Force data/raw
aws s3 cp s3://spacenet-dataset/spacenet/SN2_buildings/tarballs/SN2_buildings_train_AOI_3_Paris.tar.gz data/raw/ --no-sign-request
aws s3 cp s3://spacenet-dataset/spacenet/SN3_roads/tarballs/SN3_roads_train_AOI_3_Paris_geojson_roads_speed.tar.gz data/raw/ --no-sign-request
aws s3 cp s3://spacenet-dataset/spacenet/SN3_roads/tarballs/SN3_roads_train_AOI_3_Paris.tar.gz data/raw/ --no-sign-request
tar -xf data/raw/SN2_buildings_train_AOI_3_Paris.tar.gz -C data/raw
tar -xf data/raw/SN3_roads_train_AOI_3_Paris_geojson_roads_speed.tar.gz -C data/raw
tar -xf data/raw/SN3_roads_train_AOI_3_Paris.tar.gz -C data/raw
python src/build_dataset.py
python src/build_dataset.py --method random --reference_dir data --out_dir data_random
python src/check_dataset.py
python src/check_dataset.py --data_dir data_random
```

Expected raw directories are documented in src/config.py. Inspect
results/mask_check (ten overlays of the current dataset, committed), data/class_distribution.csv
and data/split_report.json.
At least ten mask overlays are selected for visual checking; human inspection
is required. The historical 617-tile split lives in data/preliminary and is
never read by the new training workflow.

manifest.json records the size and SHA-256 of every image and mask. The data
loader checks all sizes plus a fixed sample of hashes, evaluate.py and the demo
check them too (evaluate.py hashes every file), and all of them stop with an
error if any file does not belong to the manifest, e.g. images left over from an
older stretch. A dataset built before checksums existed can be sealed with
`python src/seal_dataset.py data`, which first regenerates a sample of tiles
from the raw imagery and refuses if they are not byte-identical.

Prepared datasets are immutable: to change preparation parameters, use a new
empty --out_dir. A manifest is published only after successful image/mask
generation. Deleting or regenerating splits independently of the fitted stretch
is intentionally disabled.

The random-split ablation (Hp2) takes exactly the tiles used by the block split
and re-splits them fully at random 70/15/15 (seed 42). Its stretch is fitted on
its own training tiles and it is evaluated on its own random test set, so the
reported number is the optimistic score a random split would give. It is
compared with block-split U-Net using an independent (unpaired) tile bootstrap.

`python src/split_options.py --reference_dir data --mode stratified ...` reproduces
the report-only comparison in results/split_options/; it never changes the split.

## Train: nine main runs and three ablations

Shared settings: pretrained ResNet-34 for the CNNs, pretrained MiT-B1 for
SegFormer, batch 8, AdamW (3e-4, weight decay 1e-4), cosine schedule, CE + Dice
ignoring 255, mixed precision on CUDA, up to 100 epochs, early stopping after
10 epochs without validation mIoU improvement. Train uses 512-pixel random crops,
flips, 90-degree rotations and light brightness/contrast; val/test use centre crops.

```powershell
python src/experiments.py --dry_run
python src/experiments.py --group main
python src/experiments.py --group ablations
```

Seeds 42, 43 and 44 give nine main runs. The three U-Net ablations (scratch
encoder, CE-only loss, random spatial allocation) use seed 42 only
(config.ABLATION_SEEDS) and are compared with main U-Net seed 42. Total:
12 runs = 3 architectures x 3 seeds + 3 ablations x 1 seed. Outputs never overwrite one another:

```text
runs/<main|scratch|ce_only|random_split>/<model>/seed_<seed>/
  run.json
  environment.txt
  models/<experiment>_<model>_seed<N>_best.pth
  results/<experiment>_<model>_seed<N>_log.csv
```

For a short plumbing check (not a scientific result):

```powershell
python src/train.py --model unet --limit 4 --batch_size 2 --epochs 1 --out_dir runs/smoke
```

Smoke checkpoints are marked and rejected by final evaluation and the demo.
For Kaggle, package both prepared datasets with
`python src/package_kaggle.py`, upload kaggle_upload/spacenet_data.bin as a
Kaggle dataset, and run with GPU and internet enabled:

- notebooks/03_train_kaggle_main.ipynb: the 9 main runs (3 models x seeds 42/43/44)
- notebooks/03_train_kaggle_ablations.ipynb: U-Net scratch, ce_only and
  random_split, seed 42 (config.ABLATION_SEEDS)

Both unpack the package, check the GPU, segmentation-models-pytorch >= 0.5 and
every image/mask hash, never reinstall torch, skip runs that already finished
(checkpoint + log ending in early stopping or epoch 100), reuse finished runs
from an attached earlier output, and zip all run folders into
/kaggle/working/spacenet_runs_<main|ablations>.zip. Unzip into runs/ locally.

## Evaluate and review

After all 12 runs, one command does the whole evaluation (unpack the Kaggle zips into
runs/ first, or pass them with --kaggle_zips):

```powershell
python scripts/run_all_eval.py --region "where the external images come from"
```

It verifies the 12 checkpoints and logs, then runs, stopping at the first failure:

1. `src/evaluate.py` -> results/final/ (metrics, seed SD, bootstrap CIs, curves, confusion
   matrices, error-analysis selection, hyperparameters.md)
2. `src/evaluate_external.py` -> results/external/qualitative/ (figures + qualitative.json)
3. `src/benchmark_demo.py` -> results/final/demo_benchmark.json (three-model CPU demo latency)
4. `src/report_tables.py` -> results/REPORT_TABLES.md (every report table, from the files above)

Existing results/final and results/external folders are never overwritten. For the
efficiency table, measure CPU inference on an idle machine on mains power with
`python src/cpu_benchmark.py` (3 repeats, mean ± SD -> results/final/cpu_timing.json),
then rerun `python src/report_tables.py`.

results/final contains per-run metrics, seed means and sample standard deviations,
training curves, confusion matrices, per-tile matrices, and paired 1,000-resample
tile-bootstrap differences with 95% percentile CIs for all reported metrics
(unpaired for the random-split ablation, whose test set differs), and training
time per run (sum of epoch_time_s) in per_run.csv and metrics.md.
results/final/hyperparameters.md (also committed as results/hyperparameters.md)
lists every training setting: loss, optimizer, schedule, batch size, epochs,
early stopping, activations, encoders, pretraining, augmentation, seeds and AMP.
CIs excluding zero indicate a difference under this test; otherwise no
significant difference is established. That does not prove equivalence.
Pixel accuracy is reported but can be misleading because land dominates.

Ten distinct test images are selected for visual review; their error descriptions and
likely causes are written by hand in results/final/predictions/error_analysis.csv
(done; summarised above and in REPORT_TABLES.md). The CPU benchmark measures the actual three-model
callback after warm-up, including reads and overlays but excluding model loading,
browser rendering and network transfer. The under-ten-second goal must be measured
on the target machine; it is not guaranteed by the implementation.

For Hp4, put at least five non-Paris aerial images (about 0.3 m/pixel) in
data/external/. No masks are needed:

```powershell
python src/evaluate_external.py --region "e.g. Lyon and Madrid, Google satellite"
```

For every image this saves results/external/qualitative/<image>.png with four
panels (image | U-Net | DeepLabV3+ | SegFormer), full size with sliding windows,
using for each model the seed with the highest validation mIoU. This is a
qualitative test; no accuracy is claimed.

Optional annotated mode: if you also have labelled masks, pass a CSV with
tile_id,image_path,mask_path,region (paths relative to the CSV, images and masks
>=512 x 512, classes 0/1/2/255) via --manifest. That additionally scores all three
seeds with the centre-crop protocol and reports descriptive in-domain versus
external mIoU drops.
Also compare final findings with SpaceNet literature in the course report.

## Demo

```powershell
python app.py
```

Open http://127.0.0.1:7860. For each architecture the demo loads the main-experiment
seed with the highest VALIDATION mIoU stored in its checkpoint (ties: lowest seed);
test scores are never consulted. SPACENET_DATA_DIR and SPACENET_RUNS_DIR override
the locations; SPACENET_PORT changes the port (default 7860).
Dataset/checkpoint provenance must match. The test-tile view uses the evaluation
centre crop (512 x 512) and offers four example tiles with dense roads and buildings.
Uploads are processed at their original resolution (no resizing) but only the central
896 x 896 px (src/demo_runtime.py, MAX_UPLOAD_PX; at most 2 x 2 overlapping 512 px windows),
so the three models finish in under ten seconds on a laptop CPU; the interface says so.

## Checks

```powershell
python -m unittest discover -s tests -v
```

The tests use synthetic geometry, masks and imagery. They do not reproduce
SpaceNet training scores or certify geographical performance.
See [local validation details](docs/VALIDATION.md) for the checks and environment.

## References and license

See the course proposal for the research questions and hypotheses.
Architectures: U-Net (Ronneberger et al., 2015), DeepLabV3+ (Chen et al., 2018),
SegFormer (Xie et al., 2021).
Data: [SpaceNet](https://spacenet.ai/) and [AWS Open Data](https://registry.opendata.aws/spacenet/).
Implementation: [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).

Code: [MIT](LICENSE). SpaceNet data: CC BY-SA 4.0; raw images are not redistributed.
