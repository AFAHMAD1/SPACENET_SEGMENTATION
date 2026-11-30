# SpaceNet Paris: building, road and land segmentation

Comparison of U-Net, DeepLabV3+ and SegFormer under the protocol in the course
project proposal, *Derin Öğrenme ile Uydu Görüntülerinde Bina, Yol ve Arazi
Segmentasyonu*. Code is provided for preparation, training, ablations, evaluation
and a Gradio demo.

**Status: protocol implemented; final experiments still need to be run.**
The old ~0.725 mIoU scores came from preliminary random-split experiments. They
are archived in [results/preliminary](results/preliminary) and described in
[the historical report](docs/preliminary_results.md). They are not evidence of
performance under the geographical protocol. No final scores, confidence
intervals or external-generalization claims are available yet.

See [the protocol and completion checklist](docs/PROTOCOL.md).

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

Eligible tiles are grouped into 1,000 m geographical grid blocks. Whole blocks
are assigned approximately 70/15/15 to train/validation/test, then tiles within
30 m of another split are removed on both sides. Metric coordinates and the
minimum remaining cross-split distance are saved. Counts and proportions change
after buffering; the build stops if fewer than 500 active tiles remain.
These block/buffer sizes are explicit implementation choices, not numbers
specified in the proposal. Inspect the spatial report before training.

The 2–98 percentile image stretch is fitted on a deterministic sample of at most
100 TRAIN tiles after splitting. The same stretch is applied to validation and
test and saved with its training IDs. Missing building files and missing CRS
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
```

Expected raw directories are documented in src/config.py. Inspect
results/mask_check, data/class_distribution.csv and data/split_report.json.
At least ten mask overlays are selected for visual checking; human inspection
is required. The historical 617-tile split lives in data/preliminary and is
never read by the new training workflow.

Prepared datasets are immutable: to change preparation parameters, use a new
empty --out_dir. A manifest is published only after successful image/mask
generation. Deleting or regenerating splits independently of the fitted stretch
is intentionally disabled.

The random-split ablation retains the SAME spatial test tiles, matches train
and validation counts, and randomly reassigns the remaining eligible tiles
(including buffer tiles). It may introduce neighbours of the test set. Its
stretch is refitted on its own training tiles. This holds the test benchmark
constant for paired comparison; it is not a second independently random test
set. The sampling frame and fitted stretch change as consequences of the split.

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

Seeds 42, 43 and 44 give nine main runs. U-Net ablations also use all three
seeds: scratch encoder, CE-only loss, and random spatial allocation. Total:
18 runs. Outputs never overwrite one another:

```text
runs/<main|scratch|ce_only|random_split>/<model>/seed_<seed>/
  run.json
  environment.txt
  models/<model>_best.pth
  results/<model>_log.csv
```

For a short plumbing check (not a scientific result):

```powershell
python src/train.py --model unet --limit 4 --batch_size 2 --epochs 1 --out_dir runs/smoke
```

Smoke checkpoints are marked and rejected by final evaluation and the demo.
For Kaggle, package both prepared datasets with
`python src/package_kaggle.py`, upload kaggle_upload/spacenet_data.bin, and use
notebooks/03_train_kaggle.ipynb with GPU and internet enabled.

## Evaluate and review

After all 18 runs:

```powershell
python src/evaluate.py
python src/benchmark_demo.py
```

results/final contains per-run metrics, seed means and sample standard deviations,
training curves, confusion matrices, per-tile matrices, and paired 1,000-resample
tile-bootstrap differences with 95% percentile CIs for all reported metrics.
CIs excluding zero indicate a difference under this test; otherwise no
significant difference is established. That does not prove equivalence.
Pixel accuracy is reported but can be misleading because land dominates.

Ten distinct test images are selected for visual review. Fill in
results/final/predictions/error_analysis.csv; generated images alone are not a
completed error analysis. The CPU benchmark measures the actual three-model
callback after warm-up, including reads and overlays but excluding model loading,
browser rendering and network transfer. The under-ten-second goal must be measured
on the target machine; it is not guaranteed by the implementation.

For Hp4, provide at least five independently labelled non-Paris images using
the same resolution and class definitions. Create a CSV with columns
tile_id,image_path,mask_path,region; paths are relative to the CSV. Images and
aligned single-channel masks must be at least 512 x 512. Classes are 0/1/2/255.

```powershell
python src/evaluate_external.py --manifest data/external/manifest.csv
```

This evaluates the same three seeds, uses the same centre-crop preprocessing,
saves mean/SD and descriptive in-domain versus external mIoU drops. It does not
claim Hp4 is supported without the observations and a review of label comparability.
Also compare final findings with SpaceNet literature in the course report.

## Demo

```powershell
python app.py
```

Open http://127.0.0.1:7860. By default the demo loads main/seed_42 checkpoints for
all three architectures, never the checkpoint with the best TEST score.
SPACENET_DATA_DIR, SPACENET_RUNS_DIR and SPACENET_SEED override the locations/seed.
Dataset/checkpoint provenance must match. Uploads use overlapping windows at full
resolution; the test-tile view uses the evaluation centre crop.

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
