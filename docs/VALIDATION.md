# Local validation

Validated on 2026-11-30 on Windows, Python 3.14, CPU, in an isolated virtual
environment outside this repository. Python 3.12 remains the recommended
training environment; GPU/Kaggle execution has not been verified here.

All 16 distinct tests passed: the initial 15-test suite, then a focused two-test
run covering the new Gradio test and the expanded in-domain/external report
test. The latter rechecks one existing test, so these are 16 distinct tests,
not 17. The complete suite can be run with:

```powershell
python -m unittest discover -s tests -v
```

Coverage includes:

- Whole-block assignment, deterministic splits, buffer removal, cross-split
  distances, invalid coordinates and duplicate tile rejection.
- Random-ablation test identity, matched train/validation counts and the
  intentional presence of geographical neighbours.
- A 600-tile synthetic TIFF/GeoJSON build, real rasterization, train-only
  percentile fitting with deliberately extreme held-out intensities, both
  prepared datasets, and rejection of a modified split manifest.
- Ignored pixels, class metrics, exactly zero paired intervals for identical
  predictions, direction reversal and invalid bootstrap shapes.
- Forward passes through U-Net, DeepLabV3+ and SegFormer, ignored-loss pixels,
  one actual U-Net optimizer epoch, checkpoint reload, smoke-run rejection and
  existing-run protection. The short training uses 64px crops to keep it cheap.
- Full report orchestration for 18 synthetic runs (ablations with three seeds) and
  for the default 12 runs (ablations with seed 42 only), six experiment summaries,
  1,000-resample paired comparisons, ten review images and an external workflow
  with five synthetic annotated images. Cheap deterministic models are used in
  report tests; their metrics are not scientific results.
- Gradio interface construction without importing real checkpoints, and shared
  sliding-window inference with padding, overlap and original-size restoration.

Python/notebook syntax and Git whitespace checks also passed. Git recognizes
the historical data/results moves as 100% identical renames.

Core dependency versions used for this CPU verification:

| Package | Version |
|---|---|
| torch | 2.15.0 |
| torchvision | 0.29.2 |
| segmentation-models-pytorch | 0.5.0 |
| albumentations | 2.0.8 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| rasterio | 1.5.2 |
| geopandas | 1.2.0 |
| gradio | 6.32.0 |

Gradio construction emitted an asyncio event-loop ResourceWarning on Windows;
the construction test passed. No interactive browser or target-CPU latency
certification was performed.

Raw SpaceNet images, trained weights and real external labels were not present.
No scientific training run, final score, hypothesis test, real external
generalization result or under-ten-second claim is certified by these checks.
