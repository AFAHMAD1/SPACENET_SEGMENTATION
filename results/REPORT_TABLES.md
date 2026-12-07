# Report tables

Generated from `results/final` (protocol proposal-v2). Main runs: 3 models × seeds [42, 43, 44]. Ablations: U-Net, seeds [42]. Test set: 81 tiles (geographical block split); random-split ablation: 83 tiles (its own test set). Mean ± SD over seeds (ddof = 1). 95% CIs: 1000 tile-bootstrap resamples, percentile method.

## Table 1. Main comparison (test set, mean ± SD over seeds)

| Model | Seeds | mIoU | Mean Dice | Pixel accuracy | IoU land | IoU road | IoU building | Targets met* |
|---|---|---|---|---|---|---|---|---|
| U-Net (ResNet-34) | 3 | 0.6891 ± 0.0095 | 0.8028 ± 0.0077 | 0.9326 ± 0.0021 | 0.9266 ± 0.0020 | 0.4921 ± 0.0159 | 0.6486 ± 0.0139 | no |
| DeepLabV3+ (ResNet-34) | 3 | 0.6811 ± 0.0154 | 0.7967 ± 0.0121 | 0.9309 ± 0.0046 | 0.9246 ± 0.0049 | 0.4885 ± 0.0164 | 0.6302 ± 0.0251 | no |
| SegFormer (MiT-B1) | 3 | 0.6987 ± 0.0041 | 0.8104 ± 0.0027 | 0.9348 ± 0.0019 | 0.9287 ± 0.0018 | 0.5055 ± 0.0062 | 0.6620 ± 0.0148 | yes |

*Proposal targets: mean mIoU ≥ 0.65, road IoU ≥ 0.50, building IoU ≥ 0.60. Pixel accuracy is dominated by land and is secondary.

## Table 2. Per-class metrics (test set, mean ± SD over seeds)

| Model | Class | IoU | Dice (F1) | Precision | Recall |
|---|---|---|---|---|---|
| U-Net (ResNet-34) | land | 0.9266 ± 0.0020 | 0.9619 ± 0.0011 | 0.9542 ± 0.0024 | 0.9698 ± 0.0006 |
| U-Net (ResNet-34) | road | 0.4921 ± 0.0159 | 0.6595 ± 0.0143 | 0.7352 ± 0.0229 | 0.5982 ± 0.0141 |
| U-Net (ResNet-34) | building | 0.6486 ± 0.0139 | 0.7868 ± 0.0102 | 0.8029 ± 0.0141 | 0.7723 ± 0.0326 |
| DeepLabV3+ (ResNet-34) | land | 0.9246 ± 0.0049 | 0.9608 ± 0.0027 | 0.9514 ± 0.0022 | 0.9705 ± 0.0039 |
| DeepLabV3+ (ResNet-34) | road | 0.4885 ± 0.0164 | 0.6563 ± 0.0148 | 0.7437 ± 0.0141 | 0.5872 ± 0.0151 |
| DeepLabV3+ (ResNet-34) | building | 0.6302 ± 0.0251 | 0.7730 ± 0.0189 | 0.7984 ± 0.0330 | 0.7496 ± 0.0161 |
| SegFormer (MiT-B1) | land | 0.9287 ± 0.0018 | 0.9631 ± 0.0010 | 0.9557 ± 0.0008 | 0.9705 ± 0.0027 |
| SegFormer (MiT-B1) | road | 0.5055 ± 0.0062 | 0.6715 ± 0.0055 | 0.7333 ± 0.0361 | 0.6214 ± 0.0350 |
| SegFormer (MiT-B1) | building | 0.6620 ± 0.0148 | 0.7966 ± 0.0107 | 0.8214 ± 0.0115 | 0.7736 ± 0.0217 |

## Table 3. Pairwise model comparisons (paired tile bootstrap, same test tiles)

Difference = A − B, averaged over the seeds; significant when the 95% CI excludes 0. Unadjusted for multiple comparisons; a CI containing 0 does not show equivalence.

| A | B | Metric | Difference [95% CI] | Significant |
|---|---|---|---|---|
| U-Net (ResNet-34) | DeepLabV3+ (ResNet-34) | mIoU | +0.0080 [-0.0015, +0.0197] | no |
| U-Net (ResNet-34) | DeepLabV3+ (ResNet-34) | IoU_land | +0.0020 [-0.0005, +0.0049] | no |
| U-Net (ResNet-34) | DeepLabV3+ (ResNet-34) | IoU_road | +0.0036 [-0.0091, +0.0164] | no |
| U-Net (ResNet-34) | DeepLabV3+ (ResNet-34) | IoU_building | +0.0184 [-0.0033, +0.0465] | no |
| U-Net (ResNet-34) | SegFormer (MiT-B1) | mIoU | -0.0096 [-0.0209, +0.0027] | no |
| U-Net (ResNet-34) | SegFormer (MiT-B1) | IoU_land | -0.0021 [-0.0053, +0.0011] | no |
| U-Net (ResNet-34) | SegFormer (MiT-B1) | IoU_road | -0.0133 [-0.0365, +0.0079] | no |
| U-Net (ResNet-34) | SegFormer (MiT-B1) | IoU_building | -0.0134 [-0.0358, +0.0116] | no |
| DeepLabV3+ (ResNet-34) | SegFormer (MiT-B1) | mIoU | -0.0176 [-0.0328, -0.0048] | **yes** |
| DeepLabV3+ (ResNet-34) | SegFormer (MiT-B1) | IoU_land | -0.0041 [-0.0083, -0.0003] | **yes** |
| DeepLabV3+ (ResNet-34) | SegFormer (MiT-B1) | IoU_road | -0.0169 [-0.0394, +0.0038] | no |
| DeepLabV3+ (ResNet-34) | SegFormer (MiT-B1) | IoU_building | -0.0318 [-0.0667, -0.0023] | **yes** |

## Table 4. U-Net ablations (each changes one setting; compared with main U-Net at the same seeds)

| Variant | Seeds | mIoU | IoU road | IoU building | Δ mIoU vs main U-Net [95% CI] | Δ road IoU vs main U-Net [95% CI] | Δ mIoU significant | Bootstrap |
|---|---|---|---|---|---|---|---|---|
| Main U-Net (seed 42) | 1 | 0.6782 (1 seed) | 0.4759 (1 seed) | 0.6342 (1 seed) | - | - | - | - |
| No ImageNet pretraining (scratch encoder) | 1 | 0.6284 (1 seed) | 0.4411 (1 seed) | 0.5316 (1 seed) | -0.0498 [-0.0732, -0.0279] | -0.0348 [-0.0639, -0.0095] **(sig.)** | **yes** | paired |
| Cross-entropy only (no Dice) | 1 | 0.6546 (1 seed) | 0.4673 (1 seed) | 0.5807 (1 seed) | -0.0235 [-0.0476, -0.0025] | -0.0086 [-0.0325, +0.0140] | **yes** | paired |
| Fully random 70/15/15 split (own test set) | 1 | 0.7286 (1 seed) | 0.5566 (1 seed) | 0.6806 (1 seed) | +0.0505 [+0.0135, +0.0861] | +0.0807 [-0.0107, +0.1727] | **yes** | independent |

The random-split ablation is scored on its own random test set, so its comparison resamples both test sets independently (not paired); a higher score is expected if neighbouring tiles leak between sets.

## Table 5. Efficiency

| Model | Parameters (M) | CPU inference, ms per 512² crop | Training time, min | Epochs run (mean) | Best epoch (mean) | Training device |
|---|---|---|---|---|---|---|
| U-Net (ResNet-34) | 24.44 | 572 ± 45 | 13.7 ± 3.6 | 49 | 39 | cuda |
| DeepLabV3+ (ResNet-34) | 22.44 | 525 ± 31 | 9.9 ± 6.1 | 46 | 36 | cuda |
| SegFormer (MiT-B1) | 13.68 | 614 ± 25 | 13.8 ± 3.8 | 58 | 48 | cuda |

Demo (all three models on one test tile, CPU `Intel64 Family 6 Model 140 Stepping 1, GenuineIntel`, 10 tiles after warm-up): mean 2.45 s, max 3.70 s; under 10 s on every tile: yes. Checkpoints (best validation mIoU): U-Net (ResNet-34) seed 44, DeepLabV3+ (ResNet-34) seed 44, SegFormer (MiT-B1) seed 42.

Training time is the sum of epoch times (training + validation).
CPU inference: 3 repeats on `Intel64 Family 6 Model 140 Stepping 1, GenuineIntel` (4 torch threads, 2026-12-07 12:16:48), best-validation checkpoint per model; each repeat = mean of 15 single 512 × 512 forward passes after 2 warm-up passes; mean ± SD over repeats. Machine state: On AC power, Windows power mode Best performance (set by the user); no other Python/training running; only Edge and VS Code open; total CPU load 14-21% just before the run.

## Table 6. Training hyperparameters


Generated by `python src/hyperparameters.py` from the code and argparse defaults; identical for all runs except the single factor each ablation changes.

| Setting | Value |
|---|---|
| Loss | CrossEntropyLoss(ignore_index=255) + smp DiceLoss(mode=multiclass, ignore_index=255), unweighted sum |
| Optimizer | AdamW, lr 0.0003, weight decay 0.0001, betas (0.9, 0.999), eps 1e-8 |
| LR schedule | CosineAnnealingLR, T_max = number of epochs (100), eta_min 0, stepped once per epoch, no warm-up |
| Batch size | 8 (train loader uses drop_last=True and shuffling) |
| Maximum epochs | 100 |
| Early stopping | patience 10 epochs without improvement of validation mIoU |
| Checkpoint selection | highest validation mIoU (strict improvement); the test set is never used |
| Validation mIoU | mean IoU over classes with a defined union, from a confusion matrix that ignores 255 |
| Output / softmax | networks output 3-class logits (no final activation); softmax is applied inside CrossEntropyLoss and when blending sliding-window predictions at inference; the predicted class is the argmax |
| Pretraining | ImageNet encoder weights for the main, CE-only and random-split runs; random initialisation for the 'scratch' ablation; all layers are fine-tuned |
| Mixed precision | torch.autocast on CUDA with GradScaler (float16); disabled on CPU |
| Input size | 512 x 512 RGB: random crop from 650 x 650 tiles for training, centre crop for validation and test |
| Input normalisation | ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225) after the 2-98 percentile 8-bit stretch |
| Training augmentation | RandomCrop(height=512, width=512, p=1.0); HorizontalFlip(p=0.5); VerticalFlip(p=0.5); RandomRotate90(p=1.0); RandomBrightnessContrast(brightness_limit=(-0.1, 0.1), contrast_limit=(-0.1, 0.1), p=0.5); Normalize(p=1.0); ToTensorV2(p=1.0) |
| Validation/test transform | CenterCrop(512, 512) and normalisation only |
| Training seeds | 42, 43, 44 (initialisation, shuffling and augmentation; augmentation is reseeded per DataLoader worker and per epoch) |
| Split seed | 42 (block orientation and random-split ablation) |
| Determinism | cudnn.deterministic=True, cudnn.benchmark=False |
| Runs | 12 = 3 architectures x 3 seeds (main) + 3 U-Net ablations x 1 seed (42) (scratch encoder, CE-only loss, random split) |
| Data preparation | road-label coverage >= 98%, no-data <= 50%, roads buffered in EPSG:32631 to lanes x 3.5 m (clamped 3-20 m, 2 lanes if unknown), stretch percentiles (2, 98) over all training tiles, block size 1000 m, scattered stratified block assignment (best of 2000 seeded trials), one-sided buffer 30 m |

## Architectures and activations

| Model | Encoder | Parameters (M) | Activation modules in the network (count) |
|---|---|---|---|
| U-Net | ResNet-34 | 24.44 | ReLU x27 |
| DeepLabV3+ | ResNet-34 | 22.44 | ReLU x26 |
| SegFormer | MiT-B1 | 13.68 | GELU x8, ReLU x1 |

Activation counts are read from the instantiated networks. ReLU is used by the ResNet-34 encoders and the U-Net / DeepLabV3+ decoders; GELU by the MiT-B1 transformer blocks. No network ends in an activation.

## Error analysis (ten test tiles)

Recurring patterns from the visual review of the ten selected test tiles (selection and per-tile descriptions in Appendix B):

- **Roads hidden by trees and shadows.** Labelled roads under canopy or in tree shadow are missed or cut off (img1845: no model finds the road; img1615: only U-Net finds a short segment; img1474: forest road broken where trees cover it).
- **Label definition.** SpaceNet labels parking-lot aisles (img164) and a corridor along a railway line (img69) as road. Models are penalised for imagery that does not look like a street; on img164 SegFormer reproduces the aisle pattern best.
- **Shadows and off-nadir lean in dense urban areas.** Tall buildings cast shadows that hide streets, and roofs lean away from the ground-footprint labels, so building masks are shifted and spill into shadows (img1174, img1129). All three models fail in a similar way here.
- **Very bright white roofs missed.** Bright industrial roofs saturate after the 2-98% stretch and lose texture, leaving holes in the building masks (img1879; DeepLabV3+ misses most of one roof).
- **False roads on driveways, parking areas and shadows.** Paved surfaces next to roads and dark shadow strips are predicted as road (img1315: U-Net and DeepLabV3+ add a false branch, SegFormer is cleanest; img1879, img1174).
- **Per-tile mIoU is unstable on sparse tiles.** With few labelled pixels one missed road decides the score (img1845: 0.466 for all three models comes from land alone, road IoU 0; img44: roads on the no-data border and an unpaved track). Model rankings should be read from the test-set metrics, not from single tiles.

## Appendix A. Every run (test set)

| Experiment | Model | Seed | mIoU | IoU land | IoU road | IoU building | Val mIoU (best) | Best epoch | Epochs | Train min |
|---|---|---|---|---|---|---|---|---|---|---|
| main | unet | 42 | 0.6782 | 0.9244 | 0.4759 | 0.6342 | 0.7317 | 30 | 40 | 11.0 |
| main | unet | 43 | 0.6941 | 0.9276 | 0.4928 | 0.6619 | 0.7328 | 34 | 44 | 12.2 |
| main | unet | 44 | 0.6951 | 0.9279 | 0.5077 | 0.6498 | 0.7396 | 54 | 64 | 17.8 |
| main | deeplabv3plus | 42 | 0.6656 | 0.9193 | 0.4725 | 0.6049 | 0.7009 | 9 | 19 | 4.1 |
| main | deeplabv3plus | 43 | 0.6813 | 0.9255 | 0.4877 | 0.6308 | 0.7307 | 34 | 44 | 9.4 |
| main | deeplabv3plus | 44 | 0.6965 | 0.9290 | 0.5053 | 0.6550 | 0.7346 | 66 | 76 | 16.3 |
| main | segformer | 42 | 0.7030 | 0.9308 | 0.4993 | 0.6788 | 0.7442 | 57 | 67 | 16.0 |
| main | segformer | 43 | 0.6985 | 0.9275 | 0.5117 | 0.6563 | 0.7351 | 29 | 39 | 9.3 |
| main | segformer | 44 | 0.6947 | 0.9279 | 0.5053 | 0.6510 | 0.7415 | 57 | 67 | 16.0 |
| scratch | unet | 42 | 0.6284 | 0.9124 | 0.4411 | 0.5316 | 0.6957 | 39 | 49 | 12.8 |
| ce_only | unet | 42 | 0.6546 | 0.9158 | 0.4673 | 0.5807 | 0.7067 | 9 | 19 | 4.9 |
| random_split | unet | 42 | 0.7286 | 0.9487 | 0.5566 | 0.6806 | 0.7226 | 45 | 55 | 14.1 |

## Appendix B. Test tiles selected for error analysis

10 tiles with ≥ 2% road/building pixels; figures in `predictions/`. The error description and likely cause columns are filled in by hand in error_analysis.csv.

| Tile | Why selected | Road % | Building % | mIoU U-Net | mIoU DeepLabV3+ | mIoU SegFormer | Reviewed |
|---|---|---|---|---|---|---|---|
| AOI_3_Paris_img1174 | largest model disagreement | 12.2 | 25.8 | 0.475 | 0.467 | 0.486 | no |
| AOI_3_Paris_img164 | largest model disagreement | 32.4 | 15.0 | 0.496 | 0.561 | 0.685 | no |
| AOI_3_Paris_img1315 | largest model disagreement | 11.7 | 30.0 | 0.587 | 0.549 | 0.670 | no |
| AOI_3_Paris_img44 | lowest mean tile mIoU | 7.3 | 0.4 | 0.308 | 0.308 | 0.388 | no |
| AOI_3_Paris_img69 | lowest mean tile mIoU | 3.7 | 0.5 | 0.465 | 0.449 | 0.392 | no |
| AOI_3_Paris_img1845 | lowest mean tile mIoU | 6.8 | 0.0 | 0.466 | 0.466 | 0.466 | no |
| AOI_3_Paris_img1129 | densest road/building labels | 12.3 | 33.0 | 0.623 | 0.553 | 0.566 | no |
| AOI_3_Paris_img1879 | densest road/building labels | 0.0 | 42.6 | 0.572 | 0.452 | 0.561 | no |
| AOI_3_Paris_img1615 | least dense labelled tile | 2.3 | 0.0 | 0.655 | 0.489 | 0.489 | no |
| AOI_3_Paris_img1474 | least dense labelled tile | 2.3 | 0.0 | 0.736 | 0.708 | 0.709 | no |

Hand-written review (error_analysis.csv):

| Tile | Error description | Likely cause |
|---|---|---|
| AOI_3_Paris_img1174 | Roads predicted in wrong places inside dark shadow strips; building masks spill into shadows; all three models fail similarly. | Tall buildings: strong shadows hide the streets and off-nadir view makes buildings lean relative to the ground-footprint labels. |
| AOI_3_Paris_img164 | Parking-lot aisles are labelled as road; SegFormer reproduces the aisle pattern best, U-Net breaks it into fragments; large retail roof partly missed by CNNs. | SpaceNet road definition includes parking aisles; global context (SegFormer) helps recognise the repeating layout. |
| AOI_3_Paris_img1315 | Main roads and intersection correct for all models; U-Net and DeepLabV3+ add a false road branch on a driveway/parking area; SegFormer cleanest. | Driveways and paved parking look like road surface; local texture alone is ambiguous. |
| AOI_3_Paris_img44 | Both labelled roads largely missed (SegFormer finds part of the left dirt track); U-Net predicts building inside the no-data area (ignored by metrics). | Right road lies on the image's no-data border and the left one is an unpaved field track, so the road signal is weak. |
| AOI_3_Paris_img69 | Labelled road follows the railway corridor and is mostly missed; the house is found by all models. | Label ambiguity: road label along the railway line; rails and road look alike from above. |
| AOI_3_Paris_img1845 | No model predicts the labelled road; tile mIoU 0.466 comes from land only (road IoU = 0). | Road completely hidden under tree canopy; label exists but is not visible. Per-tile mIoU is unstable on sparse tiles. |
| AOI_3_Paris_img1129 | Roads between buildings missed or fragmented (U-Net most complete); building masks follow visible roofs while labels are shifted. | Shadows between buildings and off-nadir lean: labels mark ground footprints, image shows leaning roofs. |
| AOI_3_Paris_img1879 | Bright white industrial roofs partly missed (holes; DeepLabV3+ misses most of the lower roof); false road blobs in shadows; U-Net best. | Very bright roofs saturate after the 2-98% stretch and lose texture; shadow strips look like roads. |
| AOI_3_Paris_img1615 | Labelled road lies in tree shadows and is barely visible; only U-Net finds a short segment, the other two predict nothing. | Road hidden by shadows/canopy; U-Net skip connections keep faint thin details. |
| AOI_3_Paris_img1474 | Forest road detected well, but the part under the tree canopy is cut off (DeepLabV3+ and SegFormer break up more than U-Net). | Trees covering the road at the right end. |

## Appendix C. Out-of-region qualitative test (no labels, no accuracy claimed)

Source: user-supplied Google Maps satellite screenshots; location of each image taken from its file name (Elazig, Istanbul, Madrid; Paris = training city, extra examples). Predicted pixel shares at full resolution; figures in `results/external/qualitative`.

| Image | Location | Size (px) | U-Net road / building % | DeepLabV3+ road / building % | SegFormer road / building % |
|---|---|---|---|---|---|
| Elazig.png | Elazig | 1556×602 | 2.9 / 2.9 | 0.1 / 2.2 | 1.9 / 19.4 |
| Elazig_1.png | Elazig | 1563×732 | 1.3 / 0.6 | 0.9 / 1.2 | 4.1 / 14.6 |
| Istanbul.png | Istanbul | 1602×703 | 3.1 / 1.7 | 0.4 / 2.9 | 6.6 / 18.2 |
| Madrid (1).png | Madrid | 1797×718 | 8.5 / 10.6 | 5.3 / 8.8 | 7.3 / 19.0 |
| Madrid (2).png | Madrid | 1747×718 | 15.7 / 8.0 | 11.7 / 6.5 | 12.4 / 14.3 |
| Paris.png | Paris (training city) | 1520×661 | 16.2 / 11.8 | 14.1 / 10.2 | 15.4 / 17.7 |
| Paris_1.png | Paris (training city) | 1497×652 | 14.1 / 15.6 | 13.4 / 11.0 | 12.8 / 13.8 |

Out-of-region images: 5 (Elazig, Istanbul, Madrid); the proposal (Hedef 5) asks for at least 5.
Hp4: qualitatively assessed only (no labels); SegFormer detected more rooftops on 3 of 5 out-of-region images (Elazig.png, Elazig_1.png, Istanbul.png: SegFormer building share at least three times that of both CNNs). Its building share was higher than both CNNs on 5 of 5 images, but without labels this cannot be scored as accuracy.
Extra examples from Paris, the training city (SpaceNet AOI_3_Paris), not counted as out-of-region: Paris.png, Paris_1.png; their exact position relative to the training tiles is not documented.
Figures are kept locally and not in the repository because they contain Google Maps imagery.

