# small500 — a small, fast classifier trained on the 500-crop set

**Goal:** the 500 fresh crops (`../eval500`, labels by Claude Sonnet 5.5) as the whole dataset; split into train / valid / test;
find a model that trains in seconds and runs fast on this Mac (M4 Pro).

**Data.** 500 sampled, 328 decidable (96 heavy, 189 light, 28 bus, 15 other); the 172 `U` (unsure) crops cannot be trained or
scored on. 90 cameras. Splits are **grouped by camera** (60 / 20 / 20), repeated for 5 different seeds because a single
test split holds only ~20 heavy trucks. Metrics: heavy precision / recall / F1, threshold chosen on valid.
The test crops were never seen by the current model either, so it is scored on the same crops for comparison.

## Search

Candidates (timm, ImageNet-pretrained) found by search: MobileNetV4-Small/Medium, EfficientNet-B0, ConvNeXt-Atto,
FastViT-T8 (Apple's, built for the Neural Engine), plus DINOv2-Small and CLIP ViT-B as feature extractors.

| Model | Params | Fine-tune (full) F1 | Frozen + logistic regression F1 | Speed, CoreML on ANE (crops/s) |
|---|---|---|---|---|
| MobileNetV4-Small | 2.5 M | 0.40 | – | 7,783 |
| MobileNetV4-Medium | 8.4 M | 0.34 | 0.46 | 3,859 |
| ConvNeXt-Atto | 3.4 M | 0.50 | 0.55 | 2,572 |
| EfficientNet-B0 | 4.0 M | 0.38 | 0.60 | 2,334 |
| FastViT-T8 | 3.3 M | 0.58 | 0.55 | 1,961 |
| **DINOv2-Small** | 21.6 M | – | **0.72 ± 0.07** (P 0.67, R 0.81) | **281** |
| CLIP ViT-B/16 (frozen) | 85.8 M | – | 0.70 ± 0.04 | 127 |
| *Current model (CLIP ViT-B, fine-tuned on 2,450 crops)* | 85.8 M | – | *0.57 with a tuned threshold (P 0.46, R 0.77)* | 127 |

Mean over 5 camera-grouped splits. Full fine-tuning takes 13–31 s per run on MPS; the frozen-feature probes take seconds.
With ~200 training crops, fine-tuning small ImageNet CNNs does not beat the current model, but a strong frozen feature
extractor with a linear head does. DINOv2-Small is 4x smaller and 2.2x faster than the current ViT-B.

## Chosen model: DINOv2-Small (frozen) + logistic regression

`final_dino.py`; head saved to `models/truck_dinov2s_lr.joblib` (17 KB; the backbone is the public timm checkpoint
`vit_small_patch14_dinov2.lvd142m`). Camera-grouped 5-fold out-of-fold results on all 328 crops (`final_results.json`):

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.5 | 0.71 | 0.69 | 0.70 |
| 0.6 | 0.76 | 0.64 | 0.69 |
| current model, p ≥ 0.6, same crops | 0.51 | 0.80 | 0.62 |

**As a filter on the reported violations** (the 151 decidable crops of the 250 sampled; 77 are heavy, precision 0.51 today):
keeping only crops the new model scores ≥ 0.5 leaves 70 crops, 54 of them heavy: **precision 0.77, keeping 70% of the true
heavy trucks**; at ≥ 0.6: 0.83 and 69%.

## Caveats

- Labels are one AI pass (Claude Sonnet 5.5), unverified by a person; the final model is trained on the same labels it is
  scored on (out-of-fold, so no crop is scored by a model that saw it, but label errors are shared).
- The sample is stratified (half reported violations), so these precision / recall figures are for this sample, not for
  the whole pipeline output. The 0.51 → 0.77 filter figure is the closest to a production estimate.
- 328 training crops is small; the 5 splits differ by ±0.07 F1. Treat differences under ~0.05 as noise.
- Nothing in the pipeline uses this model yet: swapping it in changes every downstream number.

Reproduce: `train_small.py` (fine-tune sweep), `probe_small.py` (frozen probes), `bench_speed.py` (speed), `final_dino.py`.
