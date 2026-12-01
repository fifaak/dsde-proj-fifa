# Model card — heavy-truck classifier (`models/truck_dinov2s_lr.joblib`)

## What it does

Second stage of the pipeline. YOLO11s finds vehicles in each 352×288 CCTV frame; candidate boxes (truck/bus with height
≥ 20 px, or low-confidence cars with height ≥ 40 px; 114,548 in total) are cropped and this model sorts each crop into
`light / bus / heavy / other`. A crop counts as a heavy truck (6+ wheels) when **`p_heavy ≥ 0.8`**.

- Architecture: frozen DINOv2-Small (timm `vit_small_patch14_dinov2.lvd142m`, 21.6 M params, public checkpoint) → 384-d
  feature → StandardScaler + logistic regression (class-balanced, C = 0.03). Only the 4-class head (17 KB) is trained.
- Input: crop with 15% context, padded to square, 224 px. Horizontal flip is used as augmentation when fitting.
- Speed on an M4 Pro: ~290 crops/s on MPS, 281/s on the Neural Engine via CoreML (the previous CLIP ViT-B: 127/s).
- Inference: `pipeline (เก้อ)/classify_dino.py`. Training and model search: `modeling (พัท)/small500/`.

## Training data

500 crops sampled from the pipeline output (`eval500/`: 250 reported violations, 125 + 125 not-heavy candidates), labelled by
one pass of Claude Sonnet 5.5 (**not human-verified**). 328 are decidable (96 heavy, 189 light, 28 bus, 15 other); the 172
`U` (unsure: too small or blurred to decide, mostly box trucks whose wheels cannot be counted) are not used. Splits are by
camera (60 / 20 / 20), repeated for 5 seeds.

## Why the threshold is 0.8, not 0.5

The head is trained on a set that is 29% heavy (class-balanced to 25%), but only ~7% of candidate boxes are heavy. Such a head
over-calls the rare class: at `p ≥ 0.5` the 150-crop random check of reported violations (`eval150/`) gave precision **0.50**,
no better than the model it replaced. Shifting the prior (odds 7% vs ~25%) puts the cut-off near 0.8; at `p ≥ 0.8` the same
sample gives precision **0.78 (95% CI 0.64–0.87)**, 35 heavy of 45 decidable crops, 20 more unsure (bounds 0.54–0.85).

| Threshold | Reported crops in the 150 sample | Precision | Note |
|---|---|---|---|
| ≥ 0.5 | 150 | 0.50 (51/101) | first attempt |
| **≥ 0.8** | 65 | **0.78** (35/45) | used; chosen from the prior shift, then checked on the sample |
| ≥ 0.95 | 16 | 0.93 (13/14) | evidence images use this level |

## Compared with the models tried

Camera-grouped splits on the 328 decidable crops, mean of 5 seeds, heavy F1 (`small500/README.md`):

| Model | F1 | Params | Speed, ANE crops/s |
|---|---|---|---|
| MobileNetV4-S / M, EfficientNet-B0, ConvNeXt-Atto, FastViT-T8 (fine-tuned) | 0.34–0.58 | 2.5–8.4 M | 1,961–7,783 |
| Previous classifier: CLIP ViT-B/16 fine-tuned on 2,450 crops, p ≥ 0.6 | 0.57 | 85.8 M | 127 |
| **DINOv2-Small frozen + logistic regression** | **0.72** | 21.6 M | 281 |

With ~200 training crops, fine-tuning small ImageNet backbones does not beat the previous model; a strong frozen feature
extractor with a linear head does. The ± across seeds is about 0.07, so treat differences under 0.05 as noise.

## Known errors

- Passenger vans, box-body pickups and small 4-wheel box trucks are the common false positives; buses and tuk-tuks follow.
- Wrong reported crops in the 150 sample: 5 light vehicles, 4 not vehicles, 1 bus out of 45 decidable at p ≥ 0.8.
- 6- vs 10-wheel (`heavy_type`) comes from a zero-shot prompt, not this model; treat it as rough. No wheel count is possible at this size.
- Night (after ~19:00) is thin: only 24 of the 328 labelled crops, 6 of them heavy.
- Recall is not measured: the heavy share of the 92,683 background candidates is too small to estimate from a 500-crop sample.

## Intended use

Ranking cameras and time windows for enforcement, and measuring trends. **Not** evidence against a single vehicle: every
crop shown as a violation must be checked by a person.

## Previous classifier (kept for reference)

CLIP ViT-B/16 (`timm vit_base_patch16_clip_224.datacompxl`) fully fine-tuned on a CUDA GPU with Thailand-vehicles-2024 crops
degraded to CCTV quality plus 450 hand labels (`train_gpu.py`, `classify_vit.py`, weights `truck_clipvitb.pt` in the release).
On its own 90-crop holdout (29 heavy) it scored precision 0.65 / recall 0.69 at `p ≥ 0.6`. On a fresh 250-crop sample of its
reported violations (`eval500/`) the precision was **0.51** (CI 0.43–0.59; 0.71 at `p ≥ 0.95`): the holdout came from an
active-learning pool with many clear trucks and overstated what the pipeline reports.
