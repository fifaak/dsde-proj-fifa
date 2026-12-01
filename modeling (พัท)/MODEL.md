# Model card — heavy-truck classifier (`truck_clipvitb.pt`)

## What it does

Second stage of the pipeline. YOLO11s finds vehicles in each 352×288 CCTV frame; candidate boxes (truck/bus with
height ≥ 20 px, or low-confidence cars with height ≥ 40 px) are cropped and this model sorts each crop into
`light / bus / heavy / other`. A crop counts as a heavy truck (6+ wheels) when `p_heavy ≥ 0.6`.

- Architecture: CLIP ViT-B/16 image encoder (timm `vit_base_patch16_clip_224.datacompxl`), fully fine-tuned, 4-way head
- Input: crop with 15% context, padded to square in the CLIP mean colour, resized to 224
- Weights: GitHub Release `models-v1` (343 MB) — `bash models/download.sh`
- Inference: `pipeline (เก้อ)/classify_vit.py`

## Training data

| Source | Size | Use |
|---|---|---|
| Thailand-vehicles-2024 (Roboflow), 11 classes mapped to 4 | crops from the train split | main training set; degraded to CCTV quality (24–70 px, JPEG quality 20–50) |
| Hand labels on our CCTV crops (`labels/labels.csv`) | 450 crops, 93 cameras | 360 for training (repeated ×6), 90 held out |

Class mapping: light truck, van/MPV, passenger car, light bus → `light`; medium/heavy bus → `bus`;
medium truck, heavy truck, semi-trailer, full trailer → `heavy`; motorcycle → `other`.

Training: CUDA GPU, fp16, OneCycle LR, `modeling (พัท)/train_gpu.py`.

## Results — 90-label holdout (29 heavy trucks)

| Model | Heavy precision | Heavy recall |
|---|---|---|
| Zero-shot CLIP | 0.39 | – |
| YOLOE (open-vocabulary) | 0.45–0.50 | – |
| ConvNeXt-V2-T fine-tuned | 0.58 | 0.62 |
| EfficientNet-B0 fine-tuned | 0.60 | 0.52 |
| CLIP linear probe | 0.64 | 0.55 |
| DINOv2 ViT-B linear probe | 0.64 | 0.55 |
| **CLIP ViT-B/16 fine-tuned (this model)** | **0.65** | **0.69** |

Camera-grouped 5-fold CV (all 450 labels) exists for the frozen CLIP + linear classifier: 61.6% 4-class accuracy,
heavy precision 58.4%, recall 66.7% (`analysis (พัท)/evaluation/README.md`). The full fine-tuning recipe has not
been cross-validated, and the published checkpoint was also fitted on the 360 training labels, so scoring it on all
450 labels is optimistic.

## Field test on the reported violations (500 fresh crops, AI-labelled)

Drawn from the pipeline output itself, not from the training pool; see `eval500/README.md`.

| | Value | Note |
|---|---|---|
| Precision of reported violations (`in_ban6`, p ≥ 0.6) | **0.51** (95% CI 0.43–0.59) | 77 heavy of 151 decidable; 99 of 250 unsure → bounds 0.31–0.70 |
| Precision at p ≥ 0.95 | 0.71 | 0.6–0.8: 0.31 · 0.8–0.95: 0.40 |
| Recall | not measurable here | dominated by 92,683 background crops; plausibly low |

Labels come from one pass by Claude Sonnet 5.5 and have not been verified by a person. The headline 0.65 / 0.69 above is
on a 90-crop holdout from the active-learning pool and overstates what the pipeline reports.

## Known errors

- Passenger vans, box pickups and buses are the common false positives (camera 11 on Ratchawithi mixes in vans).
- Taxis/sedans and roadside objects occasionally pass as heavy; a static-box filter in `rules.py` removes parked
  trucks and on-screen labels.
- 6-wheel vs 10-wheel (`heavy_type`) comes from a zero-shot prompt, not this model; treat it as rough.
- Night (after ~18:30) has only 33 labels; recall drops on dark frames.

## Intended use

Ranking cameras and time windows for enforcement, and measuring trends. **Not** evidence against a single vehicle:
every example shown as a violation must be checked by a person.
