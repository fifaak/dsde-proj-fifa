# eval150 — precision of the new pipeline's reported violations

After swapping in the DINOv2-S head, a simple random sample of 150 of the reported violations (weekday, in the zone, 6-wheel
ban windows, `p_heavy ≥ 0.5`), excluding every crop of the 500-crop set used for training and model selection.
Labels: Claude Sonnet 5.5, one pass, ids per category in `labels_lists.py` (unlisted = light). Not human-verified.

| Threshold on `p_heavy` | Reported crops | Precision (decidable) | 95% CI | Unsure |
|---|---|---|---|---|
| ≥ 0.5 (first attempt) | 150 | **0.50** (51 / 101) | 0.41–0.60 | 49 |
| **≥ 0.8 (used)** | 65 | **0.78** (35 / 45) | 0.64–0.87 | 20 → bounds 0.54–0.85 |

The first attempt at 0.5 was no better than the old classifier (0.51): the head was trained on a set that is 29% heavy,
but only ~7% of candidate boxes are heavy, so it over-calls. Correcting the prior (odds 7% vs ~25% effective) puts the
cut-off near 0.8, which is what the pipeline now uses. The sample then confirms it; 0.8 was not tuned on the sample.
Crops that the old model also called heavy are 0.96 precise, new-only ones 0.53.

Reproduce: `sample.py` (needs `data_out/vehicles_vitb_old.parquet` kept from before the swap), `score.py`.
