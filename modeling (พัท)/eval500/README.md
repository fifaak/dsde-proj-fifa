# eval500 — precision of the reported violations on a fresh sample

The 450 hand labels were chosen with the model's help (250 stratified by zero-shot class, 200 by active learning), so
they say little about the crops the pipeline actually reports. This sample is drawn from the pipeline output itself.

| Stratum | Population | Sampled | Used for |
|---|---|---|---|
| A: reported violations (`in_ban6`, `p_heavy ≥ 0.6`) | 3,002 | 250 | precision of what the dashboard shows |
| B1: not heavy, `0.2 ≤ p_heavy < 0.6`, box height ≥ 20 px | 7,843 | 125 | recall (rough) |
| B2: not heavy, `p_heavy < 0.2`, box height ≥ 20 px | 92,683 | 125 | recall (rough) |

None of the 450 original labelled boxes is in the sample. Crops were shuffled across 20 numbered sheets (25 each), so
the labeller did not see which stratum a crop came from.

## Labels

`labels_sonnet.csv` — one pass by **Claude Sonnet 5.5** looking at each crop: `H` heavy truck (6+ wheels: clearly
larger than a pickup or van), `L` light (car, SUV, van, pickup, small 4-wheel truck, taxi), `B` bus, `O` other (not a
vehicle, tuk-tuk, motorbike), `U` unsure (too small, blurred or cut off to decide; box trucks whose wheels cannot be counted).

First pass was typed from memory in blocks of 25 and some blocks slipped by one position. `verify_sheets.py` regroups all
crops by their assigned label with the id printed on each crop; every H, L, B and O crop was re-checked against its id and
`corrections.py` records the 16 changes. The `U` crops were not re-checked one by one.
**These are AI labels, not human ground truth.** The team should spot-check at least 50 (`team_verdict` column is not
needed: edit `labels_sonnet.csv` directly and re-run `score.py`).

## Results (`results.json`)

- **Precision of reported violations: 0.51 (95% Wilson CI 0.43–0.59)** = 77 heavy / 151 decidable. 99 of the 250 crops
  were `U`; if all were wrong the precision would be 0.31, if all right 0.70. Wrong ones: 60 light (vans, pickups, SUVs),
  10 buses, 4 not-vehicle.
- By model confidence: `p_heavy` 0.6–0.8 → 0.31, 0.8–0.95 → 0.40, ≥ 0.95 → 0.71. A higher threshold buys precision.
- **Recall cannot be estimated reliably.** The estimate (0.20, CI 0.13–0.37) is driven by the 92,683-crop B2 stratum:
  5 `H` in 102 decidable crops, weighted by population, is ~4,500 "missed" trucks, and a 3–5% labelling error rate
  alone would produce that. Treat it as "recall is unknown, plausibly low", not a measurement.

Why it differs from the 0.65 / 0.69 in `MODEL.md`: that holdout (90 crops, 29 heavy) came from the active-learning pool and
contains far more clear trucks than the crops the pipeline reports.

Reproduce: `python "modeling (พัท)/eval500/sample.py"` (needs `data/cctv_images`), view the sheets, then `score.py`.
