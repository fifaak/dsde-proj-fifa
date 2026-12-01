# TruckLens — Bangkok CCTV truck-ban monitor

Turns 61,319 raw BMA CCTV snapshots (100 cameras, 25–31 Aug 2026, 06:00–21:00, ~10 min interval) into
heavy-truck sightings, checks them against the inner-Bangkok truck-ban windows, and shows the result in a dashboard.

## Repository layout (one folder per role)

| Folder | Role / owner | Contents |
|---|---|---|
| `scraping (เพา)/` | Web scraping — เพา | geocoding, ban zone, (TODO) weather, official rules, BMA camera list — see `scraping (เพา)/README.md` |
| `pipeline (เก้อ)/` | Data engineering — เก้อ | clean → detect → classify → ban rules |
| `config/` | Data engineering | `ban_rules.json`, `ban_zone.geojson` |
| `modeling (พัท)/` | Data science — พัท | hand labels, training (`train_gpu.py` on CUDA GPU), model evaluation |
| `analysis (พัท)/` | Data science — พัท | EDA notebook (`eda_cctv.ipynb` / `.html`) |
| `dashboard (เต้)/` | BI — เต้ | Streamlit app, violation time-lapse clip |
| `insights (ม่อน)/` | Insights — ม่อน | findings + limitations write-up |
| `docs (ฟีฟ่า)/` | PM — ฟีฟ่า | architecture diagram + data contracts (`docs (ฟีฟ่า)/architecture.md`), slides, video |
| `data_out/` | shared | stage outputs = contracts between folders (see `docs (ฟีฟ่า)/architecture.md`) |

Owners are listed in `.github/CODEOWNERS` (fill in GitHub usernames). Work on a branch and open a PR.

**Remaining work:** each role folder has a `TODO.md` checklist mapped to the course criteria; timeline and
submission checklist are in `docs (ฟีฟ่า)/TODO.md` (deadline Sun 6 Dec 2026).

## Pipeline

| Stage | Script | Model / method | Output | Time (M4 Pro) |
|---|---|---|---|---|
| 1. Clean + EDA | `pipeline (เก้อ)/extract_features.py`, `pipeline (เก้อ)/clean.py`, `analysis (พัท)/eda_cctv.ipynb` | filename parsing, image stats, cleaning rules of the EDA notebook §8 | `data_out/features.csv`, `data_out/images_clean.csv` (60,782 valid), `data_out/cameras.csv` | 20 s |
| 2. Detect vehicles | `pipeline (เก้อ)/detect.py` | YOLO11s → CoreML fp16 on Neural Engine | `data_out/detections.parquet` (526,748 boxes) | 3.5 min |
| 3a. Candidates | `pipeline (เก้อ)/classify_trucks.py embed` | truck/bus/large-car boxes + CLIP zero-shot scores | `data_out/candidates.parquet` | 8.5 min |
| 3b. Classify size | `pipeline (เก้อ)/classify_dino.py` | frozen DINOv2-Small features + logistic regression head trained on 328 labelled crops (`modeling (พัท)/small500/`) | `data_out/vehicles.parquet` | ~7 min |
| 4. Camera map + ban zone | `scraping (เพา)/geocode_cameras.py`, `scraping (เพา)/build_ban_zone.py` | Nominatim geocoding of camera landmarks; zone ≈ inside Ratchadaphisek ring road (+400 m) — **approximate, not the official map** | `data_out/cameras_geo.csv`, `config/ban_zone.geojson` | ~3 min |
| 4b. Join scraped data | `pipeline (เก้อ)/official_rules.py`, `pipeline (เก้อ)/join_scraped.py` | course camera coordinates + nearest road, camera ↔ ban zone (point in polygon), rain per camera-hour (ECMWF grid), temperature/cloud by hour, official 10-wheel rule + ring-road exemption | `data_out/context_camera_hour.csv`, `data_out/cameras_geo.csv`, `config/ban_rules.json` | 2 s |
| 5. Ban rules + aggregate | `pipeline (เก้อ)/rules.py`, `config/ban_rules.json` | static-object filter, weekday/ban windows, in-zone only, + zone/weather columns | `data_out/heavy_sightings.parquet`, `data_out/agg_camera_hour.csv` | 5 s |
| Checks | `pipeline (เก้อ)/validate.py` | schema, nulls, keys, time range, row counts reconciled between stages | pass / fail per file | 3 s |
| 6. Dashboard | `dashboard (เต้)/app.py` | Streamlit + Plotly | — | — |
| 7. Violation clip | `dashboard (เต้)/make_timelapse.py` | matplotlib + ffmpeg; only weekday 6-wheel ban windows, only trucks inside the zone | `data_out/truck_violations.mp4` (1080p, 40 s) | 1 min |

Ban flags apply only to cameras inside the zone (94/100); `in_zone` comes from `config/ban_zone.geojson` via
`pipeline (เก้อ)/join_scraped.py`. Run everything from the repo root. Setup: [`SETUP.md`](SETUP.md).

```bash
make setup && make models && make data
make all
make flow
make dashboard
make clip
```

**Model weights** are in the GitHub Release
[`models-v1`](https://github.com/fifaak/dsde-proj-fifa/releases/tag/models-v1) (git caps files at 100 MB):
`yolo11s.pt` and the CoreML packages `yolo11s_nonms.mlpackage` and `clip_ViT-B-16.mlpackage`. The current classifier head
`models/truck_dinov2s_lr.joblib` (17 KB) is in git; its backbone is the public timm checkpoint. The earlier classifier
(`truck_clipvitb.pt`, fine-tuned CLIP ViT-B, 343 MB) stays in the release for reference. Fetch the weights with:

```bash
bash models/download.sh
```

The same release holds the raw CCTV images (`cctv_images.zip`, 61,319 images, 1.6 GB). Fetch them into
`data/cctv_images/` along with the weights:

```bash
bash models/download.sh --data
```

It also holds `candidates_emb.npy` (CLIP embeddings of the candidate crops, 117 MB). Not published: the Thai-vehicles
dataset zip (get it from Roboflow, Thailand-vehicles-2024).

## Model quality (be honest about it)

- YOLO11s CoreML output matches Ultralytics' own CoreML runner on 98% of boxes (≤2 px).
- Heavy-truck (6+ wheels) classifier: frozen DINOv2-Small + logistic regression (`modeling (พัท)/MODEL.md`). Measured on a
  random sample of 150 reported violations (`modeling (พัท)/eval150/`, AI-labelled): **precision 0.78 (95% CI 0.64–0.87) at
  p_heavy ≥ 0.8**; 0.50 at the first-tried 0.5 (the head over-calls the rare class, so the cut-off follows the 7% prior).
  Recall is not measurable from a 500-crop sample. The earlier fine-tuned CLIP ViT-B scored 0.65 / 0.69 on its own 90-crop
  holdout but 0.51 on a fresh sample of its reported violations (`modeling (พัท)/eval500/`). Labels are one pass by
  Claude Sonnet 5.5, not human-verified; the 450 older hand labels are in `modeling (พัท)/labels/labels.csv`.
- 6- vs 10-wheel cannot be separated reliably at 352×288 → all heavy trucks use the 6-wheel ban windows.
- Main confusions: passenger vans/minibuses, box-body pickups (4-wheel), partially visible buses.
- Use the numbers to compare hours and cameras, **not** as evidence against individual vehicles (no plates readable).

## First results (DINOv2-S classifier, ban zone applied)

- 8,781 heavy boxes after the classifier, 8,445 sightings after removing 336 static boxes (parked trucks, on-screen
  labels); **1,782** fall inside the ban zone during weekday 6-wheel ban windows (3,028 with the previous classifier,
  which was no more precise: 0.51 vs 0.78 now).
- Weekday heavy-truck rate: 0.09–0.14 per frame at 06–08, peak ~0.25 at 10–11, 0.13–0.17 at 16–17, low after 19:00.
- In-zone cameras, ratio of (ban hours / 10–14h) weekday vs weekend = **0.84 (95% CI 0.67–1.04, cluster bootstrap
  by camera)** → a possible modest drop in ban hours, but the interval still includes 1 (0.95 with the previous
  classifier). Reproduce with `python "analysis (พัท)/ban_effect.py"` (figures in `analysis (พัท)/ban_effect/`). Only 2
  weekend days, so weak evidence either way.
- 73–75% of sightings fall in 07–09 and 16–18 h whichever way they are counted; 18 of 94 cameras give half of them.
- Cameras with most in-zone ban-window sightings: 26, 75, 11, 188, 68, 112, 119 (camera 11 still mixes in passenger vans).

## Next

- `scraping (เพา)/`: weather, official ban rules/zone, BMA camera list (required: ≥3 sources or 1 with Playwright).
- `pipeline (เก้อ)/`: re-run `make all` when scraped files land (`data_out/weather_hourly.csv`, official `config/ban_zone.geojson` / `config/ban_rules.json`, BMA `data_out/cameras_geo.csv`).
- `insights (ม่อน)/` + `docs (ฟีฟ่า)/`: findings, slides, 15-min video, submission by Sun 6 Dec 2026.
