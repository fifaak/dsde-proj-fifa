# TODO — analysis (พัท)

**Criterion:** Component 2, Data Science: patterns, trends and insights from the prepared data.

## Status

- [x] EDA of the 61,319 images (`eda_cctv.ipynb` / `.html`): coverage, outages, image quality, lighting
- [x] Evaluation (`evaluation/`): camera-grouped 5-fold CV, day vs night, rain vs sightings and detection quality,
      road hotspots (`road_ranking.csv`, `road_hotspots.png`)
- [x] Ban effect, reproducible (`ban_effect.py` → `ban_effect/`): weekday-vs-weekend difference-in-differences,
      ratio 0.95 (95% CI 0.81–1.10, cluster bootstrap by camera); hourly profile figure; per-camera ban vs midday
      rates (`by_camera.csv`)

## Remaining

- [ ] Re-run `eda_cctv.ipynb` from `analysis (พัท)/` to confirm the paths after the folder rename
- [ ] Pick 4–6 figures for the slides (suggested: `ban_effect/hourly_profile.png`, `evaluation/road_hotspots.png`,
      `evaluation/rain_sightings.png`, `evaluation/day_night.png`) and 1–2 min of video script
