# TODO — analysis (พัท)

**Criterion:** Component 2, Data Science: patterns, trends and insights from the prepared data.

## Status

- [x] EDA of the 61,319 images (`eda_cctv.ipynb` / `.html`): coverage, outages, image quality, lighting
- [x] Evaluation (`evaluation/`): camera-grouped 5-fold CV, day vs night, rain vs sightings and detection quality,
      road hotspots (`road_ranking.csv`, `road_hotspots.png`)
- [x] Ban effect, reproducible (`ban_effect.py` → `ban_effect/`): weekday-vs-weekend difference-in-differences,
      ratio 0.84 (95% CI 0.67–1.04, cluster bootstrap by camera; 0.95 with the previous classifier); hourly profile figure; per-camera ban vs midday
      rates (`by_camera.csv`)

- [x] `eda_cctv.ipynb` re-run end to end from `analysis (พัท)/` after the folder rename (4 Dec 2026)
- [x] Figures on the slides (EDA heatmap, quality issues, ban profile, hourly and camera charts) and the video script

## Left open

- Only 2 weekend days, so the ban-effect interval stays wide; more weeks of data would settle it.
