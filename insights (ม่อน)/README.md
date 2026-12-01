# insights (ม่อน)/ — findings

Write-up of what the analysis shows, for the slides and the video. Raw numbers are in the root `README.md`
("First results"); figures can be exported from the dashboard or `analysis (พัท)/`.

## Evidence images

`evidence/` = 48 CCTV frames of heavy trucks **inside the ban zone during weekday ban windows** (top 10 cameras,
up to 5 different ban windows each, model confidence p ≥ 0.95), trucks boxed in red, with a caption.
`evidence/index.csv` lists camera, place, time and confidence; `evidence/contact_sheet.jpg` shows all of them.
Regenerate with `python "insights (ม่อน)/make_evidence.py"` (needs the raw images locally).
These are model detections, not verified violations: check each image before using it as an example.
The full list of 1,782 sightings is `data_out/heavy_sightings.parquet` (rows with `in_ban6 == True`).

## Draft findings (to refine)

1. **A possible modest drop, not a clear one.** In-zone weekday ban hours vs 10–14h, compared with the weekend:
   ratio 0.84 (95% CI 0.67–1.04, `analysis (พัท)/ban_effect.py`); the interval still includes 1, and there are only 2 weekend days.
2. **Hotspots.** 18 of 94 in-zone cameras give half the ban-window sightings; top: 26, 75, 11, 188, 68, 112, 119 (check camera 11: passenger vans).
3. **Volume.** 1,782 heavy-truck sightings inside the zone during weekday ban windows (≈ 1 frame / 10 min / camera);
   73–75% fall in 07–09 and 16–18 h.

The full write-up, with figures and recommendations, is `insights_README.md`.

## Limitations to state

- 7 days only (25–31 Aug 2026), 2 weekend days, 06:00–21:00, one snapshot every ~10 min.
- Heavy-truck classifier: precision ≈ 0.78 (CI 0.64–0.87) on 150 random reported crops, AI-labelled; recall not measured; 6 vs 10 wheels not separable.
- The ban zone is approximate (ring-road polygon); camera positions come from the course data.
- System outage 27 Aug 06:00–08:50; fewer labelled night crops (24 of 328) after ~19:00.

## TODO

- Join weather (rain) and official rules once `scraping (เพา)/` delivers them.
- 3–5 headline insights + recommendations (where/when to enforce).
