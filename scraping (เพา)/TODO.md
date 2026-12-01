# TODO — scraping (เพา)

**Criterion:** Required task, graded separately from DE. Needs **≥3 sources** via simple scraping/APIs,
**or 1 source** that needs Playwright/Selenium/Crawlee. More relevant sources can earn extra points.

## Status — requirement met (4 sources)

- [x] Source 1 — OpenStreetMap Nominatim: camera landmark geocoding (`geocode_cameras.py` → `data_out/cameras_geo.csv`)
- [x] Source 2 — Open-Meteo Historical Weather API (ECMWF IFS): hourly rain per camera, 25–31 Aug 2026
      (`external_data/collect.py rain` → `external_data/data/rain_hourly.csv`; city-level `data_out/weather_hourly.csv`)
- [x] Source 3 — OpenStreetMap roads via BBBike extract: nearest named road per camera
      (`external_data/collect.py cameras`, `roads.py` → `external_data/data/cameras.csv`)
- [x] Source 4 — official truck rules from PDFs: สนข. report §4.1.2 and ราชกิจจานุเบกษา เล่ม 142 ตอนพิเศษ 31 ง
      (`external_data/collect.py rules`, `rules.py` → `external_data/data/truck_rules.csv`)
- [x] Scripts, re-run steps, join keys and licences documented in `external_data/README.md`
- [x] Joined into the pipeline by เก้อ (`pipeline (เก้อ)/join_scraped.py`, `official_rules.py`)

## Remaining

- [ ] Video: 1–2 min on how each source was collected (the 3 steps at the end of `external_data/README.md`)
- [ ] Official source for the 6-wheel area windows (06–09, 16–20 are not in `truck_rules.csv`); otherwise state it
      as an assumption on the limitations slide
- [ ] Optional: BMA Traffic camera list via Playwright (needs a Thai IP); public-holiday calendar
