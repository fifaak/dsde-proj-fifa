# scraping (เพา)/ — web scraping (required task)

Course rule: **≥3 sources** with simple scraping (เพา)/APIs, or **1 source** that needs Playwright/Selenium/Crawlee.
This part does not count toward Data Engineering.

| Source | Status | Script | Output |
|---|---|---|---|
| OpenStreetMap Nominatim — camera landmark geocoding | done | `geocode_cameras.py` | `data_out/cameras_geo.csv` |
| Ban zone from geocoded ring-road junctions (approximate) | done | `build_ban_zone.py` | `config/ban_zone.geojson` |
| Open-Meteo Historical Weather API — hourly rain per camera, 25–31 Aug 2026 | done | `external_data/collect.py rain` | `external_data/data/rain_hourly.csv`, `data_out/weather_hourly.csv` |
| OpenStreetMap roads (BBBike extract) — nearest named road per camera | done | `external_data/collect.py cameras`, `roads.py` | `external_data/data/cameras.csv` |
| Official truck rules from PDFs (สนข. report, ราชกิจจานุเบกษา), SHA-256 checked | done | `external_data/collect.py rules`, `rules.py` | `external_data/data/truck_rules.csv` → `config/ban_rules.json` |
| BMA Traffic camera list (Playwright; needs a Thai IP) | not done (optional) | | course camera coordinates are used instead |

Keep output columns as listed so `pipeline (เก้อ)/rules.py` and the dashboard keep working.
Nominatim policy: ≤1 request/s, results cached in `data_out/geocode_cache.json`.
