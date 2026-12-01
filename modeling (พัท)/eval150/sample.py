"""Fresh precision check of the NEW pipeline (DINOv2-S head): a simple random sample of 150 reported violations
(in_ban6 sightings), excluding every crop used to train or select the model (the 500-crop eval set).
Writes eval150/sample.csv and numbered sheets (25 crops each). Run from the repo root."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent
N, SEED, CELL = 150, 77, 230
h = pd.read_parquet("data_out/heavy_sightings.parquet")
v = h[h.in_ban6].copy()
old = pd.read_parquet("data_out/vehicles_vitb_old.parquet")
old["key"] = old.path + "|" + old.x1.round().astype(int).astype(str) + "|" + old.y1.round().astype(int).astype(str)
v["key"] = v.path + "|" + v.x1.round().astype(int).astype(str) + "|" + v.y1.round().astype(int).astype(str)
seen = pd.read_csv("modeling (พัท)/eval500/sample.csv")
seen_keys = set(seen.path + "|" + seen.x1.round().astype(int).astype(str) + "|" + seen.y1.round().astype(int).astype(str))
v = v[~v.key.isin(seen_keys)]
old_heavy = set(old[old.vclass == "heavy"].key)
v["old_heavy"] = v.key.isin(old_heavy)
s = v.sample(N, random_state=SEED).sample(frac=1, random_state=SEED).reset_index(drop=True)
s["id"] = np.arange(1, N + 1)
s["pop_size"] = len(v)
s[["id", "path", "camera_id", "timestamp", "x1", "y1", "x2", "y2", "p_heavy", "cls", "conf", "old_heavy", "pop_size"]].to_csv(
    OUT / "sample.csv", index=False)
(OUT / "sheets").mkdir(exist_ok=True)
font = ImageFont.truetype("/System/Library/Fonts/SukhumvitSet.ttc", 26)
for k in range(0, N, 25):
    sh = Image.new("RGB", (5 * CELL, 5 * CELL), (28, 32, 36))
    for j, r in enumerate(s.iloc[k:k + 25].itertuples()):
        im = Image.open(r.path).convert("RGB")
        w, hh = r.x2 - r.x1, r.y2 - r.y1
        c = im.crop((max(0, r.x1 - .25 * w), max(0, r.y1 - .25 * hh), min(im.width, r.x2 + .25 * w), min(im.height, r.y2 + .25 * hh)))
        sc = (CELL - 6) / max(c.size)
        c = c.resize((max(1, round(c.width * sc)), max(1, round(c.height * sc))), Image.BICUBIC)
        x, y = (j % 5) * CELL, (j // 5) * CELL
        sh.paste(c, (x + (CELL - c.width) // 2, y + (CELL - c.height) // 2))
        d = ImageDraw.Draw(sh)
        d.rectangle([x, y, x + 52, y + 32], fill=(229, 72, 77))
        d.text((x + 6, y + 1), str(r.id), fill="white", font=font)
    sh.save(OUT / "sheets" / f"sheet_{k // 25 + 1}.jpg", quality=88)
print("population (new reported violations, minus the 500 crops):", len(v), "| also heavy in the old model:",
      int(v.old_heavy.mean() * 100), "%")
