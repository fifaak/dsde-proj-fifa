"""Draw a fresh evaluation sample (never seen by training) and render numbered contact sheets for labelling.

Strata (all candidates from vehicles.parquet, minus the 450 hand-labelled boxes):
  A  the reported violations (in_ban6, p_heavy >= 0.6)            250 sampled -> precision of what we report
  B1 not heavy, 0.2 <= p_heavy < 0.6, box height >= 20 px         125 sampled -> recall
  B2 not heavy, p_heavy < 0.2,        box height >= 20 px         125 sampled -> recall
Run from the repo root:  python "modeling (พัท)/eval500/sample.py"
Writes eval500/sample.csv and eval500/sheets/sheet_XX.jpg (25 crops each, 5x5, numbered).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent
FONT = "/System/Library/Fonts/SukhumvitSet.ttc"
N = {"A": 250, "B1": 125, "B2": 125}
SEED, PER_SHEET, CELL = 2026, 25, 230

v = pd.read_parquet("data_out/vehicles.parquet")
h = pd.read_parquet("data_out/heavy_sightings.parquet")[["path", "x1", "y1", "in_ban6"]]
v = v.merge(h, on=["path", "x1", "y1"], how="left")
v["in_ban6"] = v.in_ban6.fillna(False).astype(bool)
lab = pd.read_csv("modeling (พัท)/labels/labels.csv")
seen = set(zip(lab.path, lab.x1.round(), lab.y1.round()))
v = v[[(p, round(a), round(b)) not in seen for p, a, b in zip(v.path, v.x1, v.y1)]]
v["hgt"] = v.y2 - v.y1
v["stratum"] = np.select([v.in_ban6 & (v.p_heavy >= 0.6), (v.p_heavy < 0.6) & (v.p_heavy >= 0.2) & (v.hgt >= 20),
                          (v.p_heavy < 0.2) & (v.hgt >= 20)], ["A", "B1", "B2"], "")
pop = v[v.stratum != ""].groupby("stratum").size().to_dict()
s = pd.concat([v[v.stratum == k].sample(n, random_state=SEED) for k, n in N.items()])
s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)      # shuffle so a sheet mixes strata (blind labelling)
s["id"] = np.arange(1, len(s) + 1)
s["pop_size"] = s.stratum.map(pop)
s["n_sampled"] = s.stratum.map(N)
s[["id", "path", "camera_id", "timestamp", "x1", "y1", "x2", "y2", "p_heavy", "cls", "conf", "stratum", "pop_size",
   "n_sampled"]].to_csv(OUT / "sample.csv", index=False)

(OUT / "sheets").mkdir(exist_ok=True)
font = ImageFont.truetype(FONT, 26)
for k in range(0, len(s), PER_SHEET):
    chunk = s.iloc[k:k + PER_SHEET]
    sheet = Image.new("RGB", (5 * CELL, 5 * CELL), (28, 32, 36))
    for j, r in enumerate(chunk.itertuples()):
        im = Image.open(r.path).convert("RGB")
        w, hh = r.x2 - r.x1, r.y2 - r.y1
        c = im.crop((max(0, r.x1 - .25 * w), max(0, r.y1 - .25 * hh), min(im.width, r.x2 + .25 * w),
                     min(im.height, r.y2 + .25 * hh)))
        sc = (CELL - 6) / max(c.size)
        c = c.resize((max(1, round(c.width * sc)), max(1, round(c.height * sc))), Image.BICUBIC)
        x, y = (j % 5) * CELL, (j // 5) * CELL
        sheet.paste(c, (x + (CELL - c.width) // 2, y + (CELL - c.height) // 2))
        d = ImageDraw.Draw(sheet)
        d.rectangle([x, y, x + 52, y + 32], fill=(229, 72, 77))
        d.text((x + 6, y + 1), str(r.id), fill="white", font=font)
    sheet.save(OUT / "sheets" / f"sheet_{k // PER_SHEET + 1:02d}.jpg", quality=88)
print("population", pop, "->", len(s), "crops,", -(-len(s) // PER_SHEET), "sheets")
