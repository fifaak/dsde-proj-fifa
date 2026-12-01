"""Verification pass: group crops by their assigned label (id printed on every crop) so mislabels stand out.
Writes eval500/verify/<label>_NN.jpg. Run from the repo root."""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

D = Path(__file__).parent
s = pd.read_csv(D / "sample.csv").merge(pd.read_csv(D / "labels_sonnet.csv"), on="id")
(D / "verify").mkdir(exist_ok=True)
for old in (D / "verify").glob("*.jpg"):
    old.unlink()
font = ImageFont.truetype("/System/Library/Fonts/SukhumvitSet.ttc", 24)
COLS, ROWS, CELL = 8, 5, 190
for lab, g in s.groupby("label"):
    for k in range(0, len(g), COLS * ROWS):
        ch = g.iloc[k:k + COLS * ROWS]
        sh = Image.new("RGB", (COLS * CELL, ROWS * CELL), (28, 32, 36))
        for j, r in enumerate(ch.itertuples()):
            im = Image.open(r.path).convert("RGB")
            w, h = r.x2 - r.x1, r.y2 - r.y1
            c = im.crop((max(0, r.x1 - .2 * w), max(0, r.y1 - .2 * h), min(im.width, r.x2 + .2 * w), min(im.height, r.y2 + .2 * h)))
            sc = (CELL - 8) / max(c.size)
            c = c.resize((max(1, round(c.width * sc)), max(1, round(c.height * sc))), Image.BICUBIC)
            x, y = (j % COLS) * CELL, (j // COLS) * CELL
            sh.paste(c, (x + (CELL - c.width) // 2, y + (CELL - c.height) // 2))
            d = ImageDraw.Draw(sh)
            d.rectangle([x, y, x + 46, y + 28], fill=(229, 72, 77))
            d.text((x + 4, y), str(r.id), fill="white", font=font)
        sh.save(D / "verify" / f"{lab}_{k // (COLS * ROWS) + 1:02d}.jpg", quality=88)
print(s.label.value_counts().to_dict())
