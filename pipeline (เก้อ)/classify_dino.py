"""Stage 3 (current): classify candidate boxes with frozen DINOv2-Small features + a logistic-regression head.

Model: timm `vit_small_patch14_dinov2.lvd142m` (public checkpoint, 21.6 M params, never fine-tuned) -> 384-d feature ->
StandardScaler + logistic regression trained on the 328 decidable crops of the 500-crop set (modeling (พัท)/small500/).
Training set (328 crops) is 29% heavy and the head is class-balanced, but only about 7% of the 114,548 candidate boxes
are heavy (weighted from the 500-crop sample). A classifier trained on a balanced mix over-calls the rare class, so the
decision threshold is shifted: the odds correction (7% vs ~25% effective prior) puts the cut-off near p_heavy = 0.8.
Measured on 150 random reported violations (modeling (พัท)/eval150/): precision 0.51 at p >= 0.5, 0.78 at p >= 0.8.
Labels are one AI pass (Claude Sonnet 5.5), not human.

Preprocessing matches training: crop box + 15% context, pad to square (124,116,104), bicubic to 224 px, ImageNet mean/std.
Decision: vclass = heavy if p_heavy >= HEAVY_TH, else the most likely of the other classes.
heavy_type (truck6 / truck10) still comes from the zero-shot CLIP scores in candidates.parquet (unvalidated).

Usage: python "pipeline (เก้อ)/classify_dino.py" data_out/candidates.parquet models/truck_dinov2s_lr.joblib data_out/vehicles.parquet
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

HEAVY_TH = 0.8
CLASSES = ["light", "bus", "heavy", "other"]
DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def crop_square(path_img, x1, y1, x2, y2, size, pad=0.15):
    w, h = x2 - x1, y2 - y1
    c = path_img.crop((int(max(0, x1 - pad * w)), int(max(0, y1 - pad * h)), int(min(path_img.width, x2 + pad * w)),
                       int(min(path_img.height, y2 + pad * h))))
    s = max(c.size)
    sq = Image.new("RGB", (s, s), (124, 116, 104))
    sq.paste(c, ((s - c.width) // 2, (s - c.height) // 2))
    return np.asarray(sq.resize((size, size), Image.BICUBIC), np.uint8)


def decide(cand, P, th=None):
    """Turn class probabilities (columns light, bus, heavy, other) into vclass / heavy_type for a candidates frame."""
    th = HEAVY_TH if th is None else th
    for j, c in enumerate(CLASSES):
        cand[f"p_{c}"] = P[:, j]
    other = P.copy()
    other[:, CLASSES.index("heavy")] = -1
    cand["vclass"] = np.where(P[:, CLASSES.index("heavy")] >= th, "heavy", np.array(CLASSES)[other.argmax(1)])
    cand["heavy_type"] = np.where(cand.vclass != "heavy", "",
                                  np.where(cand.zs_truck10 > cand.zs_truck6, "truck10", "truck6"))
    cand["classifier"] = f"vit_small_patch14_dinov2 frozen + logistic regression, heavy if p>={th}"
    return cand.drop(columns=[c for c in cand.columns if c.startswith("zs_") and c != "zs_class"])


def main():
    cand_path, head_path, out = sys.argv[1:4]
    cand = pd.read_parquet(cand_path)
    bundle = joblib.load(head_path)
    size = bundle["size"]
    m = timm.create_model(bundle["backbone"], pretrained=True, num_classes=0, img_size=size).to(DEV).eval()
    mean = torch.tensor(bundle["mean"], device=DEV).view(1, 3, 1, 1)
    std = torch.tensor(bundle["std"], device=DEV).view(1, 3, 1, 1)

    rows = cand.sort_values("path")
    order = rows.index.to_numpy()

    def render(chunk):                                       # decode each frame once, crop all its boxes
        ims = {p: Image.open(p).convert("RGB") for p in chunk.path.unique()}
        return np.stack([crop_square(ims[r.path], r.x1, r.y1, r.x2, r.y2, size) for r in chunk.itertuples()])

    BS = 128
    chunks = [rows.iloc[i:i + BS] for i in range(0, len(rows), BS)]
    feats, t0 = [], time.time()
    with ThreadPoolExecutor(os.cpu_count()) as pool, torch.no_grad():
        futs = [pool.submit(render, c) for c in chunks[:8]]
        for i in range(len(chunks)):
            x = torch.from_numpy(futs[i].result()).to(DEV).permute(0, 3, 1, 2).float() / 255
            if i + 8 < len(chunks):
                futs.append(pool.submit(render, chunks[i + 8]))
            futs[i] = None
            feats.append(m((x - mean) / std).float().cpu().numpy())
            if i % 100 == 0:
                done = (i + 1) * BS
                print(f"{done}/{len(rows)}  {done / (time.time() - t0):.0f} crops/s", flush=True)
    F = np.concatenate(feats)
    P = np.empty((len(cand), len(CLASSES)), np.float32)
    P[order] = bundle["clf"].predict_proba(bundle["scaler"].transform(F))
    decide(cand, P).to_parquet(out)
    print(f"done in {(time.time() - t0) / 60:.1f} min:", cand.vclass.value_counts().to_dict())


if __name__ == "__main__":
    main()
