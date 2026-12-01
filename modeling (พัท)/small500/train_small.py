"""Small-model search on the 500-crop evaluation set (eval500): split by camera into train / valid / test, fine-tune
several efficient backbones on the Mac (MPS), pick on valid, report on test, compare with the current model.

Data: eval500/sample.csv + labels_sonnet.csv. Crops labelled U (unsure) cannot be used for training or scoring, so the
usable set is the H / L / B / O crops (see README). Splits are grouped by camera_id so no camera appears in two splits.

Run from the repo root (needs data/cctv_images):
    python "modeling (พัท)/small500/train_small.py" --models mobilenetv4_conv_small efficientnet_b0 --seeds 5
Writes small500/results.json and small500/runs.csv.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

HERE = Path(__file__).parent
EV = HERE.parent / "eval500"
CLASSES = ["light", "bus", "heavy", "other"]
CODE = {"L": 0, "B": 1, "H": 2, "O": 3}
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
SIZE = 224


def crop(path, x1, y1, x2, y2, pad=0.15):
    im = Image.open(path).convert("RGB")
    w, h = x2 - x1, y2 - y1
    c = im.crop((int(max(0, x1 - pad * w)), int(max(0, y1 - pad * h)), int(min(im.width, x2 + pad * w)),
                 int(min(im.height, y2 + pad * h))))
    s = max(c.size)
    sq = Image.new("RGB", (s, s), (124, 116, 104))
    sq.paste(c, ((s - c.width) // 2, (s - c.height) // 2))
    return np.asarray(sq.resize((SIZE, SIZE), Image.BICUBIC), np.uint8)


def load():
    cache = HERE / "crops.npz"
    d = pd.read_csv(EV / "sample.csv").merge(pd.read_csv(EV / "labels_sonnet.csv"), on="id")
    d = d[d.label != "U"].reset_index(drop=True)
    if cache.exists():
        z = np.load(cache)
        if len(z["x"]) == len(d):
            return d, z["x"]
    x = np.stack([crop(r.path, r.x1, r.y1, r.x2, r.y2) for r in d.itertuples()])
    np.savez_compressed(cache, x=x)
    return d, x


def split(d, seed):
    """60 / 20 / 20 by camera. First carve test, then valid from the rest."""
    g = d.camera_id.to_numpy()
    tv, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(d, groups=g))
    tr, va = next(GroupShuffleSplit(1, test_size=0.25, random_state=seed).split(d.iloc[tv], groups=g[tv]))
    return tv[tr], tv[va], te


def tensors(x, mean, std):
    t = torch.from_numpy(x).to(DEV).permute(0, 3, 1, 2).float() / 255
    return (t - mean) / std


def augment(t):
    """Cheap on-device augmentation: random flip, brightness/contrast jitter, small random resized crop."""
    b = t.shape[0]
    flip = torch.rand(b, device=t.device) < 0.5
    t = torch.where(flip[:, None, None, None], t.flip(3), t)
    t = t * (1 + 0.2 * (torch.rand(b, 1, 1, 1, device=t.device) - 0.5)) + 0.2 * (torch.rand(b, 1, 1, 1, device=t.device) - 0.5)
    s = float(np.random.uniform(0.8, 1.0))
    n = int(SIZE * s)
    i, j = np.random.randint(0, SIZE - n + 1, 2)
    return F.interpolate(t[:, :, i:i + n, j:j + n], size=(SIZE, SIZE), mode="bilinear", align_corners=False)


def metrics(p_heavy, y_heavy, th):
    pred = p_heavy >= th
    tp, fp, fn = int((pred & y_heavy).sum()), int((pred & ~y_heavy).sum()), int((~pred & y_heavy).sum())
    pr = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / max(pr + rc, 1e-9), "tp": tp, "fp": fp, "fn": fn}


def best_threshold(p, y):
    ths = np.linspace(0.2, 0.9, 36)
    return float(max(ths, key=lambda th: metrics(p, y, th)["f1"]))


def run(name, d, x, seed, epochs, lr, bs):
    tr, va, te = split(d, seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = timm.create_model(name, pretrained=True, num_classes=len(CLASSES)).to(DEV)
    cfg = m.pretrained_cfg
    mean = torch.tensor(cfg["mean"], device=DEV).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=DEV).view(1, 3, 1, 1)
    y = torch.tensor(d.label.map(CODE).to_numpy(), device=DEV)
    cnt = np.bincount(y[tr].cpu().numpy(), minlength=4) + 1
    w = torch.tensor(cnt.sum() / (4 * cnt), dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * -(-len(tr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.2)
    X = tensors(x, mean, std)
    t0 = time.time()
    best = (-1, None, None)
    for ep in range(epochs):
        m.train()
        perm = tr[np.random.permutation(len(tr))]
        for k in range(0, len(perm), bs):
            idx = perm[k:k + bs]
            if len(idx) < 2:
                continue
            loss = F.cross_entropy(m(augment(X[idx])), y[idx], weight=w, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            pv = torch.softmax(m(X[va]), 1)[:, 2].cpu().numpy()
        yv = (y[va] == 2).cpu().numpy()
        f1 = metrics(pv, yv, best_threshold(pv, yv))["f1"]
        if f1 > best[0]:
            best = (f1, {k: v.detach().clone() for k, v in m.state_dict().items()}, ep)
    train_s = time.time() - t0
    m.load_state_dict(best[1])
    m.eval()
    with torch.no_grad():
        P = torch.softmax(torch.cat([m(X[i:i + 64]) for i in range(0, len(X), 64)]), 1)[:, 2].cpu().numpy()
    yh = (y == 2).cpu().numpy()
    th = best_threshold(P[va], yh[va])
    out = {"model": name, "seed": seed, "train_s": round(train_s, 1), "best_epoch": best[2], "threshold": round(th, 2),
           "valid_f1": round(best[0], 3), "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
           "test_heavy": int(yh[te].sum()), **{f"test_{k}": round(v, 3) if isinstance(v, float) else v
                                               for k, v in metrics(P[te], yh[te], th).items()}}
    base = d.p_heavy.to_numpy()                          # current ViT-B, never trained on these crops
    out["base_test_precision"] = round(metrics(base[te], yh[te], 0.6)["precision"], 3)
    out["base_test_recall"] = round(metrics(base[te], yh[te], 0.6)["recall"], 3)
    out["base_test_f1"] = round(metrics(base[te], yh[te], 0.6)["f1"], 3)
    torch.save(best[1], HERE / f"{name}_seed{seed}.pt") if seed == 0 else None
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    d, x = load()
    print(len(d), "usable crops;", d.label.value_counts().to_dict(), "cameras", d.camera_id.nunique(), flush=True)
    rows = []
    for name in a.models:
        for seed in range(a.seeds):
            r = run(name, d, x, seed, a.epochs, a.lr, a.bs)
            rows.append(r)
            print(f"{name:26s} seed{seed} {r['train_s']:5.1f}s  test P {r['test_precision']:.2f} R {r['test_recall']:.2f} "
                  f"F1 {r['test_f1']:.2f} | current ViT-B P {r['base_test_precision']:.2f} R {r['base_test_recall']:.2f} "
                  f"F1 {r['base_test_f1']:.2f} (heavy in test {r['test_heavy']})", flush=True)
    df = pd.DataFrame(rows)
    old = HERE / "runs.csv"
    if old.exists():
        df = pd.concat([pd.read_csv(old), df]).drop_duplicates(["model", "seed"], keep="last")
    df.to_csv(old, index=False)
