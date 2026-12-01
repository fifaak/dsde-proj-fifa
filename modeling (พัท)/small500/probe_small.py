"""Linear probes on frozen backbones (seconds to train) with the same camera-grouped splits and metrics as train_small.py.
    python "modeling (พัท)/small500/probe_small.py" fastvit_t8 vit_small_patch14_dinov2.lvd142m ...
Appends to small500/runs_probe.csv.
"""
import sys

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import train_small as T

d, x = T.load()
y = d.label.map(T.CODE).to_numpy()
yh = y == 2
rows = []
for name in sys.argv[1:]:
    kw = {"img_size": 224} if "dinov2" in name else {}
    m = timm.create_model(name, pretrained=True, num_classes=0, **kw).to(T.DEV).eval()
    cfg = m.pretrained_cfg
    mean = torch.tensor(cfg["mean"], device=T.DEV).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=T.DEV).view(1, 3, 1, 1)
    X = T.tensors(x, mean, std)
    with torch.no_grad():
        feats = torch.cat([m(X[i:i + 64]) for i in range(0, len(X), 64)]).cpu().numpy()
        feats_f = torch.cat([m(X[i:i + 64].flip(3)) for i in range(0, len(X), 64)]).cpu().numpy()   # flip as augmentation
    for seed in range(5):
        tr, va, te = T.split(d, seed)
        sc = StandardScaler().fit(feats[tr])
        best = (-1, None)
        for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(sc.transform(np.vstack([feats[tr], feats_f[tr]])), np.r_[y[tr], y[tr]])
            pv = clf.predict_proba(sc.transform(feats[va]))[:, 2]
            f1 = T.metrics(pv, yh[va], T.best_threshold(pv, yh[va]))["f1"]
            if f1 > best[0]:
                best = (f1, clf)
        clf = best[1]
        th = T.best_threshold(clf.predict_proba(sc.transform(feats[va]))[:, 2], yh[va])
        pt = clf.predict_proba(sc.transform(feats[te]))[:, 2]
        mt = T.metrics(pt, yh[te], th)
        bt = T.metrics(d.p_heavy.to_numpy()[te], yh[te], 0.6)
        rows.append({"model": name + " (frozen+LR)", "seed": seed, "test_precision": mt["precision"], "test_recall": mt["recall"],
                     "test_f1": mt["f1"], "base_test_f1": bt["f1"], "test_heavy": int(yh[te].sum()), "feat_dim": feats.shape[1]})
    r = pd.DataFrame(rows)[lambda q: q.model == name + " (frozen+LR)"]
    print(f"{name:42s} P {r.test_precision.mean():.2f} R {r.test_recall.mean():.2f} F1 {r.test_f1.mean():.2f} ± {r.test_f1.std():.2f}", flush=True)
pd.DataFrame(rows).to_csv(T.HERE / "runs_probe.csv", index=False)
