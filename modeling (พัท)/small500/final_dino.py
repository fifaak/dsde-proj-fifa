"""Final model: frozen DINOv2-Small (timm vit_small_patch14_dinov2.lvd142m, 224 px) + logistic regression head.
1. 5-fold camera-grouped out-of-fold predictions on all 328 usable crops -> honest estimate, plus what the model does as
   a filter on the 250 reported-violation crops (stratum A).
2. Fit on all 328 crops and save the head to models/truck_dinov2s_lr.joblib (feature extractor is the public checkpoint).
Run from this folder:  python final_dino.py
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import train_small as T

NAME = "vit_small_patch14_dinov2.lvd142m"
C = 0.03
d, x = T.load()
y = d.label.map(T.CODE).to_numpy()
yh = y == 2
m = timm.create_model(NAME, pretrained=True, num_classes=0, img_size=224).to(T.DEV).eval()
mean = torch.tensor(m.pretrained_cfg["mean"], device=T.DEV).view(1, 3, 1, 1)
std = torch.tensor(m.pretrained_cfg["std"], device=T.DEV).view(1, 3, 1, 1)
X = T.tensors(x, mean, std)
with torch.no_grad():
    f = torch.cat([m(X[i:i + 64]) for i in range(0, len(X), 64)]).cpu().numpy()
    ff = torch.cat([m(X[i:i + 64].flip(3)) for i in range(0, len(X), 64)]).cpu().numpy()


def fit(idx):
    sc = StandardScaler().fit(f[idx])
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    clf.fit(sc.transform(np.vstack([f[idx], ff[idx]])), np.r_[y[idx], y[idx]])
    return sc, clf


oof = np.zeros(len(d))
for tr, te in GroupKFold(5).split(d, groups=d.camera_id):
    sc, clf = fit(tr)
    oof[te] = clf.predict_proba(sc.transform(f[te]))[:, 2]
res = {"n": len(d), "heavy": int(yh.sum()), "C": C}
for th in (0.3, 0.4, 0.5, 0.6, 0.7):
    r = T.metrics(oof, yh, th)
    res[f"oof_th{th}"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}
base = T.metrics(d.p_heavy.to_numpy(), yh, 0.6)
res["current_vitb_th0.6_same_crops"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in base.items()}
A = (d.stratum == "A").to_numpy()                          # the 250 reported violations (decidable ones)
res["stratum_A"] = {"decidable": int(A.sum()), "heavy": int(yh[A].sum()), "precision_now": round(yh[A].mean(), 3)}
for th in (0.5, 0.6, 0.7):
    keep = A & (oof >= th)
    res["stratum_A"][f"filter_th{th}"] = {"kept": int(keep.sum()), "heavy_kept": int(yh[keep].sum()),
                                           "precision": round(float(yh[keep].mean()), 3),
                                           "share_of_true_heavy_kept": round(float(yh[keep].sum() / yh[A].sum()), 3)}
sc, clf = fit(np.arange(len(d)))
joblib.dump({"backbone": NAME, "size": 224, "mean": m.pretrained_cfg["mean"], "std": m.pretrained_cfg["std"],
             "scaler": sc, "clf": clf, "classes": T.CLASSES, "C": C, "trained_on": "eval500, 328 decidable crops"},
            T.HERE.parents[1] / "models" / "truck_dinov2s_lr.joblib")
(T.HERE / "final_results.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
