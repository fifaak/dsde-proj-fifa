"""Score the 500-crop evaluation sample with the labels in labels_sonnet.csv. Run from the repo root.
precision = share of REPORTED violations (stratum A: in_ban6, p_heavy >= 0.6) whose crop is a heavy truck.
recall    = TP / (TP + FN) over candidates, with strata re-weighted to their population sizes.
Unsure crops (U) are excluded from the headline numbers and used as lower/upper bounds.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).parent
s = pd.read_csv(D / "sample.csv").merge(pd.read_csv(D / "labels_sonnet.csv"), on="id")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


A = s[s.stratum == "A"]
sure = A[A.label != "U"]
k, n = int((sure.label == "H").sum()), len(sure)
res = {"labeller": "Claude Sonnet 5.5 (single pass, blind to stratum, shuffled sheets)", "n_total": len(s)}
lo, hi = wilson(k, n)
res["precision"] = {"value": round(k / n, 3), "ci95": [round(lo, 3), round(hi, 3)], "heavy": k, "sure": n,
                    "unsure": int((A.label == "U").sum()), "sampled": len(A),
                    "bounds_if_unsure_all_wrong_or_all_right": [round(k / len(A), 3),
                                                               round((k + (A.label == "U").sum()) / len(A), 3)],
                    "population_violations": int(A.pop_size.iloc[0])}
res["wrong_when_reported_heavy"] = sure[sure.label != "H"].label.value_counts().to_dict()
bins = pd.cut(A.p_heavy, [0.6, 0.8, 0.95, 1.0001], right=False)
res["precision_by_p_heavy"] = {str(b): {"heavy": int(((g.label == "H")).sum()), "sure": int((g.label != "U").sum()),
                                        "precision": round(float((g.label == "H").sum() / max((g.label != "U").sum(), 1)), 3)}
                               for b, g in A.groupby(bins, observed=True)}
# recall: weighted heavy share in each stratum among sure labels
est = {}
for st, g in s.groupby("stratum"):
    sg = g[g.label != "U"]
    est[st] = (g.pop_size.iloc[0], (sg.label == "H").mean(), len(sg))
tp = est["A"][0] * est["A"][1]
fn = sum(est[x][0] * est[x][1] for x in ("B1", "B2"))
res["recall_estimate"] = {"value": round(tp / (tp + fn), 3), "tp_est": round(tp), "fn_est": round(fn)}
rng = np.random.default_rng(0)
boots = []
for _ in range(2000):
    t = f = 0
    for st, g in s.groupby("stratum"):
        sg = g[g.label != "U"].sample(frac=1, replace=True, random_state=int(rng.integers(1e9)))
        share = (sg.label == "H").mean()
        if st == "A":
            t = g.pop_size.iloc[0] * share
        else:
            f += g.pop_size.iloc[0] * share
    boots.append(t / (t + f))
res["recall_estimate"]["ci95"] = [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]
res["heavy_share_in_missed_strata"] = {st: {"heavy": int((g.label == "H").sum()), "sure": int((g.label != "U").sum()),
                                           "unsure": int((g.label == "U").sum())} for st, g in s[s.stratum != "A"].groupby("stratum")}
res["label_counts"] = s.label.value_counts().to_dict()
(D / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
print(json.dumps(res, indent=2, ensure_ascii=False))
