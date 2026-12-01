"""Precision of the reported violations of the NEW pipeline (DINOv2-S head) from the 150-crop random sample.
Labels: labels_lists.py (id lists; everything not listed is L). H = heavy truck, B bus, O not a vehicle / tuk-tuk,
U unsure (excluded from the point estimate, used for bounds), L light. Run from the repo root."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).parent
sys.path.insert(0, str(D))
import labels_lists as L

s = pd.read_csv(D / "sample.csv")
s["label"] = [("H" if i in L.H else "B" if i in L.B else "O" if i in L.O else "U" if i in L.U else "L") for i in s.id]
sure = s[s.label != "U"]
k, n = int((sure.label == "H").sum()), len(sure)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


res = {"n": len(s), "population": int(s.pop_size.iloc[0]), "labels": s.label.value_counts().to_dict(),
       "precision": {"value": round(k / n, 3), "ci95": wilson(k, n), "heavy": k, "decidable": n},
       "bounds_unsure_all_wrong_or_right": [round(k / len(s), 3), round((k + (s.label == "U").sum()) / len(s), 3)],
       "by_old_model": {str(b): {"n": int(len(g)), "heavy": int((g.label == "H").sum()), "decidable": int((g.label != "U").sum()),
                                 "precision": round(float((g.label == "H").sum() / max((g.label != "U").sum(), 1)), 3)}
                        for b, g in s.groupby("old_heavy")},
       "by_p_heavy": {str(b): {"n": int(len(g)), "heavy": int((g.label == "H").sum()), "decidable": int((g.label != "U").sum()),
                               "precision": round(float((g.label == "H").sum() / max((g.label != "U").sum(), 1)), 3)}
                      for b, g in s.groupby(pd.cut(s.p_heavy, [0.5, 0.7, 0.9, 1.0001], right=False), observed=True)}}
g = s[s.p_heavy >= 0.8]
gs = g[g.label != "U"]
k8, n8 = int((gs.label == "H").sum()), len(gs)
res["at_threshold_0.8"] = {"n": len(g), "heavy": k8, "decidable": n8, "precision": round(k8 / n8, 3), "ci95": wilson(k8, n8),
                           "unsure": int((g.label == "U").sum()),
                           "bounds": [round(k8 / len(g), 3), round((k8 + (g.label == "U").sum()) / len(g), 3)],
                           "note": "0.8 comes from the prior-shift correction (about 7% heavy among candidates), not from this sample"}
(D / "results.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
