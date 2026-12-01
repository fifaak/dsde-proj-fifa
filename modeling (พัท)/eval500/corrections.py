"""Corrections found in the verification pass (crops grouped by assigned label, id printed on each crop).
First pass was typed from memory in blocks of 25 and a few blocks slipped by one position; every H, L, B and O crop
was re-checked against its id. Run from the repo root to apply to labels_sonnet.csv (idempotent)."""
import pandas as pd

FIX = {466: "L", 172: "U", 439: "U", 463: "U", 467: "U", 471: "O",           # was H
       149: "U", 151: "U", 378: "U", 443: "U", 429: "U", 465: "U", 101: "U",  # was L (too small / ambiguous)
       470: "U", 171: "L", 474: "L"}                                           # was B / O
p = "modeling (พัท)/eval500/labels_sonnet.csv"
l = pd.read_csv(p)
for k, v in FIX.items():
    l.loc[l.id == k, "label"] = v
l.to_csv(p, index=False)
print(l.label.value_counts().to_dict())
