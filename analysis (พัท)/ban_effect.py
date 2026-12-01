"""Does the truck ban reduce heavy trucks? Difference-in-differences on heavy sightings per frame.

Question: inside the ban zone, are heavy trucks rarer during the 6-wheel ban windows (06-09, 16-20) than at midday
(10-14), on weekdays (ban active) compared with the weekend (no ban)?

    ratio = [rate(ban hours) / rate(10-14h)] on weekdays  /  [rate(ban hours) / rate(10-14h)] on weekends

rate = heavy sightings / frames. A ratio well below 1 means the ban removes trucks beyond the normal daily pattern.
The 95% CI comes from a cluster bootstrap over cameras (2,000 resamples), because frames from one camera are not
independent.

Input: data_out/agg_camera_hour.csv (pipeline output). Run from the repo root:
    python "analysis (พัท)/ban_effect.py"
Output: analysis (พัท)/ban_effect/{results.json, hourly_profile.png, bootstrap.png, by_camera.csv}
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "ban_effect"
BAN_HOURS = [6, 7, 8, 16, 17, 18, 19]          # 6-wheel windows 06:00-09:00 and 16:00-20:00
MID_HOURS = [10, 11, 12, 13]                   # reference: 10:00-14:00, no ban
N_BOOT, SEED = 2000, 0


def rate(d, hours, weekday):
    m = d.hour.isin(hours) & (d.weekday == weekday)
    return d.loc[m, "heavy"].sum() / d.loc[m, "frames"].sum()


def did(d):
    wd = rate(d, BAN_HOURS, True) / rate(d, MID_HOURS, True)
    we = rate(d, BAN_HOURS, False) / rate(d, MID_HOURS, False)
    return wd / we, wd, we


def main():
    a = pd.read_csv("data_out/agg_camera_hour.csv")
    z = a[a.in_zone].copy()
    OUT.mkdir(exist_ok=True)

    ratio, wd, we = did(z)
    rng = np.random.default_rng(SEED)
    groups = dict(tuple(z.groupby("camera_id")))
    cams = np.array(list(groups))
    boot = np.array([did(pd.concat([groups[c] for c in rng.choice(cams, len(cams))]))[0] for _ in range(N_BOOT)])
    lo, hi = np.percentile(boot, [2.5, 97.5])

    res = {
        "did_ratio": round(ratio, 3), "ci95": [round(lo, 3), round(hi, 3)],
        "weekday_ban_over_mid": round(wd, 3), "weekend_ban_over_mid": round(we, 3),
        "p_ratio_below_1": round(float((boot < 1).mean()), 3),
        "cameras_in_zone": int(z.camera_id.nunique()), "camera_hours": int(len(z)), "frames": int(z.frames.sum()),
        "weekdays": sorted(z.loc[z.weekday, "date"].unique().tolist()),
        "weekend_days": sorted(z.loc[~z.weekday, "date"].unique().tolist()),
        "ban_hours": BAN_HOURS, "mid_hours": MID_HOURS, "bootstrap": f"cluster by camera, {N_BOOT} resamples",
    }
    (OUT / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

    # per-camera ban vs midday rate on weekdays (for hotspot slides)
    g = z[z.weekday].assign(ban=lambda d: d.hour.isin(BAN_HOURS), mid=lambda d: d.hour.isin(MID_HOURS))
    per = g.groupby(["camera_id", "camera_name"]).apply(lambda d: pd.Series({
        "ban_rate": d.loc[d.ban, "heavy"].sum() / max(d.loc[d.ban, "frames"].sum(), 1),
        "mid_rate": d.loc[d.mid, "heavy"].sum() / max(d.loc[d.mid, "frames"].sum(), 1),
        "ban_sightings": d.loc[d.ban, "heavy"].sum()}), include_groups=False).reset_index()
    per.sort_values("ban_sightings", ascending=False).round(3).to_csv(OUT / "by_camera.csv", index=False)

    # hourly profile, weekday vs weekend, ban windows shaded
    prof = z.groupby(["weekday", "hour"]).apply(lambda d: d.heavy.sum() / d.frames.sum(), include_groups=False)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for s, e in [(6, 9), (16, 20)]:
        ax.axvspan(s - 0.5, e - 0.5, color="#e5484d", alpha=0.10, lw=0)
    ax.axvspan(9.5, 13.5, color="#8b8d98", alpha=0.10, lw=0)
    ax.plot(prof[True].index, prof[True].values, "o-", color="#e5484d", label="วันธรรมดา (มีห้าม)")
    ax.plot(prof[False].index, prof[False].values, "o--", color="#3e63dd", label="เสาร์-อาทิตย์ (ไม่มีห้าม)")
    ax.set_xticks(range(6, 22))
    ax.set_xlabel("ชั่วโมง")
    ax.set_ylabel("รถหนักต่อภาพ")
    ax.set_title(f"ในเขตห้าม: DiD ratio = {ratio:.2f} (95% CI {lo:.2f}–{hi:.2f})")
    ax.set_ylim(0, prof.max() * 1.15)
    ax.text(7.5, ax.get_ylim()[1] * 0.97, "ช่วงห้าม", ha="center", va="top", color="#e5484d")
    ax.text(18, ax.get_ylim()[1] * 0.97, "ช่วงห้าม", ha="center", va="top", color="#e5484d")
    ax.text(11.5, ax.get_ylim()[1] * 0.97, "อ้างอิง", ha="center", va="top", color="#60646c")
    ax.legend(loc="lower center", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "hourly_profile.png", dpi=160)

    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.hist(boot, bins=50, color="#8b8d98")
    ax.axvline(1, color="#1c2024", ls="--", lw=1)
    ax.axvline(ratio, color="#e5484d", lw=2)
    ax.axvspan(lo, hi, color="#e5484d", alpha=0.12)
    ax.set_xlabel("DiD ratio (1 = ไม่มีผล)")
    ax.set_yticks([])
    ax.set_title("Bootstrap ตามกล้อง 2,000 รอบ")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "bootstrap.png", dpi=160)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    plt.rcParams["font.family"] = ["Sukhumvit Set", "Thonburi", "Noto Sans Thai", "DejaVu Sans"]
    main()
