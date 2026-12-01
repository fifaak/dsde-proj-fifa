"""Figures and numbers for insights_README.md. Run from the repo root:
    python "insights (ม่อน)/make_insights.py"

Base: data_out/heavy_sightings.parquet rows with in_ban6 == True (inside the zone, weekday, 6-wheel ban windows
06-09 / 16-20), the same 1,782 the root README and the dashboard report. Three ways to count them:
  all     every heavy box
  dedup   class-agnostic NMS inside each frame (IoU > 0.7): the same vehicle boxed as truck and bus counts once
  strict  dedup + YOLO conf >= 0.3 + box area >= 800 px + YOLO class == truck  (a lower bound)

Writes insights_figs/fig1..fig6, insights_figs/stats.json, and evidence_review.csv (one row per evidence image,
with the reviewer's read of the primary box; team_verdict is left for the team).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
FIGS = HERE / "insights_figs"
PEAK = [7, 8, 16, 17]
RED, GREY, BLUE, INK, MUTED = "#e5484d", "#b9bbc6", "#3e63dd", "#1c2024", "#60646c"
VIEWS = {"all": "ทั้งหมด", "dedup": "ตัดกรอบซ้อน", "strict": "แบบเข้ม"}
plt.rcParams.update({"font.family": ["Sukhumvit Set", "Thonburi", "Noto Sans Thai", "DejaVu Sans"],
                     "font.size": 14, "axes.spines.top": False, "axes.spines.right": False})

# Read of the primary (highest-p) box in each evidence image, from crops of all images (p >= 0.95, the new DINOv2-S head).
# One reviewer's read (Claude Sonnet 5.5), not human-verified. Images not listed read as "real_truck".
WRONG = {}
UNCERTAIN = {   # too small, hazy or ambiguous to call from a 352x288 frame
    "cam26_20260827_1635": "blurred, boxes overlap",
    "cam68_20260825_1621": "white box truck seen from behind, size unclear",
    "cam119_20260825_0631": "hazy, dark box",
    "cam119_20260831_1715": "grey block between two vehicles",
}
REVIEW = {**WRONG, **{k: ("uncertain", note) for k, note in UNCERTAIN.items()}}


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = w * h
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u else 0.0


def load():
    h = pd.read_parquet("data_out/heavy_sightings.parquet")
    v = h[h.in_ban6].copy()
    keep = []
    for _, g in v.sort_values("p_heavy", ascending=False).groupby("path", sort=False):
        kept = []
        for idx, r in g.iterrows():
            box = (r.x1, r.y1, r.x2, r.y2)
            if all(iou(box, k) <= 0.7 for k in kept):
                kept.append(box)
                keep.append(idx)
    v["dedup"] = v.index.isin(keep)
    v["area"] = (v.x2 - v.x1) * (v.y2 - v.y1)
    v["strict"] = v.dedup & (v.conf >= 0.3) & (v.area >= 800) & (v.cls == "truck")
    v["all"] = True
    return v


def cams_for_half(s):
    return int((s.sort_values(ascending=False).cumsum() < s.sum() / 2).sum() + 1)


def fig1(v):
    fig, ax = plt.subplots(figsize=(10, 5))
    n = v.groupby("hour").size().reindex(range(6, 21), fill_value=0)
    ax.bar(n.index, n.values, color=[RED if x in PEAK else GREY for x in n.index], width=0.75)
    for x, y in n.items():
        if y:
            ax.text(x, y + 8, f"{y}", ha="center", fontsize=12)
    shares = {k: v[v[k]].hour.isin(PEAK).mean() for k in VIEWS}
    ax.set_title(f"07–09 และ 16–18 น. = {shares['all']:.0%} ของ {len(v):,} ครั้งที่พบ  "
                 f"(ตัดซ้อน {shares['dedup']:.0%} · เข้ม {shares['strict']:.0%})", loc="left", fontsize=15)
    ax.set_xticks(range(6, 21))
    ax.set_xlabel("ชั่วโมง · วันธรรมดา · ในเขตห้าม · ช่วงห้าม 6 ล้อ")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_by_hour.png", dpi=170)
    return n, shares


def fig2(agg):
    z = agg[agg.in_zone & agg.weekday & agg.ban6]
    r = z.groupby(["camera_id", "camera_name"]).agg(heavy=("heavy", "sum"), frames=("frames", "sum"))
    r["rate"] = r.heavy / r.frames
    med = r.rate.median()
    top = r.sort_values("rate", ascending=False).head(12).iloc[::-1].reset_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [f"{c} · {n.replace('-', ' ')[:28]}" for c, n in zip(top.camera_id, top.camera_name)]
    ax.barh(labels, top.rate, color=RED)
    ax.axvline(med, color=MUTED, ls="--", lw=1)
    ax.text(med, len(top) - 0.4, f" ค่ากลางทุกกล้อง {med:.2f}", color=MUTED, fontsize=12)
    for y, x in enumerate(top.rate):
        ax.text(x + 0.01, y, f"{x:.2f}", va="center", fontsize=12)
    ax.set_xlabel("รถหนักต่อภาพ ในช่วงห้าม (วันธรรมดา)")
    ax.set_title("12 กล้องที่เจอรถหนักต่อภาพสูงสุดในช่วงห้าม", loc="left", fontsize=15)
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_top_cameras.png", dpi=170)
    return r, med


def fig3(agg):
    z = agg[agg.in_zone]
    p = z.groupby(["weekday", "hour"]).apply(lambda d: d.heavy.sum() / d.frames.sum(), include_groups=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    for s, e in [(6, 9), (16, 20)]:
        ax.axvspan(s - 0.5, e - 0.5, color=RED, alpha=0.08, lw=0)
    ax.plot(p[True].index, p[True].values, "o-", color=RED, label="วันธรรมดา (มีห้าม)")
    ax.plot(p[False].index, p[False].values, "o--", color=BLUE, label="เสาร์–อาทิตย์ (ไม่มีห้าม)")
    ratio = (p[True] / p[False]).loc[6:20]
    ax.set_title(f"วันธรรมดามีรถหนักมากกว่าวันหยุด {ratio.quantile(.1):.1f}–{ratio.quantile(.9):.1f} เท่า "
                 "แต่รูปทรงของวันเหมือนกัน", loc="left", fontsize=15)
    ax.set_xticks(range(6, 22))
    ax.set_xlabel("ชั่วโมง · ในเขตห้าม · พื้นที่แดง = ช่วงห้าม 6 ล้อ")
    ax.set_ylabel("รถหนักต่อภาพ")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_weekday_weekend.png", dpi=170)
    return ratio


def fig4(v):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    out = {}
    for k, color, ls in [("all", RED, "-"), ("dedup", "#f08f8f", "--"), ("strict", INK, ":")]:
        s = v[v[k]].camera_id.value_counts()
        cum = np.r_[0, s.cumsum().values / s.sum()]
        ax.plot(np.arange(len(cum)), cum, color=color, ls=ls, lw=2.2, label=f"{VIEWS[k]} ({s.sum():,})")
        out[k] = cams_for_half(s)
    ax.axhline(0.5, color=GREY, lw=1)
    ax.axvline(out["all"], color=RED, lw=1, alpha=0.5)
    ax.text(out["all"] + 1, 0.08, f"{out['all']} กล้อง = 50%", color=RED)
    ax.set_xlabel(f"จำนวนกล้อง (เรียงจากเจอมากสุด) · กล้องที่เจออย่างน้อย 1 ครั้ง = {v.camera_id.nunique()}")
    ax.set_ylabel("สัดส่วนสะสมของครั้งที่พบ")
    ax.set_title(f"{out['all']} กล้องแรกให้ครึ่งหนึ่งของการฝ่าฝืน", loc="left", fontsize=15)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_concentration.png", dpi=170)
    return out


def fig5(index):
    """Gallery from the 150-crop random sample of reported violations (eval150): correct ones and the wrong ones with the
    highest model confidence. Crops the primary box with context."""
    import sys
    sys.path.insert(0, str(HERE.parent / "modeling (พัท)" / "eval150"))
    import labels_lists as LL
    sm = pd.read_csv(HERE.parent / "modeling (พัท)" / "eval150" / "sample.csv")
    sm["label"] = [("H" if i in LL.H else "B" if i in LL.B else "O" if i in LL.O else "U" if i in LL.U else "L") for i in sm.id]
    sm = sm[sm.p_heavy >= 0.8]
    right = sm[(sm.label == "H") & (sm.p_heavy >= 0.95)].sort_values("p_heavy", ascending=False).head(4)
    wrong = sm[sm.label.isin(["L", "B", "O"])].sort_values("p_heavy", ascending=False).head(4)
    names = {"L": "รถเล็ก/รถตู้/กระบะ", "B": "รถบัส", "O": "ไม่ใช่รถบรรทุก"}
    font = ImageFont.truetype("/System/Library/Fonts/SukhumvitSet.ttc", 22)
    tiles = []
    for ok, df in ((True, right), (False, wrong)):
        for r in df.itertuples():
            im = Image.open(r.path).convert("RGB")
            w, h = r.x2 - r.x1, r.y2 - r.y1
            c = im.crop((max(0, r.x1 - .5 * w), max(0, r.y1 - .5 * h), min(im.width, r.x2 + .5 * w), min(im.height, r.y2 + .5 * h)))
            sc = 300 / max(c.size)
            c = c.resize((max(1, round(c.width * sc)), max(1, round(c.height * sc))), Image.BICUBIC)
            tile = Image.new("RGB", (320, 380), "white")
            tile.paste(c, ((320 - c.width) // 2, 10))
            d = ImageDraw.Draw(tile)
            d.text((10, 318), "ถูก: รถบรรทุก" if ok else f"ผิด: {names[r.label]}", fill=(46, 125, 50) if ok else (229, 72, 77), font=font)
            d.text((10, 348), f"กล้อง {r.camera_id} · p={r.p_heavy:.2f}", fill=(96, 100, 108), font=font)
            tiles.append(tile)
    sheet = Image.new("RGB", (4 * 320, 2 * 380 + 60), "white")
    d = ImageDraw.Draw(sheet)
    d.text((10, 14), "บน: จับถูก (p ≥ 0.95) · ล่าง: ผิด แต่โมเดลให้คะแนน ≥ 0.8", fill=(28, 32, 36), font=ImageFont.truetype("/System/Library/Fonts/SukhumvitSet.ttc", 28))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 4) * 320, 60 + (i // 4) * 380))
    sheet.save(FIGS / "fig5_ai_error_gallery.png")


def fig6(v, top_n=10):
    counts = pd.DataFrame({k: v[v[k]].camera_id.value_counts() for k in VIEWS}).fillna(0).astype(int)
    ranks = counts.rank(ascending=False, method="min")
    tier1 = ranks.index[(ranks <= top_n).all(axis=1)].tolist()
    show = counts.sort_values("all", ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(show))
    for i, (k, c) in enumerate([("all", GREY), ("dedup", "#f08f8f"), ("strict", RED)]):
        ax.bar(x + (i - 1) * 0.27, show[k], width=0.27, color=c, label=VIEWS[k])
    ax.set_xticks(x, [f"{c}{' ★' if c in tier1 else ''}" for c in show.index])
    ax.set_xlabel(f"กล้อง (★ = Tier 1: ติด {top_n} อันดับแรกทั้ง 3 วิธีนับ)")
    ax.set_ylabel("ครั้งที่พบในช่วงห้าม")
    ax.set_title("อันดับกล้องเมื่อนับ 3 แบบ: Tier 1 คงที่ ส่วนกล้องท้ายๆ เปลี่ยน", loc="left", fontsize=15)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "fig6_tiers_by_camera.png", dpi=170)
    return counts, ranks, tier1


def evidence_review(index, v):
    rows = []
    for r in index.itertuples():
        stem = r.file[:-4]
        read, status = REVIEW.get(stem, ("real_truck", "reviewer"))
        status = status if status == "confirmed" else f"reviewer: {status}" if read == "uncertain" else "reviewer"
        x1, y1, x2, y2 = map(float, r.box_xyxy.split(","))
        hit = v[(v.path.str.endswith(r.source_image)) & (v.x1.round() == round(x1)) & (v.y1.round() == round(y1))]
        rows.append({"file": r.file, "camera_id": r.camera_id, "timestamp": r.timestamp, "p_heavy": r.p_heavy,
                     "yolo_cls": hit.cls.iloc[0] if len(hit) else "", "yolo_conf": round(hit.conf.iloc[0], 3) if len(hit) else "",
                     "box_area_px": int((x2 - x1) * (y2 - y1)), "primary_box_read": read, "read_status": status,
                     "team_verdict": ""})
    pd.DataFrame(rows).to_csv(HERE / "evidence_review.csv", index=False)
    return pd.DataFrame(rows)


def main():
    FIGS.mkdir(exist_ok=True)
    v = load()
    agg = pd.read_csv("data_out/agg_camera_hour.csv")
    index = pd.read_csv(HERE / "evidence" / "index.csv")
    by_hour, shares = fig1(v)
    rates, med = fig2(agg)
    wk_ratio = fig3(agg)
    half = fig4(v)
    fig5(index)
    counts, ranks, tier1 = fig6(v)
    rev = evidence_review(index, v)

    top = counts.sort_values("all", ascending=False).head(12)
    peak_hours = (v.groupby(["camera_id", "hour"]).size().groupby(level=0, group_keys=False)
                  .apply(lambda s: ", ".join(f"{h:02d}:00 ({n})" for (_, h), n in s.nlargest(2).items())))
    stats = {
        "base": "heavy_sightings.parquet, in_ban6 == True",
        "n": {k: int(v[k].sum()) for k in VIEWS},
        "duplicate_boxes": int((~v.dedup).sum()),
        "truck10_share": round(float((v.heavy_type == "truck10").mean()), 3),
        "small_box_share_lt800px": round(float((v.area < 800).mean()), 3),
        "cameras_with_sightings": int(v.camera_id.nunique()),
        "by_hour": {int(k): int(x) for k, x in by_hour.items() if x},
        "peak_share_07_09_16_18": {k: round(float(s), 3) for k, s in shares.items()},
        "cameras_for_half": half,
        "rate_per_frame_median": round(float(med), 3),
        "rate_per_frame_top": {int(c): round(float(x), 3) for (c, _), x in
                               rates.rate.sort_values(ascending=False).head(6).items()},
        "weekday_over_weekend_p10_p90": [round(float(wk_ratio.quantile(.1)), 2), round(float(wk_ratio.quantile(.9)), 2)],
        "tier1": [int(c) for c in tier1],
        "top_cameras": [{"camera_id": int(c), "all": int(r["all"]), "dedup": int(r.dedup), "strict": int(r.strict),
                         "rank_strict": int(ranks.loc[c, "strict"]), "peak_hours": peak_hours.get(c, "")}
                        for c, r in top.iterrows()],
        "evidence_read": rev.primary_box_read.value_counts().to_dict(),
        "evidence_p_mean_by_yolo_cls": v.groupby("cls").p_heavy.mean().round(2).to_dict(),
        "bus_counted_heavy": int((v.cls == "bus").sum()),
    }
    (FIGS / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
